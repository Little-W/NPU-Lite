// FP32→整数重量化：QFR1复用RECIP/FMA；QFR2通过整数尾数除法精确执行RNE。
// 两种模式共用零点/激活范围检查与同步RAM，整行成功才写回，不新增浮点乘法器。
module npu_complex_fp32_requant_stream #(
  parameter bit REUSE_SCALE_RECIPROCAL=1'b1
) (
  input logic clk_i,reset_n,task_valid_i,desc_valid_i,
  output logic task_ready_o,
  input logic [20:0] src_base_i,qparams_base_i,dst_base_i,
  input logic [8:0] length_i,
  input logic [1:0] dst_dtype_i,input logic compact_a_i,
  output logic done_valid_o,input logic done_ready_i,
  output logic [7:0] done_status_o,output logic [47:0] done_fault_addr_o,
  output logic [63:0] done_progress_o,
  output logic write_intent_o,output logic [20:0] write_intent_addr_o,
  output logic l1_req_valid_o,input logic l1_req_ready_i,
  output logic l1_req_write_o,output logic [20:0] l1_req_addr_o,
  output logic [63:0] l1_req_wdata_o,output logic [7:0] l1_req_wstrb_o,
  input logic l1_rsp_valid_i,output logic l1_rsp_ready_o,
  input logic [63:0] l1_rsp_rdata_i,input logic [2:0] l1_rsp_status_i,
  output logic fma0_req_valid_o,input logic fma0_req_ready_i,
  output logic [31:0] fma0_req_a_o,fma0_req_b_o,fma0_req_c_o,
  output logic [22:0] fma0_req_tag_o,
  input logic fma0_rsp_valid_i,output logic fma0_rsp_ready_o,
  input logic [31:0] fma0_rsp_result_i,input logic [22:0] fma0_rsp_tag_i,
  output logic fma1_req_valid_o,input logic fma1_req_ready_i,
  output logic [31:0] fma1_req_a_o,fma1_req_b_o,fma1_req_c_o,
  output logic [22:0] fma1_req_tag_o,
  input logic fma1_rsp_valid_i,output logic fma1_rsp_ready_o,
  input logic [31:0] fma1_rsp_result_i,input logic [22:0] fma1_rsp_tag_i,
  output logic math_req_valid_o,input logic math_req_ready_i,
  output logic [3:0] math_operation_o,
  output logic [31:0] math_operand0_o,math_operand1_o,
  input logic math_rsp_valid_i,output logic math_rsp_ready_o,input logic [31:0] math_result_i
);
  import npu_engine_pkg::*;
  // 状态只划分参数、整行计算、写回与排空；RUN内读请求、两路FMA和转换同时前进。
  typedef enum logic [3:0] {IDLE,PARAM,CHECK,RECIP_REQ,RECIP_RSP,RUN,DRAIN,WRITE,DONE} state_t;
  state_t state_q;
  logic [20:0] src_q,params_q,dst_q;
  logic [7:0] status_q;
  logic [47:0] fault_q;
  logic [63:0] progress_q;
  logic dst16_q,compact_q,error_q,held_q;
  logic [31:0] param_q[0:15],inverse_q;
  // QFR2选择纯整数精确比例量化；QFR1保留原RECIP/FMA数值规则。
  wire exact_mode=param_q[0]==32'h3252_4651;
  // inverse_q本身保存最近一次已完成的RECIP结果；只增加scale标签与有效位。
  // 以完整FP32位模式匹配，不缓存地址或qparams，不跳过每条指令的参数校验。
  logic [31:0] inverse_scale_q;
  logic inverse_valid_q;
  wire inverse_reuse=REUSE_SCALE_RECIPROCAL && inverse_valid_q && inverse_scale_q==param_q[1];
  logic [3:0] param_req_q,param_rsp_q;
  logic [7:0] read_req_q,read_rsp_q,pair_issue_q,pair_retired_q,pairs_q;
  // pair_issue/retired统计已接受输入与已完成转换，不以最后一笔访存代替算术排空。
  logic [6:0] write_req_q,write_rsp_q,write_beats_q;
  wire start=task_valid_i && task_ready_o;
  assign task_ready_o=state_q==IDLE;
  assign done_valid_o=state_q==DONE;
  assign done_status_o=status_q;
  assign done_fault_addr_o=fault_q;
  assign done_progress_o=progress_q;

  function automatic logic fits_dtype(input logic [31:0] value,input logic out16);
    return out16 ? value[31:15]=={17{value[15]}} : value[31:7]=={25{value[7]}};
  endfunction
  wire parameters_ok=(param_q[0]==32'h3152_4651 || exact_mode) && !param_q[1][31] &&
    param_q[1][30:23]!=255 && param_q[1][30:0]!=0 &&
    fits_dtype(param_q[2],dst16_q) && fits_dtype(param_q[3],dst16_q) && fits_dtype(param_q[4],dst16_q) &&
    $signed(param_q[3])<=$signed(param_q[4]) &&
    (param_q[5]|param_q[6]|param_q[7]|param_q[8]|param_q[9]|param_q[10]|
     param_q[11]|param_q[12]|param_q[13]|param_q[14]|param_q[15])==0;
  assign math_req_valid_o=state_q==RECIP_REQ;
  assign math_operation_o=4'd10;
  assign math_operand0_o=param_q[1];
  assign math_operand1_o=0;
  assign math_rsp_ready_o=state_q==RECIP_RSP;

  wire source_phase=state_q==RUN || state_q==DRAIN;
  wire source_response=source_phase && l1_rsp_valid_i;
  wire source_good=state_q==RUN && !error_q && source_response && l1_rsp_status_i==0;
  // 两项规范FIFO切断FMA ready到L1 response ready的组合链。已呈现lane独立保持至握手。
  wire source_valid_q;
  wire [63:0] source_data_q;
  wire [7:0] source_tag_q;
  logic [1:0] source_sent_q;
  wire [1:0] lane_fire={fma1_req_valid_o && fma1_req_ready_i,fma0_req_valid_o && fma0_req_ready_i};
  wire exact_input=source_phase && source_valid_q && exact_mode;
  wire source_consumed=exact_mode ? exact_input : source_valid_q && &(source_sent_q|lane_fire);
  wire source_slot_ready,unused_source_empty;
  assign fma0_req_valid_o=source_phase && source_valid_q && !source_sent_q[0] && !exact_mode;
  assign fma1_req_valid_o=source_phase && source_valid_q && !source_sent_q[1] && !exact_mode;
  assign fma0_req_a_o=source_data_q[31:0];
  assign fma1_req_a_o=source_data_q[63:32];
  assign fma0_req_b_o=inverse_q;
  assign fma1_req_b_o=inverse_q;
  assign fma0_req_c_o=0;
  assign fma1_req_c_o=0;
  assign fma0_req_tag_o={15'd0,source_tag_q};
  assign fma1_req_tag_o={15'd0,source_tag_q};
  // 两路返回可不等延迟；较早结果保持到另一lane就绪，同一tag才共同进入转换。
  assign fma0_rsp_ready_o=source_phase && fma1_rsp_valid_i;
  assign fma1_rsp_ready_o=source_phase && fma0_rsp_valid_i;
  wire pair_result=source_phase && !exact_mode && fma0_rsp_valid_i && fma1_rsp_valid_i;
  wire pair_accepted=source_good && source_slot_ready;
  npu_sync_fifo #(.WIDTH(72),.DEPTH(2),.CUT_READY(1)) u_source_queue(
    .clk_i,.reset_n,.clear_i(start),.s_valid_i(source_good),.s_ready_o(source_slot_ready),
    .s_data_i({read_rsp_q,l1_rsp_rdata_i}),.m_valid_o(source_valid_q),.m_ready_i(source_consumed),
    .m_data_o({source_tag_q,source_data_q}),.empty_after_o(unused_source_empty));
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)source_sent_q<=0;
    else if(start || source_consumed)source_sent_q<=0;
    else source_sent_q<=source_sent_q|lane_fire;
  end

  wire [31:0] float_result[0:1];
  wire [1:0] converted_valid;
  wire signed [33:0] converted[0:1];
  wire [1:0] legacy_valid,exact_valid,exact_exception;
  wire signed [33:0] legacy_value[0:1],exact_value[0:1];
  wire [6:0] exact_tag[0:1];
  wire [1:0] unused_exception;
  // tag与转换数据逐拍同行；短SRL到FF的时钟偏差会形成hold违例，保留这49个FF。
  (* shreg_extract="no" *) logic [6:0] tag_q[0:6];
  assign float_result[0]=fma0_rsp_result_i;
  assign float_result[1]=fma1_rsp_result_i;
  for(genvar lane=0;lane<2;lane++)begin:g_convert
    npu_complex_fp32_to_int_pipeline u_convert(
      .clk_i,.reset_n,.start_i(pair_result),.fp32_i(float_result[lane]),
      .zero_point_i($signed(param_q[2])),.round_mode_i(2'd0),
      .valid_o(legacy_valid[lane]),.exceptional_o(unused_exception[lane]),.value_o(legacy_value[lane]));
    npu_complex_exact_requant_pipeline u_exact(
      .clk_i,.reset_n,.valid_i(exact_input),.value_i(source_data_q[lane*32+:32]),
      .scale_i(param_q[1]),.zero_point_i($signed(param_q[2])),.tag_i(source_tag_q[6:0]),
      .valid_o(exact_valid[lane]),.exceptional_o(exact_exception[lane]),
      .value_o(exact_value[lane]),.tag_o(exact_tag[lane]));
    assign converted_valid[lane]=exact_mode ? exact_valid[lane] : legacy_valid[lane];
    assign converted[lane]=exact_mode ? exact_value[lane] : legacy_value[lane];
  end
  wire [6:0] result_index=exact_mode ? exact_tag[0] : tag_q[6];
  always_ff @(posedge clk_i)begin
    if(pair_result)tag_q[0]<=fma0_rsp_tag_i[6:0];
    for(integer stage=1;stage<7;stage++)tag_q[stage]<=tag_q[stage-1];
  end
  logic signed [31:0] clamped[0:1];
  wire signed [33:0] clamp_min={{2{param_q[3][31]}},param_q[3]};
  wire signed [33:0] clamp_max={{2{param_q[4][31]}},param_q[4]};
  always_comb begin
    for(integer lane=0;lane<2;lane++)begin
      if(converted[lane]<clamp_min)clamped[lane]=$signed(param_q[3]);
      else if(converted[lane]>clamp_max)clamped[lane]=$signed(param_q[4]);
      else clamped[lane]=converted[lane][31:0];
    end
  end
  wire [31:0] packed_pair=dst16_q ? {clamped[1][15:0],clamped[0][15:0]} :
    {16'd0,clamped[1][7:0],clamped[0][7:0]};
  wire [31:0] output_bank[0:3];
  logic payload_ready_q;
  logic [6:0] payload_index_q;
  wire write_request=state_q==WRITE && (!error_q || held_q) &&
    write_req_q<write_beats_q && payload_ready_q;
  wire [6:0] next_write=write_req_q+(write_request && l1_req_ready_i ? 7'd1 : 7'd0);
  wire output_read=state_q==WRITE && next_write<write_beats_q;
  wire [4:0] output_addr=(dst16_q || compact_q) ? next_write[5:1] : next_write[4:0];
  for(genvar bank=0;bank<4;bank++)begin:g_output
    npu_sync_sdp_ram #(.WIDTH(32),.DEPTH(32),.BLOCK_RAM(1)) u_ram(
      .clk_i,.write_valid_i(converted_valid[0] && !error_q && result_index[1:0]==2'(bank)),
      .write_addr_i(result_index[6:2]),.write_data_i(packed_pair),
      .read_valid_i(output_read),.read_addr_i(output_addr),.read_data_o(output_bank[bank]));
  end
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin payload_ready_q<=0;payload_index_q<=0;end
    else begin payload_ready_q<=output_read;payload_index_q<=next_write;end
  end
  wire [63:0] payload=compact_q ?
    (payload_index_q[0] ? {32'd0,output_bank[3][15:0],output_bank[2][15:0]} :
                         {32'd0,output_bank[1][15:0],output_bank[0][15:0]}) : dst16_q ?
    (payload_index_q[0] ? {output_bank[3],output_bank[2]} : {output_bank[1],output_bank[0]}) :
    {output_bank[3][15:0],output_bank[2][15:0],output_bank[1][15:0],output_bank[0][15:0]};
  // compact-A每拍仅写低四个INT8，保留高半字填充；普通INT8/INT16均整拍写回。
  wire parameter_request=state_q==PARAM && (!error_q || held_q) && param_req_q<8;
  wire source_request=source_phase && (!error_q || held_q) && read_req_q<pairs_q;
  assign l1_req_valid_o=parameter_request || source_request || write_request;
  assign l1_req_write_o=write_request;
  assign l1_req_addr_o=parameter_request ? params_q+{15'd0,param_req_q[2:0],3'd0} :
    source_request ? src_q+{10'd0,read_req_q,3'd0} : dst_q+{11'd0,write_req_q,3'd0};
  assign l1_req_wdata_o=write_request ? payload : 64'd0;
  assign l1_req_wstrb_o=write_request ? (compact_q ? 8'h0f : 8'hff) : 8'd0;
  assign l1_rsp_ready_o=state_q==PARAM || state_q==WRITE ||
    (source_phase && (error_q || l1_rsp_status_i!=0 || source_slot_ready));
  assign write_intent_o=write_request;
  assign write_intent_addr_o=l1_req_addr_o;
  wire request_fire=l1_req_valid_o && l1_req_ready_i;
  wire response_fire=l1_rsp_valid_i && l1_rsp_ready_o;
  wire blocked=l1_req_valid_o && !l1_req_ready_i;
  // 出错后停止新请求，但已呈现而未接受的请求必须继续保持，直到握手并退休。
  wire [4:0] param_req_after={1'b0,param_req_q}+{4'd0,request_fire};
  wire [4:0] param_rsp_after={1'b0,param_rsp_q}+{4'd0,response_fire};
  wire [8:0] read_req_after={1'b0,read_req_q}+{8'd0,request_fire};
  wire [8:0] read_rsp_after={1'b0,read_rsp_q}+{8'd0,response_fire};
  wire [8:0] pair_issue_after={1'b0,pair_issue_q}+{8'd0,pair_accepted};
  wire [8:0] pair_retired_after={1'b0,pair_retired_q}+{8'd0,converted_valid[0]};
  wire [7:0] write_req_after={1'b0,write_req_q}+{7'd0,request_fire};
  wire [7:0] write_rsp_after={1'b0,write_rsp_q}+{7'd0,response_fire};

  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      state_q<=IDLE;status_q<=0;fault_q<=0;progress_q<=0;error_q<=0;held_q<=0;
      inverse_scale_q<=0;inverse_valid_q<=0;
      src_q<=0;params_q<=0;dst_q<=0;dst16_q<=0;compact_q<=0;inverse_q<=0;pairs_q<=0;write_beats_q<=0;
      param_req_q<=0;param_rsp_q<=0;read_req_q<=0;read_rsp_q<=0;
      pair_issue_q<=0;pair_retired_q<=0;write_req_q<=0;write_rsp_q<=0;
      for(integer word=0;word<16;word++)param_q[word]<=0;
    end else if(start)begin
      state_q<=desc_valid_i ? PARAM : DONE;
      status_q<=desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
      fault_q<=0;progress_q<=0;error_q<=!desc_valid_i;held_q<=0;
      src_q<=src_base_i;params_q<=qparams_base_i;dst_q<=dst_base_i;
      dst16_q<=dst_dtype_i==NPU_DTYPE_INT16;
      compact_q<=compact_a_i;
      pairs_q<=length_i[8:1];
      write_beats_q<=(dst_dtype_i==NPU_DTYPE_INT16 || compact_a_i) ? length_i[8:2] : {1'b0,length_i[8:3]};
      param_req_q<=0;param_rsp_q<=0;read_req_q<=0;read_rsp_q<=0;
      pair_issue_q<=0;pair_retired_q<=0;write_req_q<=0;write_rsp_q<=0;
    end else begin
      if(blocked)held_q<=1;
      else if(request_fire)held_q<=0;
      if(pair_accepted)pair_issue_q<=pair_issue_q+1'b1;
      if(converted_valid[0])pair_retired_q<=pair_retired_q+1'b1;
      if(exact_mode && converted_valid[0] && |exact_exception && !error_q)begin
        error_q<=1;status_q<=NPU_STATUS_NUMERIC_EXCEPTION;
        // 高32位单独出现非有限值时，报告该元素地址而不是64位读拍首地址。
        fault_q<={27'd0,src_q+{11'd0,result_index,3'd0}+
            (exact_exception[0] ? 21'd0 : 21'd4)};
      end
      case(state_q)
        PARAM:begin
          if(request_fire)param_req_q<=param_req_q+1'b1;
          if(response_fire)begin
            param_rsp_q<=param_rsp_q+1'b1;
            if(l1_rsp_status_i!=0)begin
              if(!error_q)begin status_q<=memory_status_to_task(l1_rsp_status_i);
                fault_q<={27'd0,params_q+{15'd0,param_rsp_q[2:0],3'd0}};end
              error_q<=1;
            end else if(!error_q)begin
              param_q[{param_rsp_q[2:0],1'b0}]<=l1_rsp_rdata_i[31:0];
              param_q[{param_rsp_q[2:0],1'b1}]<=l1_rsp_rdata_i[63:32];
            end
            if(error_q || l1_rsp_status_i!=0)begin
              if(param_rsp_after==param_req_after && !blocked)state_q<=DONE;
            end else if(param_rsp_after==8)state_q<=CHECK;
          end
        end
        CHECK:begin
          if(parameters_ok)state_q<=exact_mode || inverse_reuse ? RUN : RECIP_REQ;
          else begin status_q<=NPU_STATUS_BAD_DESC;fault_q<={27'd0,params_q};state_q<=DONE;end
        end
        RECIP_REQ:if(math_req_ready_i)state_q<=RECIP_RSP;
        RECIP_RSP:if(math_rsp_valid_i)begin
          inverse_q<=math_result_i;inverse_scale_q<=param_q[1];inverse_valid_q<=1;state_q<=RUN;
        end
        RUN,DRAIN:begin
          if(request_fire)read_req_q<=read_req_q+1'b1;
          if(response_fire)begin
            read_rsp_q<=read_rsp_q+1'b1;
            if(l1_rsp_status_i!=0)begin
              if(!error_q)begin status_q<=memory_status_to_task(l1_rsp_status_i);
                fault_q<={27'd0,src_q+{10'd0,read_rsp_q,3'd0}};end
              error_q<=1;state_q<=DRAIN;
            end
          end
          if(error_q)begin
            if(read_req_after==read_rsp_after && !blocked && pair_retired_after==pair_issue_after)
              state_q<=DONE;
          end else if(converted_valid[0] && !(exact_mode && |exact_exception) &&
                      pair_retired_after=={1'b0,pairs_q})state_q<=WRITE;
        end
        WRITE:begin
          if(request_fire)write_req_q<=write_req_q+1'b1;
          if(response_fire)begin
            write_rsp_q<=write_rsp_q+1'b1;
            if(l1_rsp_status_i!=0)begin
              if(!error_q)begin status_q<=memory_status_to_task(l1_rsp_status_i);
                fault_q<={27'd0,dst_q+{11'd0,write_rsp_q,3'd0}};end
              error_q<=1;
            end else if(!error_q)progress_q<=progress_q+((dst16_q || compact_q) ? 64'd4 : 64'd8);
            if(error_q || l1_rsp_status_i!=0)begin
              if(write_rsp_after==write_req_after && !blocked)state_q<=DONE;
            end else if(write_rsp_after=={1'b0,write_beats_q})state_q<=DONE;
          end
        end
        DONE:if(done_ready_i)state_q<=IDLE;
        default:begin end
      endcase
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n)begin
    if(pair_result)assert(fma0_rsp_tag_i==fma1_rsp_tag_i)else $fatal(1,"requant FMA pair tag mismatch");
    assert(converted_valid[0]==converted_valid[1])else $fatal(1,"requant conversion pair mismatch");
    if(exact_mode && exact_valid[0])assert(exact_tag[0]==exact_tag[1])
      else $fatal(1,"requant exact pair tag mismatch");
    if(write_request)assert(payload_index_q==write_req_q)else $fatal(1,"requant write prefetch tag mismatch");
    if(done_valid_o)assert(pair_issue_q==pair_retired_q)else $fatal(1,"requant done before arithmetic drain");
  end
`endif
endmodule
