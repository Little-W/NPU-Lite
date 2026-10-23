// 整行Q31后处理流：一次加载至多256项到规范1R1W BRAM，连续执行两lane缩放，
// 最后按64-bit beat连续写回。输入/缩放中间值/输出均使用bank化RAM，无大型LUTRAM。
// 准入仍由 route_decode 限制：16..256 项、整输出 beat、连续且对齐的一行。
// 短向量、广播、步长及不允许的别名继续走原兼容控制器，不改变指令格式。
// QADD 的两个输入缩放及最终缩放共享两条 Q31 流水；QMUL/REQUANT 为一次通过。
// Q31 仍采用原 high-mul 与 POT 分步舍入，不等同于 Matrix 分组宽累加的一次 RNE。
module npu_complex_quant_stream (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [7:0]    opcode_i,
  input  logic [1:0]    src0_dtype_i,
  input  logic [1:0]    src1_dtype_i,
  input  logic [1:0]    dst_dtype_i,
  input  logic [20:0]   src0_base_i,
  input  logic [20:0]   src1_base_i,
  input  logic [20:0]   dst_base_i,
  input  logic [20:0]   qparams_base_i,
  input  logic [8:0]    length_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          write_intent_o,
  output logic [20:0]   write_intent_addr_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i
);
  import npu_engine_pkg::*;
  import npu_complex_quant_pair_pkg::*;
  localparam logic [31:0] QADD_MAGIC=32'h3144_4151,QMUL_MAGIC=32'h314c_4d51,QREQUANT_MAGIC=32'h3151_5251;
  typedef enum logic [2:0]{ST_IDLE,ST_QPARAM,ST_QCHECK,ST_LOAD,ST_COMPUTE,ST_WRITE,ST_DONE}state_t;
  state_t state_q;
  logic [7:0] status_q;
  logic qadd_mode,qmul_mode,requant_mode;
  logic [1:0] src0_dtype_q,src1_dtype_q,dst_dtype_q;
  logic [20:0] src0_base_q,src1_base_q,dst_base_q,qparams_base_q;
  logic [8:0] length_q;
  logic [31:0] qparam_q[0:15];
  logic [3:0] qparam_issue_q,qparam_rsp_q;
  logic [8:0] load_issue_q,load_rsp_q;
  logic [6:0] write_issue_q,write_rsp_q;
  logic [9:0] compute_issue_q,compute_rsp_q;
  logic [63:0] progress_q;
  logic [47:0] fault_addr_q;
  // 故障后停止新事务，但已向 L1 呈现且未握手的请求必须保持，最后排空全部响应。
  logic error_q,held_request_q;
  wire task_start=task_valid_i && task_ready_o;
  wire [9:0] row_elements={1'b0,length_q};
  logic [9:0] total_compute_ops;
  function automatic logic [7:0] source_beats(input logic [1:0] dtype,input logic [8:0] length);
    case(dtype)
      NPU_DTYPE_INT8:source_beats=8'((length+9'd7)>>3);
      NPU_DTYPE_INT16:source_beats=8'((length+9'd3)>>2);
      default:source_beats=8'((length+9'd1)>>1);
    endcase
  endfunction
  logic [7:0] src0_beats,src1_beats;
  logic [8:0] total_load_beats;
  wire [7:0] configured_src0_beats=source_beats(src0_dtype_q,length_q);
  wire [7:0] configured_src1_beats=(qadd_mode||qmul_mode) ? source_beats(src1_dtype_q,length_q) : 8'd0;
  wire [6:0] write_beats=dst_dtype_q==NPU_DTYPE_INT8 ? {1'b0,length_q[8:3]} : length_q[8:2];
  wire [8:0] load_issue_src1=load_issue_q-{1'b0,src0_beats};
  wire [8:0] load_rsp_src1=load_rsp_q-{1'b0,src0_beats};

  // 阶段和行内索引独立登记，避免 opcode→全局计数减法→RAM预取就绪长组合链。
  logic [1:0] issue_phase,next_phase;
  logic [7:0] element_q,last_element_q;
  wire [7:0] issue_element[0:1];
  logic [7:0] next_element;
  logic source_ready_q,issued_all_q;
  logic [9:0] source_count_q;
  logic [7:0] scaled1_ready_q;
  wire q31_req_valid=state_q==ST_COMPUTE && !issued_all_q && source_ready_q;
  wire last_element=element_q==last_element_q;
  wire last_pair=q31_req_valid && last_element && issue_phase==2;
  wire [9:0] next_count=compute_issue_q+(q31_req_valid ? 10'd2 : 10'd0);
  assign issue_element[0]=element_q;
  assign issue_element[1]=element_q+8'd1;
  always_comb begin
    next_phase=issue_phase;
    next_element=element_q;
    if(q31_req_valid)begin
      if(last_element)begin
        next_element=0;
        if(issue_phase!=2)next_phase=issue_phase+1'b1;
      end else next_element=element_q+8'd2;
    end
  end
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      issue_phase<=0;element_q<=0;last_element_q<=0;issued_all_q<=0;scaled1_ready_q<=0;
    end else if(task_start)begin
      issue_phase<=opcode_i==NPU_COMPLEX_ADD_RESCALE ? 2'd0 : 2'd2;
      element_q<=0;last_element_q<=length_i[7:0]-8'd2;issued_all_q<=0;scaled1_ready_q<=0;
    end else begin
      if(q31_req_valid)begin
        issue_phase<=next_phase;element_q<=next_element;
        if(last_pair)issued_all_q<=1;
      end
      // 仅计入先前已写入 scaled1 RAM 的 pair，严格遵守同步 RAM 的 read-first 语义。
      if(q31_rsp_valid_q && q31_rsp_tag_q[0][9:8]==1)scaled1_ready_q<=scaled1_ready_q+1'b1;
    end
  end
  wire [6:0] source0_read_addr=src0_dtype_q==NPU_DTYPE_INT8 ? {2'd0,next_element[7:3]} :
    src0_dtype_q==NPU_DTYPE_INT16 ? {1'b0,next_element[7:2]} : next_element[7:1];
  wire [6:0] source1_read_addr=src1_dtype_q==NPU_DTYPE_INT8 ? {2'd0,next_element[7:3]} :
    src1_dtype_q==NPU_DTYPE_INT16 ? {1'b0,next_element[7:2]} : next_element[7:1];
  // preload末拍只写非零word；同拍安全预读已经提交的word0，避免COMPUTE启动气泡。
  wire prime_source=state_q==ST_LOAD && response_fire && !error_q && l1_rsp_status_i==0 &&
    load_rsp_q+9'd1==total_load_beats && (src1_beats!=0 ? src1_beats>1 : src0_beats>1);
  wire compute_read=state_q==ST_COMPUTE && !issued_all_q && !last_pair;
  wire source_read=compute_read || prime_source;
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin source_ready_q<=0;source_count_q<=0;end
    else begin
      source_count_q<=next_count;
      // 同步RAM读同址写返回旧值，因此先证明对应scaled pair在前一拍已提交。
      source_ready_q<=prime_source || (compute_read && (!qadd_mode || next_phase!=2 ||
        scaled1_ready_q>{1'b0,next_element[7:1]}));
    end
  end
  wire [63:0] source0_data,source1_data,scaled0_data,scaled1_data;
  wire response_fire=l1_rsp_valid_i && l1_rsp_ready_o;
  wire request_fire=l1_req_valid_o && l1_req_ready_i;
  wire load_good=state_q==ST_LOAD && response_fire && !error_q && l1_rsp_status_i==0;
  npu_sync_sdp_ram #(.WIDTH(64),.DEPTH(128),.BLOCK_RAM(1)) u_source0(
    .clk_i,.write_valid_i(load_good && load_rsp_q<{1'b0,src0_beats}),
    .write_addr_i(load_rsp_q[6:0]),.write_data_i(l1_rsp_rdata_i),
    .read_valid_i(source_read),.read_addr_i(source0_read_addr),.read_data_o(source0_data));
  npu_sync_sdp_ram #(.WIDTH(64),.DEPTH(128),.BLOCK_RAM(1)) u_source1(
    .clk_i,.write_valid_i(load_good && load_rsp_q>={1'b0,src0_beats}),
    .write_addr_i(load_rsp_src1[6:0]),.write_data_i(l1_rsp_rdata_i),
    .read_valid_i(source_read),.read_addr_i(source1_read_addr),.read_data_o(source1_data));
  quant_pair_req_t pair_req[0:1];
  quant_pair_rsp_t pair_rsp[0:1];
  wire q31_rsp_valid_q;
  wire [9:0] q31_rsp_tag_q[0:1];
  wire signed [31:0] q31_rsp_result_q[0:1];
  for(genvar lane=0;lane<2;lane++)begin:g_pair_result
    assign q31_rsp_tag_q[lane]=pair_rsp[lane].tag;
    assign q31_rsp_result_q[lane]=pair_rsp[lane].value;
  end
  npu_sync_sdp_ram #(.WIDTH(64),.DEPTH(128),.BLOCK_RAM(1)) u_scaled0(
    .clk_i,.write_valid_i(q31_rsp_valid_q && q31_rsp_tag_q[0][9:8]==0),
    .write_addr_i(q31_rsp_tag_q[0][7:1]),.write_data_i({q31_rsp_result_q[1],q31_rsp_result_q[0]}),
    .read_valid_i(compute_read),.read_addr_i(next_element[7:1]),.read_data_o(scaled0_data));
  npu_sync_sdp_ram #(.WIDTH(64),.DEPTH(128),.BLOCK_RAM(1)) u_scaled1(
    .clk_i,.write_valid_i(q31_rsp_valid_q && q31_rsp_tag_q[0][9:8]==1),
    .write_addr_i(q31_rsp_tag_q[0][7:1]),.write_data_i({q31_rsp_result_q[1],q31_rsp_result_q[0]}),
    .read_valid_i(compute_read),.read_addr_i(next_element[7:1]),.read_data_o(scaled1_data));
  function automatic logic signed [31:0] unpack_element(input logic [63:0] word,
    input logic [1:0] dtype,input logic [7:0] index);
    case(dtype)
      NPU_DTYPE_INT8:unpack_element={{24{word[index[2:0]*8+7]}},word[index[2:0]*8+:8]};
      NPU_DTYPE_INT16:unpack_element={{16{word[index[1:0]*16+15]}},word[index[1:0]*16+:16]};
      default:unpack_element=word[index[0]*32+:32];
    endcase
  endfunction
  logic signed [31:0] issue_src0[0:1],issue_src1[0:1];
  always_comb begin
    for(integer lane=0;lane<2;lane++)begin
      issue_src0[lane]=unpack_element(source0_data,src0_dtype_q,issue_element[lane]);
      issue_src1[lane]=unpack_element(source1_data,src1_dtype_q,issue_element[lane]);
      pair_req[lane]='0;
      pair_req[lane].value=issue_src0[lane];
      pair_req[lane].multiplier=$signed(qparam_q[2]);pair_req[lane].shift=$signed(qparam_q[3][5:0]);
      pair_req[lane].tag={issue_phase,issue_element[lane]};
      pair_req[lane].center1=17'($signed(issue_src1[lane])+$signed(qparam_q[2]));
      if(qadd_mode)begin
        case(issue_phase)
          0:begin
            pair_req[lane].value=$signed(issue_src0[lane])+$signed(qparam_q[1]);
            pair_req[lane].multiplier=$signed(qparam_q[4]);pair_req[lane].shift=$signed(qparam_q[7][5:0]);
          end
          1:begin
            pair_req[lane].value=$signed(issue_src1[lane])+$signed(qparam_q[2]);
            pair_req[lane].multiplier=$signed(qparam_q[5]);pair_req[lane].shift=$signed(qparam_q[8][5:0]);
          end
          default:begin
            pair_req[lane].value=$signed(scaled0_data[lane*32+:32])+$signed(scaled1_data[lane*32+:32]);
            pair_req[lane].multiplier=$signed(qparam_q[6]);pair_req[lane].shift=$signed(qparam_q[9][5:0]);
          end
        endcase
        if(issue_phase!=2)pair_req[lane].left_shift=qparam_q[10][4:0];
      end else if(qmul_mode)begin
        pair_req[lane].value=$signed(issue_src0[lane])+$signed(qparam_q[1]);
        pair_req[lane].multiplier=$signed(qparam_q[4]);pair_req[lane].shift=$signed(qparam_q[5][5:0]);
      end
    end
  end
  npu_complex_quant_pair_pipeline u_pair(
    .clk_i,.reset_n,.enable_i(state_q==ST_COMPUTE),.valid_i(q31_req_valid),
    .qmul_i(qmul_mode),.req_i(pair_req),.valid_o(q31_rsp_valid_q),.rsp_o(pair_rsp));
  logic signed [32:0] q31_with_offset[0:1];
  logic signed [31:0] q31_clamped[0:1];
  always_comb begin
    for(integer lane=0;lane<2;lane++)begin
      q31_with_offset[lane]=$signed({q31_rsp_result_q[lane][31],q31_rsp_result_q[lane]})+
        $signed({qparam_q[qadd_mode||qmul_mode ? 3 : 1][31],qparam_q[qadd_mode||qmul_mode ? 3 : 1]});
      if(q31_with_offset[lane]<$signed(qparam_q[qadd_mode ? 11 : qmul_mode ? 6 : 4]))
        q31_clamped[lane]=$signed(qparam_q[qadd_mode ? 11 : qmul_mode ? 6 : 4]);
      else if(q31_with_offset[lane]>$signed(qparam_q[qadd_mode ? 12 : qmul_mode ? 7 : 5]))
        q31_clamped[lane]=$signed(qparam_q[qadd_mode ? 12 : qmul_mode ? 7 : 5]);
      else q31_clamped[lane]=q31_with_offset[lane][31:0];
    end
  end
  wire [31:0] code_pair=dst_dtype_q==NPU_DTYPE_INT8
    ? {16'd0,q31_clamped[1][7:0],q31_clamped[0][7:0]}
    : {q31_clamped[1][15:0],q31_clamped[0][15:0]};
  wire output_pair_write=q31_rsp_valid_q && q31_rsp_tag_q[0][9:8]==2;
  // 四个单写单读输出 bank 每拍可拼出一个 64-bit beat，不增加 L1 端口。
  wire [31:0] output_bank[0:3];
  logic write_payload_ready_q;
  logic [6:0] write_payload_index_q;
  wire write_request=state_q==ST_WRITE && (!error_q || held_request_q) &&
    write_issue_q<write_beats && write_payload_ready_q;
  wire [6:0] next_write=write_issue_q+(write_request && l1_req_ready_i ? 7'd1 : 7'd0);
  wire write_read=state_q==ST_WRITE && next_write<write_beats;
  wire [4:0] output_read_addr=dst_dtype_q==NPU_DTYPE_INT8 ? next_write[4:0] : next_write[5:1];
  for(genvar bank=0;bank<4;bank++)begin:g_output_bank
    npu_sync_sdp_ram #(.WIDTH(32),.DEPTH(32),.BLOCK_RAM(1)) u_codes(
      .clk_i,.write_valid_i(output_pair_write && q31_rsp_tag_q[0][2:1]==2'(bank)),
      .write_addr_i(q31_rsp_tag_q[0][7:3]),.write_data_i(code_pair),
      .read_valid_i(write_read),.read_addr_i(output_read_addr),.read_data_o(output_bank[bank]));
  end
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin write_payload_ready_q<=0;write_payload_index_q<=0;end
    else begin write_payload_ready_q<=write_read;write_payload_index_q<=next_write;end
  end
  wire [63:0] packed_output=dst_dtype_q==NPU_DTYPE_INT8
    ? {output_bank[3][15:0],output_bank[2][15:0],output_bank[1][15:0],output_bank[0][15:0]}
    : write_payload_index_q[0] ? {output_bank[3],output_bank[2]} : {output_bank[1],output_bank[0]};
  wire qparam_request=state_q==ST_QPARAM && (!error_q || held_request_q) && qparam_issue_q<8;
  wire load_request=state_q==ST_LOAD && (!error_q || held_request_q) && load_issue_q<total_load_beats;
  assign l1_req_valid_o=qparam_request || load_request || write_request;
  assign l1_req_write_o=write_request;
  assign l1_req_addr_o=qparam_request ? qparams_base_q+{15'd0,qparam_issue_q[2:0],3'd0} :
    load_request ? load_issue_q<{1'b0,src0_beats}
      ? src0_base_q+{9'd0,load_issue_q,3'd0} : src1_base_q+{9'd0,load_issue_src1,3'd0}
      : dst_base_q+{11'd0,write_issue_q,3'd0};
  assign l1_req_wdata_o=write_request ? packed_output : 64'd0;
  assign l1_req_wstrb_o=write_request ? 8'hff : 8'd0;
  assign l1_rsp_ready_o=state_q==ST_QPARAM || state_q==ST_LOAD || state_q==ST_WRITE;
  assign write_intent_o=l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o=l1_req_addr_o;
  wire blocked_request=l1_req_valid_o && !l1_req_ready_i;
  wire [4:0] qparam_issue_after={1'b0,qparam_issue_q}+{4'd0,request_fire};
  wire [4:0] qparam_rsp_after={1'b0,qparam_rsp_q}+{4'd0,response_fire};
  wire [9:0] load_issue_after={1'b0,load_issue_q}+{9'd0,request_fire};
  wire [9:0] load_rsp_after={1'b0,load_rsp_q}+{9'd0,response_fire};
  wire [7:0] write_issue_after={1'b0,write_issue_q}+{7'd0,request_fire};
  wire [7:0] write_rsp_after={1'b0,write_rsp_q}+{7'd0,response_fire};
  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic fits_signed_dtype(
    input logic signed [31:0] value,
    input logic [1:0] dtype
  );
    begin
      case (dtype)
        NPU_DTYPE_INT8:
          fits_signed_dtype = value[31:7] == {25{value[7]}};
        NPU_DTYPE_INT16:
          fits_signed_dtype = value[31:15] == {17{value[15]}};
        default:
          fits_signed_dtype = 1'b1;
      endcase
    end
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  function automatic logic fits_shifted_zero_point(
    input logic signed [31:0] value,
    input logic [1:0] dtype
  );
    begin
      case (dtype)
        NPU_DTYPE_INT8:
          fits_shifted_zero_point =
              (fits_signed_dtype(value, dtype) && value != -32'sd128) ||
              value == 32'sd128;
        NPU_DTYPE_INT16:
          fits_shifted_zero_point =
              (fits_signed_dtype(value, dtype) && value != -32'sd32768) ||
              value == 32'sd32768;
        default:
          fits_shifted_zero_point = 1'b0;
      endcase
    end
  endfunction

  wire qparams_valid =
      (qadd_mode && qparam_q[0] == QADD_MAGIC &&
       qparam_q[13] == 0 && qparam_q[14] == 0 && qparam_q[15] == 0 &&
       $signed(qparam_q[4]) >= 0 && $signed(qparam_q[5]) >= 0 &&
       $signed(qparam_q[6]) >= 0 &&
       $signed(qparam_q[7]) >= -31 && $signed(qparam_q[7]) <= 0 &&
       $signed(qparam_q[8]) >= -31 && $signed(qparam_q[8]) <= 0 &&
       $signed(qparam_q[9]) >= -31 && $signed(qparam_q[9]) <= 0 &&
       ($signed(qparam_q[7]) != 0 ||
        $signed(qparam_q[4]) <= 32'sh4000_0000) &&
       ($signed(qparam_q[8]) != 0 ||
        $signed(qparam_q[5]) <= 32'sh4000_0000) &&
       qparam_q[10] ==
          (src0_dtype_q == NPU_DTYPE_INT16 ? 32'd15 : 32'd20) &&
       fits_shifted_zero_point($signed(qparam_q[1]), src0_dtype_q) &&
       fits_shifted_zero_point($signed(qparam_q[2]), src0_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[3]), src0_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[11]), src0_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[12]), src0_dtype_q) &&
       $signed(qparam_q[11]) <= $signed(qparam_q[12])) ||
      (qmul_mode && qparam_q[0] == QMUL_MAGIC &&
       $signed(qparam_q[4]) >= 0 &&
       qparam_q[8] == 0 && qparam_q[9] == 0 && qparam_q[10] == 0 &&
       qparam_q[11] == 0 && qparam_q[12] == 0 && qparam_q[13] == 0 &&
       qparam_q[14] == 0 && qparam_q[15] == 0 &&
       $signed(qparam_q[5]) >= -31 &&
       (src0_dtype_q == NPU_DTYPE_INT8
          ? (fits_shifted_zero_point($signed(qparam_q[1]), src0_dtype_q) &&
             fits_shifted_zero_point($signed(qparam_q[2]), src0_dtype_q) &&
             fits_signed_dtype($signed(qparam_q[3]), src0_dtype_q) &&
             $signed(qparam_q[5]) <= 15)
          : (qparam_q[1] == 0 && qparam_q[2] == 0 &&
             qparam_q[3] == 0 && $signed(qparam_q[5]) <= 0)) &&
       fits_signed_dtype($signed(qparam_q[6]), src0_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[7]), src0_dtype_q) &&
       $signed(qparam_q[6]) <= $signed(qparam_q[7])) ||
      (requant_mode && qparam_q[0] == QREQUANT_MAGIC &&
       $signed(qparam_q[2]) >= 0 &&
       qparam_q[6] == 0 && qparam_q[7] == 0 && qparam_q[8] == 0 &&
       qparam_q[9] == 0 && qparam_q[10] == 0 && qparam_q[11] == 0 &&
       qparam_q[12] == 0 && qparam_q[13] == 0 && qparam_q[14] == 0 &&
       qparam_q[15] == 0 &&
       $signed(qparam_q[3]) >= -31 &&
       (src0_dtype_q == NPU_DTYPE_INT8
          ? $signed(qparam_q[3]) <= 23
          : src0_dtype_q == NPU_DTYPE_INT16
            ? $signed(qparam_q[3]) <= 15
            : $signed(qparam_q[3]) <= 0) &&
       fits_signed_dtype($signed(qparam_q[1]), dst_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[4]), dst_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[5]), dst_dtype_q) &&
       $signed(qparam_q[4]) <= $signed(qparam_q[5]));

  assign task_ready_o=state_q==ST_IDLE;
  assign done_valid_o=state_q==ST_DONE;
  assign done_status_o=status_q;assign done_fault_addr_o=fault_addr_q;assign done_progress_o=progress_q;
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      state_q<=ST_IDLE;qadd_mode<=0;qmul_mode<=0;requant_mode<=0;status_q<=0;
      total_compute_ops<=0;src0_beats<=0;src1_beats<=0;total_load_beats<=0;fault_addr_q<=0;progress_q<=0;error_q<=0;held_request_q<=0;
      src0_dtype_q<=0;src1_dtype_q<=0;dst_dtype_q<=0;
      src0_base_q<=0;src1_base_q<=0;dst_base_q<=0;qparams_base_q<=0;length_q<=0;
      qparam_issue_q<=0;qparam_rsp_q<=0;load_issue_q<=0;load_rsp_q<=0;
      write_issue_q<=0;write_rsp_q<=0;compute_issue_q<=0;compute_rsp_q<=0;
      for(integer word=0;word<16;word++)qparam_q[word]<=0;
    end else if(task_start)begin
      qadd_mode<=opcode_i==NPU_COMPLEX_ADD_RESCALE;
      qmul_mode<=opcode_i==NPU_COMPLEX_MUL_RESCALE;
      requant_mode<=opcode_i==NPU_COMPLEX_REQUANTIZE;
      src0_dtype_q<=src0_dtype_i;src1_dtype_q<=src1_dtype_i;dst_dtype_q<=dst_dtype_i;
      src0_base_q<=src0_base_i;src1_base_q<=src1_base_i;dst_base_q<=dst_base_i;qparams_base_q<=qparams_base_i;
      length_q<=length_i;status_q<=desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
      fault_addr_q<=0;progress_q<=0;error_q<=!desc_valid_i;held_request_q<=0;
      qparam_issue_q<=0;qparam_rsp_q<=0;load_issue_q<=0;load_rsp_q<=0;
      write_issue_q<=0;write_rsp_q<=0;compute_issue_q<=0;compute_rsp_q<=0;
      state_q<=desc_valid_i ? ST_QPARAM : ST_DONE;
    end else begin
      if(blocked_request)held_request_q<=1;
      else if(request_fire)held_request_q<=0;
      case(state_q)
        ST_QPARAM:begin
          if(request_fire)qparam_issue_q<=qparam_issue_q+1'b1;
          if(response_fire)begin
            qparam_rsp_q<=qparam_rsp_q+1'b1;
            if(l1_rsp_status_i!=0)begin
              if(!error_q)begin status_q<=memory_status_to_task(l1_rsp_status_i);
                fault_addr_q<={27'd0,qparams_base_q+{15'd0,qparam_rsp_q[2:0],3'd0}};end
              error_q<=1;
            end else if(!error_q)begin
              qparam_q[{qparam_rsp_q[2:0],1'b0}]<=l1_rsp_rdata_i[31:0];
              qparam_q[{qparam_rsp_q[2:0],1'b1}]<=l1_rsp_rdata_i[63:32];
            end
            if(error_q || l1_rsp_status_i!=0)begin
              if(qparam_rsp_after==qparam_issue_after && !blocked_request)state_q<=ST_DONE;
            end else if(qparam_rsp_after==8)state_q<=ST_QCHECK;
          end
        end
        ST_QCHECK:begin
          total_compute_ops<=qadd_mode ? row_elements+(row_elements<<1) : row_elements;
          src0_beats<=configured_src0_beats;src1_beats<=configured_src1_beats;
          total_load_beats<={1'b0,configured_src0_beats}+{1'b0,configured_src1_beats};
          if(!qparams_valid)begin status_q<=NPU_STATUS_BAD_DESC;fault_addr_q<={27'd0,qparams_base_q};state_q<=ST_DONE;end
          else begin load_issue_q<=0;load_rsp_q<=0;state_q<=ST_LOAD;end
        end
        ST_LOAD:begin
          if(request_fire)load_issue_q<=load_issue_q+1'b1;
          if(response_fire)begin
            load_rsp_q<=load_rsp_q+1'b1;
            if(l1_rsp_status_i!=0)begin
              if(!error_q)begin
                status_q<=memory_status_to_task(l1_rsp_status_i);
                fault_addr_q<=load_rsp_q<{1'b0,src0_beats}
                  ? {27'd0,src0_base_q+{9'd0,load_rsp_q,3'd0}}
                  : {27'd0,src1_base_q+{9'd0,load_rsp_src1,3'd0}};
              end
              error_q<=1;
            end
            if(error_q || l1_rsp_status_i!=0)begin
              if(load_rsp_after==load_issue_after && !blocked_request)state_q<=ST_DONE;
            end else if(load_rsp_after=={1'b0,total_load_beats})begin
              compute_issue_q<=0;compute_rsp_q<=0;state_q<=ST_COMPUTE;
            end
          end
        end
        ST_COMPUTE:begin
          if(q31_req_valid)compute_issue_q<=compute_issue_q+10'd2;
          if(q31_rsp_valid_q)begin
            compute_rsp_q<=compute_rsp_q+10'd2;
            if(compute_rsp_q+10'd2==total_compute_ops)begin
              write_issue_q<=0;write_rsp_q<=0;state_q<=ST_WRITE;
            end
          end
        end
        ST_WRITE:begin
          if(request_fire)write_issue_q<=write_issue_q+1'b1;
          if(response_fire)begin
            write_rsp_q<=write_rsp_q+1'b1;
            if(l1_rsp_status_i!=0)begin
              if(!error_q)begin status_q<=memory_status_to_task(l1_rsp_status_i);
                fault_addr_q<={27'd0,dst_base_q+{11'd0,write_rsp_q,3'd0}};end
              error_q<=1;
            end else if(!error_q)progress_q<=progress_q+(dst_dtype_q==NPU_DTYPE_INT8 ? 64'd8 : 64'd4);
            if(error_q || l1_rsp_status_i!=0)begin
              if(write_rsp_after==write_issue_after && !blocked_request)state_q<=ST_DONE;
            end else if(write_rsp_after=={1'b0,write_beats})state_q<=ST_DONE;
          end
        end
        ST_DONE:if(done_ready_i)state_q<=ST_IDLE;
        default:begin end
      endcase
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n)begin
    if(q31_req_valid)assert(source_count_q==compute_issue_q)else $fatal(1,"Q31 source prefetch tag mismatch");
    if(write_request)assert(write_payload_index_q==write_issue_q)else $fatal(1,"Q31 write prefetch tag mismatch");
  end
`endif
endmodule
