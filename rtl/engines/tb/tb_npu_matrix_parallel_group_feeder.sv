`timescale 1ns/1ps
module tb_npu_matrix_parallel_group_feeder #(
  parameter int DATA_W=256, BANKS=16,
  parameter bit NATIVE=1,
  localparam int LANES=DATA_W/64, CLIENTS=LANES+1,
  localparam int BYTES=DATA_W/8, A_BEATS=(128+BYTES-1)/BYTES,
  localparam int TOTAL_BEATS=A_BEATS+1024/BYTES
);
  import npu_engine_pkg::*;
  import npu_matrix_parallel_pkg::*;
  logic clk=0,reset_n=0;
  always #2.5 clk=~clk;
  logic tv=0,tr,active,clear,dv,dr=0;
  logic [20:0] abase=0,bbase=0;
  logic [4:0] cols=16;
  logic [11:0] tag=0;
  logic [7:0] status;
  logic [47:0] fault;
  logic [63:0] progress;
  logic [511:0] result;
  parallel_step_t packet;
  parallel_result_t partial;
  logic packet_ready,partial_ready;
  logic mv,mr,rv,rr;
  logic [20:0] ma;
  logic [LANES-1:0] mask;
  logic [DATA_W-1:0] md;
  logic [2:0] ms;
  logic wide_ready,wide_rsp_valid,wide_rsp_ready;
  logic [2:0] wide_status;
  logic [DATA_W-1:0] wide_data;
  logic [LANES-1:0] lane_valid,lane_ready,lane_write,lane_rsp_valid,lane_rsp_ready;
  logic [LANES*21-1:0] lane_addr;
  logic [LANES*64-1:0] lane_data,lane_rsp_data;
  logic [LANES*8-1:0] lane_strb;
  logic [LANES*3-1:0] lane_status;
  logic [CLIENTS-1:0] reqv,reqr,reqw,rspv,rspr;
  logic [CLIENTS*21-1:0] reqa;
  logic [CLIENTS*64-1:0] reqd,rspd;
  logic [CLIENTS*8-1:0] reqs;
  logic [CLIENTS*3-1:0] rsps;
  logic host_valid=0;
  logic [20:0] host_addr=0;
  logic [63:0] host_data=0;
  logic stall=0,measure=0,physical,pending;
  logic [7:0] physical_count;
  integer cycles=0,response_index=0,inject=-1;
  integer requests=0,responses=0,max_lanes=0,word_reads=0,full_steps=0,first_step=0,last_step=0;
  integer max_pending=0,recycled_credits=0;
  integer stall_epoch=0;
  integer checks=0;
  longint signed expected[16],expected_sum;
  logic signed [31:0] activation_sum;
  // 每个任务从同一反压相位开始；A/B版本不能因前一任务提速而改用不同外部刺激。
  wire permit_req=!stall || (cycles-stall_epoch)%7!=0;
  wire permit_rsp=!stall || ((cycles-stall_epoch)%31>=9 && (cycles-stall_epoch)%5!=0);
  assign mr=wide_ready && permit_req;
  assign rv=wide_rsp_valid && permit_rsp;
  assign wide_rsp_ready=rr && permit_rsp;
  assign md=wide_data;
  assign ms=response_index==inject ? 3'd2 : wide_status;
  assign reqv={lane_valid,host_valid};assign reqw={lane_write,1'b1};
  assign reqa={lane_addr,host_addr};assign reqd={lane_data,host_data};assign reqs={lane_strb,8'hff};
  assign lane_ready=reqr[CLIENTS-1:1];assign lane_rsp_valid=rspv[CLIENTS-1:1];
  assign lane_rsp_data=rspd[CLIENTS*64-1:64];assign lane_status=rsps[CLIENTS*3-1:3];
  assign rspr={lane_rsp_ready,1'b1};
  logic native_ready,native_valid;
  logic [DATA_W-1:0] native_data;
  logic [2:0] native_status;
  npu_l1buf #(.CLIENTS(CLIENTS),.L1_BYTES(2*1024*1024),.BANKS(BANKS),
    .NATIVE_READ_ENABLE(NATIVE),.NATIVE_READ_DATA_W(DATA_W)) l1(
    .clk_i(clk),.reset_n,
    .native_req_valid_i(NATIVE && mv && permit_req),.native_req_ready_o(native_ready),
    .native_req_addr_i(ma),.native_req_mask_i(mask),
    .native_rsp_valid_o(native_valid),.native_rsp_ready_i(wide_rsp_ready),
    .native_rsp_data_o(native_data),.native_rsp_status_o(native_status),
    .req_valid_i(reqv),.req_ready_o(reqr),.req_write_i(reqw),
    .req_addr_i(reqa),.req_wdata_i(reqd),.req_wstrb_i(reqs),.rsp_valid_o(rspv),.rsp_ready_i(rspr),
    .rsp_rdata_o(rspd),.rsp_status_o(rsps),
    .panel_req_valid_i(1'b0),.panel_req_ready_o(),.panel_req_write_i(1'b0),
    .panel_req_b_only_i(1'b0),.panel_req_compact_a_i(1'b0),.panel_req_dtype_i(2'd0),
    .panel_req_a_base_i(21'd0),.panel_req_b_base_i(21'd0),.panel_req_c_base_i(21'd0),
    .panel_req_group_i(15'd0),.panel_req_pair_i(3'd0),.panel_req_wdata_i(1024'd0),
    .panel_rsp_valid_o(),.panel_rsp_ready_i(1'b0),.panel_rsp_rdata_o(),.panel_rsp_status_o(),
    .l1_idle_o(),.write_pending_o(),.panel_write_pending_o());
  if(!NATIVE)begin:g_generic
  npu_l1_wide_port #(.DATA_W(DATA_W),.READ_MASK_ENABLE(1)) wide(
    .clk_i(clk),.reset_n,.req_valid_i(mv && permit_req),.req_ready_o(wide_ready),
    .req_write_i(1'b0),.req_read_mask_i(mask),.req_addr_i(ma),.req_wdata_i({DATA_W{1'b0}}),.req_wstrb_i({(DATA_W/8){1'b0}}),
    .rsp_valid_o(wide_rsp_valid),.rsp_ready_i(wide_rsp_ready),.rsp_rdata_o(wide_data),.rsp_status_o(wide_status),
    .lane_req_valid_o(lane_valid),.lane_req_ready_i(lane_ready),.lane_req_write_o(lane_write),
    .lane_req_addr_o(lane_addr),.lane_req_wdata_o(lane_data),.lane_req_wstrb_o(lane_strb),
    .lane_rsp_valid_i(lane_rsp_valid),.lane_rsp_ready_o(lane_rsp_ready),
    .lane_rsp_rdata_i(lane_rsp_data),.lane_rsp_status_i(lane_status),.idle_o());
  end else begin:g_native
    assign lane_valid=0;assign lane_write=0;assign lane_addr=0;assign lane_data=0;assign lane_strb=0;assign lane_rsp_ready=0;
    assign wide_ready=native_ready;assign wide_rsp_valid=native_valid;
    assign wide_data=native_data;assign wide_status=native_status;
  end
  npu_matrix_parallel_group_feeder #(.DATA_W(DATA_W)) dut(
    .clk_i(clk),.reset_n,.task_valid_i(tv),.task_ready_o(tr),.a_base_i(abase),.b_base_i(bbase),
    .columns_i(cols),.tag_i(tag),.active_o(active),.array_clear_o(clear),
    .array_o(packet),.array_ready_i(packet_ready),.array_i(partial),.array_result_ready_o(partial_ready),
    .activation_sum_o(activation_sum),.done_valid_o(dv),.done_ready_i(dr),.done_status_o(status),.done_fault_addr_o(fault),
    .done_progress_o(progress),.result_o(result),
    .mem_req_valid_o(mv),.mem_req_ready_i(mr),.mem_req_addr_o(ma),.mem_req_mask_o(mask),
    .mem_rsp_valid_i(rv),.mem_rsp_ready_o(rr),.mem_rsp_data_i(md),.mem_rsp_status_i(ms));
  npu_reconfigurable_matrix_vector_array #(.PHYSICAL_PE_COUNT(128)) array(
    .clk_i(clk),.reset_n,.config_valid_i(1'b1),.topology_i(2'd2),.dtype_i(NPU_DTYPE_INT8),
    .w4a8_i(1'b1),.w6a8_i(1'b0),.operand_clear_i(clear),
    .a_valid_i(1'b0),.a_ready_o(),.a_empty_after_o(),.b_valid_i(1'b0),.b_ready_o(),.b_empty_after_o(),
    .a_root_operands_i(1024'd0),.b_root_operands_i(1024'd0),.accum_clear_i(clear),
    .accum_load_valid_i(1'b0),.accum_load_ready_o(),.accum_control_context_i(4'd0),.accum_read_context_i(4'd0),
    .accum_load_mask_i(16'd0),.accum_load_data_i(768'd0),.step_valid_i(1'b0),.step_ready_o(),
    .step_context_i(4'd0),.a_group_i(4'd0),.b_group_i(2'd0),.a_advance_i(1'b0),.b_advance_i(1'b0),
    .pe_enable_i(16'd0),.accums_o(),.physical_step_active_o(physical),.physical_active_pe_count_o(physical_count),
    .pipeline_pending_o(pending),.a_pop_o(),.b_pop_o(),.parallel_mode_i(active),.parallel_i(packet),
    .parallel_ready_o(packet_ready),.parallel_o(partial),.parallel_result_ready_i(partial_ready));
  always @(posedge clk)begin
    cycles<=cycles+1;
    if(measure)begin
      if(int'(dut.pending_q)>max_pending)max_pending=int'(dut.pending_q);
      if(dut.pending_q==8 && rv && rr && mv && mr)recycled_credits++;
      if(mv && mr)requests++;
      if(rv && rr)begin response_index<=response_index+1;responses++;end
      if(NATIVE)begin
        if($countones(l1.native_grant)>max_lanes)max_lanes=$countones(l1.native_grant);
        word_reads+=$countones(l1.native_grant);
      end else begin
        if($countones(lane_valid & lane_ready)>max_lanes)max_lanes=$countones(lane_valid & lane_ready);
        word_reads+=$countones(lane_valid & lane_ready);
      end
      if(physical && physical_count==128)begin
        if(full_steps==0)first_step=cycles;
        last_step=cycles;full_steps++;
      end
    end
    if(cycles>100000)$fatal(1,"parallel group timeout");
  end
  task automatic write_word(input logic [20:0] address,input logic [63:0] data);
    @(negedge clk);host_valid=1;host_addr=address;host_data=data;
    do @(posedge clk);while(!reqr[0]);
    @(negedge clk);host_valid=0;
    wait(rspv[0]);@(negedge clk);
    if(rsps[2:0]!=0)$fatal(1,"host L1 write failed");
  endtask
  function automatic integer aval(input integer g,k);return g==11 ? -128 : g==12 ? 127 : g==13 ? (k%2==0 ? -128 : 127) : (g*31+k*17)%256-128;endfunction
  function automatic integer bval(input integer g,k,c);return (g*13+k*7+c*11)%16-8;endfunction
  task automatic run_case(input integer g,n,failure,input bit with_stall,input integer offset);
    logic [63:0] word_value;
    integer started,needed;
    expected_sum=0;for(int k=0;k<128;k++)expected_sum+=longint'(aval(g,k));
    for(int c=0;c<16;c++)begin
      expected[c]=0;
      for(int k=0;k<128;k++)if(c<n)expected[c]+=longint'(aval(g,k))*longint'(bval(g,k,c));
    end
    abase=g==14 ? 21'h1fff80 : 21'h1000+21'(offset);
    bbase=g==15 ? 21'h1ffc00 : 21'h8000+21'(offset);
    for(int k=0;k<128;k+=8)begin
      word_value=0;for(int j=0;j<8;j++)word_value[j*8+:8]=8'(aval(g,k+j));
      write_word(abase+21'(k),word_value);
    end
    for(int k=0;k<128;k++)begin
      word_value=0;for(int c=0;c<16;c++)word_value[c*4+:4]=4'(bval(g,k,c));
      write_word(bbase+21'(k*8),word_value);
    end
    @(negedge clk);cols=5'(n);tag=12'(g);stall=with_stall;inject=failure;stall_epoch=cycles;
    requests=0;responses=0;response_index=0;max_lanes=0;word_reads=0;full_steps=0;
    max_pending=0;recycled_credits=0;measure=1;started=cycles;tv=1;
    do @(posedge clk);while(!tr);
    @(negedge clk);tv=0;
    wait(dv);@(negedge clk);
    if(failure<0)begin
      if(status!=0 || progress!=64'(n) || requests!=TOTAL_BEATS || responses!=TOTAL_BEATS || max_lanes!=LANES)
        $fatal(1,"group lifecycle status=%0d requests=%0d responses=%0d lanes=%0d",status,requests,responses,max_lanes);
      if(activation_sum!==32'(expected_sum))$fatal(1,"activation sum mismatch got=%0d expected=%0d",activation_sum,expected_sum);
      if(word_reads!=144)$fatal(1,"masked read fetched surplus words got=%0d",word_reads);
      for(int c=0;c<16;c++)if(result[c*32+:32]!==32'(expected[c]))
        $fatal(1,"group numeric g=%0d col=%0d got=%h expected=%h",g,c,result[c*32+:32],32'(expected[c]));
      if(n==16 && (full_steps!=2 || last_step-first_step!=1))$fatal(1,"1024-MAC burst not contiguous");
    end else begin
      needed=failure+1;
      if(status==0 || requests!=responses || requests<needed || packet.valid || pending)
        $fatal(1,"fault did not drain status=%0d issued=%0d returned=%0d",status,requests,responses);
      if(fault!=(failure<A_BEATS ? {27'd0,abase+21'(failure*BYTES)} : {27'd0,bbase+21'((failure-A_BEATS)*BYTES)}))
        $fatal(1,"fault address mismatch");
    end
    $display("MATRIX_PARALLEL_GROUP_CASE width=%0d banks=%0d g=%0d columns=%0d stall=%0d fault=%0d cycles=%0d read_beats=%0d lanes=%0d full_steps=%0d max_pending=%0d recycled_credits=%0d",DATA_W,BANKS,g,n,with_stall,failure,cycles-started,requests,max_lanes,full_steps,max_pending,recycled_credits);
    repeat(3)@(negedge clk);
    if(!dv)$fatal(1,"DONE not retained");
    dr=1;@(negedge clk);dr=0;measure=0;stall=0;checks++;
    repeat(3)@(negedge clk);
  endtask
  initial begin
    repeat(6)@(negedge clk);reset_n=1;repeat(6)@(negedge clk);
    run_case(0,16,-1,0,0);run_case(1,16,-1,1,8);
    run_case(2,1,-1,0,24);run_case(3,7,-1,1,0);run_case(4,15,-1,1,8);
    run_case(5,16,0,1,0);run_case(6,16,-1,0,0);
    run_case(7,16,A_BEATS,1,24);run_case(8,16,-1,1,0);
    run_case(9,16,TOTAL_BEATS-1,1,8);run_case(10,16,-1,0,0);
    run_case(11,16,-1,0,0);run_case(12,16,-1,1,8);run_case(13,1,-1,0,24);
    run_case(14,16,-1,1,0);run_case(15,16,-1,0,0);run_case(16,16,-1,1,504);
    $display("MATRIX_PARALLEL_GROUP_REAL_L1_PASS cases=%0d",checks);$finish;
  end
endmodule
