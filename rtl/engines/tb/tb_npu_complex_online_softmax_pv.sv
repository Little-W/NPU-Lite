module tb_npu_complex_online_softmax_pv #(
  parameter int LANES=4,
  parameter bit SHARED_FMA = 1'b0,
  parameter bit NATIVE_FMA_FAST_PATH = 1'b0,
  parameter int unsigned SHARED_FMA_PIPELINES = 2,
  parameter bit WEIGHT_STREAM = 1'b1,
  parameter bit VALUE_STREAM = 1'b1,
  parameter bit OVERLAP_PREPARE = 1'b1,
  parameter bit EARLY_VALUE = 1'b1,
  parameter bit PIPELINE_ROWS = 1'b1,
  parameter bit CONTINUOUS_ROWS = 1'b1,
  parameter bit ISOLATE_TASK_STALL_PHASE = 1'b0
);
  import npu_engine_pkg::*;
  // Literal independent IEEE-754 oracles, not DUT conversion helpers.
  localparam logic signed [15:0] INTAKE_CODES [0:7] = '{16'h0000,16'h0001,16'hffff,16'h7fff,16'h8000,16'h000f,16'hff01,16'h1000};
  localparam logic [5:0] INTAKE_EXP [0:3] = '{6'd32,6'd61,6'd0,6'd31};
  localparam logic [31:0] INTAKE_ORACLE [0:3][0:7] = '{
    '{32'h00000000,32'h2f800000,32'haf800000,32'h36fffe00,32'hb7000000,32'h31700000,32'hb37f0000,32'h35800000},
    '{32'h00000000,32'h3e000000,32'hbe000000,32'h457ffe00,32'hc5800000,32'h3ff00000,32'hc1ff0000,32'h44000000},
    '{32'h00000000,32'h3f800000,32'hbf800000,32'h46fffe00,32'hc7000000,32'h41700000,32'hc37f0000,32'h45800000},
    '{32'h00000000,32'h4f000000,32'hcf000000,32'h567ffe00,32'hd6800000,32'h50f00000,32'hd2ff0000,32'h55000000}
  };
  integer intake_exponent, intake_offset;


  logic clk, reset_n;
  logic task_valid, task_ready, desc_valid;
  logic [19:0] src0_base, src1_base, dst_base;
  logic [7:0] length, valid_length;
  logic [1:0] stats_mode;
  logic       int16_mode;
  logic [3:0] score_exponent;
  logic [5:0] value_exponent;
  logic math_req_valid, math_req_ready;
  logic raw_math_ready,block_next_sum=0;
  wire math_permit=!block_next_sum || !dut.sum_active;
  assign math_req_ready=raw_math_ready && math_permit;
  logic raw_math_rsp_valid,raw_math_rsp_ready,hold_sum_response=0;
  integer sum_response_hold_cycles=0;
  assign math_rsp_valid=raw_math_rsp_valid && sum_response_hold_cycles==0;
  assign raw_math_rsp_ready=math_rsp_ready && sum_response_hold_cycles==0;
  always @(posedge clk)
    if(!reset_n)sum_response_hold_cycles<=0;
    else if(hold_sum_response && dut.sum_active && math_req_valid && math_req_ready)
      sum_response_hold_cycles<=140;
    else if(sum_response_hold_cycles>0)sum_response_hold_cycles<=sum_response_hold_cycles-1;
  logic wide_req_valid,wide_req_ready,wide_rsp_valid,wide_rsp_ready;
  logic [20:0] wide_req_addr;
  logic [127:0] wide_rsp_data,wide_snapshot;
  logic [2:0] wide_rsp_status;
  logic wide_fifo_valid,wide_fifo_ready;
  logic [194:0] wide_head;
  longint unsigned wide_clock_q;
  integer wide_accepts,wide_returns;
  wire wide_allow=!memory_stall_mode || wide_clock_q%7!=2;
  wire wide_response_allow=!memory_stall_mode || wide_clock_q%11>=3;
  assign wide_req_ready=wide_fifo_ready && wide_allow;
  assign wide_rsp_valid=wide_fifo_valid && wide_clock_q>=wide_head[194:131] && wide_response_allow;
  assign {wide_rsp_status,wide_rsp_data}=wide_head[130:0];
  always_comb begin
    wide_snapshot=0;
    for(integer b=0;b<16;b++)
      if(wide_req_valid && wide_req_addr+b<65536)wide_snapshot[b*8+:8]=l1.mem[wide_req_addr+b];
  end
  npu_sync_fifo #(.WIDTH(195),.DEPTH(16),.CUT_READY(1),.REGISTER_STORAGE(1)) wide_responses(
    .clk_i(clk),.reset_n,.clear_i(1'b0),
    .s_valid_i(wide_req_valid && wide_allow),.s_ready_o(wide_fifo_ready),
    .s_data_i({wide_clock_q+64'd4,(inject_fault && wide_req_addr==fault_target) ? 3'd2 : 3'd0,wide_snapshot}),
    .m_valid_o(wide_fifo_valid),.m_ready_i(wide_rsp_valid && wide_rsp_ready),.m_data_o(wide_head),.empty_after_o());
  always_ff @(posedge clk or negedge reset_n)
    if(!reset_n)begin wide_clock_q<=0;wide_accepts<=0;wide_returns<=0;end
    else begin
      wide_clock_q<=wide_clock_q+1'b1;
      if(wide_req_valid && wide_req_ready)wide_accepts<=wide_accepts+1;
      if(wide_rsp_valid && wide_rsp_ready)wide_returns<=wide_returns+1;
    end

  logic [3:0] math_operation;
  logic [31:0] math_operand0, math_operand1, math_result;
  logic math_rsp_valid, math_rsp_ready;
  logic alu_req_valid, alu_req_ready;
  logic [1:0] alu_operation;
  logic [31:0] alu_operand0, alu_operand1;
  logic alu_rsp_valid, alu_rsp_ready;
  logic fma_req_valid, fma_req_ready;
  logic fma_rsp_valid, fma_rsp_ready;
  logic [63:0] fma_rsp_result;
  logic [LANES-1:0] unused_ext_fma_req_valid, unused_ext_fma_rsp_ready;
  logic [LANES*64-1:0] unused_ext_fma_req_a, unused_ext_fma_req_b;
  logic [LANES*64-1:0] unused_ext_fma_req_c, unused_ext_fma_rsp_result;
  logic [LANES*6-1:0] unused_ext_fma_req_tag, unused_ext_fma_rsp_tag;
  logic done_valid, done_ready;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;
  logic write_intent;
  logic [19:0] write_intent_addr;
  logic req_valid, req_ready, req_write;
  logic [19:0] req_addr;
  logic [63:0] req_wdata;
  logic [7:0] req_wstrb;
  logic rsp_valid, rsp_ready;
  logic [63:0] rsp_rdata;
  logic [2:0] rsp_status, memory_rsp_status;
  logic inject_fault, fault_pending;
  integer fault_row=0;
  integer fault_byte_offset=0;
  logic hold_on_fault=0;
  integer hold_vector_cycles=0;
  wire [19:0] fault_target=src1_base+
      (int16_mode ? 20'(fault_row*128) : 20'(fault_row*256))+20'(fault_byte_offset);
  always @(posedge clk)
    if(!reset_n)hold_vector_cycles<=0;
    else if(inject_fault && hold_on_fault && ((req_valid && req_ready && req_addr==fault_target) ||
        (wide_req_valid && wide_req_ready && wide_req_addr==fault_target)))
      hold_vector_cycles<=80;
    else if(hold_vector_cycles>0)hold_vector_cycles<=hold_vector_cycles-1;
  logic fault_tag_valid,fault_tag_ready;
  // 故障随已接受请求排队，不能用最近一次请求的地址代替响应归属。
  npu_sync_fifo #(.WIDTH(1),.DEPTH(16),.REGISTER_STORAGE(1)) fault_tags(
    .clk_i(clk),.reset_n,.clear_i(1'b0),
    .s_valid_i(req_valid && req_ready),.s_ready_o(fault_tag_ready),
    .s_data_i(inject_fault && !req_write && req_addr==fault_target),
    .m_valid_o(fault_tag_valid),.m_ready_i(rsp_valid && rsp_ready),
    .m_data_o(fault_pending),.empty_after_o());
  logic [7:0] expected_status;
  integer math_accepted, math_retired;
  assign rsp_status = fault_pending ? 3'd2 : memory_rsp_status;
  always @(posedge clk) begin
    if(!reset_n) begin math_accepted <= 0; math_retired <= 0; end
    else begin
      if(req_valid && req_ready)assert(fault_tag_ready) else $fatal(1,"fault tag overflow");
      if(rsp_valid)assert(fault_tag_valid) else $fatal(1,"response without request tag");
      if(math_req_valid && math_req_ready) math_accepted <= math_accepted+1;
      if(math_rsp_valid && math_rsp_ready) math_retired <= math_retired+1;
    end
  end
  logic memory_stall_mode;
  logic blocked_request_q = 1'b0;
  integer blocked_cycles = 0;
  logic [92:0] held_request_q;
  always @(posedge clk) begin
    if (!reset_n) blocked_request_q <= 1'b0;
    else begin
      if (blocked_request_q)
        assert(req_valid && {req_write,req_addr,req_wdata,req_wstrb} == held_request_q)
          else $fatal(1, "online request changed under memory backpressure");
      if(req_valid && !req_ready) blocked_cycles++;
      blocked_request_q <= req_valid && !req_ready;
      if(req_valid && !req_ready)
        held_request_q <= {req_write,req_addr,req_wdata,req_wstrb};
    end
  end
  integer index;
  integer vector_fma_ops=0, cancellation_ops;
  npu_online_pv_activity_monitor #(.LANES(LANES)) u_activity (
    .clk_i(clk),.reset_n,.task_valid_i(task_valid),.task_ready_i(task_ready),
    .done_valid_i(done_valid),.done_ready_i(done_ready),.mode_i(stats_mode),
    .length_i(length),.valid_length_i(valid_length),.int16_i(int16_mode),.status_i(done_status),
    .issue_i(dut.vec_issue_fire),.retire_i(dut.vec_retire_fire),
    .raw_wait_i(dut.vec_operands_eligible && !dut.numerator_operand_ready),
    .input_stall_i(dut.vec_fma_issue && !dut.vec_fma_all_ready),
    .issue_slot_i(dut.vector_base_q[5:$clog2(LANES)]),
    .retire_slot_i(dut.vec_fma_m_tag[0][5:$clog2(LANES)]));
  always @(posedge clk) if(reset_n && dut.vec_fma_issue && dut.vec_fma_all_ready)
    vector_fma_ops <= vector_fma_ops+LANES;
  integer launch_cycles;
  integer launch_reads;
  integer launch_math_cycles;
  integer launch_read_cycles;
  logic [63:0] write_digest;
  integer write_count;
  always @(posedge clk) begin
    if(!reset_n || (task_valid && task_ready))begin
      write_digest=64'hcbf29ce484222325;write_count=0;
    end else begin
      if(req_valid && req_ready && req_write)begin
        if($test$plusargs("trace-writes"))
          $display("ONLINE_PV_RETIRE_WORD addr=%h data=%h strb=%h",req_addr,req_wdata,req_wstrb);
        write_digest=(write_digest ^ {44'd0,req_addr})*64'h100000001b3;
        write_digest=(write_digest ^ req_wdata)*64'h100000001b3;
        write_digest=(write_digest ^ {56'd0,req_wstrb})*64'h100000001b3;
        write_count++;
      end
      if(done_valid && done_ready)
        $display("ONLINE_PV_RETIRE_DIGEST mode=%0d length=%0d valid=%0d int16=%0d status=%0d fault=%h progress=%0d writes=%0d digest=%h",
          stats_mode,length,valid_length,int16_mode,done_status,done_fault_addr,done_progress,write_count,write_digest);
    end
  end

  logic [LANES-1:0] ext_req_ready, ext_rsp_valid;
  npu_complex_online_softmax_pv #(
    .LANES(LANES),.EXTERNAL_FMA_MASK(SHARED_FMA ? {LANES{1'b1}} : {LANES{1'b0}}),
    .ENABLE_WEIGHT_STREAM(WEIGHT_STREAM),.ENABLE_VALUE_STREAM(VALUE_STREAM),
    .OVERLAP_VALUE_PREPARE(OVERLAP_PREPARE),.PREFETCH_VALUE_DURING_VECTOR(EARLY_VALUE),.PIPELINE_SCORE_ROWS(PIPELINE_ROWS),.CONTINUOUS_SCORE_ROWS(CONTINUOUS_ROWS)
  ) dut (
    .wide_req_valid_o(wide_req_valid),.wide_req_ready_i(wide_req_ready),.wide_req_addr_o(wide_req_addr),
    .wide_rsp_valid_i(wide_rsp_valid),.wide_rsp_ready_o(wide_rsp_ready),
    .wide_rsp_data_i(wide_rsp_data),.wide_rsp_status_i(wide_rsp_status),
    .clk_i(clk), .reset_n(reset_n),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .desc_valid_i(desc_valid), .src0_base_i(src0_base),
    .src1_base_i(src1_base), .dst_base_i(dst_base),
    .length_i(length), .valid_length_i(valid_length),
    .stats_mode_i(stats_mode),
    .int16_mode_i(int16_mode), .score_exponent_i(score_exponent),
    .value_exponent_i(value_exponent),
    .fma_req_valid_o(unused_ext_fma_req_valid),
    .fma_req_ready_i(ext_req_ready),
    .fma_req_a_o(unused_ext_fma_req_a),
    .fma_req_b_o(unused_ext_fma_req_b),
    .fma_req_c_o(unused_ext_fma_req_c),
    .fma_req_tag_o(unused_ext_fma_req_tag),
    .fma_rsp_valid_i(ext_rsp_valid), .fma_rsp_ready_o(unused_ext_fma_rsp_ready),
    .fma_rsp_result_i(unused_ext_fma_rsp_result), .fma_rsp_tag_i(unused_ext_fma_rsp_tag),
    .math_req_valid_o(math_req_valid), .math_req_ready_i(math_req_ready),
    .math_operation_o(math_operation), .math_operand0_o(math_operand0),
    .math_operand1_o(math_operand1), .math_rsp_valid_i(math_rsp_valid),
    .math_rsp_ready_o(math_rsp_ready), .math_result_i(math_result),
    .done_valid_o(done_valid), .done_ready_i(done_ready),
    .done_status_o(done_status), .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress), .write_intent_o(write_intent),
    .write_intent_addr_o(write_intent_addr),
    .l1_req_valid_o(req_valid), .l1_req_ready_i(req_ready),
    .l1_req_write_o(req_write), .l1_req_addr_o(req_addr),
    .l1_req_wdata_o(req_wdata), .l1_req_wstrb_o(req_wstrb),
    .l1_rsp_valid_i(rsp_valid), .l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_rdata), .l1_rsp_status_i(rsp_status)
  );

  // Production-like four logical lanes on two physical FMA pipelines.
  // The scalar recipe remains separate in this leaf test; full-fabric timing is separate.
  generate if (SHARED_FMA) begin : g_shared_vector_fma
    logic [1:0] p_valid, p_ready, r_valid, r_ready, physical_ready;
    logic [1:0] raw_valid,raw_ready;
    assign r_valid=raw_valid & {2{hold_vector_cycles==0}};
    assign raw_ready=r_ready & {2{hold_vector_cycles==0}};
    logic [127:0] p_a, p_b, p_c, r_result;
    logic [45:0] p_tag, r_tag;
    logic [7:0] phase_q=0;
    always @(posedge clk)
      if(!reset_n || (ISOLATE_TASK_STALL_PHASE && task_valid && task_ready))phase_q<=0;
      else phase_q<=phase_q+1'b1;
    wire permit_issue = !memory_stall_mode || (phase_q[2:0] != 3 && phase_q[2:0] != 4);
    assign p_ready = physical_ready & {2{permit_issue}};
    npu_complex_fma_pair_share #(.LOGICAL_LANES(LANES),.PHYSICAL_PIPELINES(SHARED_FMA_PIPELINES),
      .NATIVE_INPUT_FAST_PATH(NATIVE_FMA_FAST_PATH)) u_share (
      .clk_i(clk), .reset_n, .clear_i(!task_valid && task_ready),
      .s_valid_i(unused_ext_fma_req_valid), .s_ready_o(ext_req_ready),
      .s_a_i(unused_ext_fma_req_a), .s_b_i(unused_ext_fma_req_b),
      .s_c_i(unused_ext_fma_req_c), .s_tag_i(unused_ext_fma_req_tag),
      .m_valid_o(ext_rsp_valid), .m_ready_i(unused_ext_fma_rsp_ready),
      .m_result_o(unused_ext_fma_rsp_result), .m_tag_o(unused_ext_fma_rsp_tag),
      .p_valid_o(p_valid), .p_ready_i(p_ready),
      .p_a_o(p_a), .p_b_o(p_b), .p_c_o(p_c), .p_tag_o(p_tag),
      .r_valid_i(r_valid), .r_ready_o(r_ready), .r_result_i(r_result), .r_tag_i(r_tag)
    );
    for(genvar lane=0;lane<2;lane++) begin : g_physical
      npu_mixed_fma_pipeline #(.TAG_WIDTH(23),.NATIVE_INPUT_FAST_PATH(NATIVE_FMA_FAST_PATH)) u_fma (
        .clk_i(clk), .reset_n, .clear_i(!task_valid && task_ready),
        .s_valid_i(p_valid[lane]), .s_ready_o(physical_ready[lane]), .s_fp16_i(1'b0),
        .s_a_i(p_a[lane*64+:64]), .s_b_i(p_b[lane*64+:64]), .s_c_i(p_c[lane*64+:64]),
        .s_a_i32_i(1'b0), .s_a_fraction_bits_i(5'd0), .s_tag_i(p_tag[lane*23+:23]),
        .m_valid_o(raw_valid[lane]), .m_ready_i(raw_ready[lane]),
        .m_result_o(r_result[lane*64+:64]), .m_tag_o(r_tag[lane*23+:23])
      );
    end
  end else begin : g_private_vector_fma
    assign ext_req_ready='0;
    assign ext_rsp_valid='0;
    assign unused_ext_fma_rsp_result='0;
    assign unused_ext_fma_rsp_tag='0;
  end endgenerate

  npu_complex_math_dispatch shared_math_seq (
    .clk_i(clk), .reset_n(reset_n),
    .req_valid_i(math_req_valid && math_permit), .req_ready_o(raw_math_ready),
    .operation_i(math_operation), .operand0_i(math_operand0),
    .operand1_i(math_operand1), .rsp_valid_o(raw_math_rsp_valid),
    .rsp_ready_i(raw_math_rsp_ready), .result_o(math_result),
    .alu_req_valid_o(alu_req_valid), .alu_req_ready_i(alu_req_ready),
    .alu_operation_o(alu_operation), .alu_operand0_o(alu_operand0),
    .alu_operand1_o(alu_operand1), .alu_rsp_valid_i(alu_rsp_valid),
    .alu_rsp_ready_o(alu_rsp_ready), .alu_rsp_result_i(fma_rsp_result[31:0])
  );
  assign alu_req_ready = fma_req_ready;
  assign alu_rsp_valid = fma_rsp_valid;
  assign fma_rsp_ready = alu_rsp_ready;
  assign fma_req_valid = alu_req_valid;
  npu_mixed_fma_pipeline #(.TAG_WIDTH(1),.NATIVE_INPUT_FAST_PATH(NATIVE_FMA_FAST_PATH)) shared_scalar_fma (
    .clk_i(clk), .reset_n(reset_n), .clear_i(!task_valid && task_ready),
    .s_valid_i(fma_req_valid), .s_ready_o(fma_req_ready), .s_fp16_i(1'b0),
    .s_a_i({32'd0, alu_operand0}),
    .s_b_i({32'd0, alu_operation == 2'd2
        ? alu_operand1 : 32'h3f80_0000}),
    .s_c_i({32'd0, alu_operation == 2'd2 ? 32'd0 :
        (alu_operation == 2'd1
          ? {~alu_operand1[31], alu_operand1[30:0]} : alu_operand1)}),
    .s_a_i32_i(1'b0), .s_a_fraction_bits_i(5'd0), .s_tag_i(1'b0),
    .m_valid_o(fma_rsp_valid), .m_ready_i(fma_rsp_ready),
    .m_result_o(fma_rsp_result), .m_tag_o()
  );

  npu_pipelined_memory_model #(
    .ADDR_W(20), .MEM_BYTES(65536), .QUEUE_DEPTH(16), .RESPONSE_LATENCY(2)
  ) l1 (
    // 性能A/B可让每项任务从同一反压相位开始；默认保留连续任务的全局反压覆盖。
    .clk_i(clk), .reset_n(reset_n &&
        !(ISOLATE_TASK_STALL_PHASE && task_valid && task_ready)),
    .stall_mode_i(memory_stall_mode),
    .req_valid_i(req_valid), .req_ready_o(req_ready),
    .req_write_i(req_write), .req_addr_i(req_addr),
    .req_wdata_i(req_wdata), .req_wstrb_i(req_wstrb),
    .rsp_valid_o(rsp_valid), .rsp_ready_i(rsp_ready),
    .rsp_rdata_o(rsp_rdata), .rsp_status_o(memory_rsp_status)
  );

  always #5 clk = ~clk;

  task automatic put32(input integer addr, input logic [31:0] value);
    begin
      l1.mem[addr] = value[7:0];
      l1.mem[addr + 1] = value[15:8];
      l1.mem[addr + 2] = value[23:16];
      l1.mem[addr + 3] = value[31:24];
    end
  endtask

  task automatic put16(input integer addr, input logic signed [15:0] value);
    begin
      l1.mem[addr] = value[7:0];
      l1.mem[addr + 1] = value[15:8];
    end
  endtask

  function automatic logic [31:0] get32(input integer addr);
    get32 = {l1.mem[addr + 3], l1.mem[addr + 2],
             l1.mem[addr + 1], l1.mem[addr]};
  endfunction

  task automatic launch(input logic [1:0] mode);
    integer local_cycles;
    integer local_reads;
    integer local_math_cycles;
    integer local_read_cycles;
    begin
      @(negedge clk);
      stats_mode = mode;
      if(ISOLATE_TASK_STALL_PHASE && l1.count_q!=0)
        $fatal(1,"cannot reset memory timing while responses remain");
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      local_cycles = 0;
      local_reads = 0;
      local_math_cycles = 0;
      local_read_cycles = 0;
      while (!done_valid) begin
        @(posedge clk);
        local_cycles = local_cycles + 1;
        if ((req_valid && req_ready) || (wide_req_valid && wide_req_ready))
          local_reads = local_reads + 1;
        if (dut.state_q == 4'd3 || dut.state_q == 4'd4 ||
            (dut.state_q >= 4'd7 && dut.state_q <= 4'd10))
          local_math_cycles = local_math_cycles + 1;
        if (dut.state_q == 4'd1 || dut.state_q == 4'd2)
          local_read_cycles = local_read_cycles + 1;
      end
      launch_cycles = local_cycles;
      launch_reads = local_reads;
      launch_math_cycles = local_math_cycles;
      launch_read_cycles = local_read_cycles;
      assert(wide_accepts==wide_returns && !wide_fifo_valid)
        else $fatal(1,"PV completed before wide memory response drain");
      if (done_status != expected_status || (expected_status == NPU_STATUS_SUCCESS && done_fault_addr != 0))
        $fatal(1, "online status=%0d fault=%h progress=%0d",
               done_status, done_fault_addr, done_progress);
      $display("ONLINE_SOFTMAX_PROFILE lanes=%0d mode=%0d length=%0d valid=%0d cycles=%0d l1_requests=%0d compute_cycles=%0d read_cycles=%0d",
               LANES, mode, length, valid_length, launch_cycles, launch_reads,
               launch_math_cycles, launch_read_cycles);
      @(posedge clk);
    end
  endtask

  task automatic reset_online_state;
    begin
      @(negedge clk);
      reset_n = 1'b0;
      repeat (2) @(posedge clk);
      reset_n = 1'b1;
      @(posedge clk);
    end
  endtask

  initial begin
    inject_fault=0;expected_status=NPU_STATUS_SUCCESS;
    memory_stall_mode = $test$plusargs("stall");
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    desc_valid = 1'b1;
    done_ready = 1'b1;
    src0_base = 20'h1000;
    src1_base = 20'h2000;
    dst_base = 20'h8000;
    length = 8'd2;
    valid_length = length;
    stats_mode = 2'd0;
    int16_mode = 1'b0;
    score_exponent = 4'd0;
    value_exponent = 6'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    put32('h1000, 32'h0000_0000);
    put32('h1004, 32'h3f80_0000); // scores 0 and 1
    for (index = 0; index < 64; index = index + 1) begin
      put32('h2000 + index * 4, 32'h3f80_0000); // V row 0 = 1
      put32('h2100 + index * 4, 32'h4000_0000); // V row 1 = 2
    end

    launch(2'd0);
    if (launch_reads > 132)
      $fatal(1, "FP32 word reuse did not reduce INIT requests: %0d",
             launch_reads);
    if (get32('h8000) != 32'h4f53_5056 || get32('h800c) == 0)
      $fatal(1, "INIT state record was not committed");
    $display("ONLINE_SOFTMAX_STATE max=%h sum=%h num0=%h num1=%h",
             get32('h8008), get32('h800c), get32('h8010), get32('h8014));

    // Update the same two-score chunk once more before normalization.  The
    // previous numerator vector is contiguous FP32 and two lanes share one
    // 64-bit L1 word; this path exposes duplicate-word reads in the baseline.
    launch(2'd1);
    if (launch_reads > 167)
      $fatal(1, "FP32 UPDATE numerator beat reuse regressed: %0d",
             launch_reads);
    launch(2'd2);
    if (launch_reads > 98)
      $fatal(1, "FP32 FINAL numerator beat reuse regressed: %0d",
             launch_reads);
    if (get32('h8010) == 0 || get32('h800c) == 0)
      $fatal(1, "FINAL normalized state is empty");
    if (get32('h8010) < 32'h3fdc_28f6 ||
        get32('h8010) > 32'h3fde_b852)
      $fatal(1, "FP32 PV output is outside expected 1.72..1.74 range: %h",
             get32('h8010));

    // Compact fixed-point path: scores and values are signed INT16 codes
    // with power-of-two scale metadata.  The values rows are 128 bytes apart
    // and the score row uses the 16-byte packed stride.
    reset_online_state();
    int16_mode = 1'b1;
    score_exponent = 4'd0;
    value_exponent = 6'd0;
    src0_base = 20'h3000;
    src1_base = 20'h4000;
    dst_base = 20'h9000;
    put16('h3000, 16'sd0);
    put16('h3002, 16'sd1);
    for (index = 0; index < 64; index = index + 1) begin
      put16('h4000 + index * 2, 16'sd1);
      put16('h4080 + index * 2, 16'sd2);
    end
    launch(2'd0);
    if (launch_reads > 100)
      $fatal(1, "INT16 word reuse did not reduce INIT requests: %0d",
             launch_reads);
    launch(2'd2);
    if (get32('h9010) == 0 || done_progress != 64)
      $fatal(1, "INT16 FINAL normalized state is empty progress=%0d",
             done_progress);
    if (get32('h9010) < 32'h3fdc_28f6 ||
        get32('h9010) > 32'h3fde_b852)
      $fatal(1, "INT16 PV output is outside expected 1.72..1.74 range: %h",
             get32('h9010));

    // A tail chunk may occupy the full packed row while only the first
    // valid_length entries belong to the logical history.  The final entry
    // below is deliberately garbage; it must not affect the state update.
    reset_online_state();
    int16_mode = 1'b1;
    src0_base = 20'h6000;
    src1_base = 20'h7000;
    dst_base = 20'ha000;
    length = 8'd4;
    valid_length = 8'd3;
    put16('h6000, 16'sd0);
    put16('h6002, 16'sd1);
    put16('h6004, 16'sd2);
    put16('h6006, 16'sd999); // invalid tail
    for (index = 0; index < 64; index = index + 1) begin
      put16('h7000 + index * 2, 16'sd1);
      put16('h7080 + index * 2, 16'sd2);
      put16('h7100 + index * 2, 16'sd3);
      put16('h7180 + index * 2, 16'sd999); // invalid tail row
    end
    launch(2'd0);
    if (launch_reads > 116)
      $fatal(1, "INT16 tail word reuse did not reduce INIT requests: %0d",
             launch_reads);
    launch(2'd2);
    if (get32('ha010) == 0 || done_progress != 64)
      $fatal(1, "INT16 partial FINAL normalized state is empty progress=%0d",
             done_progress);
    if (get32('ha010) < 32'h4020_0000 ||
        get32('ha010) > 32'h4030_0000)
      $fatal(1, "INT16 partial PV output is outside expected 2.5..2.75 range: %h",
             get32('ha010));

    // 长INT16行、非均匀score/V和跨chunk最大值增长；A/B比较全部提交字。
    reset_online_state();int16_mode=1;score_exponent=4'hc;value_exponent=6'd61;
    src0_base=20'h1000;src1_base=20'h2000;dst_base=20'hd000;
    length=128;valid_length=128;
    for(integer chunk=0;chunk<2;chunk++)begin
      for(integer row=0;row<128;row++)begin
        put16('h1000+row*2,16'((row%17)-8+chunk*16));
        for(integer lane=0;lane<64;lane++)
          put16('h2000+row*128+lane*2,16'(((row*11+lane*7+chunk*5)%129)-64));
      end
      launch(chunk==0 ? 2'd0 : 2'd1);
    end
    launch(2'd2);
    for(integer lane=0;lane<64;lane++)
      assert((get32('hd010+lane*4)&32'h7f800000)!=32'h7f800000)
        else $fatal(1,"long INT16 PV result is not finite lane=%0d",lane);

    reset_online_state();
    int16_mode = 1'b0;
    src0_base = 20'h1000;
    src1_base = 20'h2000;
    dst_base = 20'hd000;
    length = 8'd128;
    valid_length = 8'd128;
    for (index = 0; index < 128; index = index + 1) begin
      put32('h1000 + index * 4, 32'h0000_0000);
      for (integer lane = 0; lane < 64; lane = lane + 1)
        put32('h2000 + index * 256 + lane * 4, 32'h3f80_0000);
    end
    launch(2'd0);
    if (launch_reads > 4291)
      $fatal(1, "128-score FP32 word reuse request count regressed: %0d",
             launch_reads);
    if (get32('hd008) != 32'h0000_0000 ||
        get32('hd0_0c) != 32'h4300_0000 ||
        get32('hd0_10) != 32'h4300_0000)
      $fatal(1, "128-score unnormalized PV mismatch max=%h sum=%h num0=%h",
             get32('hd008), get32('hd00c), get32('hd010));
    launch(2'd1);
    if (launch_reads > 4326)
      $fatal(1, "128-score UPDATE numerator beat reuse regressed: %0d",
             launch_reads);
    if (get32('hd00c) != 32'h4380_0000 ||
        get32('hd010) != 32'h4380_0000)
      $fatal(1, "128-score UPDATE accumulation mismatch sum=%h num0=%h",
             get32('hd00c), get32('hd010));
    launch(2'd2);
    if (get32('hd010) != 32'h3f80_0000)
      $fatal(1, "128-score normalized PV output mismatch: %h", get32('hd010));

    // 有限非均匀score/V、增长的chunk最大值和非整块尾部；A/B逐字比较所有提交写。
    reset_online_state();int16_mode=0;src0_base=20'h1000;src1_base=20'h2000;dst_base=20'hd000;
    for(integer chunk=0;chunk<3;chunk++)begin
      length=128;valid_length=chunk==0 ? 37 : chunk==1 ? 127 : 128;
      for(integer row=0;row<128;row++)begin
        put32('h1000+row*4,fp32_mul(fp32_from_int(64'($signed((row*37%79)-39+chunk*16))),32'h3e000000));
        for(integer lane=0;lane<64;lane++)
          put32('h2000+row*256+lane*4,
            fp32_mul(fp32_from_int(64'($signed(((row*17+lane*29+chunk)%113)-56))),32'h3d800000));
      end
      launch(chunk==0 ? 2'd0 : 2'd1);
    end
    launch(2'd2);
    for(integer lane=0;lane<64;lane++)
      if(fp32_is_nan(get32('hd010+lane*4)) || fp32_is_inf(get32('hd010+lane*4)))
        $fatal(1,"nonuniform PV output is not finite lane=%0d",lane);
    $display("ONLINE_PV_NONUNIFORM_CHUNKS_PASS");

    // 覆盖短块路径选择的全部邻域；INIT/UPDATE为精确整数和，FINAL遵循近似倒数合同。
    for(integer format_i=0;format_i<2;format_i++)begin
      for(integer count=1;count<=8;count++)begin
        logic [31:0] expected_final;
        reset_online_state();int16_mode=1'(format_i);
        src0_base=20'h1000;src1_base=20'h2000;dst_base=20'hd000;
        score_exponent=0;value_exponent=0;length=8'(count);valid_length=length;
        for(integer row=0;row<count;row++)begin
          if(format_i)put16('h1000+row*2,16'd0);else put32('h1000+row*4,32'd0);
          for(integer lane=0;lane<64;lane++)
            if(format_i)put16('h2000+row*128+lane*2,16'd1);
            else put32('h2000+row*256+lane*4,32'h3f800000);
        end
        launch(0);
        if(get32('hd00c)!==fp32_from_int(64'($signed(count))))$fatal(1,"short INIT sum count=%0d",count);
        launch(1);
        if(get32('hd00c)!==fp32_from_int(64'($signed(count*2))))$fatal(1,"short UPDATE sum count=%0d",count);
        expected_final=fp32_from_int(64'($signed(count*2)));
        expected_final=fp32_mul(expected_final,fp32_reciprocal_approx(expected_final));
        launch(2);
        for(integer lane=0;lane<64;lane++)
          if(get32('hd010+lane*4)!==expected_final)$fatal(1,"short FINAL lane=%0d count=%0d",lane,count);
      end
    end
    $display("ONLINE_PV_SHORT_PATH_GRID_PASS");

    // A single score has exact unit probability. Alternate value lanes to
    // check every 4-lane gather/compute/store position independently.
    reset_online_state();
    int16_mode = 1'b0;
    src0_base = 20'he000;
    src1_base = 20'he100;
    dst_base = 20'he800;
    length = 8'd1;
    valid_length = 8'd1;
    put32('he000, 32'h0000_0000);
    for (index = 0; index < 64; index = index + 1)
      put32('he100 + index * 4,
            index[0] ? 32'h4000_0000 : 32'h3f80_0000);
    launch(2'd0);
    for (index = 0; index < 64; index = index + 1) begin
      if (get32('he810 + index * 4) !=
          (index[0] ? 32'h4000_0000 : 32'h3f80_0000))
        $fatal(1, "4-lane PV gather/store mismatch lane=%0d got=%h",
               index, get32('he810 + index * 4));
    end
    // State records may be word-aligned without being 64-bit aligned. The
    // numerator cache must key the physical L1 beat, not assume lane pairs
    // always share a beat.
    reset_online_state();
    dst_base = 20'he804;
    launch(2'd0);
    launch(2'd2);
    for (index = 0; index < 64; index = index + 1) begin
      if (get32('he814 + index * 4) !=
          (index[0] ? 32'h4000_0000 : 32'h3f80_0000))
        $fatal(1, "unaligned PV numerator cache mismatch lane=%0d got=%h",
               index, get32('he814 + index * 4));
    end

    // Leaf-only boundary coverage extends beyond the public instruction's
    // stricter base alignment. All row banks, signed extrema and exponents
    // must remain correct even when the first/last L1 beats are partial.
    for(intake_exponent=0;intake_exponent<4;intake_exponent++) begin
      for(intake_offset=0;intake_offset<(LANES==8 ? 8 : 4);intake_offset++) begin
        reset_online_state();
        int16_mode=1'b1;src0_base=20'he000;
        src1_base=20'he100+20'(intake_offset*2);dst_base=20'he900;
        score_exponent=4'd0;value_exponent=INTAKE_EXP[intake_exponent];
        length=8'd1;valid_length=8'd1;put16('he000,16'sd0);
        for(index=0;index<64;index++)
          put16('he100+intake_offset*2+index*2,INTAKE_CODES[index%8]);
        launch(2'd0);launch(2'd2);
        for(index=0;index<64;index++)
          if(get32('he910+index*4)!=INTAKE_ORACLE[intake_exponent][index%8])
            $fatal(1,"INT16 beat mismatch offset=%0d exponent=%0d lane=%0d got=%h",
                   intake_offset*2,INTAKE_EXP[intake_exponent],index,get32('he910+index*4));
      end
    end
    // 128-bit口还要覆盖offset8/12，不能只沿用旧64-bit口的offset4。
    for(intake_offset=1;intake_offset<(LANES==8 ? 4 : 2);intake_offset++)begin
      reset_online_state();
      int16_mode=1'b0;src0_base=20'he000;src1_base=20'he100+20'(intake_offset*4);dst_base=20'he900;
      length=8'd1;valid_length=8'd1;put32('he000,32'd0);
      for(index=0;index<64;index++)
        put32('he100+intake_offset*4+index*4,index[0]?32'hbf800000:32'h40000000);
      launch(2'd0);launch(2'd2);
      for(index=0;index<64;index++)
        if(get32('he910+index*4)!=(index[0]?32'hbf800000:32'h40000000))
          $fatal(1,"FP32 beat head/tail mismatch offset=%0d lane=%0d got=%h",intake_offset*4,index,get32('he910+index*4));
    end

    // 四行跨quad的头尾beat在连续换行中也必须正确；独立二进制有理数参考。
    // V[row,lane]=(row+1)*(lane%8-4)/8，四个相同score平均后为5*(lane%8-4)/16。
    for(intake_offset=0;intake_offset<(LANES==8 ? 8 : 4);intake_offset++)begin
      reset_online_state();int16_mode=1;score_exponent=0;value_exponent=6'd61;
      src0_base=20'he000;src1_base=20'he100+20'(intake_offset*2);dst_base=20'he900;
      length=4;valid_length=4;
      for(integer row=0;row<4;row++)begin
        put16('he000+row*2,16'd0);
        for(integer lane=0;lane<64;lane++)
          put16('he100+intake_offset*2+row*128+lane*2,16'((row+1)*(lane%8-4)));
      end
      launch(2'd0);launch(2'd2);
      for(integer lane=0;lane<64;lane++)begin
        logic [31:0] expected;
        case(lane%8)
          0:expected=32'hbfa00000;1:expected=32'hbf700000;
          2:expected=32'hbf200000;3:expected=32'hbea00000;
          4:expected=32'h00000000;5:expected=32'h3ea00000;
          6:expected=32'h3f200000;7:expected=32'h3f700000;
        endcase
        assert(get32('he910+lane*4)==expected)
          else $fatal(1,"continuous unaligned row mismatch offset=%0d lane=%0d",intake_offset*2,lane);
      end
    end
    $display("ONLINE_CONTINUOUS_UNALIGNED_ROWS_PASS");

    // A read fault while SUB/EXP is in flight must drain before completion.
    reset_online_state();
    int16_mode=0;src0_base=20'h1000;src1_base=20'h2000;dst_base=20'h8000;
    length=1;valid_length=1;put32('h1000,32'd0);
    for(index=0;index<64;index++) put32('h2000+index*4,32'h3f800000);
    inject_fault=1;expected_status=NPU_STATUS_BUS_DECERR;
    launch(2'd0);
    @(negedge clk);
    if(math_accepted != math_retired || done_fault_addr != 48'h2000 || l1.count_q!=0)
      $fatal(1,"fault did not drain accepted=%0d retired=%0d fault=%h",math_accepted,math_retired,done_fault_addr);
    inject_fault=0;expected_status=NPU_STATUS_SUCCESS;
    // No reset: a following valid task proves stale arithmetic is not reused.
    launch(2'd0);launch(2'd2);
    for(index=0;index<64;index++)
      if(get32('h8010+index*4)!=32'h3f800000)
        $fatal(1,"post fault recovery lane=%0d",index);
    $display("ONLINE_PREFETCH_FAULT_DRAIN_RECOVERY_PASS");

    // 下一行的错误发生时，旧行的FMA响应被外部反压80拍。完成必须等其排空。
    reset_online_state();int16_mode=1;score_exponent=0;value_exponent=0;
    length=4;valid_length=4;fault_row=1;
    for(integer row=0;row<4;row++)begin
      put16('h1000+row*2,16'd0);
      for(integer lane=0;lane<64;lane++)put16('h2000+row*128+lane*2,16'd1);
    end
    inject_fault=1;hold_on_fault=1;hold_sum_response=1;expected_status=NPU_STATUS_BUS_DECERR;
    launch(2'd0);
    assert(l1.count_q==0 && dut.vector_pending_q==0 && math_accepted==math_retired &&
        done_fault_addr==48'h2080 && done_progress==0)
      else $fatal(1,"overlapped value fault returned before vector/math/read drain");
    inject_fault=0;hold_on_fault=0;hold_sum_response=0;fault_row=0;expected_status=NPU_STATUS_SUCCESS;
    launch(2'd0);launch(2'd2);
    for(integer lane=0;lane<64;lane++)
      assert(get32('h8010+lane*4)==32'h3f800000)
        else $fatal(1,"overlapped fault contaminated following valid task");
    $display("ONLINE_OVERLAP_FAULT_VECTOR_DRAIN_RECOVERY_PASS");

    // 下一SUM尚未被数学单元接受时发生V错误；退出后解除阻塞也不能发出孤儿请求。
    reset_online_state();fault_row=1;block_next_sum=1;inject_fault=1;
    expected_status=NPU_STATUS_BUS_DECERR;
    launch(2'd0);
    block_next_sum=0;inject_fault=0;fault_row=0;
    repeat(8)@(negedge clk);
    assert(!math_req_valid && math_accepted==math_retired && l1.count_q==0)
      else $fatal(1,"unaccepted background SUM escaped after fault completion");
    expected_status=NPU_STATUS_SUCCESS;
    launch(2'd0);launch(2'd2);
    for(integer lane=0;lane<64;lane++)
      assert(get32('h8010+lane*4)==32'h3f800000)
        else $fatal(1,"cancelled background SUM contaminated next task");
    $display("ONLINE_UNACCEPTED_SUM_FAULT_IDLE_RECOVERY_PASS");

    // 错误也覆盖直接换行后的下一预取行，以及中间/最后beat；必须排空后恢复。
    for(integer failing_row=1;failing_row<=2;failing_row++)begin
      for(integer fault_position=0;fault_position<3;fault_position++)begin
        reset_online_state();fault_row=failing_row;
        fault_byte_offset=fault_position==0 ? 0 : fault_position==1 ? 64 : (LANES==8 ? 112 : 120);
        inject_fault=1;hold_on_fault=1;hold_sum_response=1;
        expected_status=NPU_STATUS_BUS_DECERR;launch(2'd0);
        assert(l1.count_q==0 && dut.vector_pending_q==0 && math_accepted==math_retired &&
            done_fault_addr==48'(32'h2000+failing_row*128+fault_byte_offset) && done_progress==0)
          else $fatal(1,"continuous fault did not drain row=%0d offset=%0d",failing_row,fault_byte_offset);
        inject_fault=0;hold_on_fault=0;hold_sum_response=0;fault_row=0;fault_byte_offset=0;
        expected_status=NPU_STATUS_SUCCESS;launch(2'd0);launch(2'd2);
        for(integer lane=0;lane<64;lane++)
          assert(get32('h8010+lane*4)==32'h3f800000)
            else $fatal(1,"continuous fault contaminated following task");
      end
    end
    $display("ONLINE_CONTINUOUS_FAULT_POSITION_RECOVERY_PASS");

    // Independent libm fmaf oracle: exp(-0.25)=0x3f475f7d in the math recipe.
    // A separate rounded MUL followed by ADD gives zero; a true FMA preserves the residual.
    reset_online_state();
    int16_mode=0; src0_base=20'he000; src1_base=20'he100; dst_base=20'he900;
    length=1; valid_length=1;
    put32('he000,32'hbe80_0000);
    put32('he900,32'h4f53_5056); put32('he908,32'd0); put32('he90c,32'h3f80_0000);
    for(index=0;index<64;index++) begin
      put32('he100+index*4,32'h3f80_0001);
      put32('he910+index*4,32'hbf47_5f7f);
    end
    cancellation_ops=vector_fma_ops;
    launch(2'd1);
    if(dut.weight_q != 32'h3f47_5f7d)
      $fatal(1,"EXP numerical contract mismatch: %h",dut.weight_q);
    for(index=0;index<64;index++)
      if(get32('he910+index*4) != 32'hb2e2_820c)
        $fatal(1,"PV did not preserve fused cancellation lane=%0d result=%h",index,get32('he910+index*4));
    if(vector_fma_ops-cancellation_ops != 128)
      $fatal(1,"PV retained redundant vector traversal: %0d",vector_fma_ops-cancellation_ops);
    $display("ONLINE_PV_FUSED_CANCELLATION_PASS shared=%0d vector_ops=%0d",SHARED_FMA,vector_fma_ops-cancellation_ops);

    if(memory_stall_mode && blocked_cycles == 0)
      $fatal(1, "memory backpressure was not exercised");
    $display("ONLINE_BACKPRESSURE stall=%0d blocked_cycles=%0d",memory_stall_mode,blocked_cycles);
    $display("tb_npu_complex_online_softmax_pv PASS progress=%0d sum=%h",
             done_progress, get32('hd00c));
    $finish;
  end

  initial begin
    #20000000;
    $fatal(1, "tb_npu_complex_online_softmax_pv timeout");
  end
endmodule
