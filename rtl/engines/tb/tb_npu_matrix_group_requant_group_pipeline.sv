`timescale 1ns/1ps

/* Focused producer/consumer test for tiled GROUP_REQUANT ACCUM.  The fake Direct
 * child has deterministic latency and the ordinary L1 model accepts one
 * request per cycle.  The test observes child handshakes rather than an
 * internal state number, so it locks the externally relevant overlap and
 * lifetime contract. */
module tb_npu_matrix_group_requant_group_pipeline;
  import npu_engine_pkg::*;

  localparam integer GROUPS = 4;
  localparam integer ACT_BASE = 'h0000;
  localparam integer WEIGHT_BASE = 'h0200;
  localparam integer PROFILE_BASE = 'h1200;
  localparam integer SCRATCH_BASE = 'h1600;
  localparam integer WIDE_BASE = 'h1680;
  localparam integer SHIFT_BASE = 'h1740;
  localparam integer STATE_BASE = 'h1780;
  localparam integer SUMMARY_BASE = 'h1840;
  localparam integer SCALE_BASE = 'h1800;
  localparam integer DIRECT_LATENCY = 64;

  logic clk, reset_n, task_valid, task_ready;
  logic [2047:0] desc, direct_desc;
  logic direct_valid, direct_ready, direct_done_valid, direct_done_ready;
  logic [7:0] direct_done_status;
  logic [47:0] direct_done_fault;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault;
  logic [63:0] done_progress;
  logic req_valid, req_ready, req_write, rsp_valid, rsp_ready;
  logic [19:0] req_addr;
  logic [63:0] req_wdata, rsp_rdata;
  logic [7:0] req_wstrb;
  logic [2:0] rsp_status;
  logic [7:0] mem [0:16383];
  integer cycle_q, direct_timer_q, direct_count_q, direct_busy_q;
  integer direct_output_addr_q;
  integer direct_cycle [0:2*GROUPS-1];
  integer scale_overlap_q, context_overlap_q, inject_error_q;
  // 按 Direct group 检查实际重叠，避免把固定拍数误当成所有合法回压下的必要条件。
  logic [GROUPS-1:0] context_overlap_groups_q;
  integer context_error_issued_q;
  integer parent_done_seen_q;
  integer row1_state_seen_q;
  logic [7:0] parent_status_q;

  /* The shared single scale lane issues columns every two cycles.
   * A 64-cycle child exposes supply bubbles that a slow child can hide. */
  npu_matrix_group_requant_controller dut (
    .direct_activation_sum_capable_i(1'b0),.direct_activation_sum_valid_i(1'b0),.direct_activation_sum_i(32'd0),
    .clk_i(clk), .reset_n(reset_n),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .opcode_i(NPU_MATRIX_GROUP_REQUANT_GEMM),
    .desc_i(desc), .task_supported_o(),
    .direct_task_valid_o(direct_valid), .direct_task_ready_i(direct_ready),
    .direct_desc_o(direct_desc), .direct_done_valid_i(direct_done_valid),
    .direct_done_ready_o(direct_done_ready),
    .direct_done_status_i(direct_done_status),
    .direct_done_fault_addr_i(direct_done_fault),
    .done_valid_o(done_valid), .done_ready_i(1'b1),
    .done_status_o(done_status), .done_fault_addr_o(done_fault),
    .done_progress_o(done_progress),
    .l1_req_valid_o(req_valid), .l1_req_ready_i(req_ready),
    .l1_req_write_o(req_write), .l1_req_addr_o(req_addr),
    .l1_req_wdata_o(req_wdata), .l1_req_wstrb_o(req_wstrb),
    .l1_rsp_valid_i(rsp_valid), .l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_rdata), .l1_rsp_status_i(rsp_status)
  );

  assign req_ready = cycle_q[2:0] != 3'b101;
  /* Exercise task-valid backpressure before every child launch. */
  assign direct_ready = cycle_q[1:0] != 2'b01;
  always #5 clk = ~clk;

  task automatic write_u32(input integer address, input logic [31:0] value);
    for (integer byte_index=0; byte_index<4; byte_index++)
      mem[address+byte_index] = value[byte_index*8 +: 8];
  endtask
  task automatic write_u64(input integer address, input logic [63:0] value);
    for (integer byte_index=0; byte_index<8; byte_index++)
      mem[address+byte_index] = value[byte_index*8 +: 8];
  endtask
  task automatic put8(input integer offset, input logic [7:0] value);
    desc[offset*8 +: 8] = value;
  endtask
  task automatic put16(input integer offset, input logic [15:0] value);
    desc[offset*8 +: 16] = value;
  endtask
  task automatic put32(input integer offset, input logic [31:0] value);
    desc[offset*8 +: 32] = value;
  endtask
  task automatic put64(input integer offset, input logic [63:0] value);
    desc[offset*8 +: 64] = value;
  endtask

  always_ff @(posedge clk or negedge reset_n) begin
    integer group_index;
    if (!reset_n) begin
      cycle_q <= 0;
      rsp_valid <= 1'b0;
      rsp_rdata <= 64'd0;
      rsp_status <= 3'd0;
      direct_done_valid <= 1'b0;
      direct_done_status <= NPU_STATUS_SUCCESS;
      direct_done_fault <= 48'd0;
      direct_timer_q <= 0;
      direct_count_q <= 0;
      direct_busy_q <= 0;
      direct_output_addr_q <= 0;
      scale_overlap_q <= 0;
      context_overlap_q <= 0;
      context_overlap_groups_q <= '0;
      context_error_issued_q <= 0;
      parent_done_seen_q <= 0;
      parent_status_q <= NPU_STATUS_SUCCESS;
      row1_state_seen_q <= 0;
    end else begin
      cycle_q <= cycle_q+1;
      if (rsp_valid && rsp_ready) rsp_valid <= 1'b0;
      if (req_valid && req_ready) begin
        if (rsp_valid && !rsp_ready)
          $fatal(1,"L1 response overwritten under backpressure");
        if (req_write) begin
          for (integer byte_index=0; byte_index<8; byte_index++)
            if (req_wstrb[byte_index])
              mem[req_addr+byte_index] <= req_wdata[byte_index*8 +: 8];
        end
        rsp_valid <= 1'b1;
        rsp_status <= 3'd0;
        rsp_rdata <= {mem[req_addr+7],mem[req_addr+6],mem[req_addr+5],
                      mem[req_addr+4],mem[req_addr+3],mem[req_addr+2],
                      mem[req_addr+1],mem[req_addr]};
        if (direct_busy_q && !req_write &&
            ((req_addr >= PROFILE_BASE+64 && req_addr < SCRATCH_BASE) ||
             (req_addr >= ACT_BASE && req_addr < ACT_BASE+GROUPS*128)))
          begin
            context_overlap_q <= context_overlap_q+1;
            context_overlap_groups_q[(direct_count_q-1)%GROUPS] <= 1'b1;
          end
        if (inject_error_q == 3 && !req_write &&
            req_addr >= STATE_BASE+64 && req_addr < STATE_BASE+128)
          row1_state_seen_q <= row1_state_seen_q+1;
        if (inject_error_q == 2 && !context_error_issued_q &&
            direct_count_q >= 2 && direct_busy_q && !req_write &&
            req_addr >= PROFILE_BASE+64 && req_addr < SCRATCH_BASE) begin
          rsp_status <= 3'd1;
          context_error_issued_q <= 1;
        end
      end

      if (direct_valid && direct_ready) begin
        if (direct_busy_q || direct_done_valid)
          $fatal(1,"second Direct task accepted before prior completion");
        group_index = (direct_desc[16'h10*8 +: 20]-WEIGHT_BASE) >> 10;
        if (group_index != direct_count_q%GROUPS)
          $fatal(1,"Direct group order=%0d expected=%0d",group_index,direct_count_q%GROUPS);
        direct_cycle[direct_count_q] <= cycle_q;
        direct_output_addr_q <= direct_desc[16'h20*8 +: 20];
        direct_count_q <= direct_count_q+1;
        direct_busy_q <= 1;
        direct_timer_q <= DIRECT_LATENCY;
      end else if (direct_busy_q && direct_timer_q != 0) begin
        direct_timer_q <= direct_timer_q-1;
        if (direct_timer_q == 1) begin
          direct_busy_q <= 0;
          direct_done_valid <= 1'b1;
          direct_done_status <=
            inject_error_q == 1 && direct_count_q == 2
              ? NPU_STATUS_ADDR_FAULT : NPU_STATUS_SUCCESS;
          direct_done_fault <= 48'h0000_0000_5a80;
          for (integer lane=0; lane<16; lane++)
            write_u32(direct_output_addr_q+lane*4,
                      inject_error_q == 4 && lane == 15 ? 32'h7fffffff :
                      32'(direct_count_q*100+lane+1));
        end
      end
      if (direct_done_valid && direct_done_ready)
        direct_done_valid <= 1'b0;
      if (direct_busy_q && |dut.mul_start)
        scale_overlap_q <= scale_overlap_q+1;
      if (done_valid) begin
        if (direct_busy_q || direct_done_valid)
          $fatal(1,"parent DONE published before Direct child drained");
        parent_done_seen_q <= 1;
        parent_status_q <= done_status;
      end
    end
  end

  task automatic initialize(input integer error_mode);
    desc = '0;
    inject_error_q = error_mode;
    for (integer index=0; index<16384; index++) mem[index] = 8'd0;
    write_u32(STATE_BASE+0,32'h5354_344d);
    write_u32(STATE_BASE+4,32'd2);
    write_u32(STATE_BASE+8,32'd1);
    write_u32(STATE_BASE+12,32'd1);
    write_u64(STATE_BASE+24,64'h0000_001e_4000_0000);
    if (error_mode == 3)
      for (integer byte_index=0; byte_index<64; byte_index++)
        mem[STATE_BASE+64+byte_index] = mem[STATE_BASE+byte_index];
    write_u32(PROFILE_BASE+0,32'h3452_514d);
    write_u32(PROFILE_BASE+4,32'd3);
    write_u32(PROFILE_BASE+8,32'd128);
    write_u32(PROFILE_BASE+12,32'(GROUPS));
    write_u32(PROFILE_BASE+16,32'd16);
    write_u32(PROFILE_BASE+20,32'd30);
    write_u32(PROFILE_BASE+28,32'd4);
    for (integer group_index=0; group_index<GROUPS; group_index++) begin
      for (integer lane=0; lane<128; lane++)
        mem[ACT_BASE+group_index*128+lane] = 8'(lane%15-7);
      for (integer column=0; column<16; column++)
        write_u32(PROFILE_BASE+64+(group_index*16+column)*4,32'd0);
    end
    if (error_mode == 4)
      write_u32(PROFILE_BASE+64+(16+15)*4,32'h40000000);
    put8('h00,error_mode == 3 ? 8'd4 : 8'd3);
    put8('h01,8'd2); put16('h02,16'd256);
    put64('h10,64'(WEIGHT_BASE)); put64('h18,64'(PROFILE_BASE));
    put64('h20,64'(SCRATCH_BASE)); put64('h28,64'(ACT_BASE));
    put64('h30,64'(WIDE_BASE)); put32('h38,32'h0000_10c2);
    put32('h40,error_mode == 3 ? 32'd2 : 32'd1);
    put32('h44,32'd16); put32('h48,32'(GROUPS*128));
    put32('h50,32'd0); put32('h54,32'd16); put32('h58,32'd1);
    put32('h5c,32'd3);
    put64('h60,error_mode == 3 ? 64'd4096 : 64'(GROUPS*128*4));
    put64('h68,64'(GROUPS*1024)); put64('h70,64'(64+GROUPS*16*4));
    put64('h78,64'd128);
    put64('h80,error_mode == 3 ? 64'd1024 : 64'(GROUPS*128));
    put64('h88,error_mode == 3 ? 64'd256 : 64'd128);
    put64('h90,64'(SHIFT_BASE));
    put64('ha0,64'(SCALE_BASE)); put32('ha8,error_mode == 3 ? 32'd32 : 32'd16);
    put32('hb0,error_mode == 3 ? 32'd8 : 32'd4);
    put64('hb8,64'(STATE_BASE));
    put32('hc0,error_mode == 3 ? 32'd128 : 32'd64);
    put32('hc4,32'd1); put64('hc8,64'(SUMMARY_BASE));
    put32('hd0,error_mode == 3 ? 32'd64 : 32'd32); put32('hd4,32'd32);
  endtask

  task automatic launch;
    @(negedge clk); task_valid = 1'b1;
    @(negedge clk); task_valid = 1'b0;
  endtask

  initial begin
    integer timeout;
    integer task_start_cycle;
    clk = 1'b0; reset_n = 1'b0; task_valid = 1'b0;
    initialize(0);
    repeat (5) @(posedge clk);
    reset_n = 1'b1;
    launch();
    task_start_cycle = cycle_q;
    timeout = 0;
    while (direct_count_q < GROUPS && timeout < 2500) begin
      @(posedge clk); timeout++;
    end
    if (direct_count_q != GROUPS)
      $fatal(1,"pipeline stalled direct_count=%0d state=%0d done=%0b status=%0d parent=%0b/%0d group=%0d column=%0d mul_ov=%b acc_ov=%b",
             direct_count_q,dut.control_q.state_q,done_valid,done_status,
             parent_done_seen_q,parent_status_q,dut.control_q.group_q,
             dut.control_q.column_q,dut.mul_overflow,dut.acc_error);
    timeout = 0;
    while (!done_valid && timeout < 2500) begin @(posedge clk); timeout++; end
    if (!done_valid || done_status != NPU_STATUS_SUCCESS)
      $fatal(1,"pipeline task did not complete status=%0d state=%0d",done_status,dut.control_q.state_q);
    // 统计完整任务窗口；最后一组刚接收时，预取和 scale 仍在继续，不能提前验收累计重叠。
    if (scale_overlap_q < 2)
      $fatal(1,"Direct/scale did not overlap scale_starts=%0d",scale_overlap_q);
    // 第 0 组准备完成才启动 Direct；后续每组都必须与 context 访存重叠。
    if (context_overlap_groups_q[GROUPS-1:1] != {GROUPS-1{1'b1}})
      $fatal(1,"Direct/context overlap missing groups=%b requests=%0d",
             context_overlap_groups_q,context_overlap_q);
    $display("GROUP_REQUANT_GROUP_INTERVALS compact=%0d,%0d,%0d scale_overlap=%0d context_overlap=%0d",
             direct_cycle[1]-direct_cycle[0],direct_cycle[2]-direct_cycle[1],
             direct_cycle[3]-direct_cycle[2],scale_overlap_q,context_overlap_q);
    for (integer group_index=1; group_index<GROUPS; group_index++) begin
      // strict-performance 单独检验历史吞吐目标；功能回归仍检验逐组重叠和数值/故障合同。
      if ($test$plusargs("strict-performance") &&
          direct_cycle[group_index]-direct_cycle[group_index-1] >
          DIRECT_LATENCY+12)
        $fatal(1,"group interval not pipelined g=%0d interval=%0d",
               group_index,direct_cycle[group_index]-direct_cycle[group_index-1]);
    end
    $display("PASS: GROUP_REQUANT Direct/scale pipeline intervals=%0d,%0d,%0d scale_overlap=%0d context_overlap=%0d",
             direct_cycle[1]-direct_cycle[0],direct_cycle[2]-direct_cycle[1],
             direct_cycle[3]-direct_cycle[2],scale_overlap_q,context_overlap_q);
    $display("GROUP_REQUANT_GROUP_TASK_CYCLES cycles=%0d",cycle_q-task_start_cycle);

    reset_n = 1'b0;
    repeat (4) @(posedge clk);
    initialize(1);
    reset_n = 1'b1;
    launch();
    timeout = 0;
    while (!done_valid && timeout < 1500) begin @(posedge clk); timeout++; end
    if (!done_valid || done_status != NPU_STATUS_ADDR_FAULT ||
        done_fault != 48'h0000_0000_5a80 || direct_count_q != 2)
      $fatal(1,"pipelined Direct error not fail-closed status=%0d fault=%h count=%0d",
             done_status,done_fault,direct_count_q);
    $display("PASS: pipelined Direct error forwarded after accepted child completion");

    /* A context response can fail while the following Direct producer is
     * active.  The controller must retire that accepted child before DONE. */
    reset_n = 1'b0;
    repeat (4) @(posedge clk);
    initialize(2);
    reset_n = 1'b1;
    launch();
    timeout = 0;
    while (!parent_done_seen_q && timeout < 2200) begin @(posedge clk); timeout++; end
    if (!parent_done_seen_q || parent_status_q != NPU_STATUS_ADDR_FAULT ||
        !context_error_issued_q || direct_count_q != 2 ||
        direct_busy_q || direct_done_valid)
      $fatal(1,"context error did not drain Direct seen=%0d status=%0d injected=%0d count=%0d busy=%0d done=%0d",
             parent_done_seen_q,parent_status_q,context_error_issued_q,
             direct_count_q,direct_busy_q,direct_done_valid);
    $display("PASS: context error drains accepted Direct producer before parent DONE");
    reset_n = 1'b0;
    repeat (4) @(posedge clk);
    initialize(3);
    reset_n = 1'b1;
    launch();
    timeout = 0;
    while (!done_valid && timeout < 4000) begin @(posedge clk); timeout++; end
    if (!done_valid || done_status != NPU_STATUS_SUCCESS ||
        direct_count_q != 2*GROUPS || done_progress != 32 ||
        row1_state_seen_q == 0 || direct_busy_q || direct_done_valid)
      $fatal(1,"two-row batch GROUP_REQUANT failed status=%0d count=%0d progress=%0d row1_state=%0d",
             done_status,direct_count_q,done_progress,row1_state_seen_q);
    $display("PASS: GROUP_REQUANT batch rows use independent state and preserve progress");
    /* Fail the last scale column after the next profile stream has already
     * started. Accepted L1 requests and the next Direct child must both drain. */
    reset_n = 1'b0;
    repeat (4) @(posedge clk);
    initialize(4);
    reset_n = 1'b1;
    launch();
    timeout = 0;
    while (!parent_done_seen_q && timeout < 3000) begin @(posedge clk); timeout++; end
    if (!parent_done_seen_q || parent_status_q != NPU_STATUS_NUMERIC_EXCEPTION ||
        direct_count_q != 3 || direct_busy_q || direct_done_valid ||
        dut.control_q.profile_req_q != dut.control_q.profile_rsp_q)
      $fatal(1,"late numeric error did not drain both streams status=%0d count=%0d profile=%0d/%0d busy=%0d",
             parent_status_q,direct_count_q,dut.control_q.profile_req_q,dut.control_q.profile_rsp_q,direct_busy_q);
    $display("PASS: late numeric error drains prefetched profile and accepted Direct child");
    $finish;
  end
endmodule
