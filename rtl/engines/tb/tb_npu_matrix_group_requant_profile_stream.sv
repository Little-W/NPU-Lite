`timescale 1ns/1ps

/* Focused profile-loader test.  The memory returns accepted reads in order
 * after one cycle and can accept a new request while the previous response is
 * consumed.  This exposes the cadence hidden by the single-beat memory model
 * used by the full executable test. */
module tb_npu_matrix_group_requant_profile_stream;
  import npu_engine_pkg::*;

  localparam integer ACT_BASE = 'h000;
  localparam integer WEIGHT_BASE = 'h100;
  localparam integer PROFILE_BASE = 'ha00;
  localparam integer SCRATCH_BASE = 'hb40;
  localparam integer WIDE_BASE = 'hb80;
  localparam integer SHIFT_BASE = 'hc80;
  localparam integer STATE_BASE = 'hcc0;
  localparam integer SUMMARY_BASE = 'hd00;
  localparam integer SCALE_BASE = 'hd40;

  logic clk, reset_n;
  logic task_valid, task_ready;
  logic [2047:0] desc;
  logic direct_valid, direct_ready, direct_done_valid, direct_done_ready;
  logic [2047:0] direct_desc;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault;
  logic [63:0] done_progress;
  logic req_valid, req_ready, req_write;
  logic [19:0] req_addr;
  logic [63:0] req_wdata;
  logic [7:0] req_wstrb;
  logic rsp_valid, rsp_ready;
  logic [63:0] rsp_rdata;
  logic [2:0] rsp_status;
  logic [7:0] mem [0:4095];
  integer cycle_count, profile_req_count, last_profile_cycle;

  npu_matrix_group_requant_controller dut (
    .direct_activation_sum_capable_i(1'b0),.direct_activation_sum_valid_i(1'b0),.direct_activation_sum_i(32'd0),
    .clk_i(clk), .reset_n(reset_n),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .opcode_i(NPU_MATRIX_GROUP_REQUANT_GEMM),
    .desc_i(desc), .task_supported_o(),
    .direct_task_valid_o(direct_valid), .direct_task_ready_i(direct_ready),
    .direct_desc_o(direct_desc), .direct_done_valid_i(direct_done_valid),
    .direct_done_ready_o(direct_done_ready),
    .direct_done_status_i(NPU_STATUS_SUCCESS),
    .direct_done_fault_addr_i(48'd0),
    .direct_result_i('0),
    .done_valid_o(done_valid), .done_ready_i(1'b1),
    .done_status_o(done_status), .done_fault_addr_o(done_fault),
    .done_progress_o(done_progress),
    .l1_req_valid_o(req_valid), .l1_req_ready_i(req_ready),
    .l1_req_write_o(req_write), .l1_req_addr_o(req_addr),
    .l1_req_wdata_o(req_wdata), .l1_req_wstrb_o(req_wstrb),
    .l1_rsp_valid_i(rsp_valid), .l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_rdata), .l1_rsp_status_i(rsp_status)
  );

  assign req_ready = 1'b1;
  assign rsp_status = 3'd0;
  assign direct_ready = 1'b1;
  assign direct_done_valid = 1'b0;

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      rsp_valid <= 1'b0;
      rsp_rdata <= 64'd0;
      cycle_count <= 0;
      profile_req_count <= 0;
      last_profile_cycle <= -1;
    end else begin
      cycle_count <= cycle_count+1;
      if (rsp_valid && rsp_ready)
        rsp_valid <= 1'b0;
      if (req_valid && req_ready) begin
        if (rsp_valid && !rsp_ready)
          $fatal(1,"response overwritten under backpressure");
        rsp_valid <= 1'b1;
        rsp_rdata <= {mem[req_addr+7],mem[req_addr+6],mem[req_addr+5],
                      mem[req_addr+4],mem[req_addr+3],mem[req_addr+2],
                      mem[req_addr+1],mem[req_addr]};
        if (req_addr >= PROFILE_BASE+64 && req_addr < PROFILE_BASE+192) begin
          if (req_addr != PROFILE_BASE+64+profile_req_count*8)
            $fatal(1,"profile address %05x expected %05x",req_addr,
                   PROFILE_BASE+64+profile_req_count*8);
          if (profile_req_count != 0 && cycle_count != last_profile_cycle+1)
            $fatal(1,"profile request bubble count=%0d current=%0d last=%0d",
                   profile_req_count,cycle_count,last_profile_cycle);
          profile_req_count <= profile_req_count+1;
          last_profile_cycle <= cycle_count;
        end
      end
    end
  end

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

  initial begin
    integer timeout;
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    desc = '0;
    for (integer index=0; index<4096; index++) mem[index] = 8'd0;

    /* One-tile READY state and two K=128 groups.  Compact v3 carries two
     * output-column entries in each 64-bit L1 response. */
    write_u32(STATE_BASE+0,32'h5354_344d);
    write_u32(STATE_BASE+4,32'd2);
    write_u32(STATE_BASE+8,32'd1);
    write_u32(STATE_BASE+12,32'd1);
    write_u64(STATE_BASE+24,64'h0000_001e_4000_0000);
    write_u32(PROFILE_BASE+0,32'h3452_514d);
    write_u32(PROFILE_BASE+4,32'd3);
    write_u32(PROFILE_BASE+8,32'd128);
    write_u32(PROFILE_BASE+12,32'd2);
    write_u32(PROFILE_BASE+16,32'd16);
    write_u32(PROFILE_BASE+20,32'd30);
    write_u32(PROFILE_BASE+28,32'd4);
    for (integer column=0; column<16; column++) begin
      write_u32(PROFILE_BASE+64+column*4,
        32'(((column%4)<<28) | (((column%16-8)&15)<<24) | column));
    end

    put8('h00,8'd2); put8('h01,8'd2); put16('h02,16'd256);
    put64('h10,64'(WEIGHT_BASE)); put64('h18,64'(PROFILE_BASE));
    put64('h20,64'(SCRATCH_BASE)); put64('h28,64'(ACT_BASE));
    put64('h30,64'(WIDE_BASE)); put32('h38,32'h0000_10c2);
    put32('h40,32'd1); put32('h44,32'd16); put32('h48,32'd256);
    put32('h50,32'd0); put32('h54,32'd16); put32('h58,32'd1);
    put32('h5c,32'd3); put64('h60,64'd1024); put64('h68,64'd2048);
    put64('h70,64'd192); put64('h78,64'd64); put64('h80,64'd256);
    put64('h88,64'd256); put64('h90,64'(SHIFT_BASE));
    put64('ha0,64'(SCALE_BASE)); put32('ha8,32'd16);
    put32('hb0,32'd1); put64('hb8,64'(STATE_BASE)); put32('hc0,32'd64);
    put32('hc4,32'd1); put64('hc8,64'(SUMMARY_BASE));
    put32('hd0,32'd32); put32('hd4,32'd32);

    repeat (5) @(posedge clk);
    reset_n = 1'b1;
    @(negedge clk); task_valid = 1'b1;
    @(negedge clk); task_valid = 1'b0;

    timeout = 0;
    while (!(req_valid && req_ready && req_addr == ACT_BASE) && timeout < 200) begin
      @(posedge clk);
      timeout++;
    end
    if (timeout == 200)
      $fatal(1,"profile stream did not advance to activation reads count=%0d state=%0d status=%0d",
             profile_req_count,dut.control_q.state_q,done_status);
    if (profile_req_count != 8)
      $fatal(1,"profile request count=%0d expected=8",profile_req_count);
    for (integer column=0; column<16; column++) begin
      if (dut.weight_multiplier_q[column] !==
            31'(32'h4000_0000+column*128) ||
          dut.weight_shift_q[column] !== 8'(30+column%4) ||
          dut.weight_zero_q[column] !== 8'(column%16-8))
        $fatal(1,"profile payload mismatch column=%0d M=%h N=%0d Z=%0d",
               column,dut.weight_multiplier_q[column],
               dut.weight_shift_q[column],dut.weight_zero_q[column]);
    end
    $display("PASS: compact GROUP_REQUANT profile accepted 16 entries in 8 beats");

    /* Invalid entry 2 is observed while entry 3 is accepted.  The controller
     * must stop there, consume entry 3's already committed response, and only
     * then report BAD_DESC so the shared response FIFO is empty. */
    reset_n = 1'b0;
    repeat (3) @(posedge clk);
    write_u32(PROFILE_BASE+64+2*4,32'h0080_0000);
    reset_n = 1'b1;
    @(negedge clk); task_valid = 1'b1;
    @(negedge clk); task_valid = 1'b0;
    timeout = 0;
    while (!done_valid && timeout < 200) begin
      @(posedge clk);
      timeout++;
    end
    if (!done_valid || done_status != NPU_STATUS_BAD_DESC)
      $fatal(1,"bad profile did not fail closed status=%0d state=%0d",
             done_status,dut.control_q.state_q);
    if (profile_req_count != 3 || rsp_valid)
      $fatal(1,"bad profile drain count=%0d rsp_valid=%0b expected=3/0",
             profile_req_count,rsp_valid);
    $display("PASS: bad profile stops issue and drains accepted lookahead");
    $finish;
  end
endmodule
