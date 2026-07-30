module tb_npu_matrix_dip_engine_n1;
  import npu_engine_pkg::*;

  localparam int unsigned A_BASE = 'h100;
  localparam int unsigned B_BASE = 'h200;
  localparam int unsigned C_BASE = 'h300;

  logic clk;
  logic reset_n;
  logic task_valid;
  logic task_ready;
  logic [2047:0] desc;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;
  logic l1_req_valid;
  logic l1_req_ready;
  logic l1_req_write;
  logic [19:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid;
  logic l1_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;
  integer c_write_count;
  logic [7:0] observed_c_wstrb;

  npu_matrix_dip_engine #(
    .ARRAY_N(1)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(NPU_MATRIX_GEMM),
    .command_id_i(12'h101),
    .desc_i(desc),
    .done_valid_o(done_valid),
    .done_ready_i(1'b1),
    .done_status_o(done_status),
    .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .l1_req_valid_o(l1_req_valid),
    .l1_req_ready_i(l1_req_ready),
    .l1_req_write_o(l1_req_write),
    .l1_req_addr_o(l1_req_addr),
    .l1_req_wdata_o(l1_req_wdata),
    .l1_req_wstrb_o(l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid),
    .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata),
    .l1_rsp_status_i(l1_rsp_status)
  );

  npu_single_beat_memory_model #(
    .ADDR_W(20),
    .MEM_BYTES(4096)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(l1_req_valid),
    .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .req_burst_len_i(8'd0),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status)
  );

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      c_write_count <= 0;
      observed_c_wstrb <= 8'd0;
    end else if (
      l1_req_valid &&
      l1_req_ready &&
      l1_req_write &&
      l1_req_addr == 20'(C_BASE)
    ) begin
      c_write_count <= c_write_count + 1;
      observed_c_wstrb <= l1_req_wstrb;
    end
  end

  task automatic put8(
    input integer offset,
    input logic [7:0] value
  );
    desc[offset * 8 +: 8] = value;
  endtask

  task automatic put32(
    input integer offset,
    input logic [31:0] value
  );
    desc[offset * 8 +: 32] = value;
  endtask

  task automatic put64(
    input integer offset,
    input logic [63:0] value
  );
    desc[offset * 8 +: 64] = value;
  endtask

  function automatic logic signed [31:0] read_s32(
    input integer address
  );
    return $signed({
      l1.mem[address + 3],
      l1.mem[address + 2],
      l1.mem[address + 1],
      l1.mem[address]
    });
  endfunction

  initial begin
    integer timeout;

    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    desc = '0;
    repeat (5) @(posedge clk);
    reset_n = 1'b1;

    l1.mem[A_BASE] = 8'h03;
    l1.mem[A_BASE + 1] = 8'h00;
    l1.mem[B_BASE] = 8'hfe;
    l1.mem[B_BASE + 1] = 8'hff;
    for (integer byte_lane = 0; byte_lane < 8; byte_lane++)
      l1.mem[C_BASE + byte_lane] = 8'ha5;

    put64('h08, 64'(A_BASE));
    put64('h10, 64'(B_BASE));
    put64('h20, 64'(C_BASE));
    put32('h38, {
      24'd0,
      NPU_DTYPE_INT32,
      NPU_DTYPE_INT32,
      NPU_DTYPE_INT16,
      NPU_DTYPE_INT16
    });
    put32('h40, 32'd1);
    put32('h44, 32'd1);
    put32('h48, 32'd1);
    put32('h4c, 32'd1);
    put32('h60, 32'd2);
    put32('h64, 32'd16);
    put32('h68, 32'd4);
    put64('h70, 64'd2);
    put64('h78, 64'd16);
    put64('h80, 64'd4);
    put8('h90, 8'd5);
    put8('h91, 8'd6);
    put8('h92, 8'd4);
    put8('h94, 8'd0);

    timeout = 0;
    while (!task_ready && timeout < 100) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (!task_ready)
      $fatal(1, "ARRAY_N=1 task_ready timeout");

    @(negedge clk);
    task_valid = 1'b1;
    @(negedge clk);
    task_valid = 1'b0;

    timeout = 0;
    while (!done_valid && timeout < 10000) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (!done_valid)
      $fatal(1, "ARRAY_N=1 completion timeout");
    if (done_status != NPU_STATUS_SUCCESS)
      $fatal(1, "ARRAY_N=1 status=%02x", done_status);
    if (done_fault_addr != 0)
      $fatal(1, "ARRAY_N=1 fault=%012x", done_fault_addr);
    if (done_progress != 64'd1)
      $fatal(1, "ARRAY_N=1 progress=%0d expected 1", done_progress);
    if (read_s32(C_BASE) != -32'sd6)
      $fatal(
        1,
        "ARRAY_N=1 result=%0d expected -6",
        read_s32(C_BASE)
      );
    if (c_write_count != 1 || observed_c_wstrb != 8'h0f)
      $fatal(
        1,
        "ARRAY_N=1 writes=%0d wstrb=%02x expected one 0f write",
        c_write_count,
        observed_c_wstrb
      );
    for (integer byte_lane = 4; byte_lane < 8; byte_lane++) begin
      if (l1.mem[C_BASE + byte_lane] != 8'ha5)
        $fatal(
          1,
          "ARRAY_N=1 modified upper byte %0d",
          byte_lane
        );
    end

    $display("tb_npu_matrix_dip_engine_n1 PASS");
    $finish;
  end

endmodule
