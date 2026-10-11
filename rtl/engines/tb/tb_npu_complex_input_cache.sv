module tb_npu_complex_input_cache;
  import npu_engine_pkg::*;
  logic clk_i, reset_n, task_start, external_write_hazard;
  initial clk_i = 0;
  always #5 clk_i = ~clk_i;
  logic req_valid, req_ready, req_write, rsp_valid, rsp_ready;
  logic [2:0] kind, status;
  logic [19:0] address;
  logic signed [31:0] value;
  logic signed [7:0] element;
  logic l1_valid, l1_ready, l1_write, l1_rsp_valid, l1_rsp_ready;
  logic [19:0] l1_address;
  logic [63:0] l1_wdata, l1_rdata;
  logic [7:0] l1_wstrb;
  logic [2:0] l1_status, injected_status;
  logic [63:0] backing_word;
  int read_count;
  wire mask_nonzero, unused_math_ready, unused_math_valid;
  wire [31:0] unused_math_result;
  wire [31:0] unused_src0, unused_src1, unused_src2;
  wire unused_mask_value;
  wire [31:0] unused_metadata_value;
  wire unused_fp_alu_req_valid, unused_fp_alu_rsp_ready;
  wire [1:0] unused_fp_alu_operation;
  wire [31:0] unused_fp_alu_operand0, unused_fp_alu_operand1;

  npu_complex_datapath dut (
    .clk_i(clk_i), .reset_n(reset_n), .task_start_i(task_start),
    .external_write_hazard_i(external_write_hazard),
    .mem_req_valid_i(req_valid), .mem_req_ready_o(req_ready), .mem_req_write_i(req_write),
    .mem_req_kind_i(kind), .mem_req_addr_i(address), .input_word_i({3{address[19:3]}}), .mem_req_dtype_i(NPU_DTYPE_INT16),
    .mem_req_value_i(value), .mem_rsp_valid_o(rsp_valid), .mem_rsp_ready_i(rsp_ready),
    .mem_rsp_status_o(status), .mem_rsp_element_o(element), .metadata_rsp_value_o(unused_metadata_value), .mem_rsp_mask_nonzero_o(mask_nonzero),
    .src0_value_o(unused_src0), .src1_value_o(unused_src1), .src2_value_o(unused_src2),
    .mask_value_o(unused_mask_value), .math_req_valid_i(1'b0), .math_req_ready_o(unused_math_ready),
    .math_operation_i(4'd0), .math_operand0_i(32'd0), .math_operand1_i(32'd0),
    .math_rsp_valid_o(unused_math_valid), .math_rsp_ready_i(1'b1), .math_rsp_result_o(unused_math_result),
    .fp_alu_req_valid_o(unused_fp_alu_req_valid), .fp_alu_req_ready_i(1'b1),
    .fp_alu_operation_o(unused_fp_alu_operation),
    .fp_alu_operand0_o(unused_fp_alu_operand0),
    .fp_alu_operand1_o(unused_fp_alu_operand1),
    .fp_alu_rsp_valid_i(1'b0), .fp_alu_rsp_ready_o(unused_fp_alu_rsp_ready),
    .fp_alu_rsp_result_i(32'd0),
    .l1_req_valid_o(l1_valid), .l1_req_ready_i(l1_ready), .l1_req_write_o(l1_write),
    .l1_req_addr_o(l1_address), .l1_req_wdata_o(l1_wdata), .l1_req_wstrb_o(l1_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid), .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rdata), .l1_rsp_status_i(l1_status)
  );
  assign l1_ready = !l1_rsp_valid;
  // The backing memory survives task boundaries. Tests may change it only
  // between tasks, through own writes, or with an external write hazard.
  always @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) l1_rsp_valid <= 0;
    else begin
      if (l1_rsp_valid && l1_rsp_ready) l1_rsp_valid <= 0;
      if (l1_valid && l1_ready) begin
        if (l1_address != 0) $fatal(1, "unexpected backing address");
        l1_rsp_valid <= 1; l1_status <= injected_status; l1_rdata <= backing_word;
        if (l1_write) begin
          for (int lane = 0; lane < 8; lane++)
            if (l1_wstrb[lane]) backing_word[lane*8 +: 8] <= l1_wdata[lane*8 +: 8];
        end else read_count <= read_count + 1;
      end
    end
  end
  task automatic access(input bit wr, input logic [2:0] stream_kind,
                        input logic [19:0] addr, input logic signed [31:0] data,
                        input logic [2:0] expected_status, input int stall_cycles = 0);
    @(negedge clk_i);
    req_valid = 1; req_write = wr; kind = stream_kind; address = addr; value = data;
    rsp_ready = 0;
    do @(posedge clk_i); while (!req_ready);
    @(negedge clk_i); req_valid = 0;
    while (!rsp_valid) @(negedge clk_i);
    repeat (stall_cycles) begin
      if (!rsp_valid || status != expected_status)
        $fatal(1, "cache response changed under backpressure");
      @(negedge clk_i);
    end
    if (status != expected_status)
      $fatal(1, "cache status mismatch: status=%d expected=%d", status, expected_status);
    rsp_ready = 1;
    @(posedge clk_i); #1;
    if (!wr && expected_status == 0) begin
      case (stream_kind)
        3'd2: if (unused_src0 != data)
          $fatal(1, "SRC0 cache data mismatch: value=%h expected=%h", unused_src0, data);
        3'd3: if (unused_src1 != data)
          $fatal(1, "SRC1 cache data mismatch: value=%h expected=%h", unused_src1, data);
        3'd4: if (unused_src2 != data)
          $fatal(1, "SRC2 cache data mismatch: value=%h expected=%h", unused_src2, data);
        default: begin end
      endcase
    end
    @(negedge clk_i); rsp_ready = 0;
  endtask
  task automatic next_task;
    @(negedge clk_i); task_start = 1;
    @(negedge clk_i); task_start = 0;
  endtask
  initial begin
    reset_n = 0; task_start = 0; external_write_hazard = 0; req_valid = 0; req_write = 0; rsp_ready = 0;
    kind = 0; address = 0; value = 0; injected_status = 0; read_count = 0;
    backing_word = 64'h0004_0003_0002_0001;
    repeat (3) @(negedge clk_i); reset_n = 1;
    next_task();
    access(0, 2, 0, 1, 0); access(0, 2, 2, 2, 0, 5);
    // A cache hit is captured as a pending response on the request edge;
    // the consumer observes it on the following cycle, matching L1 misses.
    @(negedge clk_i); req_valid = 1; req_write = 0; kind = 2; address = 4; rsp_ready = 1;
    #1;
    if (!req_ready) $fatal(1, "input hit request was not accepted");
    @(posedge clk_i);
    #1;
    if (!rsp_valid || element != 3) $fatal(1, "input hit was not forwarded");
    @(posedge clk_i);
    #1;
    if (unused_src0 != 3) $fatal(1, "forwarded input did not reach its source register");
    @(negedge clk_i); req_valid = 0; rsp_ready = 0;
    if (read_count != 1) $fatal(1, "adjacent input lane did not reuse its beat");
    access(0, 3, 0, 1, 0); // A second input alias has its own cached beat.
    access(1, 5, 0, 123, 0);
    access(0, 2, 0, 123, 0); access(0, 3, 0, 123, 0);
    if (read_count != 4) $fatal(1, "same-word write failed to invalidate both input streams");
    @(negedge clk_i); backing_word = 64'h0008_0007_0006_0005;
    next_task(); access(0, 2, 0, 5, 0);
    if (read_count != 5) $fatal(1, "task boundary retained stale data");
    next_task(); injected_status = 2;
    access(0, 2, 0, 0, 2); injected_status = 0;
    access(0, 2, 0, 5, 0);
    if (read_count != 7) $fatal(1, "error response populated the input cache");
    @(negedge clk_i); reset_n = 0;
    repeat (2) @(negedge clk_i); backing_word = 64'h000c_000b_000a_0009; reset_n = 1;
    access(0, 2, 0, 9, 0);
    if (read_count != 8) $fatal(1, "reset retained stale data");
    // An external writer can invalidate a valid beat during an active task.
    @(negedge clk_i); external_write_hazard = 1;
    backing_word = 64'h0010_000f_000e_000d;
    access(0, 2, 0, 13, 0);
    if (read_count != 9) $fatal(1, "external write did not bypass stale cache");
    @(negedge clk_i); external_write_hazard = 0;
    access(0, 2, 0, 13, 0); access(0, 2, 2, 14, 0);
    if (read_count != 10) $fatal(1, "read overlapping a write populated cache");
    // A miss response held across a write may complete with its original
    // value, but must not refill after the write hazard has disappeared.
    next_task();
    @(negedge clk_i); req_valid = 1; req_write = 0; kind = 2; address = 0; rsp_ready = 0;
    do @(posedge clk_i); while (!req_ready);
    @(negedge clk_i); req_valid = 0; external_write_hazard = 1;
    backing_word = 64'h0014_0013_0012_0011;
    @(negedge clk_i); external_write_hazard = 0;
    repeat (3) @(negedge clk_i);
    if (!rsp_valid || element != 13) $fatal(1, "pending read response changed across external write");
    rsp_ready = 1;
    @(negedge clk_i); rsp_ready = 0;
    access(0, 2, 0, 17, 0); access(0, 2, 2, 18, 0);
    if (read_count != 12) $fatal(1, "late stale response refilled cache after hazard");
    // An already accepted hit has its own response ordering. Invalidation
    // cannot change its data while the consumer applies backpressure.
    @(negedge clk_i); req_valid = 1; req_write = 0; kind = 2; address = 0; rsp_ready = 0;
    do @(posedge clk_i); while (!req_ready);
    @(negedge clk_i); req_valid = 0; external_write_hazard = 1;
    backing_word = 64'h0018_0017_0016_0015;
    repeat (3) begin
      @(negedge clk_i);
      if (!rsp_valid || element != 17) $fatal(1, "accepted hit changed under external invalidation");
    end
    external_write_hazard = 0; rsp_ready = 1;
    @(negedge clk_i); rsp_ready = 0;
    access(0, 2, 0, 21, 0);
    if (read_count != 13) $fatal(1, "accepted hit retained ownership after external write");
    // MASK is uncached metadata. Its byte lane is captured with the L1
    // request, independently of later input addresses and cache hazards.
    for (int lane = 0; lane < 8; lane++) begin
      @(negedge clk_i);
      backing_word = 64'h0080_0100_ff00_0100;
      req_valid = 1; req_write = 0; kind = 1; address = 20'(lane); rsp_ready = 0;
      do @(posedge clk_i); while (!req_ready);
      @(negedge clk_i); req_valid = 0; address = 20'(7-lane);
      while (!rsp_valid) @(negedge clk_i);
      repeat (4) begin
        external_write_hazard = !external_write_hazard;
        #1;
        if (mask_nonzero != (backing_word[lane*8 +: 8] != 0))
          $fatal(1, "mask lane or cache independence mismatch lane=%0d", lane);
        @(negedge clk_i);
      end
      rsp_ready = 1;
      @(negedge clk_i); rsp_ready = 0;
    end
    if (read_count != 21) $fatal(1, "MASK unexpectedly used input cache");
    $display("PASS: Complex input beat reuse, aliases, task/reset invalidation, errors and response backpressure");
    $finish;
  end
  initial begin #100000; $fatal(1, "input cache test timeout"); end
endmodule
