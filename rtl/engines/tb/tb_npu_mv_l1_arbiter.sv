`timescale 1ns/1ps

module tb_npu_mv_l1_arbiter;

  localparam int unsigned TAG_DEPTH = 4;

  logic clk_i;
  logic reset_n;
  logic protocol_error_clear_i;

  logic matrix_req_valid_i;
  logic matrix_req_ready_o;
  logic matrix_req_write_i;
  logic [19:0] matrix_req_addr_i;
  logic [63:0] matrix_req_wdata_i;
  logic [7:0] matrix_req_wstrb_i;
  logic matrix_rsp_valid_o;
  logic matrix_rsp_ready_i;
  logic [63:0] matrix_rsp_rdata_o;
  logic [2:0] matrix_rsp_status_o;

  logic vector_req_valid_i;
  logic vector_req_ready_o;
  logic vector_req_write_i;
  logic [19:0] vector_req_addr_i;
  logic [63:0] vector_req_wdata_i;
  logic [7:0] vector_req_wstrb_i;
  logic vector_rsp_valid_o;
  logic vector_rsp_ready_i;
  logic [63:0] vector_rsp_rdata_o;
  logic [2:0] vector_rsp_status_o;

  logic l1_req_valid_o;
  logic l1_req_ready_i;
  logic l1_req_write_o;
  logic [19:0] l1_req_addr_o;
  logic [63:0] l1_req_wdata_o;
  logic [7:0] l1_req_wstrb_o;
  logic l1_rsp_valid_i;
  logic l1_rsp_ready_o;
  logic [63:0] l1_rsp_rdata_i;
  logic [2:0] l1_rsp_status_i;

  logic [$clog2(TAG_DEPTH + 1)-1:0] outstanding_o;
  logic protocol_error_o;

  npu_mv_l1_arbiter #(
    .TAG_DEPTH(TAG_DEPTH)
  ) dut (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .matrix_req_valid_i(matrix_req_valid_i),
    .matrix_req_ready_o(matrix_req_ready_o),
    .matrix_req_write_i(matrix_req_write_i),
    .matrix_req_addr_i(matrix_req_addr_i),
    .matrix_req_wdata_i(matrix_req_wdata_i),
    .matrix_req_wstrb_i(matrix_req_wstrb_i),
    .matrix_rsp_valid_o(matrix_rsp_valid_o),
    .matrix_rsp_ready_i(matrix_rsp_ready_i),
    .matrix_rsp_rdata_o(matrix_rsp_rdata_o),
    .matrix_rsp_status_o(matrix_rsp_status_o),
    .vector_req_valid_i(vector_req_valid_i),
    .vector_req_ready_o(vector_req_ready_o),
    .vector_req_write_i(vector_req_write_i),
    .vector_req_addr_i(vector_req_addr_i),
    .vector_req_wdata_i(vector_req_wdata_i),
    .vector_req_wstrb_i(vector_req_wstrb_i),
    .vector_rsp_valid_o(vector_rsp_valid_o),
    .vector_rsp_ready_i(vector_rsp_ready_i),
    .vector_rsp_rdata_o(vector_rsp_rdata_o),
    .vector_rsp_status_o(vector_rsp_status_o),
    .l1_req_valid_o(l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i),
    .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .outstanding_o(outstanding_o),
    .protocol_error_o(protocol_error_o)
  );

  initial clk_i = 1'b0;
  always #5 clk_i = ~clk_i;

  task automatic fail(input string message);
    begin
      $display("FAIL: %s", message);
      $fatal(1);
    end
  endtask

  task automatic reset_dut;
    begin
      matrix_req_valid_i = 1'b0;
      matrix_req_write_i = 1'b0;
      matrix_req_addr_i = 20'd0;
      matrix_req_wdata_i = 64'd0;
      matrix_req_wstrb_i = 8'd0;
      vector_req_valid_i = 1'b0;
      vector_req_write_i = 1'b0;
      vector_req_addr_i = 20'd0;
      vector_req_wdata_i = 64'd0;
      vector_req_wstrb_i = 8'd0;
      matrix_rsp_ready_i = 1'b1;
      vector_rsp_ready_i = 1'b1;
      l1_req_ready_i = 1'b1;
      l1_rsp_valid_i = 1'b0;
      l1_rsp_rdata_i = 64'd0;
      l1_rsp_status_i = 3'd0;
    reset_n = 1'b0;
    protocol_error_clear_i = 1'b0;
      repeat (3) @(posedge clk_i);
      @(negedge clk_i);
      reset_n = 1'b1;
      @(posedge clk_i);
      #1;
      if (outstanding_o != 0)
        fail("reset did not clear outstanding tags");
      if (protocol_error_o)
        fail("reset did not clear protocol error");
    end
  endtask

  task automatic accept_one(
    input logic owner,
    input logic [19:0] address,
    input logic write_value
  );
    begin
      @(negedge clk_i);
      matrix_req_valid_i = !owner;
      vector_req_valid_i = owner;
      matrix_req_write_i = write_value;
      vector_req_write_i = write_value;
      matrix_req_addr_i = address;
      vector_req_addr_i = address;
      matrix_req_wdata_i = {44'd0, address};
      vector_req_wdata_i = {44'd0, address};
      matrix_req_wstrb_i = write_value ? 8'hf0 : 8'd0;
      vector_req_wstrb_i = write_value ? 8'h0f : 8'd0;
      #1;
      if (!l1_req_valid_o)
        fail("single requester was not forwarded");
      if (l1_req_addr_o != address)
        fail("request address changed in arbiter");
      if (l1_req_write_o != write_value)
        fail("request write flag changed in arbiter");
      if ((!owner && !matrix_req_ready_o) ||
          (owner && !vector_req_ready_o))
        fail("selected requester did not see ready");
      if ((!owner && vector_req_ready_o) ||
          (owner && matrix_req_ready_o))
        fail("unselected requester saw ready");
      @(posedge clk_i);
      #1;
      matrix_req_valid_i = 1'b0;
      vector_req_valid_i = 1'b0;
    end
  endtask

  task automatic send_response(
    input logic owner,
    input logic [63:0] data,
    input logic [2:0] status,
    input integer stall_cycles
  );
    begin
      @(negedge clk_i);
      l1_rsp_valid_i = 1'b1;
      l1_rsp_rdata_i = data;
      l1_rsp_status_i = status;
      matrix_rsp_ready_i = owner ? 1'b1 : (stall_cycles == 0);
      vector_rsp_ready_i = owner ? (stall_cycles == 0) : 1'b1;

      for (integer stall = 0; stall < stall_cycles; stall++) begin
        #1;
        if (!owner) begin
          if (!matrix_rsp_valid_o || vector_rsp_valid_o)
            fail("stalled Matrix response was routed incorrectly");
          if (matrix_rsp_rdata_o != data ||
              matrix_rsp_status_o != status)
            fail("stalled Matrix response payload changed");
        end else begin
          if (!vector_rsp_valid_o || matrix_rsp_valid_o)
            fail("stalled Vector response was routed incorrectly");
          if (vector_rsp_rdata_o != data ||
              vector_rsp_status_o != status)
            fail("stalled Vector response payload changed");
        end
        if (l1_rsp_ready_o)
          fail("L1 response advanced while owner was stalled");
        @(posedge clk_i);
        @(negedge clk_i);
      end

      if (!owner)
        matrix_rsp_ready_i = 1'b1;
      else
        vector_rsp_ready_i = 1'b1;
      #1;
      if (!l1_rsp_ready_o)
        fail("L1 response did not advance after stall ended");
      if ((!owner && !matrix_rsp_valid_o) ||
          (owner && !vector_rsp_valid_o))
        fail("response valid missing at final handshake");
      @(posedge clk_i);
      #1;
      l1_rsp_valid_i = 1'b0;
      l1_rsp_rdata_i = 64'd0;
      l1_rsp_status_i = 3'd0;
    end
  endtask

  initial begin
    logic expected_owner;

    reset_dut();

    /*
     * Downstream request backpressure must not change the round-robin owner
     * or acknowledge either source.
     */
    @(negedge clk_i);
    matrix_req_valid_i = 1'b1;
    vector_req_valid_i = 1'b1;
    matrix_req_addr_i = 20'h00100;
    vector_req_addr_i = 20'h00200;
    l1_req_ready_i = 1'b0;
    repeat (2) begin
      #1;
      if (matrix_req_ready_o || vector_req_ready_o)
        fail("request acknowledged while L1 ready was low");
      if (!l1_req_valid_o || l1_req_addr_o != 20'h00100)
        fail("round-robin selection changed under backpressure");
      @(posedge clk_i);
      @(negedge clk_i);
    end
    l1_req_ready_i = 1'b1;
    #1;
    if (!matrix_req_ready_o || vector_req_ready_o)
      fail("Matrix did not win the first same-cycle competition");
    @(posedge clk_i);

    /*
     * Keep both sources valid.  The four accepted requests must alternate
     * Matrix, Vector, Matrix, Vector without a bubble.
     */
    for (integer request = 1; request < TAG_DEPTH; request++) begin
      @(negedge clk_i);
      matrix_req_addr_i = 20'(20'h00100 + request * 8);
      vector_req_addr_i = 20'(20'h00200 + request * 8);
      #1;
      expected_owner = request[0];
      if (!l1_req_valid_o)
        fail("continuous competing request was not forwarded");
      if (
        (!expected_owner &&
         (!matrix_req_ready_o || vector_req_ready_o ||
          l1_req_addr_o != matrix_req_addr_i)) ||
        (expected_owner &&
         (!vector_req_ready_o || matrix_req_ready_o ||
          l1_req_addr_o != vector_req_addr_i))
      )
        fail("continuous requests were not served in round-robin order");
      @(posedge clk_i);
    end
    #1;
    if (outstanding_o != TAG_DEPTH)
      fail("tag FIFO did not reach full occupancy");

    /*
     * At full occupancy, consume the oldest Matrix response while accepting
     * another Matrix request.  Count stays full and the new tag is appended.
     */
    @(negedge clk_i);
    l1_rsp_valid_i = 1'b1;
    l1_rsp_rdata_i = 64'h1111_2222_3333_4444;
    l1_rsp_status_i = 3'd2;
    matrix_rsp_ready_i = 1'b1;
    vector_rsp_ready_i = 1'b1;
    matrix_req_addr_i = 20'h00300;
    vector_req_addr_i = 20'h00400;
    #1;
    if (!matrix_rsp_valid_o || vector_rsp_valid_o)
      fail("full-turnover response owner was incorrect");
    if (!matrix_req_ready_o || vector_req_ready_o)
      fail("full-turnover request did not use freed tag entry");
    if (l1_req_addr_o != 20'h00300)
      fail("full-turnover request payload was incorrect");
    @(posedge clk_i);
    #1;
    if (outstanding_o != TAG_DEPTH)
      fail("simultaneous tag push and pop changed occupancy");

    @(negedge clk_i);
    matrix_req_valid_i = 1'b0;
    vector_req_valid_i = 1'b0;
    l1_rsp_valid_i = 1'b0;

    send_response(
      1'b1, 64'h0000_0000_0000_0002, 3'd0, 0
    );
    send_response(
      1'b0, 64'h0000_0000_0000_0003, 3'd1, 0
    );
    send_response(
      1'b1, 64'h0000_0000_0000_0004, 3'd0, 0
    );
    send_response(
      1'b0, 64'h0000_0000_0000_0005, 3'd0, 0
    );
    if (outstanding_o != 0)
      fail("full-turnover sequence did not drain all tags");

    /*
     * Delayed responses and owner backpressure.  A blocked Matrix response
     * must not leak to Vector or let a following Vector response overtake it.
     */
    reset_dut();
    accept_one(1'b0, 20'h01000, 1'b0);
    accept_one(1'b1, 20'h02000, 1'b1);
    accept_one(1'b0, 20'h03000, 1'b0);
    repeat (5) @(posedge clk_i);
    if (outstanding_o != 3)
      fail("delayed responses changed outstanding count");
    send_response(
      1'b0, 64'hdead_beef_0000_0001, 3'd0, 3
    );
    send_response(
      1'b1, 64'hdead_beef_0000_0002, 3'd3, 2
    );
    send_response(
      1'b0, 64'hdead_beef_0000_0003, 3'd0, 0
    );
    if (outstanding_o != 0)
      fail("backpressure sequence did not drain all tags");

    /*
     * An unsolicited response is consumed, does not reach either owner, and
     * sets the sticky protocol error.
     */
    @(negedge clk_i);
    l1_rsp_valid_i = 1'b1;
    l1_rsp_rdata_i = 64'hffff_ffff_ffff_ffff;
    #1;
    if (!l1_rsp_ready_o)
      fail("unsolicited response was not drained");
    if (matrix_rsp_valid_o || vector_rsp_valid_o)
      fail("unsolicited response reached an internal owner");
    @(posedge clk_i);
    #1;
    l1_rsp_valid_i = 1'b0;
    if (!protocol_error_o)
      fail("unsolicited response did not set protocol error");

    $display("tb_npu_mv_l1_arbiter PASS");
    $finish;
  end

endmodule
