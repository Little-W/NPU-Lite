`timescale 1ns/1ps

module tb_npu_matrix_context_l1_request_stage;

  logic clk;
  logic reset_n;

  logic c0_req_valid;
  logic c0_req_ready;
  logic c0_req_write;
  logic [19:0] c0_req_addr;
  logic [63:0] c0_req_wdata;
  logic [7:0] c0_req_wstrb;
  logic c0_rsp_valid;
  logic [63:0] c0_rsp_rdata;
  logic [2:0] c0_rsp_status;

  logic c1_req_valid;
  logic c1_req_ready;
  logic c1_req_write;
  logic [19:0] c1_req_addr;
  logic [63:0] c1_req_wdata;
  logic [7:0] c1_req_wstrb;
  logic c1_rsp_valid;
  logic [63:0] c1_rsp_rdata;
  logic [2:0] c1_rsp_status;

  logic c0_issue_valid;
  logic c0_issue_write;
  logic c0_issue_accept;
  logic c1_issue_valid;
  logic c1_issue_write;
  logic c1_issue_accept;

  logic pending_write_query_valid;
  logic [19:0] pending_write_query_addr;
  logic pending_write_hazard;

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

  logic [3:0] outstanding;
  logic protocol_error;

  integer issue_count;
  logic expected_write [0:7];
  logic [19:0] expected_addr [0:7];
  integer expected_count;
  integer response_count [0:1];

  npu_matrix_context_l1_request_stage #(
    .REQUEST_DEPTH(2),
    .OWNER_DEPTH(8)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .protocol_error_clear_i(1'b0),
    .context0_req_valid_i(c0_req_valid),
    .context0_req_ready_o(c0_req_ready),
    .context0_req_write_i(c0_req_write),
    .context0_req_addr_i(c0_req_addr),
    .context0_req_wdata_i(c0_req_wdata),
    .context0_req_wstrb_i(c0_req_wstrb),
    .context0_rsp_valid_o(c0_rsp_valid),
    .context0_rsp_ready_i(1'b1),
    .context0_rsp_rdata_o(c0_rsp_rdata),
    .context0_rsp_status_o(c0_rsp_status),
    .context1_req_valid_i(c1_req_valid),
    .context1_req_ready_o(c1_req_ready),
    .context1_req_write_i(c1_req_write),
    .context1_req_addr_i(c1_req_addr),
    .context1_req_wdata_i(c1_req_wdata),
    .context1_req_wstrb_i(c1_req_wstrb),
    .context1_rsp_valid_o(c1_rsp_valid),
    .context1_rsp_ready_i(1'b1),
    .context1_rsp_rdata_o(c1_rsp_rdata),
    .context1_rsp_status_o(c1_rsp_status),
    .context0_issue_valid_o(c0_issue_valid),
    .context0_issue_write_o(c0_issue_write),
    .context0_issue_accept_o(c0_issue_accept),
    .context1_issue_valid_o(c1_issue_valid),
    .context1_issue_write_o(c1_issue_write),
    .context1_issue_accept_o(c1_issue_accept),
    .pending_write_query_valid_i(pending_write_query_valid),
    .pending_write_query_addr_i(pending_write_query_addr),
    .pending_write_hazard_o(pending_write_hazard),
    .l1_req_valid_o(l1_req_valid),
    .l1_req_ready_i(l1_req_ready),
    .l1_req_write_o(l1_req_write),
    .l1_req_addr_o(l1_req_addr),
    .l1_req_wdata_o(l1_req_wdata),
    .l1_req_wstrb_o(l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid),
    .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata),
    .l1_rsp_status_i(l1_rsp_status),
    .outstanding_o(outstanding),
    .protocol_error_o(protocol_error)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  task automatic enqueue_context0(
    input logic write,
    input logic [19:0] addr,
    input logic [63:0] data,
    input logic [7:0] strb
  );
    begin
      @(negedge clk);
      c0_req_valid = 1'b1;
      c0_req_write = write;
      c0_req_addr = addr;
      c0_req_wdata = data;
      c0_req_wstrb = strb;
      do @(posedge clk); while (!c0_req_ready);
      @(negedge clk);
      c0_req_valid = 1'b0;
    end
  endtask

  task automatic enqueue_context1(
    input logic write,
    input logic [19:0] addr,
    input logic [63:0] data,
    input logic [7:0] strb
  );
    begin
      @(negedge clk);
      c1_req_valid = 1'b1;
      c1_req_write = write;
      c1_req_addr = addr;
      c1_req_wdata = data;
      c1_req_wstrb = strb;
      do @(posedge clk); while (!c1_req_ready);
      @(negedge clk);
      c1_req_valid = 1'b0;
    end
  endtask

  task automatic expect_hazard(
    input logic [19:0] addr,
    input logic expected
  );
    begin
      pending_write_query_valid = 1'b1;
      pending_write_query_addr = addr;
      #1;
      if (pending_write_hazard !== expected)
        $fatal(
          1,
          "pending write hazard mismatch addr=%h got=%0b expected=%0b",
          addr,
          pending_write_hazard,
          expected
        );
    end
  endtask

  task automatic send_response(
    input logic [63:0] data,
    input logic [2:0] status
  );
    begin
      @(negedge clk);
      l1_rsp_valid = 1'b1;
      l1_rsp_rdata = data;
      l1_rsp_status = status;
      do @(posedge clk); while (!l1_rsp_ready);
      @(negedge clk);
      l1_rsp_valid = 1'b0;
    end
  endtask

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      issue_count <= 0;
      response_count[0] <= 0;
      response_count[1] <= 0;
    end else begin
      if (l1_req_valid && l1_req_ready) begin
        if (issue_count >= expected_count)
          $fatal(1, "issued more requests than expected");
        if (
          l1_req_write !== expected_write[issue_count] ||
          l1_req_addr !== expected_addr[issue_count]
        )
          $fatal(
            1,
            "request %0d mismatch got=%0b/%h expected=%0b/%h",
            issue_count,
            l1_req_write,
            l1_req_addr,
            expected_write[issue_count],
            expected_addr[issue_count]
          );
        issue_count <= issue_count + 1;
      end
      if (c0_rsp_valid) begin
        if (
          c0_rsp_rdata !==
            64'h1000 + 64'(response_count[0]) ||
          c0_rsp_status != 0
        )
          $fatal(1, "context0 response mismatch");
        response_count[0] <= response_count[0] + 1;
      end
      if (c1_rsp_valid) begin
        if (
          c1_rsp_rdata !==
            64'h2000 + 64'(response_count[1]) ||
          c1_rsp_status != 0
        )
          $fatal(1, "context1 response mismatch");
        response_count[1] <= response_count[1] + 1;
      end
    end
  end

  initial begin : run_test
    integer timeout;

    reset_n = 1'b0;
    c0_req_valid = 1'b0;
    c0_req_write = 1'b0;
    c0_req_addr = 20'd0;
    c0_req_wdata = 64'd0;
    c0_req_wstrb = 8'd0;
    c1_req_valid = 1'b0;
    c1_req_write = 1'b0;
    c1_req_addr = 20'd0;
    c1_req_wdata = 64'd0;
    c1_req_wstrb = 8'd0;
    pending_write_query_valid = 1'b0;
    pending_write_query_addr = 20'd0;
    l1_req_ready = 1'b0;
    l1_rsp_valid = 1'b0;
    l1_rsp_rdata = 64'd0;
    l1_rsp_status = 3'd0;
    expected_count = 5;
    expected_write[0] = 1'b1;
    expected_addr[0] = 20'h00100;
    expected_write[1] = 1'b1;
    expected_addr[1] = 20'h00300;
    expected_write[2] = 1'b0;
    expected_addr[2] = 20'h00200;
    expected_write[3] = 1'b0;
    expected_addr[3] = 20'h00400;
    expected_write[4] = 1'b1;
    expected_addr[4] = 20'h00400;

    repeat (4) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;

    /*
     * The source address does not feed the query combinationally.  Once the
     * write is registered, byte offsets in the same 64-bit beat match.
     */
    c0_req_valid = 1'b1;
    c0_req_write = 1'b1;
    c0_req_addr = 20'h00100;
    c0_req_wdata = 64'h1111_2222_3333_4444;
    c0_req_wstrb = 8'h0f;
    expect_hazard(20'h00107, 1'b0);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;
    expect_hazard(20'h00100, 1'b1);
    expect_hazard(20'h00108, 1'b0);

    /*
     * Context 1 can queue independently while context 0 has a read behind
     * its write.  Reads never create a write hazard.
     */
    fork
      enqueue_context1(
        1'b1,
        20'h00300,
        64'haaaa_bbbb_cccc_dddd,
        8'hff
      );
      enqueue_context0(
        1'b0,
        20'h00200,
        64'd0,
        8'd0
      );
    join
    expect_hazard(20'h00304, 1'b1);
    expect_hazard(20'h00200, 1'b0);

    l1_req_ready = 1'b1;
    timeout = 0;
    while (issue_count < 3 && timeout < 100) begin
      @(posedge clk);
      timeout++;
    end
    @(negedge clk);
    if (issue_count != 3)
      $fatal(1, "request issue timeout count=%0d", issue_count);

    pending_write_query_valid = 1'b0;
    send_response(64'h1000, 3'd0);
    send_response(64'h2000, 3'd0);
    send_response(64'h1001, 3'd0);

    timeout = 0;
    while (
      (response_count[0] != 2 || response_count[1] != 1) &&
      timeout < 100
    ) begin
      @(posedge clk);
      timeout++;
    end
    @(negedge clk);
    if (response_count[0] != 2 || response_count[1] != 1)
      $fatal(
        1,
        "response routing timeout c0=%0d c1=%0d",
        response_count[0],
        response_count[1]
      );

    /*
     * A write behind a read in the same FIFO is still part of the query.
     * Pause after issuing the read to confirm that the tail write continues
     * to hold the hazard indication.
     */
    l1_req_ready = 1'b0;
    enqueue_context0(1'b0, 20'h00400, 64'd0, 8'd0);
    enqueue_context0(
      1'b1,
      20'h00400,
      64'h5555_6666_7777_8888,
      8'hf0
    );
    expect_hazard(20'h00403, 1'b1);
    l1_req_ready = 1'b1;
    @(posedge clk);
    if (!l1_req_valid || l1_req_write)
      $fatal(1, "head read was not issued before tail write");
    @(negedge clk);
    l1_req_ready = 1'b0;
    if (issue_count != 4)
      $fatal(1, "head read acceptance was not counted");
    expect_hazard(20'h00407, 1'b1);
    l1_req_ready = 1'b1;
    @(posedge clk);
    if (!l1_req_valid || !l1_req_write)
      $fatal(1, "tail write was not issued second");
    @(negedge clk);
    if (issue_count != 5)
      $fatal(1, "tail write acceptance was not counted");
    expect_hazard(20'h00400, 1'b0);
    pending_write_query_valid = 1'b0;
    send_response(64'h1002, 3'd0);
    send_response(64'h1003, 3'd0);

    timeout = 0;
    while (response_count[0] != 4 && timeout < 100) begin
      @(posedge clk);
      timeout++;
    end
    if (response_count[0] != 4)
      $fatal(
        1,
        "second context0 response timeout count=%0d",
        response_count[0]
      );
    if (outstanding != 0)
      $fatal(1, "owner entries remain outstanding: %0d", outstanding);
    if (protocol_error)
      $fatal(1, "request stage reported a protocol error");

    $display(
      "MATRIX_CONTEXT_L1_REQUEST_STAGE_PASS issues=%0d responses=%0d/%0d",
      issue_count,
      response_count[0],
      response_count[1]
    );
    $finish;
  end

  wire unused_observability = ^{
    c0_issue_valid,
    c0_issue_write,
    c0_issue_accept,
    c1_issue_valid,
    c1_issue_write,
    c1_issue_accept,
    l1_req_wdata,
    l1_req_wstrb
  };

  initial begin
    #50us;
    $fatal(1, "tb_npu_matrix_context_l1_request_stage timeout");
  end

endmodule
