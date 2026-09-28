`timescale 1ns/1ps

module tb_npu_mif_arbiter;
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;
  logic c0_req_valid;
  logic c0_req_ready;
  logic c0_req_write;
  logic [47:0] c0_req_addr;
  logic [63:0] c0_req_wdata;
  logic [7:0] c0_req_wstrb;
  logic [7:0] c0_req_burst_len;
  logic c0_rsp_valid;
  logic c0_rsp_ready;
  logic [63:0] c0_rsp_rdata;
  logic [2:0] c0_rsp_status;
  logic c1_req_valid;
  logic c1_req_ready;
  logic c1_req_write;
  logic [47:0] c1_req_addr;
  logic [63:0] c1_req_wdata;
  logic [7:0] c1_req_wstrb;
  logic [7:0] c1_req_burst_len;
  logic c1_rsp_valid;
  logic c1_rsp_ready;
  logic [63:0] c1_rsp_rdata;
  logic [2:0] c1_rsp_status;
  logic mif_req_valid;
  logic mif_req_ready;
  logic mif_req_write;
  logic [47:0] mif_req_addr;
  logic [63:0] mif_req_wdata;
  logic [7:0] mif_req_wstrb;
  logic [7:0] mif_req_burst_len;
  logic mif_rsp_valid;
  logic mif_rsp_ready;
  logic [63:0] mif_rsp_rdata;
  logic [2:0] mif_rsp_status;

  always #5 clk = ~clk;

  npu_mif_arbiter dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .client0_req_valid_i(c0_req_valid),
    .client0_req_ready_o(c0_req_ready),
    .client0_req_write_i(c0_req_write),
    .client0_req_addr_i(c0_req_addr),
    .client0_req_wdata_i(c0_req_wdata),
    .client0_req_wstrb_i(c0_req_wstrb),
    .client0_req_burst_len_i(c0_req_burst_len),
    .client0_rsp_valid_o(c0_rsp_valid),
    .client0_rsp_ready_i(c0_rsp_ready),
    .client0_rsp_rdata_o(c0_rsp_rdata),
    .client0_rsp_status_o(c0_rsp_status),
    .client1_req_valid_i(c1_req_valid),
    .client1_req_ready_o(c1_req_ready),
    .client1_req_write_i(c1_req_write),
    .client1_req_addr_i(c1_req_addr),
    .client1_req_wdata_i(c1_req_wdata),
    .client1_req_wstrb_i(c1_req_wstrb),
    .client1_req_burst_len_i(c1_req_burst_len),
    .client1_rsp_valid_o(c1_rsp_valid),
    .client1_rsp_ready_i(c1_rsp_ready),
    .client1_rsp_rdata_o(c1_rsp_rdata),
    .client1_rsp_status_o(c1_rsp_status),
    .mif_req_valid_o(mif_req_valid),
    .mif_req_ready_i(mif_req_ready),
    .mif_req_write_o(mif_req_write),
    .mif_req_addr_o(mif_req_addr),
    .mif_req_wdata_o(mif_req_wdata),
    .mif_req_wstrb_o(mif_req_wstrb),
    .mif_req_burst_len_o(mif_req_burst_len),
    .mif_rsp_valid_i(mif_rsp_valid),
    .mif_rsp_ready_o(mif_rsp_ready),
    .mif_rsp_rdata_i(mif_rsp_rdata),
    .mif_rsp_status_i(mif_rsp_status)
  );

  task automatic send_response(
    input logic [63:0] data,
    input logic [2:0] status,
    input logic expected_client
  );
    begin
      @(negedge clk);
      mif_rsp_rdata = data;
      mif_rsp_status = status;
      mif_rsp_valid = 1'b1;
      #1;
      if (expected_client) begin
        if (!c1_rsp_valid || c0_rsp_valid || c1_rsp_rdata != data ||
            c1_rsp_status != status) begin
          $fatal(1, "response was not routed to client 1");
        end
      end else if (!c0_rsp_valid || c1_rsp_valid || c0_rsp_rdata != data ||
                   c0_rsp_status != status) begin
        $fatal(1, "response was not routed to client 0");
      end
      while (!mif_rsp_ready) @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      mif_rsp_valid = 1'b0;
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    c0_req_valid = 1'b0;
    c0_req_write = 1'b0;
    c0_req_addr = 48'h1000;
    c0_req_wdata = 64'h0;
    c0_req_wstrb = 8'h0;
    c0_req_burst_len = 8'd1;
    c0_rsp_ready = 1'b1;
    c1_req_valid = 1'b0;
    c1_req_write = 1'b0;
    c1_req_addr = 48'h2000;
    c1_req_wdata = 64'h0;
    c1_req_wstrb = 8'h0;
    c1_req_burst_len = 8'd0;
    c1_rsp_ready = 1'b1;
    mif_req_ready = 1'b1;
    mif_rsp_valid = 1'b0;
    mif_rsp_rdata = 64'd0;
    mif_rsp_status = NPU_MEM_OK;

    repeat (4) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;

    /* Both request together: reset preference selects client 0. */
    c0_req_valid = 1'b1;
    c1_req_valid = 1'b1;
    #1;
    if (!c0_req_ready || c1_req_ready || mif_req_addr != 48'h1000 ||
        !mif_req_valid || mif_req_write || mif_req_wdata != 0 ||
        mif_req_wstrb != 0 || mif_req_burst_len != 8'd1) begin
      $fatal(1, "initial round-robin grant is incorrect");
    end
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    fork
      send_response(64'h1111, NPU_MEM_OK, 1'b0);
    join
    fork
      send_response(64'h2222, NPU_MEM_OK, 1'b0);
    join

    /* Client 1 remained asserted and must receive the next grant. */
    wait (c1_req_ready);
    if (mif_req_addr != 48'h2000 || mif_req_burst_len != 8'd0) begin
      $fatal(1, "round-robin did not select client 1");
    end
    @(posedge clk);
    @(negedge clk);
    c1_req_valid = 1'b0;
    send_response(64'h3333, NPU_MEM_OK, 1'b1);

    /* A data-DMA writeback may be accepted while an earlier DMA read burst
     * still owns the MIF.  The read responses must remain ordered before the
     * write response, and all three responses must return to client 0. */
    c0_req_addr = 48'h2100;
    c0_req_write = 1'b0;
    c0_req_burst_len = 8'd1;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    c0_req_addr = 48'h2200;
    c0_req_write = 1'b1;
    c0_req_wdata = 64'hfeed_cafe_1234_5678;
    c0_req_wstrb = 8'hff;
    c0_req_burst_len = 8'd0;
    c0_req_valid = 1'b1;
    mif_rsp_rdata = 64'h2111;
    mif_rsp_status = NPU_MEM_OK;
    mif_rsp_valid = 1'b1;
    #1;
    if (!c0_req_ready || !c0_rsp_valid || c1_rsp_valid ||
        c0_rsp_rdata != 64'h2111 || c0_rsp_status != NPU_MEM_OK ||
        mif_req_write != 1'b1 || mif_req_addr != 48'h2200 ||
        mif_req_wdata != 64'hfeed_cafe_1234_5678 || mif_req_wstrb != 8'hff) begin
      $fatal(1, "DMA read/write full-duplex handshake failed");
    end
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;
    mif_rsp_valid = 1'b0;

    send_response(64'h2122, NPU_MEM_OK, 1'b0);
    send_response(64'h2200, NPU_MEM_OK, 1'b0);
    if (c0_req_ready || c1_req_ready)
      $fatal(1, "full-duplex response accounting did not release MIF");
    @(posedge clk);
    @(negedge clk);
    c0_req_write = 1'b0;
    c0_req_wdata = 64'h0;
    c0_req_wstrb = 8'h0;
    c0_req_burst_len = 8'd1;

    /* DMA may fill an eight-burst ordered window while the first response is
     * returned.  The response count must include all bursts, preserve
     * client-0 ownership and reject client 1 until all eight ordered beats
     * have been consumed. */
    c0_req_burst_len = 8'd1;
    c0_req_addr = 48'h3000;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    /* A waiting descriptor may not suppress the DMA stream's single
     * look-ahead burst.  Once two DMA bursts are owned, fairness closes the
     * window until both response bursts drain. */
    c1_req_valid = 1'b1;
    c0_req_addr = 48'h3010;
    c0_req_valid = 1'b1;
    mif_rsp_rdata = 64'h4444;
    mif_rsp_status = NPU_MEM_OK;
    mif_rsp_valid = 1'b1;
    #1;
    if (!c0_req_ready || !c0_rsp_valid || c1_rsp_valid ||
        c0_rsp_rdata != 64'h4444) begin
      $fatal(1, "simultaneous DMA lookahead/response handshake failed");
    end
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;
    mif_rsp_valid = 1'b0;

    c0_req_addr = 48'h3020;
    c0_req_valid = 1'b1;
    #1;
    if (c0_req_ready || c1_req_ready)
      $fatal(1, "waiting client did not bound active DMA window to two bursts");
    c0_req_valid = 1'b0;
    c1_req_valid = 1'b0;

    c0_req_addr = 48'h3020;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    c0_req_addr = 48'h3030;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    c0_req_addr = 48'h3040;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    c0_req_addr = 48'h3050;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    c0_req_addr = 48'h3060;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    c0_req_addr = 48'h3070;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;

    /* A ninth burst cannot enter until the aggregate eight-burst response
     * stream has drained and ownership has been released. */
    c0_req_addr = 48'h3080;
    c0_req_valid = 1'b1;
    #1;
    if (c0_req_ready)
      $fatal(1, "DMA arbiter accepted more than eight ordered bursts");
    c0_req_valid = 1'b0;

    c1_req_valid = 1'b1;
    fork
      send_response(64'h5555, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before third ordered DMA beat");
    fork
      send_response(64'h6666, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before final ordered DMA beat");
    fork
      send_response(64'h7777, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before fifth ordered DMA beat");
    fork
      send_response(64'h7778, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before sixth ordered DMA beat");
    fork
      send_response(64'h7779, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before seventh ordered DMA beat");
    fork
      send_response(64'h777a, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before final ordered DMA beat");
    fork
      send_response(64'h777b, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before ninth ordered DMA beat");
    fork
      send_response(64'h777c, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before tenth ordered DMA beat");
    fork
      send_response(64'h777d, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before eleventh ordered DMA beat");
    fork
      send_response(64'h777e, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before twelfth ordered DMA beat");
    fork
      send_response(64'h777f, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before thirteenth ordered DMA beat");
    fork
      send_response(64'h7780, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before fourteenth ordered DMA beat");
    fork
      send_response(64'h7781, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before fifteenth ordered DMA beat");
    fork
      send_response(64'h7782, NPU_MEM_OK, 1'b0);
    join
    if (c1_req_ready)
      $fatal(1, "client 1 acquired MIF before final ordered DMA beat");
    fork
      send_response(64'h7783, NPU_MEM_OK, 1'b0);
    join
    if (!c1_req_ready) begin
      @(posedge clk);
      #1;
    end
    if (!c1_req_ready)
      $fatal(1, "ordered DMA lookahead did not release MIF ownership");

    /* Consume the waiting client-1 request before the address-error case. */
    @(posedge clk);
    @(negedge clk);
    c1_req_valid = 1'b0;
    send_response(64'h8888, NPU_MEM_OK, 1'b1);

    /* An internally rejected burst has exactly one ADDR response. */
    c0_req_burst_len = 8'd3;
    c0_req_valid = 1'b1;
    wait (c0_req_ready);
    @(posedge clk);
    @(negedge clk);
    c0_req_valid = 1'b0;
    send_response(64'd0, NPU_MEM_ADDR, 1'b0);
    @(negedge clk);
    c1_req_valid = 1'b1;
    #1;
    if (!c1_req_ready) begin
      @(posedge clk);
      #1;
    end
    if (!c1_req_ready) begin
      $fatal(1, "ADDR response did not release burst ownership");
    end

`ifdef NPU_MIF_TELEMETRY
    if ((dut.mif_telemetry_client0_request_count_q != 64'd12) ||
        (dut.mif_telemetry_client1_request_count_q != 64'd2) ||
        (dut.mif_telemetry_owner0_active_cycle_count_q == 64'd0) ||
        (dut.mif_telemetry_owner1_active_cycle_count_q == 64'd0) ||
        (dut.mif_telemetry_client1_wait_cycle_count_q == 64'd0) ||
        (dut.mif_telemetry_dma_valid_idle_cycle_count_q == 64'd0) ||
        (dut.mif_telemetry_program_valid_idle_cycle_count_q == 64'd0) ||
        (dut.mif_telemetry_no_request_idle_cycle_count_q == 64'd0)) begin
      $fatal(1, "MIF arbiter telemetry did not match the ownership trace");
    end
    $display(
      "MIF_ARBITER_TELEMETRY c0_req=%0d c1_req=%0d c0_owner=%0d c1_owner=%0d c1_wait=%0d dma_valid_idle=%0d program_valid_idle=%0d no_request_idle=%0d",
      dut.mif_telemetry_client0_request_count_q,
      dut.mif_telemetry_client1_request_count_q,
      dut.mif_telemetry_owner0_active_cycle_count_q,
      dut.mif_telemetry_owner1_active_cycle_count_q,
      dut.mif_telemetry_client1_wait_cycle_count_q,
      dut.mif_telemetry_dma_valid_idle_cycle_count_q,
      dut.mif_telemetry_program_valid_idle_cycle_count_q,
      dut.mif_telemetry_no_request_idle_cycle_count_q
    );
`endif

    $display("PASS: MIF arbiter transaction ownership and fairness");
    $finish;
  end

  initial begin
    #10000;
    $fatal(1, "MIF arbiter test timeout");
  end

endmodule
