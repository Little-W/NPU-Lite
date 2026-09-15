`timescale 1ns/1ps

module tb_ddr_sim_axi_read_queue;
  logic clk = 1'b0;
  logic reset_n = 1'b0;
  logic [1:0] arid;
  logic [63:0] araddr;
  logic [7:0] arlen;
  logic arvalid;
  wire arready;
  wire [1:0] rid;
  wire [63:0] rdata;
  wire [1:0] rresp;
  wire rlast;
  wire rvalid;
  logic rready = 1'b1;
  integer beat_count = 0;
  logic saw_read_data = 1'b0;

  always #5 clk = ~clk;

  ddr_sim_axi_controller #(
    .C_S_AXI_ID_WIDTH(2),
    .BASE_ADDR(64'h0000_0010_0000_0000),
    .MEMORY_BYTES(64'd65536),
    .ENABLE_DDR_TIMING(1'b1),
    .DDR_T_RCD(4),
    .DDR_T_CL(4),
    .DDR_T_RP(4),
    .DDR_T_CCD(1),
    .READ_QUEUE_DEPTH(4)
  ) dut (
    .S_AXI_ACLK(clk), .S_AXI_ARESETN(reset_n),
    .S_AXI_AWID('0), .S_AXI_AWADDR('0), .S_AXI_AWLEN('0),
    .S_AXI_AWSIZE(3'd3), .S_AXI_AWBURST(2'b01), .S_AXI_AWLOCK(1'b0),
    .S_AXI_AWCACHE('0), .S_AXI_AWPROT('0), .S_AXI_AWQOS('0),
    .S_AXI_AWVALID(1'b0), .S_AXI_AWREADY(), .S_AXI_WDATA('0),
    .S_AXI_WSTRB('0), .S_AXI_WLAST(1'b0), .S_AXI_WVALID(1'b0),
    .S_AXI_WREADY(), .S_AXI_BID(), .S_AXI_BRESP(), .S_AXI_BVALID(),
    .S_AXI_BREADY(1'b1),
    .S_AXI_ARID(arid), .S_AXI_ARADDR(araddr), .S_AXI_ARLEN(arlen),
    .S_AXI_ARSIZE(3'd3), .S_AXI_ARBURST(2'b01), .S_AXI_ARLOCK(1'b0),
    .S_AXI_ARCACHE('0), .S_AXI_ARPROT('0), .S_AXI_ARQOS('0),
    .S_AXI_ARVALID(arvalid), .S_AXI_ARREADY(arready),
    .S_AXI_RID(rid), .S_AXI_RDATA(rdata), .S_AXI_RRESP(rresp),
    .S_AXI_RLAST(rlast), .S_AXI_RVALID(rvalid), .S_AXI_RREADY(rready)
  );

  task automatic submit_read(
    input logic [1:0] request_id,
    input logic [63:0] request_address,
    input logic [7:0] request_len
  );
    begin
      @(negedge clk);
      arid = request_id;
      araddr = request_address;
      arlen = request_len;
      arvalid = 1'b1;
      do @(posedge clk); while (!arready);
      @(negedge clk);
      arvalid = 1'b0;
    end
  endtask

  always @(posedge clk) begin
    if (reset_n && rvalid && rready) begin
      saw_read_data <= 1'b1;
      if (rresp != 2'b00 || rdata != 64'd0)
        $fatal(1, "unexpected DDR read response");
      if (beat_count < 4 && rid != 2'd1)
        $fatal(1, "first burst ID changed at beat %0d", beat_count);
      if (beat_count >= 4 && beat_count < 7 && rid != 2'd2)
        $fatal(1, "second burst ID changed at beat %0d", beat_count);
      if (beat_count == 7 && rid != 2'd3)
        $fatal(1, "third burst ID changed at beat %0d", beat_count);
      if (beat_count == 8 && rid != 2'd0)
        $fatal(1, "fourth burst ID changed at beat %0d", beat_count);
      if (beat_count == 9 && rid != 2'd1)
        $fatal(1, "fifth burst ID changed at beat %0d", beat_count);
      if (rlast != (beat_count == 3 || beat_count == 6 ||
                    beat_count == 7 || beat_count == 8 || beat_count == 9))
        $fatal(1, "wrong RLAST at beat %0d", beat_count);
      beat_count <= beat_count + 1;
      if (beat_count == 9) begin
        $display("PASS: DDR read queue accepts five AR and returns 4+3+1+1+1 beats in order");
        $finish;
      end
    end
  end

  initial begin
    arid = '0;
    araddr = '0;
    arlen = '0;
    arvalid = 1'b0;
    repeat (3) @(posedge clk);
    reset_n = 1'b1;
    @(posedge clk);

    submit_read(2'd1, 64'h0000_0010_0000_0000, 8'd3);
    submit_read(2'd2, 64'h0000_0010_0000_0100, 8'd2);
    submit_read(2'd3, 64'h0000_0010_0000_0200, 8'd0);
    submit_read(2'd0, 64'h0000_0010_0000_0300, 8'd0);
    submit_read(2'd1, 64'h0000_0010_0000_0400, 8'd0);
    // The first burst may already be returning by the time the final queued
    // request is sampled; response ordering below is the contract that
    // matters once the FIFO is populated.

    // A fifth AR cannot enter until one queued burst is promoted.
    @(negedge clk);
    arid = 2'd1;
    araddr = 64'h0000_0010_0000_0500;
    arlen = 8'd0;
    arvalid = 1'b1;
    @(posedge clk);
    if (arready)
      $fatal(1, "DDR model accepted a fifth outstanding AR");
    @(negedge clk);
    arvalid = 1'b0;

    repeat (80) @(posedge clk);
    $fatal(1, "DDR read queue test timed out after %0d beats", beat_count);
  end
endmodule
