`timescale 1ns/1ps

module tb_npu_dma_axis_rx_stream;
  logic clk;
  logic reset_n;
  logic start;
  logic [47:0] dst_addr;
  logic [20:0] byte_count;
  logic active;
  logic done;
  logic protocol_error;
  logic bus_error;
  logic [2:0] bus_error_status;
  logic [47:0] fault_addr;
  logic [63:0] tdata;
  logic [7:0] tkeep;
  logic tlast;
  logic tvalid;
  logic tready;
  logic req_valid;
  logic req_ready;
  logic req_write;
  logic [47:0] req_addr;
  logic [63:0] req_wdata;
  logic [7:0] req_wstrb;
  logic [7:0] req_burst_len;
  logic rsp_valid;
  logic rsp_ready;
  logic [2:0] rsp_status;
  logic rsp_pending;
  integer write_count;
  logic [47:0] write_addr [0:1];
  logic [7:0] write_strb [0:1];
  logic [63:0] write_data [0:1];

  npu_dma_axis_rx_stream dut (
    .clk_i(clk), .reset_n(reset_n), .start_i(start),
    .dst_addr_i(dst_addr), .byte_count_i(byte_count),
    .active_o(active), .done_o(done), .protocol_error_o(protocol_error),
    .bus_error_o(bus_error), .bus_error_status_o(bus_error_status),
    .fault_addr_o(fault_addr), .s_axis_tdata_i(tdata),
    .s_axis_tkeep_i(tkeep), .s_axis_tlast_i(tlast),
    .s_axis_tvalid_i(tvalid), .s_axis_tready_o(tready),
    .mif_req_valid_o(req_valid), .mif_req_ready_i(req_ready),
    .mif_req_write_o(req_write), .mif_req_addr_o(req_addr),
    .mif_req_wdata_o(req_wdata), .mif_req_wstrb_o(req_wstrb),
    .mif_req_burst_len_o(req_burst_len), .mif_rsp_valid_i(rsp_valid),
    .mif_rsp_ready_o(rsp_ready), .mif_rsp_status_i(rsp_status)
  );

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      rsp_valid <= 1'b0;
      rsp_pending <= 1'b0;
      write_count <= 0;
    end else begin
      if (req_valid && req_ready) begin
        if (!req_write || req_burst_len != 0)
          $fatal(1, "DMA stream issued a non-single-beat write");
        write_addr[write_count] <= req_addr;
        write_strb[write_count] <= req_wstrb;
        write_data[write_count] <= req_wdata;
        write_count <= write_count + 1;
        rsp_pending <= 1'b1;
      end
      if (rsp_valid && rsp_ready)
        rsp_valid <= 1'b0;
      else if (rsp_pending) begin
        rsp_valid <= 1'b1;
        rsp_pending <= 1'b0;
      end
    end
  end

  task automatic send_beat(
    input logic [63:0] data,
    input logic [7:0] keep,
    input logic last
  );
    begin
      @(negedge clk);
      tdata = data;
      tkeep = keep;
      tlast = last;
      tvalid = 1'b1;
      do @(posedge clk); while (!tready);
      @(negedge clk);
      tvalid = 1'b0;
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    start = 1'b0;
    dst_addr = 48'd0;
    byte_count = 21'd0;
    tdata = 64'd0;
    tkeep = 8'd0;
    tlast = 1'b0;
    tvalid = 1'b0;
    req_ready = 1'b1;
    rsp_valid = 1'b0;
    rsp_pending = 1'b0;
    rsp_status = 3'd0;
    write_count = 0;
    repeat (3) @(posedge clk);
    reset_n = 1'b1;

    @(negedge clk);
    dst_addr = 48'h0000_0000_1000;
    byte_count = 21'd13;
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;
    send_beat(64'h0706_0504_0302_0100, 8'hff, 1'b0);
    send_beat(64'h0000_0000_0c0b_0a09, 8'h1f, 1'b1);
    wait (done);
    @(posedge clk);
    if (write_count != 2 || write_addr[0] != 48'h1000 ||
        write_addr[1] != 48'h1008 || write_strb[0] != 8'hff ||
        write_strb[1] != 8'h1f || write_data[0] != 64'h0706_0504_0302_0100 ||
        write_data[1] != 64'h0000_0000_0c0b_0a09 || protocol_error ||
        bus_error || bus_error_status != 3'd0)
      $fatal(1, "DMA stream write contract failed");

    @(negedge clk);
    dst_addr = 48'h0000_0000_2000;
    byte_count = 21'd4;
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;
    send_beat(64'h0000_0000_dead_beef, 8'h0f, 1'b0);
    wait (protocol_error);
    if (active || !protocol_error || fault_addr != 48'h2000)
      $fatal(1, "DMA stream accepted malformed TLAST");
    $display("TB_DMA_AXIS_RX_STREAM_PASS writes=%0d", write_count);
    $finish;
  end
endmodule
