module tb_npu_dma_system_to_l1_stream_prefetch;
  import npu_engine_pkg::*;

  localparam logic [8:0] INITIAL_BEATS = 9'd256;
  localparam logic [8:0] PREFETCH_BEATS = 9'd256;
  localparam logic [9:0] TRANSFER_BEATS = 10'd768;
  localparam integer TRANSFER_BEATS_INT = 768;
  localparam logic [47:0] SOURCE_BASE = 48'h0000_0000_1000;
  localparam logic [20:0] DESTINATION_BASE = 21'h100200;

  logic clk;
  logic reset_n;
  logic start;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] beats;
  logic prefetch_fire;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] prefetch_beats;
  logic [1:0] prefetch_count;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] completed_beats;
  logic active;
  logic done;
  logic error;
  logic [2:0] error_status;
  logic [47:0] error_addr;
  logic mif_rsp_valid;
  logic mif_rsp_ready;
  logic [63:0] mif_rsp_rdata;
  logic [2:0] mif_rsp_status;
  integer mif_rsp_count;
  logic l1_req_valid;
  logic l1_req_ready;
  logic l1_req_write;
  logic [20:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid;
  logic l1_rsp_ready;
  logic [2:0] l1_rsp_status;
  integer l1_write_count;
  integer l1_response_count;
  logic [63:0] l1_written_data [0:TRANSFER_BEATS_INT-1];

  function automatic logic [20:0] expected_l1_address(
    input logic [16:0] write_index
  );
    return DESTINATION_BASE + {write_index, 3'b000};
  endfunction

  npu_dma_system_to_l1_stream dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .start_i(start),
    .dst_addr_i(DESTINATION_BASE),
    .src_addr_i(SOURCE_BASE),
    .beats_i(beats),
    .prefetch_fire_i(prefetch_fire),
    .prefetch_beats_i(prefetch_beats),
    .prefetch_count_o(prefetch_count),
    .completed_beats_o(completed_beats),
    .active_o(active),
    .done_o(done),
    .error_o(error),
    .error_status_o(error_status),
    .error_addr_o(error_addr),
    .mif_rsp_valid_i(mif_rsp_valid),
    .mif_rsp_ready_o(mif_rsp_ready),
    .mif_rsp_rdata_i(mif_rsp_rdata),
    .mif_rsp_status_i(mif_rsp_status),
    .l1_req_valid_o(l1_req_valid),
    .l1_req_ready_i(l1_req_ready),
    .l1_req_write_o(l1_req_write),
    .l1_req_addr_o(l1_req_addr),
    .l1_req_wdata_o(l1_req_wdata),
    .l1_req_wstrb_o(l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid),
    .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_status_i(l1_rsp_status)
  );

  /* The two look-ahead AR handshakes happen while the first response burst
   * is draining.  Responses stay ordered, as required by the stream FIFO. */
  assign prefetch_fire = active && (prefetch_count < 2);
  assign prefetch_beats = PREFETCH_BEATS;
  assign mif_rsp_valid = active && mif_rsp_count < TRANSFER_BEATS_INT;
  assign mif_rsp_rdata = 64'(mif_rsp_count);
  assign mif_rsp_status = 3'd0;
  assign l1_req_ready = !l1_rsp_valid;
  assign l1_rsp_status = 3'd0;

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n)
      mif_rsp_count <= 0;
    else if (mif_rsp_valid && mif_rsp_ready)
      mif_rsp_count <= mif_rsp_count + 1;
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      l1_rsp_valid <= 1'b0;
      l1_write_count <= 0;
      l1_response_count <= 0;
    end else begin
      if (l1_rsp_valid && l1_rsp_ready) begin
        l1_rsp_valid <= 1'b0;
        l1_response_count <= l1_response_count + 1;
      end
      if (l1_req_valid && l1_req_ready) begin
        if (!l1_req_write || l1_req_wstrb != 8'hff)
          $fatal(1, "malformed L1 write");
        if (l1_req_addr != expected_l1_address(17'(l1_write_count)))
          $fatal(1, "L1 address %05x expected %05x", l1_req_addr,
                 expected_l1_address(17'(l1_write_count)));
        l1_written_data[l1_write_count] <= l1_req_wdata;
        l1_write_count <= l1_write_count + 1;
        l1_rsp_valid <= 1'b1;
      end
    end
  end

  initial begin
    integer timeout;
    integer index;
    clk = 1'b0;
    reset_n = 1'b0;
    start = 1'b0;
    beats = INITIAL_BEATS;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    @(negedge clk);
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;

    timeout = 0;
    while (!done && timeout < 6000) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (!done)
      $fatal(1, "prefetch stream timeout");
    if (error || mif_rsp_count != TRANSFER_BEATS_INT ||
        l1_write_count != TRANSFER_BEATS_INT ||
        l1_response_count != TRANSFER_BEATS_INT ||
        prefetch_count != 2 ||
        error_status != 3'd0 || error_addr != 48'd0 ||
        completed_beats != TRANSFER_BEATS)
      $fatal(1, "prefetch result error=%0d reads=%0d writes=%0d responses=%0d count=%0d completed=%0d",
             error, mif_rsp_count, l1_write_count, l1_response_count,
             prefetch_count, completed_beats);
    for (index = 0; index < TRANSFER_BEATS_INT; index = index + 1)
      if (l1_written_data[index] !== 64'(index))
        $fatal(1, "data[%0d]=%016x expected %0d", index,
               l1_written_data[index], index);
    $display("TB_DMA_STREAM_PREFETCH bursts=3 beats=%0d cycles=%0d",
             TRANSFER_BEATS, timeout);
    $display("tb_npu_dma_system_to_l1_stream_prefetch PASS");
    $finish;
  end

  initial begin
    #100us;
    $fatal(1, "tb_npu_dma_system_to_l1_stream_prefetch global timeout");
  end
endmodule
