module tb_npu_dma_system_to_l1_stream;
  import npu_engine_pkg::*;

  localparam integer TRANSFER_BEATS = 256;
  localparam integer ERROR_BEAT = 17;
  localparam logic [47:0] SOURCE_BASE = 48'h0000_0000_1000;
  localparam logic [20:0] DESTINATION_BASE = 21'h100200;
  localparam logic [2:0] MIF_STATUS_OK = 3'd0;
  localparam logic [2:0] MIF_STATUS_SLVERR = 3'd3;
  localparam logic [47:0] ERROR_ADDRESS =
    SOURCE_BASE + 48'(ERROR_BEAT * 8);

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
  logic [63:0] l1_written_data [0:TRANSFER_BEATS-1];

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

  // The source advances only after the stream accepts an R beat.  It thus
  // observes the stream's two-entry backpressure while still sending every
  // beat belonging to the one outstanding AXI read transaction.
  assign mif_rsp_valid = active && mif_rsp_count < TRANSFER_BEATS;
  assign mif_rsp_rdata = 64'(mif_rsp_count);
  assign mif_rsp_status = mif_rsp_count == ERROR_BEAT
    ? MIF_STATUS_SLVERR : MIF_STATUS_OK;

  // One pending L1 response makes writes deliberately slower than the source
  // and forces the stream FIFO to fill.  It models a synchronous L1 port,
  // not a second AXI request.
  assign l1_req_ready = !l1_rsp_valid;
  assign l1_rsp_status = MIF_STATUS_OK;

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      mif_rsp_count <= 0;
    end else if (mif_rsp_valid && mif_rsp_ready) begin
      mif_rsp_count <= mif_rsp_count + 1;
    end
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
          $fatal(1, "stream issued a malformed L1 write");
        if (l1_req_addr != expected_l1_address(17'(l1_write_count)))
          $fatal(1, "stream L1 address %05x expected %05x",
                 l1_req_addr, expected_l1_address(17'(l1_write_count)));
        l1_written_data[l1_write_count] <= l1_req_wdata;
        l1_write_count <= l1_write_count + 1;
        l1_rsp_valid <= 1'b1;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (done) begin
      if (mif_rsp_count != TRANSFER_BEATS)
        $fatal(1, "stream completed before draining all R beats: %0d/%0d",
               mif_rsp_count, TRANSFER_BEATS);
      if (l1_write_count != TRANSFER_BEATS - 1 ||
          l1_response_count != TRANSFER_BEATS - 1)
        $fatal(1, "stream completion writes=%0d responses=%0d expected=%0d",
               l1_write_count, l1_response_count, TRANSFER_BEATS - 1);
    end
  end

  initial begin
    integer timeout;
    integer index;
    integer expected_source_index;
    clk = 1'b0;
    reset_n = 1'b0;
    start = 1'b0;
    beats = NPU_DMA_FAST_MAX_BEATS;
    prefetch_fire = 1'b0;
    prefetch_beats = 9'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    @(negedge clk);
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;

    timeout = 0;
    while (!done && timeout < 2000) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (!done)
      $fatal(1, "stream error-drain timeout");
    if (mif_rsp_count != TRANSFER_BEATS)
      $fatal(1, "stream accepted %0d R beats expected %0d",
             mif_rsp_count, TRANSFER_BEATS);
    if (!error || error_status != MIF_STATUS_SLVERR ||
        error_addr != ERROR_ADDRESS)
      $fatal(1, "stream error mismatch valid=%0d status=%0d addr=%012x",
             error, error_status, error_addr);
    if (l1_write_count != TRANSFER_BEATS - 1 ||
        l1_response_count != TRANSFER_BEATS - 1)
      $fatal(1, "stream drained with writes=%0d responses=%0d",
             l1_write_count, l1_response_count);
    if (prefetch_count != 0 || completed_beats != 10'(TRANSFER_BEATS))
      $fatal(1, "unexpected prefetch state issued=%0d completed=%0d",
             prefetch_count, completed_beats);
    for (index = 0; index < TRANSFER_BEATS - 1; index = index + 1) begin
      expected_source_index = index < ERROR_BEAT ? index : index + 1;
      if (l1_written_data[index] !== 64'(expected_source_index))
        $fatal(1, "stream data[%0d]=%016x expected source beat %0d",
               index, l1_written_data[index], expected_source_index);
    end

    $display("TB_DMA_STREAM_ERROR_DRAIN beats=%0d accepted_r=%0d l1_writes=%0d",
             TRANSFER_BEATS, mif_rsp_count, l1_write_count);
    $display("tb_npu_dma_system_to_l1_stream PASS");
    $finish;
  end

  initial begin
    #100us;
    $fatal(1, "tb_npu_dma_system_to_l1_stream global timeout");
  end
endmodule
