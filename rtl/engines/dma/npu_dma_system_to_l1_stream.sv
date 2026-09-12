module npu_dma_system_to_l1_stream (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          start_i,
  input  logic [20:0]   dst_addr_i,
  input  logic [47:0]   src_addr_i,
  input  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0] beats_i,

  /*
   * One look-ahead burst may be submitted while this burst is flowing into
   * L1.  The MIF returns both requests in AXI ID order, so the stream can
   * treat them as one contiguous beat sequence.  Keeping the look-ahead at
   * one burst limits the required return bookkeeping to two entries.
   */
  input  logic          prefetch_fire_i,
  input  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
                       prefetch_beats_i,
  output logic          prefetch_issued_o,
  output logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W:0]
                       completed_beats_o,

  output logic          active_o,
  output logic          done_o,
  output logic          error_o,
  output logic [2:0]    error_status_o,
  output logic [47:0]   error_addr_o,

  input  logic          mif_rsp_valid_i,
  output logic          mif_rsp_ready_o,
  input  logic [63:0]   mif_rsp_rdata_i,
  input  logic [2:0]    mif_rsp_status_i,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [2:0]    l1_rsp_status_i
);

  import npu_engine_pkg::*;

  logic          active_q;
  logic [20:0]   dst_addr_q;
  logic [47:0]   src_addr_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] beats_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] read_count_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] write_issued_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] write_completed_q;
  logic [1:0]    fifo_count_q;
  logic [63:0]   fifo_data0_q;
  logic [63:0]   fifo_data1_q;
  logic          done_q;
  logic          error_valid_q;
  logic [2:0]    error_status_q;
  logic [47:0]   error_addr_q;
  logic          prefetch_used_q;

  wire [47:0] current_mif_error_addr = src_addr_q +
    {35'd0, read_count_q, 3'b000};
  wire [47:0] current_l1_error_addr = {27'd0, dst_addr_q} +
    {35'd0, write_completed_q, 3'b000};

  logic          mif_rsp_fire;
  logic          fifo_push;
  logic          l1_req_fire;
  logic          l1_rsp_fire;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] read_count_next;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] write_issued_next;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] write_completed_next;
  logic [NPU_DMA_FAST_BEAT_COUNT_W:0] beats_next;
  logic [2:0]    fifo_count_next;
  logic          transfer_finished;

  /*
   * The two entries decouple an AXI read beat from a synchronous L1 write.
   * One entry may be removed while the other is accepted in the same clock.
   */
  assign l1_req_valid_o = active_q && fifo_count_q != 0;
  assign l1_req_write_o = 1'b1;
  assign l1_req_addr_o = dst_addr_q + {8'd0, write_issued_q, 3'b000};
  assign l1_req_wdata_o = fifo_data0_q;
  assign l1_req_wstrb_o = 8'hff;
  assign l1_req_fire = l1_req_valid_o && l1_req_ready_i;

  assign l1_rsp_ready_o = active_q &&
    (write_issued_q != write_completed_q);
  assign l1_rsp_fire = l1_rsp_valid_i && l1_rsp_ready_o;

  assign mif_rsp_ready_o = active_q &&
    ((fifo_count_q < 2) || l1_req_fire);
  assign mif_rsp_fire = mif_rsp_valid_i && mif_rsp_ready_o;
  assign fifo_push = mif_rsp_fire && mif_rsp_status_i == 3'd0;

  always_comb begin
    read_count_next = read_count_q + (mif_rsp_fire ? 10'd1 : 10'd0);
    write_issued_next = write_issued_q + (l1_req_fire ? 10'd1 : 10'd0);
    write_completed_next = write_completed_q +
      (l1_rsp_fire ? 10'd1 : 10'd0);
    beats_next = beats_q + (prefetch_fire_i ? {1'b0, prefetch_beats_i} : 10'd0);
    fifo_count_next = {1'b0, fifo_count_q} + (fifo_push ? 3'd1 : 3'd0) -
      (l1_req_fire ? 3'd1 : 3'd0);
    transfer_finished = active_q && read_count_next == beats_next &&
      fifo_count_next == 0 && write_issued_next == write_completed_next;
  end

  assign active_o = active_q;
  assign done_o = done_q;
  /* Keep this result through done_o so the controller advances by both bursts. */
  assign prefetch_issued_o = prefetch_used_q;
  assign completed_beats_o = beats_q;
  assign error_o = error_valid_q ||
    (mif_rsp_fire && mif_rsp_status_i != 3'd0) ||
    (l1_rsp_fire && l1_rsp_status_i != 3'd0);
  assign error_status_o = error_valid_q ? error_status_q :
    (mif_rsp_fire && mif_rsp_status_i != 3'd0 ? mif_rsp_status_i :
     (l1_rsp_fire && l1_rsp_status_i != 3'd0 ? l1_rsp_status_i : 3'd0));
  assign error_addr_o = error_valid_q ? error_addr_q :
    (mif_rsp_fire && mif_rsp_status_i != 3'd0
      ? current_mif_error_addr
      : (l1_rsp_fire && l1_rsp_status_i != 3'd0
        ? current_l1_error_addr
        : 48'd0));

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_q <= 1'b0;
      dst_addr_q <= 21'd0;
      src_addr_q <= 48'd0;
      beats_q <= 10'd0;
      read_count_q <= 10'd0;
      write_issued_q <= 10'd0;
      write_completed_q <= 10'd0;
      fifo_count_q <= 2'd0;
      fifo_data0_q <= 64'd0;
      fifo_data1_q <= 64'd0;
      done_q <= 1'b0;
      error_valid_q <= 1'b0;
      error_status_q <= 3'd0;
      error_addr_q <= 48'd0;
      prefetch_used_q <= 1'b0;
    end else begin
      /*
       * Completion crosses into the DMA controller through a register.  The
       * final L1 response therefore cannot drive the controller and DMA
       * cursor enables in the same cycle.
       */
      done_q <= 1'b0;
      if (start_i) begin
        active_q <= 1'b1;
        dst_addr_q <= dst_addr_i;
        src_addr_q <= src_addr_i;
        beats_q <= {1'b0, beats_i};
        read_count_q <= 10'd0;
        write_issued_q <= 10'd0;
        write_completed_q <= 10'd0;
        fifo_count_q <= 2'd0;
        error_valid_q <= 1'b0;
        error_status_q <= 3'd0;
        error_addr_q <= 48'd0;
        prefetch_used_q <= 1'b0;
      end else if (active_q) begin
        if (prefetch_fire_i && !prefetch_used_q && prefetch_beats_i != 0) begin
          beats_q <= beats_next;
          prefetch_used_q <= 1'b1;
        end
        if (mif_rsp_fire && mif_rsp_status_i != 3'd0 &&
            !error_valid_q) begin
          error_valid_q <= 1'b1;
          error_status_q <= mif_rsp_status_i;
          error_addr_q <= current_mif_error_addr;
        end else if (l1_rsp_fire && l1_rsp_status_i != 3'd0 &&
                     !error_valid_q) begin
          error_valid_q <= 1'b1;
          error_status_q <= l1_rsp_status_i;
          error_addr_q <= current_l1_error_addr;
        end

        case ({fifo_push, l1_req_fire})
          2'b10: begin
            if (fifo_count_q == 0)
              fifo_data0_q <= mif_rsp_rdata_i;
            else
              fifo_data1_q <= mif_rsp_rdata_i;
            fifo_count_q <= fifo_count_q + 2'd1;
          end
          2'b01: begin
            if (fifo_count_q == 2)
              fifo_data0_q <= fifo_data1_q;
            fifo_count_q <= fifo_count_q - 2'd1;
          end
          2'b11: begin
            if (fifo_count_q == 1)
              fifo_data0_q <= mif_rsp_rdata_i;
            else begin
              fifo_data0_q <= fifo_data1_q;
              fifo_data1_q <= mif_rsp_rdata_i;
            end
          end
          default: begin
          end
        endcase

        read_count_q <= read_count_next;
        write_issued_q <= write_issued_next;
        write_completed_q <= write_completed_next;
        if (transfer_finished) begin
          active_q <= 1'b0;
          done_q <= 1'b1;
        end
      end
    end
  end
endmodule
