`timescale 1ns/1ps

/*
 * Share one MIF master between two request sources.  Ownership is held until
 * the complete response transaction has been consumed, so a multi-beat read
 * can never be split between clients.  DMA (client0) may extend its ordered
 * read window while it already owns a read.  If client1 is waiting, one
 * look-ahead burst is still admitted before the window is closed; client1 and
 * writes otherwise remain exclusive.  This mirrors the ordered AR queue in
 * npu_axi_mif_master without changing response ownership mid-stream.
 */
module npu_mif_arbiter #(
  parameter int unsigned READ_OUTSTANDING = 8,
  parameter int unsigned DATA_W = 64,
  // Number of DMA read bursts allowed to remain in flight while the
  // lower-priority client has a request pending.  Keep the conservative
  // default for program/descriptor streams; the data-DMA instance can use a
  // larger value because its AXI master and response ring are already sized
  // for READ_OUTSTANDING bursts.
  parameter int unsigned DMA_WINDOW_WHILE_CLIENT1_WAITS = 2,
  localparam int unsigned READ_COUNT_W = $clog2(READ_OUTSTANDING + 1),
  localparam int unsigned RESPONSE_COUNT_W =
      $clog2(READ_OUTSTANDING * 256 + 1)
) (
  input  logic        clk_i,
  input  logic        reset_n,

  input  logic        client0_req_valid_i,
  output logic        client0_req_ready_o,
  input  logic        client0_req_write_i,
  input  logic [47:0] client0_req_addr_i,
  input  logic [DATA_W-1:0] client0_req_wdata_i,
  input  logic [DATA_W/8-1:0]  client0_req_wstrb_i,
  input  logic [7:0]  client0_req_burst_len_i,
  output logic        client0_rsp_valid_o,
  input  logic        client0_rsp_ready_i,
  output logic [DATA_W-1:0] client0_rsp_rdata_o,
  output logic [2:0]  client0_rsp_status_o,

  input  logic        client1_req_valid_i,
  output logic        client1_req_ready_o,
  input  logic        client1_req_write_i,
  input  logic [47:0] client1_req_addr_i,
  input  logic [DATA_W-1:0] client1_req_wdata_i,
  input  logic [DATA_W/8-1:0]  client1_req_wstrb_i,
  input  logic [7:0]  client1_req_burst_len_i,
  output logic        client1_rsp_valid_o,
  input  logic        client1_rsp_ready_i,
  output logic [DATA_W-1:0] client1_rsp_rdata_o,
  output logic [2:0]  client1_rsp_status_o,

  output logic        mif_req_valid_o,
  input  logic        mif_req_ready_i,
  output logic        mif_req_write_o,
  output logic [47:0] mif_req_addr_o,
  output logic [DATA_W-1:0] mif_req_wdata_o,
  output logic [DATA_W/8-1:0]  mif_req_wstrb_o,
  output logic [7:0]  mif_req_burst_len_o,
  input  logic        mif_rsp_valid_i,
  output logic        mif_rsp_ready_o,
  input  logic [DATA_W-1:0] mif_rsp_rdata_i,
  input  logic [2:0]  mif_rsp_status_i
);
  import npu_rtl_pkg::*;

  logic active_q;
  logic owner_q;
  logic last_owner_q;
  logic [RESPONSE_COUNT_W-1:0] responses_remaining_q;
  logic grant_client0;
  logic grant_client1;
  logic request_fire;
  logic response_fire;
  logic response_is_last;
  logic [READ_COUNT_W-1:0] dma_read_count_q;
  // Prepare every credit result before the response handshake arrives.
  // Preserve these boundaries so resource sharing does not move the late
  // response-ready signal into an arithmetic carry chain.
  wire [RESPONSE_COUNT_W-1:0] request_beats = mif_req_write_o
      ? RESPONSE_COUNT_W'(1)
      : RESPONSE_COUNT_W'(mif_req_burst_len_o) + RESPONSE_COUNT_W'(1);
  (* keep = "true" *) wire [RESPONSE_COUNT_W-1:0] credits_after_push =
      responses_remaining_q + request_beats;
  (* keep = "true" *) wire [RESPONSE_COUNT_W-1:0] credits_after_push_pop =
      responses_remaining_q + (mif_req_write_o ? RESPONSE_COUNT_W'(0)
          : RESPONSE_COUNT_W'(mif_req_burst_len_o));
  (* keep = "true" *) wire [RESPONSE_COUNT_W-1:0] credits_after_pop =
      responses_remaining_q - RESPONSE_COUNT_W'(1);

`ifdef NPU_MIF_TELEMETRY
  /*
   * Simulation-only attribution for the single outstanding MIF transaction.
   * client0 is the DMA data path and client1 is the program sequencer at the
   * current top-level integration.  Waiting means a client has a valid
   * request while an earlier transaction still owns the MIF.
   */
  logic [63:0] mif_telemetry_client0_request_count_q;
  logic [63:0] mif_telemetry_client1_request_count_q;
  logic [63:0] mif_telemetry_owner0_active_cycle_count_q;
  logic [63:0] mif_telemetry_owner1_active_cycle_count_q;
  logic [63:0] mif_telemetry_client0_wait_cycle_count_q;
  logic [63:0] mif_telemetry_client1_wait_cycle_count_q;
  logic [63:0] mif_telemetry_dma_valid_idle_cycle_count_q;
  logic [63:0] mif_telemetry_program_valid_idle_cycle_count_q;
  logic [63:0] mif_telemetry_no_request_idle_cycle_count_q;
`endif

  /* The data DMA owns an independent write context in npu_axi_mif_master.
   * Keep accepting one write while a DMA read stream is active so a writeback
   * can overlap the next read.  Read bursts remain bounded by the fairness
   * window; writes do not consume read-window credits. */
  assign grant_client0 = (!active_q && client0_req_valid_i
                       && (!client1_req_valid_i || last_owner_q)) ||
    (active_q && !owner_q && client0_req_valid_i &&
     (client0_req_write_i ||
      (dma_read_count_q < READ_COUNT_W'(
         client1_req_valid_i ? DMA_WINDOW_WHILE_CLIENT1_WAITS
                             : READ_OUTSTANDING))));
  assign grant_client1 = !active_q && client1_req_valid_i
                       && (!client0_req_valid_i || !last_owner_q);

  assign mif_req_valid_o = grant_client0 || grant_client1;
  assign mif_req_write_o = grant_client1
                         ? client1_req_write_i : client0_req_write_i;
  assign mif_req_addr_o = grant_client1
                        ? client1_req_addr_i : client0_req_addr_i;
  assign mif_req_wdata_o = grant_client1
                         ? client1_req_wdata_i : client0_req_wdata_i;
  assign mif_req_wstrb_o = grant_client1
                         ? client1_req_wstrb_i : client0_req_wstrb_i;
  assign mif_req_burst_len_o = grant_client1
                             ? client1_req_burst_len_i
                             : client0_req_burst_len_i;

  assign client0_req_ready_o = grant_client0 && mif_req_ready_i;
  assign client1_req_ready_o = grant_client1 && mif_req_ready_i;
  assign request_fire = mif_req_valid_o && mif_req_ready_i;

  assign client0_rsp_valid_o = active_q && !owner_q && mif_rsp_valid_i;
  assign client1_rsp_valid_o = active_q && owner_q && mif_rsp_valid_i;
  assign client0_rsp_rdata_o = mif_rsp_rdata_i;
  assign client1_rsp_rdata_o = mif_rsp_rdata_i;
  assign client0_rsp_status_o = mif_rsp_status_i;
  assign client1_rsp_status_o = mif_rsp_status_i;
  assign mif_rsp_ready_o = active_q
                         && (owner_q
                             ? client1_rsp_ready_i
                             : client0_rsp_ready_i);
  assign response_fire = mif_rsp_valid_i && mif_rsp_ready_o;

  /*
   * The MIF master returns one internal response when its address check
   * rejects a request.  All accepted AXI reads still return every requested
   * beat, including beats carrying SLVERR/DECERR/PROTOCOL status.
   */
  assign response_is_last = (responses_remaining_q == RESPONSE_COUNT_W'(1))
                          || (mif_rsp_status_i == NPU_MEM_ADDR);

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_q <= 1'b0;
      owner_q <= 1'b0;
      last_owner_q <= 1'b1;
      responses_remaining_q <= '0;
      dma_read_count_q <= '0;
`ifdef NPU_MIF_TELEMETRY
      mif_telemetry_client0_request_count_q <= 64'd0;
      mif_telemetry_client1_request_count_q <= 64'd0;
      mif_telemetry_owner0_active_cycle_count_q <= 64'd0;
      mif_telemetry_owner1_active_cycle_count_q <= 64'd0;
      mif_telemetry_client0_wait_cycle_count_q <= 64'd0;
      mif_telemetry_client1_wait_cycle_count_q <= 64'd0;
      mif_telemetry_dma_valid_idle_cycle_count_q <= 64'd0;
      mif_telemetry_program_valid_idle_cycle_count_q <= 64'd0;
      mif_telemetry_no_request_idle_cycle_count_q <= 64'd0;
`endif
    end else begin
`ifdef NPU_MIF_TELEMETRY
      if (!active_q) begin
        if (client0_req_valid_i)
          mif_telemetry_dma_valid_idle_cycle_count_q <=
              mif_telemetry_dma_valid_idle_cycle_count_q + 64'd1;
        if (client1_req_valid_i)
          mif_telemetry_program_valid_idle_cycle_count_q <=
              mif_telemetry_program_valid_idle_cycle_count_q + 64'd1;
        if (!client0_req_valid_i && !client1_req_valid_i)
          mif_telemetry_no_request_idle_cycle_count_q <=
              mif_telemetry_no_request_idle_cycle_count_q + 64'd1;
      end
      if (active_q) begin
        if (owner_q) begin
          mif_telemetry_owner1_active_cycle_count_q <=
              mif_telemetry_owner1_active_cycle_count_q + 64'd1;
        end else begin
          mif_telemetry_owner0_active_cycle_count_q <=
              mif_telemetry_owner0_active_cycle_count_q + 64'd1;
        end
        if (client0_req_valid_i) begin
          mif_telemetry_client0_wait_cycle_count_q <=
              mif_telemetry_client0_wait_cycle_count_q + 64'd1;
        end
        if (client1_req_valid_i) begin
          mif_telemetry_client1_wait_cycle_count_q <=
              mif_telemetry_client1_wait_cycle_count_q + 64'd1;
        end
      end
      if (request_fire) begin
        if (grant_client1) begin
          mif_telemetry_client1_request_count_q <=
              mif_telemetry_client1_request_count_q + 64'd1;
        end else begin
          mif_telemetry_client0_request_count_q <=
              mif_telemetry_client0_request_count_q + 64'd1;
        end
      end
`endif
      /* A returning R beat may coincide with acceptance of a following DMA
       * burst.  Account both events in one assignment so no response credit
       * is lost.  The arbiter deliberately retains the accepted-burst count
       * until the aggregate response stream drains: it can fill four AR
       * slots, while ownership still changes only at a clean stream boundary. */
      if (request_fire && response_fire && active_q) begin
        responses_remaining_q <= credits_after_push_pop;
        if (!mif_req_write_o) begin
          if (response_is_last)
            dma_read_count_q <= READ_COUNT_W'(1);
          else
            dma_read_count_q <= dma_read_count_q + 1'b1;
        end
      end else if (request_fire) begin
        if (!active_q) begin
          active_q <= 1'b1;
          owner_q <= grant_client1;
          last_owner_q <= grant_client1;
          responses_remaining_q <= request_beats;
          dma_read_count_q <= mif_req_write_o
            ? '0 : READ_COUNT_W'(1);
        end else begin
          /* Only the active DMA read owner reaches this path. */
          responses_remaining_q <= credits_after_push;
          if (!mif_req_write_o)
            dma_read_count_q <= dma_read_count_q + 1'b1;
        end
      end else if (response_fire) begin
        if (response_is_last) begin
          active_q <= 1'b0;
          responses_remaining_q <= '0;
          dma_read_count_q <= '0;
        end else begin
          responses_remaining_q <= credits_after_pop;
        end
      end
    end
  end

endmodule
