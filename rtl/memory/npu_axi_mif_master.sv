module npu_axi_mif_master #(
  parameter int unsigned AXI_ADDR_W = 40,
  parameter int unsigned AXI_ID_W   = 8,
  parameter int unsigned DATA_W = 64,
  localparam int unsigned BYTE_LANES = DATA_W / 8,
  localparam int unsigned BYTE_SHIFT = $clog2(BYTE_LANES),
  parameter int unsigned READ_OUTSTANDING = 8,
  localparam int unsigned READ_PTR_W =
      (READ_OUTSTANDING <= 1) ? 1 : $clog2(READ_OUTSTANDING),
  localparam int unsigned READ_COUNT_W = $clog2(READ_OUTSTANDING + 1)
) (
  input  logic                  clk_i,
  input  logic                  reset_n,

  input  logic                  req_valid_i,
  output logic                  req_ready_o,
  input  logic                  req_write_i,
  input  logic [47:0]           req_addr_i,
  input  logic [DATA_W-1:0]           req_wdata_i,
  input  logic [BYTE_LANES-1:0]            req_wstrb_i,
  input  logic [7:0]            req_burst_len_i,

  output logic                  rsp_valid_o,
  input  logic                  rsp_ready_i,
  output logic [DATA_W-1:0]           rsp_rdata_o,
  output logic [2:0]            rsp_status_o,

  input  logic [47:0]           addr_base_i,
  input  logic [47:0]           addr_limit_i,

  output logic [AXI_ID_W-1:0]   m_axi_awid_o,
  output logic [AXI_ADDR_W-1:0] m_axi_awaddr_o,
  output logic [7:0]            m_axi_awlen_o,
  output logic [2:0]            m_axi_awsize_o,
  output logic [1:0]            m_axi_awburst_o,
  output logic                  m_axi_awlock_o,
  output logic [3:0]            m_axi_awcache_o,
  output logic [2:0]            m_axi_awprot_o,
  output logic [3:0]            m_axi_awqos_o,
  output logic                  m_axi_awvalid_o,
  input  logic                  m_axi_awready_i,

  output logic [DATA_W-1:0]           m_axi_wdata_o,
  output logic [BYTE_LANES-1:0]            m_axi_wstrb_o,
  output logic                  m_axi_wlast_o,
  output logic                  m_axi_wvalid_o,
  input  logic                  m_axi_wready_i,

  input  logic [AXI_ID_W-1:0]   m_axi_bid_i,
  input  logic [1:0]            m_axi_bresp_i,
  input  logic                  m_axi_bvalid_i,
  output logic                  m_axi_bready_o,

  output logic [AXI_ID_W-1:0]   m_axi_arid_o,
  output logic [AXI_ADDR_W-1:0] m_axi_araddr_o,
  output logic [7:0]            m_axi_arlen_o,
  output logic [2:0]            m_axi_arsize_o,
  output logic [1:0]            m_axi_arburst_o,
  output logic                  m_axi_arlock_o,
  output logic [3:0]            m_axi_arcache_o,
  output logic [2:0]            m_axi_arprot_o,
  output logic [3:0]            m_axi_arqos_o,
  output logic                  m_axi_arvalid_o,
  input  logic                  m_axi_arready_i,

  input  logic [AXI_ID_W-1:0]   m_axi_rid_i,
  input  logic [DATA_W-1:0]           m_axi_rdata_i,
  input  logic [1:0]            m_axi_rresp_i,
  input  logic                  m_axi_rlast_i,
  input  logic                  m_axi_rvalid_i,
  output logic                  m_axi_rready_o,

  input  logic                  error_clear_i,
  output logic                  error_valid_o,
  output logic [47:0]           error_addr_o,
  output logic [2:0]            error_status_o,
  output logic                  mif_idle_o
);
  import npu_rtl_pkg::*;
  // burst_len 计数的是当前配置的物理拍，地址保持 byte 寻址。
  initial begin
    if (!(DATA_W == 64 || DATA_W == 128 || DATA_W == 256))
      $fatal(1,"MIF DATA_W must be 64, 128 or 256");
    if (AXI_ADDR_W < 12 || AXI_ADDR_W > 48)
      $fatal(1,"unsupported MIF address width");
  end

  typedef enum logic [2:0] {
    MIF_IDLE,
    MIF_READ_ADDR,
    MIF_READ_DATA,
    MIF_WRITE_ISSUE,
    MIF_WRITE_RESP,
    MIF_INTERNAL_RESP
  } mif_state_e;

  mif_state_e state_q;
  logic [47:0] req_addr_q;
  logic [DATA_W-1:0] req_wdata_q;
  logic [BYTE_LANES-1:0] req_wstrb_q;
  logic [AXI_ADDR_W-1:0] axi_addr_q;
  logic [8:0] read_beats_remaining_q;
  logic [AXI_ADDR_W-1:0] read_addr_q [READ_OUTSTANDING];
  logic [8:0] read_beats_q [READ_OUTSTANDING];
  logic [READ_PTR_W-1:0] read_head_q, read_issue_q, read_tail_q;
  logic [READ_COUNT_W-1:0] read_count_q, read_issued_q;
  logic aw_done_q;
  logic w_done_q;
  /* One write context may overlap the ordered read ring. */
  logic write_active_q;
  logic write_response_pending_q;
  logic [2:0] write_response_status_q;
  logic [DATA_W-1:0] rsp_rdata_q;
  logic [2:0] rsp_status_q;
  logic [1:0] read_rsp_count_q;
  logic [DATA_W-1:0] read_rsp_data0_q;
  logic [DATA_W-1:0] read_rsp_data1_q;
  logic [2:0] read_rsp_status0_q;
  logic [2:0] read_rsp_status1_q;
  logic error_valid_q;
  logic [47:0] error_addr_q;
  logic [2:0] error_status_q;

  logic aw_handshake;
  logic w_handshake;
  logic request_addr_fits;
  logic request_range_valid;
  logic request_last_beat_overflow;
  logic [48:0] request_last_beat_addr;
  logic write_channels_done;
  logic read_rsp_valid;
  logic read_rsp_pop;
  logic read_rsp_push;
  logic read_req_accept;
  logic read_burst_complete;
  logic [2:0] incoming_read_status;

`ifdef NPU_MIF_TELEMETRY
  /*
   * Simulation-only transfer telemetry.  These registers deliberately have
   * no module ports: SoC verification harnesses sample them hierarchically
   * under NPU_MIF_TELEMETRY, while synthesis sees the original datapath.
   *
   * first_r_wait counts full clocks after an accepted AR and before the
   * first accepted R beat.  r_gap counts full clocks between later beats;
   * a valid R stalled by the two-entry response queue is kept separate in
   * r_backpressure.  inter_request_idle is finalized only when the next
   * request is accepted, so startup and terminal idle time are excluded.
   */
  logic [63:0] mif_telemetry_ar_accept_count_q;
  logic [63:0] mif_telemetry_r_beat_count_q;
  logic [63:0] mif_telemetry_ar_stall_cycle_count_q;
  logic [63:0] mif_telemetry_first_r_wait_cycle_count_q;
  logic [63:0] mif_telemetry_r_gap_cycle_count_q;
  logic [63:0] mif_telemetry_r_backpressure_cycle_count_q;
  logic [63:0] mif_telemetry_active_cycle_count_q;
  logic [63:0] mif_telemetry_inter_request_idle_cycle_count_q;
  logic [63:0] mif_telemetry_inter_request_idle_running_q;
  logic        mif_telemetry_first_r_pending_q;
  logic        mif_telemetry_inter_request_idle_tracking_q;
  logic        mif_telemetry_transaction_complete;
`endif

  function automatic logic [2:0] axi_resp_status(input logic [1:0] response);
    unique case (response)
      2'b00:   return NPU_MEM_OK;
      2'b10:   return NPU_MEM_SLVERR;
      2'b11:   return NPU_MEM_DECERR;
      default: return NPU_MEM_PROTOCOL;
    endcase
  endfunction

  /* All reads use ID zero, so AXI returns these bursts in issue order.  Keep
   * one independent write context so write-back can overlap read data. */
  wire mif_read_state = state_q == MIF_READ_ADDR || state_q == MIF_READ_DATA;
  wire request_common_valid = request_addr_fits && request_range_valid &&
    req_addr_i[BYTE_SHIFT-1:0] == '0;
  wire request_burst_valid = {2'b0, req_addr_i[11:0]} +
    ((14'(req_burst_len_i) + 14'd1) << BYTE_SHIFT) <= 14'd4096;
  /* Keep the read ring open while the independent AXI write context is
   * active.  The old expression gated *all* requests on write_active_q,
   * which serialized a one-beat writeback response in front of the next
   * read burst even though the AXI channels and the ordered read ring are
   * independent.  Only a second write must be rejected; reads can continue
   * filling the ring until READ_OUTSTANDING is reached. */
  assign req_ready_o = state_q == MIF_IDLE ||
    (mif_read_state &&
     read_count_q < READ_COUNT_W'(READ_OUTSTANDING) &&
     request_common_valid &&
     ((!req_write_i && request_burst_valid) ||
      (req_write_i && !write_active_q && !write_response_pending_q &&
       req_burst_len_i == 8'd0)));

  /*
   * AXI R-channel fields first enter this two-entry register queue.  The
   * queue accepts a new beat while its oldest entry is consumed, so a burst
   * still sustains one beat per clock.  More importantly, it prevents AXI
   * input signals from reaching the L1 request arbitration and DMA cursor
   * enable logic in the same clock period.
   */
  assign read_rsp_valid = state_q == MIF_READ_DATA &&
    read_rsp_count_q != 0;
  assign read_rsp_pop = read_rsp_valid && rsp_ready_i;
  assign read_rsp_push = state_q == MIF_READ_DATA &&
    m_axi_rvalid_i && m_axi_rready_o;
  assign read_req_accept = req_valid_i && req_ready_o && mif_read_state &&
    !req_write_i;
  wire write_req_accept = req_valid_i && req_ready_o && mif_read_state &&
    req_write_i;
  assign read_burst_complete = read_rsp_push &&
    read_beats_remaining_q == 9'd1;
  always_comb begin
    if ((m_axi_rid_i != '0) ||
        (m_axi_rlast_i != (read_beats_remaining_q == 9'd1)))
      incoming_read_status = NPU_MEM_PROTOCOL;
    else
      incoming_read_status = axi_resp_status(m_axi_rresp_i);
  end
  // MIF 返回口没有 read/write 标签。不能在 AXI R 的空拍先返回 B，
  // 否则 DMA 会把写确认当成下一拍读数据；必须排空整个已接收读窗口。
  wire read_stream_empty = read_count_q == 0 && read_issued_q == 0 &&
    read_beats_remaining_q == 0 && read_rsp_count_q == 0;
  wire write_rsp_valid = write_response_pending_q &&
    (!mif_read_state || read_stream_empty);
  assign rsp_valid_o = read_rsp_valid || write_rsp_valid ||
                       state_q == MIF_INTERNAL_RESP;
  assign rsp_rdata_o = read_rsp_valid ? read_rsp_data0_q :
                       write_rsp_valid ? '0 : rsp_rdata_q;
  assign rsp_status_o = read_rsp_valid ? read_rsp_status0_q :
                        write_rsp_valid ? write_response_status_q :
                        rsp_status_q;

  assign m_axi_awid_o    = '0;
  assign m_axi_awaddr_o  = axi_addr_q;
  assign m_axi_awlen_o   = 8'd0;
  assign m_axi_awsize_o  = 3'(BYTE_SHIFT);
  assign m_axi_awburst_o = 2'b01;
  assign m_axi_awlock_o  = 1'b0;
  assign m_axi_awcache_o = 4'b0011;
  assign m_axi_awprot_o  = 3'b000;
  assign m_axi_awqos_o   = 4'd0;
  assign m_axi_awvalid_o = (state_q == MIF_WRITE_ISSUE || write_active_q) &&
                           !aw_done_q;

  assign m_axi_wdata_o  = req_wdata_q;
  assign m_axi_wstrb_o  = req_wstrb_q;
  assign m_axi_wlast_o  = 1'b1;
  assign m_axi_wvalid_o = (state_q == MIF_WRITE_ISSUE || write_active_q) &&
                          !w_done_q;
  assign m_axi_bready_o = (state_q == MIF_WRITE_RESP) ||
                          (write_active_q && aw_done_q && w_done_q);

  assign m_axi_arid_o    = '0;
  assign m_axi_araddr_o  = read_addr_q[read_issue_q];
  assign m_axi_arlen_o   = read_beats_q[read_issue_q][7:0] - 8'd1;
  assign m_axi_arsize_o  = 3'(BYTE_SHIFT);
  assign m_axi_arburst_o = 2'b01;
  assign m_axi_arlock_o  = 1'b0;
  assign m_axi_arcache_o = 4'b0011;
  assign m_axi_arprot_o  = 3'b000;
  assign m_axi_arqos_o   = 4'd0;
  assign m_axi_arvalid_o =
    (state_q == MIF_READ_ADDR || state_q == MIF_READ_DATA) &&
    read_issued_q < read_count_q;
  assign m_axi_rready_o = state_q == MIF_READ_DATA &&
    read_beats_remaining_q != 0 &&
    ((read_rsp_count_q < 2) || read_rsp_pop);

  assign aw_handshake = m_axi_awvalid_o && m_axi_awready_i;
  assign w_handshake  = m_axi_wvalid_o && m_axi_wready_i;
  assign write_channels_done = (aw_done_q || aw_handshake)
                            && (w_done_q || w_handshake);
  assign request_last_beat_addr =
      {1'b0, req_addr_i} + ({41'd0, req_burst_len_i} << BYTE_SHIFT) +
      49'(BYTE_LANES - 1);
  assign request_last_beat_overflow = request_last_beat_addr[48];
  assign request_addr_fits = (req_addr_i >> AXI_ADDR_W) == 0
                          && ((request_last_beat_addr >> AXI_ADDR_W) == 0);
  assign request_range_valid = (addr_limit_i >= addr_base_i)
                            && (req_addr_i >= addr_base_i)
                            && !request_last_beat_overflow
                            && (request_last_beat_addr[47:0]
                                <= addr_limit_i);

  assign error_valid_o  = error_valid_q;
  assign error_addr_o   = error_addr_q;
  assign error_status_o = error_status_q;
  assign mif_idle_o     = state_q == MIF_IDLE && !write_active_q &&
                          !write_response_pending_q;

`ifdef NPU_MIF_TELEMETRY
  assign mif_telemetry_transaction_complete =
      ((state_q == MIF_READ_DATA) &&
       (read_beats_remaining_q == 0) &&
       (read_rsp_count_q == 1) && read_rsp_pop) ||
      ((state_q == MIF_INTERNAL_RESP) && rsp_valid_o && rsp_ready_i);
`endif

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q             <= MIF_IDLE;
      req_addr_q          <= 48'd0;
      req_wdata_q         <= '0;
      req_wstrb_q         <= '0;
      axi_addr_q          <= '0;
      read_beats_remaining_q <= 9'd0;
      read_head_q <= '0;
      read_issue_q <= '0;
      read_tail_q <= '0;
      read_count_q <= '0;
      read_issued_q <= '0;
      for (int read_slot = 0; read_slot < READ_OUTSTANDING;
           read_slot = read_slot + 1) begin
        read_addr_q[read_slot] <= '0;
        read_beats_q[read_slot] <= 9'd0;
      end
      aw_done_q           <= 1'b0;
      w_done_q            <= 1'b0;
      write_active_q      <= 1'b0;
      write_response_pending_q <= 1'b0;
      write_response_status_q <= NPU_MEM_OK;
      rsp_rdata_q         <= '0;
      rsp_status_q        <= NPU_MEM_OK;
      read_rsp_count_q    <= 2'd0;
      read_rsp_data0_q    <= '0;
      read_rsp_data1_q    <= '0;
      read_rsp_status0_q  <= NPU_MEM_OK;
      read_rsp_status1_q  <= NPU_MEM_OK;
      error_valid_q       <= 1'b0;
      error_addr_q        <= 48'd0;
      error_status_q      <= NPU_MEM_OK;
`ifdef NPU_MIF_TELEMETRY
      mif_telemetry_ar_accept_count_q <= 64'd0;
      mif_telemetry_r_beat_count_q <= 64'd0;
      mif_telemetry_ar_stall_cycle_count_q <= 64'd0;
      mif_telemetry_first_r_wait_cycle_count_q <= 64'd0;
      mif_telemetry_r_gap_cycle_count_q <= 64'd0;
      mif_telemetry_r_backpressure_cycle_count_q <= 64'd0;
      mif_telemetry_active_cycle_count_q <= 64'd0;
      mif_telemetry_inter_request_idle_cycle_count_q <= 64'd0;
      mif_telemetry_inter_request_idle_running_q <= 64'd0;
      mif_telemetry_first_r_pending_q <= 1'b0;
      mif_telemetry_inter_request_idle_tracking_q <= 1'b0;
`endif
    end else begin
`ifdef NPU_MIF_TELEMETRY
      if (state_q != MIF_IDLE) begin
        mif_telemetry_active_cycle_count_q <=
            mif_telemetry_active_cycle_count_q + 64'd1;
      end
      if (m_axi_arvalid_o && m_axi_arready_i) begin
        mif_telemetry_ar_accept_count_q <=
            mif_telemetry_ar_accept_count_q + 64'd1;
        mif_telemetry_first_r_pending_q <= 1'b1;
      end
      if (m_axi_arvalid_o && !m_axi_arready_i) begin
        mif_telemetry_ar_stall_cycle_count_q <=
            mif_telemetry_ar_stall_cycle_count_q + 64'd1;
      end
      if (read_rsp_push) begin
        mif_telemetry_r_beat_count_q <=
            mif_telemetry_r_beat_count_q + 64'd1;
        if (mif_telemetry_first_r_pending_q) begin
          mif_telemetry_first_r_pending_q <= 1'b0;
        end
      end
      if (mif_telemetry_first_r_pending_q && !read_rsp_push) begin
        mif_telemetry_first_r_wait_cycle_count_q <=
            mif_telemetry_first_r_wait_cycle_count_q + 64'd1;
      end
      if ((state_q == MIF_READ_DATA) &&
          !mif_telemetry_first_r_pending_q &&
          (read_beats_remaining_q != 0) && !m_axi_rvalid_i) begin
        mif_telemetry_r_gap_cycle_count_q <=
            mif_telemetry_r_gap_cycle_count_q + 64'd1;
      end
      if ((state_q == MIF_READ_DATA) &&
          m_axi_rvalid_i && !m_axi_rready_o) begin
        mif_telemetry_r_backpressure_cycle_count_q <=
            mif_telemetry_r_backpressure_cycle_count_q + 64'd1;
      end
      if (mif_telemetry_transaction_complete) begin
        mif_telemetry_inter_request_idle_tracking_q <= 1'b1;
        mif_telemetry_inter_request_idle_running_q <= 64'd0;
      end else if ((state_q == MIF_IDLE) &&
                   mif_telemetry_inter_request_idle_tracking_q) begin
        if (req_valid_i && req_ready_o) begin
          mif_telemetry_inter_request_idle_cycle_count_q <=
              mif_telemetry_inter_request_idle_cycle_count_q +
              mif_telemetry_inter_request_idle_running_q;
          mif_telemetry_inter_request_idle_running_q <= 64'd0;
          mif_telemetry_inter_request_idle_tracking_q <= 1'b0;
        end else begin
          mif_telemetry_inter_request_idle_running_q <=
              mif_telemetry_inter_request_idle_running_q + 64'd1;
        end
      end
`endif
      if (error_clear_i) begin
        error_valid_q <= 1'b0;
      end

      /* The shared response port gives read beats priority.  Once the read
       * queue drains, retire the overlapped write response before admitting a
       * new request. */
      if (write_rsp_valid && !read_rsp_valid && rsp_ready_i)
        write_response_pending_q <= 1'b0;

      /* Capture a write accepted during a read window and drive its AW/W
       * channels independently of the read state machine. */
      if (write_req_accept) begin
        req_addr_q  <= req_addr_i;
        req_wdata_q <= req_wdata_i;
        req_wstrb_q <= req_wstrb_i;
        axi_addr_q  <= req_addr_i[AXI_ADDR_W-1:0];
        aw_done_q   <= 1'b0;
        w_done_q    <= 1'b0;
        write_active_q <= 1'b1;
      end
      if (write_active_q && mif_read_state) begin
        if (aw_handshake)
          aw_done_q <= 1'b1;
        if (w_handshake)
          w_done_q <= 1'b1;
        if (m_axi_bvalid_i && m_axi_bready_o) begin
          write_response_status_q <= m_axi_bid_i != '0
            ? NPU_MEM_PROTOCOL : axi_resp_status(m_axi_bresp_i);
          write_response_pending_q <= 1'b1;
          write_active_q <= 1'b0;
          aw_done_q <= 1'b0;
          w_done_q <= 1'b0;
          if ((m_axi_bid_i != '0 || m_axi_bresp_i != 2'b00) &&
              (!error_valid_q || error_clear_i)) begin
            error_valid_q <= 1'b1;
            error_addr_q <= req_addr_q;
            error_status_q <= m_axi_bid_i != '0
              ? NPU_MEM_PROTOCOL : axi_resp_status(m_axi_bresp_i);
          end
        end
      end

      unique case (state_q)
        MIF_IDLE: begin
          if (req_valid_i && req_ready_o) begin
            req_addr_q  <= req_addr_i;
            req_wdata_q <= req_wdata_i;
            req_wstrb_q <= req_wstrb_i;
            rsp_rdata_q <= '0;
            read_rsp_count_q <= 2'd0;
            if ((req_addr_i[BYTE_SHIFT-1:0] != '0)
                || !request_addr_fits
                || !request_range_valid
                || (req_write_i && (req_burst_len_i != 8'd0))
                || (!req_write_i && !request_burst_valid)) begin
              rsp_status_q <= NPU_MEM_ADDR;
              state_q      <= MIF_INTERNAL_RESP;
            end else if (req_write_i) begin
              axi_addr_q <= req_addr_i[AXI_ADDR_W-1:0];
              aw_done_q  <= 1'b0;
              w_done_q   <= 1'b0;
              write_active_q <= 1'b1;
              state_q    <= MIF_WRITE_ISSUE;
            end else begin
              read_addr_q[0] <= req_addr_i[AXI_ADDR_W-1:0];
              read_beats_q[0] <= {1'b0, req_burst_len_i} + 9'd1;
              read_head_q <= '0;
              read_issue_q <= '0;
              read_tail_q <= READ_PTR_W'(1);
              read_count_q <= READ_COUNT_W'(1);
              read_issued_q <= '0;
              read_beats_remaining_q <= 9'd0;
              state_q <= MIF_READ_ADDR;
            end
          end
        end

        MIF_READ_ADDR: begin
          if (read_req_accept) begin
            read_addr_q[read_tail_q] <= req_addr_i[AXI_ADDR_W-1:0];
            read_beats_q[read_tail_q] <=
                {1'b0, req_burst_len_i} + 9'd1;
            read_tail_q <= read_tail_q == READ_PTR_W'(READ_OUTSTANDING - 1)
                ? '0 : read_tail_q + 1'b1;
            read_count_q <= read_count_q + 1'b1;
          end
          if (m_axi_arvalid_o && m_axi_arready_i) begin
            read_beats_remaining_q <= read_beats_q[read_issue_q];
            read_issue_q <=
                read_issue_q == READ_PTR_W'(READ_OUTSTANDING - 1)
                    ? '0 : read_issue_q + 1'b1;
            read_issued_q <= read_issued_q + 1'b1;
            state_q <= MIF_READ_DATA;
          end
        end

        MIF_READ_DATA: begin
          if (read_req_accept) begin
            read_addr_q[read_tail_q] <= req_addr_i[AXI_ADDR_W-1:0];
            read_beats_q[read_tail_q] <=
                {1'b0, req_burst_len_i} + 9'd1;
            read_tail_q <= read_tail_q == READ_PTR_W'(READ_OUTSTANDING - 1)
                ? '0 : read_tail_q + 1'b1;
          end
          if (m_axi_arvalid_o && m_axi_arready_i) begin
            read_issue_q <=
                read_issue_q == READ_PTR_W'(READ_OUTSTANDING - 1)
                    ? '0 : read_issue_q + 1'b1;
          end
          case ({read_req_accept,read_burst_complete})
            2'b10: read_count_q <= read_count_q + 1'b1;
            2'b01: read_count_q <= read_count_q - 1'b1;
            default: begin end
          endcase
          case ({m_axi_arvalid_o && m_axi_arready_i,
                 read_burst_complete})
            2'b10: read_issued_q <= read_issued_q + 1'b1;
            2'b01: read_issued_q <= read_issued_q - 1'b1;
            default: begin end
          endcase
          case ({read_rsp_push, read_rsp_pop})
            2'b10: begin
              if (read_rsp_count_q == 0) begin
                read_rsp_data0_q <= m_axi_rdata_i;
                read_rsp_status0_q <= incoming_read_status;
              end else begin
                read_rsp_data1_q <= m_axi_rdata_i;
                read_rsp_status1_q <= incoming_read_status;
              end
              read_rsp_count_q <= read_rsp_count_q + 1'b1;
            end
            2'b01: begin
              if (read_rsp_count_q == 2) begin
                read_rsp_data0_q <= read_rsp_data1_q;
                read_rsp_status0_q <= read_rsp_status1_q;
              end
              read_rsp_count_q <= read_rsp_count_q - 1'b1;
            end
            2'b11: begin
              if (read_rsp_count_q == 1) begin
                read_rsp_data0_q <= m_axi_rdata_i;
                read_rsp_status0_q <= incoming_read_status;
              end else begin
                read_rsp_data0_q <= read_rsp_data1_q;
                read_rsp_status0_q <= read_rsp_status1_q;
                read_rsp_data1_q <= m_axi_rdata_i;
                read_rsp_status1_q <= incoming_read_status;
              end
            end
            default: begin
            end
          endcase

          if (read_rsp_push) begin
            if (read_beats_remaining_q == 9'd1) begin
              read_head_q <=
                  read_head_q == READ_PTR_W'(READ_OUTSTANDING - 1)
                      ? '0 : read_head_q + 1'b1;
              if (read_issued_q > 1 ||
                  (m_axi_arvalid_o && m_axi_arready_i)) begin
                read_beats_remaining_q <= read_beats_q[
                    read_head_q == READ_PTR_W'(READ_OUTSTANDING - 1)
                        ? 0 : read_head_q + 1'b1];
              end else begin
                read_beats_remaining_q <= 9'd0;
              end
            end else begin
              read_beats_remaining_q <= read_beats_remaining_q - 1'b1;
            end
            if (incoming_read_status != NPU_MEM_OK &&
                (!error_valid_q || error_clear_i)) begin
              error_valid_q  <= 1'b1;
              error_addr_q   <= {{(48-AXI_ADDR_W){1'b0}},
                                 read_addr_q[read_head_q]};
              error_status_q <= incoming_read_status;
            end
          end

          if (read_beats_remaining_q == 9'd0 &&
              m_axi_arvalid_o && m_axi_arready_i) begin
            read_beats_remaining_q <= read_beats_q[read_issue_q];
          end

          if (read_count_q == 0 && read_issued_q == 0 &&
              read_beats_remaining_q == 0 && !write_active_q &&
              !write_response_pending_q && !read_req_accept && !write_req_accept &&
              (read_rsp_count_q == 0 ||
               (read_rsp_count_q == 1 && read_rsp_pop))) begin
            // 同拍新请求已登记时必须保持读窗口状态，不能覆盖刚接收的事务。
            state_q <= MIF_IDLE;
          end
        end

        MIF_WRITE_ISSUE: begin
          if (aw_handshake) begin
            aw_done_q <= 1'b1;
          end
          if (w_handshake) begin
            w_done_q <= 1'b1;
          end
          if (write_channels_done) begin
            state_q <= MIF_WRITE_RESP;
          end
        end

        MIF_WRITE_RESP: begin
          if (m_axi_bvalid_i && m_axi_bready_o) begin
            if (m_axi_bid_i != '0) begin
              rsp_status_q <= NPU_MEM_PROTOCOL;
            end else begin
              rsp_status_q <= axi_resp_status(m_axi_bresp_i);
            end
            rsp_rdata_q <= '0;
            write_active_q <= 1'b0;
            state_q     <= MIF_INTERNAL_RESP;
          end
        end

        MIF_INTERNAL_RESP: begin
          if (rsp_valid_o && rsp_ready_i) begin
            state_q <= MIF_IDLE;
          end
        end

        default: state_q <= MIF_IDLE;
      endcase

      if ((state_q == MIF_INTERNAL_RESP) &&
          (rsp_status_q != NPU_MEM_OK)
          && (!error_valid_q || error_clear_i)) begin
        error_valid_q  <= 1'b1;
        error_addr_q   <= req_addr_q;
        error_status_q <= rsp_status_q;
      end
    end
  end

  initial begin
    if ((AXI_ADDR_W < 3) || (AXI_ADDR_W > 48)) begin
      $error("AXI_ADDR_W must be between 3 and 48");
    end
  end

endmodule
