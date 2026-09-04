module npu_l1buf_bank #(
  parameter int unsigned ROWS = 8192,
  localparam int unsigned ROW_W = (ROWS <= 1) ? 1 : $clog2(ROWS)
) (
  input  logic                 clk_i,
  input  logic                 port0_enable_i,
  input  logic                 port0_write_i,
  input  logic [ROW_W-1:0]     port0_row_i,
  input  logic [63:0]          port0_wdata_i,
  input  logic [7:0]           port0_wstrb_i,
  output logic [63:0]          port0_rdata_o,
  input  logic                 port1_enable_i,
  input  logic                 port1_write_i,
  input  logic [ROW_W-1:0]     port1_row_i,
  input  logic [63:0]          port1_wdata_i,
  input  logic [7:0]           port1_wstrb_i,
  output logic [63:0]          port1_rdata_o
);
  /*
   * Keep each bank as an independent one-dimensional synchronous RAM.  This
   * form lets FPGA synthesis infer block RAM while retaining byte write
   * enables.  Memory contents intentionally have no reset.
   */
  logic [63:0] memory_q [0:ROWS-1];

  /*
   * Keep the two physical SRAM ports in separate clocked processes.  This
   * is the true-dual-port synchronous RAM template recognized by Vivado for
   * independent byte writes and registered reads.  The two processes use
   * `always`, rather than `always_ff`, because both physical ports write the
   * same storage array.  SystemVerilog permits that RAM form; `always_ff`
   * intentionally rejects it as multiple procedural writers.  Combining both
   * ports in one process makes a 64-bit, 8192-row bank look like a general
   * array and prevents block-RAM inference.
   */
  always @(posedge clk_i) begin
    if (port0_enable_i) begin
      if (port0_write_i) begin
        for (int unsigned byte_idx = 0; byte_idx < 8; byte_idx++) begin
          if (port0_wstrb_i[byte_idx]) begin
            memory_q[port0_row_i][byte_idx*8 +: 8]
              <= port0_wdata_i[byte_idx*8 +: 8];
          end
        end
      end else begin
        port0_rdata_o <= memory_q[port0_row_i];
      end
    end
  end

  always @(posedge clk_i) begin
    if (port1_enable_i) begin
      if (port1_write_i) begin
        for (int unsigned byte_idx = 0; byte_idx < 8; byte_idx++) begin
          if (port1_wstrb_i[byte_idx]) begin
            memory_q[port1_row_i][byte_idx*8 +: 8]
              <= port1_wdata_i[byte_idx*8 +: 8];
          end
        end
      end else begin
        port1_rdata_o <= memory_q[port1_row_i];
      end
    end
  end

  initial begin
    if (ROWS < 1) begin
      $error("ROWS must be positive");
    end
  end
endmodule

module npu_l1buf #(
  parameter int unsigned CLIENTS   = 6,
  parameter int unsigned L1_BYTES  = 1 << 20,
  parameter int unsigned BANKS     = 16,
  parameter int unsigned PANEL_LANES = 24,
  localparam int unsigned CLIENT_W = (CLIENTS <= 1) ? 1 : $clog2(CLIENTS),
  localparam int unsigned WORDS    = L1_BYTES / 8,
  localparam int unsigned ROWS     = WORDS / BANKS,
  localparam int unsigned BANK_W   = (BANKS <= 1) ? 1 : $clog2(BANKS),
  localparam int unsigned ROW_W    = (ROWS <= 1) ? 1 : $clog2(ROWS)
) (
  input  logic                    clk_i,
  input  logic                    reset_n,

  input  logic [CLIENTS-1:0]      req_valid_i,
  output logic [CLIENTS-1:0]      req_ready_o,
  input  logic [CLIENTS-1:0]      req_write_i,
  input  logic [CLIENTS*20-1:0]   req_addr_i,
  input  logic [CLIENTS*64-1:0]   req_wdata_i,
  input  logic [CLIENTS*8-1:0]    req_wstrb_i,

  output logic [CLIENTS-1:0]      rsp_valid_o,
  input  logic [CLIENTS-1:0]      rsp_ready_i,
  output logic [CLIENTS*64-1:0]   rsp_rdata_o,
  output logic [CLIENTS*3-1:0]    rsp_status_o,

  input  logic                     panel_req_valid_i,
  output logic                     panel_req_ready_o,
  input  logic                     panel_req_write_i,
  input  logic [1:0]               panel_req_dtype_i,
  input  logic [19:0]              panel_req_a_base_i,
  input  logic [19:0]              panel_req_b_base_i,
  input  logic [19:0]              panel_req_c_base_i,
  input  logic [8:0]               panel_req_group_i,
  input  logic [2:0]               panel_req_pair_i,
  input  logic [16*64-1:0]         panel_req_wdata_i,
  output logic                     panel_rsp_valid_o,
  input  logic                     panel_rsp_ready_i,
  output logic [PANEL_LANES*64-1:0] panel_rsp_rdata_o,
  output logic [2:0]               panel_rsp_status_o,

  output logic                    l1_idle_o
);
  import npu_rtl_pkg::*;

  logic [CLIENTS-1:0] rsp_valid_q;
  logic [63:0] rsp_data_q [CLIENTS];
  logic [2:0]  rsp_status_q [CLIENTS];
  logic [CLIENT_W-1:0] rr_client_q;

  logic grant_found;
  logic [CLIENT_W-1:0] grant_client;
  logic [19:0] grant_addr;
  logic grant_handshake;
  logic grant_write;
  logic [63:0] grant_wdata;
  logic [7:0] grant_wstrb;
  logic request_valid_q;
  logic [CLIENT_W-1:0] request_client_q;
  logic request_write_q;
  logic [19:0] request_addr_q;
  logic [63:0] request_wdata_q;
  logic [7:0] request_wstrb_q;
  logic request_bad_align;
  logic request_bad_range;
  logic [16:0] request_word;
  logic [BANK_W-1:0] request_bank;
  logic [ROW_W-1:0] request_row;
  logic request_stage_ready;
  logic request_execute;

  logic [BANKS-1:0] normal_bank_enable;
  logic [BANKS*64-1:0] bank_port0_rdata;
  logic [BANKS*64-1:0] bank_port1_rdata;
  logic completion_valid_q;
  logic [CLIENT_W-1:0] completion_client_q;
  logic completion_read_q;
  logic [BANK_W-1:0] completion_bank_q;
  logic [2:0] completion_status_q;
  logic completion_accept;
  logic [63:0] completion_data;

  logic [PANEL_LANES-1:0] panel_lane_active;
  logic [PANEL_LANES*21-1:0] panel_lane_addr;
  logic [16*BANK_W-1:0] panel_a_bank;
  logic [8*BANK_W-1:0] panel_b_bank;
  logic [PANEL_LANES-1:0] panel_lane_bad_align;
  logic [PANEL_LANES-1:0] panel_lane_bad_range;
  logic [PANEL_LANES-1:0] panel_lane_bad_bank;
  logic [BANKS*2-1:0] panel_bank_port_enable;
  logic [BANKS*2-1:0] panel_bank_port_write;
  logic [BANKS*ROW_W-1:0] panel_bank_port0_row;
  logic [BANKS*ROW_W-1:0] panel_bank_port1_row;
  logic [BANKS*64-1:0] panel_bank_port0_wdata;
  logic [BANKS*64-1:0] panel_bank_port1_wdata;
  logic [BANKS*8-1:0] panel_bank_port0_wstrb;
  logic [BANKS*8-1:0] panel_bank_port1_wstrb;
  /*
   * Panel requests cross from the Matrix control domain into sixteen
   * synchronous RAM banks.  Registering their fields isolates the wide
   * address-generation cone from the RAM address pins.  The stage can be
   * replaced in the same clock in which its current entry starts, so a
   * stream of panel requests still reaches the banks at one request per
   * clock after the initial fill.
   */
  logic panel_stage_valid_q;
  logic panel_stage_write_q;
  logic [1:0] panel_stage_dtype_q;
  logic [19:0] panel_stage_a_base_q;
  logic [19:0] panel_stage_b_base_q;
  logic [19:0] panel_stage_c_base_q;
  logic [8:0] panel_stage_group_q;
  logic [2:0] panel_stage_pair_q;
  logic [16*64-1:0] panel_stage_wdata_q;
  logic panel_stage_ready;
  logic panel_request_execute;
  logic panel_pending_q;
  logic panel_response_read_q;
  logic panel_response_int8_q;
  logic panel_response_c_q;
  logic [2:0] panel_response_status_q;
  logic [16*BANK_W-1:0] panel_response_a_bank_q;
  logic [8*BANK_W-1:0] panel_response_b_bank_q;
  logic [PANEL_LANES*64-1:0] panel_response_data;
  logic panel_request_protocol_error;
  logic panel_request_addr_error;
  logic [2:0] panel_request_status;

  always_comb begin
    grant_found  = 1'b0;
    grant_client = rr_client_q;
    for (int unsigned client_idx = 0;
         client_idx < CLIENTS; client_idx++) begin
      if (request_stage_ready
          && !panel_req_valid_i
          && !panel_stage_valid_q
          && !panel_pending_q
          && !grant_found
          && (client_idx >= int'(rr_client_q))
          && req_valid_i[client_idx]
          && (!rsp_valid_q[client_idx]
              || rsp_ready_i[client_idx])) begin
        grant_found  = 1'b1;
        grant_client = CLIENT_W'(client_idx);
      end
    end
    for (int unsigned client_idx = 0;
         client_idx < CLIENTS; client_idx++) begin
      if (request_stage_ready
          && !panel_req_valid_i
          && !panel_stage_valid_q
          && !panel_pending_q
          && !grant_found
          && (client_idx < int'(rr_client_q))
          && req_valid_i[client_idx]
          && (!rsp_valid_q[client_idx]
              || rsp_ready_i[client_idx])) begin
        grant_found  = 1'b1;
        grant_client = CLIENT_W'(client_idx);
      end
    end
  end

  assign grant_addr      = req_addr_i[grant_client*20 +: 20];
  assign grant_handshake = grant_found
                         && req_valid_i[grant_client]
                         && req_ready_o[grant_client];
  assign grant_write     = req_write_i[grant_client];
  assign grant_wdata     = req_wdata_i[grant_client*64 +: 64];
  assign grant_wstrb     = req_wstrb_i[grant_client*8 +: 8];
  assign request_word    = request_addr_q[19:3];
  assign request_bank    = BANK_W'(request_word % BANKS);
  assign request_row     = ROW_W'(request_word / BANKS);
  assign request_bad_align = request_addr_q[2:0] != 3'd0;
  assign request_bad_range = request_addr_q > 20'(L1_BYTES - 8);
  assign completion_accept =
      completion_valid_q
      && (!rsp_valid_q[completion_client_q]
          || rsp_ready_i[completion_client_q]);
  assign request_execute =
      request_valid_q
      && (!completion_valid_q || completion_accept)
      && !panel_req_valid_i
      && !panel_stage_valid_q
      && !panel_pending_q;
  assign request_stage_ready = !request_valid_q || request_execute;
  assign completion_data =
      completion_read_q
      ? bank_port0_rdata[completion_bank_q*64 +: 64]
      : 64'd0;

  /*
   * The Direct Matrix Array owns a fixed panel format, so it sends three
   * tile bases and a group or result-pair index rather than 24 independent
   * addresses.  Lanes 0..15 always use bank 0..15 through port 0.  On a
   * read, lanes 16..23 use bank 0..7 through port 1 for B; INT16 needs only
   * the first four B lanes.  On a write, the first sixteen lanes store one
   * result pair per row through port 0.  Address generation is local to the
   * SRAM interface, which removes the wide per-lane request crossbar from
   * the Matrix controller and from the engine-to-L1 connection.
   *
   * A panel request has priority over a new normal request.  A previously
   * accepted normal request still completes before the panel starts.  The
   * ordinary 64-bit client protocol is therefore unchanged.
   */
  always_comb begin
    panel_lane_active = '0;
    panel_lane_addr = '0;
    panel_a_bank = '0;
    panel_b_bank = '0;
    if (panel_stage_write_q ||
        panel_stage_dtype_q == NPU_DTYPE_INT32) begin
      for (int unsigned lane_idx = 0; lane_idx < 16; lane_idx++) begin
        panel_lane_active[lane_idx] = 1'b1;
        panel_lane_addr[lane_idx*21 +: 21] =
          {1'b0, panel_stage_c_base_q} +
          ({18'd0, panel_stage_pair_q} << 7) + 21'(lane_idx << 3);
      end
    end else begin
      for (int unsigned lane_idx = 0; lane_idx < 16; lane_idx++) begin
        panel_lane_active[lane_idx] = 1'b1;
        panel_lane_addr[lane_idx*21 +: 21] =
          {1'b0, panel_stage_a_base_q} +
          ({12'd0, panel_stage_group_q} << 7) + 21'(lane_idx << 3);
      end
      for (int unsigned lane_idx = 0; lane_idx < 8; lane_idx++) begin
        if (panel_stage_dtype_q == NPU_DTYPE_INT8 || lane_idx < 4) begin
          panel_lane_active[16 + lane_idx] = 1'b1;
          panel_lane_addr[(16 + lane_idx)*21 +: 21] =
            {1'b0, panel_stage_b_base_q} +
            ({12'd0, panel_stage_group_q} <<
              (panel_stage_dtype_q == NPU_DTYPE_INT8 ? 6 : 5)) +
            21'(lane_idx << 3);
        end
      end
    end

    panel_lane_bad_align = '0;
    panel_lane_bad_range = '0;
    panel_lane_bad_bank = '0;
    panel_bank_port_enable = '0;
    panel_bank_port_write = '0;
    panel_bank_port0_row = '0;
    panel_bank_port1_row = '0;
    panel_bank_port0_wdata = '0;
    panel_bank_port1_wdata = '0;
    panel_bank_port0_wstrb = '0;
    panel_bank_port1_wstrb = '0;

    for (int unsigned lane_idx = 0; lane_idx < 16; lane_idx++) begin
      if (panel_lane_active[lane_idx]) begin
        panel_lane_bad_align[lane_idx] =
          panel_lane_addr[lane_idx*21 +: 3] != 3'd0;
        panel_lane_bad_range[lane_idx] =
          panel_lane_addr[lane_idx*21 + 20] ||
          panel_lane_addr[lane_idx*21 +: 20] > 20'(L1_BYTES - 8);
        /* A and C panels span sixteen consecutive 64-bit words.  A legal
         * 64-byte base can begin at bank 0 or bank 8, so route each logical
         * lane to the bank selected by its address instead of requiring
         * lane zero to reside in bank zero.  The sixteen addresses remain
         * a permutation of all banks and therefore retain full bandwidth. */
        panel_a_bank[lane_idx*BANK_W +: BANK_W] =
          panel_lane_addr[lane_idx*21 + 3 +: BANK_W];
        panel_lane_bad_bank[lane_idx] = 1'b0;
        if (!(panel_lane_bad_align[lane_idx] ||
              panel_lane_bad_range[lane_idx] ||
              panel_lane_bad_bank[lane_idx])) begin
          panel_bank_port_enable[
            panel_a_bank[lane_idx*BANK_W +: BANK_W]*2
          ] = 1'b1;
          panel_bank_port_write[
            panel_a_bank[lane_idx*BANK_W +: BANK_W]*2
          ] = panel_stage_write_q;
          panel_bank_port0_row[
            panel_a_bank[lane_idx*BANK_W +: BANK_W]*ROW_W +: ROW_W
          ] =
            panel_lane_addr[lane_idx*21 + 7 +: ROW_W];
          panel_bank_port0_wdata[
            panel_a_bank[lane_idx*BANK_W +: BANK_W]*64 +: 64
          ] =
            panel_stage_wdata_q[lane_idx*64 +: 64];
          panel_bank_port0_wstrb[
            panel_a_bank[lane_idx*BANK_W +: BANK_W]*8 +: 8
          ] = 8'hff;
        end
      end
    end

    for (int unsigned lane_idx = 0; lane_idx < 8; lane_idx++) begin
      if (panel_lane_active[16 + lane_idx]) begin
        panel_lane_bad_align[16 + lane_idx] =
          panel_lane_addr[(16 + lane_idx)*21 +: 3] != 3'd0;
        panel_lane_bad_range[16 + lane_idx] =
          panel_lane_addr[(16 + lane_idx)*21 + 20] ||
          panel_lane_addr[(16 + lane_idx)*21 +: 20] > 20'(L1_BYTES - 8);
        /* B advances by 64 bytes for each INT8 group.  Its eight words
         * therefore alternate between banks 0..7 and 8..15.  The direct
         * panel port always assigns this operand to the second RAM port of
         * the addressed bank, while A uses the first port of every bank. */
        panel_b_bank[lane_idx*BANK_W +: BANK_W] =
          panel_lane_addr[(16 + lane_idx)*21 + 3 +: BANK_W];
        panel_lane_bad_bank[16 + lane_idx] = 1'b0;
        if (!(panel_lane_bad_align[16 + lane_idx] ||
              panel_lane_bad_range[16 + lane_idx] ||
              panel_lane_bad_bank[16 + lane_idx])) begin
          panel_bank_port_enable[
            panel_b_bank[lane_idx*BANK_W +: BANK_W]*2 + 1
          ] = 1'b1;
          panel_bank_port_write[
            panel_b_bank[lane_idx*BANK_W +: BANK_W]*2 + 1
          ] = 1'b0;
          panel_bank_port1_row[
            panel_b_bank[lane_idx*BANK_W +: BANK_W]*ROW_W +: ROW_W
          ] =
            panel_lane_addr[(16 + lane_idx)*21 + 7 +: ROW_W];
        end
      end
    end

    panel_request_protocol_error =
      |panel_lane_bad_align || |panel_lane_bad_bank;
    panel_request_addr_error = |panel_lane_bad_range;
    if (panel_request_protocol_error)
      panel_request_status = NPU_L1_PROTOCOL_ERROR;
    else if (panel_request_addr_error)
      panel_request_status = NPU_L1_ADDR_FAULT;
    else
      panel_request_status = NPU_L1_OK;
  end

  assign panel_request_execute =
      panel_stage_valid_q &&
      (!panel_pending_q || panel_rsp_ready_i) &&
      !request_execute;
  assign panel_stage_ready = !panel_stage_valid_q || panel_request_execute;
  assign panel_req_ready_o = panel_stage_ready;
  assign panel_rsp_valid_o = panel_pending_q;

  always_comb begin
    normal_bank_enable = '0;
    if (request_execute
        && !panel_request_execute
        && !request_bad_range
        && !request_bad_align) begin
      normal_bank_enable[request_bank] = 1'b1;
    end
  end

  generate
    genvar bank;
    for (bank = 0; bank < BANKS; bank++) begin : g_bank
      npu_l1buf_bank #(
        .ROWS(ROWS)
      ) u_bank (
        .clk_i(clk_i),
        .port0_enable_i(
          panel_request_execute ? panel_bank_port_enable[bank*2] :
          normal_bank_enable[bank]
        ),
        .port0_write_i(
          panel_request_execute ? panel_bank_port_write[bank*2] :
          request_write_q
        ),
        .port0_row_i(
          panel_request_execute ?
          panel_bank_port0_row[bank*ROW_W +: ROW_W] : request_row
        ),
        .port0_wdata_i(
          panel_request_execute ?
          panel_bank_port0_wdata[bank*64 +: 64] : request_wdata_q
        ),
        .port0_wstrb_i(
          panel_request_execute ?
          panel_bank_port0_wstrb[bank*8 +: 8] : request_wstrb_q
        ),
        .port0_rdata_o(bank_port0_rdata[bank*64 +: 64]),
        .port1_enable_i(
          panel_request_execute && panel_bank_port_enable[bank*2 + 1]
        ),
        .port1_write_i(panel_bank_port_write[bank*2 + 1]),
        .port1_row_i(panel_bank_port1_row[bank*ROW_W +: ROW_W]),
        .port1_wdata_i(panel_bank_port1_wdata[bank*64 +: 64]),
        .port1_wstrb_i(panel_bank_port1_wstrb[bank*8 +: 8]),
        .port1_rdata_o(bank_port1_rdata[bank*64 +: 64])
      );
    end
  endgenerate

  generate
    genvar client;
    for (client = 0; client < CLIENTS; client++) begin : g_client_rsp
      assign req_ready_o[client] =
          request_stage_ready
          && grant_found
          && (grant_client == CLIENT_W'(client));

      assign rsp_rdata_o[client*64 +: 64] = rsp_data_q[client];
      assign rsp_status_o[client*3 +: 3]  = rsp_status_q[client];

      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n) begin
          rsp_valid_q[client]  <= 1'b0;
          rsp_data_q[client]   <= 64'd0;
          rsp_status_q[client] <= NPU_L1_OK;
        end else begin
          if (rsp_valid_q[client] && rsp_ready_i[client]) begin
            rsp_valid_q[client] <= 1'b0;
          end

          if (completion_accept
              && (completion_client_q == CLIENT_W'(client))) begin
            rsp_valid_q[client]  <= 1'b1;
            rsp_data_q[client]   <= completion_data;
            rsp_status_q[client] <= completion_status_q;
          end
        end
      end
    end
  endgenerate

  always_comb begin
    panel_response_data = '0;
    if (panel_response_read_q) begin
      for (int unsigned lane_idx = 0; lane_idx < 16; lane_idx++) begin
        panel_response_data[lane_idx*64 +: 64] =
          bank_port0_rdata[
            panel_response_a_bank_q[lane_idx*BANK_W +: BANK_W]*64 +: 64
          ];
      end
      for (int unsigned lane_idx = 0; lane_idx < 8; lane_idx++) begin
        if (!panel_response_c_q &&
            (panel_response_int8_q || lane_idx < 4)) begin
          panel_response_data[(16 + lane_idx)*64 +: 64] =
            bank_port1_rdata[
              panel_response_b_bank_q[lane_idx*BANK_W +: BANK_W]*64 +: 64
            ];
        end
      end
    end
  end

  assign panel_rsp_rdata_o = panel_response_data;
  assign panel_rsp_status_o = panel_response_status_q;

  assign rsp_valid_o = rsp_valid_q;
  assign l1_idle_o   = (rsp_valid_q == '0)
                     && !request_valid_q
                     && !completion_valid_q
                     && !panel_stage_valid_q
                     && !panel_pending_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      rr_client_q         <= '0;
      request_valid_q     <= 1'b0;
      request_client_q    <= '0;
      request_write_q     <= 1'b0;
      request_addr_q      <= 20'd0;
      request_wdata_q     <= 64'd0;
      request_wstrb_q     <= 8'd0;
      completion_valid_q  <= 1'b0;
      completion_client_q <= '0;
      completion_read_q   <= 1'b0;
      completion_bank_q   <= '0;
      completion_status_q <= NPU_L1_OK;
      panel_pending_q <= 1'b0;
      panel_response_read_q <= 1'b0;
      panel_response_int8_q <= 1'b0;
      panel_response_c_q <= 1'b0;
      panel_response_status_q <= '0;
      panel_response_a_bank_q <= '0;
      panel_response_b_bank_q <= '0;
      panel_stage_valid_q <= 1'b0;
      panel_stage_write_q <= 1'b0;
      panel_stage_dtype_q <= NPU_DTYPE_INT8;
      panel_stage_a_base_q <= '0;
      panel_stage_b_base_q <= '0;
      panel_stage_c_base_q <= '0;
      panel_stage_group_q <= '0;
      panel_stage_pair_q <= '0;
      panel_stage_wdata_q <= '0;
    end else begin
      if (panel_stage_ready) begin
        panel_stage_valid_q <= panel_req_valid_i;
        if (panel_req_valid_i) begin
          panel_stage_write_q <= panel_req_write_i;
          panel_stage_dtype_q <= panel_req_dtype_i;
          panel_stage_a_base_q <= panel_req_a_base_i;
          panel_stage_b_base_q <= panel_req_b_base_i;
          panel_stage_c_base_q <= panel_req_c_base_i;
          panel_stage_group_q <= panel_req_group_i;
          panel_stage_pair_q <= panel_req_pair_i;
          panel_stage_wdata_q <= panel_req_wdata_i;
        end
      end

      if (request_stage_ready) begin
        request_valid_q <= grant_handshake;
        if (grant_handshake) begin
          request_client_q <= grant_client;
          request_write_q  <= grant_write;
          request_addr_q   <= grant_addr;
          request_wdata_q  <= grant_wdata;
          request_wstrb_q  <= grant_wstrb;
        end
      end

      if (grant_handshake) begin
        if (grant_client == CLIENT_W'(CLIENTS-1)) begin
          rr_client_q <= '0;
        end else begin
          rr_client_q <= grant_client + 1'b1;
        end
      end

      if (!completion_valid_q || completion_accept) begin
        completion_valid_q <= request_execute;
        if (request_execute) begin
          completion_client_q <= request_client_q;
          completion_read_q <=
              !request_write_q
              && !request_bad_align
              && !request_bad_range;
          completion_bank_q <= request_bank;
          if (request_bad_align) begin
            completion_status_q <= NPU_L1_PROTOCOL_ERROR;
          end else if (request_bad_range) begin
            completion_status_q <= NPU_L1_ADDR_FAULT;
          end else begin
            completion_status_q <= NPU_L1_OK;
          end
        end
      end

      if (panel_pending_q && panel_rsp_ready_i)
        panel_pending_q <= 1'b0;

      if (panel_request_execute) begin
        panel_pending_q <= 1'b1;
        panel_response_read_q <= !panel_stage_write_q;
        panel_response_int8_q <= panel_stage_dtype_q == NPU_DTYPE_INT8;
        panel_response_c_q <= panel_stage_dtype_q == NPU_DTYPE_INT32;
        panel_response_status_q <= panel_request_status;
        panel_response_a_bank_q <= panel_a_bank;
        panel_response_b_bank_q <= panel_b_bank;
      end
    end
  end

  initial begin
    if ((L1_BYTES < 8) || ((L1_BYTES % 8) != 0)) begin
      $error("L1_BYTES must be a positive multiple of 8");
    end
    if (L1_BYTES > (1 << 20)) begin
      $error("L1_BYTES exceeds the 20-bit local address range");
    end
    if ((BANKS < 1) || ((WORDS % BANKS) != 0)) begin
      $error("BANKS must divide the L1 word count");
    end
    if ((BANKS & (BANKS - 1)) != 0) begin
      $error("BANKS must be a power of two");
    end
    if ((BANKS != 16) || (PANEL_LANES != 24)) begin
      $error("the direct matrix panel requires 16 banks and 24 lanes");
    end
  end

endmodule
