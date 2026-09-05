`ifndef NPU_L1_EXTERNAL_BANK
module npu_l1buf_bank #(
  parameter int unsigned ROWS = 8192,
  localparam int unsigned ROW_W = (ROWS <= 1) ? 1 : $clog2(ROWS)
) (
  input logic clk_i,
  input logic read_enable_i,
  input logic [ROW_W-1:0] read_row_i,
  output logic [63:0] rdata_o,
  input logic write_enable_i,
  input logic [ROW_W-1:0] write_row_i,
  input logic [63:0] wdata_i,
  input logic [7:0] wstrb_i
);
  // Simple dual-port (1R1W): one array, one read port, one write port.
  // The controller serializes same-address read/write collisions. There is
  // no second writer, memory replication, multipumping or content reset.
  logic [63:0] memory_q [0:ROWS-1];
  always_ff @(posedge clk_i)
    if (read_enable_i) rdata_o <= memory_q[read_row_i];
  always_ff @(posedge clk_i) begin
    if (write_enable_i)
      for (int unsigned byte_idx = 0; byte_idx < 8; byte_idx++)
        if (wstrb_i[byte_idx])
          memory_q[write_row_i][byte_idx*8 +: 8] <= wdata_i[byte_idx*8 +: 8];
  end
endmodule
`endif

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
  input  logic [14:0]              panel_req_group_i,
  input  logic [2:0]               panel_req_pair_i,
  input  logic [16*64-1:0]         panel_req_wdata_i,
  output logic                     panel_rsp_valid_o,
  input  logic                     panel_rsp_ready_i,
  output logic [PANEL_LANES*64-1:0] panel_rsp_rdata_o,
  output logic [2:0]               panel_rsp_status_o,

  output logic                    l1_idle_o
);
  import npu_rtl_pkg::*;

  // Independent request holders preserve each client's order. A two-entry
  // response FIFO reserves space for the synchronous RAM result before issue,
  // so a stalled client never pins a bank's output or blocks other clients.
  logic [CLIENTS-1:0] request_valid_q, request_execute;
  logic [CLIENTS-1:0] request_write_q;
  logic [19:0] request_addr_q [CLIENTS];
  logic [63:0] request_wdata_q [CLIENTS];
  logic [7:0] request_wstrb_q [CLIENTS];
  logic [BANK_W-1:0] request_bank [CLIENTS];
  logic [ROW_W-1:0] request_row [CLIENTS];
  logic [2:0] request_status [CLIENTS];
  logic [CLIENTS-1:0] request_credit;
  logic [CLIENTS-1:0] completion_valid_q, completion_read_q;
  logic [BANK_W-1:0] completion_bank_q [CLIENTS];
  logic [2:0] completion_status_q [CLIENTS];
  logic [1:0] rsp_count_q [CLIENTS];
  logic [CLIENTS-1:0] rsp_head_q, rsp_tail_q, rsp_pop;
  logic [63:0] rsp_data_q [CLIENTS][2];
  logic [2:0] rsp_status_q [CLIENTS][2];

  logic [CLIENT_W-1:0] rr_read_q [BANKS], rr_write_q [BANKS];
  logic [BANKS-1:0] conflict_write_q, normal_alias_conflict;
  logic [BANKS-1:0] normal_bank_read, normal_bank_write;
  logic [CLIENT_W-1:0] normal_read_client [BANKS], normal_write_client [BANKS];
  logic [BANKS-1:0] bank_read_enable, bank_write_enable;
  logic [ROW_W-1:0] bank_read_row [BANKS], bank_write_row [BANKS];
  logic [63:0] bank_wdata [BANKS];
  logic [7:0] bank_wstrb [BANKS];
  logic [63:0] bank_rdata [BANKS];

  // Keep the established panel ABI. A/C uses all 16 banks; the B portion
  // follows on the next cycle using four/eight banks. Ordinary clients may
  // use every bank not reserved by the current panel phase.
  logic panel_stage_valid_q, panel_stage_write_q, panel_phase_q;
  logic [1:0] panel_stage_dtype_q;
  logic [19:0] panel_stage_a_base_q, panel_stage_b_base_q, panel_stage_c_base_q;
  logic [14:0] panel_stage_group_q;
  logic [2:0] panel_stage_pair_q;
  logic [16*64-1:0] panel_stage_wdata_q;
  logic panel_request_execute, panel_stage_ready, panel_last;
  logic [PANEL_LANES-1:0] panel_lane_active;
  logic [20:0] panel_lane_addr [PANEL_LANES];
  logic [BANK_W-1:0] panel_lane_bank [PANEL_LANES];
  logic [2:0] panel_request_status;
  logic [BANKS-1:0] panel_bank_enable;
  logic [ROW_W-1:0] panel_bank_row [BANKS];
  logic [63:0] panel_bank_wdata [BANKS];
  logic panel_capture_valid_q, panel_capture_last_q;
  logic panel_capture_phase_q, panel_capture_read_q;
  logic [PANEL_LANES-1:0] panel_capture_lanes_q;
  logic [BANK_W-1:0] panel_capture_bank_q [PANEL_LANES];
  logic [2:0] panel_capture_status_q;
  logic [PANEL_LANES*64-1:0] panel_gather_q, panel_capture_data;
  logic panel_pending_q;
  logic [PANEL_LANES*64-1:0] panel_rsp_data_q;
  logic [2:0] panel_rsp_status_q;

  for (genvar client = 0; client < CLIENTS; client++) begin : g_client
    assign request_bank[client] = BANK_W'(request_addr_q[client][19:3] % BANKS);
    assign request_row[client] = ROW_W'(request_addr_q[client][19:3] / BANKS);
    assign request_status[client] = request_addr_q[client][2:0] != 0
        ? NPU_L1_PROTOCOL_ERROR
        : request_addr_q[client] > 20'(L1_BYTES - 8)
          ? NPU_L1_ADDR_FAULT : NPU_L1_OK;
    assign rsp_valid_o[client] = rsp_count_q[client] != 0;
    assign rsp_pop[client] = rsp_valid_o[client] && rsp_ready_i[client];
    assign rsp_rdata_o[client*64 +: 64] = rsp_data_q[client][rsp_head_q[client]];
    assign rsp_status_o[client*3 +: 3] = rsp_status_q[client][rsp_head_q[client]];
    assign request_credit[client] =
        (int'(rsp_count_q[client]) + int'(completion_valid_q[client])
         - int'(rsp_pop[client])) < 2;
    assign req_ready_o[client] = !request_valid_q[client] || request_execute[client];

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        request_valid_q[client] <= 1'b0;
        request_write_q[client] <= 1'b0;
        request_addr_q[client] <= '0;
        request_wdata_q[client] <= '0;
        request_wstrb_q[client] <= '0;
        completion_valid_q[client] <= 1'b0;
        completion_read_q[client] <= 1'b0;
        completion_bank_q[client] <= '0;
        completion_status_q[client] <= NPU_L1_OK;
        rsp_count_q[client] <= '0;
        rsp_head_q[client] <= 1'b0;
        rsp_tail_q[client] <= 1'b0;
        for (int slot = 0; slot < 2; slot++) begin
          rsp_data_q[client][slot] <= '0;
          rsp_status_q[client][slot] <= NPU_L1_OK;
        end
      end else begin
        if (req_ready_o[client]) begin
          request_valid_q[client] <= req_valid_i[client];
          if (req_valid_i[client]) begin
            request_write_q[client] <= req_write_i[client];
            request_addr_q[client] <= req_addr_i[client*20 +: 20];
            request_wdata_q[client] <= req_wdata_i[client*64 +: 64];
            request_wstrb_q[client] <= req_wstrb_i[client*8 +: 8];
          end
        end
        completion_valid_q[client] <= request_execute[client];
        if (request_execute[client]) begin
          completion_read_q[client] <= !request_write_q[client]
                                      && request_status[client] == NPU_L1_OK;
          completion_bank_q[client] <= request_bank[client];
          completion_status_q[client] <= request_status[client];
        end
        if (completion_valid_q[client]) begin
          rsp_data_q[client][rsp_tail_q[client]] <= completion_read_q[client]
              ? bank_rdata[completion_bank_q[client]] : 64'd0;
          rsp_status_q[client][rsp_tail_q[client]] <= completion_status_q[client];
          rsp_tail_q[client] <= !rsp_tail_q[client];
        end
        if (rsp_pop[client]) rsp_head_q[client] <= !rsp_head_q[client];
        case ({completion_valid_q[client], rsp_pop[client]})
          2'b10: rsp_count_q[client] <= rsp_count_q[client] + 1'b1;
          2'b01: rsp_count_q[client] <= rsp_count_q[client] - 1'b1;
          default: begin end
        endcase
      end
    end
  end

  always_comb begin
    panel_lane_active = '0;
    for (int lane = 0; lane < PANEL_LANES; lane++) begin
      panel_lane_addr[lane] = '0;
      panel_lane_bank[lane] = '0;
    end
    for (int lane = 0; lane < 16; lane++) begin
      panel_lane_active[lane] = 1'b1;
      if (panel_stage_write_q || panel_stage_dtype_q == NPU_DTYPE_INT32)
        panel_lane_addr[lane] = {1'b0, panel_stage_c_base_q}
            + (21'(panel_stage_pair_q) << 7) + 21'(lane * 8);
      else
        panel_lane_addr[lane] = {1'b0, panel_stage_a_base_q}
            + (21'(panel_stage_group_q) << 7) + 21'(lane * 8);
    end
    if (!panel_stage_write_q && panel_stage_dtype_q != NPU_DTYPE_INT32)
      for (int lane = 0; lane < 8; lane++) begin
        if (panel_stage_dtype_q == NPU_DTYPE_INT8 || lane < 4) begin
          panel_lane_active[16 + lane] = 1'b1;
          panel_lane_addr[16 + lane] = {1'b0, panel_stage_b_base_q}
              + (21'(panel_stage_group_q) <<
                 (panel_stage_dtype_q == NPU_DTYPE_INT8 ? 6 : 5)) + 21'(lane * 8);
        end
      end
    panel_request_status = NPU_L1_OK;
    for (int lane = 0; lane < PANEL_LANES; lane++) begin
      panel_lane_bank[lane] = BANK_W'(panel_lane_addr[lane][19:3] % BANKS);
      if (panel_lane_active[lane] &&
          (panel_lane_addr[lane][20] || panel_lane_addr[lane] > 21'(L1_BYTES - 8)))
        panel_request_status = NPU_L1_ADDR_FAULT;
    end
    for (int lane = 0; lane < PANEL_LANES; lane++)
      if (panel_lane_active[lane] && panel_lane_addr[lane][2:0] != 0)
        panel_request_status = NPU_L1_PROTOCOL_ERROR;
    if (panel_stage_dtype_q != NPU_DTYPE_INT8 &&
        panel_stage_dtype_q != NPU_DTYPE_INT16 && panel_stage_dtype_q != NPU_DTYPE_INT32)
      panel_request_status = NPU_L1_PROTOCOL_ERROR;

    panel_bank_enable = '0;
    for (int bank = 0; bank < BANKS; bank++) begin
      panel_bank_row[bank] = '0;
      panel_bank_wdata[bank] = '0;
    end
    for (int lane = 0; lane < PANEL_LANES; lane++) begin
      if (panel_lane_active[lane] && panel_request_status == NPU_L1_OK &&
          (panel_phase_q ? lane >= 16 : lane < 16)) begin
        panel_bank_enable[panel_lane_bank[lane]] = 1'b1;
        panel_bank_row[panel_lane_bank[lane]] = ROW_W'(panel_lane_addr[lane][19:3] / BANKS);
        if (lane < 16)
          panel_bank_wdata[panel_lane_bank[lane]] = panel_stage_wdata_q[lane*64 +: 64];
      end
    end
  end

  assign panel_last = panel_phase_q || panel_stage_write_q
      || panel_stage_dtype_q == NPU_DTYPE_INT32 || panel_request_status != NPU_L1_OK;
  assign panel_request_execute = panel_stage_valid_q
      && (!panel_pending_q || panel_rsp_ready_i)
      && !(panel_last && panel_capture_valid_q && panel_capture_last_q);
  assign panel_stage_ready = !panel_stage_valid_q || (panel_request_execute && panel_last);
  assign panel_req_ready_o = panel_stage_ready;
  assign panel_rsp_valid_o = panel_pending_q;
  assign panel_rsp_rdata_o = panel_rsp_data_q;
  assign panel_rsp_status_o = panel_rsp_status_q;

  always_comb begin
    request_execute = '0;
    normal_bank_read = '0;
    normal_bank_write = '0;
    normal_alias_conflict = '0;
    for (int client = 0; client < CLIENTS; client++)
      if (request_valid_q[client] && request_credit[client] &&
          request_status[client] != NPU_L1_OK)
        request_execute[client] = 1'b1;
    for (int bank = 0; bank < BANKS; bank++) begin
      normal_read_client[bank] = '0;
      normal_write_client[bank] = '0;
      for (int offset = 0; offset < CLIENTS; offset++) begin
        int read_client, write_client;
        read_client = int'(rr_read_q[bank]) + offset;
        write_client = int'(rr_write_q[bank]) + offset;
        if (read_client >= CLIENTS) read_client = read_client - CLIENTS;
        if (write_client >= CLIENTS) write_client = write_client - CLIENTS;
        if (!normal_bank_read[bank] && request_valid_q[read_client]
            && !request_write_q[read_client] && request_credit[read_client]
            && request_status[read_client] == NPU_L1_OK
            && request_bank[read_client] == BANK_W'(bank)
            && !(panel_request_execute && panel_bank_enable[bank]
                 && (!panel_stage_write_q ||
                     panel_bank_row[bank] == request_row[read_client]))) begin
          normal_bank_read[bank] = 1'b1;
          normal_read_client[bank] = CLIENT_W'(read_client);
        end
        if (!normal_bank_write[bank] && request_valid_q[write_client]
            && request_write_q[write_client] && request_credit[write_client]
            && request_status[write_client] == NPU_L1_OK
            && request_bank[write_client] == BANK_W'(bank)
            && !(panel_request_execute && panel_bank_enable[bank]
                 && (panel_stage_write_q ||
                     panel_bank_row[bank] == request_row[write_client]))) begin
          normal_bank_write[bank] = 1'b1;
          normal_write_client[bank] = CLIENT_W'(write_client);
        end
      end
      // Different rows may use R and W together. Alternate conflicting
      // read/write grants so a continuously active writer cannot starve a reader.
      if (normal_bank_read[bank] && normal_bank_write[bank] &&
          request_row[normal_read_client[bank]] == request_row[normal_write_client[bank]]) begin
        normal_alias_conflict[bank] = 1'b1;
        if (conflict_write_q[bank]) normal_bank_read[bank] = 1'b0;
        else normal_bank_write[bank] = 1'b0;
      end
      if (normal_bank_read[bank]) request_execute[normal_read_client[bank]] = 1'b1;
      if (normal_bank_write[bank]) request_execute[normal_write_client[bank]] = 1'b1;
    end
  end

  for (genvar bank = 0; bank < BANKS; bank++) begin : g_bank
    wire panel_read = panel_request_execute && panel_bank_enable[bank] && !panel_stage_write_q;
    wire panel_write = panel_request_execute && panel_bank_enable[bank] && panel_stage_write_q;
    assign bank_read_enable[bank] = panel_read || normal_bank_read[bank];
    assign bank_write_enable[bank] = panel_write || normal_bank_write[bank];
    assign bank_read_row[bank] = panel_read ? panel_bank_row[bank]
        : request_row[normal_read_client[bank]];
    assign bank_write_row[bank] = panel_write ? panel_bank_row[bank]
        : request_row[normal_write_client[bank]];
    assign bank_wdata[bank] = panel_write ? panel_bank_wdata[bank]
        : request_wdata_q[normal_write_client[bank]];
    assign bank_wstrb[bank] = panel_write ? 8'hff : request_wstrb_q[normal_write_client[bank]];
    npu_l1buf_bank #(.ROWS(ROWS)) u_bank (
      .clk_i(clk_i), .read_enable_i(bank_read_enable[bank]), .read_row_i(bank_read_row[bank]),
      .rdata_o(bank_rdata[bank]), .write_enable_i(bank_write_enable[bank]),
      .write_row_i(bank_write_row[bank]), .wdata_i(bank_wdata[bank]), .wstrb_i(bank_wstrb[bank])
    );
    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        rr_read_q[bank] <= '0;
        rr_write_q[bank] <= '0;
        conflict_write_q[bank] <= 1'b0;
      end else begin
        if (normal_bank_read[bank])
          rr_read_q[bank] <= normal_read_client[bank] == CLIENT_W'(CLIENTS - 1)
              ? '0 : normal_read_client[bank] + 1'b1;
        if (normal_bank_write[bank])
          rr_write_q[bank] <= normal_write_client[bank] == CLIENT_W'(CLIENTS - 1)
              ? '0 : normal_write_client[bank] + 1'b1;
        if (normal_alias_conflict[bank]) conflict_write_q[bank] <= !conflict_write_q[bank];
      end
    end
  end

  always_comb begin
    panel_capture_data = panel_capture_phase_q ? panel_gather_q : '0;
    for (int lane = 0; lane < PANEL_LANES; lane++)
      if (panel_capture_read_q && panel_capture_lanes_q[lane])
        panel_capture_data[lane*64 +: 64] = bank_rdata[panel_capture_bank_q[lane]];
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      panel_stage_valid_q <= 1'b0;
      panel_stage_write_q <= 1'b0;
      panel_stage_dtype_q <= NPU_DTYPE_INT8;
      panel_stage_a_base_q <= '0;
      panel_stage_b_base_q <= '0;
      panel_stage_c_base_q <= '0;
      panel_stage_group_q <= '0;
      panel_stage_pair_q <= '0;
      panel_stage_wdata_q <= '0;
      panel_phase_q <= 1'b0;
      panel_capture_valid_q <= 1'b0;
      panel_capture_last_q <= 1'b0;
      panel_capture_phase_q <= 1'b0;
      panel_capture_read_q <= 1'b0;
      panel_capture_lanes_q <= '0;
      panel_capture_status_q <= NPU_L1_OK;
      for (int lane = 0; lane < PANEL_LANES; lane++) panel_capture_bank_q[lane] <= '0;
      panel_pending_q <= 1'b0;
      panel_rsp_data_q <= '0;
      panel_rsp_status_q <= NPU_L1_OK;
      panel_gather_q <= '0;
    end else begin
      if (panel_stage_ready) begin
        panel_stage_valid_q <= panel_req_valid_i;
        panel_phase_q <= 1'b0;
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
      end else if (panel_request_execute) panel_phase_q <= 1'b1;

      panel_capture_valid_q <= panel_request_execute;
      if (panel_request_execute) begin
        panel_capture_last_q <= panel_last;
        panel_capture_phase_q <= panel_phase_q;
        panel_capture_read_q <= !panel_stage_write_q && panel_request_status == NPU_L1_OK;
        panel_capture_status_q <= panel_request_status;
        for (int lane = 0; lane < PANEL_LANES; lane++) begin
          panel_capture_bank_q[lane] <= panel_lane_bank[lane];
          panel_capture_lanes_q[lane] <= panel_lane_active[lane]
              && (panel_phase_q ? lane >= 16 : lane < 16);
        end
      end
      if (panel_pending_q && panel_rsp_ready_i) panel_pending_q <= 1'b0;
      if (panel_capture_valid_q) begin
        panel_gather_q <= panel_capture_data;
        if (panel_capture_last_q) begin
          panel_rsp_data_q <= panel_capture_data;
          panel_rsp_status_q <= panel_capture_status_q;
          panel_pending_q <= 1'b1;
        end
      end
    end
  end

  always_comb begin
    l1_idle_o = !(|request_valid_q) && !(|completion_valid_q)
        && !panel_stage_valid_q && !panel_capture_valid_q && !panel_pending_q;
    for (int client = 0; client < CLIENTS; client++)
      if (rsp_count_q[client] != 0) l1_idle_o = 1'b0;
  end

  initial begin
    if (CLIENTS < 1 || L1_BYTES < 128 || L1_BYTES > (1 << 20)
        || L1_BYTES % (BANKS * 8) != 0 || BANKS != 16 || PANEL_LANES != 24)
      $error("L1BUF requires 16 1R1W banks, 24 panel lanes and an integral bank depth");
  end
endmodule
