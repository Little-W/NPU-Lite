// PV输入前端：对齐INT16与FP32 chunk均支持连续流式读，非对齐布局回退按行读；
// 复用原四/八bank载荷存储，允许覆盖已同步读出的旧quad，禁止覆盖尚未消费的未来行。
module npu_complex_pv_value_frontend #(
  parameter int LANES = 4,
  parameter int DATA_W = 64,
  parameter int SLOT_BITS = 6 - $clog2(LANES)
) (
  input  wire logic                        clk_i,
  input  wire logic                        reset_n,
  input  wire logic                        clear_i,
  input  wire logic                        stream_enable_i,
  input  wire logic                        continuous_i,
  input  wire logic                        start_valid_i,
  output wire logic                        start_ready_o,
  input  wire logic [20:0]                 source_base_i,
  input  wire logic [7:0]                  requested_row_i,
  input  wire logic [7:0]                  consumer_row_i,
  input  wire logic [7:0]                  row_count_i,
  input  wire logic                        int16_i,
  input  wire logic [5:0]                  exponent_i,
  input  wire logic                        overwrite_guard_i,
  input  wire logic [4:0]                  consumed_quads_i,
  output wire logic                        busy_o,
  output wire logic                        row_done_o,
  output wire logic [2:0]                  status_o,
  output wire logic [20:0]                 fault_addr_o,
  output wire logic                        req_valid_o,
  input  wire logic                        req_ready_i,
  output wire logic [20:0]                 req_addr_o,
  input  wire logic                        rsp_valid_i,
  output wire logic                        rsp_ready_o,
  input  wire logic [DATA_W-1:0]           rsp_data_i,
  input  wire logic [2:0]                  rsp_status_i,
  output wire logic                        beat_valid_o,
  output wire logic                        beat_ready_o,
  input  wire logic [63:0]                 legacy_data_i,
  input  wire logic                        legacy_intake_i,
  input  wire logic [2:0]                  legacy_offset_i,
  input  wire logic [5:0]                  legacy_lane_i,
  input  wire logic                        scalar_write_valid_i,
  input  wire logic [5:0]                  scalar_write_lane_i,
  input  wire logic [31:0]                 scalar_write_data_i,
  input  wire logic                        read_valid_i,
  input  wire logic [SLOT_BITS-1:0]        read_addr_i,
  output wire logic [LANES-1:0][31:0]      read_data_o,
  output wire logic                        write_pending_o
);
  localparam int OFFSET_BITS = $clog2(DATA_W / 8);

  // 布局仅在任务边界变化；clear 后留一拍锁存 chunk_mode，避免控制组合链过长。
  logic mode_valid_q, chunk_mode;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      mode_valid_q <= 1'b0;
      chunk_mode <= 1'b0;
    end else if (clear_i) begin
      mode_valid_q <= 1'b0;
      chunk_mode <= 1'b0;
    end else if (!mode_valid_q) begin
      chunk_mode <= stream_enable_i && continuous_i &&
          source_base_i[OFFSET_BITS-1:0] == 0 && row_count_i > 8'd1;
      mode_valid_q <= 1'b1;
    end
  end

  logic started_q, active_q;
  logic [7:0] completed_rows_q;
  wire chunk_start_ready, chunk_req, chunk_rsp_ready, chunk_beat, chunk_done;
  wire [20:0] chunk_addr, chunk_fault;
  wire [15:0] chunk_index;
  wire [2:0] chunk_status;
  wire [OFFSET_BITS-1:0] chunk_offset;
  wire row_start_ready, row_req, row_rsp_ready, row_beat, row_done;
  wire [20:0] row_addr, row_fault;
  wire [8:0] row_index;
  wire [2:0] row_status;
  wire [OFFSET_BITS-1:0] row_offset;
  wire store_ready;

  // INT16 每行 128B（chunk_index[14:7] 为行号），FP32 每行 256B（chunk_index[15:8] 为行号）。
  wire [7:0] incoming_row = int16_i ? chunk_index[14:7] : chunk_index[15:8];
  wire current_row = incoming_row == consumer_row_i;
  wire next_row = {1'b0, incoming_row} == {1'b0, consumer_row_i} + 9'd1;
  wire row_allowed = current_row || next_row;
  wire draining = chunk_status != 3'd0 || rsp_status_i != 3'd0;
  wire chunk_beat_ready = draining || (row_allowed && store_ready);
  wire chunk_start = mode_valid_q && chunk_mode && start_valid_i && !started_q;
  wire chunk_retire = chunk_beat && chunk_beat_ready;
  wire chunk_row_last_beat = int16_i
      ? (chunk_index[6:OFFSET_BITS] == (128 / (DATA_W / 8) - 1))
      : (chunk_index[7:OFFSET_BITS] == (256 / (DATA_W / 8) - 1));

  // 行末 beat 退休当拍即可预读下一行 slot0，隐藏行切换气泡。
  wire row_finishing = chunk_retire && !draining && chunk_row_last_beat &&
      incoming_row == requested_row_i;

  assign busy_o = chunk_mode && active_q;
  assign start_ready_o = mode_valid_q &&
      (chunk_mode ? (started_q || chunk_start_ready) : row_start_ready);
  assign row_done_o = chunk_mode ?
      ((started_q && chunk_status == 3'd0 && completed_rows_q > requested_row_i) ||
       row_finishing || (chunk_done && chunk_status != 3'd0)) : row_done;
  assign status_o = chunk_mode ? chunk_status : row_status;
  assign fault_addr_o = chunk_mode ? chunk_fault : row_fault;
  assign req_valid_o = chunk_mode ? chunk_req : row_req;
  assign req_addr_o = chunk_mode ? chunk_addr : row_addr;
  assign rsp_ready_o = chunk_mode ? chunk_rsp_ready : row_rsp_ready;
  assign beat_valid_o = chunk_mode ? chunk_beat : row_beat;
  assign beat_ready_o = chunk_mode ? chunk_beat_ready : store_ready;

  // 连续 chunk 读支持最大 128 行 FP32（32768B）或 128 行 INT16（16384B）。
  npu_complex_l1_row_reader #(
    .DATA_BYTES(DATA_W / 8),
    .BYTE_COUNT_WIDTH(16),
    .MAX_BYTES(32768),
    .STOP_ON_FAULT(1'b1)
  ) u_chunk (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .start_valid_i(chunk_start),
    .start_ready_o(chunk_start_ready),
    .base_i(source_base_i),
    .byte_count_i(int16_i ? {1'b0, row_count_i, 7'd0} : {row_count_i, 8'd0}),
    .req_valid_o(chunk_req),
    .req_ready_i(req_ready_i && chunk_mode),
    .req_addr_o(chunk_addr),
    .rsp_valid_i(rsp_valid_i && chunk_mode),
    .rsp_ready_o(chunk_rsp_ready),
    .rsp_status_i(rsp_status_i),
    .beat_valid_o(chunk_beat),
    .beat_ready_i(chunk_beat_ready),
    .beat_byte_offset_o(chunk_offset),
    .beat_row_byte_index_o(chunk_index),
    .done_valid_o(chunk_done),
    .done_ready_i(1'b1),
    .done_status_o(chunk_status),
    .done_fault_addr_o(chunk_fault)
  );

  npu_complex_l1_row_reader #(
    .DATA_BYTES(DATA_W / 8)
  ) u_row (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .start_valid_i(mode_valid_q && stream_enable_i && !chunk_mode && start_valid_i),
    .start_ready_o(row_start_ready),
    .base_i(source_base_i + (int16_i ? {6'd0, requested_row_i, 7'd0} : {5'd0, requested_row_i, 8'd0})),
    .byte_count_i(int16_i ? 9'd128 : 9'd256),
    .req_valid_o(row_req),
    .req_ready_i(req_ready_i && !chunk_mode),
    .req_addr_o(row_addr),
    .rsp_valid_i(rsp_valid_i && !chunk_mode),
    .rsp_ready_o(row_rsp_ready),
    .rsp_status_i(rsp_status_i),
    .beat_valid_o(row_beat),
    .beat_ready_i(store_ready),
    .beat_byte_offset_o(row_offset),
    .beat_row_byte_index_o(row_index),
    .done_valid_o(row_done),
    .done_ready_i(1'b1),
    .done_status_o(row_status),
    .done_fault_addr_o(row_fault)
  );

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      started_q <= 1'b0;
      active_q <= 1'b0;
      completed_rows_q <= 8'd0;
    end else if (clear_i) begin
      started_q <= 1'b0;
      active_q <= 1'b0;
      completed_rows_q <= 8'd0;
    end else begin
      if (chunk_start && chunk_start_ready) begin
        started_q <= 1'b1;
        active_q <= 1'b1;
      end
      if (chunk_retire && chunk_status == 3'd0 && rsp_status_i == 3'd0 && chunk_row_last_beat)
        completed_rows_q <= incoming_row + 8'd1;
      if (chunk_done)
        active_q <= 1'b0;
    end
  end

  wire store_intake = stream_enable_i ? (chunk_mode ?
      chunk_beat && row_allowed && !draining : row_beat && rsp_status_i == 3'd0) : legacy_intake_i;
  wire [OFFSET_BITS-1:0] byte_offset = stream_enable_i ?
      (chunk_mode ? chunk_offset : row_offset) : OFFSET_BITS'(legacy_offset_i);
  wire [8:0] byte_index = chunk_mode ?
      (int16_i ? {2'd0, chunk_index[6:0]} : {1'b0, chunk_index[7:0]}) : row_index;
  wire [5:0] first_lane = stream_enable_i ?
      (int16_i ? byte_index[6:1] : byte_index[7:2]) : legacy_lane_i;

  npu_complex_pv_value_store #(
    .LANES(LANES),
    .DATA_W(DATA_W)
  ) u_store (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(clear_i),
    .int16_i(int16_i),
    .exponent_i(exponent_i),
    .beat_narrow_i(!stream_enable_i),
    .beat_valid_i(store_intake),
    .beat_ready_o(store_ready),
    .beat_data_i(stream_enable_i ? rsp_data_i : DATA_W'(legacy_data_i)),
    .beat_byte_offset_i(byte_offset),
    .beat_first_lane_i(first_lane),
    .overwrite_guard_i(chunk_mode ? next_row : overwrite_guard_i),
    .consumed_quads_i(consumed_quads_i),
    .scalar_write_valid_i(scalar_write_valid_i),
    .scalar_write_lane_i(scalar_write_lane_i),
    .scalar_write_data_i(scalar_write_data_i),
    .read_valid_i(read_valid_i),
    .read_addr_i(read_addr_i),
    .read_data_o(read_data_o),
    .write_pending_o(write_pending_o)
  );

`ifndef SYNTHESIS
  always_ff @(posedge clk_i) if (reset_n) begin
    if (clear_i) assert (!active_q) else $fatal(1, "PV chunk cleared before read drain");
    if (chunk_retire && !draining) assert (row_allowed)
      else $fatal(1, "PV chunk overwrote a future row");
  end
`endif
endmodule
