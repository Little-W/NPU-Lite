`default_nettype none
// 连续宽读端口：只保留一个请求队列和一份响应额度，不展开成每 lane 通用客户端。
// bank 端口为固定连线；读回经两段 barrel rotate 恢复软件可见的连续地址顺序。
// 时序优化要点：在请求入队时预先计算跨行地址 row_plus1 与每 bank 回绕掩码 wrap_mask，
// 发射端仅做单级 2:1 选择，消除从请求队列输出到 bank 行地址与冲突比较器的加法/比较链。
module npu_l1_bank_read_port #(
  parameter int DATA_W = 4096,
  parameter int BANKS = 64,
  parameter int L1_BYTES = 2 * 1024 * 1024,
  localparam int LANES  = DATA_W / 64,
  localparam int BANK_W = $clog2(BANKS),
  localparam int ROW_W  = (L1_BYTES / (BANKS * 8) <= 1 ? 1 : $clog2(L1_BYTES / (BANKS * 8))),
  localparam int SPLIT  = (BANK_W + 1) / 2
) (
  input  wire logic                     clk_i,
  input  wire logic                     reset_n,
  input  wire logic                     req_valid_i,
  output wire logic                     req_ready_o,
  input  wire logic [20:0]              req_addr_i,
  input  wire logic [LANES-1:0]         req_mask_i,
  output wire logic                     rsp_valid_o,
  input  wire logic                     rsp_ready_i,
  output wire logic [DATA_W-1:0]        rsp_data_o,
  output wire logic [2:0]               rsp_status_o,
  output wire logic                     issue_valid_o,
  input  wire logic                     issue_ready_i,
  output wire logic [BANKS-1:0]         bank_mask_o,
  output wire logic [BANK_W-1:0]        bank_start_o,
  output wire logic [BANKS*ROW_W-1:0]   bank_rows_o,
  output wire logic [ROW_W-1:0]         bank_base_row_o,
  output wire logic [ROW_W-1:0]         bank_next_row_o,
  output wire logic [BANKS-1:0]         bank_wrap_mask_o,
  input  wire logic [BANKS*64-1:0]      bank_data_i,
  output wire logic                     idle_o
);
  import npu_rtl_pkg::*;

  typedef struct packed {
    logic [BANKS-1:0]  physical_mask;
    logic [BANKS-1:0]  wrap_mask;
    logic [LANES-1:0]  logical_mask;
    logic [ROW_W-1:0]  row;
    logic [ROW_W-1:0]  row_plus1;
    logic [BANK_W-1:0] start;
    logic [2:0]        status;
  } request_t;

  typedef struct packed {
    logic [BANK_W-1:0] start;
    logic [LANES-1:0]  mask;
    logic [2:0]        status;
  } tag_t;

  request_t head;
  logic request_valid, request_ready, response_ready;
  logic req_ready_int, rsp_valid_int;
  logic [DATA_W-1:0] rsp_data_int;
  logic [2:0] rsp_status_int;
  logic [3:0] reserved_q;
  logic [2:0] valid_q;
  tag_t tag_q [3], rotate_tag_q;
  logic rotate_valid_q;
  logic [BANKS*64-1:0] rotate_data_q;
  logic [2:0] input_status;
  logic [BANKS-1:0] input_mask [0:BANK_W];
  wire [BANK_W-1:0] input_start = req_addr_i[3 +: BANK_W];
  wire [ROW_W-1:0]  input_row = req_addr_i[3 + BANK_W +: ROW_W];
  wire [ROW_W-1:0]  input_row_plus1 = input_row + ROW_W'(1);
  wire [BANKS-1:0]  input_wrap_mask;
  wire pop   = rsp_valid_int && rsp_ready_i;
  wire issue = issue_valid_o && issue_ready_i;

  for (genvar bank = 0; bank < BANKS; bank++) begin : g_input_wrap
    if (bank == BANKS - 1) begin : g_last
      assign input_wrap_mask[bank] = 1'b0;
    end else begin : g_other
      assign input_wrap_mask[bank] = BANK_W'(bank) < input_start;
    end
  end

  // 额度覆盖命令寄存器、两拍 BRAM、旋转寄存器以及八项响应 FIFO。
  // 消费当拍可直接归还额度，因此稳态不插入第九拍气泡。
  assign req_ready_o   = req_ready_int;
  assign rsp_valid_o   = rsp_valid_int;
  assign rsp_data_o    = rsp_data_int;
  assign rsp_status_o  = rsp_status_int;
  assign issue_valid_o = request_valid && (reserved_q < 8 || pop);
  assign request_ready = issue_valid_o && issue_ready_i;
  assign idle_o        = !request_valid && reserved_q == 0 && !req_valid_i;

  always_comb begin
    input_status = NPU_L1_OK;
    for (integer lane = 0; lane < LANES; lane++)
      if (req_mask_i[lane] && {1'b0, req_addr_i} + 22'(8 * lane + 8) > 22'(L1_BYTES))
        input_status = NPU_L1_ADDR_FAULT;
    if (req_addr_i[2:0] != 0) input_status = NPU_L1_PROTOCOL_ERROR;
  end

  assign input_mask[0] = {{(BANKS - LANES){1'b0}}, req_mask_i};
  for (genvar level = 0; level < BANK_W; level++) begin : g_mask_rotate
    assign input_mask[level + 1] = input_start[level]
      ? (input_mask[level] << (1 << level)) | (input_mask[level] >> (BANKS - (1 << level)))
      : input_mask[level];
  end

  npu_sync_fifo #(
    .WIDTH($bits(request_t)),
    .DEPTH(2),
    .CUT_READY(1),
    .REGISTER_STORAGE(1)
  ) u_request (
    .clk_i         (clk_i),
    .reset_n       (reset_n),
    .clear_i       (1'b0),
    .s_valid_i     (req_valid_i),
    .s_ready_o     (req_ready_int),
    .s_data_i      ({input_mask[BANK_W], input_wrap_mask, req_mask_i,
                     input_row, input_row_plus1, input_start, input_status}),
    .m_valid_o     (request_valid),
    .m_ready_i     (request_ready),
    .m_data_o      (head),
    .empty_after_o ()
  );

  // 直接输出已寄存的基行、跨行与回绕掩码，供下游仲裁与冲突比较零加法复用。
  assign bank_mask_o      = head.status == NPU_L1_OK ? head.physical_mask : '0;
  assign bank_start_o     = head.start;
  assign bank_base_row_o  = head.row;
  assign bank_next_row_o  = head.row_plus1;
  assign bank_wrap_mask_o = head.wrap_mask;

  for (genvar bank = 0; bank < BANKS; bank++) begin : g_row
    if (bank == BANKS - 1) begin : g_last_row
      assign bank_rows_o[bank*ROW_W +: ROW_W] = head.row;
    end else begin : g_wrap_row
      assign bank_rows_o[bank*ROW_W +: ROW_W] = head.wrap_mask[bank] ? head.row_plus1 : head.row;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      reserved_q     <= '0;
      valid_q        <= '0;
      rotate_valid_q <= 1'b0;
    end else begin
      valid_q        <= {valid_q[1:0], issue};
      rotate_valid_q <= valid_q[2];
      case ({issue, pop})
        2'b10:   reserved_q <= reserved_q + 1'b1;
        2'b01:   reserved_q <= reserved_q - 1'b1;
        default: begin end
      endcase
    end
  end

  always_ff @(posedge clk_i) begin
    tag_q[0]     <= {head.start, head.logical_mask, head.status};
    tag_q[1]     <= tag_q[0];
    tag_q[2]     <= tag_q[1];
    rotate_tag_q <= tag_q[2];
  end

  // 64 个 bank 的任意起点需要六级 2:1 选择；中间寄存以隔断长组合通路。
  for (genvar level = 0; level <= BANK_W; level++) begin : g_rotate
    wire [BANKS*64-1:0] data;
    for (genvar bank = 0; bank < BANKS; bank++) begin : g_bank
      if (level == 0) begin : g_in
        assign data[bank*64 +: 64] = bank_data_i[bank*64 +: 64];
      end else if (level <= SPLIT) begin : g_stage1
        assign data[bank*64 +: 64] = tag_q[2].start[level-1]
          ? g_rotate[level-1].data[((bank + (1 << (level - 1))) % BANKS)*64 +: 64]
          : g_rotate[level-1].data[bank*64 +: 64];
      end else if (level == SPLIT + 1) begin : g_stage2_in
        assign data[bank*64 +: 64] = rotate_tag_q.start[level-1]
          ? rotate_data_q[((bank + (1 << (level - 1))) % BANKS)*64 +: 64]
          : rotate_data_q[bank*64 +: 64];
      end else begin : g_stage2
        assign data[bank*64 +: 64] = rotate_tag_q.start[level-1]
          ? g_rotate[level-1].data[((bank + (1 << (level - 1))) % BANKS)*64 +: 64]
          : g_rotate[level-1].data[bank*64 +: 64];
      end
    end
  end

  always_ff @(posedge clk_i) rotate_data_q <= g_rotate[SPLIT].data;

  logic [DATA_W-1:0] result_data;
  for (genvar lane = 0; lane < LANES; lane++) begin : g_output
    assign result_data[lane*64 +: 64] =
        (rotate_tag_q.status == NPU_L1_OK && rotate_tag_q.mask[lane])
        ? g_rotate[BANK_W].data[lane*64 +: 64] : 64'd0;
  end

  npu_sync_fifo #(
    .WIDTH(DATA_W + 3),
    .DEPTH(8),
    .CUT_READY(1),
    .REGISTER_STORAGE(1)
  ) u_response (
    .clk_i         (clk_i),
    .reset_n       (reset_n),
    .clear_i       (1'b0),
    .s_valid_i     (rotate_valid_q),
    .s_ready_o     (response_ready),
    .s_data_i      ({rotate_tag_q.status, result_data}),
    .m_valid_o     (rsp_valid_int),
    .m_ready_i     (rsp_ready_i),
    .m_data_o      ({rsp_status_int, rsp_data_int}),
    .empty_after_o ()
  );

`ifndef SYNTHESIS
  always_ff @(posedge clk_i) if (reset_n) begin
    assert (reserved_q <= 8) else $fatal(1, "native L1 read credit overflow");
    if (rotate_valid_q) assert (response_ready) else $fatal(1, "native L1 return overflow");
  end
`endif

  initial if (LANES > BANKS || DATA_W < 64 || DATA_W % 64 != 0 || BANKS < 4 || (BANKS & (BANKS - 1)) != 0)
    $fatal(1, "native L1 read requires up to one word per physical bank");
endmodule
`default_nettype wire
