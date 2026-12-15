`default_nettype none
// 无存储的轮转选择：after_mask_i 表示上次提交者之后的客户端集合。
// 将尾段优先编码与全段优先编码并行展开，末级仅用 2:1 选择器按 |tail 选出独热授权，
// 避免“先归约 |tail、再选候选、再做优先编码”的串行逻辑深度。
module npu_l1_rr_select #(
  parameter int CLIENTS = 2
) (
  input  wire logic [CLIENTS-1:0] eligible_i,
  input  wire logic [CLIENTS-1:0] after_mask_i,
  output wire logic [CLIENTS-1:0] grant_o
);
  wire [CLIENTS-1:0] tail = eligible_i & after_mask_i;
  wire any_tail = |tail;
  wire [CLIENTS-1:0] grant_tail;
  wire [CLIENTS-1:0] grant_all;

  for (genvar c = 0; c < CLIENTS; c++) begin : g_candidate
    if (c == 0) begin : g_first
      assign grant_tail[0] = tail[0];
      assign grant_all[0]  = eligible_i[0];
    end else begin : g_rest
      assign grant_tail[c] = tail[c] && !(|tail[c-1:0]);
      assign grant_all[c]  = eligible_i[c] && !(|eligible_i[c-1:0]);
    end
    assign grant_o[c] = any_tail ? grant_tail[c] : grant_all[c];
  end
endmodule

// 每 bank 独立兼容仲裁器。
// 预约条件分别并行求解兼容胜者，再在提交多路器处选择，防止先选中不可提交者再取消导致饿死。
// 时序优化要点：
// 1. 读/写有效指示 read_o/write_o 直接由请求存在性归约得到，不串联在独热授权之后；
// 2. 普通同址冲突 ordinary_alias 仅在普通通路去重，不将预约信号反向耦合回冲突检测；
// 3. 轮转指针更新按独热互补性质折半归约扇入，降低授权到指针寄存器的组合深度。
module npu_l1_bank_arbiter #(
  parameter int CLIENTS = 2,
  parameter int ROW_W = 8,
  parameter int PANEL_CHUNKS = 2,
  parameter bit PANEL_BLOCKS_BOTH = 0,
  localparam int CLIENT_W = (CLIENTS <= 1) ? 1 : $clog2(CLIENTS),
  localparam int CHUNK_W  = $clog2(PANEL_CHUNKS)
) (
  input  wire logic                             clk_i,
  input  wire logic                             reset_n,
  input  wire logic [CLIENTS-1:0]               read_eligible_i,
  input  wire logic [CLIENTS-1:0]               write_eligible_i,
  input  wire logic [CLIENTS*ROW_W-1:0]         rows_i,
  input  wire logic [CLIENTS*CLIENTS-1:0]       same_row_i,
  input  wire logic                             panel_active_i,
  input  wire logic                             panel_write_i,
  input  wire logic [CHUNK_W-1:0]               panel_chunk_i,
  input  wire logic [PANEL_CHUNKS*ROW_W-1:0]    panel_rows_i,
  input  wire logic                             native_active_i,
  input  wire logic [CLIENTS-1:0]               native_same_row_i,
  output wire logic                             read_o,
  output wire logic                             write_o,
  output wire logic [CLIENTS-1:0]               read_grant_o,
  output wire logic [CLIENTS-1:0]               write_grant_o,
  output wire logic [CLIENT_W-1:0]              read_client_o,
  output wire logic [CLIENT_W-1:0]              write_client_o
);
  logic [CLIENTS-1:0] read_after_q;
  logic [CLIENTS-1:0] write_after_q;
  logic prefer_write_q;

  initial if (CLIENTS < 1 || ROW_W < 1 || PANEL_CHUNKS < 2 || (PANEL_CHUNKS & (PANEL_CHUNKS - 1)) != 0)
    $fatal(1, "invalid L1 bank arbiter geometry");

  wire [CLIENTS-1:0] ordinary_read;
  wire [CLIENTS-1:0] ordinary_write;
  wire [CLIENTS-1:0] native_write_elig = write_eligible_i & ~native_same_row_i;
  wire [CLIENTS-1:0] native_write;
  wire [PANEL_CHUNKS*CLIENTS-1:0] panel_read;
  wire [PANEL_CHUNKS*CLIENTS-1:0] panel_write;
  wire [PANEL_CHUNKS-1:0] panel_read_any;
  wire [PANEL_CHUNKS-1:0] panel_write_any;

  npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_read (
    .eligible_i   (read_eligible_i),
    .after_mask_i (read_after_q),
    .grant_o      (ordinary_read)
  );
  npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_write (
    .eligible_i   (write_eligible_i),
    .after_mask_i (write_after_q),
    .grant_o      (ordinary_write)
  );
  npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_native_write (
    .eligible_i   (native_write_elig),
    .after_mask_i (write_after_q),
    .grant_o      (native_write)
  );

  if (!PANEL_BLOCKS_BOTH) begin : g_panel_compatible
    for (genvar chunk = 0; chunk < PANEL_CHUNKS; chunk++) begin : g_chunk
      wire [CLIENTS-1:0] different_row;
      for (genvar c = 0; c < CLIENTS; c++) begin : g_row
        assign different_row[c] =
            rows_i[c*ROW_W +: ROW_W] != panel_rows_i[chunk*ROW_W +: ROW_W];
      end
      wire [CLIENTS-1:0] chunk_read_elig  = read_eligible_i  & different_row;
      wire [CLIENTS-1:0] chunk_write_elig = write_eligible_i & different_row;
      assign panel_read_any[chunk]  = |chunk_read_elig;
      assign panel_write_any[chunk] = |chunk_write_elig;
      // 分别使用已登记的 A/B 行，不把阶段选择串到比较和轮转选择之前。
      npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_read (
        .eligible_i   (chunk_read_elig),
        .after_mask_i (read_after_q),
        .grant_o      (panel_read[chunk*CLIENTS +: CLIENTS])
      );
      npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_write (
        .eligible_i   (chunk_write_elig),
        .after_mask_i (write_after_q),
        .grant_o      (panel_write[chunk*CLIENTS +: CLIENTS])
      );
    end
  end else begin : g_panel_exclusive
    assign panel_read      = '0;
    assign panel_write     = '0;
    assign panel_read_any  = '0;
    assign panel_write_any = '0;
  end

  wire [CLIENTS-1:0] alias_readers;
  for (genvar c = 0; c < CLIENTS; c++) begin : g_alias
    assign alias_readers[c] = ordinary_read[c] &&
        (|(ordinary_write & same_row_i[c*CLIENTS +: CLIENTS]));
  end
  // 普通读写同址冲突检测仅作用于普通候选；预约信号仅门控 prefer_write_q 翻转。
  wire ordinary_alias    = |alias_readers;
  wire ordinary_conflict = ordinary_alias && !panel_active_i && !native_active_i;

  wire any_ord_read     = |read_eligible_i;
  wire any_ord_write    = |write_eligible_i;
  wire any_native_write = |native_write_elig;

  logic read_any_comb;
  logic write_any_comb;
  logic [CLIENTS-1:0] read_grant_comb;
  logic [CLIENTS-1:0] write_grant_comb;
  logic [CLIENT_W-1:0] read_client_comb;
  logic [CLIENT_W-1:0] write_client_comb;

  always_comb begin
    read_grant_comb  = ordinary_read;
    write_grant_comb = ordinary_write;
    read_any_comb    = any_ord_read;
    write_any_comb   = any_ord_write;
    if (ordinary_alias) begin
      if (prefer_write_q) begin
        read_grant_comb = '0;
        read_any_comb   = 1'b0;
      end else begin
        write_grant_comb = '0;
        write_any_comb   = 1'b0;
      end
    end
    if (panel_active_i) begin
      read_grant_comb  = panel_write_i ? panel_read[panel_chunk_i*CLIENTS +: CLIENTS] : '0;
      write_grant_comb = panel_write_i ? '0 : panel_write[panel_chunk_i*CLIENTS +: CLIENTS];
      read_any_comb    = panel_write_i ? panel_read_any[panel_chunk_i] : 1'b0;
      write_any_comb   = panel_write_i ? 1'b0 : panel_write_any[panel_chunk_i];
    end
    if (native_active_i) begin
      read_grant_comb  = '0;
      read_any_comb    = 1'b0;
      // 面板写已占用物理写口；其他情况下使用与原生读不同行的兼容写胜者。
      write_grant_comb = (panel_active_i && panel_write_i) ? '0 : native_write;
      write_any_comb   = (panel_active_i && panel_write_i) ? 1'b0 : any_native_write;
    end
    read_client_comb  = '0;
    write_client_comb = '0;
    for (integer c = 0; c < CLIENTS; c++) begin
      read_client_comb  |= CLIENT_W'(c) & {CLIENT_W{read_grant_comb[c]}};
      write_client_comb |= CLIENT_W'(c) & {CLIENT_W{write_grant_comb[c]}};
    end
  end

  assign read_o         = read_any_comb;
  assign write_o        = write_any_comb;
  assign read_grant_o   = read_grant_comb;
  assign write_grant_o  = write_grant_comb;
  assign read_client_o  = read_client_comb;
  assign write_client_o = write_client_comb;

  // 利用独热授权的上下半区互补性，将轮转指针下一拍计算的最大归约扇入减半。
  wire [CLIENTS-1:0] read_after_next;
  wire [CLIENTS-1:0] write_after_next;
  for (genvar c = 0; c < CLIENTS; c++) begin : g_after_next
    if (c == CLIENTS - 1) begin : g_msb
      assign read_after_next[c]  = 1'b1;
      assign write_after_next[c] = 1'b1;
    end else if (c == 0) begin : g_lsb
      assign read_after_next[0]  = read_grant_comb[CLIENTS-1];
      assign write_after_next[0] = write_grant_comb[CLIENTS-1];
    end else if (c <= CLIENTS / 2) begin : g_low
      assign read_after_next[c]  = read_grant_comb[CLIENTS-1] || (|read_grant_comb[c-1:0]);
      assign write_after_next[c] = write_grant_comb[CLIENTS-1] || (|write_grant_comb[c-1:0]);
    end else begin : g_high
      assign read_after_next[c]  = !(|read_grant_comb[CLIENTS-2:c]);
      assign write_after_next[c] = !(|write_grant_comb[CLIENTS-2:c]);
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      read_after_q   <= '1;
      write_after_q  <= '1;
      prefer_write_q <= 1'b0;
    end else begin
      // 只按实际提交更新指针；未获准的候选保留原请求与响应额度。
      if (read_any_comb)  read_after_q  <= read_after_next;
      if (write_any_comb) write_after_q <= write_after_next;
      if (ordinary_conflict) prefer_write_q <= !prefer_write_q;
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk_i) if (reset_n) begin
    assert ($onehot0(read_grant_o) && $onehot0(write_grant_o))
      else $fatal(1, "L1 bank multiple grant");
    assert (!(native_active_i && panel_active_i && !panel_write_i))
      else $fatal(1, "L1 bank double read reservation");
    assert (read_o == (|read_grant_o) && write_o == (|write_grant_o))
      else $fatal(1, "L1 bank grant summary mismatch");
  end
`endif
endmodule
`default_nettype wire
