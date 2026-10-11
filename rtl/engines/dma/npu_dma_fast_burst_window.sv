// DMA 连续搬运的 burst 边界和预取窗口计算。
// 组合计算仅根据行、源/目标 region、4 KiB page 和预取余量选择安全窗口。
module npu_dma_fast_burst_window (
  input  logic [8:0]  burst_limit_i,
  input  logic [31:0] row_beats_i,
  input  logic [45:0] src_region_beats_left_i,
  input  logic [45:0] dst_region_beats_left_i,
  input  logic [9:0]  page_beats_left_i,
  input  logic        page_boundary_active_i,
  input  logic [8:0]  selected_limit_q_i,
  input  logic [9:0]  prefetch_row_beats_q_i,
  input  logic [9:0]  prefetch_src_region_beats_left_q_i,
  input  logic [9:0]  prefetch_dst_region_beats_left_q_i,
  input  logic [9:0]  prefetch_page_beats_left_q_i,
  input  logic [9:0]  prefetch_page_beats_after_current_i,
  input  logic [8:0]  prefetch_limit_q_i,
  input  logic [9:0]  two_bursts_beats_i,
  input  logic [9:0]  three_bursts_beats_i,
  output logic [8:0]  selected_limit_o,
  output logic [9:0]  prefetch_row_beats_o,
  output logic [9:0]  prefetch_src_region_beats_left_o,
  output logic [9:0]  prefetch_dst_region_beats_left_o,
  output logic [9:0]  prefetch_page_beats_left_o,
  output logic [8:0]  prefetch_limit_o,
  output logic        prefetch_repeat_ok_o,
  output logic        prefetch_triple_ok_o
);
  localparam logic [8:0] MAX_BURST_BEATS = 9'd256;

  logic [8:0] min_row_src;
  logic [8:0] min_dst_page;
  logic [8:0] min_boundaries;
  logic [8:0] prefetch_row_cap;
  logic [8:0] prefetch_src_cap;
  logic [8:0] prefetch_dst_cap;
  logic [8:0] prefetch_page_cap;
  logic [8:0] prefetch_min_row_src;
  logic [8:0] prefetch_min_dst_page;
  logic [8:0] prefetch_min_boundaries;
  logic [10:0] row_beats_after_burst;
  logic [8:0] row_limit, src_region_limit, dst_region_limit, page_limit;

  always_comb begin
    if (row_beats_i >= MAX_BURST_BEATS)
      row_limit = MAX_BURST_BEATS;
    else
      row_limit = {1'b0, row_beats_i[7:0]};

    if (src_region_beats_left_i[45:8] != 0)
      src_region_limit = MAX_BURST_BEATS;
    else
      src_region_limit = {1'b0, src_region_beats_left_i[7:0]};

    if (dst_region_beats_left_i[45:8] != 0)
      dst_region_limit = MAX_BURST_BEATS;
    else
      dst_region_limit = {1'b0, dst_region_beats_left_i[7:0]};

    if (page_boundary_active_i) begin
      if (page_beats_left_i[9:8] != 0)
        page_limit = MAX_BURST_BEATS;
      else
        page_limit = {1'b0, page_beats_left_i[7:0]};
    end else begin
      page_limit = 9'd1;
    end

    min_row_src = row_limit < src_region_limit
      ? row_limit : src_region_limit;
    min_dst_page = dst_region_limit < page_limit
      ? dst_region_limit : page_limit;
    min_boundaries = min_row_src < min_dst_page
      ? min_row_src : min_dst_page;
    selected_limit_o = burst_limit_i < min_boundaries
      ? burst_limit_i : min_boundaries;

    // 每次只需保留最多三条 256-beat burst 的预取范围，超出部分饱和。
    if (|row_beats_i[31:11]) begin
      row_beats_after_burst = 11'd1023;
      prefetch_row_beats_o = 10'd1023;
    end else if (row_beats_i[10:0] > {2'b0, selected_limit_q_i}) begin
      row_beats_after_burst = row_beats_i[10:0] - {2'b0, selected_limit_q_i};
      if (row_beats_after_burst[10])
        prefetch_row_beats_o = 10'd1023;
      else
        prefetch_row_beats_o = row_beats_after_burst[9:0];
    end else begin
      row_beats_after_burst = 11'd0;
      prefetch_row_beats_o = 10'd0;
    end

    if (|src_region_beats_left_i[45:10])
      prefetch_src_region_beats_left_o = 10'd1023;
    else if (src_region_beats_left_i[9:0] > {1'b0, selected_limit_q_i})
      prefetch_src_region_beats_left_o =
        src_region_beats_left_i[9:0] - {1'b0, selected_limit_q_i};
    else
      prefetch_src_region_beats_left_o = 10'd0;

    if (|dst_region_beats_left_i[45:10])
      prefetch_dst_region_beats_left_o = 10'd1023;
    else if (dst_region_beats_left_i[9:0] > {1'b0, selected_limit_q_i})
      prefetch_dst_region_beats_left_o =
        dst_region_beats_left_i[9:0] - {1'b0, selected_limit_q_i};
    else
      prefetch_dst_region_beats_left_o = 10'd0;

    prefetch_page_beats_left_o = prefetch_page_beats_after_current_i;
    prefetch_row_cap = prefetch_row_beats_q_i >= 10'd256
      ? 9'd256 : prefetch_row_beats_q_i[8:0];
    prefetch_src_cap = prefetch_src_region_beats_left_q_i >= 10'd256
      ? 9'd256 : prefetch_src_region_beats_left_q_i[8:0];
    prefetch_dst_cap = prefetch_dst_region_beats_left_q_i >= 10'd256
      ? 9'd256 : prefetch_dst_region_beats_left_q_i[8:0];
    prefetch_page_cap = !page_boundary_active_i ||
        prefetch_page_beats_left_q_i >= 10'd256
      ? 9'd256 : prefetch_page_beats_left_q_i[8:0];
    prefetch_min_row_src = prefetch_row_cap < prefetch_src_cap
      ? prefetch_row_cap : prefetch_src_cap;
    prefetch_min_dst_page = prefetch_dst_cap < prefetch_page_cap
      ? prefetch_dst_cap : prefetch_page_cap;
    prefetch_min_boundaries = prefetch_min_row_src < prefetch_min_dst_page
      ? prefetch_min_row_src : prefetch_min_dst_page;
    prefetch_limit_o = burst_limit_i < prefetch_min_boundaries
      ? burst_limit_i : prefetch_min_boundaries;

    // 下一条或第三条 burst 只有在所有适用边界内完整容纳时才允许预取。
    prefetch_repeat_ok_o =
      (prefetch_limit_q_i == burst_limit_i) &&
      (prefetch_row_beats_q_i >= two_bursts_beats_i) &&
      (prefetch_src_region_beats_left_q_i >= two_bursts_beats_i) &&
      (prefetch_dst_region_beats_left_q_i >= two_bursts_beats_i) &&
      (!page_boundary_active_i ||
       (prefetch_page_beats_left_q_i >= two_bursts_beats_i));
    prefetch_triple_ok_o = prefetch_repeat_ok_o &&
      (prefetch_row_beats_q_i >= three_bursts_beats_i) &&
      (prefetch_src_region_beats_left_q_i >= three_bursts_beats_i) &&
      (prefetch_dst_region_beats_left_q_i >= three_bursts_beats_i) &&
      (!page_boundary_active_i ||
       (prefetch_page_beats_left_q_i >= three_bursts_beats_i));
  end
endmodule
