// 已有 FAST_LIMITS 准备拍的边界载荷寄存，不新增 DMA 控制状态。
// 把宽范围裁剪移出下一拍的最小值选择链；所有载荷由 enable 的阶段顺序保护。
module npu_dma_fast_bounds (
  input logic clk_i, capture_i,
  input logic [31:0] row_beats_i,
  input logic row_partial_i, inner_in_row_i,
  input logic [45:0] src_region_beats_i, dst_region_beats_i,
  input logic [9:0] page_beats_i,
  input logic page_active_i,
  output npu_dma_address_pkg::npu_dma_fast_bounds_t bounds_o
);
  always_ff @(posedge clk_i) if (capture_i) begin
    bounds_o.row_beats <= row_beats_i;
    bounds_o.row_partial <= row_partial_i;
    bounds_o.inner_in_row <= inner_in_row_i;
    bounds_o.src_region_beats <= {|src_region_beats_i[45:10], src_region_beats_i[9:0]};
    bounds_o.dst_region_beats <= {|dst_region_beats_i[45:10], dst_region_beats_i[9:0]};
    bounds_o.page_beats <= page_beats_i;
    bounds_o.row_limit <= |row_beats_i[31:8] ? 9'd256 : {1'b0, row_beats_i[7:0]};
    bounds_o.src_limit <= |src_region_beats_i[45:8] ? 9'd256 : {1'b0, src_region_beats_i[7:0]};
    bounds_o.dst_limit <= |dst_region_beats_i[45:8] ? 9'd256 : {1'b0, dst_region_beats_i[7:0]};
    bounds_o.page_limit <= !page_active_i ? 9'd1 :
        (|page_beats_i[9:8] ? 9'd256 : {1'b0, page_beats_i[7:0]});
  end
endmodule
