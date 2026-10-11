// DMA datapath 的边界地址纯函数；所有输入显式传入，便于跨控制器复用。
package npu_dma_address_pkg;
  // 元素最多四字节；按八字节边界拆分高位距离和低位结束地址。
  function automatic logic beat_within_end(
    input logic [48:0] address,
    input logic [48:0] region_end,
    input logic [2:0] byte_count
  );
    logic [46:0] high_gap;
    logic [3:0] low_end;
    begin
      high_gap = {1'b0, region_end[48:3]} - {1'b0, address[48:3]};
      low_end = {1'b0, address[2:0]} + {1'b0, byte_count};
      beat_within_end = !high_gap[46] && ((|high_gap[45:1]) ||
          {high_gap[0], region_end[2:0]} >= low_end);
    end
  endfunction
  // 同一准备拍捕获的安全 burst 边界；区域压缩保留至少 1024 beat 标志。
  typedef struct packed {
    logic [31:0] row_beats;
    logic row_partial, inner_in_row;
    logic [10:0] src_region_beats, dst_region_beats;
    logic [9:0] page_beats;
    logic [8:0] row_limit, src_limit, dst_limit, page_limit;
  } npu_dma_fast_bounds_t;
endpackage
