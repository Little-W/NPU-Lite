// COPY_1D的快速转换准入；不绕过父模块的descriptor、shape和region重叠检查。
// 只处理整四元素、8-byte对齐、全范围合法的L1 INT16↔INT32，其他合法任务沿用原路径。
module npu_dma_l1_convert_admission(
  input logic [7:0] opcode_i,rank_i,src_space_i,dst_space_i,convert_mode_i,
  input logic [1:0] src_dtype_i,dst_dtype_i,
  input logic [31:0] elements_i,
  input logic [48:0] src_addr_i,dst_addr_i,
  input logic [63:0] src_base_i,dst_base_i,src_region_i,dst_region_i,
  output logic candidate_o,eligible_o
);
  import npu_engine_pkg::*;
  wire widen=src_dtype_i==NPU_DTYPE_INT16 && dst_dtype_i==NPU_DTYPE_INT32 && convert_mode_i==1;
  wire narrow=src_dtype_i==NPU_DTYPE_INT32 && dst_dtype_i==NPU_DTYPE_INT16 && convert_mode_i==2;
  wire [33:0] src_bytes={2'd0,elements_i}<<(widen ? 1 : 2);
  wire [33:0] dst_bytes={2'd0,elements_i}<<(widen ? 2 : 1);
  // 1D任务从base开始；检查完整源/目标跨度，禁止21-bit游标越界后回绕。
  wire [21:0] src_end={1'b0,src_addr_i[20:0]}+{1'b0,src_bytes[20:0]};
  wire [21:0] dst_end={1'b0,dst_addr_i[20:0]}+{1'b0,dst_bytes[20:0]};
  assign candidate_o=opcode_i==NPU_DMA_COPY_1D && rank_i==1 &&
      src_space_i==0 && dst_space_i==0 && (widen || narrow) &&
      elements_i!=0 && elements_i[1:0]==0 &&
      src_addr_i[2:0]==0 && dst_addr_i[2:0]==0 &&
      src_addr_i[20:0]==src_base_i[20:0] && dst_addr_i[20:0]==dst_base_i[20:0];
  assign eligible_o=candidate_o &&
      src_addr_i[48:21]==0 && dst_addr_i[48:21]==0 &&
      src_addr_i[2:0]==0 && dst_addr_i[2:0]==0 &&
      src_base_i[63:21]==0 && dst_base_i[63:21]==0 &&
      src_region_i[63:21]==0 && dst_region_i[63:21]==0 &&
      src_bytes[33:21]==0 && dst_bytes[33:21]==0 &&
      src_bytes<=src_region_i && dst_bytes<=dst_region_i &&
      !(src_end[21] && |src_end[20:0]) && !(dst_end[21] && |dst_end[20:0]);
endmodule
