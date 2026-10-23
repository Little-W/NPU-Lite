// 通用连续行 COPY 的宽通路选择；不支持或非法的描述符交给原控制器校验。
module npu_dma_wide_decode_reference #(parameter int DATA_W=256,L1_BYTES=2*1024*1024)(
  input logic [2047:0] desc_i,input logic [7:0] opcode_i,
  output logic eligible_o,src_l1_o,dst_l1_o,
  output logic [47:0] src_addr_o,dst_addr_o,
  output logic [31:0] row_bytes_o,rows_o,src_stride_o,dst_stride_o
);
  import npu_engine_pkg::*;
  localparam int SHIFT=$clog2(DATA_W/8);
  wire [7:0] rank=desc_i[16'h40*8+:8];
  wire [31:0] numeric=desc_i[448+:32];
  wire [1:0] dtype=numeric[1:0];
  wire [2:0] elem_bytes=dtype==NPU_DTYPE_INT8 ? 1 : dtype==NPU_DTYPE_INT16 ? 2 : 4;
  wire [1:0] elem_shift=dtype==NPU_DTYPE_INT8 ? 0 : dtype==NPU_DTYPE_INT16 ? 1 : 2;
  wire [63:0] source=desc_i[64+:64],destination=desc_i[256+:64];
  wire [63:0] source_region=desc_i[16'h98*8+:64],destination_region=desc_i[16'ha0*8+:64];
  wire [31:0] shape0=desc_i[16'h48*8+:32],shape1=desc_i[16'h4c*8+:32];
  wire [31:0] ss0=desc_i[16'h60*8+:32],ss1=desc_i[16'h64*8+:32];
  wire [31:0] ds0=desc_i[16'h78*8+:32],ds1=desc_i[16'h7c*8+:32];
  wire [33:0] row_size=34'(rank==1 ? shape0 : shape1)<<elem_shift;
  // 行数限定仅决定快速路径选择，不限制指令本身；更大张量仍可用通用路径。
  wire [31:0] count=rank==1 ? 32'd1 : shape0;
  wire [63:0] source_span=64'(16'(count-1))*64'(ss0)+64'(row_size);
  wire [63:0] destination_span=64'(16'(count-1))*64'(ds0)+64'(row_size);
  wire [64:0] source_end={1'b0,source}+65'(source_span);
  wire [64:0] destination_end={1'b0,destination}+65'(destination_span);
  assign src_l1_o=desc_i[16'h41*8+:8]==0;
  assign dst_l1_o=desc_i[16'h42*8+:8]==0;
  assign src_addr_o=source[47:0];assign dst_addr_o=destination[47:0];
  assign row_bytes_o=row_size[31:0];assign rows_o=count;
  assign src_stride_o=rank==1 ? row_size[31:0] : ss0;
  assign dst_stride_o=rank==1 ? row_size[31:0] : ds0;
  // COPY 的最内维固定连续；inline 描述符把该维 stride 留零。
  always_comb begin
    eligible_o=(opcode_i==NPU_DMA_COPY_1D || opcode_i==NPU_DMA_COPY_ND) &&
      desc_i[7:0]==1 && desc_i[15:8]==1 && desc_i[31:16]==256 &&
      (rank==1 || (rank==2 && opcode_i==NPU_DMA_COPY_ND)) &&
      dtype!=NPU_DTYPE_INT4 && dtype==numeric[7:6] &&
      numeric[9:8]==0 && numeric[31:17]==0 &&
      desc_i[16'h43*8+:8]==0 && desc_i[16'h46*8+:16]==0 &&
      desc_i[16'h45*8+:8]>=1 && desc_i[16'h45*8+:8]<=16 &&
      desc_i[16'h41*8+:8]<=1 && desc_i[16'h42*8+:8]<=1 &&
      count!=0 && count<=65535 && row_size!=0 && row_size[33:32]==0 &&
      (rank==1 ? ((ss0==0 || ss0==32'(elem_bytes)) && (ds0==0 || ds0==32'(elem_bytes))) :
       ((ss1==0 || ss1==32'(elem_bytes)) && (ds1==0 || ds1==32'(elem_bytes)) && 34'(ss0)>=row_size && 34'(ds0)>=row_size &&
        (ss0 & (DATA_W/8-1))==0 && (ds0 & (DATA_W/8-1))==0)) &&
      source[SHIFT-1:0]==0 && destination[SHIFT-1:0]==0 &&
      source_span<=source_region && destination_span<=destination_region &&
      (src_l1_o ? {1'b0,source}+65'(source_region)<=65'(L1_BYTES) :
        {1'b0,source}+65'(source_region)<=65'h1000000000000) &&
      (dst_l1_o ? {1'b0,destination}+65'(destination_region)<=65'(L1_BYTES) :
        {1'b0,destination}+65'(destination_region)<=65'h1000000000000) &&
      !source_end[64] && !destination_end[64] &&
      (src_l1_o ? source_end<=65'(L1_BYTES) : source_end<=65'h1000000000000) &&
      (dst_l1_o ? destination_end<=65'(L1_BYTES) : destination_end<=65'h1000000000000) &&
      !(src_l1_o==dst_l1_o && source_end>{1'b0,destination} && destination_end>{1'b0,source});
  end
endmodule
