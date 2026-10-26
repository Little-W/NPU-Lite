// 指令准备阶段验证整块L1转置。非整tile/非INT16等情况沿用通用DMA路径。
module npu_dma_l1_transpose_admission (
  input logic clk_i,reset_n,capture_i,
  input logic [7:0] opcode_i,
  input logic [2047:0] descriptor_i,
  output logic eligible_o,
  output npu_engine_pkg::npu_dma_l1_transpose_cmd_t command_o
);
  import npu_engine_pkg::*;
  wire [63:0] source=descriptor_i[64+:64],destination=descriptor_i[256+:64];
  wire [63:0] source_region=descriptor_i['h98*8+:64],destination_region=descriptor_i['ha0*8+:64];
  wire [31:0] rows=descriptor_i['h48*8+:32],columns=descriptor_i['h4c*8+:32];
  wire [31:0] source_stride=descriptor_i['h60*8+:32],destination_stride=descriptor_i['h78*8+:32];
  wire [31:0] numeric_cfg=descriptor_i['h38*8+:32];
  wire [7:0] limit=descriptor_i['h45*8+:8];
  wire [25:0] elements=rows[12:0]*columns[12:0];
  wire [33:0] source_span=(rows[12:0]-13'd1)*source_stride[20:0]+{20'd0,columns[12:0],1'b0};
  wire [33:0] destination_span=(columns[12:0]-13'd1)*destination_stride[20:0]+{20'd0,rows[12:0],1'b0};
  logic geometry_valid_q;
  logic [33:0] source_span_q,destination_span_q;
  logic [25:0] elements_q;
  wire [34:0] source_end={14'd0,source[20:0]}+{1'b0,source_span_q};
  wire [34:0] destination_end={14'd0,destination[20:0]}+{1'b0,destination_span_q};
  // CHECK拍锁存乘法结果，后续REGION/PREP拍完成比较，避免乘法串到请求使能。
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin geometry_valid_q<=0;source_span_q<=0;destination_span_q<=0;elements_q<=0;end
    else if(capture_i)begin
      source_span_q<=source_span;destination_span_q<=destination_span;elements_q<=elements;
      geometry_valid_q<=opcode_i==NPU_DMA_TRANSPOSE_2D && descriptor_i['h40*8+:8]==2 &&
        descriptor_i['h41*8+:16]==0 && descriptor_i['h43*8+:8]==0 &&
        numeric_cfg[1:0]==NPU_DTYPE_INT16 && numeric_cfg[7:6]==NPU_DTYPE_INT16 &&
        rows>=4 && rows<=4096 && columns>=4 && columns<=4096 && rows[1:0]==0 && columns[1:0]==0 &&
        (descriptor_i['h64*8+:32]==0 || descriptor_i['h64*8+:32]==2) &&
        (descriptor_i['h7c*8+:32]==0 || descriptor_i['h7c*8+:32]==2) &&
        source_stride[31:21]==0 && destination_stride[31:21]==0 &&
        source_stride>={columns[30:0],1'b0} && destination_stride>={rows[30:0],1'b0} &&
        source_stride[2:0]==0 && destination_stride[2:0]==0 && limit>=1 && limit<=16 &&
        source[63:21]==0 && destination[63:21]==0 && source[2:0]==0 && destination[2:0]==0;
    end
  always_comb begin
    command_o='0;
    command_o.src_base=source[20:0];command_o.dst_base=destination[20:0];
    command_o.src_row_stride=source_stride[20:0];command_o.dst_row_stride=destination_stride[20:0];
    command_o.tile_columns=columns[12:2];command_o.beat_count=elements_q[20:2];
  end
  assign eligible_o=geometry_valid_q && elements_q[25:21]==0 &&
    source_span_q<=source_region && destination_span_q<=destination_region &&
    source_end<=35'h200000 && destination_end<=35'h200000;
endmodule
