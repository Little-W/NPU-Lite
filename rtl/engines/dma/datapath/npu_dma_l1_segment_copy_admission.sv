// PACK/SPLIT的整条命令预校验：只接收L1内、8字节对齐、同dtype的完整字节段。
// 段数/段长/地址均来自指令，不按模型形状硬编码；其他情况保持原控制通路。
module npu_dma_l1_segment_copy_admission (
  input logic clk_i,reset_n,capture_i,
  input logic [7:0] opcode_i,
  input logic [2047:0] descriptor_i,
  input logic at_first_byte_i,
  output logic eligible_o,
  output npu_engine_pkg::npu_dma_l1_copy_cmd_t command_o
);
  import npu_engine_pkg::*;
  wire pack=opcode_i==NPU_DMA_PACK;
  wire split=opcode_i==NPU_DMA_SPLIT;
  wire [63:0] source=descriptor_i[64+:64],destination=descriptor_i[256+:64];
  wire [31:0] numeric_cfg=descriptor_i['h38*8+:32];
  wire [15:0] count=descriptor_i['ha8*8+:16],bytes=descriptor_i['haa*8+:16];
  wire [31:0] stride=descriptor_i['hac*8+:32];
  wire [63:0] source_region=descriptor_i['h98*8+:64],destination_region=descriptor_i['ha0*8+:64];
  wire [21:0] total_bytes=count[8:0]*bytes[12:0];
  wire [29:0] last_row=(count[8:0]-9'd1)*stride[20:0];
  wire [30:0] strided_bytes={1'b0,last_row}+{18'd0,bytes[12:0]};
  wire [30:0] source_span=pack ? strided_bytes : {9'd0,total_bytes};
  wire [30:0] destination_span=split ? strided_bytes : {9'd0,total_bytes};
  logic [21:0] total_bytes_q;
  logic [30:0] source_span_q,destination_span_q;
  logic geometry_valid_q;
  wire [22:0] source_end={2'd0,source[20:0]}+{1'b0,source_span_q[21:0]};
  wire [22:0] destination_end={2'd0,destination[20:0]}+{1'b0,destination_span_q[21:0]};
  wire [7:0] limit=descriptor_i['h45*8+:8];
  // 利用现有CHECK→REGION→CURSOR→PREP准备拍，切断跨度乘法到准入比较的路径。
  // 不新增状态，也不在运行过程中重算每段的全局范围。
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin total_bytes_q<=0;source_span_q<=0;destination_span_q<=0;geometry_valid_q<=0;end
    else if(capture_i)begin
      total_bytes_q<=total_bytes;source_span_q<=source_span;destination_span_q<=destination_span;
      geometry_valid_q<=(pack || split) && descriptor_i['h40*8+:32]==32'd1 &&
        numeric_cfg[1:0]==numeric_cfg[7:6] && limit>=1 && limit<=16 &&
        count>=1 && count<=256 && bytes>=8 && bytes<=4096 && bytes[2:0]==0 &&
        stride>=bytes && stride[31:21]==0 && stride[2:0]==0 &&
        source[63:21]==0 && destination[63:21]==0 && source[2:0]==0 && destination[2:0]==0 &&
        source_region[63:22]==0 && destination_region[63:22]==0;
    end
  always_comb begin
    command_o='0;
    command_o.src_base=source[20:0];command_o.dst_base=destination[20:0];
    command_o.beat_count=total_bytes_q[20:3];command_o.row_beats={8'd0,bytes[12:3]};
    command_o.src_row_stride=pack ? stride[20:0] : {8'd0,bytes[12:0]};
    command_o.dst_row_stride=split ? stride[20:0] : {8'd0,bytes[12:0]};
    // 公开max_outstanding沿用原合法性语义；内部L1 FIFO独立预留八项信用，
    // 不意味着MIF/DDR有八个AXI事务，也不改变指令可见的搬运顺序。
    command_o.outstanding_limit=5'd8;
  end
  assign eligible_o=geometry_valid_q && at_first_byte_i &&
    source_span_q[30:22]==0 && destination_span_q[30:22]==0 &&
    source_span_q[21:0]<=source_region[21:0] && destination_span_q[21:0]<=destination_region[21:0] &&
    source_end<=23'h200000 && destination_end<=23'h200000;
endmodule
