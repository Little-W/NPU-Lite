// 通用宽阵列入口的安全边界；只改变执行方式，不放宽公开Direct描述符或地址语义。
// 带独立量化/分组输出的命令仍交回统一PE的原控制端，逐项接入而不误解释字段。
module npu_matrix_parallel_tile_decode (
  input logic [7:0] opcode_i,input logic [2047:0] desc_i,
  input logic result_only_i,w4_only_i,
  output logic eligible_o,output logic [4:0] rows_o,columns_o,
  output logic [12:0] k_o,output logic [1:0] dtype_o,
  output logic w4_o,compact_c_o,compact_a_o,accumulate_o,
  output logic [8:0] a_stride_o,output logic [2:0] a_beats_o,
  output logic [12:0] groups_o
);
  import npu_engine_pkg::*;
  wire [31:0] m=desc_i[512+:32],n=desc_i[544+:32],k=desc_i[576+:32];
  wire [1:0] a=desc_i[448+:2],b=desc_i[450+:2];
  wire w4=a==NPU_DTYPE_INT8 && b==NPU_DTYPE_INT4;
  wire compact_a=desc_i[736+8],compact_c=desc_i[736+9];
  wire [1:0] row_shift=compact_a ? (w4 ? 2'd3 : a==NPU_DTYPE_INT8 ? 2'd2 : 2'd1) : 2'd3;
  // 合法形状已限制 M<=16、K<=4864；先在自然位宽计算，避免32位加法链
  // 进入任务入口CE。原始32位形状仍参与末端边界校验，不能截位接受非法任务。
  wire [13:0] k_round4={1'b0,k[12:0]}+14'd7;
  wire [13:0] k_round8={1'b0,k[12:0]}+14'd3;
  wire [12:0] groups=w4 ? k_round4[13:3] : a==NPU_DTYPE_INT8 ? k_round8[13:2] : k[12:0];
  wire [8:0] row_bytes={4'd0,m[4:0]}<<row_shift;
  wire [8:0] compact_stride=(row_bytes+9'd7)&9'h1f8;
  wire [8:0] stride=compact_a ? compact_stride : 9'd128;
  wire [8:0] a_beats=(row_bytes+9'd31)>>5;
  wire [31:0] c_bytes=compact_c ? 32'd64 : 32'd1024;
  // stride始终为8的倍数。六项门控移位树复用同一跨度乘积，避免DSP级联；
  // (groups-1)*stride = groups*stride-stride，只对合法groups>=1生效。
  wire [21:0] span0=(stride[3] ? {6'd0,groups,3'd0} : 22'd0)+
                       (stride[4] ? {5'd0,groups,4'd0} : 22'd0);
  wire [21:0] span1=(stride[5] ? {4'd0,groups,5'd0} : 22'd0)+
                       (stride[6] ? {3'd0,groups,6'd0} : 22'd0);
  wire [21:0] span2=(stride[7] ? {2'd0,groups,7'd0} : 22'd0)+
                       (stride[8] ? {1'd0,groups,8'd0} : 22'd0);
  wire [21:0] compact_tile_bytes=(span0+span1)+span2;
  wire [21:0] a_span=compact_tile_bytes-{13'd0,stride}+{14'd0,a_beats[2:0],5'd0};
  wire [21:0] a_end={1'b0,desc_i[64+:21]}+a_span;
  wire [21:0] b_span={9'd0,groups[12:0]}<<(a==NPU_DTYPE_INT16 ? 5 : 6);
  wire [21:0] b_end={1'b0,desc_i[128+:21]}+b_span;
  wire [21:0] c_end={1'b0,desc_i[256+:21]}+22'(c_bytes);
  logic [2047:0] expected;
  always_comb begin
    expected=0;expected[7:0]=1;expected[15:8]=2;expected[31:16]=256;
    expected[64+:64]={43'd0,desc_i[64+:21]};
    expected[128+:64]={43'd0,desc_i[128+:21]};
    expected[256+:64]={43'd0,desc_i[256+:21]};
    expected[448+:32]={24'd0,NPU_DTYPE_INT32,NPU_DTYPE_INT32,b,a};
    // cmd128原生前端置位饱和标志；普通INT32 Direct本来就按final输出饱和。
    // 同时接受旧手写descriptor的零标志，其余numeric扩展仍严格拒绝。
    expected[460]=desc_i[460];
    expected[512+:32]=m;expected[544+:32]=n;expected[576+:32]=k;expected[608+:32]=1;
    // 原Direct没有消费的逻辑shape/末尾附加信息保持原样，不能借此掩盖地址/stride差异。
    expected[640+:96]=desc_i[640+:96];expected[864+:1184]=desc_i[864+:1184];
    expected[736+:32]=32'h80 | (desc_i[742] ? 32'h40 : 0) | (compact_a ? 32'h100 : 0) | (compact_c ? 32'h200 : 0);
    // 原生前端的0x60是整个A tile跨度；旧手写compact任务也使用过单K组跨度。
    // 单tile内的实际K步长由M/dtype推导，两种旧入口均不改变数据布局。
    expected[768+:32]=compact_a ? (desc_i[768+:32]=={23'd0,stride} ? {23'd0,stride} :
        {10'd0,compact_tile_bytes}) : {12'd0,groups,7'd0};
    expected[800+:32]=a==NPU_DTYPE_INT16 ? {14'd0,groups,5'd0} : {13'd0,groups,6'd0};
    expected[832+:32]=c_bytes;
  end
  assign eligible_o=!result_only_i && opcode_i==NPU_MATRIX_DIRECT_GEMM && desc_i==expected &&
      (w4 || (!w4_only_i && a==b && (a==NPU_DTYPE_INT8 || a==NPU_DTYPE_INT16))) &&
      m>=1 && m<=16 && n>=1 && n<=16 && k>=1 && k<=4864 &&
      (!compact_c || m==1) && desc_i[64+:3]==0 && desc_i[128+:3]==0 && desc_i[256+:3]==0 &&
      a_end<=22'h200000 && b_end<=22'h200000 && c_end<=22'h200000;
  assign rows_o=m[4:0];assign columns_o=n[4:0];assign k_o=k[12:0];assign dtype_o=a;
  assign accumulate_o=desc_i[742];assign w4_o=w4;assign compact_a_o=compact_a;assign compact_c_o=compact_c;
  assign a_stride_o=stride[8:0];assign a_beats_o=a_beats[2:0];assign groups_o=groups[12:0];
endmodule
