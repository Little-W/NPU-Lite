module tb_tile_decode_equivalence;
  logic [2047:0] desc;
  logic [7:0] opcode;
  logic result_only,w4_only;
  wire eligible,reference_eligible;
  wire [58:0] unused,reference_unused;
  // 输出仅在eligible时有执行意义；非法形状可以使用自然位宽截断的中间结果。
  npu_matrix_parallel_tile_decode candidate(.opcode_i(opcode),.desc_i(desc),
    .result_only_i(result_only),.w4_only_i(w4_only),.eligible_o(eligible),
    .rows_o(unused[4:0]),.columns_o(unused[9:5]),.k_o(unused[22:10]),.dtype_o(unused[24:23]),
    .w4_o(unused[25]),.compact_c_o(unused[26]),.compact_a_o(unused[27]),.accumulate_o(unused[28]),
    .a_stride_o(unused[37:29]),.a_beats_o(unused[40:38]),.groups_o(unused[53:41]));
  npu_matrix_parallel_tile_decode_reference reference_dut(.opcode_i(opcode),.desc_i(desc),
    .result_only_i(result_only),.w4_only_i(w4_only),.eligible_o(reference_eligible),
    .rows_o(reference_unused[4:0]),.columns_o(reference_unused[9:5]),.k_o(reference_unused[22:10]),.dtype_o(reference_unused[24:23]),
    .w4_o(reference_unused[25]),.compact_c_o(reference_unused[26]),.compact_a_o(reference_unused[27]),.accumulate_o(reference_unused[28]),
    .a_stride_o(reference_unused[37:29]),.a_beats_o(reference_unused[40:38]),.groups_o(reference_unused[53:41]));
  integer rows,columns,k,ad,bd,groups,stride,beats,row_bytes;
  bit ca,cc;
  initial begin
    for(integer test_index=0;test_index<30000;test_index++)begin
      rows=1+$urandom_range(0,15);columns=1+$urandom_range(0,15);k=1+$urandom_range(0,4863);
      ad=test_index%3==2 ? 3 : 1;bd=test_index%3==0 ? 0 : ad;
      ca=$urandom_range(0,1);cc=rows==1 && $urandom_range(0,1);
      groups=bd==0 ? (k+7)/8 : ad==1 ? (k+3)/4 : k;
      row_bytes=rows*(ca ? (bd==0 ? 8 : ad==1 ? 4 : 2) : 8);
      stride=ca ? (row_bytes+7)/8*8 : 128;beats=(row_bytes+31)/32;
      desc=0;opcode=8'h41;result_only=test_index%17==0;w4_only=test_index%7==0;
      desc[7:0]=1;desc[15:8]=2;desc[31:16]=256;
      desc[64+:64]=test_index%5==0 ? 64'h1ffff8 : 64'h10000;
      desc[128+:64]=test_index%11==0 ? 64'h1fff80 : 64'h80000;
      desc[256+:64]=test_index%13==0 ? 64'h1ffff8 : 64'h100000;
      desc[448+:32]=2*64+2*16+bd*4+ad;desc[460]=test_index%2;
      desc[512+:32]=rows;desc[544+:32]=columns;desc[576+:32]=k;desc[608+:32]=1;
      desc[736+:32]=32'h80+(test_index%2 ? 32'h40 : 0)+(ca ? 32'h100 : 0)+(cc ? 32'h200 : 0);
      desc[768+:32]=ca ? (test_index%3 ? groups*stride : stride) : groups*128;
      desc[800+:32]=groups*(ad==3 ? 32 : 64);desc[832+:32]=cc ? 64 : 1024;
      case(test_index%19)
        0:desc[512+:32]=0;
        1:desc[512+:32]=32'h10000001;
        2:desc[576+:32]=4865;
        3:desc[576+:32]=32'h10000001;
        4:desc[768+:32]=desc[768+:32]+1;
        5:desc[480+:32]=37;
        default:begin end
      endcase
      #1;
      assert(eligible===reference_eligible)else $fatal(1,"eligibility changed index=%0d",test_index);
      if(eligible)assert(unused[53:0]===reference_unused[53:0])else $fatal(1,"shape changed index=%0d",test_index);
    end
    $display("TILE_DECODE_EQUIVALENCE_PASS cases=30000");$finish;
  end
endmodule
// 通用宽阵列入口的安全边界；只改变执行方式，不放宽公开Direct描述符或地址语义。
// 带独立量化/分组输出的命令仍交回统一PE的原控制端，逐项接入而不误解释字段。
module npu_matrix_parallel_tile_decode_reference (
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
  wire [31:0] groups=w4 ? (k+7)>>3 : a==NPU_DTYPE_INT8 ? (k+3)>>2 : k;
  wire [31:0] row_bytes=m<<row_shift;
  wire [31:0] compact_stride=(row_bytes+7)&32'hfffffff8;
  wire [31:0] stride=compact_a ? compact_stride : 32'd128;
  wire [31:0] a_beats=(row_bytes+31)>>5;
  wire [31:0] b_stride=a==NPU_DTYPE_INT16 ? 32'd32 : 32'd64;
  wire [31:0] c_bytes=compact_c ? 32'd64 : 32'd1024;
  wire [21:0] compact_tile_bytes=groups[12:0]*stride[8:0];
  wire [21:0] a_span=22'(groups[12:0]-13'd1)*22'(stride[8:0])+22'(a_beats[2:0]<<5);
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
    expected[768+:32]=compact_a ? (desc_i[768+:32]==stride ? stride :
        {10'd0,compact_tile_bytes}) : groups<<7;
    expected[800+:32]=groups*b_stride;expected[832+:32]=c_bytes;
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
