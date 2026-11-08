// QFR2 精确量化：FP32 只作位型解析，尾数/指数运算、17级恢复除法和RNE全部为整数。
// 每拍接受一项，无倒数、浮点乘法器或FP64。结果不含dtype饱和，交给公共出口处理。
module npu_complex_exact_requant_pipeline #(
  parameter int TAG_W=7
) (
  input logic clk_i,reset_n,valid_i,
  input logic [31:0] value_i,scale_i,
  input logic signed [31:0] zero_point_i,
  input logic [TAG_W-1:0] tag_i,
  output logic valid_o,exceptional_o,
  output logic signed [33:0] value_o,
  output logic [TAG_W-1:0] tag_o
);
  typedef struct packed {
    logic sign,exceptional,force_zero,force_sat;
    logic signed [31:0] zero_point;
    logic [TAG_W-1:0] tag;
  } meta_t;
  meta_t prep_meta_q,meta_q[0:17];
  logic prep_valid_q,valid_q[0:17];
  logic [23:0] mx,ms,nx,ns,mx_q,ms_q;
  logic [4:0] lx,ls;
  logic signed [10:0] delta,delta_q;
  logic [40:0] remainder_q[0:17];
  logic [24:0] divisor_q[0:17];
  logic [16:0] quotient_q[0:17];
  // 静态展开的优先编码；后接寄存器，指数与宽移位不叠在同一级。
  always_comb begin
    mx={value_i[30:23]!=0,value_i[22:0]};
    ms={scale_i[30:23]!=0,scale_i[22:0]};
    lx=0;ls=0;
    for(integer i=0;i<24;i++)begin
      if(mx[i])lx=5'(23-i);
      if(ms[i])ls=5'(23-i);
    end
    nx=mx<<lx;ns=ms<<ls;
    delta=11'((value_i[30:23]==0 ? 1 : int'(value_i[30:23]))-
             int'(lx)-(scale_i[30:23]==0 ? 1 : int'(scale_i[30:23]))+int'(ls));
  end
  always_ff @(posedge clk_i)begin
    if(valid_i)begin
      mx_q<=nx;ms_q<=ns;delta_q<=delta;
      prep_meta_q.sign<=value_i[31];prep_meta_q.zero_point<=zero_point_i;
      prep_meta_q.tag<=tag_i;
      prep_meta_q.exceptional<=value_i[30:23]==255 || scale_i[30:23]==255 ||
          scale_i[31] || scale_i[30:0]==0;
      prep_meta_q.force_zero<=mx==0 || delta < -1;
      prep_meta_q.force_sat<=mx!=0 && delta>=17;
    end
    if(prep_valid_q)begin
      meta_q[0]<=prep_meta_q;
      remainder_q[0]<=prep_meta_q.force_zero || prep_meta_q.force_sat ? 41'd0 :
          ({17'd0,mx_q} << (delta_q>0 ? 5'(delta_q) : 5'd0));
      divisor_q[0]<=delta_q == -1 ? {ms_q,1'b0} : {1'b0,ms_q};
      quotient_q[0]<=0;
    end
  end
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin prep_valid_q<=0;valid_q[0]<=0;end
    else begin prep_valid_q<=valid_i;valid_q[0]<=prep_valid_q;end
  end
  for(genvar stage=0;stage<17;stage++)begin:g_divide
    wire [40:0] trial={16'd0,divisor_q[stage]}<<(16-stage);
    wire take=remainder_q[stage]>=trial;
    always_ff @(posedge clk_i)if(valid_q[stage])begin
      meta_q[stage+1]<=meta_q[stage];divisor_q[stage+1]<=divisor_q[stage];
      remainder_q[stage+1]<=take ? remainder_q[stage]-trial : remainder_q[stage];
      quotient_q[stage+1]<=quotient_q[stage] | (take ? (17'd1<<(16-stage)) : 17'd0);
    end
    always_ff @(posedge clk_i or negedge reset_n)
      if(!reset_n)valid_q[stage+1]<=0;
      else valid_q[stage+1]<=valid_q[stage];
  end
  wire [41:0] twice_remainder={remainder_q[17],1'b0};
  wire increment=twice_remainder>{17'd0,divisor_q[17]} ||
      (twice_remainder=={17'd0,divisor_q[17]} && quotient_q[17][0]);
  wire [17:0] rounded={1'b0,quotient_q[17]}+18'(increment);
  wire signed [33:0] magnitude=meta_q[17].force_zero ? 34'sd0 :
      meta_q[17].force_sat ? 34'sd1048576 : $signed({16'd0,rounded});
  always_ff @(posedge clk_i)if(valid_q[17])begin
    value_o<=(meta_q[17].sign ? -magnitude : magnitude)+
        {{2{meta_q[17].zero_point[31]}},meta_q[17].zero_point};
    exceptional_o<=meta_q[17].exceptional;tag_o<=meta_q[17].tag;
  end
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)valid_o<=0;else valid_o<=valid_q[17];
endmodule
