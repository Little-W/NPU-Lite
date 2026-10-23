// 单 lane 的 IEEE 浮点到有符号定点转换：解码、移位、RNE、饱和四级。
// HALF_ONLY lane 只实现 binary16→INT16；其余 lane 复用 binary16/binary32 通路。
module npu_complex_float_to_fixed_lane #(
  parameter bit HALF_ONLY = 1'b0,
  localparam int SIG_W = HALF_ONLY ? 11 : 24,
  localparam int MAG_W = HALF_ONLY ? 27 : 33
)(
  input logic clk_i, reset_n, clear_i, valid_i,
  input logic fp16_i,
  input logic [4:0] fraction_bits_i,
  input logic [31:0] data_i,
  input logic [15:0] half_data_i,
  output logic [31:0] data_o
);
  logic [2:0] valid_q;
  logic half_q, sign_q, half_sign_q, round_half_q, round_sign_q;
  logic pack_half_q, pack_sign_q;
  logic [1:0] special_q, half_special_q, round_special_q, pack_special_q;
  logic [SIG_W-1:0] significand_q;
  logic [10:0] half_significand_q;
  logic signed [9:0] shift_q,half_shift_q;
  logic [MAG_W-1:0] magnitude_q;
  logic overflow_q, increment_q;
  logic [MAG_W:0] rounded_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) valid_q <= '0;
    else if(clear_i) valid_q <= '0;
    else valid_q <= {valid_q[1:0],valid_i};
  end

  // valid 保护载荷，数据寄存器无需复位；不同拍允许交替使用两种精度。
  always_ff @(posedge clk_i) begin
    if(valid_i && !clear_i) begin
      half_q <= HALF_ONLY || fp16_i;
      // 两种格式分别解码后登记，再在对齐级选择；fp16 不再从模块输入
      // 高扇出地控制尾数/指数/特殊值的全部首级数据多路器。
      half_sign_q <= half_data_i[15];
      half_significand_q <= {half_data_i[14:10]!=0,half_data_i[9:0]};
      half_shift_q <= (half_data_i[14:10]==0 ? -10'sd14 :
                    $signed({5'd0,half_data_i[14:10]})-10'sd15) -
                    10'sd10 + $signed({5'd0,fraction_bits_i});
      half_special_q <= half_data_i[14:10]==31 ? (half_data_i[9:0]==0 ? 2'd2 : 2'd1) :
                     half_data_i[14:0]==0 ? 2'd1 : 2'd0;
      if(!HALF_ONLY) begin
        sign_q <= data_i[31];
        significand_q <= SIG_W'({data_i[30:23]!=0,data_i[22:0]});
        shift_q <= (data_i[30:23]==0 ? -10'sd126 :
                    $signed({2'd0,data_i[30:23]})-10'sd127) -
                    10'sd23 + $signed({5'd0,fraction_bits_i});
        special_q <= data_i[30:23]==255 ? (data_i[22:0]==0 ? 2'd2 : 2'd1) :
                     data_i[30:0]==0 ? 2'd1 : 2'd0;
      end
    end
    if(valid_q[0]) begin : align
      logic [SIG_W:0] quotient_guard;
      logic [SIG_W-1:0] sticky_mask;
      logic [SIG_W-1:0] significand;
      logic signed [9:0] shift;
      logic [1:0] special;
      logic [4:0] distance;
      significand=(HALF_ONLY || half_q) ? SIG_W'(half_significand_q) : significand_q;
      shift=(HALF_ONLY || half_q) ? half_shift_q : shift_q;
      special=(HALF_ONLY || half_q) ? half_special_q : special_q;
      quotient_guard='0; sticky_mask='0; distance='0;
      round_half_q<=half_q; round_sign_q<=(HALF_ONLY || half_q) ? half_sign_q : sign_q;
      round_special_q<=special;
      magnitude_q<='0; overflow_q<=0; increment_q<=0;
      if(special==0) begin
        if(!shift[9]) begin
          // FP16 次正规数可在较大的 fraction_bits 下得到小整数，不能按
          // 正规数的隐含 leading-one 提前饱和。最大允许左移保留精确乘积。
          if(shift > (half_q ? 10'sd16 : 10'sd8)) overflow_q<=1;
          else magnitude_q<=MAG_W'(significand)<<shift[4:0];
        end else if(shift >= -(half_q ? 10'sd11 : 10'sd24)) begin
          // 先比较完整指数再缩窄移位量，防止 -149 等指数截断后变成 21。
          distance=5'(-shift);
          quotient_guard={significand,1'b0}>>distance;
          sticky_mask=~({SIG_W{1'b1}}<<(distance-1'b1));
          magnitude_q<=MAG_W'(quotient_guard[SIG_W:1]);
          increment_q<=quotient_guard[0] &&
              ((|(significand&sticky_mask)) || quotient_guard[1]);
        end
      end
    end
    if(valid_q[1]) begin
      pack_half_q<=round_half_q; pack_sign_q<=round_sign_q;
      pack_special_q<=round_special_q;
      rounded_q<={overflow_q,magnitude_q}+{{MAG_W{1'b0}},increment_q};
    end
    if(valid_q[2]) begin
      if(pack_special_q==1) data_o<=0; // NaN 和正负零均产生整数零。
      else if(pack_special_q==2 ||
              (pack_half_q ? (|rounded_q[MAG_W:15]) :
               (|((MAG_W+1)'(rounded_q)>>31))))
        data_o<=pack_half_q ? (pack_sign_q ? 32'h00008000 : 32'h00007fff) :
                             (pack_sign_q ? 32'h80000000 : 32'h7fffffff);
      else data_o<=pack_sign_q ? (~32'(rounded_q))+1'b1 : 32'(rounded_q);
    end
  end
endmodule
