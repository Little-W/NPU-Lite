// 四路 binary16 精确转换为 2^-24 整数，流水归约到 53-bit 有符号和。
// 调用方保证每行/跨片不超过 4096 个元素，并在结果返回前不开始下一行。
module npu_fp16_wide_sum_datapath (
  input logic clk_i, reset_n, clear_i,
  input logic row_start_i,
  input logic signed [52:0] initial_sum_i,
  input logic [2:0] initial_special_i,
  input logic s_valid_i, s_last_i,
  input logic [63:0] s_data_i,
  input logic [3:0] s_keep_i,
  output logic m_valid_o,
  output logic signed [52:0] m_sum_o,
  output logic [2:0] m_special_o,
  output logic [31:0] m_fp32_o
);
  logic [2:0] valid_q, last_q;
  logic signed [40:0] values_q [0:3];
  logic signed [41:0] pairs_q [0:1];
  logic signed [42:0] block_q;
  // special[0]=NaN, [1]=+Inf, [2]=-Inf；保留到跨片 FINAL。
  logic [2:0] special_q [0:2], accumulated_special_q;
  logic signed [52:0] accumulated_q;
  wire signed [52:0] next_sum = accumulated_q + {{10{block_q[42]}},block_q};
  wire [2:0] next_special = accumulated_special_q | special_q[2];
  logic result_valid_q;
  logic [52:0] magnitude_q;
  logic sign_q;
  logic [2:0] result_special_q;
  // 首位检测与移位/guard/sticky 分拍，切断规格化末端的长组合链。
  logic leading_valid_q, shift_sign_q;
  logic [52:0] shift_magnitude_q;
  logic [5:0] shift_leading_q;
  logic [2:0] shift_special_q;
  logic normalize_valid_q, normalized_sign_q;
  logic [2:0] normalized_special_q;
  logic [7:0] exponent_q;
  logic [23:0] significand_q;
  logic guard_q, sticky_q, zero_q;

  // 输入有 10-bit 尾数，normal 的隐含位在 bit 10；指数 e 对应左移 e-1。
  function automatic logic signed [40:0] decode_finite(input logic [15:0] half);
    logic [39:0] magnitude;
    begin
      magnitude = half[14:10] == 0 ? {30'd0,half[9:0]} :
          ({29'd0,1'b1,half[9:0]} << (half[14:10]-5'd1));
      decode_finite = half[15] ? -$signed({1'b0,magnitude}) : $signed({1'b0,magnitude});
    end
  endfunction

  logic [52:0] normalized_magnitude;
  logic [5:0] leading_index;
  wire [7:0] right_shift=shift_leading_q>23 ? {2'd0,shift_leading_q}-8'd23 : 8'd0;
  logic [23:0] rounded_quotient;
  logic round_guard, round_sticky, unused_upper;
  always_comb begin
    // 二分查找首个有效位，避免 53 级优先选择链。
    normalized_magnitude=magnitude_q;
    leading_index=0;
    if (|normalized_magnitude[52:32]) begin normalized_magnitude=normalized_magnitude>>32; leading_index=32; end
    if (|normalized_magnitude[52:16]) begin normalized_magnitude=normalized_magnitude>>16; leading_index=leading_index+16; end
    if (|normalized_magnitude[52:8]) begin normalized_magnitude=normalized_magnitude>>8; leading_index=leading_index+8; end
    if (|normalized_magnitude[52:4]) begin normalized_magnitude=normalized_magnitude>>4; leading_index=leading_index+4; end
    if (|normalized_magnitude[52:2]) begin normalized_magnitude=normalized_magnitude>>2; leading_index=leading_index+2; end
    if (normalized_magnitude[1]) leading_index=leading_index+1;
  end
  npu_unsigned_round_shift #(.WIDTH(53),.KEPT_BITS(24)) u_final_round (
    .magnitude_i(shift_magnitude_q),.shift_i(right_shift),.quotient_o(rounded_quotient),
    .upper_nonzero_o(unused_upper),.guard_o(round_guard),.sticky_o(round_sticky)
  );
  wire [24:0] rounded_significand={1'b0,significand_q}+
      {24'd0,guard_q&&(sticky_q||significand_q[0])};

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      valid_q<=0; last_q<=0; accumulated_q<=0; accumulated_special_q<=0;
      result_valid_q<=0; leading_valid_q<=0; normalize_valid_q<=0; m_valid_o<=0;
      m_sum_o<=0; m_special_o<=0; m_fp32_o<=0;
    end else if (clear_i || row_start_i) begin
      valid_q<=0; last_q<=0; accumulated_q<=row_start_i ? initial_sum_i : 53'sd0;
      accumulated_special_q<=row_start_i ? initial_special_i : 3'd0;
      result_valid_q<=0; leading_valid_q<=0; normalize_valid_q<=0; m_valid_o<=0;
    end else begin
      valid_q<={valid_q[1:0],s_valid_i};
      last_q<={last_q[1:0],s_last_i};
      result_valid_q<=valid_q[2]&&last_q[2];
      leading_valid_q<=result_valid_q;
      normalize_valid_q<=leading_valid_q;
      m_valid_o<=normalize_valid_q;
      if (s_valid_i) begin
        logic [2:0] flags;
        flags=0;
        for (int lane=0;lane<4;lane++) begin
          values_q[lane]<=0;
          if(s_keep_i[lane]) begin
            if(s_data_i[lane*16+10+:5]==5'd31) begin
              if(|s_data_i[lane*16+:10]) flags[0]=1;
              else if(s_data_i[lane*16+15]) flags[2]=1;
              else flags[1]=1;
            end else values_q[lane]<=decode_finite(s_data_i[lane*16+:16]);
          end
        end
        special_q[0]<=flags;
      end
      if(valid_q[0]) begin
        pairs_q[0]<=$signed({values_q[0][40],values_q[0]})+$signed({values_q[1][40],values_q[1]});
        pairs_q[1]<=$signed({values_q[2][40],values_q[2]})+$signed({values_q[3][40],values_q[3]});
        special_q[1]<=special_q[0];
      end
      if(valid_q[1]) begin
        block_q<=$signed({pairs_q[0][41],pairs_q[0]})+$signed({pairs_q[1][41],pairs_q[1]});
        special_q[2]<=special_q[1];
      end
      if(valid_q[2]) begin
        accumulated_q<=next_sum;
        accumulated_special_q<=next_special;
        if(last_q[2]) begin
          m_sum_o<=next_sum; m_special_o<=next_special;
          magnitude_q<=next_sum[52] ? -$unsigned(next_sum) : $unsigned(next_sum);
          sign_q<=next_sum[52]; result_special_q<=next_special;
        end
      end
      if(result_valid_q) begin
        shift_sign_q<=sign_q;shift_special_q<=result_special_q;
        shift_magnitude_q<=magnitude_q;shift_leading_q<=leading_index;
      end
      if(leading_valid_q) begin
        normalized_sign_q<=shift_sign_q; normalized_special_q<=shift_special_q;
        zero_q<=shift_magnitude_q==0;
        exponent_q<={2'd0,shift_leading_q}+8'd103;
        significand_q<=shift_leading_q>23 ? rounded_quotient : 24'(shift_magnitude_q<<(6'd23-shift_leading_q));
        guard_q<=round_guard; sticky_q<=round_sticky;
      end
      if(normalize_valid_q) begin
        if(normalized_special_q[0] || (&normalized_special_q[2:1])) m_fp32_o<=32'h7fc0_0000;
        else if(normalized_special_q[1]) m_fp32_o<=32'h7f80_0000;
        else if(normalized_special_q[2]) m_fp32_o<=32'hff80_0000;
        else if(zero_q) m_fp32_o<=0;
        else if(rounded_significand[24]) m_fp32_o<={normalized_sign_q,exponent_q+8'd1,23'd0};
        else m_fp32_o<={normalized_sign_q,exponent_q,rounded_significand[22:0]};
      end
    end
  end
endmodule
