// 三级 ties-to-even (RNE) 规格化模块，用于 signed95 GROUP_REQUANT 精确乘积。
// Stage 1 执行低 4-bit 右移并捕获 guard/sticky；Stage 2 按 16-bit 边界选择 16-bit 商与高位非零标志；
// Stage 3 完成单次 RNE 舍入与 INT16 饱和输出。
module npu_matrix_group_requant_final_rne #(
  parameter bit PIPELINED = 1'b0
) (
  input  wire               clk_i,          // 时钟
  input  wire               reset_n,        // 低有效异步复位
  input  wire               start_i,        // 输入有效脉冲
  input  wire signed [94:0] raw_i,          // 有符号 95-bit 原始乘积
  input  wire [7:0]         output_shift_i, // 输出右移量
  output wire               ready_o,        // 可接收新输入
  output wire               result_valid_o, // 结果有效
  output wire signed [15:0] code_o,         // INT16 量化输出码
  output wire               saturated_o,    // 饱和标志
  output wire               overflow_o      // 溢出标志（恒为 0）
);
  logic sign_q;
  logic [3:0] high_shift_q;
  logic [94:0] stage1_q;
  logic [15:0] quotient_q;
  logic low_guard_q, low_sticky_q, guard_q, sticky_q, upper_nonzero_q;
  logic result_valid_q;
  logic signed [15:0] code_q;
  logic saturated_q;

  logic [94:0] start_magnitude, start_stage1;
  logic start_guard, start_sticky;
  logic [15:0] stage2_quotient;
  logic stage2_guard, stage2_sticky, stage2_upper_nonzero;
  logic [5:0] stage1_chunk_nonzero;
  logic [3:0] stage1_low_prefix;
  logic [4:1] stage1_high_suffix;
  logic round_up;
  logic [16:0] rounded_magnitude;

  logic stage1_en, stage2_en, stage3_en;
  logic result_sign;

  assign result_valid_o = result_valid_q;
  assign code_o         = code_q;
  assign saturated_o    = saturated_q;
  assign overflow_o     = 1'b0;

  assign start_magnitude = raw_i[94] ? (~raw_i + 95'd1) : raw_i;
  assign start_stage1    = start_magnitude >> output_shift_i[3:0];

  // 并行归约树计算 16-bit 分块非零前缀/后缀，避免打包向量自引用导致 UNOPTFLAT 告警。
  assign stage1_chunk_nonzero[0] = |stage1_q[15:0];
  assign stage1_chunk_nonzero[1] = |stage1_q[31:16];
  assign stage1_chunk_nonzero[2] = |stage1_q[47:32];
  assign stage1_chunk_nonzero[3] = |stage1_q[63:48];
  assign stage1_chunk_nonzero[4] = |stage1_q[79:64];
  assign stage1_chunk_nonzero[5] = |stage1_q[94:80];

  assign stage1_low_prefix[0] = stage1_chunk_nonzero[0];
  assign stage1_low_prefix[1] = |stage1_chunk_nonzero[1:0];
  assign stage1_low_prefix[2] = |stage1_chunk_nonzero[2:0];
  assign stage1_low_prefix[3] = |stage1_chunk_nonzero[3:0];

  assign stage1_high_suffix[4] = |stage1_chunk_nonzero[5:4];
  assign stage1_high_suffix[3] = |stage1_chunk_nonzero[5:3];
  assign stage1_high_suffix[2] = |stage1_chunk_nonzero[5:2];
  assign stage1_high_suffix[1] = |stage1_chunk_nonzero[5:1];

  always_comb begin
    start_guard  = 1'b0;
    start_sticky = 1'b0;
    case (output_shift_i[3:0])
      4'd1:  start_guard = start_magnitude[0];
      4'd2:  begin start_guard = start_magnitude[1];  start_sticky = |start_magnitude[0:0];  end
      4'd3:  begin start_guard = start_magnitude[2];  start_sticky = |start_magnitude[1:0];  end
      4'd4:  begin start_guard = start_magnitude[3];  start_sticky = |start_magnitude[2:0];  end
      4'd5:  begin start_guard = start_magnitude[4];  start_sticky = |start_magnitude[3:0];  end
      4'd6:  begin start_guard = start_magnitude[5];  start_sticky = |start_magnitude[4:0];  end
      4'd7:  begin start_guard = start_magnitude[6];  start_sticky = |start_magnitude[5:0];  end
      4'd8:  begin start_guard = start_magnitude[7];  start_sticky = |start_magnitude[6:0];  end
      4'd9:  begin start_guard = start_magnitude[8];  start_sticky = |start_magnitude[7:0];  end
      4'd10: begin start_guard = start_magnitude[9];  start_sticky = |start_magnitude[8:0];  end
      4'd11: begin start_guard = start_magnitude[10]; start_sticky = |start_magnitude[9:0];  end
      4'd12: begin start_guard = start_magnitude[11]; start_sticky = |start_magnitude[10:0]; end
      4'd13: begin start_guard = start_magnitude[12]; start_sticky = |start_magnitude[11:0]; end
      4'd14: begin start_guard = start_magnitude[13]; start_sticky = |start_magnitude[12:0]; end
      4'd15: begin start_guard = start_magnitude[14]; start_sticky = |start_magnitude[13:0]; end
      default: begin start_guard = 1'b0; start_sticky = 1'b0; end
    endcase
  end

  always_comb begin
    stage2_quotient      = 16'd0;
    stage2_guard         = 1'b0;
    stage2_sticky        = 1'b0;
    stage2_upper_nonzero = 1'b0;
    case (high_shift_q)
      4'd0: begin
        stage2_quotient      = stage1_q[15:0];
        stage2_guard         = low_guard_q;
        stage2_sticky        = low_sticky_q;
        stage2_upper_nonzero = stage1_high_suffix[1];
      end
      4'd1: begin
        stage2_quotient      = stage1_q[31:16];
        stage2_guard         = stage1_q[15];
        stage2_sticky        = (|stage1_q[14:0]) | low_guard_q | low_sticky_q;
        stage2_upper_nonzero = stage1_high_suffix[2];
      end
      4'd2: begin
        stage2_quotient      = stage1_q[47:32];
        stage2_guard         = stage1_q[31];
        stage2_sticky        = stage1_low_prefix[0] | (|stage1_q[30:16]) | low_guard_q | low_sticky_q;
        stage2_upper_nonzero = stage1_high_suffix[3];
      end
      4'd3: begin
        stage2_quotient      = stage1_q[63:48];
        stage2_guard         = stage1_q[47];
        stage2_sticky        = stage1_low_prefix[1] | (|stage1_q[46:32]) | low_guard_q | low_sticky_q;
        stage2_upper_nonzero = stage1_high_suffix[4];
      end
      4'd4: begin
        stage2_quotient      = stage1_q[79:64];
        stage2_guard         = stage1_q[63];
        stage2_sticky        = stage1_low_prefix[2] | (|stage1_q[62:48]) | low_guard_q | low_sticky_q;
        stage2_upper_nonzero = stage1_chunk_nonzero[5];
      end
      4'd5: begin
        stage2_quotient      = {1'b0, stage1_q[94:80]};
        stage2_guard         = stage1_q[79];
        stage2_sticky        = stage1_low_prefix[3] | (|stage1_q[78:64]) | low_guard_q | low_sticky_q;
      end
      default: begin
        // 右移量 >= 96 时 signed95 绝对值严格小于 0.5，结果恒为 0。
      end
    endcase
  end

  assign round_up          = guard_q && (sticky_q || quotient_q[0]);
  assign rounded_magnitude = {1'b0, quotient_q} + {16'd0, round_up};
  // 正数 > 32767 等价于 bit15=1；负数 > 32768 等价于 bit15=1 且低 15 位非零。
  wire result_saturated = upper_nonzero_q || rounded_magnitude[16] ||
    (rounded_magnitude[15] && (!result_sign || (|rounded_magnitude[14:0])));

  // 按模式隔离级间控制寄存器，避免未驱动信号；数据通路寄存器统一共享。
  generate
    if (PIPELINED) begin : g_stream_ctrl
      logic valid1_q, valid2_q, round_sign_q;
      assign ready_o     = 1'b1;
      assign stage1_en   = start_i;
      assign stage2_en   = valid1_q;
      assign stage3_en   = valid2_q;
      assign result_sign = round_sign_q;

      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n) begin
          valid1_q       <= 1'b0;
          valid2_q       <= 1'b0;
          result_valid_q <= 1'b0;
          round_sign_q   <= 1'b0;
        end else begin
          valid1_q       <= start_i;
          valid2_q       <= valid1_q;
          result_valid_q <= valid2_q;
          if (valid1_q)
            round_sign_q <= sign_q;
        end
      end
    end else begin : g_single_ctrl
      logic [1:0] stage_q;
      assign ready_o     = (stage_q == 2'd0) && !result_valid_q;
      assign stage1_en   = start_i && ready_o;
      assign stage2_en   = (stage_q == 2'd1);
      assign stage3_en   = (stage_q == 2'd2);
      assign result_sign = sign_q;

      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n) begin
          stage_q        <= 2'd0;
          result_valid_q <= 1'b0;
        end else begin
          if (result_valid_q)
            result_valid_q <= 1'b0;
          if (stage1_en)
            stage_q <= 2'd1;
          else if (stage2_en)
            stage_q <= 2'd2;
          else if (stage3_en) begin
            result_valid_q <= 1'b1;
            stage_q        <= 2'd0;
          end
        end
      end
    end
  endgenerate

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      sign_q          <= 1'b0;
      high_shift_q    <= 4'd0;
      stage1_q        <= 95'd0;
      quotient_q      <= 16'd0;
      low_guard_q     <= 1'b0;
      low_sticky_q    <= 1'b0;
      upper_nonzero_q <= 1'b0;
      guard_q         <= 1'b0;
      sticky_q        <= 1'b0;
      code_q          <= 16'sd0;
      saturated_q     <= 1'b0;
    end else begin
      if (stage1_en) begin
        sign_q       <= raw_i[94];
        high_shift_q <= output_shift_i[7:4];
        stage1_q     <= start_stage1;
        low_guard_q  <= start_guard;
        low_sticky_q <= start_sticky;
      end
      if (stage2_en) begin
        quotient_q      <= stage2_quotient;
        guard_q         <= stage2_guard;
        sticky_q        <= stage2_sticky;
        upper_nonzero_q <= stage2_upper_nonzero;
      end
      saturated_q <= 1'b0;
      if (stage3_en) begin
        saturated_q <= result_saturated;
        if (result_saturated)
          code_q <= result_sign ? -16'sd32768 : 16'sd32767;
        else if (result_sign)
          code_q <= -$signed(rounded_magnitude[15:0]);
        else
          code_q <= $signed(rounded_magnitude[15:0]);
      end
    end
  end
endmodule
