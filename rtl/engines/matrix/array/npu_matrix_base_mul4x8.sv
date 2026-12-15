// 共享组合 4x8 有符号/无符号基础乘法单元，供 Matrix 各精度模式复用。
module npu_matrix_base_mul4x8 #(
  parameter integer A_SIGN_MODE     = -1,
  parameter integer B_SIGN_MODE     = -1,
  parameter bit     FPGA_DSP_ENABLE = 1'b0
) (
  input  wire npu_engine_pkg::npu_matrix_cell_operand4_t a_i,        // 4-bit 乘数 A
  input  wire npu_engine_pkg::npu_matrix_cell_operand8_t b_i,        // 8-bit 乘数 B
  /* verilator lint_off UNUSEDSIGNAL */
  input  wire                                            a_signed_i, // A 有符号标志
  input  wire                                            b_signed_i, // B 有符号标志
  /* verilator lint_on UNUSEDSIGNAL */
  output wire npu_engine_pkg::npu_matrix_cell_product_t  product_o   // 12-bit 乘积输出
);
  // 保留 FPGA_DSP_ENABLE 参数以维持对外接口兼容；保持纯通用可综合乘法表达式。
  localparam bit UNUSED_FPGA_DSP_ENABLE = FPGA_DSP_ENABLE;

  // 独立符号控制需要多一位扩展；完整乘积仍为原始数据宽度之和。
  logic signed [$bits(npu_engine_pkg::npu_matrix_cell_operand4_t):0] a_extended;
  logic signed [$bits(npu_engine_pkg::npu_matrix_cell_operand8_t):0] b_extended;
  logic signed [$bits(npu_engine_pkg::npu_matrix_cell_product_t)-1:0] full_product;

  generate
    if (A_SIGN_MODE == 1) begin : g_a_signed
      assign a_extended = $signed({a_i[3], a_i});
    end else if (A_SIGN_MODE == 0) begin : g_a_unsigned
      assign a_extended = $signed({1'b0, a_i});
    end else begin : g_a_dynamic
      assign a_extended = $signed({a_signed_i && a_i[3], a_i});
    end

    if (B_SIGN_MODE == 1) begin : g_b_signed
      assign b_extended = $signed({b_i[7], b_i});
    end else if (B_SIGN_MODE == 0) begin : g_b_unsigned
      assign b_extended = $signed({1'b0, b_i});
    end else begin : g_b_dynamic
      assign b_extended = $signed({b_signed_i && b_i[7], b_i});
    end
  endgenerate

  assign full_product = a_extended * b_extended;
  assign product_o    = full_product;
endmodule
