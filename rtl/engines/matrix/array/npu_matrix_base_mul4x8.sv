/* Combinational signed/unsigned 4x8 base multiplier shared by Matrix modes. */
module npu_matrix_base_mul4x8 #(
  parameter integer A_SIGN_MODE = -1,
  parameter integer B_SIGN_MODE = -1,
  parameter bit FPGA_DSP_ENABLE = 1'b0
) (
  input  npu_engine_pkg::npu_matrix_cell_operand4_t a_i,
  input  npu_engine_pkg::npu_matrix_cell_operand8_t b_i,
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic       a_signed_i,
  input  logic       b_signed_i,
  /* verilator lint_on UNUSEDSIGNAL */
  output npu_engine_pkg::npu_matrix_cell_product_t product_o
);

  // 独立符号控制需要多一位扩展；完整乘积仍为原始数据宽度之和。
  // 扩展后的乘法高位仅为符号扩展或恒零，不能增加公共产品载荷。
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

  generate
    if (FPGA_DSP_ENABLE) begin : g_fpga_dsp
      // Keep a normal multiply expression for ASIC synthesis.  On the
      // FPGA Matrix path, use the available DSP48s to trade
      // them for LUTs without changing the arithmetic or cycle boundary.
      (* use_dsp = "yes" *) logic signed
        [$bits(npu_engine_pkg::npu_matrix_cell_product_t)-1:0] dsp_product;
      assign dsp_product = a_extended * b_extended;
      assign full_product = dsp_product;
    end else begin : g_lut
      assign full_product = a_extended * b_extended;
    end
  endgenerate
  assign product_o = full_product;

endmodule
