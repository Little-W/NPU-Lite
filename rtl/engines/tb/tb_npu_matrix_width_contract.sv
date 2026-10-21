`timescale 1ns/1ps
module tb_npu_matrix_width_contract;
  import npu_engine_pkg::*;

  npu_matrix_cell_operand4_t leaf_a;
  npu_matrix_cell_operand8_t leaf_b;
  npu_matrix_cell_product_t leaf_product;
  logic leaf_a_signed, leaf_b_signed;
  logic [1:0] dtype;
  logic w4a8, w6a8;
  npu_matrix_pe_operand_t operand_a;
  npu_matrix_pe_weight_operand_t operand_b;
  integer signed reference_a, reference_b, reference_product;
  longint signed reference_dot, observed_dot;
  integer checks, pair_checks, padding_checks;
  integer signed pair_a, pair_b;
  longint signed expected_pair;

  npu_matrix_base_mul4x8 leaf (
    .a_i(leaf_a), .b_i(leaf_b),
    .a_signed_i(leaf_a_signed), .b_signed_i(leaf_b_signed),
    .product_o(leaf_product)
  );

  npu_matrix_outer_pe dut (
    .clk_i(1'b0), .reset_n(1'b0),
    .accum_clear_i(1'b0), .accum_load_i(1'b0),
    .accum_control_context_i(1'b0), .accum_read_context_i(1'b0),
    .accum_read_alt_context_i(1'b0), .accum_read_third_context_i(1'b0),
    .accum_read_fourth_context_i(1'b0), .accum_load_value_i(48'sd0),
    .output_shift_i(1'b0), .output_shift_value_i(48'sd0),
    .step_first_i(1'b0), .step_valid_i(1'b0), .dtype_i(dtype), .w4a8_i(w4a8), .w6a8_i(w6a8),
    .operand_a_i(operand_a), .operand_b_i(operand_b),
    .accum_o(), .accum_alt_o(), .accum_third_o(), .accum_fourth_o(),
    .pipeline_pending_o()
  );

  task automatic check_composition;
    begin
      #1;
      reference_dot = 0;
      if (dtype == NPU_DTYPE_INT16) begin
        reference_a = int'($signed(operand_a[15:0]));
        reference_b = int'($signed(operand_b[15:0]));
        reference_dot = longint'(reference_a) * longint'(reference_b);
      end else begin
        for (integer lane = 0; lane < (w4a8 ? 8 : 4); lane++) begin
          reference_a = int'($signed(operand_a[lane*8 +: 8]));
          if (w4a8)
            reference_b = int'($signed(operand_b[lane*4 +: 4]));
          else if (w6a8)
            reference_b = int'($signed(operand_b[lane*8 +: 6]));
          else
            reference_b = int'($signed(operand_b[lane*8 +: 8]));
          reference_dot += longint'(reference_a) * longint'(reference_b);
        end
      end
      // 对照真实 PE 的组合归约边界；golden 直接做完整有符号乘法，
      // 不复制 DUT 的 nibble 分解、部分积位权和符号扩展算法。
      observed_dot = $signed(dut.contribution_comb);
      if (observed_dot !== reference_dot)
        $fatal(1, "mode=%0d w4=%0d w6=%0d a=%h b=%h got=%0d expected=%0d",
               dtype, w4a8, w6a8, operand_a, operand_b, observed_dot, reference_dot);
      checks++;
      // 每对部分积也必须匹配完整乘法的数学值，防止最终 dot 中
      // 两处错误偶然抵消；不复用 DUT 的 nibble 分解算法。
      for (integer group_index = 0; group_index < 4; group_index++) begin
        expected_pair = 0;
        if (dtype == NPU_DTYPE_INT16) begin
          pair_a = group_index < 2 ? int'(operand_a[7:0])
                                 : int'($signed(operand_a[15:8]));
          pair_b = group_index % 2 == 0 ? int'(operand_b[7:0])
                                       : int'($signed(operand_b[15:8]));
          expected_pair = longint'(pair_a) * longint'(pair_b);
        end else if (w4a8) begin
          for (integer term_index = 0; term_index < 2; term_index++) begin
            pair_a = int'($signed(operand_a[(group_index*2+term_index)*8 +: 8]));
            pair_b = int'($signed(operand_b[(group_index*2+term_index)*4 +: 4]));
            expected_pair += longint'(pair_a) * longint'(pair_b);
          end
        end else begin
          pair_a = int'($signed(operand_a[group_index*8 +: 8]));
          pair_b = w6a8 ? int'($signed(operand_b[group_index*8 +: 6]))
                        : int'($signed(operand_b[group_index*8 +: 8]));
          expected_pair = longint'(pair_a) * longint'(pair_b);
        end
        if (longint'($signed(dut.group_sum_comb[group_index])) !== expected_pair)
          $fatal(1, "mode=%0d pair=%0d expected=%0d got=%0d",
            dtype, group_index, expected_pair, $signed(dut.group_sum_comb[group_index]));
        pair_checks++;
      end
    end
  endtask

  // 高精度模式复用原端口，但只消费其中的有效元素；改变填充位不得
  // 改变任何叶输入、符号解释、pair partial 或最终 contribution。
  // 此检查用两次实际 DUT 求值，不复制其部分积拼接算法。
  task automatic check_unused_payload;
    npu_matrix_pe_operand_t saved_a;
    npu_matrix_pe_weight_operand_t saved_b;
    npu_matrix_cell_operand4_t saved_leaf_a [0:7];
    npu_matrix_cell_operand8_t saved_leaf_b [0:7];
    logic saved_a_signed [0:7], saved_b_signed [0:7];
    npu_matrix_pair_partial_t saved_pair [0:3];
    npu_matrix_accum_add_word_t saved_contribution;
    begin
      #1;
      saved_a = operand_a;
      saved_b = operand_b;
      saved_contribution = dut.contribution_comb;
      for (integer cell_index = 0; cell_index < 8; cell_index++) begin
        saved_leaf_a[cell_index] = dut.mul_a[cell_index];
        saved_leaf_b[cell_index] = dut.mul_b[cell_index];
        saved_a_signed[cell_index] = dut.mul_a_signed[cell_index];
        saved_b_signed[cell_index] = dut.mul_b_signed[cell_index];
      end
      for (integer pair_index = 0; pair_index < 4; pair_index++)
        saved_pair[pair_index] = dut.group_sum_comb[pair_index];

      if (dtype == NPU_DTYPE_INT16) begin
        operand_a[63:16] = ~operand_a[63:16];
        operand_b[31:16] = ~operand_b[31:16];
      end else begin
        operand_a[63:32] = ~operand_a[63:32];
        if (w6a8)
          for (integer byte_index = 0; byte_index < 4; byte_index++)
            operand_b[byte_index*8+6 +: 2] =
              ~operand_b[byte_index*8+6 +: 2];
      end
      #1;
      if (dut.contribution_comb !== saved_contribution)
        $fatal(1, "Unused input bits changed Matrix contribution");
      for (integer cell_index = 0; cell_index < 8; cell_index++) begin
        if (dut.mul_a[cell_index] !== saved_leaf_a[cell_index] ||
            dut.mul_b[cell_index] !== saved_leaf_b[cell_index] ||
            dut.mul_a_signed[cell_index] !== saved_a_signed[cell_index] ||
            dut.mul_b_signed[cell_index] !== saved_b_signed[cell_index])
          $fatal(1, "Unused input bits changed shared leaf %0d", cell_index);
      end
      for (integer pair_index = 0; pair_index < 4; pair_index++)
        if (dut.group_sum_comb[pair_index] !== saved_pair[pair_index])
          $fatal(1, "Unused input bits changed pair partial %0d", pair_index);
      padding_checks++;
      operand_a = saved_a;
      operand_b = saved_b;
    end
  endtask

  initial begin
    checks = 0;
    pair_checks = 0;
    padding_checks = 0;
    dtype = NPU_DTYPE_INT8;
    w4a8 = 0;
    w6a8 = 0;
    operand_a = 0;
    operand_b = 0;
    leaf_a = 0;
    leaf_b = 0;
    leaf_a_signed = 0;
    leaf_b_signed = 0;
    // 模式复用同一个端口；输入、原始产品、合并部分和各自固定容量，
    // 不要求不同算术阶段的容量互相相等。
    if ($bits(dut.operand_a_i) != 64 || $bits(dut.operand_b_i) != 32 ||
        $bits(dut.operand_a_i) + $bits(dut.operand_b_i) !=
          NPU_MATRIX_PE_CELL_COUNT * ($bits(leaf.a_i) + $bits(leaf.b_i)) ||
        $bits(npu_matrix_operand_step_t) != 103 ||
        $bits(leaf.a_i) + $bits(leaf.b_i) != 12 ||
        $bits(dut.mul_a) + $bits(dut.mul_b) != 96 ||
        $bits(leaf.product_o) * NPU_MATRIX_PE_CELL_COUNT != 96 ||
        $bits(dut.product_comb) != 96 || $bits(dut.product_q) != 96 ||
        $bits(dut.group_pair01_q) != 68 ||
        $bits(dut.contribution_comb) != 64 ||
        $bits(npu_matrix_accum_add_word_t) != 64 ||
        $bits(dut.accum_o) != 48 || $bits(dut.accum_alt_o) != 48 ||
        $bits(dut.accum_third_o) != 48 || $bits(dut.accum_fourth_o) != 48 ||
        $bits(npu_matrix_root_operands_t) != 1024 ||
        $bits(npu_matrix_logical_accums_t) != 768)
      $fatal(1, "Matrix fixed-width port contract changed");

    // 穷举四种 signed/unsigned 组合，尤其检查低切片的无符号高位。
    for (integer signs = 0; signs < 4; signs++) begin
      leaf_a_signed = signs[0];
      leaf_b_signed = signs[1];
      for (integer av = 0; av < 16; av++) begin
        for (integer bv = 0; bv < 256; bv++) begin
          leaf_a = 4'(av);
          leaf_b = 8'(bv);
          reference_a = leaf_a_signed && av >= 8 ? av - 16 : av;
          reference_b = leaf_b_signed && bv >= 128 ? bv - 256 : bv;
          reference_product = reference_a * reference_b;
          #1;
          if (leaf_product !== reference_product[11:0])
            $fatal(1, "leaf signs=%0d a=%0d b=%0d got=%h expected=%h",
                   signs, av, bv, leaf_product, reference_product[11:0]);
          checks++;
        end
      end
    end

    for (integer mode = 0; mode < 4; mode++) begin
      dtype = mode == 3 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;
      w4a8 = mode == 0;
      w6a8 = mode == 2;
      operand_a = 64'h8080_8080_8080_8000;
      operand_b = 32'hffff_8000;
      check_composition();
      operand_a = 64'hffff_ffff_ffff_ffff;
      operand_b = 32'hffff_ffff;
      check_composition();
      operand_a = 64'h8000_8000_8000_8000;
      operand_b = operand_a[31:0];
      check_composition();
      operand_a = 64'h7fff_7fff_7fff_7fff;
      operand_b = operand_a[31:0];
      check_composition();
      for (integer trial = 0; trial < 10000; trial++) begin
        operand_a = {$urandom, $urandom};
        operand_b = $urandom;
        check_composition();
        if (!w4a8) check_unused_payload();
      end
    end
    $display("TB_NPU_MATRIX_WIDTH_CONTRACT_PASS checks=%0d pair_checks=%0d padding_checks=%0d",
             checks, pair_checks, padding_checks);
    $finish;
  end
endmodule
