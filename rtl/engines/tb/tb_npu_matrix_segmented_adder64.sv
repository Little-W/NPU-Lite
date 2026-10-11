module tb_npu_matrix_segmented_adder64;
  import npu_engine_pkg::*;

  logic [1:0] dtype;
  logic [63:0] operand_a;
  logic [63:0] operand_b;
  logic [63:0] sum;
  logic [63:0] expected;

  npu_matrix_segmented_adder64 dut (
    .dtype_i(dtype),
    .a_i(operand_a),
    .b_i(operand_b),
    .sum_o(sum)
  );

  task automatic check_sum;
    begin
      #1;
      case (dtype)
        NPU_DTYPE_INT8: begin
          expected[31:0]  = operand_a[31:0]  + operand_b[31:0];
          expected[63:32] = operand_a[63:32] + operand_b[63:32];
        end
        default: expected = operand_a + operand_b;
      endcase
      if (sum !== expected)
        $fatal(1, "dtype=%0d a=%h b=%h got=%h expected=%h",
               dtype, operand_a, operand_b, sum, expected);
    end
  endtask

  initial begin
    // INT4 指令已不属于 Matrix 合同；W4A8 仍使用 INT8 dtype。
    // 低精度隔离 32-bit lane 进位，高精度连接成同一 64-bit 加法通路。
    for (integer mode = 0; mode < 2; mode++) begin
      dtype = mode == 0 ? NPU_DTYPE_INT8 : NPU_DTYPE_INT16;
      operand_a = 64'hffff_ffff_ffff_ffff;
      operand_b = 64'h0001_0001_0001_0001;
      check_sum();
      operand_a = 64'h7fff_ffff_8000_0000;
      operand_b = 64'h0000_0001_8000_0000;
      check_sum();
      for (integer trial = 0; trial < 100000; trial++) begin
        operand_a = {$urandom, $urandom};
        operand_b = {$urandom, $urandom};
        check_sum();
      end
    end
    dtype = NPU_DTYPE_INT8;
    operand_a = 64'hffff_ffff_ffff_ffff;
    operand_b = 64'h0000_0001_0000_0001;
    check_sum();
    if (sum !== 64'h0000_0000_0000_0000)
      $fatal(1, "32-bit lane carries crossed their boundary: %h", sum);
    $display("TB_NPU_MATRIX_SEGMENTED_ADDER64_PASS");
    $finish;
  end
endmodule
