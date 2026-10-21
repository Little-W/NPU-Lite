`timescale 1ns/1ps

// 用完整有符号乘法验证不同精度的私有累加格式到公共 48-bit 结果的转换，
// golden 不复制 DUT 的叶乘法、lane 拼接，独立计算 dot 与 modulo 2^48。
module npu_matrix_w4a8_lane_width_check #(
  parameter int CONTEXTS = 1,
  parameter bit PRODUCT_PIPE = 0,
  parameter bit W4_ONLY = 1
) (
  input logic clk_i,
  output logic done_o
);
  import npu_engine_pkg::*;
  localparam int CONTEXT_W = CONTEXTS <= 1 ? 1 : $clog2(CONTEXTS);
  logic reset_n = 0, clear = 0, load = 0, shift = 0, step = 0;
  logic [CONTEXT_W-1:0] control_context = '0, read_context = '0;
  npu_matrix_pe_operand_t a = '0;
  npu_matrix_pe_weight_operand_t b = '0;
  npu_matrix_accum_result_t seed = '0, shifted_seed = '0;
  wire signed [47:0] result, result_alt, result_third, result_fourth;
  wire [191:0] bank_results = {result_fourth, result_third, result_alt, result};
  wire pending;
  longint signed expected [0:CONTEXTS-1];
  longint signed dot;
  integer checks = 0;
  logic [1:0] dtype = NPU_DTYPE_INT8;
  logic w4 = 1, w6 = 0;

  npu_matrix_outer_pe #(
    .W4A8_ONLY(W4_ONLY), .PIPELINED_PRODUCT(PRODUCT_PIPE), .ACCUM_CONTEXTS(CONTEXTS)
  ) dut (
    .clk_i(clk_i), .reset_n(reset_n), .accum_clear_i(clear), .accum_load_i(load),
    .accum_control_context_i(control_context), .accum_read_context_i(read_context),
    .accum_read_alt_context_i(read_context), .accum_read_third_context_i(read_context),
    .accum_read_fourth_context_i(read_context), .accum_load_value_i(seed),
    .output_shift_i(shift), .output_shift_value_i(shifted_seed), .step_first_i(1'b0), .step_valid_i(step),
    .dtype_i(dtype), .w4a8_i(w4), .w6a8_i(w6),
    .operand_a_i(a), .operand_b_i(b), .accum_o(result), .accum_alt_o(result_alt),
    .accum_third_o(result_third), .accum_fourth_o(result_fourth),
    .pipeline_pending_o(pending)
  );

  task automatic check_context(input integer ctx);
    @(negedge clk_i); read_context = CONTEXT_W'(ctx);
    // 覆盖 BRAM 的同步读口和最后写入旁路；寄存器版也使用同一读出合同。
    repeat (3) @(negedge clk_i);
    if (CONTEXTS == 64 && PRODUCT_PIPE) begin
      // BRAM 配置的四个读出口分别固定对应四个 bank，地址选择各 bank 的 slot。
      for (integer bank = 0; bank < 4; bank++)
        if (bank_results[bank*48 +: 48] !== expected[bank*16 + ctx%16][47:0])
          $fatal(1, "W4A8 bank read bank=%0d slot=%0d expected=%0d got=%0d",
                 bank, ctx%16, expected[bank*16 + ctx%16],
                 $signed(bank_results[bank*48 +: 48]));
    end else if (result !== expected[ctx][47:0] ||
                 result_alt !== result || result_third !== result || result_fourth !== result)
      $fatal(1, "Matrix accumulator width contexts=%0d pipe=%0d ctx=%0d expected=%0d got=%0d",
             CONTEXTS, PRODUCT_PIPE, ctx, expected[ctx], result);
    if (pending) $fatal(1, "W4A8 product pipeline did not drain");
    checks++;
  endtask

  initial begin
    done_o = 0;
    if ($bits(dut.operand_a_i) + $bits(dut.operand_b_i) != 96 ||
        $bits(dut.accum_o) != 48 || $bits(dut.accum_load_value_i) != 48 ||
        $bits(dut.contribution_comb) !=
          ((W4_ONLY || (PRODUCT_PIPE && CONTEXTS == 64)) ? 48 : 64))
      $fatal(1, "W4A8 configuration changed the shared port capacity");
    repeat (3) @(negedge clk_i); reset_n = 1;
    @(negedge clk_i); clear = 1;
    @(negedge clk_i); clear = 0;
    for (integer ctx = 0; ctx < CONTEXTS; ctx++) begin
      @(negedge clk_i); control_context = CONTEXT_W'(ctx); load = 1;
      // W4A8-only 使用 INT32 seed；通用配置另覆盖完整 48-bit seed 的边界。
      case (ctx % 4)
        0: seed = 0;
        1: seed = -48'sd2147483648;
        2: seed = 48'sd2147483647;
        3: seed = -48'sd1234567;
      endcase
      if (!W4_ONLY) begin
        case (ctx % 4)
          1: seed = 48'sh800000000000;
          2: seed = 48'sh7fffffffffff;
          3: seed = -48'sh010000000001;
        endcase
      end
      expected[ctx] = $signed(seed);
    end
    @(negedge clk_i); load = 0;
    for (integer round_index = 0; round_index < 32; round_index++) begin
      dtype = !W4_ONLY && round_index % 4 == 3 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;
      w4 = W4_ONLY || round_index % 4 == 0;
      w6 = !W4_ONLY && round_index % 4 == 2;
      for (integer ctx = 0; ctx < CONTEXTS; ctx++) begin
        @(negedge clk_i); control_context = CONTEXT_W'(ctx);
        case (round_index)
          0: begin a = 64'h0101010101010101; b = 32'h11111111; end
          1: begin a = 64'h8080808080808080; b = 32'h88888888; end
          2: begin a = 64'h8080808080808080; b = 32'h77777777; end
          3: begin a = 64'hffffffffffffffff; b = 32'h11111111; end
          4: begin a = 64'h7f7f7f7f80808080; b = 32'h88888888; end
          default: begin a = {$urandom, $urandom}; b = $urandom; end
        endcase
        dot = 0;
        if (dtype == NPU_DTYPE_INT16)
          dot = longint'($signed(a[15:0])) * longint'($signed(b[15:0]));
        else if (w4)
          for (integer lane = 0; lane < 8; lane++)
            dot += longint'($signed(a[lane*8 +: 8])) *
                   longint'($signed(b[lane*4 +: 4]));
        else if (w6)
          for (integer lane = 0; lane < 4; lane++)
            dot += longint'($signed(a[lane*8 +: 8])) *
                   longint'($signed(b[lane*8 +: 6]));
        else
          for (integer lane = 0; lane < 4; lane++)
            dot += longint'($signed(a[lane*8 +: 8])) *
                   longint'($signed(b[lane*8 +: 8]));
        expected[ctx] = longint'($signed(48'(expected[ctx] + dot)));
        step = 1;
        @(negedge clk_i); step = 0;
        repeat (3) @(negedge clk_i);
        check_context(ctx);
      end
    end
    for (integer ctx = 0; ctx < CONTEXTS; ctx++) begin
      @(negedge clk_i); control_context = CONTEXT_W'(ctx); shift = 1;
      shifted_seed = 48'($signed(32'($urandom)));
      if (!W4_ONLY) shifted_seed = {16'($urandom), $urandom};
      expected[ctx] = $signed(shifted_seed);
    end
    @(negedge clk_i); shift = 0;
    for (integer ctx = 0; ctx < CONTEXTS; ctx++) check_context(ctx);
    @(negedge clk_i); clear = 1;
    @(negedge clk_i); clear = 0;
    for (integer ctx = 0; ctx < CONTEXTS; ctx++) expected[ctx] = 0;
    for (integer ctx = 0; ctx < CONTEXTS; ctx++) check_context(ctx);
    $display("W4A8_LANE_WIDTH_PASS contexts=%0d pipe=%0d w4_only=%0d checks=%0d",
             CONTEXTS, PRODUCT_PIPE, W4_ONLY, checks);
    done_o = 1;
  end
endmodule

module tb_npu_matrix_w4a8_lane_width;
  logic clk = 0;
  wire [11:0] done;
  always #5 clk = ~clk;
  for (genvar cfg = 0; cfg < 12; cfg++) begin : g_config
    localparam int CTX = (cfg%6)/2 == 0 ? 1 : (cfg%6)/2 == 1 ? 4 : 64;
    npu_matrix_w4a8_lane_width_check #(
      .CONTEXTS(CTX), .PRODUCT_PIPE(cfg % 2 != 0), .W4_ONLY(cfg < 6)
    ) check_width (.clk_i(clk), .done_o(done[cfg]));
  end
  initial begin
    wait (&done);
    $display("TB_NPU_MATRIX_W4A8_LANE_WIDTH_PASS configurations=12 checks=9384");
    $finish;
  end
  initial begin
    #1000000;
    $fatal(1, "W4A8 lane width test timeout");
  end
endmodule
