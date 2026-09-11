module tb_npu_mixed_fma_pipeline;
  logic clk, reset_n, clear, s_valid, s_ready, fp16, a_i32;
  logic [63:0] a, b, c, result;
  logic [7:0] tag, result_tag;
  logic [4:0] fraction_bits;
  logic m_valid, m_ready;
  integer next_tag;

  npu_mixed_fma_pipeline #(.TAG_WIDTH(8)) dut (
    .clk_i(clk), .reset_n(reset_n), .clear_i(clear),
    .s_valid_i(s_valid), .s_ready_o(s_ready), .s_fp16_i(fp16),
    .s_a_i(a), .s_b_i(b), .s_c_i(c), .s_a_i32_i(a_i32),
    .s_a_fraction_bits_i(fraction_bits),
    .s_tag_i(tag), .m_valid_o(m_valid), .m_ready_i(m_ready),
    .m_result_o(result), .m_tag_o(result_tag)
  );

  always #5 clk = ~clk;
  task automatic check_fp32(
    input logic [31:0] av, bv, cv, expected
  );
    begin
      while (!s_ready) @(posedge clk);
      @(negedge clk);
      fp16 = 0; a_i32 = 0; a = {32'd0, av}; b = {32'd0, bv};
      c = {32'd0, cv};
      tag = 8'(next_tag); s_valid = 1;
      @(negedge clk); s_valid = 0;
      while (!m_valid) @(posedge clk);
      if (result_tag != 8'(next_tag) || result[31:0] !== expected ||
          result[63:32] !== 0)
        $fatal(1, "fp32 fma tag=%0d got=%h expected=%h",
               next_tag, result, expected);
      next_tag = next_tag + 1;
      @(posedge clk);
    end
  endtask

  task automatic check_fixed_a(
    input logic fp16_mode,
    input logic [63:0] av,
    input logic [4:0] frac,
    input logic [63:0] expected
  );
    begin
      while (!s_ready) @(posedge clk);
      @(negedge clk);
      fp16 = fp16_mode; a_i32 = 1; fraction_bits = frac; a = av;
      b = fp16_mode ? 64'h3c00_3c00_3c00_3c00 : 64'h0000_0000_3f80_0000;
      c = 0; tag = 8'(next_tag); s_valid = 1;
      @(negedge clk); s_valid = 0;
      while (!m_valid) @(posedge clk);
      if (result_tag != 8'(next_tag) || result !== expected)
        $fatal(1, "fixed-to-float tag=%0d got=%h expected=%h",
               next_tag, result, expected);
      next_tag = next_tag + 1;
      a_i32 = 0; fraction_bits = 0;
      @(posedge clk);
    end
  endtask

  task automatic check_fp16x4(
    input logic [63:0] av, bv, cv, expected
  );
    begin
      while (!s_ready) @(posedge clk);
      @(negedge clk);
      fp16 = 1; a_i32 = 0; a = av; b = bv; c = cv;
      tag = 8'(next_tag); s_valid = 1;
      @(negedge clk); s_valid = 0;
      while (!m_valid) @(posedge clk);
      if (result_tag != 8'(next_tag) || result !== expected)
        $fatal(1, "fp16x4 fma tag=%0d got=%h expected=%h",
               next_tag, result, expected);
      next_tag = next_tag + 1;
      @(posedge clk);
    end
  endtask

  initial begin
    clk = 0; reset_n = 0; clear = 0; s_valid = 0; m_ready = 1;
    fp16 = 0; a_i32 = 0; fraction_bits = 0;
    a = 0; b = 0; c = 0; tag = 0;
    next_tag = 0;
    repeat (4) @(posedge clk);
    reset_n = 1;
    check_fp32(32'h3f800000, 32'h40000000, 32'h40400000, 32'h40a00000);
    check_fp32(32'hbf800000, 32'h40000000, 32'h40400000, 32'h3f800000);
    check_fp32(32'h7f800000, 32'h00000000, 32'h3f800000, 32'h7fc00000);
    check_fp32(32'h7f800000, 32'h3f800000, 32'hff800000, 32'h7fc00000);
    check_fp32(32'h00000001, 32'h3f800000, 32'h00000000, 32'h00000001);
    check_fp32(32'h3f800001, 32'h3f7fffff, 32'hbf800000, 32'h337ffffe);
    check_fp32(32'h00800000, 32'h3f000000, 32'h00000000, 32'h00400000);
    check_fp32(32'h7f7fffff, 32'h40000000, 32'h00000000, 32'h7f800000);
    check_fp16x4(
      64'h3555_7bff_3c01_3c00,
      64'h3c00_4000_3bff_4000,
      64'h0001_0000_bc00_4200,
      64'h3555_7c00_0ffe_4500
    );
    check_fp16x4(
      64'h0001_0400_0001_bc00,
      64'h3c00_3800_3c00_4000,
      64'h0000_0000_0000_4200,
      64'h0001_0200_0001_3c00
    );
    check_fp16x4(
      64'h3c00_7c00_7c00_0000,
      64'h3c00_3c00_0000_3c00,
      64'hbc00_fc00_3c00_8000,
      64'h0000_7e00_7e00_0000
    );
    check_fixed_a(1'b0, 64'h0000_0000_0000_0028, 5'd4,
                  64'h0000_0000_4020_0000);
    check_fixed_a(1'b1, 64'hfff0_fff8_0018_0010, 5'd4,
                  64'hbc00_b800_3e00_3c00);
    $display("tb_npu_mixed_fma_pipeline PASS");
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "tb_npu_mixed_fma_pipeline timeout");
  end
endmodule
