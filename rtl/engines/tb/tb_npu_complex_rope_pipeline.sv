`timescale 1ns/1ps

module tb_npu_complex_rope_pipeline;
  logic clk, reset_n, clear, s_valid, s_ready, m_valid, m_ready;
  logic signed [15:0] x0, x1, cos_value, sin_value, y0, y1;
  logic [19:0] dst0_addr, dst1_addr, rsp_dst0_addr, rsp_dst1_addr;
  integer output_count;
  logic [1:0] saturated;

  always #5 clk = ~clk;

  npu_complex_rope_pipeline dut (
    .clk_i(clk), .reset_n(reset_n), .clear_i(clear),
    .s_valid_i(s_valid), .s_ready_o(s_ready),
    .s_x0_i(x0), .s_x1_i(x1),
    .s_cos_i(cos_value), .s_sin_i(sin_value),
    .s_dst0_addr_i(dst0_addr), .s_dst1_addr_i(dst1_addr),
    .m_valid_o(m_valid), .m_ready_i(m_ready),
    .m_y0_o(y0), .m_y1_o(y1), .m_saturated_o(saturated),
    .m_dst0_addr_o(rsp_dst0_addr), .m_dst1_addr_o(rsp_dst1_addr)
  );

  always @(posedge clk) begin
    if (m_valid && m_ready) begin
      if (saturated != 0 || y0 !== 16'(output_count * 1000 + 1000) ||
          y1 !== -16'(output_count * 500 + 500) ||
          rsp_dst0_addr !== 20'(20'h100 + 2 * output_count) ||
          rsp_dst1_addr !== 20'(20'h200 + 2 * output_count))
        $fatal(1, "RoPE pipeline output %0d mismatch", output_count);
      output_count <= output_count + 1;
    end
  end

  initial begin
    logic signed [15:0] held_y0, held_y1;
    logic [19:0] held_addr0, held_addr1;
    clk = 1'b0;
    reset_n = 1'b0;
    clear = 1'b0;
    s_valid = 1'b0;
    m_ready = 1'b1;
    x0 = '0;
    x1 = '0;
    cos_value = 16'h7fff;
    sin_value = 16'd0;
    dst0_addr = '0;
    dst1_addr = '0;
    output_count = 0;
    repeat (3) @(posedge clk);
    reset_n = 1'b1;

    // An unstalled pipeline must accept one pair every cycle.
    for (int index = 0; index < 8; index++) begin
      @(negedge clk);
      if (!s_ready)
        $fatal(1, "RoPE pipeline inserted an input bubble at %0d", index);
      s_valid = 1'b1;
      x0 = 16'(index * 1000 + 1000);
      x1 = -16'(index * 500 + 500);
      dst0_addr = 20'(20'h100 + 2 * index);
      dst1_addr = 20'(20'h200 + 2 * index);
    end
    @(negedge clk);
    s_valid = 1'b0;
    while (output_count != 8) @(posedge clk);

    // Fill all four elastic stages and verify backpressure and stable output.
    @(negedge clk);
    clear = 1'b1;
    output_count = 0;
    @(negedge clk);
    clear = 1'b0;
    m_ready = 1'b0;
    s_valid = 1'b1;
    x0 = 16'sd1000;
    x1 = -16'sd500;
    dst0_addr = 20'h100;
    dst1_addr = 20'h200;
    @(negedge clk);
    x0 = 16'sd2000;
    x1 = -16'sd1000;
    dst0_addr = 20'h102;
    dst1_addr = 20'h202;
    @(negedge clk);
    x0 = 16'sd3000;
    x1 = -16'sd1500;
    dst0_addr = 20'h104;
    dst1_addr = 20'h204;
    @(negedge clk);
    x0 = 16'sd4000;
    x1 = -16'sd2000;
    dst0_addr = 20'h106;
    dst1_addr = 20'h206;
    @(negedge clk);
    x0 = 16'sd5000;
    x1 = -16'sd2500;
    if (s_ready)
      $fatal(1, "RoPE pipeline failed to backpressure a full pipe");
    s_valid = 1'b0;
    held_y0 = y0;
    held_y1 = y1;
    held_addr0 = rsp_dst0_addr;
    held_addr1 = rsp_dst1_addr;
    repeat (3) begin
      @(posedge clk);
      if (!m_valid || y0 !== held_y0 || y1 !== held_y1 ||
          rsp_dst0_addr !== held_addr0 || rsp_dst1_addr !== held_addr1)
        $fatal(1, "RoPE pipeline changed a blocked result");
    end
    m_ready = 1'b1;
    while (output_count != 4) @(posedge clk);
    $display("tb_npu_complex_rope_pipeline PASS");
    $finish;
  end
endmodule
