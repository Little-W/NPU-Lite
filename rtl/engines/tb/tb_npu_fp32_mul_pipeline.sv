module tb_npu_fp32_mul_pipeline;
  import npu_engine_pkg::*;

  localparam int TESTS = 20000;
  logic clk, reset_n, clear;
  logic s_valid, s_ready, lhs_i32;
  logic [31:0] lhs, rhs, s_tag;
  logic m_valid, m_ready;
  logic [31:0] result, m_tag;
  logic [31:0] expected [0:TESTS-1];
  integer sent, received, cycle_count;

  function automatic logic [31:0] i32_to_fp32(input logic [31:0] value);
    logic sign;
    logic [31:0] magnitude, remainder, halfway;
    logic [23:0] mantissa;
    logic [24:0] rounded;
    integer msb_index, shift_amount, exponent;
    begin
      sign = value[31];
      magnitude = sign ? (~value + 1'b1) : value;
      if (magnitude == 0)
        return 32'd0;
      msb_index = 0;
      for (integer bit_index = 0; bit_index < 32; bit_index++) begin
        if (magnitude[bit_index])
          msb_index = bit_index;
      end
      exponent = 127 + msb_index;
      if (msb_index <= 23) begin
        mantissa = 24'(magnitude << (23 - msb_index));
        return {sign, 8'(exponent), mantissa[22:0]};
      end
      shift_amount = msb_index - 23;
      mantissa = 24'(magnitude >> shift_amount);
      remainder = magnitude & ((32'd1 << shift_amount) - 1'b1);
      halfway = 32'd1 << (shift_amount - 1);
      rounded = {1'b0, mantissa} +
          {24'd0, remainder > halfway ||
                   (remainder == halfway && mantissa[0])};
      if (rounded[24])
        return {sign, 8'(exponent + 1), rounded[23:1]};
      return {sign, 8'(exponent), rounded[22:0]};
    end
  endfunction

  npu_fp32_mul_pipeline #(.TAG_WIDTH(32)) dut (
    .clk_i(clk), .reset_n(reset_n), .clear_i(clear),
    .s_valid_i(s_valid), .s_ready_o(s_ready),
    .s_lhs_i(lhs), .s_rhs_i(rhs), .s_lhs_i32_i(lhs_i32),
    .s_tag_i(s_tag), .m_valid_o(m_valid), .m_ready_i(m_ready),
    .m_result_o(result), .m_tag_o(m_tag)
  );

  always #5 clk = ~clk;

  always_ff @(posedge clk) begin
    if (s_valid && s_ready) begin
      expected[sent] <= fp32_mul(lhs_i32 ? i32_to_fp32(lhs) : lhs, rhs);
      sent <= sent + 1;
    end
    if (m_valid && m_ready) begin
      if (m_tag != 32'(received))
        $fatal(1, "FP32 mul tag %0d expected %0d", m_tag, received);
      if (result !== expected[received])
        $fatal(1, "FP32 mul mismatch %08x expected %08x at %0d",
               result, expected[received], received);
      received <= received + 1;
    end
    cycle_count <= cycle_count + 1;
  end

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    clear = 1'b0;
    s_valid = 1'b0;
    m_ready = 1'b0;
    lhs_i32 = 1'b0;
    lhs = 32'd0;
    rhs = 32'd0;
    s_tag = 32'd0;
    sent = 0;
    received = 0;
    cycle_count = 0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    while (received < TESTS) begin
      @(negedge clk);
      m_ready = (cycle_count % 11) != 3 && (cycle_count % 11) != 7;
      if (sent < TESTS && (cycle_count % 7) != 2) begin
        s_valid = 1'b1;
        s_tag = 32'(sent);
        lhs_i32 = sent[0];
        case (sent)
          0: begin lhs_i32 = 0; lhs = 32'h7f80_0000; rhs = 0; end
          1: begin lhs_i32 = 0; lhs = 32'h7fc1_2345; rhs = 32'h3f80_0000; end
          2: begin lhs_i32 = 0; lhs = 32'h0000_0001; rhs = 32'h3f80_0000; end
          3: begin lhs_i32 = 1; lhs = 32'h8000_0000; rhs = 32'h3f00_0000; end
          4: begin lhs_i32 = 1; lhs = 32'h7fff_ffff; rhs = 32'hbf80_0000; end
          default: begin lhs = $urandom; rhs = $urandom; end
        endcase
      end else
        s_valid = 1'b0;
    end
    @(negedge clk);
    s_valid = 1'b0;
    m_ready = 1'b1;
    $display("tb_npu_fp32_mul_pipeline PASS tests=%0d cycles=%0d",
             TESTS, cycle_count);
    $finish;
  end

  initial begin
    #5000000;
    $fatal(1, "tb_npu_fp32_mul_pipeline timeout");
  end
endmodule
