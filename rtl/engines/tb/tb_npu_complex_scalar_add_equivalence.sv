// Compare the scalar ADD contract with the previous FMA(a,1,b) path.
module tb_npu_complex_scalar_add_equivalence;
  import npu_engine_pkg::*;

  localparam int TESTS = 20000;
  logic clk, reset_n, clear;
  logic s_valid, s_ready;
  logic [31:0] lhs, rhs, s_tag;
  logic m_valid, m_ready;
  logic add_ready, fma_ready, fma_valid;
  logic [63:0] fma_result;
  logic [31:0] fma_tag;
  integer fma_received=0,mismatches=0;
  logic [31:0] result, m_tag;
  logic [31:0] expected [0:TESTS-1];
  integer sent, received, cycle_count;

  npu_fp32_add_pipeline #(.TAG_WIDTH(32)) dut (
    .clk_i(clk), .reset_n(reset_n), .clear_i(clear),
    .s_valid_i(s_valid && s_ready), .s_ready_o(add_ready),
    .s_lhs_i(lhs), .s_rhs_i(corrected_rhs), .s_tag_i(s_tag),
    .m_valid_o(m_valid), .m_ready_i(m_ready),
    .m_result_o(result), .m_tag_o(m_tag)
  );

  assign s_ready=add_ready && fma_ready;
  npu_mixed_fma_pipeline #(.TAG_WIDTH(32)) reference_fma (
    .clk_i(clk),.reset_n(reset_n),.clear_i(clear),
    .s_valid_i(s_valid && s_ready),.s_ready_o(fma_ready),.s_fp16_i(1'b0),
    .s_a_i({32'd0,lhs}),.s_b_i(64'h3f800000),.s_c_i({32'd0,rhs}),
    .s_a_i32_i(1'b0),.s_a_fraction_bits_i(5'd0),.s_tag_i(s_tag),
    .m_valid_o(fma_valid),.m_ready_i(m_ready),.m_result_o(fma_result),.m_tag_o(fma_tag)
  );
  always @(posedge clk) if(fma_valid && m_ready) begin
    if(fma_result[31:0]!==expected[fma_tag]) begin
      if(mismatches<8) $display("ADD_FMA_DIFFERENCE tag=%0d fma=%h add=%h",fma_tag,fma_result[31:0],expected[fma_tag]);
      mismatches<=mismatches+1;
    end
    fma_received<=fma_received+1;
  end

  wire [31:0] corrected_rhs=lhs[30:0]==0 && rhs[30:0]==0 ?
      {lhs[31] && rhs[31],31'd0} : rhs;
  always #5 clk = ~clk;

  always_ff @(posedge clk) begin
    if (s_valid && s_ready) begin
      expected[sent] <= fp32_add(lhs, corrected_rhs);
      sent <= sent + 1;
    end
    if (m_valid && m_ready) begin
      if (m_tag != 32'(received))
        $fatal(1, "FP32 add tag %0d expected %0d", m_tag, received);
      if (result !== expected[received])
        $fatal(1, "FP32 add mismatch %08x expected %08x at %0d",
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
    lhs = 32'd0;
    rhs = 32'd0;
    s_tag = 32'd0;
    sent = 0;
    received = 0;
    cycle_count = 0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    while (received < TESTS || fma_received < TESTS) begin
      @(negedge clk);
      m_ready = (cycle_count % 11) != 3 && (cycle_count % 11) != 7;
      if (sent < TESTS && (cycle_count % 7) != 2) begin
        s_valid = 1'b1;
        s_tag = 32'(sent);
        case (sent)
          0: begin lhs = 32'h7f80_0000; rhs = 32'hff80_0000; end
          1: begin lhs = 32'h7fc1_2345; rhs = 32'h3f80_0000; end
          2: begin lhs = 32'h0000_0000; rhs = 32'h8000_0000; end
          3: begin lhs = 32'h3f80_0000; rhs = 32'hbf80_0000; end
          4: begin lhs = 32'h0000_0001; rhs = 32'h0000_0001; end
          default: begin lhs = $urandom; rhs = $urandom; end
        endcase
      end else
        s_valid = 1'b0;
    end
    @(negedge clk);
    s_valid = 1'b0;
    m_ready = 1'b1;
    $display("tb_npu_complex_scalar_add_equivalence PASS tests=%0d cycles=%0d",
             TESTS, cycle_count);
    if(mismatches!=0) $fatal(1,"add/FMA contract differences=%0d",mismatches);
    $finish;
  end

  initial begin
    #5000000;
    $fatal(1, "tb_npu_complex_scalar_add_equivalence timeout");
  end
endmodule
