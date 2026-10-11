`timescale 1ns/1ps
module tb_npu_matrix_group_requant_scale_stream;
  logic clk=0, reset_n=0, start=0, narrow=0;
  logic signed [63:0] value;
  logic [30:0] multiplier;
  logic ready, valid, overflow;
  logic signed [94:0] result;
  logic expect_valid[0:3], expect_error[0:3];
  logic signed [94:0] expect_result[0:3];
  integer checked=0;
  npu_matrix_group_requant_scale_mul #(.PIPELINED(1'b1)) dut(
    .clk_i(clk), .reset_n(reset_n), .start_i(start), .narrow_i(narrow),
    .value_i(value), .multiplier_i(multiplier), .ready_o(ready),
    .result_valid_o(valid), .result_o(result), .overflow_o(overflow));
  always #5 clk=~clk;
  always @(posedge clk) begin
    if (!reset_n) begin
      for (integer i=0;i<4;i++) begin
        expect_valid[i]=0; expect_error[i]=0; expect_result[i]=0;
      end
    end else begin
      for (integer i=3;i>0;i--) begin
        expect_valid[i]=expect_valid[i-1]; expect_error[i]=expect_error[i-1];
        expect_result[i]=expect_result[i-1];
      end
      expect_valid[0]=start;
      expect_error[0]=!multiplier[30] || multiplier[6:0]!=0 ||
          (narrow && value[63:32]!={32{value[31]}});
      expect_result[0]=expect_error[0] ? 95'sd0 :
          $signed(value)*$signed({1'b0,multiplier});
      #1;
      if (!ready || valid!=expect_valid[3])
        $fatal(1,"stream handshake/latency mismatch checked=%0d",checked);
      if (valid) begin
        if (result!==expect_result[3] || overflow!==expect_error[3])
          $fatal(1,"stream numeric/tag mismatch checked=%0d got=%h expected=%h error=%b/%b",
                 checked,result,expect_result[3],overflow,expect_error[3]);
        checked++;
      end
    end
  end
  initial begin
    value=0;multiplier=31'h40000000;
    repeat(4) @(negedge clk);reset_n=1;
    for(integer i=0;i<4096;i++) begin
      @(negedge clk);
      start=i%17<13; narrow=i[0];
      value=narrow ? $signed(32'($random)) : $signed({32'($random),32'($random)});
      multiplier={1'b1,23'($random),7'd0};
      case(i%19)
        0: multiplier[3]=1;
        1: multiplier[30]=0;
        2: begin narrow=1;value=64'h0000000080000000;end
        3: begin narrow=0;value=64'h8000000000000000;end
        default: begin end
      endcase
    end
    @(negedge clk);start=0;
    repeat(8) @(negedge clk);
    if (checked<3000) $fatal(1,"insufficient issued checks=%0d",checked);
    $display("PASS: scale stream II=1 valid/error/sign tags checks=%0d",checked);
    $finish;
  end
endmodule
