module npu_shared_mac_result_register (
  input  logic         clk_i,
  input  logic         reset_n,

  input  logic         result_valid_i,
  input  logic [1:0]   dtype_a_i,
  input  logic [1:0]   dtype_b_i,

  output logic         rsp_valid_o,
  output logic [1:0]   rsp_dtype_a_o,
  output logic [1:0]   rsp_dtype_b_o
);

  import npu_engine_pkg::*;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      rsp_valid_o <= 1'b0;
      rsp_dtype_a_o <= NPU_DTYPE_INT16;
      rsp_dtype_b_o <= NPU_DTYPE_INT16;
    end else begin
      rsp_valid_o <= result_valid_i;
      if (result_valid_i) begin
        rsp_dtype_a_o <= dtype_a_i;
        rsp_dtype_b_o <= dtype_b_i;
      end
    end
  end

endmodule
