/* Pipelined MQR4 fixed-point scale multiplier.
 * Q31 scales use 24 significant bits (M31=M24<<7). Two parallel 32x24
 * limb products replace the byte-serial reused multiplier. The arithmetic
 * remains exact, while the capture/combine/sign stages keep the 100 MHz path
 * bounded. */
module npu_matrix_mqr4_scale_mul #(
  parameter bit PIPELINED = 1'b0
) (
  input logic clk_i, input logic reset_n,
  input logic start_i, input logic narrow_i,
  input logic signed [63:0] value_i, input logic [30:0] multiplier_i,
  output logic ready_o, output logic result_valid_o,
  output logic signed [94:0] result_o, output logic overflow_o
);
  logic stage0_valid_q, stage1_valid_q, stage2_valid_q;
  logic narrow_q, negative_q;
  logic [63:0] magnitude_q;
  logic [23:0] multiplier_q;
  logic [55:0] low_product_q, high_product_q;
  logic [87:0] magnitude_product_q;
  logic [87:0] magnitude_product_next;
  logic [55:0] low_product_next, high_product_next;
  logic [63:0] start_magnitude;
  logic input_contract_error;

  assign ready_o = PIPELINED || (!stage0_valid_q && !stage1_valid_q &&
                   !stage2_valid_q && !result_valid_o);
  assign start_magnitude = value_i[63] ? (~value_i + 64'd1) : value_i;
  assign input_contract_error = !multiplier_i[30] ||
                                multiplier_i[6:0] != 7'd0 ||
                                (narrow_i && value_i[63:32] !=
                                  {32{value_i[31]}});
  assign low_product_next = magnitude_q[31:0] * multiplier_q;
  assign high_product_next = magnitude_q[63:32] * multiplier_q;
  assign magnitude_product_next = {high_product_q, 32'd0} +
                                  {{32{1'b0}}, low_product_q};

  generate if (PIPELINED) begin : g_stream
    logic [2:0] negative_pipe_q, error_pipe_q;
    // Valid and error state flush on reset. Payload is only consumed behind
    // those valid bits; ordinary synchronous registers allow DSP packing.
    always_ff @(posedge clk_i) begin
      if (start_i) begin
        magnitude_q <= start_magnitude;
        multiplier_q <= multiplier_i[30:7];
      end
      if (stage0_valid_q) begin
        low_product_q <= low_product_next;
        high_product_q <= high_product_next;
      end
      if (stage1_valid_q) magnitude_product_q <= magnitude_product_next;
    end
    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        stage0_valid_q <= 0; stage1_valid_q <= 0; stage2_valid_q <= 0;
        negative_pipe_q <= 0; error_pipe_q <= 0;
        result_valid_o <= 0; result_o <= 0; overflow_o <= 0;
      end else begin
        stage0_valid_q <= start_i;
        stage1_valid_q <= stage0_valid_q;
        stage2_valid_q <= stage1_valid_q;
        result_valid_o <= stage2_valid_q;
        if (start_i) begin
          negative_pipe_q[0] <= value_i[63];
          error_pipe_q[0] <= input_contract_error;
        end
        if (stage0_valid_q) begin
          negative_pipe_q[1] <= negative_pipe_q[0];
          error_pipe_q[1] <= error_pipe_q[0];
        end
        if (stage1_valid_q) begin
          negative_pipe_q[2] <= negative_pipe_q[1];
          error_pipe_q[2] <= error_pipe_q[1];
        end
        if (stage2_valid_q) begin
          overflow_o <= error_pipe_q[2];
          result_o <= error_pipe_q[2] ? 95'sd0 : negative_pipe_q[2]
              ? -$signed({magnitude_product_q,7'd0})
              :  $signed({magnitude_product_q,7'd0});
        end
      end
    end
  end else begin : g_single
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      stage0_valid_q <= 1'b0;
      stage1_valid_q <= 1'b0;
      stage2_valid_q <= 1'b0;
      narrow_q <= 1'b0;
      negative_q <= 1'b0;
      magnitude_q <= 64'd0;
      multiplier_q <= 24'd0;
      low_product_q <= 56'd0;
      high_product_q <= 56'd0;
      magnitude_product_q <= 88'd0;
      result_valid_o <= 1'b0;
      result_o <= 95'sd0;
      overflow_o <= 1'b0;
    end else begin
      result_valid_o <= 1'b0;
      stage0_valid_q <= start_i && ready_o && !input_contract_error;
      stage1_valid_q <= stage0_valid_q;
      stage2_valid_q <= stage1_valid_q;

      if (start_i && ready_o) begin
        if (input_contract_error) begin
          result_valid_o <= 1'b1;
          result_o <= 95'sd0;
          overflow_o <= 1'b1;
        end else begin
          magnitude_q <= start_magnitude;
          multiplier_q <= multiplier_i[30:7];
          negative_q <= value_i[63];
          narrow_q <= narrow_i;
          overflow_o <= 1'b0;
        end
      end

      if (stage0_valid_q) begin
        low_product_q <= low_product_next;
        high_product_q <= high_product_next;
      end
      if (stage1_valid_q)
        magnitude_product_q <= magnitude_product_next;
      if (stage2_valid_q) begin
        result_valid_o <= 1'b1;
        result_o <= negative_q
          ? -$signed({magnitude_product_q, 7'd0})
          :  $signed({magnitude_product_q, 7'd0});
        overflow_o <= 1'b0;
      end
    end
  end
  end endgenerate

endmodule
