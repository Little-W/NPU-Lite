module npu_matrix_outer_pe #(
  parameter bit PIPELINED_PRODUCT = 1'b0
) (
  input  logic         clk_i,
  input  logic         reset_n,
  input  logic         accum_clear_i,
  input  logic         accum_load_i,
  input  logic signed [47:0] accum_load_value_i,
  input  logic         output_shift_i,
  input  logic signed [47:0] output_shift_value_i,
  input  logic         step_valid_i,
  input  logic [1:0]   dtype_i,
  input  logic [31:0]  operand_a_i,
  input  logic [31:0]  operand_b_i,
  output logic signed [47:0] accum_o,
  output logic signed [23:0] int8_accum_o,
  output logic signed [47:0] int16_accum_o,
  output logic               pipeline_pending_o
);

  import npu_engine_pkg::*;

  logic [7:0] base_a [0:3];
  logic [7:0] base_b [0:3];
  logic [15:0] base_product [0:3];
  logic [15:0] pipeline_product_q [0:3];
  logic signed [47:0] active_step_value;
  logic signed [47:0] accum_q;
  logic [1:0] pipeline_dtype_q;
  logic pipeline_valid_q;
  logic [15:0] active_product [0:3];
  logic [1:0] active_dtype;
  logic accumulation_step;
  wire narrow_mode =
    dtype_i == NPU_DTYPE_INT4 || dtype_i == NPU_DTYPE_INT8;
  wire supported_dtype = narrow_mode || dtype_i == NPU_DTYPE_INT16;

  /*
   * The direct 16x16 array stores the four byte products for one Matrix
   * step before adding them into the PE accumulator.  The register divides
   * operand selection and multiplication from the wide accumulation path.
   * The generic PE-array user keeps this parameter disabled and retains its
   * original one-cycle request/response timing.
   */

  for (genvar lane = 0; lane < 4; lane++) begin : g_mul8
    localparam int unsigned LANE = lane;
    /*
     * Each byte multiplier is composed from four LUT 4x4 multipliers. INT4
     * values use the same byte lanes with a canonical sign-extended stored
     * byte. INT8 and INT16 keep their existing four-products-per-step and
     * one-product-per-step schedules.
     */
    npu_matrix_base_mul8 #(
      /* Lane 1 always has a signed B byte and lane 2 always has a signed
       * A byte.  The other lanes retain the input-controlled form: the
       * existing Vivado OOC result keeps more byte multipliers in DSP48E1
       * cells with this structure than with a lane-3 fixed-sign form. */
      .A_SIGN_MODE((LANE == 2) ? 1 : -1),
      .B_SIGN_MODE((LANE == 1) ? 1 : -1)
    ) u_mul8 (
      .a_i(base_a[LANE]),
      .b_i(base_b[LANE]),
      /*
       * The sign convention is determined by the byte position.  Wiring it
       * directly avoids four per-PE sign-control arrays and their repeated
       * default assignments.  The other byte lanes retain their run-time
       * input so that the multiplier structure used by the measured build
       * is preserved.
      */
      .a_signed_i(
        (LANE == 0 || LANE == 1) ? narrow_mode : supported_dtype
      ),
      .b_signed_i(
        (LANE == 0 || LANE == 2) ? narrow_mode : supported_dtype
      ),
      .product_o(base_product[LANE])
    );
  end

  always @* begin : select_operands_and_combine
    logic signed [16:0] cross_sum;
    logic signed [23:0] mode_outer_sum;
    logic signed [23:0] combined_sum;
    logic signed [31:0] int16_sum;

    for (integer index = 0; index < 4; index++) begin
      base_a[index] = 8'd0;
      base_b[index] = 8'd0;
    end

    if (dtype_i == NPU_DTYPE_INT4 || dtype_i == NPU_DTYPE_INT8) begin
      for (integer index = 0; index < 4; index++) begin
        base_a[index] = operand_a_i[index * 8 +: 8];
        base_b[index] = operand_b_i[index * 8 +: 8];
      end
    end else if (dtype_i == NPU_DTYPE_INT16) begin
      base_a[0] = operand_a_i[7:0];
      base_b[0] = operand_b_i[7:0];
      base_a[1] = operand_a_i[7:0];
      base_b[1] = operand_b_i[15:8];
      base_a[2] = operand_a_i[15:8];
      base_b[2] = operand_b_i[7:0];
      base_a[3] = operand_a_i[15:8];
      base_b[3] = operand_b_i[15:8];
    end

    for (integer index = 0; index < 4; index++) begin
      if (PIPELINED_PRODUCT)
        active_product[index] = pipeline_product_q[index];
      else
        active_product[index] = base_product[index];
    end
    if (PIPELINED_PRODUCT) begin
      active_dtype = pipeline_dtype_q;
      accumulation_step = pipeline_valid_q;
    end else begin
      active_dtype = dtype_i;
      accumulation_step = step_valid_i;
    end

    // Preserve four byte products per step.  The cross-product pair and its
    // final adder are shared by narrow dot products and INT16 composition;
    // only the two outer-product terms change with dtype.  INT16's low byte
    // bypasses the upper sum before sign extension to signed48.
    cross_sum = $signed({active_product[1][15], active_product[1]})
              + $signed({active_product[2][15], active_product[2]});
    if (active_dtype == NPU_DTYPE_INT4 ||
        active_dtype == NPU_DTYPE_INT8)
      mode_outer_sum =
          $signed({{8{active_product[0][15]}}, active_product[0]})
        + $signed({{8{active_product[3][15]}}, active_product[3]});
    else
      mode_outer_sum = $signed({16'd0, active_product[0][15:8]})
                     + $signed({active_product[3], 8'd0});
    combined_sum = $signed({{7{cross_sum[16]}}, cross_sum})
                 + mode_outer_sum;
    int16_sum = {combined_sum, active_product[0][7:0]};
    active_step_value = 48'sd0;
    if (active_dtype == NPU_DTYPE_INT4 ||
        active_dtype == NPU_DTYPE_INT8)
      active_step_value = {{24{combined_sum[23]}}, combined_sum};
    else if (active_dtype == NPU_DTYPE_INT16)
      active_step_value = {{16{int16_sum[31]}}, int16_sum};
  end

  /* INT8 and INT16 share one physical signed48 accumulator register. */
  always @* begin
    accum_o = accum_q;
    int8_accum_o = accum_q[23:0];
    int16_accum_o = accum_q;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      accum_q <= '0;
      pipeline_valid_q <= 1'b0;
      pipeline_dtype_q <= NPU_DTYPE_INT8;
      for (integer index = 0; index < 4; index++)
        pipeline_product_q[index] <= 16'd0;
    end else if (accum_clear_i) begin
      accum_q <= '0;
      pipeline_valid_q <= 1'b0;
    end else if (accum_load_i) begin
      accum_q <= accum_load_value_i;
      pipeline_valid_q <= 1'b0;
    end else if (output_shift_i) begin
      accum_q <= output_shift_value_i;
      pipeline_valid_q <= 1'b0;
    end else begin
      if (PIPELINED_PRODUCT) begin
        pipeline_valid_q <= step_valid_i;
        if (step_valid_i) begin
          pipeline_dtype_q <= dtype_i;
          for (integer index = 0; index < 4; index++)
            pipeline_product_q[index] <= base_product[index];
        end
      end else begin
        pipeline_valid_q <= 1'b0;
      end

      if (accumulation_step &&
          (active_dtype == NPU_DTYPE_INT4 ||
           active_dtype == NPU_DTYPE_INT8 ||
           active_dtype == NPU_DTYPE_INT16))
        accum_q <= accum_q + active_step_value;
    end
  end

  assign pipeline_pending_o =
    PIPELINED_PRODUCT && pipeline_valid_q;

endmodule
