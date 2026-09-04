module npu_matrix_outer_pe #(
  parameter bit PIPELINED_PRODUCT = 1'b0,
  parameter bit DSP_LANE1 = 1'b1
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
  wire int8_mode = dtype_i == NPU_DTYPE_INT8;
  wire supported_dtype = int8_mode || dtype_i == NPU_DTYPE_INT16;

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
     * Lane 2 is always signed×input-controlled and remains a 9-bit
     * multiplier.  Lanes 0 and 3 use the 18-bit form.  Lane 1 selects the
     * 18-bit form only for the PE subset assigned a DSP48E1 multiplier;
     * the remaining lane-1 multipliers use the 9-bit form.  This keeps the
     * 16x16 array within the FPGA DSP count without adding attributes.
     */
    localparam int unsigned MUL_EXT_W =
      (LANE == 2 || (LANE == 1 && !DSP_LANE1)) ? 9 : 18;
    /*
     * Each input is one byte, represented either as a signed INT8 value or
     * as one byte of an INT16 value.  Nine signed bits are sufficient for
     * both forms: the INT8 case has one sign bit and the INT16 low byte is
     * zero-extended.  The product remains within 16 bits.  Keeping this
     * primitive at its required width avoids creating a 18x18 multiplier
     * for an 8x8 operation in every PE.
     */
    npu_matrix_base_mul8 #(
      .EXT_W(MUL_EXT_W),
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
        (LANE == 0 || LANE == 1) ? int8_mode : supported_dtype
      ),
      .b_signed_i(
        (LANE == 0 || LANE == 2) ? int8_mode : supported_dtype
      ),
      .product_o(base_product[LANE])
    );
  end

  always @* begin : select_operands_and_combine
    logic signed [23:0] int8_product_sum;
    logic signed [31:0] int16_low_low;
    logic signed [31:0] int16_low_high;
    logic signed [31:0] int16_high_low;
    logic signed [31:0] int16_high_high;
    logic signed [31:0] int16_product_sum;

    for (integer index = 0; index < 4; index++) begin
      base_a[index] = 8'd0;
      base_b[index] = 8'd0;
    end

    if (dtype_i == NPU_DTYPE_INT8) begin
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

    int8_product_sum =
      $signed({{8{active_product[0][15]}}, active_product[0]}) +
      $signed({{8{active_product[1][15]}}, active_product[1]}) +
      $signed({{8{active_product[2][15]}}, active_product[2]}) +
      $signed({{8{active_product[3][15]}}, active_product[3]});
    int16_low_low = $signed({16'd0, active_product[0]});
    int16_low_high = $signed({{16{active_product[1][15]}},
                              active_product[1]}) <<< 8;
    int16_high_low = $signed({{16{active_product[2][15]}},
                              active_product[2]}) <<< 8;
    int16_high_high = $signed({{16{active_product[3][15]}},
                               active_product[3]}) <<< 16;
    /*
     * A DIRECT_GEMM INT8 task is limited to K<=511.  Its largest possible
     * accumulated magnitude is 511*128*128, which fits in signed24.
     * Therefore a signed48 accumulator produces the same low signed24
     * result as a separate wrapping signed24 accumulator.  Keeping one
     * accumulator add path for both data types removes the otherwise idle
     * INT8-specific 24-bit adder from every PE.
     */
    int16_product_sum = int16_low_low + int16_low_high +
      int16_high_low + int16_high_high;
    active_step_value = 48'sd0;
    if (active_dtype == NPU_DTYPE_INT8) begin
      active_step_value = {{24{int8_product_sum[23]}}, int8_product_sum};
    end else if (active_dtype == NPU_DTYPE_INT16) begin
      active_step_value = {{16{int16_product_sum[31]}}, int16_product_sum};
    end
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
          (active_dtype == NPU_DTYPE_INT8 ||
           active_dtype == NPU_DTYPE_INT16))
        accum_q <= accum_q + active_step_value;
    end
  end

  assign pipeline_pending_o =
    PIPELINED_PRODUCT && pipeline_valid_q;

endmodule
