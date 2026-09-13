module npu_matrix_outer_pe #(
  parameter bit PIPELINED_PRODUCT = 1'b0,
  parameter int unsigned ACCUM_CONTEXTS = 1,
  localparam int unsigned ACCUM_CONTEXT_W =
    (ACCUM_CONTEXTS <= 1) ? 1 : $clog2(ACCUM_CONTEXTS)
) (
  input  logic         clk_i,
  input  logic         reset_n,
  input  logic         accum_clear_i,
  input  logic         accum_load_i,
  input  logic [ACCUM_CONTEXT_W-1:0] accum_control_context_i,
  input  logic [ACCUM_CONTEXT_W-1:0] accum_read_context_i,
  input  logic [ACCUM_CONTEXT_W-1:0] accum_read_alt_context_i,
  input  logic [ACCUM_CONTEXT_W-1:0] accum_read_third_context_i,
  input  logic [ACCUM_CONTEXT_W-1:0] accum_read_fourth_context_i,
  input  logic signed [47:0] accum_load_value_i,
  input  logic         output_shift_i,
  input  logic signed [47:0] output_shift_value_i,
  input  logic         step_valid_i,
  input  logic [1:0]   dtype_i,
  input  logic         w4a8_i,
  input  logic         w6a8_i,
  input  logic [63:0]  operand_a_i,
  input  logic [63:0]  operand_b_i,
  output logic signed [47:0] accum_o,
  output logic signed [47:0] accum_alt_o,
  output logic signed [47:0] accum_third_o,
  output logic signed [47:0] accum_fourth_o,
  output logic signed [23:0] int8_accum_o,
  output logic signed [47:0] int16_accum_o,
  output logic               pipeline_pending_o
);

  import npu_engine_pkg::*;

  /*
   * Sixteen physical 4x4 multipliers are shared by every dtype:
   *   W4A4  : sixteen independent signed nibble products;
   *   W4A8  : eight signed byte-by-nibble products, two base cells each;
   *   W8A8  : four signed byte products, four base cells per byte;
   *   INT16 : one signed half-word product, four byte quadrants.
   * This preserves 16/8/4/1 MAC per PE per cycle without parallel dtype
   * multiplier paths.
   */
  logic [3:0] mul_a [0:15];
  logic [3:0] mul_b [0:15];
  logic       mul_a_signed [0:15];
  logic       mul_b_signed [0:15];
  logic [7:0] product_comb [0:15];
  logic [7:0] product_q [0:15];
  logic [7:0] active_product [0:15];
  logic [1:0] product_dtype_q;
  logic       product_w4a8_q;
  logic [ACCUM_CONTEXT_W-1:0] product_context_q;
  logic [1:0] product_tree_dtype;
  logic       product_tree_w4a8;
  logic product_valid_q;

  logic signed [16:0] group_term_comb [0:3][0:3];
  logic signed [16:0] group_sum_comb [0:3];
  logic signed [17:0] int8_lane_sum_comb [0:1];
  logic signed [17:0] int16_cross_sum_comb;
  logic signed [33:0] int16_product_comb;
  logic [63:0] contribution_comb;

  logic [63:0] lane_accum_q [0:ACCUM_CONTEXTS-1];
  logic signed [47:0] seed_q [0:ACCUM_CONTEXTS-1];
  logic [63:0] active_lane_accum;
  logic [63:0] read_lane_accum;
  logic [63:0] read_alt_lane_accum;
  logic [63:0] read_third_lane_accum;
  logic [63:0] read_fourth_lane_accum;
  logic signed [47:0] read_seed;
  logic signed [47:0] read_alt_seed;
  logic signed [47:0] read_third_seed;
  logic signed [47:0] read_fourth_seed;
  logic [63:0] lane_accum_sum;
  logic [63:0] active_contribution;
  logic [1:0] active_dtype;
  logic accumulation_step;
  logic [ACCUM_CONTEXT_W-1:0] active_context;

  logic signed [16:0] int4_pair01;
  logic signed [16:0] int4_pair23;
  logic signed [17:0] int4_total;
  logic signed [16:0] alt_int4_pair01;
  logic signed [16:0] alt_int4_pair23;
  logic signed [17:0] alt_int4_total;
  logic signed [16:0] third_int4_pair01;
  logic signed [16:0] third_int4_pair23;
  logic signed [17:0] third_int4_total;
  logic signed [16:0] fourth_int4_pair01;
  logic signed [16:0] fourth_int4_pair23;
  logic signed [17:0] fourth_int4_total;
  logic signed [32:0] int8_total;
  logic signed [47:0] normalized_value;
  logic signed [32:0] alt_int8_total;
  logic signed [32:0] third_int8_total;
  logic signed [32:0] fourth_int8_total;
  logic signed [47:0] alt_normalized_value;
  logic signed [47:0] third_normalized_value;
  logic signed [47:0] fourth_normalized_value;

  always @* begin
    for (integer index = 0; index < 16; index++) begin
      mul_a[index] = 4'd0;
      mul_b[index] = 4'd0;
      mul_a_signed[index] = 1'b0;
      mul_b_signed[index] = 1'b0;
    end

    case (dtype_i)
      NPU_DTYPE_INT4: begin
        for (integer group = 0; group < 4; group++) begin
          for (integer digit = 0; digit < 4; digit++) begin
            mul_a[group*4+digit] =
              operand_a_i[(group*4+digit)*4 +: 4];
            mul_b[group*4+digit] =
              operand_b_i[(group*4+digit)*4 +: 4];
            mul_a_signed[group*4+digit] = 1'b1;
            mul_b_signed[group*4+digit] = 1'b1;
          end
        end
      end

      NPU_DTYPE_INT8: begin
        if (w4a8_i) begin
          for (integer group = 0; group < 4; group++) begin
            for (integer digit = 0; digit < 4; digit++) begin
              if (group < 2) begin
                mul_a[group*4+digit] = operand_a_i[
                  (group*2+digit/2)*8+(digit%2)*4 +: 4
                ];
                mul_b[group*4+digit] = operand_b_i[
                  (group*2+digit/2)*4 +: 4
                ];
                mul_a_signed[group*4+digit] = (digit%2) == 1;
              end else begin
                mul_a[group*4+digit] = operand_a_i[
                  (group*2+digit%2)*8+(digit/2)*4 +: 4
                ];
                mul_b[group*4+digit] = operand_b_i[
                  (group*2+digit%2)*4 +: 4
                ];
                mul_a_signed[group*4+digit] = (digit/2) == 1;
              end
              mul_b_signed[group*4+digit] = 1'b1;
            end
          end
        end else begin
          for (integer group = 0; group < 4; group++) begin
            for (integer digit = 0; digit < 4; digit++) begin
              mul_a[group*4+digit] =
                operand_a_i[group*8+(digit/2)*4 +: 4];
              if (w6a8_i && (digit%2) == 1)
                mul_b[group*4+digit] = {
                  {2{operand_b_i[group*8+5]}},
                  operand_b_i[group*8+4 +: 2]
                };
              else
                mul_b[group*4+digit] =
                  operand_b_i[group*8+(digit%2)*4 +: 4];
              mul_a_signed[group*4+digit] = (digit/2) == 1;
              mul_b_signed[group*4+digit] = (digit%2) == 1;
            end
          end
        end
      end

      default: begin
        for (integer group = 0; group < 4; group++) begin
          for (integer digit = 0; digit < 4; digit++) begin
            mul_a[group*4+digit] = operand_a_i[
              (group/2)*8+(digit/2)*4 +: 4
            ];
            mul_b[group*4+digit] = operand_b_i[
              (group%2)*8+(digit%2)*4 +: 4
            ];
            mul_a_signed[group*4+digit] =
              ((group/2) == 1) && ((digit/2) == 1);
            mul_b_signed[group*4+digit] =
              ((group%2) == 1) && ((digit%2) == 1);
          end
        end
      end
    endcase
  end

  for (genvar group = 0; group < 4; group++) begin : g_group
    for (genvar digit = 0; digit < 4; digit++) begin : g_digit
      localparam integer INDEX = group*4+digit;
      localparam integer A_FIXED_SIGNED =
        ((group >= 2) && (digit >= 2)) ? 1 : -1;
      localparam integer B_FIXED_SIGNED =
        (((group & 1) == 1) && ((digit & 1) == 1)) ? 1 : -1;
      npu_matrix_base_mul4 #(
        .A_SIGN_MODE(A_FIXED_SIGNED),
        .B_SIGN_MODE(B_FIXED_SIGNED)
      ) u_mul4 (
        .a_i(mul_a[INDEX]),
        .b_i(mul_b[INDEX]),
        .a_signed_i(mul_a_signed[INDEX]),
        .b_signed_i(mul_b_signed[INDEX]),
        .product_o(product_comb[INDEX])
      );
    end
  end

  /* Register the sixteen shared 4x4 leaf products before the dtype-specific
   * reduction tree.  The old boundary followed the complete reduction and
   * left multiply, sign selection and partial-product addition in one cycle.
   * Moving the same one-cycle boundary here keeps II=1 and the externally
   * visible product latency while splitting that long cone for synthesis. */
  always @* begin
    product_tree_dtype = dtype_i;
    product_tree_w4a8 = w4a8_i;
    for (integer index = 0; index < 16; index++)
      active_product[index] = product_comb[index];
    if (PIPELINED_PRODUCT) begin
      product_tree_dtype = product_dtype_q;
      product_tree_w4a8 = product_w4a8_q;
      for (integer index = 0; index < 16; index++)
        active_product[index] = product_q[index];
    end
  end

  /* Each four-cell group is either one W4A4 dot4 or part of a wider
   * product reconstructed from the same 4x4 leaves. */
  always @* begin
    for (integer group = 0; group < 4; group++) begin
      for (integer digit = 0; digit < 4; digit++)
        group_term_comb[group][digit] = 17'sd0;
      group_sum_comb[group] = 17'sd0;
    end

    for (integer group = 0; group < 4; group++) begin
      if (product_tree_dtype == NPU_DTYPE_INT4) begin
        for (integer digit = 0; digit < 4; digit++)
          group_term_comb[group][digit] =
            $signed({{9{active_product[group*4+digit][7]}},
                     active_product[group*4+digit]});
      end else if (product_tree_w4a8) begin
        if (group < 2) begin
          group_term_comb[group][0] =
            $signed({{9{active_product[group*4][7]}},
                     active_product[group*4]});
          group_term_comb[group][1] =
            $signed({{5{active_product[group*4+1][7]}},
                     active_product[group*4+1], 4'd0});
          group_term_comb[group][2] =
            $signed({{9{active_product[group*4+2][7]}},
                     active_product[group*4+2]});
          group_term_comb[group][3] =
            $signed({{5{active_product[group*4+3][7]}},
                     active_product[group*4+3], 4'd0});
        end else begin
          group_term_comb[group][0] =
            $signed({{9{active_product[group*4][7]}},
                     active_product[group*4]});
          group_term_comb[group][1] =
            $signed({{9{active_product[group*4+1][7]}},
                     active_product[group*4+1]});
          group_term_comb[group][2] =
            $signed({{5{active_product[group*4+2][7]}},
                     active_product[group*4+2], 4'd0});
          group_term_comb[group][3] =
            $signed({{5{active_product[group*4+3][7]}},
                     active_product[group*4+3], 4'd0});
        end
      end else begin
        group_term_comb[group][0] =
          $signed({9'd0, active_product[group*4]});
        if ((product_tree_dtype == NPU_DTYPE_INT8) || ((group & 1) == 1))
          group_term_comb[group][1] =
            $signed({{5{active_product[group*4+1][7]}},
                     active_product[group*4+1], 4'd0});
        else
          group_term_comb[group][1] =
            $signed({5'd0, active_product[group*4+1], 4'd0});
        if ((product_tree_dtype == NPU_DTYPE_INT8) || (group >= 2))
          group_term_comb[group][2] =
            $signed({{5{active_product[group*4+2][7]}},
                     active_product[group*4+2], 4'd0});
        else
          group_term_comb[group][2] =
            $signed({5'd0, active_product[group*4+2], 4'd0});
        if ((product_tree_dtype == NPU_DTYPE_INT8) ||
            (group >= 2) || ((group & 1) == 1))
          group_term_comb[group][3] =
            $signed({active_product[group*4+3][7],
                     active_product[group*4+3], 8'd0});
        else
          group_term_comb[group][3] =
            $signed({1'b0, active_product[group*4+3], 8'd0});
      end
      group_sum_comb[group] =
        (group_term_comb[group][0] + group_term_comb[group][1]) +
        (group_term_comb[group][2] + group_term_comb[group][3]);
    end
  end

  /* Pack the per-cycle contribution in the same 64-bit physical lanes used
   * by the accumulator: four signed16, two signed32, or one signed64. */
  always @* begin
    int8_lane_sum_comb[0] = 18'sd0;
    int8_lane_sum_comb[1] = 18'sd0;
    int16_cross_sum_comb = 18'sd0;
    int16_product_comb = 34'sd0;
    contribution_comb = 64'd0;

    case (product_tree_dtype)
      NPU_DTYPE_INT4: begin
        for (integer lane = 0; lane < 4; lane++)
          contribution_comb[lane*16 +: 16] =
            group_sum_comb[lane][15:0];
      end
      NPU_DTYPE_INT8: begin
        int8_lane_sum_comb[0] =
          $signed({group_sum_comb[0][16], group_sum_comb[0]}) +
          $signed({group_sum_comb[1][16], group_sum_comb[1]});
        int8_lane_sum_comb[1] =
          $signed({group_sum_comb[2][16], group_sum_comb[2]}) +
          $signed({group_sum_comb[3][16], group_sum_comb[3]});
        contribution_comb[31:0] =
          {{14{int8_lane_sum_comb[0][17]}}, int8_lane_sum_comb[0]};
        contribution_comb[63:32] =
          {{14{int8_lane_sum_comb[1][17]}}, int8_lane_sum_comb[1]};
      end
      default: begin
        int16_cross_sum_comb =
          $signed({group_sum_comb[1][16], group_sum_comb[1]}) +
          $signed({group_sum_comb[2][16], group_sum_comb[2]});
        int16_product_comb =
          $signed({17'd0, group_sum_comb[0]}) +
          ($signed({{16{int16_cross_sum_comb[17]}},
                    int16_cross_sum_comb}) <<< 8) +
          ($signed({{17{group_sum_comb[3][16]}},
                    group_sum_comb[3]}) <<< 16);
        contribution_comb =
          {{30{int16_product_comb[33]}}, int16_product_comb};
      end
    endcase
  end

  always @* begin
    if (PIPELINED_PRODUCT) begin
      active_contribution = contribution_comb;
      active_dtype = product_dtype_q;
      active_context = product_context_q;
      accumulation_step = product_valid_q;
    end else begin
      active_contribution = contribution_comb;
      active_dtype = dtype_i;
      active_context = accum_control_context_i;
      accumulation_step = step_valid_i;
    end
  end

  always @* begin
    active_lane_accum = lane_accum_q[active_context];
    read_lane_accum = lane_accum_q[accum_read_context_i];
    read_alt_lane_accum = lane_accum_q[accum_read_alt_context_i];
    read_third_lane_accum = lane_accum_q[accum_read_third_context_i];
    read_fourth_lane_accum = lane_accum_q[accum_read_fourth_context_i];
    read_seed = seed_q[accum_read_context_i];
    read_alt_seed = seed_q[accum_read_alt_context_i];
    read_third_seed = seed_q[accum_read_third_context_i];
    read_fourth_seed = seed_q[accum_read_fourth_context_i];
  end

  npu_matrix_segmented_adder64 u_accum_adder (
    .dtype_i(active_dtype),
    .a_i(active_lane_accum),
    .b_i(active_contribution),
    .sum_o(lane_accum_sum)
  );

  /* Normalize the private segmented state only at the result boundary, then
   * add the independent old-C seed.  W4A4 keeps four signed16 partial lanes
   * during the hot loop and pays the three-add reduction only when a result
   * context is read. */
  always @* begin
    int4_pair01 =
      $signed({read_lane_accum[15], read_lane_accum[15:0]}) +
      $signed({read_lane_accum[31], read_lane_accum[31:16]});
    int4_pair23 =
      $signed({read_lane_accum[47], read_lane_accum[47:32]}) +
      $signed({read_lane_accum[63], read_lane_accum[63:48]});
    int4_total =
      $signed({int4_pair01[16], int4_pair01}) +
      $signed({int4_pair23[16], int4_pair23});
    alt_int4_pair01 =
      $signed({read_alt_lane_accum[15], read_alt_lane_accum[15:0]}) +
      $signed({read_alt_lane_accum[31], read_alt_lane_accum[31:16]});
    alt_int4_pair23 =
      $signed({read_alt_lane_accum[47], read_alt_lane_accum[47:32]}) +
      $signed({read_alt_lane_accum[63], read_alt_lane_accum[63:48]});
    alt_int4_total =
      $signed({alt_int4_pair01[16], alt_int4_pair01}) +
      $signed({alt_int4_pair23[16], alt_int4_pair23});
    third_int4_pair01 =
      $signed({read_third_lane_accum[15], read_third_lane_accum[15:0]}) +
      $signed({read_third_lane_accum[31], read_third_lane_accum[31:16]});
    third_int4_pair23 =
      $signed({read_third_lane_accum[47], read_third_lane_accum[47:32]}) +
      $signed({read_third_lane_accum[63], read_third_lane_accum[63:48]});
    third_int4_total =
      $signed({third_int4_pair01[16], third_int4_pair01}) +
      $signed({third_int4_pair23[16], third_int4_pair23});
    fourth_int4_pair01 =
      $signed({read_fourth_lane_accum[15], read_fourth_lane_accum[15:0]}) +
      $signed({read_fourth_lane_accum[31], read_fourth_lane_accum[31:16]});
    fourth_int4_pair23 =
      $signed({read_fourth_lane_accum[47], read_fourth_lane_accum[47:32]}) +
      $signed({read_fourth_lane_accum[63], read_fourth_lane_accum[63:48]});
    fourth_int4_total =
      $signed({fourth_int4_pair01[16], fourth_int4_pair01}) +
      $signed({fourth_int4_pair23[16], fourth_int4_pair23});
    int8_total =
      $signed({read_lane_accum[31], read_lane_accum[31:0]}) +
      $signed({read_lane_accum[63], read_lane_accum[63:32]});
    alt_int8_total =
      $signed({read_alt_lane_accum[31], read_alt_lane_accum[31:0]}) +
      $signed({read_alt_lane_accum[63], read_alt_lane_accum[63:32]});
    third_int8_total =
      $signed({read_third_lane_accum[31], read_third_lane_accum[31:0]}) +
      $signed({read_third_lane_accum[63], read_third_lane_accum[63:32]});
    fourth_int8_total =
      $signed({read_fourth_lane_accum[31], read_fourth_lane_accum[31:0]}) +
      $signed({read_fourth_lane_accum[63], read_fourth_lane_accum[63:32]});

    normalized_value = read_seed;
    alt_normalized_value = read_alt_seed;
    third_normalized_value = read_third_seed;
    fourth_normalized_value = read_fourth_seed;
    case (dtype_i)
      NPU_DTYPE_INT4: begin
        normalized_value = read_seed +
          {{30{int4_total[17]}}, int4_total};
        alt_normalized_value = read_alt_seed +
          {{30{alt_int4_total[17]}}, alt_int4_total};
        third_normalized_value = read_third_seed +
          {{30{third_int4_total[17]}}, third_int4_total};
        fourth_normalized_value = read_fourth_seed +
          {{30{fourth_int4_total[17]}}, fourth_int4_total};
      end
      NPU_DTYPE_INT8: begin
        normalized_value = read_seed +
          {{15{int8_total[32]}}, int8_total};
        alt_normalized_value = read_alt_seed +
          {{15{alt_int8_total[32]}}, alt_int8_total};
        third_normalized_value = read_third_seed +
          {{15{third_int8_total[32]}}, third_int8_total};
        fourth_normalized_value = read_fourth_seed +
          {{15{fourth_int8_total[32]}}, fourth_int8_total};
      end
      default: begin
        normalized_value = read_seed + read_lane_accum[47:0];
        alt_normalized_value = read_alt_seed + read_alt_lane_accum[47:0];
        third_normalized_value = read_third_seed +
          read_third_lane_accum[47:0];
        fourth_normalized_value = read_fourth_seed +
          read_fourth_lane_accum[47:0];
      end
    endcase

    accum_o = normalized_value[47:0];
    accum_alt_o = alt_normalized_value[47:0];
    accum_third_o = third_normalized_value[47:0];
    accum_fourth_o = fourth_normalized_value[47:0];
    int8_accum_o = normalized_value[23:0];
    int16_accum_o = normalized_value[47:0];
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      for (integer ctx = 0; ctx < ACCUM_CONTEXTS; ctx++) begin
        lane_accum_q[ctx] <= 64'd0;
        seed_q[ctx] <= 48'sd0;
      end
      product_dtype_q <= NPU_DTYPE_INT8;
      product_w4a8_q <= 1'b0;
      product_context_q <= '0;
      product_valid_q <= 1'b0;
    end else if (accum_clear_i) begin
      for (integer ctx = 0; ctx < ACCUM_CONTEXTS; ctx++) begin
        lane_accum_q[ctx] <= 64'd0;
        seed_q[ctx] <= 48'sd0;
      end
      product_valid_q <= 1'b0;
    end else if (accum_load_i) begin
      lane_accum_q[accum_control_context_i] <= 64'd0;
      seed_q[accum_control_context_i] <= accum_load_value_i;
      product_valid_q <= 1'b0;
    end else if (output_shift_i) begin
      lane_accum_q[accum_control_context_i] <= 64'd0;
      seed_q[accum_control_context_i] <= output_shift_value_i;
      product_valid_q <= 1'b0;
    end else begin
      if (PIPELINED_PRODUCT) begin
        product_valid_q <= step_valid_i;
        if (step_valid_i) begin
          for (integer index = 0; index < 16; index++)
            product_q[index] <= product_comb[index];
          product_dtype_q <= dtype_i;
          product_w4a8_q <= w4a8_i;
          product_context_q <= accum_control_context_i;
        end
      end else begin
        product_valid_q <= 1'b0;
      end

      if (accumulation_step)
        lane_accum_q[active_context] <= lane_accum_sum;
    end
  end

  assign pipeline_pending_o = PIPELINED_PRODUCT && product_valid_q;

endmodule
