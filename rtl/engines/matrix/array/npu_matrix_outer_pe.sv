module npu_matrix_outer_pe #(
  parameter bit PIPELINED_PRODUCT = 1'b0,
  parameter bit W4A8_ONLY = 1'b0,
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
  input  npu_engine_pkg::npu_matrix_accum_result_t accum_load_value_i,
  input  logic         output_shift_i,
  input  npu_engine_pkg::npu_matrix_accum_result_t output_shift_value_i,
  input  logic         step_valid_i,
  input  logic [1:0]   dtype_i,
  input  logic         w4a8_i,
  input  logic         w6a8_i,
  input  npu_engine_pkg::npu_matrix_pe_operand_t operand_a_i,
  input  npu_engine_pkg::npu_matrix_pe_operand_t operand_b_i,
  output npu_engine_pkg::npu_matrix_accum_result_t accum_o,
  output npu_engine_pkg::npu_matrix_accum_result_t accum_alt_o,
  output npu_engine_pkg::npu_matrix_accum_result_t accum_third_o,
  output npu_engine_pkg::npu_matrix_accum_result_t accum_fourth_o,
  output logic signed [23:0] int8_accum_o,
  output logic signed [47:0] int16_accum_o,
  output logic               pipeline_pending_o
);

  import npu_engine_pkg::*;
  localparam bit PAIR_REDUCE_PIPE =
    (ACCUM_CONTEXTS == 64) && PIPELINED_PRODUCT;
  // Direct-array W4A8 mode loads an INT32 C/partial-sum seed (sign-extended
  // by the datapath). Keep the generic 48-bit contract for other profiles,
  // but avoid storing sixteen redundant sign bits in each of 64 contexts.
  localparam int unsigned SEED_BITS = W4A8_ONLY ? 32 : 48;
  // A W4xA8 product is bounded by 1024 in magnitude. Even the 13-bit K field
  // maximum of 8191 keeps one signed 24-bit product lane in range; the
  // descriptor validator applies the tighter operational cap of 4864.
  // Generic modes retain their existing 32-bit lanes.
  localparam int unsigned ACCUM_LANE_BITS = W4A8_ONLY ? 24 : 32;
  localparam bit COMPACT_W4A8_CONTEXTS = W4A8_ONLY &&
      (ACCUM_CONTEXTS == 64) && PIPELINED_PRODUCT;
  // W4A8 folds both signed 24-bit product lanes into one 25-bit contribution
  // before accumulation. A signed 33-bit state covers an INT32 seed plus the
  // worst legal K<=4864 dot product (less than 5 million in magnitude).
  // Generic pipelined contexts fold their signed seed into the state.
  // All public results expose at most the low 48 bits. Addition modulo
  // 2^48 preserves those bits through load, shift and every MAC, including
  // wraparound, so the unobservable upper sixteen bits need no storage.
  localparam bit FOLDED_GENERIC_SEED = !W4A8_ONLY &&
    (ACCUM_CONTEXTS == 64) && PIPELINED_PRODUCT;
  localparam int unsigned ACCUM_STATE_BITS = COMPACT_W4A8_CONTEXTS ? 33 :
    FOLDED_GENERIC_SEED ? 48 : 2 * ACCUM_LANE_BITS;
  localparam int unsigned CONTEXT_SEED_BITS =
    (COMPACT_W4A8_CONTEXTS || FOLDED_GENERIC_SEED) ? 0 : SEED_BITS;
  localparam int unsigned CONTEXT_WORD_BITS = ACCUM_STATE_BITS +
                                              CONTEXT_SEED_BITS;

  function automatic logic [63:0] expand_accumulator_lanes(
    input logic [ACCUM_STATE_BITS-1:0] value
  );
    if (COMPACT_W4A8_CONTEXTS)
      expand_accumulator_lanes = {{(64-ACCUM_STATE_BITS){value[ACCUM_STATE_BITS-1]}}, value};
    else
      expand_accumulator_lanes = {{(64-ACCUM_STATE_BITS){1'b0}}, value};
  endfunction

  /* The minimum supported multiply is W4A8. INT4 x INT4 commands are
   * rejected by the descriptor decoder; the PE accepts only INT8-based
   * W4A8/W8A8/W6A8 and INT16 arithmetic modes. */
  logic [3:0] mul_a [0:7];
  logic [7:0] mul_b [0:7];
  logic       mul_a_signed [0:7];
  logic       mul_b_signed [0:7];
  npu_matrix_cell_product_t product_comb [0:NPU_MATRIX_PE_CELL_COUNT-1];
  npu_matrix_cell_product_t product_q [0:NPU_MATRIX_PE_CELL_COUNT-1];
  npu_matrix_cell_product_t active_product [0:NPU_MATRIX_PE_CELL_COUNT-1];
  logic       product_signed [0:7];
  logic       product_signed_q [0:7];
  logic       active_product_signed [0:7];
  logic [1:0] product_dtype_q;
  logic       product_w4a8_q;
  logic [ACCUM_CONTEXT_W-1:0] product_context_q;
  logic [1:0] product_tree_dtype;
  logic       product_tree_w4a8;
  logic [1:0] term_dtype;
  logic       term_w4a8;
  logic signed [16:0] group_pair01_q [0:3];
  logic signed [16:0] group_pair23_q [0:3];
  logic product_valid_q;

  logic signed [16:0] group_term_comb [0:3][0:3];
  logic signed [16:0] group_sum_comb [0:3];
  logic signed [17:0] int8_lane_sum_comb [0:1];
  logic signed [18:0] int8_combined_contribution;
  logic signed [17:0] int16_cross_sum_comb;
  logic signed [31:0] int16_product_comb;
  npu_matrix_accum_add_word_t contribution_comb;
  logic signed [24:0] w4a8_folded_contribution;

  /* Keep the 64 logical accumulation contexts explicitly grouped as four
   * 16-entry banks. Each independent read port still selects any legal
   * context. Smaller standalone PE configurations remain a single bank. */
  localparam int unsigned ACCUM_CONTEXTS_PER_BANK =
    (ACCUM_CONTEXTS == 64) ? 16 : ACCUM_CONTEXTS;
  localparam int unsigned ACCUM_CONTEXT_BANKS =
    (ACCUM_CONTEXTS + ACCUM_CONTEXTS_PER_BANK - 1) /
      ACCUM_CONTEXTS_PER_BANK;
  localparam int unsigned ACCUM_CONTEXT_BANK_W =
    (ACCUM_CONTEXT_BANKS <= 1) ? 1 : $clog2(ACCUM_CONTEXT_BANKS);
  localparam int unsigned ACCUM_CONTEXT_SLOT_W =
    (ACCUM_CONTEXTS_PER_BANK <= 1) ? 1 :
      $clog2(ACCUM_CONTEXTS_PER_BANK);
  logic [ACCUM_STATE_BITS-1:0] lane_accum_q
    [0:ACCUM_CONTEXT_BANKS-1][0:ACCUM_CONTEXTS_PER_BANK-1];
  logic signed [SEED_BITS-1:0] seed_q
    [0:ACCUM_CONTEXT_BANKS-1][0:ACCUM_CONTEXTS_PER_BANK-1];
  logic [ACCUM_CONTEXT_BANK_W-1:0] write_context_bank;
  logic [ACCUM_CONTEXT_SLOT_W-1:0] write_context_slot;
  logic [ACCUM_CONTEXT_BANK_W-1:0] active_context_bank;
  logic [ACCUM_CONTEXT_SLOT_W-1:0] active_context_slot;
  logic [ACCUM_STATE_BITS-1:0] active_lane_accum;
  logic [63:0] read_lane_accum;
  logic [63:0] read_alt_lane_accum;
  logic [63:0] read_third_lane_accum;
  logic [63:0] read_fourth_lane_accum;
  logic signed [47:0] read_seed;
  logic signed [47:0] read_alt_seed;
  logic signed [47:0] read_third_seed;
  logic signed [47:0] read_fourth_seed;
  logic signed [47:0] active_seed;
  logic [ACCUM_STATE_BITS-1:0] lane_accum_sum;
  logic [ACCUM_STATE_BITS-1:0] active_contribution;
  logic [1:0] active_dtype;
  logic accumulation_step;
  logic [ACCUM_CONTEXT_W-1:0] active_context;

  logic signed [32:0] int8_total;
  logic signed [47:0] normalized_value;
  logic signed [32:0] alt_int8_total;
  logic signed [32:0] third_int8_total;
  logic signed [32:0] fourth_int8_total;
  logic signed [47:0] alt_normalized_value;
  logic signed [47:0] third_normalized_value;
  logic signed [47:0] fourth_normalized_value;

  wire [1:0] decoded_dtype = W4A8_ONLY ? NPU_DTYPE_INT8 : dtype_i;
  wire dtype_supported = W4A8_ONLY
    ? (dtype_i == NPU_DTYPE_INT8)
    : ((dtype_i == NPU_DTYPE_INT8) ||
       (dtype_i == NPU_DTYPE_INT16));
  wire mode_w4a8 = W4A8_ONLY ||
                   ((dtype_i == NPU_DTYPE_INT8) && w4a8_i);
  wire mode_int8 = !W4A8_ONLY &&
                   (dtype_i == NPU_DTYPE_INT8) && !w4a8_i;
  wire mode_int16 = !W4A8_ONLY && (dtype_i == NPU_DTYPE_INT16);

  /* Eight shared 4x8 cells form the supported products. W4A8 maps one full
   * activation byte by one weight nibble per cell; INT8 maps each signed byte
   * product to its low/high activation-nibble pair; INT16 maps each 16x16
   * product to four activation nibbles by two weight bytes. */
  for (genvar mul_idx = 0; mul_idx < 8; mul_idx++) begin : g_mul4x8
    localparam integer GROUP = mul_idx / 2;
    localparam integer HALF = mul_idx % 2;
    localparam integer W4A8_A_BYTE = (GROUP < 2)
      ? (GROUP*2 + HALF) : (GROUP*2 + HALF);
    localparam integer W4A8_B_NIBBLE = GROUP*2 + HALF;
    wire [3:0] w4a8_weight = operand_b_i[W4A8_B_NIBBLE*4 +: 4];
    wire [7:0] w4a8_activation = operand_a_i[W4A8_A_BYTE*8 +: 8];
    wire [3:0] int8_activation = operand_a_i[GROUP*8 + HALF*4 +: 4];
    wire [7:0] int8_weight = w6a8_i
      ? {{2{operand_b_i[GROUP*8+5]}}, operand_b_i[GROUP*8 +: 6]}
      : operand_b_i[GROUP*8 +: 8];
    localparam integer I16_A_NIBBLE = (GROUP/2)*2 + HALF;
    wire [3:0] int16_activation = operand_a_i[I16_A_NIBBLE*4 +: 4];
    wire [7:0] int16_weight = operand_b_i[(GROUP%2)*8 +: 8];
    logic [3:0] selected_a;
    logic [7:0] selected_b;
    logic selected_a_signed;
    logic selected_b_signed;
    always @* begin
      selected_a = 4'd0;
      selected_b = 8'd0;
      if (mode_w4a8) begin
        selected_a = w4a8_weight;
        selected_b = w4a8_activation;
      end else if (mode_int8) begin
        selected_a = int8_activation;
        selected_b = int8_weight;
      end else if (mode_int16) begin
        selected_a = int16_activation;
        selected_b = int16_weight;
      end
    end
    assign selected_a_signed =
      mode_w4a8 ||
      (mode_int8 && (HALF == 1)) ||
      (mode_int16 && (I16_A_NIBBLE == 3));
    assign selected_b_signed =
      mode_w4a8 || mode_int8 ||
      (mode_int16 && ((GROUP % 2) == 1));

    assign mul_a[mul_idx] = selected_a;
    assign mul_b[mul_idx] = selected_b;
    assign mul_a_signed[mul_idx] = selected_a_signed;
    assign mul_b_signed[mul_idx] = selected_b_signed;
    assign product_signed[mul_idx] = selected_a_signed || selected_b_signed;

    npu_matrix_base_mul4x8 #(
      .FPGA_DSP_ENABLE(1'b1)
    ) u_mul4x8 (
      .a_i(mul_a[mul_idx]),
      .b_i(mul_b[mul_idx]),
      .a_signed_i(mul_a_signed[mul_idx]),
      .b_signed_i(mul_b_signed[mul_idx]),
      .product_o(product_comb[mul_idx])
    );
  end

  /* Register the eight shared 4x8 cell products before the dtype-specific
   * reduction tree.  The old boundary followed the complete reduction and
   * left multiply, sign selection and partial-product addition in one cycle.
   * Moving the same one-cycle boundary here keeps II=1 and the externally
   * visible product latency while splitting that long cone for synthesis. */
  always @* begin
    product_tree_dtype = W4A8_ONLY ? NPU_DTYPE_INT8 : decoded_dtype;
      product_tree_w4a8 = W4A8_ONLY || w4a8_i;
    term_dtype = W4A8_ONLY ? NPU_DTYPE_INT8 : decoded_dtype;
    term_w4a8 = W4A8_ONLY || w4a8_i;
    for (integer index = 0; index < 8; index++) begin
      active_product[index] = product_comb[index];
      active_product_signed[index] = product_signed[index];
    end
    if (PIPELINED_PRODUCT) begin
      product_tree_dtype = product_dtype_q;
      product_tree_w4a8 = product_w4a8_q;
      if (!PAIR_REDUCE_PIPE) begin
        term_dtype = product_tree_dtype;
        term_w4a8 = product_tree_w4a8;
        for (integer index = 0; index < 8; index++) begin
          active_product[index] = product_q[index];
          active_product_signed[index] = product_signed_q[index];
        end
      end
    end
  end

  /* Each pair of 4x8 cells forms a group partial. INT8/INT16 use the second
   * cell for the upper activation nibble; W4A8 uses both for adjacent dot
   * products. */
  always @* begin
    for (integer group = 0; group < 4; group++) begin
      for (integer digit = 0; digit < 4; digit++)
        group_term_comb[group][digit] = 17'sd0;
      group_sum_comb[group] = 17'sd0;
    end

    for (integer group = 0; group < 4; group++) begin
      if (term_w4a8) begin
        group_term_comb[group][0] =
          $signed({{5{active_product[group*2][11]}},
                   active_product[group*2]});
        group_term_comb[group][1] =
          $signed({{5{active_product[group*2+1][11]}},
                   active_product[group*2+1]});
      end else if (term_dtype == NPU_DTYPE_INT8) begin
        group_term_comb[group][0] =
          $signed({{5{active_product[group*2][11]}},
                   active_product[group*2]});
        group_term_comb[group][1] =
          $signed({active_product[group*2+1][11],
                   active_product[group*2+1], 4'd0});
      end else begin
        if (active_product_signed[group*2])
          group_term_comb[group][0] =
            $signed({{5{active_product[group*2][11]}},
                     active_product[group*2]});
        else
          group_term_comb[group][0] =
            $signed({5'd0, active_product[group*2]});
        if (active_product_signed[group*2+1])
          group_term_comb[group][1] =
            $signed({active_product[group*2+1][11],
                     active_product[group*2+1], 4'd0});
        else
          group_term_comb[group][1] =
            $signed({1'b0, active_product[group*2+1], 4'd0});
      end
      if (PAIR_REDUCE_PIPE)
        group_sum_comb[group] = group_pair01_q[group] + group_pair23_q[group];
      else
        group_sum_comb[group] =
          (group_term_comb[group][0] + group_term_comb[group][1]) +
          (group_term_comb[group][2] + group_term_comb[group][3]);
    end
  end

  /* Pack the per-cycle contribution into two signed accumulator lanes. */
  always @* begin
    int8_lane_sum_comb[0] = 18'sd0;
    int8_lane_sum_comb[1] = 18'sd0;
    int8_combined_contribution = 19'sd0;
    int16_cross_sum_comb = 18'sd0;
    int16_product_comb = 32'sd0;
    contribution_comb = 64'd0;

    case (product_tree_dtype)
      NPU_DTYPE_INT8: begin
        int8_lane_sum_comb[0] =
          $signed({group_sum_comb[0][16], group_sum_comb[0]}) +
          $signed({group_sum_comb[1][16], group_sum_comb[1]});
        int8_lane_sum_comb[1] =
          $signed({group_sum_comb[2][16], group_sum_comb[2]}) +
          $signed({group_sum_comb[3][16], group_sum_comb[3]});
        int8_combined_contribution =
          $signed({int8_lane_sum_comb[0][17], int8_lane_sum_comb[0]}) +
          $signed({int8_lane_sum_comb[1][17], int8_lane_sum_comb[1]});
        if (W4A8_ONLY) begin
          contribution_comb[23:0] =
            {{6{int8_lane_sum_comb[0][17]}}, int8_lane_sum_comb[0]};
          contribution_comb[47:24] =
            {{6{int8_lane_sum_comb[1][17]}}, int8_lane_sum_comb[1]};
        end else begin
          contribution_comb =
            {{45{int8_combined_contribution[18]}},
             int8_combined_contribution};
        end
      end
      NPU_DTYPE_INT4: contribution_comb = 64'd0;
      default: begin
        int16_cross_sum_comb =
          $signed({group_sum_comb[1][16], group_sum_comb[1]}) +
          $signed({group_sum_comb[2][16], group_sum_comb[2]});
        int16_product_comb = 32'(
          $signed({17'd0, group_sum_comb[0]}) +
          ($signed({{16{int16_cross_sum_comb[17]}},
                    int16_cross_sum_comb}) <<< 8) +
          ($signed({{17{group_sum_comb[3][16]}},
                    group_sum_comb[3]}) <<< 16));
        contribution_comb =
          {{32{int16_product_comb[31]}}, int16_product_comb};
      end
    endcase
  end

  always @* begin
    w4a8_folded_contribution = $signed(contribution_comb[23:0]) +
                               $signed(contribution_comb[47:24]);
    if (PIPELINED_PRODUCT) begin
      if (COMPACT_W4A8_CONTEXTS)
        active_contribution = {{(ACCUM_STATE_BITS-25){w4a8_folded_contribution[24]}},
                               w4a8_folded_contribution};
      else
        active_contribution = contribution_comb[ACCUM_STATE_BITS-1:0];
      active_dtype = W4A8_ONLY ? NPU_DTYPE_INT8 : product_dtype_q;
      if (!W4A8_ONLY && active_dtype == NPU_DTYPE_INT8)
        active_dtype = NPU_DTYPE_INT16;
      active_context = product_context_q;
      accumulation_step = product_valid_q && dtype_supported;
    end else begin
      if (COMPACT_W4A8_CONTEXTS)
        active_contribution = {{(ACCUM_STATE_BITS-25){w4a8_folded_contribution[24]}},
                               w4a8_folded_contribution};
      else
        active_contribution = contribution_comb[ACCUM_STATE_BITS-1:0];
      active_dtype = decoded_dtype;
      if (!W4A8_ONLY && active_dtype == NPU_DTYPE_INT8)
        active_dtype = NPU_DTYPE_INT16;
      active_context = accum_control_context_i;
      accumulation_step = step_valid_i && dtype_supported;
    end
  end

  generate
    if ((ACCUM_CONTEXTS == 64) && PIPELINED_PRODUCT) begin : g_phase_bram_accum
      logic [CONTEXT_WORD_BITS-1:0] bank_a_data_q [0:3];
      logic [CONTEXT_WORD_BITS-1:0] bank_b_data_q [0:3];
      logic [CONTEXT_WORD_BITS-1:0] bank_last_write_q [0:3];
      logic signed [47:0] bank_a_seed [0:3];
      logic signed [47:0] bank_b_seed [0:3];
      logic [CONTEXT_WORD_BITS-1:0] bank_load_word [0:3];
      logic [CONTEXT_WORD_BITS-1:0] bank_shift_word [0:3];
      logic [CONTEXT_WORD_BITS-1:0] bank_write_word [0:3];
      logic [15:0] bank_valid_q [0:3];
      logic [3:0] bank_last_write_valid_q;
      logic [3:0] bank_a_valid_q;
      logic [3:0] bank_b_valid_q;
      logic [3:0] bank_a_read_slot_q [0:3];
      logic [3:0] bank_last_write_slot_q [0:3];
      logic [CONTEXT_WORD_BITS-1:0] bank_a_selected_data [0:3];
      logic [3:0] bank_b_read;
      logic [3:0] bank_b_write;
      logic [3:0] bank_b_load;
      logic [3:0] bank_b_shift;
      logic [3:0] output_read_slot;
      logic [3:0] input_read_slot;

      assign write_context_bank = accum_control_context_i[5:4];
      assign write_context_slot = accum_control_context_i[3:0];
      assign active_context_bank = active_context[5:4];
      assign active_context_slot = active_context[3:0];
      assign output_read_slot = accum_read_context_i[3:0];
      assign input_read_slot = accum_control_context_i[3:0];
      assign bank_b_load = {4{accum_load_i}} &
        (4'b0001 << write_context_bank);
      assign bank_b_shift = {4{output_shift_i}} &
        (4'b0001 << write_context_bank);
      assign bank_b_write = {4{product_valid_q}} &
        (4'b0001 << active_context_bank);
      assign bank_b_read = {4{step_valid_i}} &
        (4'b0001 << accum_control_context_i[5:4]);

      for (genvar bank = 0; bank < 4; bank++) begin : g_context_bank
        logic bank_b_en;
        logic bank_b_we;
        logic [3:0] bank_b_addr;
        logic [CONTEXT_WORD_BITS-1:0] bank_b_din;

        if (COMPACT_W4A8_CONTEXTS) begin : g_compact_seed
          assign bank_a_seed[bank] = 48'sd0;
          assign bank_b_seed[bank] = 48'sd0;
          assign bank_load_word[bank] =
            {{(ACCUM_STATE_BITS-32){accum_load_value_i[31]}},
             accum_load_value_i[31:0]};
          assign bank_shift_word[bank] =
            {{(ACCUM_STATE_BITS-32){output_shift_value_i[31]}},
             output_shift_value_i[31:0]};
          assign bank_write_word[bank] = lane_accum_sum;
        end else if (FOLDED_GENERIC_SEED) begin : g_folded_seed
          assign bank_a_seed[bank] = 48'sd0;
          assign bank_b_seed[bank] = 48'sd0;
          assign bank_load_word[bank] =
            {{(ACCUM_STATE_BITS-48){accum_load_value_i[47]}},
             accum_load_value_i};
          assign bank_shift_word[bank] =
            {{(ACCUM_STATE_BITS-48){output_shift_value_i[47]}},
             output_shift_value_i};
          assign bank_write_word[bank] = lane_accum_sum;
        end else begin : g_seed_field
          assign bank_a_seed[bank] = {{(48-SEED_BITS){
              bank_a_selected_data[bank][CONTEXT_WORD_BITS-1]}},
              bank_a_selected_data[bank][CONTEXT_WORD_BITS-1:ACCUM_STATE_BITS]};
          assign bank_b_seed[bank] = {{(48-SEED_BITS){
              bank_b_data_q[bank][CONTEXT_WORD_BITS-1]}},
              bank_b_data_q[bank][CONTEXT_WORD_BITS-1:ACCUM_STATE_BITS]};
          assign bank_load_word[bank] = {
            accum_load_value_i[SEED_BITS-1:0], {ACCUM_STATE_BITS{1'b0}}};
          assign bank_shift_word[bank] = {
            output_shift_value_i[SEED_BITS-1:0], {ACCUM_STATE_BITS{1'b0}}};
          assign bank_write_word[bank] = {
            active_seed[SEED_BITS-1:0], lane_accum_sum};
        end

        always @* begin
          bank_b_en = 1'b0;
          bank_b_we = 1'b0;
          bank_b_addr = input_read_slot;
          bank_b_din = '0;
          if (bank_b_load[bank]) begin
            bank_b_en = 1'b1;
            bank_b_we = 1'b1;
            bank_b_addr = write_context_slot;
            bank_b_din = bank_load_word[bank];
          end else if (bank_b_shift[bank]) begin
            bank_b_en = 1'b1;
            bank_b_we = 1'b1;
            bank_b_addr = write_context_slot;
            bank_b_din = bank_shift_word[bank];
          end else if (bank_b_write[bank]) begin
            bank_b_en = 1'b1;
            bank_b_we = 1'b1;
            bank_b_addr = active_context_slot;
            bank_b_din = bank_write_word[bank];
          end else if (bank_b_read[bank]) begin
            bank_b_en = 1'b1;
            bank_b_addr = input_read_slot;
          end
        end

        npu_matrix_pe_context_ram #(
          .WIDTH(CONTEXT_WORD_BITS), .DEPTH(16), .ADDR_W(4)
        ) u_context_ram (
          .clk_i(clk_i),
          .a_en_i(1'b1),
          .a_addr_i(output_read_slot),
          .a_data_o(bank_a_data_q[bank]),
          .b_en_i(bank_b_en && !accum_clear_i),
          .b_we_i(bank_b_we),
          .b_addr_i(bank_b_addr),
          .b_data_i(bank_b_din),
          .b_data_o(bank_b_data_q[bank])
        );

        always_ff @(posedge clk_i or negedge reset_n) begin
          if (!reset_n) begin
            bank_valid_q[bank] <= 16'd0;
            bank_a_valid_q[bank] <= 1'b0;
            bank_b_valid_q[bank] <= 1'b0;
            bank_last_write_valid_q[bank] <= 1'b0;
            bank_a_read_slot_q[bank] <= 4'd0;
            bank_last_write_slot_q[bank] <= 4'd0;
            bank_last_write_q[bank] <= '0;
          end else if (accum_clear_i) begin
            bank_valid_q[bank] <= 16'd0;
            bank_a_valid_q[bank] <= 1'b0;
            bank_b_valid_q[bank] <= 1'b0;
            bank_last_write_valid_q[bank] <= 1'b0;
            bank_a_read_slot_q[bank] <= 4'd0;
          end else begin
            bank_a_read_slot_q[bank] <= output_read_slot;
            bank_a_valid_q[bank] <= bank_valid_q[bank][output_read_slot];
            if (bank_b_en && bank_b_we) begin
              bank_last_write_valid_q[bank] <= 1'b1;
              bank_last_write_slot_q[bank] <= bank_b_addr;
              bank_last_write_q[bank] <= bank_b_din;
            end
            if (bank_b_load[bank] || bank_b_shift[bank]) begin
              bank_valid_q[bank][write_context_slot] <= 1'b1;
              bank_b_valid_q[bank] <= 1'b0;
            end else if (bank_b_write[bank]) begin
              bank_valid_q[bank][active_context_slot] <= 1'b1;
              bank_b_valid_q[bank] <= bank_valid_q[bank][active_context_slot];
            end else if (bank_b_read[bank]) begin
              bank_b_valid_q[bank] <= bank_valid_q[bank][input_read_slot];
            end
          end
        end
      end

      always @* begin
        for (integer bank = 0; bank < 4; bank++) begin
          if (bank_last_write_valid_q[bank] &&
              bank_last_write_slot_q[bank] == bank_a_read_slot_q[bank])
            bank_a_selected_data[bank] = bank_last_write_q[bank];
          else if (bank_a_valid_q[bank])
            bank_a_selected_data[bank] = bank_a_data_q[bank];
          else
            bank_a_selected_data[bank] = '0;
        end
        if (COMPACT_W4A8_CONTEXTS) begin
          read_lane_accum = expand_accumulator_lanes(
            bank_a_selected_data[0][ACCUM_STATE_BITS-1:0]);
          read_alt_lane_accum = expand_accumulator_lanes(
            bank_a_selected_data[1][ACCUM_STATE_BITS-1:0]);
          read_third_lane_accum = expand_accumulator_lanes(
            bank_a_selected_data[2][ACCUM_STATE_BITS-1:0]);
          read_fourth_lane_accum = expand_accumulator_lanes(
            bank_a_selected_data[3][ACCUM_STATE_BITS-1:0]);
          read_seed = bank_a_seed[0];
          read_alt_seed = bank_a_seed[1];
          read_third_seed = bank_a_seed[2];
          read_fourth_seed = bank_a_seed[3];
          active_lane_accum = bank_b_valid_q[active_context_bank]
            ? bank_b_data_q[active_context_bank][ACCUM_STATE_BITS-1:0] : '0;
          active_seed = bank_b_valid_q[active_context_bank]
            ? bank_b_seed[active_context_bank] : 48'sd0;
        end else begin
          read_lane_accum = expand_accumulator_lanes(
            bank_a_selected_data[0][ACCUM_STATE_BITS-1:0]);
          read_alt_lane_accum = expand_accumulator_lanes(
            bank_a_selected_data[1][ACCUM_STATE_BITS-1:0]);
          read_third_lane_accum = expand_accumulator_lanes(
            bank_a_selected_data[2][ACCUM_STATE_BITS-1:0]);
          read_fourth_lane_accum = expand_accumulator_lanes(
            bank_a_selected_data[3][ACCUM_STATE_BITS-1:0]);
          read_seed = bank_a_seed[0];
          read_alt_seed = bank_a_seed[1];
          read_third_seed = bank_a_seed[2];
          read_fourth_seed = bank_a_seed[3];
          active_lane_accum = bank_b_valid_q[active_context_bank]
            ? bank_b_data_q[active_context_bank][ACCUM_STATE_BITS-1:0] : '0;
          active_seed = bank_b_valid_q[active_context_bank]
            ? bank_b_seed[active_context_bank] : 48'sd0;
        end
      end
    end else if (ACCUM_CONTEXTS == 64) begin : g_phase_banked_accum_reads
      assign write_context_bank = accum_control_context_i[5:4];
      assign write_context_slot = accum_control_context_i[3:0];
      assign active_context_bank = active_context[5:4];
      assign active_context_slot = active_context[3:0];
      assign active_lane_accum = lane_accum_q[
        active_context_bank][active_context_slot];
      assign active_seed = seed_q[
        active_context_bank][active_context_slot];
      assign read_lane_accum = expand_accumulator_lanes(
        lane_accum_q[accum_read_context_i[5:4]][accum_read_context_i[3:0]]);
      assign read_alt_lane_accum = expand_accumulator_lanes(
        lane_accum_q[accum_read_alt_context_i[5:4]][accum_read_alt_context_i[3:0]]);
      assign read_third_lane_accum = expand_accumulator_lanes(
        lane_accum_q[accum_read_third_context_i[5:4]][accum_read_third_context_i[3:0]]);
      assign read_fourth_lane_accum = expand_accumulator_lanes(
        lane_accum_q[accum_read_fourth_context_i[5:4]][accum_read_fourth_context_i[3:0]]);
      assign read_seed = seed_q[
        accum_read_context_i[5:4]][accum_read_context_i[3:0]];
      assign read_alt_seed = seed_q[
        accum_read_alt_context_i[5:4]][accum_read_alt_context_i[3:0]];
      assign read_third_seed = seed_q[accum_read_third_context_i[5:4]]
                                   [accum_read_third_context_i[3:0]];
      assign read_fourth_seed = seed_q[accum_read_fourth_context_i[5:4]]
                                    [accum_read_fourth_context_i[3:0]];
    end else begin : g_single_bank_accum_reads
      assign write_context_bank = '0;
      assign write_context_slot = accum_control_context_i;
      assign active_context_bank = '0;
      assign active_context_slot = active_context;
      assign active_lane_accum = lane_accum_q[0][active_context];
      assign read_lane_accum = expand_accumulator_lanes(
        lane_accum_q[0][accum_read_context_i]);
      assign read_alt_lane_accum = expand_accumulator_lanes(
        lane_accum_q[0][accum_read_alt_context_i]);
      assign read_third_lane_accum = expand_accumulator_lanes(
        lane_accum_q[0][accum_read_third_context_i]);
      assign read_fourth_lane_accum = expand_accumulator_lanes(
        lane_accum_q[0][accum_read_fourth_context_i]);
      assign read_seed = seed_q[0][accum_read_context_i];
      assign read_alt_seed = seed_q[0][accum_read_alt_context_i];
      assign read_third_seed = seed_q[0][accum_read_third_context_i];
      assign read_fourth_seed = seed_q[0][accum_read_fourth_context_i];
      assign active_seed = seed_q[active_context_bank][active_context_slot];
      assign active_lane_accum = lane_accum_q[
        active_context_bank][active_context_slot];
    end
  endgenerate

  generate
    if (COMPACT_W4A8_CONTEXTS) begin : g_compact_w4a8_accum_adder
      assign lane_accum_sum = active_lane_accum + active_contribution;
    end else if (W4A8_ONLY) begin : g_w4a8_accum_adder
      assign lane_accum_sum[23:0] =
        active_lane_accum[23:0] + active_contribution[23:0];
      assign lane_accum_sum[47:24] =
        active_lane_accum[47:24] + active_contribution[47:24];
    end else if (FOLDED_GENERIC_SEED) begin : g_public_width_accum_adder
      assign lane_accum_sum = active_lane_accum + active_contribution;
    end else begin : g_generic_accum_adder
      npu_matrix_segmented_adder64 u_accum_adder (
        .dtype_i(active_dtype),
        .a_i(active_lane_accum),
        .b_i(active_contribution),
        .sum_o(lane_accum_sum)
      );
    end
  endgenerate

  /* Normalize the private segmented state only at the result boundary, then
   * add the independent old-C seed. */
  always @* begin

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
    case (decoded_dtype)
      NPU_DTYPE_INT8: begin
        if (COMPACT_W4A8_CONTEXTS) begin
          normalized_value = read_lane_accum[47:0];
          alt_normalized_value = read_alt_lane_accum[47:0];
          third_normalized_value = read_third_lane_accum[47:0];
          fourth_normalized_value = read_fourth_lane_accum[47:0];
        end else if (W4A8_ONLY) begin
          normalized_value = read_seed +
            {{15{int8_total[32]}}, int8_total};
          alt_normalized_value = read_alt_seed +
            {{15{alt_int8_total[32]}}, alt_int8_total};
          third_normalized_value = read_third_seed +
            {{15{third_int8_total[32]}}, third_int8_total};
          fourth_normalized_value = read_fourth_seed +
            {{15{fourth_int8_total[32]}}, fourth_int8_total};
        end else begin
          normalized_value = read_seed + read_lane_accum[47:0];
          alt_normalized_value = read_alt_seed + read_alt_lane_accum[47:0];
          third_normalized_value = read_third_seed +
            read_third_lane_accum[47:0];
          fourth_normalized_value = read_fourth_seed +
            read_fourth_lane_accum[47:0];
        end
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

  generate
    if ((ACCUM_CONTEXTS == 64) && PIPELINED_PRODUCT) begin : g_bram_product_state
      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n) begin
          product_dtype_q <= NPU_DTYPE_INT8;
          product_w4a8_q <= 1'b0;
          product_context_q <= '0;
          product_valid_q <= 1'b0;
        end else if (accum_clear_i || accum_load_i || output_shift_i) begin
          product_valid_q <= 1'b0;
        end else begin
          product_valid_q <= step_valid_i && dtype_supported;
          if (step_valid_i && dtype_supported) begin
            product_dtype_q <= decoded_dtype;
            product_w4a8_q <= w4a8_i;
            product_context_q <= accum_control_context_i;
          end
        end
      end

      /* The product payload is protected by product_valid_q and has no reset
       * value. Keep it out of the asynchronously reset control process so
       * synthesis does not infer ambiguous set/reset behavior for these bits.
       */
      always_ff @(posedge clk_i) begin
        if (reset_n && !accum_clear_i && !accum_load_i && !output_shift_i &&
            step_valid_i) begin
          for (integer group = 0; group < 4; group++) begin
            group_pair01_q[group] <= group_term_comb[group][0] +
              group_term_comb[group][1];
            group_pair23_q[group] <= group_term_comb[group][2] +
              group_term_comb[group][3];
          end
        end
      end
    end else begin : g_register_context_state
      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n) begin
          for (integer bank = 0; bank < ACCUM_CONTEXT_BANKS; bank++)
            for (integer ctx = 0; ctx < ACCUM_CONTEXTS_PER_BANK; ctx++) begin
              lane_accum_q[bank][ctx] <= 64'd0;
              seed_q[bank][ctx] <= 48'sd0;
            end
          product_dtype_q <= NPU_DTYPE_INT8;
          product_w4a8_q <= 1'b0;
          product_context_q <= '0;
          product_valid_q <= 1'b0;
        end else if (accum_clear_i) begin
          for (integer bank = 0; bank < ACCUM_CONTEXT_BANKS; bank++)
            for (integer ctx = 0; ctx < ACCUM_CONTEXTS_PER_BANK; ctx++) begin
              lane_accum_q[bank][ctx] <= 64'd0;
              seed_q[bank][ctx] <= 48'sd0;
            end
          product_valid_q <= 1'b0;
        end else if (accum_load_i) begin
          lane_accum_q[write_context_bank][write_context_slot] <= 64'd0;
          seed_q[write_context_bank][write_context_slot] <=
            accum_load_value_i[SEED_BITS-1:0];
          product_valid_q <= 1'b0;
        end else if (output_shift_i) begin
          lane_accum_q[write_context_bank][write_context_slot] <= 64'd0;
          seed_q[write_context_bank][write_context_slot] <=
            output_shift_value_i[SEED_BITS-1:0];
          product_valid_q <= 1'b0;
        end else begin
          if (PIPELINED_PRODUCT) begin
            product_valid_q <= step_valid_i && dtype_supported;
            if (step_valid_i && dtype_supported) begin
              for (integer index = 0; index < 8; index++) begin
                product_q[index] <= product_comb[index];
                product_signed_q[index] <= product_signed[index];
              end
              product_dtype_q <= decoded_dtype;
              product_w4a8_q <= w4a8_i;
              product_context_q <= accum_control_context_i;
            end
          end else begin
            product_valid_q <= 1'b0;
          end

          if (accumulation_step)
            lane_accum_q[active_context_bank][active_context_slot] <= lane_accum_sum;
        end
      end
    end
  endgenerate

  assign pipeline_pending_o = PIPELINED_PRODUCT && product_valid_q;

endmodule

module npu_matrix_pe_context_ram #(
  parameter int unsigned WIDTH = 112,
  parameter int unsigned DEPTH = 16,
  parameter int unsigned ADDR_W = 4
) (
  input logic clk_i,
  input logic a_en_i,
  input logic [ADDR_W-1:0] a_addr_i,
  output logic [WIDTH-1:0] a_data_o,
  input logic b_en_i,
  input logic b_we_i,
  input logic [ADDR_W-1:0] b_addr_i,
  input logic [WIDTH-1:0] b_data_i,
  output logic [WIDTH-1:0] b_data_o
);
  (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];

  always_ff @(posedge clk_i) begin
    if (a_en_i)
      a_data_o <= mem[a_addr_i];
  end

  always_ff @(posedge clk_i) begin
    if (b_en_i) begin
      if (b_we_i)
        mem[b_addr_i] <= b_data_i;
      else
        b_data_o <= mem[b_addr_i];
    end
  end
endmodule
