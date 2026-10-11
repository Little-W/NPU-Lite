/* Direct GEMM 的 MQR1 参数检查、lane 装配和流水量化入口。 */
module npu_matrix_direct_requant_issue #(
  parameter int unsigned ROW_REQUANT_LANES = 2,
  parameter bit W4A8_ONLY = 1'b0,
  parameter bit MQR1_REQUANT_ENABLE = 1'b1
) (
  input  logic clk_i,
  input  logic reset_n,
  input  logic issue_i,
  input  logic flush_i,
  input  logic compact_row_i,
  input  logic compact_requant_i,
  input  logic ultra_compact_requant_i,
  input  logic awq_group_intermediate_i,
  input  logic [511:0] requant_header_i,
  input  logic [63:0] requant_entry_i [0:15],
  input  logic [12:0] logical_k_i,
  input  logic signed [31:0] activation_sum_i [0:15],
  input  logic signed [31:0] prior_result_i [0:15],
  input  logic [511:0] output_low_i,
  input  logic [511:0] output_high_i,
  input  logic [3:0] issue_slice_i,
  input  logic [2:0] issue_pair_i,
  input  logic [2:0] response_count_i,
  input  logic [2:0] chunk_i,
  output logic [1:0] output_dtype_o,
  output logic params_valid_o,
  output logic output_valid_o,
  output logic signed [1023:0] result_o,
  output logic [2:0] pairs_per_chunk_minus1_o,
  output logic [2:0] chunk_count_minus1_o,
  output logic [2:0] output_pair_o
);
  import npu_engine_pkg::*;

  wire [1:0] requant_output_dtype = compact_requant_i
    ? requant_entry_i[0][39:38] : requant_header_i[33:32];
  wire requant_per_output = compact_requant_i ? 1'b1 : requant_header_i[34];
  wire signed [31:0] requant_input_zero_point = compact_requant_i
    ? 32'sd0 : requant_header_i[95:64];
  wire signed [31:0] requant_output_zero_point = compact_requant_i
    ? 32'sd0 : requant_header_i[127:96];
  wire signed [31:0] requant_activation_min = compact_requant_i
    ? (requant_output_dtype == NPU_DTYPE_INT4 ? -32'sd8 :
       requant_output_dtype == NPU_DTYPE_INT8 ? -32'sd128 :
       requant_output_dtype == NPU_DTYPE_INT16 ? -32'sd32768 :
       32'sh8000_0000)
    : requant_header_i[159:128];
  wire signed [31:0] requant_activation_max = compact_requant_i
    ? (requant_output_dtype == NPU_DTYPE_INT4 ? 32'sd7 :
       requant_output_dtype == NPU_DTYPE_INT8 ? 32'sd127 :
       requant_output_dtype == NPU_DTYPE_INT16 ? 32'sd32767 :
       32'sh7fff_ffff)
    : requant_header_i[191:160];
  wire [31:0] requant_group_size = compact_requant_i
    ? {19'd0, logical_k_i} : requant_header_i[223:192];
  wire [31:0] requant_entry_count = compact_requant_i
    ? 32'd16 : requant_header_i[255:224];

  /* 量化流水只接收配置的物理 lane 数，避免综合出未使用的宽总线。 */
  logic signed [ROW_REQUANT_LANES*32-1:0] quant_accumulator;
  logic signed [ROW_REQUANT_LANES*32-1:0] quant_activation_sum;
  logic signed [ROW_REQUANT_LANES*16-1:0] quant_weight_sum;
  logic signed [ROW_REQUANT_LANES*8-1:0] quant_weight_zero_point;
  logic signed [ROW_REQUANT_LANES*32-1:0] quant_prior_result;
  logic [ROW_REQUANT_LANES*32-1:0] quant_multiplier;
  logic [ROW_REQUANT_LANES*6-1:0] quant_shift;
  logic quant_input_valid;
  assign output_dtype_o = requant_output_dtype;
  assign quant_input_valid = issue_i;

  always_comb begin
    params_valid_o =
      (compact_requant_i ||
       (requant_header_i[31:0] == 32'h3152_514d &&
        requant_header_i[63:35] == 29'd0 &&
        requant_header_i[511:288] == 224'd0 &&
        requant_header_i[287:256] == 32'd64)) &&
      requant_group_size == {19'd0, logical_k_i} &&
      ((requant_entry_count == 32'd1 && !requant_per_output) ||
       (requant_entry_count == 32'd16 && requant_per_output)) &&
      requant_input_zero_point[31:8] ==
        {24{requant_input_zero_point[7]}} &&
      (!W4A8_ONLY || requant_input_zero_point == 32'sd0) &&
      $signed(requant_activation_min) <= $signed(requant_activation_max);
    unique case (requant_output_dtype)
      NPU_DTYPE_INT4:
        if ($signed(requant_output_zero_point) < -32'sd8 ||
            $signed(requant_output_zero_point) > 32'sd7 ||
            $signed(requant_activation_min) < -32'sd8 ||
            $signed(requant_activation_max) > 32'sd7)
          params_valid_o = 1'b0;
      NPU_DTYPE_INT8:
        if ($signed(requant_output_zero_point) < -32'sd128 ||
            $signed(requant_output_zero_point) > 32'sd127 ||
            $signed(requant_activation_min) < -32'sd128 ||
            $signed(requant_activation_max) > 32'sd127)
          params_valid_o = 1'b0;
      NPU_DTYPE_INT16:
        if ($signed(requant_output_zero_point) < -32'sd32768 ||
            $signed(requant_output_zero_point) > 32'sd32767 ||
            $signed(requant_activation_min) < -32'sd32768 ||
            $signed(requant_activation_max) > 32'sd32767)
          params_valid_o = 1'b0;
      NPU_DTYPE_INT32: begin end
      default: params_valid_o = 1'b0;
    endcase
    for (integer entry_index = 0; entry_index < 16; entry_index++) begin
      if (entry_index < requant_entry_count &&
          (requant_entry_i[entry_index][31:0] == 32'd0 ||
           requant_entry_i[entry_index][31] ||
           requant_entry_i[entry_index][37:32] == 6'd0 ||
           (compact_requant_i
             ? ((!ultra_compact_requant_i &&
                 requant_entry_i[entry_index][47:44] != 4'ha) ||
                requant_entry_i[entry_index][39:38] != requant_output_dtype)
             : (requant_entry_i[entry_index][39:38] != 2'd0 ||
                requant_entry_i[entry_index][47:44] !=
                  {4{requant_entry_i[entry_index][43]}}))))
        params_valid_o = 1'b0;
    end
  end

  always_comb begin
    quant_accumulator = '0;
    quant_activation_sum = '0;
    quant_weight_sum = '0;
    quant_weight_zero_point = '0;
    quant_prior_result = '0;
    quant_multiplier = '0;
    quant_shift = '0;
    for (integer lane = 0; lane < ROW_REQUANT_LANES; lane++) begin
      if (compact_row_i) begin
        if (lane < ROW_REQUANT_LANES) begin
          quant_accumulator[lane*32 +: 32] = lane[0]
            ? output_high_i[((lane + issue_slice_i*ROW_REQUANT_LANES)/2)*32 +: 32]
            : output_low_i[((lane + issue_slice_i*ROW_REQUANT_LANES)/2)*32 +: 32];
          quant_activation_sum[lane*32 +: 32] = activation_sum_i[0];
          quant_prior_result[lane*32 +: 32] =
            prior_result_i[lane + issue_slice_i*ROW_REQUANT_LANES];
          if (requant_per_output) begin
            quant_multiplier[lane*32 +: 32] =
              requant_entry_i[lane + issue_slice_i*ROW_REQUANT_LANES][31:0];
            quant_shift[lane*6 +: 6] =
              requant_entry_i[lane + issue_slice_i*ROW_REQUANT_LANES][37:32];
            quant_weight_zero_point[lane*8 +: 8] = compact_requant_i
              ? {{4{requant_entry_i[lane + issue_slice_i*ROW_REQUANT_LANES][43]}},
                 requant_entry_i[lane + issue_slice_i*ROW_REQUANT_LANES][43:40]}
              : requant_entry_i[lane + issue_slice_i*ROW_REQUANT_LANES][47:40];
            quant_weight_sum[lane*16 +: 16] =
              requant_entry_i[lane + issue_slice_i*ROW_REQUANT_LANES][63:48];
          end else begin
            quant_multiplier[lane*32 +: 32] = requant_entry_i[0][31:0];
            quant_shift[lane*6 +: 6] = requant_entry_i[0][37:32];
            quant_weight_zero_point[lane*8 +: 8] = compact_requant_i
              ? {{4{requant_entry_i[0][43]}}, requant_entry_i[0][43:40]}
              : requant_entry_i[0][47:40];
            quant_weight_sum[lane*16 +: 16] = requant_entry_i[0][63:48];
          end
        end
      end else begin
        quant_accumulator[lane*32 +: 32] = lane[0]
          ? output_high_i[(lane/2)*32 +: 32]
          : output_low_i[(lane/2)*32 +: 32];
        quant_activation_sum[lane*32 +: 32] = activation_sum_i[lane/2];
        quant_prior_result[lane*32 +: 32] = lane/2 == 0
          ? prior_result_i[issue_pair_i*2 + {2'd0, lane[0]}] : 32'd0;
        if (requant_per_output) begin
          quant_multiplier[lane*32 +: 32] =
            requant_entry_i[issue_pair_i*2 + {2'd0, lane[0]}][31:0];
          quant_shift[lane*6 +: 6] =
            requant_entry_i[issue_pair_i*2 + {2'd0, lane[0]}][37:32];
          quant_weight_zero_point[lane*8 +: 8] = compact_requant_i
            ? {{4{requant_entry_i[issue_pair_i*2 +
                  {2'd0, lane[0]}][43]}},
               requant_entry_i[issue_pair_i*2 +
                  {2'd0, lane[0]}][43:40]}
            : requant_entry_i[issue_pair_i*2 +
                  {2'd0, lane[0]}][47:40];
          quant_weight_sum[lane*16 +: 16] =
            requant_entry_i[issue_pair_i*2 + {2'd0, lane[0]}][63:48];
        end else begin
          quant_multiplier[lane*32 +: 32] = requant_entry_i[0][31:0];
          quant_shift[lane*6 +: 6] = requant_entry_i[0][37:32];
          quant_weight_zero_point[lane*8 +: 8] = compact_requant_i
            ? {{4{requant_entry_i[0][43]}}, requant_entry_i[0][43:40]}
            : requant_entry_i[0][47:40];
          quant_weight_sum[lane*16 +: 16] = requant_entry_i[0][63:48];
        end
      end
    end

    unique case (requant_output_dtype)
      NPU_DTYPE_INT4: begin
        pairs_per_chunk_minus1_o = 3'd7;
        chunk_count_minus1_o = 3'd0;
        output_pair_o = response_count_i[2:0];
      end
      NPU_DTYPE_INT8: begin
        pairs_per_chunk_minus1_o = 3'd3;
        chunk_count_minus1_o = 3'd1;
        output_pair_o = {chunk_i[0], 2'b00} + response_count_i[2:0];
      end
      NPU_DTYPE_INT16: begin
        pairs_per_chunk_minus1_o = 3'd1;
        chunk_count_minus1_o = 3'd3;
        output_pair_o = {chunk_i[1:0], 1'b0} + response_count_i[2:0];
      end
      default: begin
        pairs_per_chunk_minus1_o = 3'd0;
        chunk_count_minus1_o = 3'd7;
        output_pair_o = chunk_i;
      end
    endcase
    if (awq_group_intermediate_i) begin
      pairs_per_chunk_minus1_o = 3'd7;
      chunk_count_minus1_o = 3'd0;
      output_pair_o = response_count_i[2:0];
    end
    if (compact_row_i) begin
      pairs_per_chunk_minus1_o = 3'd0;
      output_pair_o = 3'd0;
    end
  end

  if (!MQR1_REQUANT_ENABLE) begin : g_no_mqr1_requant
    assign output_valid_o = 1'b0;
    assign result_o = '0;
  end else begin : g_requant_result
    npu_matrix_requant_pipeline #(
      .LANES(ROW_REQUANT_LANES), .ACTIVATION_SUM_BITS(21),
      .ASSUME_ZERO_INPUT_ZERO_POINT(W4A8_ONLY),
      .ASSUME_Q31_LOW7_ZERO(1'b1)
    ) u_requant_pipeline (
      .clk_i(clk_i), .reset_n(reset_n), .flush_i(flush_i),
      .valid_i(quant_input_valid),
      .accumulator_i(quant_accumulator),
      .activation_sum_i(quant_activation_sum),
      .weight_sum_i(quant_weight_sum),
      .weight_zero_point_i(quant_weight_zero_point),
      .prior_result_i(quant_prior_result),
      .multiplier_i(quant_multiplier),
      .shift_i(quant_shift),
      .input_zero_point_i(requant_input_zero_point),
      .group_size_i(logical_k_i),
      .output_zero_point_i(requant_output_zero_point),
      .activation_min_i(requant_activation_min),
      .activation_max_i(requant_activation_max),
      .valid_o(output_valid_o),
      .result_o(result_o[ROW_REQUANT_LANES*32-1:0])
    );
    assign result_o[1023:ROW_REQUANT_LANES*32] = '0;
  end
endmodule
