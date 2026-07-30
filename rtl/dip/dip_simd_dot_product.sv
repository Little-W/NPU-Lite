module dip_simd_dot_product (
  input  logic        clk_i,
  input  logic        reset_n,
  input  logic        mul_en_i,
  input  logic        reassemble_en_i,
  input  logic        reduce_en_i,

  input  logic [1:0]  mode_i,
  input  logic [15:0] data_i,
  input  logic [15:0] data_neighbor_i,
  input  logic [63:0] weight_bank_i,

  output logic [63:0] contribution_o,
  output logic [1:0]  contribution_mode_o
);

  localparam logic [1:0] MODE_INT16 = 2'b00;
  localparam logic [1:0] MODE_INT8  = 2'b01;
  localparam int unsigned MULTIPLIER_COUNT = 4;

  /*
   * INT16 uses one signed multiplier and packed INT8 uses four signed
   * multipliers.  Only the four physically reachable lanes are instantiated;
   * the remaining product positions in the old digit-expanded organization
   * are not present in this implementation.
   */
  logic signed [15:0] multiplier_a [0:MULTIPLIER_COUNT-1];
  logic signed [15:0] multiplier_b [0:MULTIPLIER_COUNT-1];
  logic signed [31:0] product_comb [0:MULTIPLIER_COUNT-1];
  logic signed [31:0] product_q [0:MULTIPLIER_COUNT-1];
  logic [1:0] product_mode_q;

  logic signed [39:0] lane_sum_comb [0:3];
  logic signed [39:0] lane_sum_q [0:3];
  logic [1:0] lane_sum_mode_q;
  logic [63:0] contribution_comb;

  function automatic logic [1:0] supported_mode(
    input logic [1:0] requested_mode
  );
    case (requested_mode)
      MODE_INT8: return MODE_INT8;
      MODE_INT16: return MODE_INT16;
      default: return 2'b11;
    endcase
  endfunction

  function automatic logic signed [15:0] extend_int8(
    input logic [7:0] value
  );
    return $signed({{8{value[7]}}, value});
  endfunction

  function automatic logic signed [39:0] extend_product(
    input logic signed [31:0] value
  );
    return {{8{value[31]}}, value};
  endfunction

  always_comb begin : configure_multiplier_lanes
    logic [7:0] data_int8;
    logic [7:0] weight_int8;
    logic [1:0] lane;
    logic [1:0] data_index;

    data_int8 = 8'd0;
    weight_int8 = 8'd0;
    lane = 0;
    data_index = 0;
    for (int unsigned clear_lane = 0;
         clear_lane < MULTIPLIER_COUNT; clear_lane++) begin
      multiplier_a[clear_lane] = 16'sd0;
      multiplier_b[clear_lane] = 16'sd0;
    end

    case (mode_i)
      MODE_INT8: begin
        for (int unsigned output_lane = 0;
             output_lane < 2; output_lane++) begin
          for (int unsigned k_lane = 0;
               k_lane < 2; k_lane++) begin
            lane = 2'(output_lane * 2 + k_lane);
            data_index = 2'(k_lane + output_lane);
            if (data_index < 2)
              data_int8 = data_i[data_index * 8 +: 8];
            else
              data_int8 =
                data_neighbor_i[
                  (32'(data_index) - 32'd2) * 8 +: 8
                ];
            weight_int8 =
              weight_bank_i[
                k_lane * 16 + output_lane * 8 +: 8
              ];
            multiplier_a[lane] = extend_int8(data_int8);
            multiplier_b[lane] = extend_int8(weight_int8);
          end
        end
      end

      MODE_INT16: begin
        multiplier_a[0] = $signed(data_i);
        multiplier_b[0] = $signed(weight_bank_i[15:0]);
      end
      default: begin end
    endcase
  end

  generate
    for (genvar multiplier = 0;
         multiplier < MULTIPLIER_COUNT;
         multiplier++) begin : gen_dsp_multiplier
      (* use_dsp = "yes" *)
      logic signed [31:0] dsp_product;

      assign dsp_product =
        multiplier_a[multiplier] * multiplier_b[multiplier];
      assign product_comb[multiplier] = dsp_product;
    end
  endgenerate

  always_comb begin : add_local_k_lanes
    for (int unsigned lane = 0; lane < 4; lane++)
      lane_sum_comb[lane] = 40'sd0;

    case (product_mode_q)
      MODE_INT8: begin
        lane_sum_comb[0] =
          extend_product(product_q[0]) +
          extend_product(product_q[1]);
        lane_sum_comb[1] =
          extend_product(product_q[2]) +
          extend_product(product_q[3]);
      end

      MODE_INT16:
        lane_sum_comb[0] = extend_product(product_q[0]);
      default: begin end
    endcase
  end

  always_comb begin : pack_contribution
    contribution_comb = 64'd0;
    case (lane_sum_mode_q)
      MODE_INT8: begin
        contribution_comb[0 * 32 +: 32] =
          lane_sum_q[0][31:0];
        contribution_comb[1 * 32 +: 32] =
          lane_sum_q[1][31:0];
      end

      MODE_INT16:
        contribution_comb = {
          {32{lane_sum_q[0][31]}},
          lane_sum_q[0][31:0]
        };
      default: begin end
    endcase
  end

  /*
   * Stage 1 captures products, stage 2 adds the K lanes belonging to each
   * packed result, and stage 3 registers the contribution bus.  Payload
   * registers do not need reset values because the valid pipeline in the
   * systolic array prevents stale data from being consumed.
   */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      product_mode_q <= MODE_INT16;
      lane_sum_mode_q <= MODE_INT16;
      contribution_mode_o <= MODE_INT16;
    end else begin
      if (mul_en_i) begin
        for (int unsigned product = 0;
             product < MULTIPLIER_COUNT; product++)
          product_q[product] <= product_comb[product];
        product_mode_q <= supported_mode(mode_i);
      end

      if (reassemble_en_i) begin
        for (int unsigned lane = 0; lane < 4; lane++)
          lane_sum_q[lane] <= lane_sum_comb[lane];
        lane_sum_mode_q <= product_mode_q;
      end

      if (reduce_en_i) begin
        contribution_o <= contribution_comb;
        contribution_mode_o <= lane_sum_mode_q;
      end
    end
  end

endmodule
