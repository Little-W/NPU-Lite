/*
 * Shared arithmetic element for the 16-PE Matrix/Vector array.
 *
 * One accepted beat contains four packed INT4 pairs, two INT8 pairs, or one
 * INT16 pair.  Matrix operations sum the enabled products into the local
 * 48-bit accumulator.  Vector operations consume the registered 32-bit lane
 * products directly.  The product and contribution registers keep II=1 and
 * isolate the multiplier/short reduction paths from the accumulator carry
 * chain.  Mapping of the inferred multipliers is intentionally left to the
 * synthesis tool.
 */
module npu_matrix_vector_pe (
  input  logic                 clk_i,
  input  logic                 reset_n,
  input  logic                 clear_i,
  input  logic                 load_i,
  input  logic signed [47:0]   load_value_i,
  input  logic                 step_valid_i,
  input  logic [1:0]           dtype_i,
  input  logic [3:0]           lane_mask_i,
  input  logic [15:0]          operand_a_i,
  input  logic [15:0]          operand_b_i,
  output logic signed [47:0]   accum_o,
  output logic                 products_valid_o,
  output logic [127:0]         products_o,
  output logic                 pending_o
);
  import npu_engine_pkg::*;

  logic signed [3:0] a4 [0:3];
  logic signed [3:0] b4 [0:3];
  logic signed [7:0] product4_comb [0:3];
  logic signed [7:0] product4_q [0:3];

  logic signed [16:0] wide_a_comb [0:1];
  logic signed [16:0] wide_b_comb [0:1];
  logic signed [33:0] wide_product_comb [0:1];
  logic signed [33:0] wide_product_q [0:1];

  logic [1:0] dtype_q;
  logic [3:0] lane_mask_q;
  logic product_valid_q;
  logic contribution_valid_q;
  logic signed [47:0] contribution_comb;
  logic signed [47:0] contribution_q;

  always_comb begin
    for (integer lane = 0; lane < 4; lane = lane + 1) begin
      a4[lane] = operand_a_i[lane * 4 +: 4];
      b4[lane] = operand_b_i[lane * 4 +: 4];
      product4_comb[lane] = a4[lane] * b4[lane];
    end

    for (integer lane = 0; lane < 2; lane = lane + 1) begin
      if (dtype_i == NPU_DTYPE_INT8) begin
        wide_a_comb[lane] = {
          {9{operand_a_i[lane * 8 + 7]}},
          operand_a_i[lane * 8 +: 8]
        };
        wide_b_comb[lane] = {
          {9{operand_b_i[lane * 8 + 7]}},
          operand_b_i[lane * 8 +: 8]
        };
      end else begin
        wide_a_comb[lane] = {
          operand_a_i[15], operand_a_i
        };
        wide_b_comb[lane] = {
          operand_b_i[15], operand_b_i
        };
      end
      wide_product_comb[lane] = wide_a_comb[lane] * wide_b_comb[lane];
    end
  end

  always_comb begin
    contribution_comb = 48'sd0;
    case (dtype_q)
      NPU_DTYPE_INT4: begin
        for (integer lane = 0; lane < 4; lane = lane + 1) begin
          if (lane_mask_q[lane]) begin
            contribution_comb = contribution_comb +
              {{40{product4_q[lane][7]}}, product4_q[lane]};
          end
        end
      end
      NPU_DTYPE_INT8: begin
        if (lane_mask_q[0]) begin
          contribution_comb = contribution_comb +
            {{14{wide_product_q[0][33]}}, wide_product_q[0]};
        end
        if (lane_mask_q[1]) begin
          contribution_comb = contribution_comb +
            {{14{wide_product_q[1][33]}}, wide_product_q[1]};
        end
      end
      default: begin
        if (lane_mask_q[0]) begin
          contribution_comb =
            {{14{wide_product_q[0][33]}}, wide_product_q[0]};
        end
      end
    endcase
  end

  always_comb begin
    products_o = '0;
    case (dtype_q)
      NPU_DTYPE_INT4: begin
        for (integer lane = 0; lane < 4; lane = lane + 1) begin
          if (lane_mask_q[lane]) begin
            products_o[lane * 32 +: 32] = {
              {24{product4_q[lane][7]}}, product4_q[lane]
            };
          end
        end
      end
      NPU_DTYPE_INT8: begin
        for (integer lane = 0; lane < 2; lane = lane + 1) begin
          if (lane_mask_q[lane]) begin
            products_o[lane * 32 +: 32] = wide_product_q[lane][31:0];
          end
        end
      end
      default: begin
        if (lane_mask_q[0]) begin
          products_o[31:0] = wide_product_q[0][31:0];
        end
      end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      accum_o <= 48'sd0;
      dtype_q <= NPU_DTYPE_INT4;
      lane_mask_q <= 4'd0;
      product_valid_q <= 1'b0;
      contribution_q <= 48'sd0;
      contribution_valid_q <= 1'b0;
      for (integer lane = 0; lane < 4; lane = lane + 1) begin
        product4_q[lane] <= 8'sd0;
      end
      for (integer lane = 0; lane < 2; lane = lane + 1) begin
        wide_product_q[lane] <= 34'sd0;
      end
    end else if (clear_i) begin
      accum_o <= 48'sd0;
      product_valid_q <= 1'b0;
      contribution_valid_q <= 1'b0;
    end else if (load_i) begin
      accum_o <= load_value_i;
      product_valid_q <= 1'b0;
      contribution_valid_q <= 1'b0;
    end else begin
      product_valid_q <= step_valid_i;
      contribution_valid_q <= product_valid_q;

      if (step_valid_i) begin
        dtype_q <= dtype_i;
        lane_mask_q <= lane_mask_i;
        if (dtype_i == NPU_DTYPE_INT4) begin
          for (integer lane = 0; lane < 4; lane = lane + 1) begin
            product4_q[lane] <= product4_comb[lane];
          end
        end else begin
          for (integer lane = 0; lane < 2; lane = lane + 1) begin
            wide_product_q[lane] <= wide_product_comb[lane];
          end
        end
      end

      if (product_valid_q) begin
        contribution_q <= contribution_comb;
      end
      if (contribution_valid_q) begin
        accum_o <= accum_o + contribution_q;
      end
    end
  end

  assign products_valid_o = product_valid_q;
  assign pending_o = product_valid_q || contribution_valid_q;
endmodule
