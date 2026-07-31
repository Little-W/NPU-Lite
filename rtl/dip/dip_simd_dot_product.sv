/* verilator lint_off UNUSEDSIGNAL */
module dip_simd_dot_product (
  input  logic        clk_i,
  input  logic        reset_n,
  input  logic        mul_en_i,
  input  logic        reassemble_en_i,
  input  logic        reduce_en_i,
  input  logic [1:0]  mode_i,
  input  logic [15:0] data_i,
  input  logic [15:0] data_neighbor_i,
  input  logic [31:0] weight_bank_i,
  input  logic [63:0] psum_i,
  output logic [63:0] contribution_o,
  output logic [1:0]  contribution_mode_o,
  output logic        contribution_valid_o,
  output logic        ready_o
);

  localparam logic [1:0] MODE_INT16 = 2'b00;
  localparam logic [1:0] MODE_INT8  = 2'b01;

  // `product_q` is the only multiplication result register.  Operand
  // selection happens before it, which gives every PE exactly one inferred
  // multiplier while keeping INT16 inputs fully pipelined.
  logic signed [31:0] product_q;
  logic               product_valid_q;
  logic signed [15:0] product_a;
  logic signed [15:0] product_b;
  logic               issue_product;

  logic       int8_busy_q;
  logic [2:0] int8_step_q;
  logic [15:0] int8_data_q;
  logic [7:0]  int8_neighbor_q;
  logic [31:0] int8_weight_q;
  logic signed [23:0] lane0_q;
  logic signed [23:0] lane1_q;
  logic [23:0] lane0_add_o;
  logic [23:0] lane1_add_o;
  logic [6:0] lane0_carry;
  logic [6:0] lane1_carry;

  assign lane0_carry[0] = 1'b0;
  assign lane1_carry[0] = 1'b0;

  generate
    for (genvar nibble = 0; nibble < 6; nibble++) begin : gen_lane_add
      dip_base_add4 u_lane0_add (
        .a_i(lane0_q[nibble * 4 +: 4]),
        .b_i(product_q[nibble * 4 +: 4]),
        .carry_i(lane0_carry[nibble]),
        .sum_o(lane0_add_o[nibble * 4 +: 4]),
        .carry_o(lane0_carry[nibble + 1])
      );
      dip_base_add4 u_lane1_add (
        .a_i(lane1_q[nibble * 4 +: 4]),
        .b_i(product_q[nibble * 4 +: 4]),
        .carry_i(lane1_carry[nibble]),
        .sum_o(lane1_add_o[nibble * 4 +: 4]),
        .carry_o(lane1_carry[nibble + 1])
      );
    end
  endgenerate

  // An INT16 request is accepted every cycle.  INT8 occupies the multiplier
  // for its four products and exposes readiness only after its result is
  // stored, so the array retains the input row until it can advance.
  assign ready_o = (mode_i == MODE_INT16) || !int8_busy_q;

  always_comb begin
    product_a = 16'sd0;
    product_b = 16'sd0;
    issue_product = 1'b0;

    if (!int8_busy_q && mul_en_i && mode_i == MODE_INT16) begin
      product_a = $signed(data_i);
      product_b = $signed(weight_bank_i[15:0]);
      issue_product = 1'b1;
    end else if (int8_busy_q) begin
      case (int8_step_q)
        3'd0: begin
          product_a = $signed({{8{int8_data_q[7]}}, int8_data_q[7:0]});
          product_b = $signed({{8{int8_weight_q[7]}}, int8_weight_q[7:0]});
          issue_product = 1'b1;
        end
        3'd1: begin
          product_a = $signed({{8{int8_data_q[15]}}, int8_data_q[15:8]});
          product_b = $signed({{8{int8_weight_q[23]}}, int8_weight_q[23:16]});
          issue_product = 1'b1;
        end
        3'd2: begin
          product_a = $signed({{8{int8_data_q[15]}}, int8_data_q[15:8]});
          product_b = $signed({{8{int8_weight_q[15]}}, int8_weight_q[15:8]});
          issue_product = 1'b1;
        end
        3'd3: begin
          product_a = $signed({{8{int8_neighbor_q[7]}}, int8_neighbor_q});
          product_b = $signed({{8{int8_weight_q[31]}}, int8_weight_q[31:24]});
          issue_product = 1'b1;
        end
        default: begin
        end
      endcase
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      product_q <= 32'sd0;
      product_valid_q <= 1'b0;
      int8_busy_q <= 1'b0;
      int8_step_q <= 3'd0;
      int8_data_q <= 16'd0;
      int8_neighbor_q <= 8'd0;
      int8_weight_q <= 32'd0;
      lane0_q <= 24'sd0;
      lane1_q <= 24'sd0;
      contribution_o <= 64'd0;
      contribution_mode_o <= MODE_INT16;
      contribution_valid_o <= 1'b0;
    end else begin
      contribution_valid_o <= 1'b0;

      // Product capture is intentionally separate from result accumulation.
      // This prevents a multiply-add expression from causing an additional
      // DSP48E1 inference in every PE.
      if (issue_product)
        product_q <= $signed(product_a) * $signed(product_b);

      if (!int8_busy_q) begin
        product_valid_q <= issue_product;
        if (product_valid_q) begin
          contribution_o <= {{32{product_q[31]}}, product_q};
          contribution_mode_o <= MODE_INT16;
          contribution_valid_o <= 1'b1;
        end

        if (mul_en_i && mode_i == MODE_INT8) begin
          product_valid_q <= 1'b0;
          int8_busy_q <= 1'b1;
          int8_step_q <= 3'd0;
          int8_data_q <= data_i;
          int8_neighbor_q <= data_neighbor_i[7:0];
          int8_weight_q <= weight_bank_i;
          lane0_q <= 24'sd0;
          lane1_q <= 24'sd0;
        end
      end else begin
        product_valid_q <= 1'b0;
        case (int8_step_q)
          3'd0: int8_step_q <= 3'd1;
          3'd1: begin
            lane0_q <= product_q[23:0];
            int8_step_q <= 3'd2;
          end
          3'd2: begin
            lane0_q <= lane0_add_o;
            int8_step_q <= 3'd3;
          end
          3'd3: begin
            lane1_q <= product_q[23:0];
            int8_step_q <= 3'd4;
          end
          3'd4: begin
            lane1_q <= lane1_add_o;
            int8_step_q <= 3'd5;
          end
          default: begin
            contribution_o <= {
              {{8{lane1_q[23]}}, lane1_q},
              {{8{lane0_q[23]}}, lane0_q}
            };
            contribution_mode_o <= MODE_INT8;
            contribution_valid_o <= 1'b1;
            int8_busy_q <= 1'b0;
            int8_step_q <= 3'd0;
          end
        endcase
      end
    end
  end

  wire unused_controls = reassemble_en_i ^ reduce_en_i ^ psum_i[0];

endmodule
/* verilator lint_on UNUSEDSIGNAL */
