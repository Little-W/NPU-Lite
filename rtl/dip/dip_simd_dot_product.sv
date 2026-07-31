/*
 * One DSP-backed multiply path is shared by the supported formats.
 * INT16 performs one product.  INT8 performs
 * two products for each output lane in four microcycles, reusing the same
 * DSP and keeping the two lanes separate in 24-bit registers.
 */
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

  logic       busy_q;
  logic [2:0] step_q;
  logic [1:0] mode_q;

  logic [15:0] int8_data_q;
  logic [7:0]  int8_neighbor_q;
  logic [15:0] int16_data_q;
  logic [15:0] int16_weight_q;
  logic signed [23:0] lane0_q;

  logic signed [15:0] mul_a;
  logic signed [15:0] mul_b;
  logic signed [23:0] mac_c;
  logic signed [31:0] product_full;
  logic signed [31:0] int16_product;
  logic signed [23:0] mac_next;
  (* use_dsp = "yes" *) logic signed [23:0] mac_q;

  // Advertise readiness in the cycle whose rising edge retires the current
  // operation. This keeps a valid source from observing a late ready pulse.
  assign ready_o = (mode_i == MODE_INT16) || !busy_q ||
                   (busy_q &&
                    (mode_q == MODE_INT16 ||
                     (mode_q == MODE_INT8 && step_q == 3'd3)));

  always_comb begin
    mul_a = 16'sd0;
    mul_b = 16'sd0;
    mac_c = 24'sd0;

    if (!busy_q && mul_en_i && mode_i == MODE_INT16) begin
      mul_a = $signed(data_i);
      mul_b = $signed(weight_bank_i[15:0]);
    end else if (busy_q && mode_q == MODE_INT16) begin
      mul_a = int16_data_q;
      mul_b = int16_weight_q;
      mac_c = 24'sd0;
    end else if (busy_q && mode_q == MODE_INT8) begin
      case (step_q)
        3'd0: begin
          mul_a = $signed({{8{int8_data_q[7]}}, int8_data_q[7:0]});
          mul_b = $signed({{8{weight_bank_i[7]}}, weight_bank_i[7:0]});
        end
        3'd1: begin
          mul_a = $signed({{8{int8_data_q[15]}}, int8_data_q[15:8]});
          mul_b = $signed({{8{weight_bank_i[23]}}, weight_bank_i[23:16]});
          mac_c = mac_q;
        end
        3'd2: begin
          mul_a = $signed({{8{int8_data_q[15]}}, int8_data_q[15:8]});
          mul_b = $signed({{8{weight_bank_i[15]}}, weight_bank_i[15:8]});
        end
        default: begin
          mul_a = $signed({{8{int8_neighbor_q[7]}}, int8_neighbor_q});
          mul_b = $signed({{8{weight_bank_i[31]}}, weight_bank_i[31:24]});
          mac_c = mac_q;
        end
      endcase
    end

    product_full = $signed(mul_a) * $signed(mul_b);
    int16_product = product_full;
    mac_next = $signed(product_full[23:0]) + $signed(mac_c);
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      busy_q <= 1'b0;
      step_q <= 3'd0;
      mode_q <= MODE_INT16;
      int8_data_q <= 16'd0;
      int8_neighbor_q <= 8'd0;
      int16_data_q <= 16'd0;
      int16_weight_q <= 16'd0;
      lane0_q <= 24'sd0;
      mac_q <= 24'sd0;
      contribution_o <= 64'd0;
      contribution_mode_o <= MODE_INT16;
      contribution_valid_o <= 1'b0;
    end else begin
      contribution_valid_o <= 1'b0;

      if (!busy_q && mul_en_i) begin
        mode_q <= mode_i;
        if (mode_i == MODE_INT8) begin
          busy_q <= 1'b1;
          step_q <= 3'd0;
          int8_data_q <= data_i;
          int8_neighbor_q <= data_neighbor_i[7:0];
          lane0_q <= 24'sd0;
        end else begin
          busy_q <= 1'b0;
          contribution_o <= {{32{int16_product[31]}}, int16_product};
          contribution_mode_o <= MODE_INT16;
          contribution_valid_o <= 1'b1;
          int16_data_q <= data_i;
          int16_weight_q <= weight_bank_i[15:0];
        end
      end else if (busy_q) begin
        mac_q <= mac_next;
        if (mode_q == MODE_INT16) begin
          contribution_o <= {{32{int16_product[31]}}, int16_product};
          contribution_mode_o <= MODE_INT16;
          contribution_valid_o <= 1'b1;
          busy_q <= 1'b0;
        end else begin
          case (step_q)
            3'd0: step_q <= 3'd1;
            3'd1: begin
              lane0_q <= mac_next[23:0];
              step_q <= 3'd2;
            end
            3'd2: step_q <= 3'd3;
            default: begin
              contribution_o <= {
                {{8{mac_next[23]}}, mac_next[23:0]},
                {{8{lane0_q[23]}}, lane0_q}
              };
              contribution_mode_o <= MODE_INT8;
              contribution_valid_o <= 1'b1;
              busy_q <= 1'b0;
            end
          endcase
        end
      end
    end
  end

  wire unused_reassemble = reassemble_en_i;
  wire unused_reduce = reduce_en_i;
  wire unused_controls = unused_reassemble ^ unused_reduce;

endmodule
/* verilator lint_on UNUSEDSIGNAL */
