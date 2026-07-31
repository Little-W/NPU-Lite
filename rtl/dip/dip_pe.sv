module dip_pe (
  input  logic               clk_i,
  input  logic               reset_n,
  input  logic [1:0]         mode_i,

  input  logic               wshift_i,
  input  logic               pe_en_i,
  input  logic               mul_en_i,
  input  logic               reassemble_en_i,
  input  logic               reduce_en_i,
  input  logic               adder_en_i,

  input  logic signed [15:0] data_i,
  input  logic signed [15:0] data_neighbor_i,
  input  logic signed [15:0] weight_i,
  input  logic signed [63:0] psum_i,

  output logic signed [15:0] data_o,
  output logic signed [15:0] weight_o,
  output logic signed [63:0] psum_o,
  output logic               contribution_valid_o,
  output logic               ready_o
);

  localparam logic [1:0] MODE_INT16 = 2'b00;
  localparam logic [1:0] MODE_INT8  = 2'b01;

  logic signed [15:0] data_q;
  logic        [1:0]  data_mode_q;
  logic signed [15:0] weight_q [0:1];
  // INT8 keeps two 24-bit lanes. INT16 uses a DSP-backed 40-bit adder below.
  logic signed [47:0] psum_q;
  (* use_dsp = "yes" *) logic signed [39:0] int16_accum_q;

  logic [31:0] weight_bank;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [63:0] contribution_from_dot;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [1:0]  contribution_mode_from_dot;
  logic [1:0]  sanitized_mode;
  logic        requested_mode_valid;

  always_comb begin
    requested_mode_valid = 1'b1;
    case (mode_i)
      MODE_INT8: sanitized_mode = MODE_INT8;
      MODE_INT16: sanitized_mode = MODE_INT16;
      default: begin
        sanitized_mode = MODE_INT16;
        requested_mode_valid = 1'b0;
      end
    endcase
  end

  assign weight_bank = {weight_q[1], weight_q[0]};

  dip_simd_dot_product u_simd_dot_product (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .mul_en_i(mul_en_i),
    .reassemble_en_i(reassemble_en_i),
    .reduce_en_i(reduce_en_i),
    .mode_i(data_mode_q),
    .data_i(data_q),
    .data_neighbor_i(data_neighbor_i),
    .weight_bank_i(weight_bank),
    .psum_i(psum_i),
    .contribution_o(contribution_from_dot),
    .contribution_mode_o(contribution_mode_from_dot),
    .contribution_valid_o(contribution_valid_o),
    .ready_o(ready_o)
  );

  assign data_o = data_q;
  always_comb begin
    psum_o = 64'sd0;
    case (data_mode_q)
      MODE_INT16:
        psum_o = {{24{int16_accum_q[39]}}, int16_accum_q};
      MODE_INT8: begin
        psum_o[31:0] = {{8{psum_q[23]}}, psum_q[23:0]};
        psum_o[63:32] = {{8{psum_q[47]}}, psum_q[47:24]};
      end
      default: begin end
    endcase
  end

  always_comb begin
    if (!requested_mode_valid)
      weight_o = 16'sd0;
    else
      case (sanitized_mode)
        MODE_INT8: weight_o = weight_q[1];
        MODE_INT16: weight_o = weight_q[0];
        default: weight_o = 16'sd0;
      endcase
  end

  always_ff @(posedge clk_i) begin
    if (wshift_i && requested_mode_valid) begin
      weight_q[0] <= weight_i;
      case (sanitized_mode)
        MODE_INT8:
          weight_q[1] <= weight_q[0];
        default: begin
        end
      endcase
    end

    if (pe_en_i && requested_mode_valid) begin
      data_q <= data_i;
      data_mode_q <= sanitized_mode;
    end

    if (adder_en_i) begin
      case (contribution_mode_from_dot)
        MODE_INT16:
          int16_accum_q <= $signed(psum_i[39:0]) +
                           $signed(contribution_from_dot[39:0]);
        MODE_INT8: begin
          psum_q[23:0] <= $signed(psum_i[23:0]) +
                          $signed(contribution_from_dot[23:0]);
          psum_q[47:24] <= $signed(psum_i[55:32]) +
                           $signed(contribution_from_dot[55:32]);
        end
        default: begin end
      endcase
    end
  end

endmodule
