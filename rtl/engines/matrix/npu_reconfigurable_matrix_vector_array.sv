/*
 * Sixteen full-rate PEs shared by matrix and vector dot-product operations.
 *
 * The topology changes only the logical row/column mapping.  It never changes
 * the number of 4x4 multiplier leaves inside a PE:
 *   4x4  : physical PE p maps to row p/4, column p%4;
 *   2x8  : physical PE p maps to row p/8, column p%8;
 *   1x16 : physical PE p maps to row 0,   column p.
 *
 * The unique A and B roots enter independent two-entry FIFOs.  The array only
 * accepts a compute step when both heads are present; a full FIFO may replace
 * its consumed head in the same cycle.  This decouples L1 arbitration jitter
 * from the multiplier input.  Once both entries are primed, two consecutive
 * steps can run without observing L1; simultaneous pop/push sustains one step
 * per cycle whenever the producer's long-term bandwidth is also one panel per
 * cycle.
 */
module npu_reconfigurable_matrix_vector_array (
  input  logic            clk_i,
  input  logic            reset_n,

  input  logic            config_valid_i,
  input  logic [1:0]      topology_i,
  input  logic [1:0]      dtype_i,

  input  logic            operand_clear_i,
  input  logic            a_valid_i,
  output logic            a_ready_o,
  output logic            a_empty_after_o,
  input  logic            b_valid_i,
  output logic            b_ready_o,
  output logic            b_empty_after_o,
  input  logic [4*64-1:0] a_root_operands_i,
  input  logic [16*64-1:0] b_root_operands_i,

  input  logic            accum_clear_i,
  input  logic            accum_load_valid_i,
  input  logic [15:0]     accum_load_mask_i,
  input  logic [16*48-1:0] accum_load_data_i,
  input  logic            step_valid_i,
  output logic            step_ready_o,
  input  logic            a_advance_i,
  input  logic [15:0]     pe_enable_i,

  output logic [16*48-1:0] accums_o,
  output logic            pipeline_pending_o
);

  import npu_engine_pkg::*;

  localparam logic [1:0] TOPOLOGY_4X4  = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8  = 2'd1;

  logic [1:0] topology_q;
  logic [1:0] dtype_q [0:3];
  logic [4*64-1:0] a_buffer_head;
  logic [16*64-1:0] b_buffer_head;
  logic a_buffer_valid;
  logic b_buffer_valid;
  logic [15:0] pipeline_pending;
  wire step_accept = step_valid_i && step_ready_o;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      topology_q <= TOPOLOGY_4X4;
      for (integer group = 0; group < 4; group++)
        dtype_q[group] <= NPU_DTYPE_INT8;
    end else if (config_valid_i) begin
      topology_q <= topology_i;
      for (integer group = 0; group < 4; group++)
        dtype_q[group] <= dtype_i;
    end
  end

  npu_sync_fifo #(
    .WIDTH(4*64),
    .DEPTH(2)
  ) u_a_double_buffer (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(operand_clear_i),
    .s_valid_i(a_valid_i),
    .s_ready_o(a_ready_o),
    .s_data_i(a_root_operands_i),
    .m_valid_o(a_buffer_valid),
    .m_ready_i(step_accept && a_advance_i),
    .m_data_o(a_buffer_head),
    .empty_after_o(a_empty_after_o)
  );

  npu_sync_fifo #(
    .WIDTH(16*64),
    .DEPTH(2)
  ) u_b_double_buffer (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(operand_clear_i),
    .s_valid_i(b_valid_i),
    .s_ready_o(b_ready_o),
    .s_data_i(b_root_operands_i),
    .m_valid_o(b_buffer_valid),
    .m_ready_i(step_accept),
    .m_data_o(b_buffer_head),
    .empty_after_o(b_empty_after_o)
  );

  assign step_ready_o = a_buffer_valid && b_buffer_valid && !operand_clear_i;

  for (genvar pe = 0; pe < 16; pe++) begin : g_pe
    localparam integer ROW_4X4 = pe / 4;
    localparam integer COL_4X4 = pe % 4;
    localparam integer ROW_2X8 = pe / 8;
    localparam integer COL_2X8 = pe % 8;
    logic signed [47:0] accum;
    logic signed [23:0] unused_int8_accum;
    logic signed [47:0] unused_int16_accum;
    logic [63:0] operand_a;
    logic [63:0] operand_b;

    always @* begin
      operand_a = a_buffer_head[0 +: 64];
      operand_b = b_buffer_head[pe*64 +: 64];
      case (topology_q)
        TOPOLOGY_4X4: begin
          operand_a = a_buffer_head[ROW_4X4*64 +: 64];
          operand_b = b_buffer_head[COL_4X4*64 +: 64];
        end
        TOPOLOGY_2X8: begin
          operand_a = a_buffer_head[ROW_2X8*64 +: 64];
          operand_b = b_buffer_head[COL_2X8*64 +: 64];
        end
        default: begin end
      endcase
    end

    npu_matrix_outer_pe #(
      .PIPELINED_PRODUCT(1'b1)
    ) u_pe (
      .clk_i(clk_i),
      .reset_n(reset_n),
      .accum_clear_i(accum_clear_i),
      .accum_load_i(accum_load_valid_i && accum_load_mask_i[pe]),
      .accum_load_value_i(accum_load_data_i[pe*48 +: 48]),
      .output_shift_i(1'b0),
      .output_shift_value_i(48'd0),
      .step_valid_i(step_accept && pe_enable_i[pe]),
      .dtype_i(dtype_q[pe/4]),
      .operand_a_i(operand_a),
      .operand_b_i(operand_b),
      .accum_o(accum),
      .int8_accum_o(unused_int8_accum),
      .int16_accum_o(unused_int16_accum),
      .pipeline_pending_o(pipeline_pending[pe])
    );

    assign accums_o[pe*48 +: 48] = accum;
  end

  assign pipeline_pending_o = |pipeline_pending;

endmodule
