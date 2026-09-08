/*
 * Sixteen full-rate PEs shared by tiled Matrix and Vector dot-product work.
 *
 * A physical PE always retains sixteen 4x4 multiplier leaves, so INT4,
 * INT8 and INT16 execute 16, 4 and 1 MAC per PE per accepted step.  The
 * topology only changes how the sixteen PEs consume the buffered roots:
 *   4x4  : four selected A rows by four selected B columns;
 *   2x8  : two selected A rows by eight selected B columns;
 *   1x16 : one selected A row by all sixteen B columns.
 *
 * A and B have independent two-entry FIFOs and independent advance controls.
 * One complete 16-root panel may therefore be held while its spatial groups
 * are issued.  Sixteen accumulator contexts let a logical 16x16 tile visit
 * all sixteen 4x4 subtiles for every K group without rereading the panel.
 */
module npu_reconfigurable_matrix_vector_array (
  input  logic              clk_i,
  input  logic              reset_n,

  input  logic              config_valid_i,
  input  logic [1:0]        topology_i,
  input  logic [1:0]        dtype_i,
  input  logic              w4a8_i,
  input  logic              w6a8_i,

  input  logic              operand_clear_i,
  input  logic              a_valid_i,
  output logic              a_ready_o,
  output logic              a_empty_after_o,
  input  logic              b_valid_i,
  output logic              b_ready_o,
  output logic              b_empty_after_o,
  input  logic [16*64-1:0]  a_root_operands_i,
  input  logic [16*64-1:0]  b_root_operands_i,

  input  logic              accum_clear_i,
  input  logic              accum_load_valid_i,
  input  logic [3:0]        accum_control_context_i,
  input  logic [3:0]        accum_read_context_i,
  input  logic [15:0]       accum_load_mask_i,
  input  logic [16*48-1:0]  accum_load_data_i,
  input  logic              step_valid_i,
  output logic              step_ready_o,
  input  logic [3:0]        step_context_i,
  input  logic [3:0]        a_group_i,
  input  logic [1:0]        b_group_i,
  input  logic              a_advance_i,
  input  logic              b_advance_i,
  input  logic [15:0]       pe_enable_i,

  output logic [16*48-1:0]  accums_o,
  output logic              pipeline_pending_o
);

  import npu_engine_pkg::*;

  localparam logic [1:0] TOPOLOGY_4X4  = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8  = 2'd1;
  localparam logic [1:0] TOPOLOGY_ELEMENTWISE = 2'd3;

  logic [1:0] topology_q;
  logic [1:0] dtype_q;
  logic w4a8_q;
  logic w6a8_q;
  logic [16*64-1:0] a_buffer_head;
  logic [16*64-1:0] b_buffer_head;
  logic a_buffer_valid;
  logic b_buffer_valid;
  logic [15:0] pipeline_pending;
  wire step_accept = step_valid_i && step_ready_o;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      topology_q <= TOPOLOGY_4X4;
      dtype_q <= NPU_DTYPE_INT8;
      w4a8_q <= 1'b0;
      w6a8_q <= 1'b0;
    end else if (config_valid_i) begin
      topology_q <= topology_i;
      dtype_q <= dtype_i;
      w4a8_q <= w4a8_i;
      w6a8_q <= w6a8_i;
    end
  end

  npu_sync_fifo #(
    .WIDTH(16*64),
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
    .m_ready_i(step_accept && b_advance_i),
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
    integer a_index;
    integer b_index;

    always @* begin
      a_index = {28'd0, a_group_i};
      b_index = pe;
      case (topology_q)
        TOPOLOGY_4X4: begin
          a_index = a_group_i[1:0] * 4 + ROW_4X4;
          b_index = b_group_i * 4 + COL_4X4;
        end
        TOPOLOGY_2X8: begin
          a_index = a_group_i[2:0] * 2 + ROW_2X8;
          b_index = b_group_i[0] * 8 + COL_2X8;
        end
        TOPOLOGY_ELEMENTWISE: begin
          a_index = pe;
          b_index = pe;
        end
        default: begin
          a_index = {28'd0, a_group_i};
          b_index = pe;
        end
      endcase
      operand_a = a_buffer_head[a_index*64 +: 64];
      operand_b = b_buffer_head[b_index*64 +: 64];
    end

    npu_matrix_outer_pe #(
      .PIPELINED_PRODUCT(1'b1),
      .ACCUM_CONTEXTS(16)
    ) u_pe (
      .clk_i(clk_i),
      .reset_n(reset_n),
      .accum_clear_i(accum_clear_i),
      .accum_load_i(accum_load_valid_i && accum_load_mask_i[pe]),
      .accum_control_context_i(
        accum_load_valid_i ? accum_control_context_i : step_context_i
      ),
      .accum_read_context_i(accum_read_context_i),
      .accum_load_value_i(accum_load_data_i[pe*48 +: 48]),
      .output_shift_i(1'b0),
      .output_shift_value_i(48'sd0),
      .step_valid_i(step_accept && pe_enable_i[pe]),
      .dtype_i(dtype_q),
      .w4a8_i(w4a8_q),
      .w6a8_i(w6a8_q),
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
