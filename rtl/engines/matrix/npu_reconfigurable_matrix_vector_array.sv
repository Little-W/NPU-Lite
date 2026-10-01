/*
 * Four physical PEs implement the sixteen-lane logical Matrix/Vector array.
 *
 * Every logical step is issued in four physical phases. Phase p computes
 * logical lanes 4*p..4*p+3. Each PE keeps four banks of sixteen accumulator
 * contexts, so the external sixteen-lane result and command interface remain
 * unchanged while multiplier count is reduced to one quarter of that logical
 * interface.
 *
 * A and B use independent two-entry FIFOs. Their heads are removed only
 * after phase three, which keeps both operands stable throughout a logical
 * step even when the L1 ingress is arbitrated.  The four PEs each reuse
 * sixteen 4x4 leaves, giving 64 W4A4 or 32 W4A8 MACs per physical cycle.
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
  output logic              accum_load_ready_o,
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
  output logic              physical_step_active_o,
  output logic [4:0]        physical_active_pe_count_o,
  output logic              pipeline_pending_o,
  output logic              a_pop_o,
  output logic              b_pop_o
);

  import npu_engine_pkg::*;

  localparam logic [1:0] TOPOLOGY_4X4 = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8 = 2'd1;
  localparam logic [1:0] TOPOLOGY_ELEMENTWISE = 2'd3;

  logic [1:0] topology_q;
  logic [1:0] dtype_q;
  logic w4a8_q;
  logic w6a8_q;
  logic [16*64-1:0] a_buffer_head;
  logic [16*64-1:0] b_buffer_head;
  logic a_buffer_valid;
  logic b_buffer_valid;

  logic [1:0] step_phase_q;
  logic [3:0] step_context_q;
  logic [3:0] a_group_q;
  logic [1:0] b_group_q;
  logic a_advance_q;
  logic b_advance_q;
  logic [15:0] pe_enable_q;

  logic [1:0] load_phase_q;
  logic [3:0] load_context_q;
  logic [15:0] load_mask_q;
  logic [16*48-1:0] load_data_q;

  logic [3:0] pe_pipeline_pending;
  wire step_accept = step_valid_i && step_ready_o;
  wire load_accept = accum_load_valid_i && accum_load_ready_o;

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
    .DEPTH(2),
    .CIRCULAR_DEPTH2(1'b1)
  ) u_a_double_buffer (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(operand_clear_i),
    .s_valid_i(a_valid_i),
    .s_ready_o(a_ready_o),
    .s_data_i(a_root_operands_i),
    .m_valid_o(a_buffer_valid),
    .m_ready_i(a_pop_o),
    .m_data_o(a_buffer_head),
    .empty_after_o(a_empty_after_o)
  );

  npu_sync_fifo #(
    .WIDTH(16*64),
    .DEPTH(2),
    .CIRCULAR_DEPTH2(1'b1)
  ) u_b_double_buffer (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(operand_clear_i),
    .s_valid_i(b_valid_i),
    .s_ready_o(b_ready_o),
    .s_data_i(b_root_operands_i),
    .m_valid_o(b_buffer_valid),
    .m_ready_i(b_pop_o),
    .m_data_o(b_buffer_head),
    .empty_after_o(b_empty_after_o)
  );

  assign step_ready_o = a_buffer_valid && b_buffer_valid &&
    !operand_clear_i && (step_phase_q == 2'd0) &&
    (load_phase_q == 2'd0) &&
    !accum_load_valid_i;
  assign a_pop_o = a_buffer_valid &&
    (step_phase_q == 2'd3) && a_advance_q;
  assign b_pop_o = b_buffer_valid &&
    (step_phase_q == 2'd3) && b_advance_q;
  assign accum_load_ready_o = (step_phase_q == 2'd0) &&
    (load_phase_q == 2'd0) &&
    !step_valid_i && !operand_clear_i;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      step_phase_q <= 2'd0;
      step_context_q <= 4'd0;
      a_group_q <= 4'd0;
      b_group_q <= 2'd0;
      a_advance_q <= 1'b0;
      b_advance_q <= 1'b0;
      pe_enable_q <= 16'd0;
      load_phase_q <= 2'd0;
      load_context_q <= 4'd0;
      load_mask_q <= 16'd0;
      load_data_q <= '0;
    end else if (operand_clear_i || accum_clear_i) begin
      step_phase_q <= 2'd0;
      load_phase_q <= 2'd0;
    end else begin
      if (step_phase_q != 2'd0) begin
        if (step_phase_q == 2'd3)
          step_phase_q <= 2'd0;
        else
          step_phase_q <= step_phase_q + 2'd1;
      end
      else if (step_accept) begin
        step_phase_q <= 2'd1;
        step_context_q <= step_context_i;
        a_group_q <= a_group_i;
        b_group_q <= b_group_i;
        a_advance_q <= a_advance_i;
        b_advance_q <= b_advance_i;
        pe_enable_q <= pe_enable_i;
      end

      if (load_phase_q != 2'd0) begin
        if (load_phase_q == 2'd3)
          load_phase_q <= 2'd0;
        else
          load_phase_q <= load_phase_q + 2'd1;
      end
      else if (load_accept) begin
        load_phase_q <= 2'd1;
        load_context_q <= accum_control_context_i;
        load_mask_q <= accum_load_mask_i;
        load_data_q <= accum_load_data_i;
      end
    end
  end

  for (genvar pe = 0; pe < 4; pe++) begin : g_pe
    logic signed [47:0] accum_phase0;
    logic signed [47:0] accum_phase1;
    logic signed [47:0] accum_phase2;
    logic signed [47:0] accum_phase3;
    logic signed [23:0] unused_int8_accum;
    logic signed [47:0] unused_int16_accum;
    logic [63:0] operand_a;
    logic [63:0] operand_b;
    logic [5:0] control_context;
    logic pe_load;
    logic pe_step;
    logic [3:0] active_a_group;
    logic [1:0] active_b_group;
    integer logical_pe;
    integer a_index;
    integer b_index;
    integer row_4x4;
    integer col_4x4;
    integer row_2x8;
    integer col_2x8;

    always @* begin
      active_a_group = (step_phase_q != 2'd0) ? a_group_q : a_group_i;
      active_b_group = (step_phase_q != 2'd0) ? b_group_q : b_group_i;
      logical_pe = pe + step_phase_q * 4;
      row_4x4 = logical_pe / 4;
      col_4x4 = logical_pe % 4;
      row_2x8 = logical_pe / 8;
      col_2x8 = logical_pe % 8;
      a_index = {28'd0, active_a_group};
      b_index = logical_pe;
      case (topology_q)
        TOPOLOGY_4X4: begin
          a_index = active_a_group[1:0] * 4 + row_4x4;
          b_index = active_b_group * 4 + col_4x4;
        end
        TOPOLOGY_2X8: begin
          a_index = active_a_group[2:0] * 2 + row_2x8;
          b_index = active_b_group[0] * 8 + col_2x8;
        end
        TOPOLOGY_ELEMENTWISE: begin
          a_index = logical_pe;
          b_index = logical_pe;
        end
        default: begin
          a_index = {28'd0, active_a_group};
          b_index = logical_pe;
        end
      endcase
      operand_a = a_buffer_head[a_index*64 +: 64];
      operand_b = b_buffer_head[b_index*64 +: 64];

      pe_step = (step_phase_q != 2'd0)
        ? pe_enable_q[step_phase_q*4+pe]
        : (step_accept && pe_enable_i[pe]);
      pe_load = (load_phase_q != 2'd0)
        ? load_mask_q[load_phase_q*4+pe]
        : (load_accept && accum_load_mask_i[pe]);
      if (load_phase_q != 2'd0)
        control_context = {load_phase_q, load_context_q};
      else if (load_accept)
        control_context = {2'd0, accum_control_context_i};
      else if (step_phase_q != 2'd0)
        control_context = {step_phase_q, step_context_q};
      else
        control_context = {2'd0, step_context_i};
    end

    npu_matrix_outer_pe #(
      .PIPELINED_PRODUCT(1'b1),
      .ACCUM_CONTEXTS(64)
    ) u_pe (
      .clk_i(clk_i),
      .reset_n(reset_n),
      .accum_clear_i(accum_clear_i),
      .accum_load_i(pe_load),
      .accum_control_context_i(control_context),
      .accum_read_context_i({2'd0, accum_read_context_i}),
      .accum_read_alt_context_i({2'd1, accum_read_context_i}),
      .accum_read_third_context_i({2'd2, accum_read_context_i}),
      .accum_read_fourth_context_i({2'd3, accum_read_context_i}),
      .accum_load_value_i((load_phase_q != 2'd0)
        ? load_data_q[(load_phase_q*4+pe)*48 +: 48]
        : accum_load_data_i[pe*48 +: 48]),
      .output_shift_i(1'b0),
      .output_shift_value_i(48'sd0),
      .step_valid_i(pe_step),
      .dtype_i(dtype_q),
      .w4a8_i(w4a8_q),
      .w6a8_i(w6a8_q),
      .operand_a_i(operand_a),
      .operand_b_i(operand_b),
      .accum_o(accum_phase0),
      .accum_alt_o(accum_phase1),
      .accum_third_o(accum_phase2),
      .accum_fourth_o(accum_phase3),
      .int8_accum_o(unused_int8_accum),
      .int16_accum_o(unused_int16_accum),
      .pipeline_pending_o(pe_pipeline_pending[pe])
    );

    assign accums_o[pe*48 +: 48] = accum_phase0;
    assign accums_o[(pe+4)*48 +: 48] = accum_phase1;
    assign accums_o[(pe+8)*48 +: 48] = accum_phase2;
    assign accums_o[(pe+12)*48 +: 48] = accum_phase3;
  end

  assign pipeline_pending_o = (step_phase_q != 2'd0) ||
    (load_phase_q != 2'd0) ||
    (|pe_pipeline_pending);
  assign physical_step_active_o = step_accept || (step_phase_q != 2'd0);

  always @* begin
    physical_active_pe_count_o = 5'd0;
    for (integer lane = 0; lane < 4; lane++) begin
      if (step_phase_q != 2'd0)
        physical_active_pe_count_o = physical_active_pe_count_o +
          {4'd0, pe_enable_q[step_phase_q*4+lane]};
      else if (step_accept)
        physical_active_pe_count_o = physical_active_pe_count_o +
          {4'd0, pe_enable_i[lane]};
    end
  end

endmodule
