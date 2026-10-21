/*
 * Matrix/Vector 的十六条逻辑 lane，物理 PE 数可为 4/8/16。
 * 每个逻辑步分为 16/PHYSICAL_PE_COUNT 拍，phase p 计算相应连续 lane。
 * A/B 各用独立可配置深度的寄存 FIFO，仅在最后一个物理 phase 弹出；不得提前切换面板。
 * 每 PE 复用八个 4×8 乘法单元：每拍 8 W4A8、4 W8A8/W6A8 或 1 W16A16 MAC。
 * 十六 PE 因而为 128 W4A8 MAC/拍，不能将逻辑 tile 数冒充物理并行度。
 * W4A4 不属于执行模式。四/八 PE 的 BRAM context 轮转及十六 PE 的寄存器
 * context 均保留相同的公开 48-bit 累加结果，差异由数值回归逐项核验。
 */
module npu_reconfigurable_matrix_vector_array #(
  parameter bit W4A8_ONLY = 1'b0,
  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter int unsigned OPERAND_FIFO_DEPTH = PHYSICAL_PE_COUNT == 16 ? 8 : 2
) (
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
  input  npu_engine_pkg::npu_matrix_root_operands_t a_root_operands_i,
  input  npu_engine_pkg::npu_matrix_root_operands_t b_root_operands_i,

  input  logic              accum_clear_i,
  input  logic              accum_load_valid_i,
  output logic              accum_load_ready_o,
  input  logic [3:0]        accum_control_context_i,
  input  logic [3:0]        accum_read_context_i,
  input  logic [15:0]       accum_load_mask_i,
  input  npu_engine_pkg::npu_matrix_logical_accums_t accum_load_data_i,
  input  logic              step_valid_i,
  output logic              step_ready_o,
  input  logic [3:0]        step_context_i,
  input  logic [3:0]        a_group_i,
  input  logic [1:0]        b_group_i,
  input  logic              a_advance_i,
  input  logic              b_advance_i,
  input  logic [15:0]       pe_enable_i,

  output npu_engine_pkg::npu_matrix_logical_accums_t accums_o,
  output logic              physical_step_active_o,
  output logic [4:0]        physical_active_pe_count_o,
  output logic              pipeline_pending_o,
  output logic              a_pop_o,
  output logic              b_pop_o
);

  import npu_engine_pkg::*;
  localparam int unsigned PHASES = 16 / PHYSICAL_PE_COUNT;
  localparam int unsigned PE_CONTEXTS = PHYSICAL_PE_COUNT == 16 ? 16 : 64;
  localparam int unsigned PE_CONTEXT_W = $clog2(PE_CONTEXTS);
  initial begin
    if (PHYSICAL_PE_COUNT != 4 && PHYSICAL_PE_COUNT != 8 && PHYSICAL_PE_COUNT != 16)
      $fatal(1, "PHYSICAL_PE_COUNT must be 4, 8 or 16");
  end

  initial begin
    if (OPERAND_FIFO_DEPTH < 2 || OPERAND_FIFO_DEPTH > 16)
      $fatal(1,"OPERAND_FIFO_DEPTH must be in 2..16");
  end

  localparam logic [1:0] TOPOLOGY_4X4 = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8 = 2'd1;
  localparam logic [1:0] TOPOLOGY_ELEMENTWISE = 2'd3;

  logic [1:0] topology_q;
  logic [1:0] dtype_q;
  logic w4a8_q;
  logic w6a8_q;
  npu_matrix_root_operands_t a_buffer_head;
  npu_matrix_root_operands_t b_buffer_head;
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
  npu_matrix_logical_accums_t load_data_q;

  logic [PHYSICAL_PE_COUNT-1:0] pe_pipeline_pending;
  npu_matrix_operand_step_t [PHYSICAL_PE_COUNT-1:0] operand_step_d;
  npu_matrix_operand_step_t [PHYSICAL_PE_COUNT-1:0] operand_step_q;
  logic operand_pipe_valid;
  logic operand_pipe_ready;
  wire step_accept = step_valid_i && step_ready_o;
  wire load_accept = accum_load_valid_i && accum_load_ready_o;
  wire physical_issue = step_accept || (step_phase_q != 2'd0);

  // One physical-PE step per cycle. This standard register FIFO cuts
  // phase/topology/root selection from the multiply/reduction path. Its
  // unconditional consumer preserves II=1; it is not another panel cache.
  npu_sync_fifo #(
    .WIDTH(PHYSICAL_PE_COUNT*$bits(npu_matrix_operand_step_t)), .DEPTH(1)
  ) u_operand_step_pipeline (
    .clk_i(clk_i), .reset_n(reset_n),
    .clear_i(operand_clear_i || accum_clear_i),
    .s_valid_i(physical_issue), .s_ready_o(operand_pipe_ready),
    .s_data_i(operand_step_d), .m_valid_o(operand_pipe_valid),
    .m_ready_i(1'b1), .m_data_o(operand_step_q), .empty_after_o()
  );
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
    .WIDTH($bits(npu_matrix_root_operands_t)),
    .DEPTH(OPERAND_FIFO_DEPTH),
    .CIRCULAR_DEPTH2(OPERAND_FIFO_DEPTH == 2),
    .CUT_READY(OPERAND_FIFO_DEPTH > 2),
    .REGISTER_STORAGE(1'b1)
  ) u_a_operand_fifo (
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
    .WIDTH($bits(npu_matrix_root_operands_t)),
    .DEPTH(OPERAND_FIFO_DEPTH),
    .CIRCULAR_DEPTH2(OPERAND_FIFO_DEPTH == 2),
    .CUT_READY(OPERAND_FIFO_DEPTH > 2),
    .REGISTER_STORAGE(1'b1)
  ) u_b_operand_fifo (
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
    physical_issue && (step_phase_q == 2'(PHASES-1)) &&
    ((PHASES == 1) ? a_advance_i : a_advance_q);
  assign b_pop_o = b_buffer_valid &&
    physical_issue && (step_phase_q == 2'(PHASES-1)) &&
    ((PHASES == 1) ? b_advance_i : b_advance_q);
  assign accum_load_ready_o = (step_phase_q == 2'd0) &&
    (load_phase_q == 2'd0) &&
    !step_valid_i && !operand_clear_i &&
    !operand_pipe_valid && !(|pe_pipeline_pending);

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
        if (step_phase_q == 2'(PHASES-1))
          step_phase_q <= 2'd0;
        else
          step_phase_q <= step_phase_q + 2'd1;
      end
      else if (step_accept) begin
        step_phase_q <= (PHASES == 1) ? 2'd0 : 2'd1;
        step_context_q <= step_context_i;
        a_group_q <= a_group_i;
        b_group_q <= b_group_i;
        a_advance_q <= a_advance_i;
        b_advance_q <= b_advance_i;
        pe_enable_q <= pe_enable_i;
      end

      if (load_phase_q != 2'd0) begin
        if (load_phase_q == 2'(PHASES-1))
          load_phase_q <= 2'd0;
        else
          load_phase_q <= load_phase_q + 2'd1;
      end
      else if (load_accept) begin
        load_phase_q <= (PHASES == 1) ? 2'd0 : 2'd1;
        load_context_q <= accum_control_context_i;
        load_mask_q <= accum_load_mask_i;
        load_data_q <= accum_load_data_i;
      end
    end
  end

  for (genvar pe = 0; pe < PHYSICAL_PE_COUNT; pe++) begin : g_pe
    logic signed [47:0] accum_phase0;
    logic signed [47:0] accum_phase1;
    logic signed [47:0] accum_phase2;
    logic signed [47:0] accum_phase3;
    npu_matrix_pe_operand_t operand_a;
    npu_matrix_pe_weight_operand_t operand_b;
    logic [5:0] control_context;
    logic pe_load;
    logic pe_step;
    logic [3:0] active_a_group;
    logic [1:0] active_b_group;
    logic [3:0] logical_pe;
    logic [3:0] a_index;
    logic [3:0] b_index;

    always @* begin
      active_a_group = (step_phase_q != 2'd0) ? a_group_q : a_group_i;
      active_b_group = (step_phase_q != 2'd0) ? b_group_q : b_group_i;
      logical_pe = 4'(step_phase_q*PHYSICAL_PE_COUNT + pe);
      a_index = active_a_group;
      b_index = logical_pe;
      case (topology_q)
        TOPOLOGY_4X4: begin
          a_index = {active_a_group[1:0], logical_pe[3:2]};
          b_index = {active_b_group, logical_pe[1:0]};
        end
        TOPOLOGY_2X8: begin
          a_index = {active_a_group[2:0], logical_pe[3]};
          b_index = {active_b_group[0], logical_pe[2:0]};
        end
        TOPOLOGY_ELEMENTWISE: begin
          a_index = logical_pe;
          b_index = logical_pe;
        end
        default: begin
          a_index = active_a_group;
          b_index = logical_pe;
        end
      endcase
      operand_a = a_buffer_head[a_index*64 +: 64];
      // 面板槽仍为 64 bit；进入物理 PE 的权重只需低 32 bit。
      // 槽布局由既有指令/编译器合同确定，不能在这里改变面板步长。
      operand_b = b_buffer_head[b_index*64 +: 32];

      pe_step = (step_phase_q != 2'd0)
        ? pe_enable_q[step_phase_q*PHYSICAL_PE_COUNT+pe]
        : (step_accept && pe_enable_i[pe]);
      pe_load = (load_phase_q != 2'd0)
        ? load_mask_q[load_phase_q*PHYSICAL_PE_COUNT+pe]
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

    assign operand_step_d[pe] = {pe_step, control_context, operand_a, operand_b};

    npu_matrix_outer_pe #(
      .PIPELINED_PRODUCT(1'b1),
      // II=1 时不能让同一个 RAM 端口同时承担旧值读取与结果写回。
      // 十六 PE 使用每 PE 仅 16 个寄存器 context，消除同 context 连拍 RAW；
      // 四/八 PE 仍利用轮转 phase 的 BRAM context。公开结果均为 modulo 2^48。
      .ACCUM_CONTEXTS(PE_CONTEXTS),
      .W4A8_ONLY(W4A8_ONLY)
    ) u_pe (
      .clk_i(clk_i),
      .reset_n(reset_n),
      .accum_clear_i(accum_clear_i),
      .accum_load_i(pe_load),
      .accum_control_context_i(PE_CONTEXT_W'(pe_load ? control_context : operand_step_q[pe].context_id)),
      .accum_read_context_i(PE_CONTEXT_W'({2'd0, accum_read_context_i})),
      .accum_read_alt_context_i(PE_CONTEXT_W'({2'd1, accum_read_context_i})),
      .accum_read_third_context_i(PE_CONTEXT_W'({2'd2, accum_read_context_i})),
      .accum_read_fourth_context_i(PE_CONTEXT_W'({2'd3, accum_read_context_i})),
      .accum_load_value_i((load_phase_q != 2'd0)
        ? load_data_q[(load_phase_q*PHYSICAL_PE_COUNT+pe)*48 +: 48]
        : accum_load_data_i[pe*48 +: 48]),
      .output_shift_i(1'b0),
      .output_shift_value_i(48'sd0),
      .step_first_i(1'b0), .step_valid_i(operand_pipe_valid && operand_step_q[pe].enable),
      .dtype_i(dtype_q),
      .w4a8_i(w4a8_q),
      .w6a8_i(w6a8_q),
      .operand_a_i(operand_step_q[pe].a),
      .operand_b_i(operand_step_q[pe].b),
      .accum_o(accum_phase0),
      .accum_alt_o(accum_phase1),
      .accum_third_o(accum_phase2),
      .accum_fourth_o(accum_phase3),
      .pipeline_pending_o(pe_pipeline_pending[pe])
    );

    assign accums_o[pe*48 +: 48] = accum_phase0;
    if (PHASES > 1) assign accums_o[(pe+PHYSICAL_PE_COUNT)*48 +: 48] = accum_phase1;
    if (PHASES > 2) begin : g_four_phase_results
      assign accums_o[(pe+2*PHYSICAL_PE_COUNT)*48 +: 48] = accum_phase2;
      assign accums_o[(pe+3*PHYSICAL_PE_COUNT)*48 +: 48] = accum_phase3;
    end
  end

  assign pipeline_pending_o = (step_phase_q != 2'd0) ||
    (load_phase_q != 2'd0) ||
    (|pe_pipeline_pending) || operand_pipe_valid;
  assign physical_step_active_o = operand_pipe_valid;

  always @* begin
    physical_active_pe_count_o = 5'd0;
    for (integer lane = 0; lane < PHYSICAL_PE_COUNT; lane++) begin
      if (operand_pipe_valid)
        physical_active_pe_count_o = physical_active_pe_count_o +
          {4'd0, operand_step_q[lane].enable};
    end
  end

`ifndef SYNTHESIS
  always @(posedge clk_i) begin
    if (reset_n && physical_issue && !operand_pipe_ready &&
        !operand_clear_i && !accum_clear_i)
      $fatal(1, "Matrix operand pipeline could not accept a physical step");
    if (reset_n && load_accept && (operand_pipe_valid || |pe_pipeline_pending))
      $fatal(1, "Matrix seed load overtook pending arithmetic");
  end
`endif
endmodule
