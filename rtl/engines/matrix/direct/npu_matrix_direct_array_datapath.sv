/*
 * Datapath for Direct GEMM with 4/8/16 physical PEs.
 *
 * A complete A/B panel is buffered once.  The controller selects 1x16 for a
 * decode row, 2x8 for two rows, and 4x4 for larger tiles.  Up to sixteen
 * accumulator contexts remain live across K groups, so every accepted panel
 * is reused across the complete logical MxN tile.
 */
module npu_matrix_direct_array_datapath #(
  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter int unsigned OPERAND_FIFO_DEPTH = PHYSICAL_PE_COUNT >= 16 ? 8 : 2,
  parameter bit W4A8_ONLY = 1'b0
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input logic [1:0] parallel_dtype_i,input logic parallel_w4a8_i,
  input logic parallel_mode_i,parallel_clear_i,
  input npu_matrix_parallel_pkg::parallel_step_t parallel_i,
  output logic parallel_ready_o,
  output npu_matrix_parallel_pkg::parallel_result_t parallel_o,
  input logic parallel_result_ready_i,
  input  logic          perf_clear_i,
  input  logic          accum_clear_i,
  input  logic          accum_restart_i,
  input  logic          accum_load_valid_i,
  output logic          accum_load_ready_o,
  input  logic [2:0]    accum_load_pair_i,
  input  logic [16*64-1:0] accum_load_data_i,
  input  logic          output_shift_i,
  input  logic [2:0]    output_pair_select_i,
  input  logic          output_compact_row_i,
  input  logic          output_prepare_i,
  output logic          output_prepare_done_o,
  input  logic          compute_step_i,
  output logic          compute_step_ready_o,
  input  logic [3:0]    compute_context_i,
  input  logic [3:0]    compute_a_group_i,
  input  logic [1:0]    compute_b_group_i,
  input  logic          compute_last_context_i,
  input  logic          compute_capture_result_i,
  input  logic [1:0]    dtype_i,
  input  logic          w4a8_i,
  input  logic          w6a8_i,
  input  logic [1:0]    topology_i,
  input  logic [4:0]    logical_m_i,
  input  logic [4:0]    logical_n_i,
  input  logic          compact_a_i,
  input logic output_packet_consume_i,
  input logic compact_c_i, // 当前命令的 C 存储布局，不等同于量化阶段的输出视图。
  input  logic          a_cache_write_valid_i,
  input  logic [8:0]    a_cache_write_index_i,
  input  logic [63:0]   a_cache_write_data_i,
  input  logic          a_cache_read_valid_i,
  input  logic [8:0]    a_cache_read_index_i,
  output logic          a_cache_read_ready_o,
  input  logic          use_a_cache_i,
  input  logic          operand_load_valid_i,
  output logic          operand_load_ready_o,
  input  logic [32*64-1:0] operand_panel_data_i,

  input  logic          array_uop_valid_i,
  output logic          array_uop_ready_o,
  input  logic [1:0]    array_uop_mode_i,
  input  logic          array_uop_start_i,
  input  logic          array_uop_last_i,
  input  logic [1:0]    array_uop_dtype_i,
  input  logic [15:0]   array_uop_row_mask_i,
  input  logic [15:0]   array_uop_col_mask_i,
  input  logic [16*32-1:0] array_uop_row_operands_i,
  input  logic [16*32-1:0] array_uop_col_operands_i,
  input  logic [2:0]    array_uop_result_pair_i,
  output logic          array_uop_rsp_valid_o,
  output logic [16*48-1:0] array_uop_rsp_low_o,
  output logic [16*48-1:0] array_uop_rsp_high_o,

  output logic [16*32-1:0] output_low_o,
  output logic [16*32-1:0] output_high_o,
  output logic [16*32-1:0] group_requant_partial_o,
  output logic          compute_pipeline_pending_o,
  output logic [63:0]   compute_window_cycles_o,
  output logic [63:0]   active_step_cycles_o,
  output logic [63:0]   active_pe_slots_o,
  output logic [63:0]   available_pe_slots_o
);

  import npu_engine_pkg::*;
  wire use_parallel=PHYSICAL_PE_COUNT==128 && parallel_mode_i;
  wire parallel_clear=PHYSICAL_PE_COUNT==128 && parallel_clear_i;

  /* Generic result consumers use either the raw low INT32 word (GROUP_REQUANT)
   * or its INT32 saturation (normal output). Encode both overflow directions
   * beside the low word; PE accumulation and vector responses retain all
   * 48 bits. Compact W4A8 storage keeps its original 33-bit format. */
  localparam integer RESULT_BITS = W4A8_ONLY ? 33 : 34;

  localparam logic [1:0] TOPOLOGY_4X4 = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8 = 2'd1;
  localparam logic [1:0] TOPOLOGY_1X16 = 2'd2;
  localparam logic [1:0] TOPOLOGY_ELEMENTWISE = 2'd3;

  typedef enum logic [2:0] {
    UOP_IDLE,
    UOP_CLEAR,
    UOP_LOAD,
    UOP_ISSUE,
    UOP_DRAIN,
    UOP_RESPONSE
  } uop_state_t;

  uop_state_t uop_state_q;
  logic [1:0] uop_mode_q;
  logic [1:0] uop_dtype_q;
  logic [15:0] uop_row_mask_q;
  logic [15:0] uop_col_mask_q;
  logic [16*32-1:0] uop_row_operands_q;
  logic [16*32-1:0] uop_col_operands_q;

  logic [16*64-1:0] panel_a_roots;
  logic [16*64-1:0] panel_b_roots;
  logic [16*64-1:0] uop_a_roots;
  logic [16*64-1:0] uop_b_roots;
  logic [16*64-1:0] array_a_roots;
  logic [16*64-1:0] array_b_roots;
  logic array_a_valid;
  logic array_a_ready;
  logic array_b_valid;
  logic array_b_ready;
  logic array_step_valid;
  logic array_step_ready;
  logic [3:0] array_step_context;
  logic [3:0] array_a_group;
  logic [1:0] array_b_group;
  logic array_a_advance;
  logic array_b_advance;
  logic [15:0] array_pe_enable;
  logic array_operand_clear;
  logic array_config_valid;
  logic [1:0] array_config_topology;
  logic [1:0] array_config_dtype;
  logic array_config_w4a8;
  logic array_config_w6a8;
  logic array_accum_clear;
  logic array_accum_load_valid;
  logic array_accum_load_ready;
  logic [3:0] array_accum_control_context;
  logic [3:0] array_accum_read_context;
  logic [15:0] array_accum_load_mask;
  logic [16*48-1:0] array_accum_load_data;
  logic [16*48-1:0] array_accums;
  logic array_pipeline_pending;
  logic array_physical_step_active;
  logic [7:0] array_physical_active_pe_count;
  logic unused_a_empty_after;
  logic unused_b_empty_after;

  logic accum_load_active_q;
  logic [1:0] accum_load_row_group_q;
  logic [2:0] accum_load_pair_q;
  logic [16*64-1:0] accum_load_data_q;

  /* 全部物理 phase、输入寄存器与结果边界退休后，才可采样逻辑结果。 */
  localparam int unsigned RESULT_CAPTURE_STAGES = (PHYSICAL_PE_COUNT>=16 ? 1 : 16/PHYSICAL_PE_COUNT) + 2;
  logic [RESULT_CAPTURE_STAGES-1:0] result_capture_valid_q;
  // Tag 位段为 {context_id[3:0], a_group[3:0], b_group[1:0]}。
  logic [9:0] result_capture_tag_q [0:RESULT_CAPTURE_STAGES-1];
  wire [9:0] result_capture_tag_last =
      result_capture_tag_q[RESULT_CAPTURE_STAGES-1];
  logic result_store_pending, result_store_prepared;
  logic output_compute_drained_q;
  wire [16*RESULT_BITS-1:0] captured_result;
  generate
    for (genvar lane = 0; lane < 16; lane++) begin : g_capture_encode
      if (W4A8_ONLY) begin : g_compact
        assign captured_result[lane*RESULT_BITS +: RESULT_BITS] =
          array_accums[lane*48 +: RESULT_BITS];
      end else begin : g_saturation_flags
        wire [47:0] value = array_accums[lane*48 +: 48];
        assign captured_result[lane*RESULT_BITS +: RESULT_BITS] = {
          !value[47] && (|value[47:31]),
           value[47] && !(&value[47:31]), value[31:0]};
      end
    end
  endgenerate

  // Four shared row selectors feed fixed columns. Disabled lanes are ignored
  // by the array write mask; they do not need duplicate data gating.
  wire [16*48-1:0] accum_load_row_values;
  wire [3:0][63:0] accum_row_data;
  for (genvar row_class=0;row_class<4;row_class++) begin : g_accum_load_row
    wire [3:0] source_row = topology_i == TOPOLOGY_4X4 ?
        {accum_load_row_group_q,2'(row_class)} :
        topology_i == TOPOLOGY_2X8 ?
          {1'b0,accum_load_row_group_q,1'(row_class/2)} :
          {2'd0,accum_load_row_group_q};
    assign accum_row_data[row_class] = accum_load_data_q[source_row*64 +: 64];
    for (genvar col=0;col<4;col++) begin : g_column
      wire [31:0] value = accum_row_data[row_class][(col%2)*32 +: 32];
      assign accum_load_row_values[(row_class*4+col)*48 +: 48] =
          {{16{value[31]}},value};
    end
  end
  logic [1:0] accum_load_last_a_group;
  logic [63:0] a_cache_read_data;
  logic a_cache_read_pending_q;
  logic a_cache_response_valid_q;
  logic [63:0] a_cache_response_data_q;
  localparam int CACHE_CREDIT_W=$clog2(OPERAND_FIFO_DEPTH+2);
  logic [CACHE_CREDIT_W-1:0] a_cache_reservation_count_q;
  logic a_cache_array_pop;
  logic a_cache_ingress_push;

  wire uop_dtype_supported =
    array_uop_dtype_i == NPU_DTYPE_INT8 ||
    array_uop_dtype_i == NPU_DTYPE_INT16;
  wire uop_outer_request_supported =
    array_uop_mode_i == 2'd0 &&
    uop_dtype_supported &&
    array_uop_start_i && array_uop_last_i &&
    array_uop_result_pair_i == 3'd0 &&
    array_uop_row_mask_i[3:0] != 4'd0 &&
    array_uop_col_mask_i[3:0] != 4'd0 &&
    array_uop_row_mask_i[15:4] == 12'd0 &&
    array_uop_col_mask_i[15:4] == 12'd0;
  wire uop_elementwise_request_supported =
    array_uop_mode_i == 2'd1 &&
    uop_dtype_supported &&
    array_uop_start_i && array_uop_last_i &&
    array_uop_result_pair_i == 3'd0 &&
    array_uop_row_mask_i != 16'd0;
  wire uop_request_supported =
    uop_outer_request_supported || uop_elementwise_request_supported;
  wire uop_accept = array_uop_valid_i && array_uop_ready_o;
  wire direct_step_accept = compute_step_i && compute_step_ready_o;

  always @* begin
    panel_a_roots = '0;
    panel_b_roots = '0;
    if (W4A8_ONLY) begin
      /* The SoC deployment profile admits only W4A8 Direct GEMM. Decode its
       * fixed panel layout directly instead of retaining runtime dtype and
       * compact-A selection muxes for generic INT8/INT16 paths. */
      for (integer row = 0; row < 16; row++)
        panel_a_roots[row*64 +: 64] =
          operand_panel_data_i[row*64 +: 64];
      for (integer k = 0; k < 8; k++) begin
        for (integer col = 0; col < 16; col++) begin
          panel_b_roots[col*64+k*4 +: 4] =
            operand_panel_data_i[(16+k)*64+(col/2)*8+
                                 (col%2)*4 +: 4];
        end
      end
    end else if (dtype_i == NPU_DTYPE_INT8 && w4a8_i) begin
      for (integer row = 0; row < 16; row++)
        panel_a_roots[row*64 +: 64] =
          operand_panel_data_i[row*64 +: 64];
      for (integer k = 0; k < 8; k++) begin
        for (integer col = 0; col < 16; col++) begin
          panel_b_roots[col*64+k*4 +: 4] =
            operand_panel_data_i[(16+k)*64+(col/2)*8+
                                 (col%2)*4 +: 4];
        end
      end
    end else if (dtype_i == NPU_DTYPE_INT8) begin
      for (integer row = 0; row < 16; row++)
        panel_a_roots[row*64 +: 64] = {
          32'd0,
          compact_a_i
            ? operand_panel_data_i[(row/2)*64+(row%2)*32 +: 32]
            : operand_panel_data_i[row*64 +: 32]
        };
      for (integer k = 0; k < 4; k++) begin
        for (integer col = 0; col < 16; col++) begin
          panel_b_roots[col*64+k*8 +: 8] =
            operand_panel_data_i[(16+k*2+col/8)*64+
                                 (col%8)*8 +: 8];
        end
      end
    end else begin
      for (integer row = 0; row < 16; row++)
        panel_a_roots[row*64 +: 64] = {
          48'd0,
          compact_a_i
            ? operand_panel_data_i[(row/4)*64+(row%4)*16 +: 16]
            : operand_panel_data_i[row*64 +: 16]
        };
      for (integer col = 0; col < 16; col++)
        panel_b_roots[col*64 +: 64] = {
          48'd0,
          operand_panel_data_i[(16+col/4)*64+(col%4)*16 +: 16]
        };
    end
    if (use_a_cache_i) begin
      panel_a_roots = '0;
      panel_a_roots[63:0] = a_cache_response_valid_q
        ? a_cache_response_data_q : a_cache_read_data;
    end

    uop_a_roots = '0;
    uop_b_roots = '0;
    for (integer row = 0; row < 16; row++)
      uop_a_roots[row*64 +: 64] = {
        32'd0, uop_row_operands_q[row*32 +: 32]
      };
    for (integer col = 0; col < 16; col++)
      uop_b_roots[col*64 +: 64] = {
        32'd0, uop_col_operands_q[col*32 +: 32]
      };
  end

  npu_sync_sdp_ram #(
    .WIDTH(64),
    .DEPTH(512),
    .BLOCK_RAM(1'b1)
  ) u_a_root_cache (
    .clk_i(clk_i),
    .write_valid_i(a_cache_write_valid_i),
    .write_addr_i(a_cache_write_index_i),
    .write_data_i(a_cache_write_data_i),
    .read_valid_i(a_cache_read_valid_i),
    .read_addr_i(a_cache_read_index_i),
    .read_data_o(a_cache_read_data)
  );

  always @* begin
    case (topology_i)
      TOPOLOGY_4X4:
        accum_load_last_a_group = 2'((logical_m_i - 1'b1) >> 2);
      TOPOLOGY_2X8:
        accum_load_last_a_group = 2'((logical_m_i - 1'b1) >> 1);
      TOPOLOGY_1X16:
        accum_load_last_a_group = 2'(logical_m_i - 1'b1);
      default:
        accum_load_last_a_group = 2'd0;
    endcase
  end

  always @* begin
    array_config_valid = accum_clear_i;
    array_config_topology = topology_i;
    array_config_dtype = dtype_i;
    array_config_w4a8 = w4a8_i;
    array_config_w6a8 = w6a8_i;
    array_operand_clear = accum_clear_i;
    array_accum_clear = accum_clear_i || accum_restart_i;
    array_a_valid = use_a_cache_i
        ? (a_cache_response_valid_q || a_cache_read_pending_q)
        : operand_load_valid_i && operand_load_ready_o;
    array_b_valid = operand_load_valid_i && operand_load_ready_o;
    array_a_roots = panel_a_roots;
    array_b_roots = panel_b_roots;
    array_step_valid = compute_step_i;
    array_step_context = compute_context_i;
    array_a_group = compute_a_group_i;
    array_b_group = compute_b_group_i;
    array_a_advance = compute_last_context_i;
    array_b_advance = compute_last_context_i;
    array_pe_enable = 16'd0;
    array_accum_load_valid = accum_load_active_q;
    array_accum_control_context = 4'd0;
    // BRAM 读口需提前一拍发地址；十六 PE 的寄存器 context 为组合读，
    // 必须使用最终 tag，不能误读连拍发射的下一个 context。
    array_accum_read_context = PHYSICAL_PE_COUNT >= 16
        ? result_capture_tag_last[9:6]
        : result_capture_tag_q[RESULT_CAPTURE_STAGES-2][9:6];
    array_accum_load_mask = 16'd0;
    array_accum_load_data = topology_i == TOPOLOGY_4X4 ||
        topology_i == TOPOLOGY_2X8 || topology_i == TOPOLOGY_1X16
        ? accum_load_row_values : '0;

    case (topology_i)
      TOPOLOGY_4X4: begin
        array_accum_control_context =
          {accum_load_row_group_q, 2'b00} +
          {2'b00, accum_load_pair_q[2:1]};
        for (integer local_row = 0; local_row < 4; local_row++) begin
          for (integer local_col = 0; local_col < 4; local_col++) begin
            if (local_col[1] == accum_load_pair_q[0] &&
                accum_load_row_group_q*4+local_row < logical_m_i &&
                {1'b0, accum_load_pair_q, local_col[0]} < logical_n_i) begin
              array_accum_load_mask[local_row*4+local_col] = 1'b1;
            end
          end
        end
      end
      TOPOLOGY_2X8: begin
        array_accum_control_context =
          {1'b0, accum_load_row_group_q, accum_load_pair_q[2]};
        for (integer local_row = 0; local_row < 2; local_row++) begin
          for (integer local_col = 0; local_col < 8; local_col++) begin
            if (local_col[2:1] == accum_load_pair_q[1:0] &&
                accum_load_row_group_q*2+local_row < logical_m_i &&
                {1'b0, accum_load_pair_q, local_col[0]} < logical_n_i) begin
              array_accum_load_mask[local_row*8+local_col] = 1'b1;
            end
          end
        end
      end
      TOPOLOGY_1X16: begin
        array_accum_control_context = {2'b00, accum_load_row_group_q};
        for (integer local_col = 0; local_col < 16; local_col++) begin
          if (local_col[3:1] == accum_load_pair_q &&
              {3'b000, accum_load_row_group_q} < logical_m_i &&
              local_col < logical_n_i) begin
            array_accum_load_mask[local_col] = 1'b1;
          end
        end
      end
      default: begin
        array_accum_control_context = 4'd0;
      end
    endcase

    case (topology_i)
      TOPOLOGY_4X4: begin
        for (integer local_row = 0; local_row < 4; local_row++) begin
          for (integer local_col = 0; local_col < 4; local_col++) begin
            array_pe_enable[local_row*4+local_col] =
              compute_a_group_i*4+local_row < logical_m_i &&
              compute_b_group_i*4+local_col < logical_n_i;
          end
        end
      end
      TOPOLOGY_2X8: begin
        for (integer local_row = 0; local_row < 2; local_row++) begin
          for (integer local_col = 0; local_col < 8; local_col++) begin
            array_pe_enable[local_row*8+local_col] =
              compute_a_group_i*2+local_row < logical_m_i &&
              compute_b_group_i*8+local_col < logical_n_i;
          end
        end
      end
      TOPOLOGY_1X16: begin
        for (integer local_col = 0; local_col < 16; local_col++) begin
          array_pe_enable[local_col] =
            {1'b0, compute_a_group_i} < logical_m_i &&
            local_col < logical_n_i;
        end
      end
      default: array_pe_enable = 16'd0;
    endcase

    if (uop_state_q != UOP_IDLE) begin
      array_config_valid = uop_state_q == UOP_CLEAR;
      array_config_topology = uop_mode_q == 2'd1 ?
        TOPOLOGY_ELEMENTWISE : TOPOLOGY_4X4;
      array_config_dtype = uop_dtype_q;
      array_config_w4a8 = 1'b0;
      array_config_w6a8 = 1'b0;
      array_operand_clear = uop_state_q == UOP_CLEAR;
      array_accum_clear = uop_state_q == UOP_CLEAR;
      array_accum_load_valid = 1'b0;
      array_a_valid = uop_state_q == UOP_LOAD;
      array_b_valid = uop_state_q == UOP_LOAD;
      array_a_roots = uop_a_roots;
      array_b_roots = uop_b_roots;
      array_step_valid = uop_state_q == UOP_ISSUE;
      array_step_context = 4'd0;
      array_a_group = 4'd0;
      array_b_group = 2'd0;
      array_a_advance = 1'b1;
      array_b_advance = 1'b1;
      if (uop_mode_q == 2'd1) begin
        array_pe_enable = uop_row_mask_q;
      end else begin
        array_pe_enable = 16'd0;
        for (integer row = 0; row < 4; row++) begin
          for (integer col = 0; col < 4; col++) begin
            array_pe_enable[row*4+col] =
              uop_row_mask_q[row] && uop_col_mask_q[col];
          end
        end
      end
      array_accum_read_context = 4'd0;
    end
    if(use_parallel || parallel_clear)begin
      array_config_valid=parallel_clear;
      array_config_topology=TOPOLOGY_1X16;array_config_dtype=parallel_dtype_i;
      array_config_w4a8=parallel_w4a8_i;array_config_w6a8=1'b0;
      array_operand_clear=parallel_clear;array_accum_clear=parallel_clear;
      array_a_valid=1'b0;array_b_valid=1'b0;array_step_valid=1'b0;array_accum_load_valid=1'b0;
    end
  end

  assign operand_load_ready_o =
    uop_state_q == UOP_IDLE && !accum_load_active_q &&
    array_b_ready && (use_a_cache_i || array_a_ready);
  assign accum_load_ready_o =
    uop_state_q == UOP_IDLE && !accum_load_active_q;
  assign compute_step_ready_o =
    uop_state_q == UOP_IDLE && !accum_load_active_q && array_step_ready;
  // 最后一拍 capture 与结果寄存在同沿完成；登记排空条件，切断 PE pending
  // 经 L1 仲裁一直延伸到 GROUP_REQUANT 状态寄存器的组合控制路径。
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)output_compute_drained_q<=1'b0;
    else if(accum_clear_i || direct_step_accept)output_compute_drained_q<=1'b0;
    else output_compute_drained_q<=!array_pipeline_pending &&
      !(|result_capture_valid_q[RESULT_CAPTURE_STAGES-2:0]);

  end
  assign output_prepare_done_o = output_prepare_i && output_compute_drained_q &&
      (compact_c_i || result_store_prepared);
  // compact-C 只消费已在 capture 沿登记的 row0；RAM 快照可与写回并行排空。
  assign compute_pipeline_pending_o = array_pipeline_pending || (result_store_pending && !compact_c_i);
  assign array_uop_ready_o =
    uop_state_q == UOP_IDLE && uop_request_supported &&
    !accum_clear_i && !accum_load_active_q && !output_prepare_i &&
    !compute_step_i && !operand_load_valid_i;
  assign array_uop_rsp_valid_o = uop_state_q == UOP_RESPONSE;

  /* 同步 A 缓存的信用覆盖 FIFO 与一个返回暂存槽。信用从 RAM 发射起
   * 保留到真实 PE 弹出为止，不用控制器请求距离代替存储安全检查。 */
  assign a_cache_ingress_push = use_a_cache_i && array_a_valid &&
    array_a_ready;
  // 不组合使用当拍 pop 信用，避免 FIFO 满转空时返回覆盖暂存槽。
  assign a_cache_read_ready_o = a_cache_reservation_count_q < CACHE_CREDIT_W'(OPERAND_FIFO_DEPTH+1);

  always @* begin
    array_uop_rsp_low_o = '0;
    array_uop_rsp_high_o = '0;
    if (uop_mode_q == 2'd1) begin
      array_uop_rsp_low_o = array_accums;
    end else begin
      for (integer row = 0; row < 4; row++) begin
        array_uop_rsp_low_o[row*48 +: 48] =
          array_accums[(row*4)*48 +: 48];
        array_uop_rsp_high_o[row*48 +: 48] =
          array_accums[(row*4+1)*48 +: 48];
      end
    end
  end

  // 结果 bank 为单写单读 BRAM；首两行实时旁路用于 compact RQ 与 raw partial。
  npu_matrix_result_tile_store #(.RESULT_BITS(RESULT_BITS)) u_result_store (
    .clk_i(clk_i),.reset_n(reset_n),.invalidate_output_i(accum_clear_i),
    .capture_valid_i(result_capture_valid_q[RESULT_CAPTURE_STAGES-1]),
    .topology_i(topology_i),.capture_a_group_i(result_capture_tag_last[5:2]),
    .capture_b_group_i(result_capture_tag_last[1:0]),.capture_data_i(captured_result),
    .capture_pending_o(result_store_pending),
    .consume_i(output_packet_consume_i),
    .prepare_i(output_prepare_i && !compact_c_i && !(|result_capture_valid_q) && !array_pipeline_pending),
    .pair_i(output_pair_select_i),.compact_i(output_compact_row_i),
    .prepared_o(result_store_prepared),.low_o(output_low_o),.high_o(output_high_o),
    .raw_partial_o(group_requant_partial_o)
  );

  npu_reconfigurable_matrix_vector_array #(
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),
    .OPERAND_FIFO_DEPTH(OPERAND_FIFO_DEPTH),
    .W4A8_ONLY(W4A8_ONLY)
  ) u_array (
    .parallel_mode_i(use_parallel),.parallel_i(parallel_i),.parallel_ready_o(parallel_ready_o),
    .parallel_o(parallel_o),.parallel_result_ready_i(parallel_result_ready_i),
    .clk_i(clk_i),
    .reset_n(reset_n),
    .config_valid_i(array_config_valid),
    .topology_i(array_config_topology),
    .dtype_i(array_config_dtype),
    .w4a8_i(array_config_w4a8),
    .w6a8_i(array_config_w6a8),
    .operand_clear_i(array_operand_clear),
    .a_valid_i(array_a_valid),
    .a_ready_o(array_a_ready),
    .a_empty_after_o(unused_a_empty_after),
    .b_valid_i(array_b_valid),
    .b_ready_o(array_b_ready),
    .b_empty_after_o(unused_b_empty_after),
    .a_root_operands_i(array_a_roots),
    .b_root_operands_i(array_b_roots),
    .accum_clear_i(array_accum_clear),
    .accum_load_valid_i(array_accum_load_valid),
    .accum_load_ready_o(array_accum_load_ready),
    .accum_control_context_i(array_accum_control_context),
    .accum_read_context_i(array_accum_read_context),
    .accum_load_mask_i(array_accum_load_mask),
    .accum_load_data_i(array_accum_load_data),
    .step_valid_i(array_step_valid),
    .step_ready_o(array_step_ready),
    .step_context_i(array_step_context),
    .a_group_i(array_a_group),
    .b_group_i(array_b_group),
    .a_advance_i(array_a_advance),
    .b_advance_i(array_b_advance),
    .pe_enable_i(array_pe_enable),
    .accums_o(array_accums),
    .physical_step_active_o(array_physical_step_active),
    .physical_active_pe_count_o(array_physical_active_pe_count),
    .pipeline_pending_o(array_pipeline_pending),
    .a_pop_o(a_cache_array_pop),
    .b_pop_o()
  );

  /* The cache RAM is synchronous.  The cycle after an accepted B-only
   * request, enqueue the matching A root independently of the B response.
   * The controller limits unconsumed cache reads to the array FIFO depth. */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      a_cache_read_pending_q <= 1'b0;
      a_cache_response_valid_q <= 1'b0;
      a_cache_response_data_q <= 64'd0;
      a_cache_reservation_count_q <= '0;
    end else if (accum_clear_i) begin
      a_cache_read_pending_q <= 1'b0;
      a_cache_response_valid_q <= 1'b0;
      a_cache_reservation_count_q <= '0;
    end else begin
      a_cache_read_pending_q <= a_cache_read_valid_i;
      case ({a_cache_read_valid_i, a_cache_array_pop})
        2'b10: a_cache_reservation_count_q <=
          a_cache_reservation_count_q + 1'b1;
        2'b01: a_cache_reservation_count_q <=
          a_cache_reservation_count_q - 1'b1;
        default: begin end
      endcase

      /* A staged root has priority at the array ingress.  If it drains on
       * the same edge that the synchronous cache returns another root, that
       * response replaces it in the staging slot.  With the FIFO-plus-one credit
       * contract, a pending response can never need a second staging slot. */
      if (a_cache_response_valid_q) begin
        if (a_cache_ingress_push) begin
          if (a_cache_read_pending_q) begin
            a_cache_response_valid_q <= 1'b1;
            a_cache_response_data_q <= a_cache_read_data;
          end else begin
            a_cache_response_valid_q <= 1'b0;
          end
        end
      end else if (a_cache_read_pending_q && !a_cache_ingress_push) begin
        a_cache_response_valid_q <= 1'b1;
        a_cache_response_data_q <= a_cache_read_data;
      end
    end
  end

`ifndef SYNTHESIS
  always @(posedge clk_i) begin
    if (a_cache_read_valid_i && !a_cache_read_ready_o)
      $fatal(1, "Direct A-cache read issued without an A-ingress credit");
    if (a_cache_response_valid_q && a_cache_read_pending_q &&
        !a_cache_ingress_push)
      $fatal(1, "Direct A-cache response staging slot overflowed");
  end
`endif

  // Payload is valid only while accum_load_active_q is set.
  always_ff @(posedge clk_i)
    if (accum_load_valid_i && accum_load_ready_o)
      accum_load_data_q <= accum_load_data_i;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      accum_load_active_q <= 1'b0;
      accum_load_row_group_q <= 2'd0;
      accum_load_pair_q <= 3'd0;
    end else begin
      if (accum_load_valid_i && accum_load_ready_o) begin
        accum_load_active_q <= 1'b1;
        accum_load_row_group_q <= 2'd0;
        accum_load_pair_q <= accum_load_pair_i;
      end else if (accum_load_active_q && array_accum_load_ready) begin
        if (accum_load_row_group_q == accum_load_last_a_group)
          accum_load_active_q <= 1'b0;
        else
          accum_load_row_group_q <= accum_load_row_group_q + 1'b1;
      end
      if (accum_clear_i)
        accum_load_active_q <= 1'b0;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      result_capture_valid_q <= '0;
      for (integer stage = 0; stage < RESULT_CAPTURE_STAGES; stage++)
        result_capture_tag_q[stage] <= '0;
    end else if (accum_clear_i) begin
      result_capture_valid_q <= '0;
    end else begin
      result_capture_valid_q <= {
        result_capture_valid_q[RESULT_CAPTURE_STAGES-2:0],
        direct_step_accept && compute_capture_result_i};
      if (direct_step_accept && compute_capture_result_i)
        result_capture_tag_q[0] <=
          {compute_context_i, compute_a_group_i, compute_b_group_i};
      for (integer stage = 1; stage < RESULT_CAPTURE_STAGES; stage++)
        if (result_capture_valid_q[stage-1])
          result_capture_tag_q[stage] <= result_capture_tag_q[stage-1];
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      uop_state_q <= UOP_IDLE;
      uop_mode_q <= 2'd0;
      uop_dtype_q <= NPU_DTYPE_INT8;
      uop_row_mask_q <= 16'd0;
      uop_col_mask_q <= 16'd0;
      uop_row_operands_q <= '0;
      uop_col_operands_q <= '0;
    end else begin
      case (uop_state_q)
        UOP_IDLE: begin
          if (uop_accept) begin
            uop_mode_q <= array_uop_mode_i;
            uop_dtype_q <= array_uop_dtype_i;
            uop_row_mask_q <= array_uop_row_mask_i;
            uop_col_mask_q <= array_uop_col_mask_i;
            uop_row_operands_q <= array_uop_row_operands_i;
            uop_col_operands_q <= array_uop_col_operands_i;
            uop_state_q <= UOP_CLEAR;
          end
        end
        UOP_CLEAR:
          uop_state_q <= UOP_LOAD;
        UOP_LOAD: begin
          if (array_a_ready && array_b_ready)
            uop_state_q <= UOP_ISSUE;
        end
        UOP_ISSUE: begin
          if (array_step_ready)
            uop_state_q <= UOP_DRAIN;
        end
        UOP_DRAIN: begin
          if (!array_pipeline_pending)
            uop_state_q <= UOP_RESPONSE;
        end
        UOP_RESPONSE:
          uop_state_q <= UOP_IDLE;
        default:
          uop_state_q <= UOP_IDLE;
      endcase
    end
  end

  // 从首包可见到末包物理执行均属于计算窗口，包含首包背压和中间FIFO空泡。
  logic parallel_group_open_q;
  wire parallel_step_accept = use_parallel && parallel_i.valid && parallel_ready_o;
  wire compute_window_active = compute_step_i || array_physical_step_active ||
      (use_parallel && (parallel_group_open_q || parallel_i.valid));
  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) parallel_group_open_q<=0;
    else if(perf_clear_i) parallel_group_open_q<=0;
    else if(parallel_step_accept) begin
      if(parallel_i.first) parallel_group_open_q<=!parallel_i.last;
      else if(parallel_i.last) parallel_group_open_q<=0;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      compute_window_cycles_o <= 64'd0;
      active_step_cycles_o <= 64'd0;
      active_pe_slots_o <= 64'd0;
      available_pe_slots_o <= 64'd0;
    end else if (perf_clear_i) begin
      compute_window_cycles_o <= 64'd0;
      active_step_cycles_o <= 64'd0;
      active_pe_slots_o <= 64'd0;
      available_pe_slots_o <= 64'd0;
    end else begin
      if (compute_window_active) begin
        compute_window_cycles_o <= compute_window_cycles_o + 1'b1;
        available_pe_slots_o <= available_pe_slots_o + 64'(PHYSICAL_PE_COUNT);
      end
      // 接受与物理执行相差一拍，不能用上一拍physical_valid门控当前接受计数。
      if (direct_step_accept || (use_parallel && parallel_i.valid && parallel_ready_o)) begin
        active_step_cycles_o <= active_step_cycles_o + 1'b1;
      end
      if (array_physical_step_active)
        active_pe_slots_o <= active_pe_slots_o +
          {56'd0, array_physical_active_pe_count};
    end
  end

  wire unused_output_shift = ^{
    output_shift_i, unused_a_empty_after, unused_b_empty_after
  };

endmodule
