/*
 * Direct-array Matrix engine. Descriptor validation selects supported
 * general GEMM layouts; all matrix multiplication uses the shared PE array.
 */
module npu_matrix_direct_array_engine #(
  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter int unsigned FAST_L1_DATA_W = 256,
  parameter int unsigned OPERAND_FIFO_DEPTH = PHYSICAL_PE_COUNT >= 16 ? 8 : 2,
  parameter bit W4A8_ONLY = 1'b0,
  parameter bit MQR1_REQUANT_ENABLE = 1'b1
) (
  input  logic          clk_i,
  input  logic          reset_n,
  output logic activation_sum_capable_o,activation_sum_valid_o,
  output logic signed [31:0] activation_sum_o,
  output logic fast_l1_req_valid_o,input logic fast_l1_req_ready_i,
  output logic [20:0] fast_l1_req_addr_o,
  output logic [FAST_L1_DATA_W/64-1:0] fast_l1_req_mask_o,
  input logic fast_l1_rsp_valid_i,output logic fast_l1_rsp_ready_o,
  input logic [FAST_L1_DATA_W-1:0] fast_l1_rsp_data_i,input logic [2:0] fast_l1_rsp_status_i,
  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  // Private parent/child result route, independent of the public ISA.
  input  logic          result_only_i,
  output logic          task_supported_o,
  output logic          direct_array_candidate_o,
  output logic          local_psum_valid_o,
  output logic          matrix_array_issue_o,
  output logic [63:0]   compute_window_cycles_o,
  output logic [63:0]   active_step_cycles_o,
  output logic [63:0]   active_pe_slots_o,
  output logic [63:0]   available_pe_slots_o,
  output logic [16*32-1:0] direct_result_o,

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

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i,
  output logic          panel_req_valid_o,
  input  logic          panel_req_ready_i,
  output logic          panel_req_write_o,
  output logic          panel_req_b_only_o,
  output logic          panel_req_compact_a_o,
  output logic [1:0]    panel_req_dtype_o,
  output logic [20:0]   panel_req_a_base_o,
  output logic [20:0]   panel_req_b_base_o,
  output logic [20:0]   panel_req_c_base_o,
  output logic [14:0]   panel_req_group_o,
  output logic [2:0]    panel_req_pair_o,
  output logic [16*64-1:0] panel_req_wdata_o,
  input  logic          panel_rsp_valid_i,
  output logic          panel_rsp_ready_o,
  input  logic [32*64-1:0] panel_rsp_rdata_i,
  input  logic [2:0]    panel_rsp_status_i
);

  logic legacy_task_ready,legacy_done_valid;
  logic [7:0] legacy_done_status;
  logic [47:0] legacy_done_fault;
  logic [63:0] legacy_done_progress;
  logic fast_candidate,fast_active,fast_clear,fast_task_ready,fast_done;
  logic [7:0] fast_status;
  logic [47:0] fast_fault;
  logic [63:0] fast_progress;
  logic [511:0] fast_result;
  logic signed [31:0] fast_activation_sum;
  assign activation_sum_capable_o=private_sum_capable;
  assign activation_sum_valid_o=private_sum_valid;
  assign activation_sum_o=fast_activation_sum;
  npu_matrix_parallel_pkg::parallel_step_t parallel_request;
  npu_matrix_parallel_pkg::parallel_result_t parallel_result;
  logic parallel_ready,parallel_result_ready;
  assign task_ready_o=legacy_task_ready && !fast_active && (!fast_candidate || fast_task_ready);
  assign done_valid_o=fast_active ? fast_done : legacy_done_valid;
  assign done_status_o=fast_active ? fast_status : legacy_done_status;
  assign done_fault_addr_o=fast_active ? fast_fault : legacy_done_fault;
  assign done_progress_o=fast_active ? fast_progress : legacy_done_progress;
  logic tile_write_write;logic [1023:0] tile_rsp_data;
  logic tile_active,tile_compact_c,tile_write_valid,tile_write_ready,tile_rsp_valid,tile_rsp_ready;
  logic [20:0] tile_write_base;logic [2:0] tile_write_pair,tile_rsp_status;
  logic [1023:0] tile_write_data;
  logic [1:0] parallel_dtype;logic parallel_w4;
  logic private_sum_capable,private_sum_valid;
  generate if(PHYSICAL_PE_COUNT==128)begin:g_parallel_group
    npu_matrix_parallel_execution #(.DATA_W(FAST_L1_DATA_W)) u_execution(
      .clk_i,.reset_n,.task_valid_i(task_valid_i && legacy_task_ready && !fast_active),
      .task_ready_o(fast_task_ready),.opcode_i,.command_id_i,.desc_i,.result_only_i,.w4_only_i(W4A8_ONLY),
      .candidate_o(fast_candidate),.active_o(fast_active),.array_clear_o(fast_clear),
      .sum_capable_o(private_sum_capable),.sum_valid_o(private_sum_valid),.sum_o(fast_activation_sum),
      .dtype_o(parallel_dtype),.w4_o(parallel_w4),.array_o(parallel_request),.array_ready_i(parallel_ready),
      .array_i(parallel_result),.array_result_ready_o(parallel_result_ready),
      .done_valid_o(fast_done),.done_ready_i(done_ready_i),.done_status_o(fast_status),
      .done_fault_o(fast_fault),.done_progress_o(fast_progress),.result_o(fast_result),
      .mem_req_valid_o(fast_l1_req_valid_o),.mem_req_ready_i(fast_l1_req_ready_i),.mem_req_addr_o(fast_l1_req_addr_o),.mem_req_mask_o(fast_l1_req_mask_o),
      .mem_rsp_valid_i(fast_l1_rsp_valid_i),.mem_rsp_ready_o(fast_l1_rsp_ready_o),
      .mem_rsp_data_i(fast_l1_rsp_data_i),.mem_rsp_status_i(fast_l1_rsp_status_i),
      .tile_active_o(tile_active),.compact_c_o(tile_compact_c),.write_valid_o(tile_write_valid),.write_write_o(tile_write_write),
      .write_ready_i(tile_write_ready),.write_base_o(tile_write_base),.write_pair_o(tile_write_pair),
      .write_data_o(tile_write_data),.write_rsp_valid_i(tile_rsp_valid),.write_rsp_ready_o(tile_rsp_ready),
      .write_rsp_status_i(tile_rsp_status),.write_rsp_data_i(tile_rsp_data));
  end else begin:g_no_parallel_group
    assign {fast_candidate,fast_active,fast_clear,fast_done,fast_task_ready}=0;
    assign {private_sum_capable,private_sum_valid}=0;assign fast_activation_sum=0;
    assign fast_status=0;assign fast_fault=0;assign fast_progress=0;assign fast_result=0;
    assign parallel_request='0;assign parallel_result_ready=1;assign parallel_dtype=npu_engine_pkg::NPU_DTYPE_INT8;
    assign parallel_w4=1;assign fast_l1_req_valid_o=0;assign fast_l1_req_addr_o=0;assign fast_l1_req_mask_o=0;assign fast_l1_rsp_ready_o=0;
    assign tile_write_write=0;assign tile_active=0;assign tile_compact_c=0;assign tile_write_valid=0;assign tile_write_base=0;
    assign tile_write_pair=0;assign tile_write_data=0;assign tile_rsp_ready=0;
  end endgenerate

  logic accum_clear;
  logic accum_restart;
  logic accum_load_valid;
  logic accum_load_ready;
  logic [2:0] accum_load_pair;
  logic [16*64-1:0] accum_load_data;
  logic output_shift;
  logic [2:0] output_pair_select;
  logic output_compact_row;
  logic compute_step;
  logic compute_step_ready;
  logic [3:0] compute_context;
  logic [3:0] compute_a_group;
  logic [1:0] compute_b_group;
  logic compute_last_context;
  logic compute_capture_result;
  logic [1:0] dtype;
  logic w4a8;
  logic w6a8;
  logic [1:0] topology;
  logic [4:0] logical_m;
  logic [4:0] logical_n;
  logic compact_a;
  logic compact_c;
  logic output_packet_consume;
  logic a_cache_write_valid;
  logic [8:0] a_cache_write_index;
  logic [63:0] a_cache_write_data;
  logic a_cache_read_valid;
  logic [8:0] a_cache_read_index;
  logic a_cache_read_ready;
  logic use_a_cache;
  logic operand_load_valid;
  logic operand_load_ready;
  logic [32*64-1:0] operand_panel_data;
  logic [16*32-1:0] output_low;
  logic [16*32-1:0] output_high;
  logic [16*32-1:0] group_requant_partial;
  logic compute_pipeline_pending;
  logic compute_datapath_pipeline_pending;
  logic compute_datapath_step_ready;
  logic compute_step_issued;
  logic [3:0] issued_compute_context;
  logic [3:0] issued_compute_a_group;
  logic [1:0] issued_compute_b_group;
  logic issued_compute_last_context;
  logic issued_compute_capture_result;
  logic [11:0] compute_command_payload;
  logic [11:0] issued_compute_command_payload;
  logic compute_command_empty_after;
  logic output_prepare;
  logic output_prepare_done;
  logic array_datapath_uop_ready;
  logic raw_panel_req_valid;
  logic raw_panel_req_ready;
  logic raw_panel_req_write;
  logic raw_panel_req_b_only;
  logic raw_panel_req_compact_a;
  logic [1:0] raw_panel_req_dtype;
  logic [20:0] raw_panel_req_a_base;
  logic [20:0] raw_panel_req_b_base;
  logic [20:0] raw_panel_req_c_base;
  logic [14:0] raw_panel_req_group;
  logic [2:0] raw_panel_req_pair;
  logic [16*64-1:0] raw_panel_req_wdata;
  logic panel_read_hold_valid_q;
  logic panel_read_hold_b_only_q;
  logic panel_read_hold_compact_a_q;
  logic [1:0] panel_read_hold_dtype_q;
  logic [20:0] panel_read_hold_a_base_q;
  logic [20:0] panel_read_hold_b_base_q;
  logic [20:0] panel_read_hold_c_base_q;
  logic [14:0] panel_read_hold_group_q;
  logic [2:0] panel_read_hold_pair_q;

  /* A one-entry read-request skid decouples cached-A reservation from Panel
   * backpressure.  Read payload is only 101 bits; write data stays on the
   * controller's existing stable output path, avoiding a duplicate 1024-bit
   * register. */
  assign raw_panel_req_ready = raw_panel_req_write
    ? (!panel_read_hold_valid_q && panel_req_ready_i)
    : (!panel_read_hold_valid_q || panel_req_ready_i);
  logic legacy_panel_rsp_ready;
  logic legacy_l1_valid,legacy_l1_write,legacy_l1_rsp_ready;
  logic [20:0] legacy_l1_addr;logic [63:0] legacy_l1_data;logic [7:0] legacy_l1_strobe;
  assign tile_write_ready=tile_compact_c ? l1_req_ready_i : panel_req_ready_i;
  assign tile_rsp_valid=tile_compact_c ? l1_rsp_valid_i : panel_rsp_valid_i;
  assign tile_rsp_data=tile_compact_c ? {960'd0,l1_rsp_rdata_i} : panel_rsp_rdata_i[1023:0];
  assign tile_rsp_status=tile_compact_c ? l1_rsp_status_i : panel_rsp_status_i;
  assign panel_rsp_ready_o=tile_active ? (!tile_compact_c && tile_rsp_ready) : legacy_panel_rsp_ready;
  assign l1_req_valid_o=tile_active ? (tile_compact_c && tile_write_valid) : legacy_l1_valid;
  assign l1_req_write_o=tile_active ? tile_write_write : legacy_l1_write;
  assign l1_req_addr_o=tile_active ? tile_write_base+{15'd0,tile_write_pair,3'b000} : legacy_l1_addr;
  assign l1_req_wdata_o=tile_active ? tile_write_data[63:0] : legacy_l1_data;
  assign l1_req_wstrb_o=tile_active ? 8'hff : legacy_l1_strobe;
  assign l1_rsp_ready_o=tile_active ? (tile_compact_c && tile_rsp_ready) : legacy_l1_rsp_ready;
  assign panel_req_valid_o = tile_active ? (!tile_compact_c && tile_write_valid) :
      panel_read_hold_valid_q || raw_panel_req_valid;
  assign panel_req_write_o = tile_active ? tile_write_write : panel_read_hold_valid_q
    ? 1'b0 : raw_panel_req_write;
  assign panel_req_b_only_o = tile_active ? 1'b0 : panel_read_hold_valid_q
    ? panel_read_hold_b_only_q : raw_panel_req_b_only;
  assign panel_req_compact_a_o = tile_active ? 1'b0 : panel_read_hold_valid_q
    ? panel_read_hold_compact_a_q : raw_panel_req_compact_a;
  assign panel_req_dtype_o = tile_active ? npu_engine_pkg::NPU_DTYPE_INT32 : panel_read_hold_valid_q
    ? panel_read_hold_dtype_q : raw_panel_req_dtype;
  assign panel_req_a_base_o = tile_active ? 21'd0 : panel_read_hold_valid_q
    ? panel_read_hold_a_base_q : raw_panel_req_a_base;
  assign panel_req_b_base_o = tile_active ? 21'd0 : panel_read_hold_valid_q
    ? panel_read_hold_b_base_q : raw_panel_req_b_base;
  assign panel_req_c_base_o = tile_active ? tile_write_base : panel_read_hold_valid_q
    ? panel_read_hold_c_base_q : raw_panel_req_c_base;
  assign panel_req_group_o = tile_active ? 15'd0 : panel_read_hold_valid_q
    ? panel_read_hold_group_q : raw_panel_req_group;
  assign panel_req_pair_o = tile_active ? tile_write_pair : panel_read_hold_valid_q
    ? panel_read_hold_pair_q : raw_panel_req_pair;
  assign panel_req_wdata_o = tile_active ? tile_write_data : raw_panel_req_wdata;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      panel_read_hold_valid_q <= 1'b0;
      panel_read_hold_b_only_q <= 1'b0;
      panel_read_hold_compact_a_q <= 1'b0;
      panel_read_hold_dtype_q <= 2'd0;
      panel_read_hold_a_base_q <= 20'd0;
      panel_read_hold_b_base_q <= 20'd0;
      panel_read_hold_c_base_q <= 20'd0;
      panel_read_hold_group_q <= 15'd0;
      panel_read_hold_pair_q <= 3'd0;
    end else if (panel_read_hold_valid_q) begin
      if (panel_req_ready_i) begin
        panel_read_hold_valid_q <=
          raw_panel_req_valid && !raw_panel_req_write;
        if (raw_panel_req_valid && !raw_panel_req_write) begin
          panel_read_hold_b_only_q <= raw_panel_req_b_only;
          panel_read_hold_compact_a_q <= raw_panel_req_compact_a;
          panel_read_hold_dtype_q <= raw_panel_req_dtype;
          panel_read_hold_a_base_q <= raw_panel_req_a_base;
          panel_read_hold_b_base_q <= raw_panel_req_b_base;
          panel_read_hold_c_base_q <= raw_panel_req_c_base;
          panel_read_hold_group_q <= raw_panel_req_group;
          panel_read_hold_pair_q <= raw_panel_req_pair;
        end
      end
    end else if (raw_panel_req_valid && !raw_panel_req_write &&
                 !panel_req_ready_i) begin
      panel_read_hold_valid_q <= 1'b1;
      panel_read_hold_b_only_q <= raw_panel_req_b_only;
      panel_read_hold_compact_a_q <= raw_panel_req_compact_a;
      panel_read_hold_dtype_q <= raw_panel_req_dtype;
      panel_read_hold_a_base_q <= raw_panel_req_a_base;
      panel_read_hold_b_base_q <= raw_panel_req_b_base;
      panel_read_hold_c_base_q <= raw_panel_req_c_base;
      panel_read_hold_group_q <= raw_panel_req_group;
      panel_read_hold_pair_q <= raw_panel_req_pair;
    end
  end

  logic decoded_task_supported;

  assign task_supported_o = decoded_task_supported &&
    (!W4A8_ONLY ||
     (desc_i[449:448] == npu_engine_pkg::NPU_DTYPE_INT8 &&
      desc_i[451:450] == npu_engine_pkg::NPU_DTYPE_INT4));

  npu_matrix_direct_array_controller #(
    .W4A8_ONLY(W4A8_ONLY),
    .MQR1_REQUANT_ENABLE(MQR1_REQUANT_ENABLE),
    .OPERAND_FIFO_DEPTH(OPERAND_FIFO_DEPTH)
  ) u_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i && !fast_candidate && !fast_active),
    .task_ready_o(legacy_task_ready),
    .opcode_i(opcode_i),
    .command_id_i(command_id_i),
    .desc_i(desc_i),
    .result_only_i(result_only_i),
    .task_supported_o(decoded_task_supported),
    .done_valid_o(legacy_done_valid),
    .done_ready_i(done_ready_i && !fast_active),
    .done_status_o(legacy_done_status),
    .done_fault_addr_o(legacy_done_fault),
    .done_progress_o(legacy_done_progress),
    .l1_req_valid_o(legacy_l1_valid),
    .l1_req_ready_i(l1_req_ready_i && !tile_active),
    .l1_req_write_o(legacy_l1_write),
    .l1_req_addr_o(legacy_l1_addr),
    .l1_req_wdata_o(legacy_l1_data),
    .l1_req_wstrb_o(legacy_l1_strobe),
    .l1_rsp_valid_i(l1_rsp_valid_i && !tile_active),
    .l1_rsp_ready_o(legacy_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .panel_req_valid_o(raw_panel_req_valid),
    .panel_req_ready_i(raw_panel_req_ready),
    .panel_req_write_o(raw_panel_req_write),
    .panel_req_b_only_o(raw_panel_req_b_only),
    .panel_req_compact_a_o(raw_panel_req_compact_a),
    .panel_req_dtype_o(raw_panel_req_dtype),
    .panel_req_a_base_o(raw_panel_req_a_base),
    .panel_req_b_base_o(raw_panel_req_b_base),
    .panel_req_c_base_o(raw_panel_req_c_base),
    .panel_req_group_o(raw_panel_req_group),
    .panel_req_pair_o(raw_panel_req_pair),
    .panel_req_wdata_o(raw_panel_req_wdata),
    .panel_rsp_valid_i(panel_rsp_valid_i && !tile_active),
    .panel_rsp_ready_o(legacy_panel_rsp_ready),
    .panel_rsp_rdata_i(panel_rsp_rdata_i),
    .panel_rsp_status_i(panel_rsp_status_i),
    .accum_clear_o(accum_clear),
    .accum_restart_o(accum_restart),
    .accum_load_valid_o(accum_load_valid),
    .accum_load_ready_i(accum_load_ready),
    .accum_load_pair_o(accum_load_pair),
    .accum_load_data_o(accum_load_data),
    .compute_step_o(compute_step),
    .compute_step_ready_i(compute_step_ready),
    .compute_context_o(compute_context),
    .compute_a_group_o(compute_a_group),
    .compute_b_group_o(compute_b_group),
    .compute_last_context_o(compute_last_context),
    .compute_capture_result_o(compute_capture_result),
    .dtype_o(dtype),
    .w4a8_o(w4a8),
    .w6a8_o(w6a8),
    .topology_o(topology),
    .logical_m_o(logical_m),
    .logical_n_o(logical_n),
    .compact_a_o(compact_a), .compact_c_o(compact_c), .output_packet_consume_o(output_packet_consume),
    .output_pair_select_o(output_pair_select),
    .output_compact_row_o(output_compact_row),
    .output_prepare_o(output_prepare),
    .output_prepare_done_i(output_prepare_done),
    .operand_load_valid_o(operand_load_valid),
    .operand_load_ready_i(operand_load_ready),
    .operand_panel_data_o(operand_panel_data),
    .a_cache_write_valid_o(a_cache_write_valid),
    .a_cache_write_index_o(a_cache_write_index),
    .a_cache_write_data_o(a_cache_write_data),
    .a_cache_read_valid_o(a_cache_read_valid),
    .a_cache_read_index_o(a_cache_read_index),
    .a_cache_read_ready_i(a_cache_read_ready),
    .use_a_cache_o(use_a_cache),
    .compute_pipeline_pending_i(compute_pipeline_pending),
    .output_shift_o(output_shift),
    .output_low_i(output_low),
    .output_high_i(output_high)
  );

  /* Register only fields that change for each compute step.  Task-level
   * dtype, topology, compact-A and logical dimensions remain driven by the
   * controller's task registers.  Accumulator preload happens before the
   * first compute command is queued, so it must not observe an empty FIFO's
   * payload as its logical dimensions.  Two slots retain the array's
   * low/high physical phase cadence; drain includes the queued command so
   * completion cannot overtake registered work. */
  assign compute_command_payload = {
    compute_context, compute_a_group, compute_b_group,
    compute_last_context, compute_capture_result
  };

  npu_sync_fifo #(
    .WIDTH(12),
    .DEPTH(2),
    .CUT_READY(1'b1)
  ) u_compute_command_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(1'b0),
    .s_valid_i(compute_step),
    .s_ready_o(compute_step_ready),
    .s_data_i(compute_command_payload),
    .m_valid_o(compute_step_issued),
    .m_ready_i(compute_datapath_step_ready),
    .m_data_o(issued_compute_command_payload),
    .empty_after_o(compute_command_empty_after)
  );

  assign {
    issued_compute_context, issued_compute_a_group, issued_compute_b_group,
    issued_compute_last_context, issued_compute_capture_result
  } = issued_compute_command_payload;

  assign compute_pipeline_pending = compute_datapath_pipeline_pending ||
                                    !compute_command_empty_after;

  /* Performance counters are test-only observability signals. Production
   * completion uses compute_pipeline_pending_o instead. */
  /* verilator lint_off PINCONNECTEMPTY */
  npu_matrix_direct_array_datapath #(
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),
    .OPERAND_FIFO_DEPTH(OPERAND_FIFO_DEPTH),
    .W4A8_ONLY(W4A8_ONLY)
  ) u_datapath (
    .parallel_dtype_i(parallel_dtype),.parallel_w4a8_i(parallel_w4),.parallel_mode_i(fast_active),.parallel_clear_i(fast_clear),.parallel_i(parallel_request),
    .parallel_ready_o(parallel_ready),.parallel_o(parallel_result),.parallel_result_ready_i(parallel_result_ready),
    .clk_i(clk_i),
    .reset_n(reset_n),
    .perf_clear_i((task_valid_i && task_ready_o) ||
                  (array_uop_valid_i && array_uop_ready_o)),
    .accum_clear_i(accum_clear),
    .accum_restart_i(accum_restart),
    .accum_load_valid_i(accum_load_valid),
    .accum_load_ready_o(accum_load_ready),
    .accum_load_pair_i(accum_load_pair),
    .accum_load_data_i(accum_load_data),
    .output_shift_i(output_shift),
    .output_pair_select_i(output_pair_select),
    .output_compact_row_i(output_compact_row),
    .output_prepare_i(output_prepare),
    .output_prepare_done_o(output_prepare_done),
    .compute_step_i(compute_step_issued),
    .compute_step_ready_o(compute_datapath_step_ready),
    .compute_context_i(issued_compute_context),
    .compute_a_group_i(issued_compute_a_group),
    .compute_b_group_i(issued_compute_b_group),
    .compute_last_context_i(issued_compute_last_context),
    .compute_capture_result_i(issued_compute_capture_result),
    .dtype_i(dtype),
    .w4a8_i(w4a8),
    .w6a8_i(w6a8),
    .topology_i(topology),
    .logical_m_i(logical_m),
    .logical_n_i(logical_n),
    .compact_a_i(compact_a), .compact_c_i(compact_c), .output_packet_consume_i(output_packet_consume),
    .a_cache_write_valid_i(a_cache_write_valid),
    .a_cache_write_index_i(a_cache_write_index),
    .a_cache_write_data_i(a_cache_write_data),
    .a_cache_read_valid_i(a_cache_read_valid),
    .a_cache_read_index_i(a_cache_read_index),
    .a_cache_read_ready_o(a_cache_read_ready),
    .use_a_cache_i(use_a_cache),
    .operand_load_valid_i(operand_load_valid),
    .operand_load_ready_o(operand_load_ready),
    .operand_panel_data_i(operand_panel_data),
    .array_uop_valid_i(array_uop_valid_i && task_ready_o),
    .array_uop_ready_o(array_datapath_uop_ready),
    .array_uop_mode_i(array_uop_mode_i),
    .array_uop_start_i(array_uop_start_i),
    .array_uop_last_i(array_uop_last_i),
    .array_uop_dtype_i(array_uop_dtype_i),
    .array_uop_row_mask_i(array_uop_row_mask_i),
    .array_uop_col_mask_i(array_uop_col_mask_i),
    .array_uop_row_operands_i(array_uop_row_operands_i),
    .array_uop_col_operands_i(array_uop_col_operands_i),
    .array_uop_result_pair_i(array_uop_result_pair_i),
    .array_uop_rsp_valid_o(array_uop_rsp_valid_o),
    .array_uop_rsp_low_o(array_uop_rsp_low_o),
    .array_uop_rsp_high_o(array_uop_rsp_high_o),
    .output_low_o(output_low),
    .output_high_o(output_high),
    .group_requant_partial_o(group_requant_partial),
    .compute_pipeline_pending_o(compute_datapath_pipeline_pending),
    .compute_window_cycles_o(compute_window_cycles_o),
    .active_step_cycles_o(active_step_cycles_o),
    .active_pe_slots_o(active_pe_slots_o),
    .available_pe_slots_o(available_pe_slots_o)
  );
  /* verilator lint_on PINCONNECTEMPTY */

  assign direct_array_candidate_o = task_supported_o;
  assign local_psum_valid_o = 1'b0;
  assign matrix_array_issue_o = (compute_step && compute_step_ready) || (parallel_request.valid && parallel_ready);
  assign array_uop_ready_o = task_ready_o && array_datapath_uop_ready;
  /* GROUP_REQUANT consumes this registered, narrowed result without an L1 round trip.
   * Standalone Direct tasks keep their ordinary compact-C store behavior. */
  assign direct_result_o = fast_active ? fast_result : group_requant_partial;
endmodule
