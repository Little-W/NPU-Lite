/*
 * Scheduler OOC wrapper matching npu_single_core_top.  The standalone Event
 * query interface is tied inactive in the production integration, so it is
 * deliberately absent from this synthesis boundary.
 */
module npu_task_scheduler_actual_wrapper #(
  parameter int unsigned TASK_SLOTS = 8,
  parameter int unsigned EVENT_COUNT = 255
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          enable_i,
  input  logic          quiesce_i,
  input  logic          abort_i,
  input  logic          cfe_cmd_valid_i,
  output logic          cfe_cmd_ready_o,
  input  logic [127:0]  cfe_cmd_i,
  input  logic          cfe_desc_present_i,
  input  logic          cfe_desc_valid_i,
  input  logic [2047:0] cfe_desc_flat_i,
  input  logic [47:0]   input_base_i,
  input  logic [47:0]   weight_base_i,
  input  logic [47:0]   work_base_i,
  input  logic [47:0]   output_base_i,
  input  logic [47:0]   kv_base_i,
  input  logic [19:0]   param_l1_base_i,
  input  logic          cmd_id_lookup_valid_i,
  output logic          cmd_id_lookup_ready_o,
  input  logic [9:0]    cmd_id_lookup_id_i,
  output logic          cmd_id_lookup_rsp_valid_o,
  output logic          cmd_id_busy_o,
  output logic          dma_task_valid_o,
  input  logic          dma_task_ready_i,
  output logic [7:0]    dma_task_opcode_o,
  output logic [11:0]   dma_task_command_id_o,
  output logic [2047:0] dma_task_desc_flat_o,
  input  logic          dma_done_valid_i,
  output logic          dma_done_ready_o,
  input  logic [11:0]   dma_done_command_id_i,
  input  logic [7:0]    dma_done_status_i,
  input  logic [47:0]   dma_done_fault_addr_i,
  input  logic [63:0]   dma_done_progress_i,
  output logic          matrix_task_valid_o,
  input  logic          matrix_task_ready_i,
  output logic [7:0]    matrix_task_opcode_o,
  output logic [11:0]   matrix_task_command_id_o,
  output logic [2047:0] matrix_task_desc_flat_o,
  input  logic          matrix_done_valid_i,
  output logic          matrix_done_ready_o,
  input  logic [11:0]   matrix_done_command_id_i,
  input  logic [7:0]    matrix_done_status_i,
  input  logic [47:0]   matrix_done_fault_addr_i,
  input  logic [63:0]   matrix_done_progress_i,
  output logic          vector_task_valid_o,
  input  logic          vector_task_ready_i,
  output logic [7:0]    vector_task_opcode_o,
  output logic [11:0]   vector_task_command_id_o,
  output logic [2047:0] vector_task_desc_flat_o,
  input  logic          vector_done_valid_i,
  output logic          vector_done_ready_o,
  input  logic [11:0]   vector_done_command_id_i,
  input  logic [7:0]    vector_done_status_i,
  input  logic [47:0]   vector_done_fault_addr_i,
  input  logic [63:0]   vector_done_progress_i,
  output logic          complex_task_valid_o,
  input  logic          complex_task_ready_i,
  output logic [7:0]    complex_task_opcode_o,
  output logic [11:0]   complex_task_command_id_o,
  output logic [2047:0] complex_task_desc_flat_o,
  input  logic          complex_done_valid_i,
  output logic          complex_done_ready_o,
  input  logic [11:0]   complex_done_command_id_i,
  input  logic [7:0]    complex_done_status_i,
  input  logic [47:0]   complex_done_fault_addr_i,
  input  logic [63:0]   complex_done_progress_i,
  output logic          completion_valid_o,
  input  logic          completion_ready_i,
  output logic [11:0]   completion_command_id_o,
  output logic [3:0]    completion_engine_o,
  output logic [7:0]    completion_opcode_o,
  output logic [7:0]    completion_status_o,
  output logic [47:0]   completion_fault_addr_o,
  output logic [63:0]   completion_progress_o,
  output logic          completion_irq_success_o,
  output logic          completion_irq_error_o,
  input  logic          axi_ctl_valid_i,
  output logic          axi_ctl_ready_o,
  input  logic [1:0]    axi_ctl_op_i,
  input  logic [63:0]   axi_ctl_arg0_i,
  input  logic [63:0]   axi_ctl_arg1_i,
  input  logic          axi_ctl_cancel_i,
  output logic          axi_ctl_rsp_valid_o,
  input  logic          axi_ctl_rsp_ready_i,
  output logic [63:0]   axi_ctl_rsp_data_o,
  output logic          matrix_done_protocol_error_o,
  output logic          scheduler_idle_o,
  output logic          scheduler_quiescent_o,
  output logic [3:0]    engine_quiescent_o,
  output logic [15:0]   task_occupancy_o
);
  logic unused_event_query_found;
  logic [2:0] unused_event_query_state;
  logic [11:0] unused_event_query_producer;
  logic unused_task_query_found;
  logic [3:0] unused_task_query_state;
  logic [7:0] unused_task_query_status;
  logic [47:0] unused_task_query_fault_addr;
  logic [63:0] unused_task_query_progress;
  logic [31:0] unused_task_query_user_tag;
  logic [11:0] unused_task_query_signal_event;
  logic [31:0] unused_task_query_error_info;
  logic [15:0] unused_task_query_done_flags;
  logic unused_task_ack_ready;

  npu_task_scheduler #(
    .TASK_SLOTS(TASK_SLOTS),
    .EVENT_COUNT(EVENT_COUNT)
  ) u_scheduler (
    .event_clear_i(1'b0),
    .event_query_valid_i(1'b0),
    .event_query_ref_i(12'd0),
    .event_query_found_o(unused_event_query_found),
    .event_query_state_o(unused_event_query_state),
    .event_query_producer_command_id_o(unused_event_query_producer),
    .task_query_valid_i(1'b0),
    .task_query_command_id_i(12'd0),
    .task_query_found_o(unused_task_query_found),
    .task_query_state_o(unused_task_query_state),
    .task_query_status_o(unused_task_query_status),
    .task_query_fault_addr_o(unused_task_query_fault_addr),
    .task_query_progress_o(unused_task_query_progress),
    .task_query_user_tag_o(unused_task_query_user_tag),
    .task_query_signal_event_o(unused_task_query_signal_event),
    .task_query_error_info_o(unused_task_query_error_info),
    .task_query_done_flags_o(unused_task_query_done_flags),
    .task_ack_valid_i(1'b0),
    .task_ack_command_id_i(12'd0),
    .task_ack_ready_o(unused_task_ack_ready),
    .*
  );
endmodule
