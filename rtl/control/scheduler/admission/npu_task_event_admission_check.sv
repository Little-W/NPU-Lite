// 检查提交任务的 Event 引用，并将软件给出的 ID 补成当前代际的完整引用。
module npu_task_event_admission_check #(
  parameter int unsigned EVENT_COUNT = 255
) (
  input  logic [11:0] wait0_ref_i,
  input  logic [11:0] wait1_ref_i,
  input  logic [11:0] signal_ref_i,
  input  logic [6:0] wait0_entry_i,
  input  logic [6:0] wait1_entry_i,
  input  logic [6:0] signal_entry_i,
  input  logic wait0_rsp_valid_i,
  input  logic wait1_rsp_valid_i,
  input  logic signal_rsp_valid_i,
  input  logic inline_rearm_i,
  input  logic signal_has_waiter_i,
  output logic [11:0] wait0_resolved_o,
  output logic [11:0] wait1_resolved_o,
  output logic [11:0] signal_resolved_o,
  output logic resources_valid_o
);
  import npu_rtl_pkg::*;

  always_comb begin
    wait0_resolved_o = wait0_ref_i;
    wait1_resolved_o = wait1_ref_i;
    signal_resolved_o = signal_ref_i;

    if ((wait0_ref_i != NPU_EVENT_NONE) &&
        (wait0_ref_i[7:0] < 8'(EVENT_COUNT)))
      wait0_resolved_o = {wait0_entry_i[6:3], wait0_ref_i[7:0]};
    if ((wait1_ref_i != NPU_EVENT_NONE) &&
        (wait1_ref_i[7:0] < 8'(EVENT_COUNT)))
      wait1_resolved_o = {wait1_entry_i[6:3], wait1_ref_i[7:0]};
    if ((signal_ref_i != NPU_EVENT_NONE) &&
        (signal_ref_i[7:0] < 8'(EVENT_COUNT)))
      signal_resolved_o = {signal_entry_i[6:3], signal_ref_i[7:0]};

    resources_valid_o = wait0_rsp_valid_i && wait1_rsp_valid_i &&
                        signal_rsp_valid_i;
    if ((wait0_ref_i != NPU_EVENT_NONE) &&
        ((wait0_ref_i[7:0] >= 8'(EVENT_COUNT)) ||
         (wait0_entry_i[2:0] == NPU_EVENT_FREE)))
      resources_valid_o = 1'b0;
    if ((wait1_ref_i != NPU_EVENT_NONE) &&
        ((wait1_ref_i[7:0] >= 8'(EVENT_COUNT)) ||
         (wait1_entry_i[2:0] == NPU_EVENT_FREE)))
      resources_valid_o = 1'b0;

    if (inline_rearm_i) begin
      if ((wait0_ref_i != NPU_EVENT_NONE) ||
          (wait1_ref_i != NPU_EVENT_NONE) ||
          (signal_ref_i == NPU_EVENT_NONE) ||
          (signal_ref_i[7:0] >= 8'(EVENT_COUNT)) ||
          (signal_entry_i[2:0] == NPU_EVENT_FREE))
        resources_valid_o = 1'b0;
    end else if (signal_ref_i != NPU_EVENT_NONE) begin
      if ((signal_ref_i[7:0] >= 8'(EVENT_COUNT)) ||
          (signal_entry_i[2:0] != NPU_EVENT_FREE) ||
          signal_has_waiter_i ||
          (signal_resolved_o == wait0_resolved_o) ||
          (signal_resolved_o == wait1_resolved_o))
        resources_valid_o = 1'b0;
    end
  end
endmodule
