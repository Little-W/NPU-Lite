// 软件 QUERY/WAIT/FENCE 事务、超时计数与接收时任务快照。握手及事务优先级保持原设计。
module npu_task_scheduler_control_transaction #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned EVENT_COUNT = 255,
  localparam int unsigned TASK_IDX_W = (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS),
  localparam int unsigned TASK_COUNT_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS + 1),
  localparam int unsigned EVENT_ADDR_W =
    (EVENT_COUNT <= 1) ? 1 : $clog2(EVENT_COUNT)
) (
  input logic clk_i, input logic reset_n,
  input npu_task_scheduler_partition_pkg::scheduler_control_transaction_req_t req_i,
  output npu_task_scheduler_partition_pkg::scheduler_control_transaction_rsp_t rsp_o,
  input logic [TASK_SLOTS-1:0] ctl_fence_accept_target ,
  input logic [TASK_COUNT_W-1:0] ctl_fence_scan_next_failure_rank ,
  input logic [TASK_SLOTS-1:0] ctl_fence_scan_next_target ,
  input logic [TASK_RESULT_FAULT_MSB:0] ctl_query_result ,
  input logic [TASK_IDX_W-1:0] ctl_query_select ,
  input logic [TASK_IDX_W-1:0] task_age_rank_q [TASK_SLOTS],
  input logic [3:0] task_engine_q [TASK_SLOTS],
  input logic [2:0] task_error_stage_q [TASK_SLOTS],
  input logic  task_notify_q [TASK_SLOTS],
  input logic [7:0] task_opcode_q [TASK_SLOTS],
  input logic [11:0] task_signal_q [TASK_SLOTS],
  input logic [3:0] task_state_q [TASK_SLOTS],
  output logic [TASK_IDX_W-1:0] ctl_ack_slot_q ,
  output logic [TASK_COUNT_W-1:0] ctl_fence_failure_rank_q ,
  output logic [TASK_IDX_W-1:0] ctl_fence_scan_slot_q ,
  output logic [TASK_SLOTS-1:0] ctl_fence_snapshot_engine_result_q ,
  output logic [7:0] ctl_fence_snapshot_status_q [TASK_SLOTS],
  output logic [TASK_SLOTS-1:0] ctl_fence_snapshot_terminal_q ,
  output logic [TASK_SLOTS-1:0] ctl_fence_target_q ,
  output logic [TASK_IDX_W-1:0] ctl_fence_target_rank_q [TASK_SLOTS]
);
  import npu_rtl_pkg::*;
  import npu_task_scheduler_pkg::*;
  import npu_task_scheduler_partition_pkg::*;
  localparam int unsigned MATRIX_ACTIVE_ENTRIES = 2;
  localparam int unsigned TASK_RESULT_W = 116;
  localparam int unsigned TASK_RESULT_STATUS_LSB = 112;
  localparam int unsigned TASK_RESULT_FAULT_MSB = 111;
  localparam int unsigned DMA_DISPATCH_DESC_W = 1512;
  localparam int unsigned MATRIX_DISPATCH_DESC_W = 2048;
  localparam int unsigned VECTOR_DISPATCH_DESC_W = 1128;
  localparam int unsigned COMPLEX_DISPATCH_DESC_W = 2048;
  logic  abort_i ;
  logic [63:0] axi_ctl_arg0_i ;
  logic [63:0] axi_ctl_arg1_i ;
  logic  axi_ctl_cancel_i ;
  logic [1:0] axi_ctl_op_i ;
  logic  axi_ctl_ready_o ;
  logic  axi_ctl_rsp_ready_i ;
  logic  axi_ctl_valid_i ;
  logic  ctl_ack_release_q ;
  logic  ctl_active_q ;
  logic [11:0] ctl_arg0_q ;
  logic [31:0] ctl_arg1_q ;
  logic [18:0] ctl_event_eval_data_q ;
  event_read3_kind_e  ctl_event_eval_kind_q ;
  logic [11:0] ctl_event_eval_ref_q ;
  logic  ctl_event_eval_valid_q ;
  logic  ctl_fence_pending ;
  logic  ctl_fence_scan_last ;
  logic [7:0] ctl_fence_scan_next_status ;
  logic [7:0] ctl_fence_status_q ;
  logic [1:0] ctl_op_q ;
  logic  ctl_query_found ;
  logic [7:0] ctl_query_status_value ;
  logic [63:0] ctl_rsp_data_q ;
  logic  ctl_rsp_valid_q ;
  logic [31:0] ctl_wait_count_q ;
  logic  ctl_wait_resolved_q ;
  assign abort_i=req_i.abort_i;
  assign axi_ctl_arg0_i=req_i.axi_ctl_arg0_i;
  assign axi_ctl_arg1_i=req_i.axi_ctl_arg1_i;
  assign axi_ctl_cancel_i=req_i.axi_ctl_cancel_i;
  assign axi_ctl_op_i=req_i.axi_ctl_op_i;
  assign axi_ctl_ready_o=req_i.axi_ctl_ready_o;
  assign axi_ctl_rsp_ready_i=req_i.axi_ctl_rsp_ready_i;
  assign axi_ctl_valid_i=req_i.axi_ctl_valid_i;
  assign ctl_event_eval_data_q=req_i.ctl_event_eval_data_q;
  assign ctl_event_eval_kind_q=req_i.ctl_event_eval_kind_q;
  assign ctl_event_eval_ref_q=req_i.ctl_event_eval_ref_q;
  assign ctl_event_eval_valid_q=req_i.ctl_event_eval_valid_q;
  assign ctl_fence_pending=req_i.ctl_fence_pending;
  assign ctl_fence_scan_last=req_i.ctl_fence_scan_last;
  assign ctl_fence_scan_next_status=req_i.ctl_fence_scan_next_status;
  assign ctl_query_found=req_i.ctl_query_found;
  assign ctl_query_status_value=req_i.ctl_query_status_value;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      ctl_active_q <= 1'b0;
      ctl_op_q <= 2'd0;
      ctl_arg0_q <= 12'd0;
      ctl_arg1_q <= 32'd0;
      ctl_wait_count_q <= 32'd0;
      ctl_wait_resolved_q <= 1'b0;
      ctl_rsp_valid_q <= 1'b0;
      ctl_rsp_data_q <= 64'd0;
      ctl_ack_release_q <= 1'b0;
      ctl_ack_slot_q <= '0;
      ctl_fence_target_q <= '0;
      ctl_fence_snapshot_terminal_q <= '0;
      ctl_fence_snapshot_engine_result_q <= '0;
      ctl_fence_scan_slot_q <= '0;
      ctl_fence_status_q <= NPU_STATUS_SUCCESS;
      ctl_fence_failure_rank_q <= TASK_COUNT_W'(TASK_SLOTS);
      for (int unsigned slot=0;slot<TASK_SLOTS;slot++) ctl_fence_target_rank_q[slot] <= '0;
      for (int unsigned slot=0;slot<TASK_SLOTS;slot++) ctl_fence_snapshot_status_q[slot] <= NPU_STATUS_SUCCESS;
    end else begin
      if (ctl_rsp_valid_q && axi_ctl_rsp_ready_i) begin
        ctl_rsp_valid_q <= 1'b0;
        if (ctl_ack_release_q) ctl_ack_release_q <= 1'b0;
      end
      if (axi_ctl_valid_i && axi_ctl_ready_o) begin
        ctl_op_q                <= axi_ctl_op_i;
        ctl_arg0_q              <= axi_ctl_arg0_i[11:0];
        ctl_arg1_q              <= axi_ctl_arg1_i[31:0];
        ctl_wait_count_q        <= 32'd0;
        ctl_wait_resolved_q     <= 1'b0;
        ctl_ack_release_q       <= 1'b0;
        ctl_fence_target_q      <= '0;
        ctl_fence_snapshot_terminal_q <= '0;
        ctl_fence_snapshot_engine_result_q <= '0;
        ctl_fence_scan_slot_q   <= '0;
        ctl_fence_status_q      <= NPU_STATUS_SUCCESS;
        ctl_fence_failure_rank_q <= TASK_COUNT_W'(TASK_SLOTS);

        unique case (axi_ctl_op_i)
          NPU_CTL_QUERY: begin
            ctl_rsp_valid_q <= 1'b1;
            if ((|axi_ctl_arg0_i[63:10])
                || (|axi_ctl_arg1_i[63:3])
                || (axi_ctl_arg1_i[2:0] == 3'd7)) begin
              ctl_rsp_data_q <= {56'd0, NPU_STATUS_BAD_DESC};
            end else begin
              unique case (axi_ctl_arg1_i[2:0])
                3'd0: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {40'd0,
                       axi_ctl_arg0_i[11:0],
                       ctl_query_status_value,
                       software_task_state(task_state_q[ctl_query_select])}
                    : {40'd0, axi_ctl_arg0_i[11:0],
                       NPU_STATUS_NOT_FOUND, 4'd0};
                end
                3'd1: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {20'd0, task_signal_q[ctl_query_select],
                       22'd0,
                       axi_ctl_arg0_i[9:0]}
                    : 64'd0;
                end
                3'd2: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {16'd0,
                       ctl_query_result[TASK_RESULT_FAULT_MSB:64]}
                    : 64'd0;
                end
                3'd3: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? ctl_query_result[63:0] : 64'd0;
                end
                3'd4: begin
                  if (!ctl_query_found) begin
                    ctl_rsp_data_q <= 64'd2;
                  end else if (!terminal_state(
                               task_state_q[ctl_query_select])
                               || task_notify_q[ctl_query_select]) begin
                    ctl_rsp_data_q <= 64'd1;
                  end else begin
                    ctl_rsp_data_q    <= 64'd0;
                    ctl_ack_release_q <= 1'b1;
                    ctl_ack_slot_q    <= ctl_query_select;
                  end
                end
                3'd5: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {32'd0,
                       ((ctl_query_status_value ==
                         NPU_STATUS_SUCCESS)
                        ? 32'd0
                        : make_error_info(
                            task_error_stage_q[ctl_query_select],
                            ctl_query_status_value,
                            task_opcode_q[ctl_query_select]
                          ))}
                    : 64'd0;
                end
                3'd6: begin
                  ctl_rsp_data_q <= ctl_query_found
                    ? {48'd0,
                       (((task_error_stage_q[ctl_query_select] == 3'd5) &&
                         (ctl_query_status_value ==
                          NPU_STATUS_ABORTED))
                        ? 16'h0004 : 16'd0)}
                    : 64'd0;
                end
                default: ctl_rsp_data_q <= {56'd0, NPU_STATUS_BAD_DESC};
              endcase
            end
          end

          NPU_CTL_WAIT: begin
            if ((|axi_ctl_arg0_i[63:8])
                || (|axi_ctl_arg1_i[63:32])
                || (axi_ctl_arg0_i[7:0] == 8'hff)
                || (axi_ctl_arg0_i[7:0] >= 8'(EVENT_COUNT))) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_BAD_DESC};
              ctl_rsp_valid_q <= 1'b1;
            end else begin
              ctl_active_q <= 1'b1;
              ctl_wait_resolved_q <= 1'b0;
            end
          end

          NPU_CTL_FENCE: begin
            if ((|axi_ctl_arg0_i[63:4])
                || (|axi_ctl_arg1_i[63:32])) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_BAD_DESC};
              ctl_rsp_valid_q <= 1'b1;
            end else begin
              ctl_fence_target_q      <= ctl_fence_accept_target;
              for (int unsigned slot = 0;
                   slot < TASK_SLOTS; slot++) begin
                ctl_fence_target_rank_q[slot] <=
                  task_age_rank_q[slot];
                ctl_fence_snapshot_terminal_q[slot] <=
                  ctl_fence_accept_target[slot]
                  && terminal_state(task_state_q[slot]);
                ctl_fence_snapshot_engine_result_q[slot] <=
                  ctl_fence_accept_target[slot] &&
                  terminal_state(task_state_q[slot]) &&
                  (task_error_stage_q[slot] == 3'd4) &&
                  engine_has_result(task_engine_q[slot]);
                ctl_fence_snapshot_status_q[slot] <=
                  task_metadata_status(
                    task_error_stage_q[slot]
                  );
              end
              ctl_active_q <= 1'b1;
            end
          end

          default: begin
            ctl_rsp_data_q  <= {56'd0, NPU_STATUS_BAD_DESC};
            ctl_rsp_valid_q <= 1'b1;
          end
        endcase
      end

      if (ctl_active_q) begin
        if (axi_ctl_cancel_i
            && ((ctl_op_q == NPU_CTL_WAIT)
                || (ctl_op_q == NPU_CTL_FENCE))) begin
          ctl_active_q          <= 1'b0;
          ctl_fence_target_q    <= '0;
          ctl_fence_snapshot_terminal_q <= '0;
          ctl_fence_snapshot_engine_result_q <= '0;
          ctl_fence_scan_slot_q <= '0;
          ctl_wait_count_q      <= 32'd0;
          ctl_wait_resolved_q   <= 1'b0;
        end else if (ctl_op_q == NPU_CTL_WAIT) begin
          if (ctl_event_eval_valid_q) begin
            if ((ctl_event_eval_kind_q == EVENT_READ3_CTL_POLL) &&
                (ctl_event_eval_data_q[6:3] !=
                 ctl_event_eval_ref_q[11:8])) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_NOT_FOUND};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if (ctl_event_eval_data_q[2:0] ==
                         NPU_EVENT_FREE) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_NOT_FOUND};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if ((ctl_event_eval_data_q[2:0] ==
                          NPU_EVENT_SUCCESS) ||
                         (ctl_event_eval_data_q[2:0] ==
                          NPU_EVENT_ERROR)) begin
              ctl_rsp_data_q <= {
                44'd0,
                ctl_event_eval_data_q[18:7],
                5'd0,
                ctl_event_eval_data_q[2:0]
              };
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if ((ctl_event_eval_kind_q ==
                          EVENT_READ3_CTL_INITIAL) &&
                         (ctl_arg1_q == 32'd0)) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_TIMEOUT};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if ((ctl_event_eval_kind_q ==
                          EVENT_READ3_CTL_POLL) &&
                         (ctl_wait_count_q >= ctl_arg1_q)) begin
              ctl_rsp_data_q  <= {56'd0, NPU_STATUS_TIMEOUT};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q    <= 1'b0;
              ctl_wait_resolved_q <= 1'b0;
            end else if (ctl_event_eval_kind_q ==
                         EVENT_READ3_CTL_INITIAL) begin
              ctl_arg0_q <= {
                ctl_event_eval_data_q[6:3],
                ctl_event_eval_ref_q[7:0]
              };
              ctl_wait_resolved_q <= 1'b1;
            end else begin
              ctl_wait_count_q <= ctl_wait_count_q + 1'b1;
            end
          end
        end else if (ctl_op_q == NPU_CTL_FENCE) begin
          if (ctl_fence_target_q == '0) begin
            ctl_rsp_data_q  <= {56'd0, ctl_fence_status_q};
            ctl_rsp_valid_q <= 1'b1;
            ctl_active_q    <= 1'b0;
            ctl_fence_snapshot_terminal_q <= '0;
            ctl_fence_snapshot_engine_result_q <= '0;
            ctl_fence_scan_slot_q <= '0;
          end else begin
            ctl_fence_target_q <= ctl_fence_scan_next_target;
            ctl_fence_status_q <= ctl_fence_scan_next_status;
            ctl_fence_failure_rank_q <=
              ctl_fence_scan_next_failure_rank;
            if (ctl_fence_scan_next_target == '0) begin
              ctl_rsp_data_q <= {
                56'd0, ctl_fence_scan_next_status
              };
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q <= 1'b0;
              ctl_fence_snapshot_terminal_q <= '0;
              ctl_fence_snapshot_engine_result_q <= '0;
              ctl_fence_scan_slot_q <= '0;
            end else if (ctl_fence_pending
                         && (ctl_wait_count_q >= ctl_arg1_q)) begin
              ctl_rsp_data_q <= {56'd0, NPU_STATUS_TIMEOUT};
              ctl_rsp_valid_q <= 1'b1;
              ctl_active_q <= 1'b0;
              ctl_fence_target_q <= '0;
              ctl_fence_snapshot_terminal_q <= '0;
              ctl_fence_snapshot_engine_result_q <= '0;
              ctl_fence_scan_slot_q <= '0;
            end else begin
              ctl_wait_count_q <= ctl_wait_count_q + 1'b1;
              if (ctl_fence_scan_last) begin
                ctl_fence_scan_slot_q <= '0;
              end else begin
                ctl_fence_scan_slot_q <=
                  ctl_fence_scan_slot_q + 1'b1;
              end
            end
          end
        end else begin
          ctl_rsp_data_q  <= {56'd0, NPU_STATUS_BAD_DESC};
          ctl_rsp_valid_q <= 1'b1;
          ctl_active_q    <= 1'b0;
        end
      end

      if (abort_i) begin
        ctl_active_q <= 1'b0;
        ctl_wait_resolved_q <= 1'b0;
        ctl_rsp_valid_q <= 1'b0;
        ctl_ack_release_q <= 1'b0;
      end
    end
  end
  assign rsp_o.ctl_ack_release_q=ctl_ack_release_q;
  assign rsp_o.ctl_active_q=ctl_active_q;
  assign rsp_o.ctl_arg0_q=ctl_arg0_q;
  assign rsp_o.ctl_fence_status_q=ctl_fence_status_q;
  assign rsp_o.ctl_op_q=ctl_op_q;
  assign rsp_o.ctl_rsp_data_q=ctl_rsp_data_q;
  assign rsp_o.ctl_rsp_valid_q=ctl_rsp_valid_q;
  assign rsp_o.ctl_wait_resolved_q=ctl_wait_resolved_q;
endmodule
