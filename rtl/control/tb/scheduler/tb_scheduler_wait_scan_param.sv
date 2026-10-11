`timescale 1ns/1ps

module tb_scheduler_wait_scan_param #(
  parameter int unsigned TASK_SLOTS = 1
);
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;
  logic cfe_cmd_valid;
  logic cfe_cmd_ready;
  logic [127:0] cfe_cmd;
  logic dma_task_valid;
  logic [11:0] dma_task_command_id;
  logic dma_done_valid;
  logic dma_done_ready;
  logic [11:0] dma_done_command_id;
  logic [7:0] dma_done_status;
  logic completion_valid;
  logic [11:0] completion_command_id;
  logic task_ack_valid;
  logic [11:0] task_ack_command_id;
  logic task_ack_ready;
  logic scheduler_quiescent;
  logic producer_completion_seen_q;
  logic waiter_dispatch_seen_q;

  always #5 clk = ~clk;

  function automatic logic [79:0] dma_payload();
    return {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
  endfunction

  function automatic logic [127:0] make_dma_command(
    input logic [9:0] command_id,
    input logic [7:0] wait_event,
    input logic [7:0] signal_event
  );
    logic [127:0] command;
    begin
      command = 128'd0;
      command[127:122] = 6'd5;
      command[121:112] = command_id;
      command[111:104] = wait_event;
      command[103:96] = 8'hff;
      command[95:88] = signal_event;
      command[81:80] = NPU_DTYPE_INT8;
      command[79:0] = dma_payload();
      return command;
    end
  endfunction

  task automatic submit_command(input logic [127:0] command);
    int unsigned cycles;
    begin
      @(negedge clk);
      cfe_cmd = command;
      cfe_cmd_valid = 1'b1;
      cycles = 0;
      while (!cfe_cmd_ready && (cycles < 512)) begin
        @(negedge clk);
        cycles++;
      end
      if (!cfe_cmd_ready)
        $fatal(1, "TASK_SLOTS=%0d command admission timed out", TASK_SLOTS);
      @(posedge clk);
      @(negedge clk);
      cfe_cmd_valid = 1'b0;
      cfe_cmd = 128'd0;
      while (dut.dispatch_frontend_rsp.cmd_admit_valid_q) @(negedge clk);
    end
  endtask

  task automatic complete_dma(
    input logic [11:0] command_id,
    input logic [7:0] status
  );
    int unsigned cycles;
    begin
      cycles = 0;
      while (!dma_done_ready && (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (!dma_done_ready)
        $fatal(1, "TASK_SLOTS=%0d DMA activation timed out", TASK_SLOTS);
      @(negedge clk);
      dma_done_command_id = command_id;
      dma_done_status = status;
      dma_done_valid = 1'b1;
      @(posedge clk);
      @(negedge clk);
      dma_done_valid = 1'b0;
    end
  endtask

  task automatic acknowledge_producer;
    int unsigned cycles;
    logic accepted;
    begin
      @(negedge clk);
      task_ack_command_id = 12'h001;
      task_ack_valid = 1'b1;
      cycles = 0;
      accepted = 1'b0;
      while (!accepted && (cycles < 256)) begin
        @(posedge clk);
        accepted = task_ack_ready;
        cycles++;
      end
      if (!accepted)
        $fatal(
          1,
          "TASK_SLOTS=%0d producer ACK timed out state=%0d notify=%0b published=%0b completion=%0b",
          TASK_SLOTS,
          dut.task_state_q[0],
          dut.task_notify_q[0],
          dut.task_event_published_q[0],
          completion_valid
        );
      @(posedge clk);
      @(negedge clk);
      task_ack_valid = 1'b0;
      task_ack_command_id = 12'd0;
    end
  endtask

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      producer_completion_seen_q <= 1'b0;
      waiter_dispatch_seen_q <= 1'b0;
    end else begin
      if (completion_valid && (completion_command_id == 12'h001))
        producer_completion_seen_q <= 1'b1;
      if (dma_task_valid && (dma_task_command_id == 12'h002))
        waiter_dispatch_seen_q <= 1'b1;
    end
  end

  /* verilator lint_off PINCONNECTEMPTY */
  npu_task_scheduler #(
    .TASK_SLOTS(TASK_SLOTS),
    .EVENT_COUNT(255)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .enable_i(1'b1),
    .quiesce_i(1'b0),
    .abort_i(1'b0),
    .event_clear_i(1'b0),
    .cfe_cmd_valid_i(cfe_cmd_valid),
    .cfe_cmd_ready_o(cfe_cmd_ready),
    .cfe_cmd_i(cfe_cmd),
    .cfe_desc_present_i(1'b0),
    .cfe_desc_valid_i(1'b0),
    .cfe_desc_flat_i(2048'd0),
    .input_base_i(48'd0),
    .weight_base_i(48'd0),
    .work_base_i(48'd0),
    .output_base_i(48'd0),
    .kv_base_i(48'd0),
    .param_l1_base_i(20'd0),
    .cmd_id_lookup_valid_i(1'b0),
    .cmd_id_lookup_ready_o(),
    .cmd_id_lookup_id_i(10'd0),
    .cmd_id_lookup_rsp_valid_o(),
    .cmd_id_busy_o(),
    .dma_task_valid_o(dma_task_valid),
    .dma_task_ready_i(1'b1),
    .dma_task_opcode_o(),
    .dma_task_command_id_o(dma_task_command_id),
    .dma_task_desc_flat_o(),
    .dma_done_valid_i(dma_done_valid),
    .dma_done_ready_o(dma_done_ready),
    .dma_done_command_id_i(dma_done_command_id),
    .dma_done_status_i(dma_done_status),
    .dma_done_fault_addr_i(48'd0),
    .dma_done_progress_i(64'd0),
    .matrix_task_valid_o(),
    .matrix_task_ready_i(1'b1),
    .matrix_task_opcode_o(),
    .matrix_task_command_id_o(),
    .matrix_task_desc_flat_o(),
    .matrix_done_valid_i(1'b0),
    .matrix_done_ready_o(),
    .matrix_done_command_id_i(12'd0),
    .matrix_done_status_i(NPU_STATUS_SUCCESS),
    .matrix_done_fault_addr_i(48'd0),
    .matrix_done_progress_i(64'd0),
    .vector_task_valid_o(),
    .vector_task_ready_i(1'b1),
    .vector_task_opcode_o(),
    .vector_task_command_id_o(),
    .vector_task_desc_flat_o(),
    .vector_done_valid_i(1'b0),
    .vector_done_ready_o(),
    .vector_done_command_id_i(12'd0),
    .vector_done_status_i(NPU_STATUS_SUCCESS),
    .vector_done_fault_addr_i(48'd0),
    .vector_done_progress_i(64'd0),
    .complex_task_valid_o(),
    .complex_task_ready_i(1'b1),
    .complex_task_opcode_o(),
    .complex_task_command_id_o(),
    .complex_task_desc_flat_o(),
    .complex_done_valid_i(1'b0),
    .complex_done_ready_o(),
    .complex_done_command_id_i(12'd0),
    .complex_done_status_i(NPU_STATUS_SUCCESS),
    .complex_done_fault_addr_i(48'd0),
    .complex_done_progress_i(64'd0),
    .completion_valid_o(completion_valid),
    .completion_ready_i(1'b1),
    .completion_command_id_o(completion_command_id),
    .completion_engine_o(),
    .completion_opcode_o(),
    .completion_status_o(),
    .completion_fault_addr_o(),
    .completion_progress_o(),
    .completion_irq_success_o(),
    .completion_irq_error_o(),
    .axi_ctl_valid_i(1'b0),
    .axi_ctl_ready_o(),
    .axi_ctl_op_i(2'd0),
    .axi_ctl_arg0_i(64'd0),
    .axi_ctl_arg1_i(64'd0),
    .axi_ctl_cancel_i(1'b0),
    .axi_ctl_rsp_valid_o(),
    .axi_ctl_rsp_ready_i(1'b1),
    .axi_ctl_rsp_data_o(),
    .event_query_valid_i(1'b0),
    .event_query_ref_i(12'd0),
    .event_query_found_o(),
    .event_query_state_o(),
    .event_query_producer_command_id_o(),
    .task_query_valid_i(1'b0),
    .task_query_command_id_i(12'd0),
    .task_query_found_o(),
    .task_query_state_o(),
    .task_query_status_o(),
    .task_query_fault_addr_o(),
    .task_query_progress_o(),
    .task_query_user_tag_o(),
    .task_query_signal_event_o(),
    .task_query_error_info_o(),
    .task_query_done_flags_o(),
    .task_ack_valid_i(task_ack_valid),
    .task_ack_command_id_i(task_ack_command_id),
    .task_ack_ready_o(task_ack_ready),
    .matrix_done_protocol_error_o(),
    .scheduler_idle_o(),
    .scheduler_quiescent_o(scheduler_quiescent),
    .engine_quiescent_o(),
    .task_occupancy_o()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  initial begin
    int unsigned cycles;

    clk = 1'b0;
    reset_n = 1'b0;
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    dma_done_valid = 1'b0;
    dma_done_command_id = 12'd0;
    dma_done_status = NPU_STATUS_SUCCESS;
    task_ack_valid = 1'b0;
    task_ack_command_id = 12'd0;
    repeat (4) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;
    repeat (3) @(posedge clk);

    submit_command(make_dma_command(10'h001, 8'hff, 8'hfe));
    cycles = 0;
    while (!(dma_task_valid && (dma_task_command_id == 12'h001)) &&
           (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (!(dma_task_valid && (dma_task_command_id == 12'h001)))
      $fatal(1, "TASK_SLOTS=%0d producer did not dispatch", TASK_SLOTS);
    complete_dma(12'h001, NPU_STATUS_SUCCESS);

    cycles = 0;
    while (((dut.event_state_q[254] != NPU_EVENT_SUCCESS) ||
            !producer_completion_seen_q) &&
           (cycles < 512)) begin
      @(negedge clk);
      cycles++;
    end
    if ((dut.event_state_q[254] != NPU_EVENT_SUCCESS) ||
        !producer_completion_seen_q)
      $fatal(1, "TASK_SLOTS=%0d producer did not retire", TASK_SLOTS);
    acknowledge_producer();

    submit_command(make_dma_command(10'h002, 8'hfe, 8'hff));
    if (scheduler_quiescent)
      $fatal(1, "TASK_SLOTS=%0d waiter was reported quiescent", TASK_SLOTS);
    cycles = 0;
    while (!waiter_dispatch_seen_q && (cycles < 512)) begin
      @(negedge clk);
      cycles++;
    end
    if (!waiter_dispatch_seen_q)
      $fatal(
        1,
        "TASK_SLOTS=%0d terminal Event did not release waiter",
        TASK_SLOTS
      );
    complete_dma(12'h002, NPU_STATUS_SUCCESS);
    $display(
      "PASS: TASK_SLOTS=%0d dependency scan released terminal Event waiter",
      TASK_SLOTS
    );
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "TASK_SLOTS=%0d parameter test timeout", TASK_SLOTS);
  end

endmodule
