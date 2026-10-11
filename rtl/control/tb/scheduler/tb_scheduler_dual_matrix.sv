`timescale 1ns/1ps

module tb_scheduler_dual_matrix #(
  parameter int unsigned TASK_SLOTS = 8
);
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;
  logic abort;
  logic cfe_cmd_valid;
  logic cfe_cmd_ready;
  logic [127:0] cfe_cmd;
  logic matrix_task_valid;
  logic matrix_task_ready;
  logic [11:0] matrix_task_command_id;
  logic matrix_done_valid;
  logic matrix_done_ready;
  logic [11:0] matrix_done_command_id;
  logic [7:0] matrix_done_status;
  logic [47:0] matrix_done_fault_addr;
  logic [63:0] matrix_done_progress;
  logic matrix_done_protocol_error;
  logic task_query_valid;
  logic [11:0] task_query_command_id;
  logic task_query_found;
  logic [3:0] task_query_state;
  logic [7:0] task_query_status;
  logic [63:0] task_query_progress;
  logic same_cycle_done_accept_seen_q;
  logic [3:0] engine_quiescent;
  int unsigned accepted_count_q;

  always #5 clk = ~clk;

  function automatic logic [127:0] make_matrix_command(
    input logic [9:0] command_id
  );
    logic [127:0] command;
    logic [79:0] payload;
    begin
      payload = {
        14'h004, 14'h008, 14'h00c, 12'd0,
        6'd0, 6'd0, 6'd0,
        1'b0, NPU_DTYPE_INT32, 5'd0
      };
      command = 128'd0;
      command[127:122] = 6'd12;
      command[121:112] = command_id;
      command[111:104] = 8'hff;
      command[103:96] = 8'hff;
      command[95:88] = 8'hff;
      command[81:80] = NPU_DTYPE_INT8;
      command[79:0] = payload;
      return command;
    end
  endfunction

  task automatic submit_matrix(input logic [9:0] command_id);
    int unsigned cycles;
    begin
      @(negedge clk);
      cfe_cmd = make_matrix_command(command_id);
      cfe_cmd_valid = 1'b1;
      cycles = 0;
      while (!cfe_cmd_ready && (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (!cfe_cmd_ready)
        $fatal(1, "command %0h admission timed out", command_id);
      @(posedge clk);
      @(negedge clk);
      cfe_cmd_valid = 1'b0;
      cfe_cmd = 128'd0;
      while (dut.dispatch_frontend_rsp.cmd_admit_valid_q) @(negedge clk);
    end
  endtask

  task automatic wait_for_accept_count(input int unsigned target);
    int unsigned cycles;
    begin
      cycles = 0;
      while ((accepted_count_q < target) && (cycles < 1024)) begin
        @(negedge clk);
        cycles++;
      end
      if (accepted_count_q < target)
        $fatal(
          1,
          "Matrix acceptance timed out target=%0d actual=%0d active=%b dispatch=%0b pending=%0b states=%0d,%0d,%0d",
          target,
          accepted_count_q,
          dut.matrix_active_valid_q,
          dut.lifecycle_rsp.matrix_dispatch_valid_q,
          dut.lifecycle_rsp.decode_pending_valid_q,
          dut.task_state_q[0],
          dut.task_state_q[1],
          dut.task_state_q[2]
        );
    end
  endtask

  task automatic complete_matrix(
    input logic [11:0] command_id,
    input logic [63:0] progress
  );
    begin
      @(negedge clk);
      if (!matrix_done_ready)
        $fatal(1, "completion %0h presented without an active task",
               command_id);
      matrix_done_command_id = command_id;
      matrix_done_status = NPU_STATUS_SUCCESS;
      matrix_done_fault_addr = 48'd0;
      matrix_done_progress = progress;
      matrix_done_valid = 1'b1;
      @(posedge clk);
      @(negedge clk);
      matrix_done_valid = 1'b0;
      matrix_done_command_id = 12'd0;
      matrix_done_progress = 64'd0;
    end
  endtask

  task automatic check_task(
    input logic [11:0] command_id,
    input logic [3:0] expected_state,
    input logic [7:0] expected_status,
    input logic [63:0] expected_progress
  );
    begin
      @(negedge clk);
      task_query_command_id = command_id;
      task_query_valid = 1'b1;
      #1;
      if (!task_query_found)
        $fatal(1, "task %0h was not found", command_id);
      if ((task_query_state != expected_state) ||
          (task_query_status != expected_status) ||
          (task_query_progress != expected_progress)) begin
        $fatal(
          1,
          "task %0h state/status/progress mismatch: %0d/%0h/%0d",
          command_id,
          task_query_state,
          task_query_status,
          task_query_progress
        );
      end
      task_query_valid = 1'b0;
      task_query_command_id = 12'd0;
    end
  endtask

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      accepted_count_q <= 0;
      same_cycle_done_accept_seen_q <= 1'b0;
    end else begin
      if (matrix_task_valid && matrix_task_ready) begin
        unique case (accepted_count_q)
          0: if (matrix_task_command_id != 12'h011)
               $fatal(1, "first Matrix ID mismatch");
          1: if (matrix_task_command_id != 12'h012)
               $fatal(1, "second Matrix ID mismatch");
          2: if (matrix_task_command_id != 12'h021)
               $fatal(1, "third Matrix ID mismatch");
          3: if (matrix_task_command_id != 12'h022)
               $fatal(1, "fourth Matrix ID mismatch");
          4: if (matrix_task_command_id != 12'h023)
               $fatal(1, "fifth Matrix ID mismatch");
          5: if (matrix_task_command_id != 12'h031)
               $fatal(1, "sixth Matrix ID mismatch");
          default: $fatal(1, "unexpected Matrix acceptance");
        endcase
        accepted_count_q <= accepted_count_q + 1;
      end
      if (matrix_task_valid && matrix_task_ready &&
          matrix_done_valid && matrix_done_ready)
        same_cycle_done_accept_seen_q <= 1'b1;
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
    .abort_i(abort),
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
    .dma_task_valid_o(),
    .dma_task_ready_i(1'b0),
    .dma_task_opcode_o(),
    .dma_task_command_id_o(),
    .dma_task_desc_flat_o(),
    .dma_done_valid_i(1'b0),
    .dma_done_ready_o(),
    .dma_done_command_id_i(12'd0),
    .dma_done_status_i(NPU_STATUS_SUCCESS),
    .dma_done_fault_addr_i(48'd0),
    .dma_done_progress_i(64'd0),
    .matrix_task_valid_o(matrix_task_valid),
    .matrix_task_ready_i(matrix_task_ready),
    .matrix_task_opcode_o(),
    .matrix_task_command_id_o(matrix_task_command_id),
    .matrix_task_desc_flat_o(),
    .matrix_done_valid_i(matrix_done_valid),
    .matrix_done_ready_o(matrix_done_ready),
    .matrix_done_command_id_i(matrix_done_command_id),
    .matrix_done_status_i(matrix_done_status),
    .matrix_done_fault_addr_i(matrix_done_fault_addr),
    .matrix_done_progress_i(matrix_done_progress),
    .vector_task_valid_o(),
    .vector_task_ready_i(1'b0),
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
    .complex_task_ready_i(1'b0),
    .complex_task_opcode_o(),
    .complex_task_command_id_o(),
    .complex_task_desc_flat_o(),
    .complex_done_valid_i(1'b0),
    .complex_done_ready_o(),
    .complex_done_command_id_i(12'd0),
    .complex_done_status_i(NPU_STATUS_SUCCESS),
    .complex_done_fault_addr_i(48'd0),
    .complex_done_progress_i(64'd0),
    .completion_valid_o(),
    .completion_ready_i(1'b1),
    .completion_command_id_o(),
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
    .task_query_valid_i(task_query_valid),
    .task_query_command_id_i(task_query_command_id),
    .task_query_found_o(task_query_found),
    .task_query_state_o(task_query_state),
    .task_query_status_o(task_query_status),
    .task_query_fault_addr_o(),
    .task_query_progress_o(task_query_progress),
    .task_query_user_tag_o(),
    .task_query_signal_event_o(),
    .task_query_error_info_o(),
    .task_query_done_flags_o(),
    .task_ack_valid_i(1'b0),
    .task_ack_command_id_i(12'd0),
    .task_ack_ready_o(),
    .matrix_done_protocol_error_o(matrix_done_protocol_error),
    .scheduler_idle_o(),
    .scheduler_quiescent_o(),
    .engine_quiescent_o(engine_quiescent),
    .task_occupancy_o()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  initial begin
    logic [2:0] saved_slot0;
    logic [2:0] saved_slot1;
    int unsigned cycles;

    clk = 1'b0;
    reset_n = 1'b0;
    abort = 1'b0;
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    matrix_task_ready = 1'b1;
    matrix_done_valid = 1'b0;
    matrix_done_command_id = 12'd0;
    matrix_done_status = NPU_STATUS_SUCCESS;
    matrix_done_fault_addr = 48'd0;
    matrix_done_progress = 64'd0;
    task_query_valid = 1'b0;
    task_query_command_id = 12'd0;
    repeat (4) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;
    @(negedge clk);
    if (engine_quiescent != 4'hf)
      $fatal(1, "engine quiescent reset value is incorrect");

    submit_matrix(10'h011);
    submit_matrix(10'h012);
    wait_for_accept_count(2);
    if (dut.matrix_active_valid_q != 2'b11)
      $fatal(1, "two Matrix instructions were not retained");
    if (engine_quiescent[1])
      $fatal(1, "Matrix reported quiescent with two active instructions");
    if (!matrix_done_ready)
      $fatal(1, "completion ready was low with active Matrix work");

    complete_matrix(12'h012, 64'd22);
    if (engine_quiescent[1])
      $fatal(1, "Matrix reported quiescent with one active instruction");
    check_task(12'h012, 4'd3, NPU_STATUS_SUCCESS, 64'd22);
    check_task(12'h011, 4'd2, NPU_STATUS_SUCCESS, 64'd0);
    complete_matrix(12'h011, 64'd11);
    check_task(12'h011, 4'd3, NPU_STATUS_SUCCESS, 64'd11);
    if (dut.matrix_active_valid_q != 2'b00)
      $fatal(1, "reverse-order completions did not empty the table");
    if (!engine_quiescent[1])
      $fatal(1, "Matrix did not become quiescent after both completions");

    submit_matrix(10'h021);
    wait_for_accept_count(3);
    @(negedge clk);
    matrix_task_ready = 1'b0;
    submit_matrix(10'h022);
    cycles = 0;
    while (!dut.lifecycle_rsp.matrix_dispatch_valid_q && (cycles < 1024)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.lifecycle_rsp.matrix_dispatch_valid_q)
      $fatal(1, "second Matrix instruction was not held for acceptance");

    @(negedge clk);
    matrix_done_command_id = 12'h021;
    matrix_done_progress = 64'd21;
    matrix_done_valid = 1'b1;
    matrix_task_ready = 1'b1;
    #1;
    if (!(matrix_done_ready && matrix_task_valid && matrix_task_ready))
      $fatal(1, "completion did not create same-cycle acceptance capacity");
    if (engine_quiescent[1])
      $fatal(1, "Matrix quiescent pulsed during completion/replacement");
    @(posedge clk);
    @(negedge clk);
    matrix_done_valid = 1'b0;
    matrix_done_command_id = 12'd0;
    matrix_done_progress = 64'd0;
    wait_for_accept_count(4);
    if (!same_cycle_done_accept_seen_q)
      $fatal(1, "same-cycle Matrix completion/acceptance was not observed");
    if (engine_quiescent[1])
      $fatal(1, "Matrix reported quiescent after same-cycle replacement");
    check_task(12'h021, 4'd3, NPU_STATUS_SUCCESS, 64'd21);
    check_task(12'h022, 4'd2, NPU_STATUS_SUCCESS, 64'd0);

    submit_matrix(10'h023);
    wait_for_accept_count(5);
    if (dut.matrix_active_valid_q != 2'b11)
      $fatal(1, "two Matrix instructions did not enter RUNNING together");
    check_task(12'h023, 4'd2, NPU_STATUS_SUCCESS, 64'd0);

    saved_slot0 = dut.matrix_active_slot_q[0];
    saved_slot1 = dut.matrix_active_slot_q[1];
    @(negedge clk);
    matrix_done_command_id = 12'h3aa;
    matrix_done_valid = 1'b1;
    #1;
    if (!matrix_done_protocol_error)
      $fatal(1, "unknown completion ID did not report an error");
    if (!matrix_done_ready)
      $fatal(1, "unknown completion ID was not accepted safely");
    @(posedge clk);
    @(negedge clk);
    matrix_done_valid = 1'b0;
    matrix_done_command_id = 12'd0;
    if ((dut.matrix_active_valid_q != 2'b11) ||
        (dut.matrix_active_slot_q[0] != saved_slot0) ||
        (dut.matrix_active_slot_q[1] != saved_slot1))
      $fatal(1, "unknown completion ID altered active Matrix work");

    complete_matrix(12'h023, 64'd23);
    complete_matrix(12'h022, 64'd22);
    if (dut.matrix_active_valid_q != 2'b00)
      $fatal(1, "final completions did not empty the active table");
    if (!engine_quiescent[1])
      $fatal(1, "Matrix did not return to quiescent state");

    submit_matrix(10'h031);
    wait_for_accept_count(6);
    @(negedge clk);
    matrix_task_ready = 1'b0;
    submit_matrix(10'h032);
    cycles = 0;
    while (!dut.lifecycle_rsp.matrix_dispatch_valid_q && (cycles < 1024)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.lifecycle_rsp.matrix_dispatch_valid_q || engine_quiescent[1])
      $fatal(1, "Matrix active/staged reset fixture is incorrect");
    @(negedge clk);
    abort = 1'b1;
    @(posedge clk);
    @(negedge clk);
    if ((dut.matrix_active_valid_q != 2'b00) ||
        dut.lifecycle_rsp.matrix_dispatch_valid_q ||
        !engine_quiescent[1])
      $fatal(1, "Matrix abort did not release active/staged state");
    abort = 1'b0;

    $display(
      "PASS: scheduler retained two Matrix instructions and routed completions by command ID"
    );
    $finish;
  end

  initial begin
    #200000;
    $fatal(1, "tb_scheduler_dual_matrix timeout");
  end

endmodule
