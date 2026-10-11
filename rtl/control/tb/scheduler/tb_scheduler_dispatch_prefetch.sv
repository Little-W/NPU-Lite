`timescale 1ns/1ps

module tb_scheduler_dispatch_prefetch;
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;
  logic abort;
  logic cfe_cmd_valid;
  logic cfe_cmd_ready;
  logic [127:0] cfe_cmd;

  logic dma_task_valid;
  logic dma_task_ready;
  logic [11:0] dma_task_command_id;
  logic dma_done_valid;
  logic dma_done_ready;
  logic [11:0] dma_done_command_id;
  logic [7:0] dma_done_status;
  logic dma_busy_q;
  logic dma_same_cycle_ready;

  logic vector_task_valid;
  logic vector_task_ready;
  logic [11:0] vector_task_command_id;
  logic vector_done_valid;
  logic vector_done_ready;
  logic [11:0] vector_done_command_id;
  logic [7:0] vector_done_status;
  logic vector_busy_q;

  logic complex_task_valid;
  logic complex_task_ready;
  logic [11:0] complex_task_command_id;
  logic complex_done_valid;
  logic complex_done_ready;
  logic [11:0] complex_done_command_id;
  logic [7:0] complex_done_status;
  logic complex_busy_q;
  logic [3:0] engine_quiescent;
  logic task_query_valid;
  logic [11:0] task_query_command_id;
  logic task_query_found;
  logic [7:0] task_query_status;

  int unsigned cycle_q;
  int unsigned dma_first_fire_count_q;
  int unsigned dma_second_fire_count_q;
  int unsigned dma_done_cycle_q;
  int unsigned dma_second_fire_cycle_q;
  int unsigned vector_first_fire_count_q;
  int unsigned vector_second_fire_count_q;
  int unsigned vector_done_cycle_q;
  int unsigned vector_second_fire_cycle_q;
  int unsigned complex_first_fire_count_q;
  int unsigned complex_second_fire_count_q;
  int unsigned complex_done_cycle_q;
  int unsigned complex_second_fire_cycle_q;

  always #5 clk = ~clk;

  assign dma_task_ready =
    !dma_busy_q ||
    (dma_same_cycle_ready && dma_done_valid && dma_done_ready);
  assign vector_task_ready = !vector_busy_q;
  assign complex_task_ready = !complex_busy_q;

  always @(negedge clk) begin
    if (engine_quiescent !== {
      !(dut.lifecycle_rsp.complex_active_q || dut.lifecycle_rsp.complex_dispatch_valid_q),
      !(dut.lifecycle_rsp.vector_active_q || dut.lifecycle_rsp.vector_dispatch_valid_q),
      !(dut.matrix_active_q || dut.lifecycle_rsp.matrix_dispatch_valid_q),
      !(dut.lifecycle_rsp.dma_active_q || dut.lifecycle_rsp.dma_dispatch_valid_q)
    }) begin
      $fatal(1, "engine quiescent status did not match scheduler state");
    end
  end

  function automatic logic [127:0] make_command(
    input logic [5:0] command_opcode,
    input logic [9:0] command_id,
    input logic [79:0] payload
  );
    logic [127:0] command;
    begin
      command = 128'd0;
      command[127:122] = command_opcode;
      command[121:112] = command_id;
      command[111:104] = 8'hff;
      command[103:96] = 8'hff;
      command[95:88] = 8'hff;
      command[81:80] = NPU_DTYPE_INT8;
      command[79:0] = payload;
      return command;
    end
  endfunction

  function automatic logic [79:0] dma_payload();
    return {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
  endfunction

  function automatic logic [79:0] vector_payload();
    return {
      16'h0010, 16'h0020, 16'h0000, 16'h0030,
      5'd0, 5'd0, 2'd0, 2'd0, 2'd0
    };
  endfunction

  function automatic logic [79:0] complex_payload();
    return {
      16'h0010, 16'h0000, 16'h0020, 5'd0, 8'd0,
      2'd0, 4'd0, 4'd0, NPU_DTYPE_INT8, 2'd0, 5'd0
    };
  endfunction

  task automatic apply_reset;
    begin
      reset_n = 1'b0;
      abort = 1'b0;
      cfe_cmd_valid = 1'b0;
      cfe_cmd = 128'd0;
      dma_done_valid = 1'b0;
      dma_done_command_id = 12'd0;
      dma_done_status = NPU_STATUS_SUCCESS;
      dma_same_cycle_ready = 1'b0;
      vector_done_valid = 1'b0;
      vector_done_command_id = 12'd0;
      vector_done_status = NPU_STATUS_SUCCESS;
      complex_done_valid = 1'b0;
      complex_done_command_id = 12'd0;
      complex_done_status = NPU_STATUS_SUCCESS;
      task_query_valid = 1'b0;
      task_query_command_id = 12'd0;
      repeat (4) @(posedge clk);
      reset_n = 1'b1;
      wait (dut.event_table_init_done);
      @(negedge clk);
    end
  endtask

  task automatic expect_task_status(
    input logic [11:0] command_id,
    input logic [7:0] expected_status
  );
    begin
      @(negedge clk);
      task_query_valid = 1'b1;
      task_query_command_id = command_id;
      #1;
      if (!task_query_found || (task_query_status != expected_status)) begin
        $fatal(
          1,
          "task %03x status mismatch expected=%02x actual=%02x found=%0b",
          command_id, expected_status, task_query_status, task_query_found
        );
      end
      task_query_valid = 1'b0;
      task_query_command_id = 12'd0;
    end
  endtask

  task automatic submit_command(input logic [127:0] command);
    int unsigned timeout;
    begin
      @(negedge clk);
      cfe_cmd = command;
      cfe_cmd_valid = 1'b1;
      timeout = 0;
      while (!cfe_cmd_ready && (timeout < 512)) begin
        @(negedge clk);
        timeout++;
      end
      if (!cfe_cmd_ready)
        $fatal(1, "command admission timed out");
      @(posedge clk);
      @(negedge clk);
      cfe_cmd_valid = 1'b0;
      cfe_cmd = 128'd0;
      while (dut.dispatch_frontend_rsp.cmd_admit_valid_q) @(negedge clk);
    end
  endtask

  task automatic pulse_dma_done(input logic [11:0] command_id);
    begin
      if (!dma_done_ready)
        $fatal(1, "DMA completion was driven without an active task");
      @(negedge clk);
      dma_done_command_id = command_id;
      dma_done_valid = 1'b1;
      @(posedge clk);
      @(negedge clk);
      dma_done_valid = 1'b0;
      dma_done_command_id = 12'd0;
    end
  endtask

  task automatic pulse_vector_done(input logic [11:0] command_id);
    begin
      if (!vector_done_ready)
        $fatal(1, "Vector completion was driven without an active task");
      @(negedge clk);
      vector_done_command_id = command_id;
      vector_done_valid = 1'b1;
      @(posedge clk);
      @(negedge clk);
      vector_done_valid = 1'b0;
      vector_done_command_id = 12'd0;
    end
  endtask

  task automatic pulse_complex_done(input logic [11:0] command_id);
    begin
      if (!complex_done_ready)
        $fatal(1, "Complex completion was driven without an active task");
      @(negedge clk);
      complex_done_command_id = command_id;
      complex_done_valid = 1'b1;
      @(posedge clk);
      @(negedge clk);
      complex_done_valid = 1'b0;
      complex_done_command_id = 12'd0;
    end
  endtask

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_q <= 0;
      dma_busy_q <= 1'b0;
      vector_busy_q <= 1'b0;
      complex_busy_q <= 1'b0;
      dma_first_fire_count_q <= 0;
      dma_second_fire_count_q <= 0;
      dma_done_cycle_q <= 0;
      dma_second_fire_cycle_q <= 0;
      vector_first_fire_count_q <= 0;
      vector_second_fire_count_q <= 0;
      vector_done_cycle_q <= 0;
      vector_second_fire_cycle_q <= 0;
      complex_first_fire_count_q <= 0;
      complex_second_fire_count_q <= 0;
      complex_done_cycle_q <= 0;
      complex_second_fire_cycle_q <= 0;
    end else begin
      cycle_q <= cycle_q + 1;

      if (dma_done_valid && dma_done_ready) begin
        dma_busy_q <= 1'b0;
        dma_done_cycle_q <= cycle_q;
      end
      if (dma_task_valid && dma_task_ready) begin
        dma_busy_q <= 1'b1;
        if (dma_task_command_id == 12'h001)
          dma_first_fire_count_q <= dma_first_fire_count_q + 1;
        if (dma_task_command_id == 12'h002) begin
          dma_second_fire_count_q <= dma_second_fire_count_q + 1;
          dma_second_fire_cycle_q <= cycle_q;
        end
      end

      if (vector_done_valid && vector_done_ready) begin
        vector_busy_q <= 1'b0;
        vector_done_cycle_q <= cycle_q;
      end
      if (vector_task_valid && vector_task_ready) begin
        vector_busy_q <= 1'b1;
        if (vector_task_command_id == 12'h011)
          vector_first_fire_count_q <= vector_first_fire_count_q + 1;
        if (vector_task_command_id == 12'h012) begin
          vector_second_fire_count_q <= vector_second_fire_count_q + 1;
          vector_second_fire_cycle_q <= cycle_q;
        end
      end

      if (complex_done_valid && complex_done_ready) begin
        complex_busy_q <= 1'b0;
        complex_done_cycle_q <= cycle_q;
      end
      if (complex_task_valid && complex_task_ready) begin
        complex_busy_q <= 1'b1;
        if (complex_task_command_id == 12'h021)
          complex_first_fire_count_q <= complex_first_fire_count_q + 1;
        if (complex_task_command_id == 12'h022) begin
          complex_second_fire_count_q <= complex_second_fire_count_q + 1;
          complex_second_fire_cycle_q <= cycle_q;
        end
      end
    end
  end

  /* verilator lint_off PINCONNECTEMPTY */
  npu_task_scheduler #(
    .TASK_SLOTS(16),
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
    .dma_task_valid_o(dma_task_valid),
    .dma_task_ready_i(dma_task_ready),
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
    .matrix_task_ready_i(1'b0),
    .matrix_task_opcode_o(),
    .matrix_task_command_id_o(),
    .matrix_task_desc_flat_o(),
    .matrix_done_valid_i(1'b0),
    .matrix_done_ready_o(),
    .matrix_done_command_id_i(12'd0),
    .matrix_done_status_i(NPU_STATUS_SUCCESS),
    .matrix_done_fault_addr_i(48'd0),
    .matrix_done_progress_i(64'd0),
    .vector_task_valid_o(vector_task_valid),
    .vector_task_ready_i(vector_task_ready),
    .vector_task_opcode_o(),
    .vector_task_command_id_o(vector_task_command_id),
    .vector_task_desc_flat_o(),
    .vector_done_valid_i(vector_done_valid),
    .vector_done_ready_o(vector_done_ready),
    .vector_done_command_id_i(vector_done_command_id),
    .vector_done_status_i(vector_done_status),
    .vector_done_fault_addr_i(48'd0),
    .vector_done_progress_i(64'd0),
    .complex_task_valid_o(complex_task_valid),
    .complex_task_ready_i(complex_task_ready),
    .complex_task_opcode_o(),
    .complex_task_command_id_o(complex_task_command_id),
    .complex_task_desc_flat_o(),
    .complex_done_valid_i(complex_done_valid),
    .complex_done_ready_o(complex_done_ready),
    .complex_done_command_id_i(complex_done_command_id),
    .complex_done_status_i(complex_done_status),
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
    .task_query_state_o(),
    .task_query_status_o(task_query_status),
    .task_query_fault_addr_o(),
    .task_query_progress_o(),
    .task_query_user_tag_o(),
    .task_query_signal_event_o(),
    .task_query_error_info_o(),
    .task_query_done_flags_o(),
    .task_ack_valid_i(1'b0),
    .task_ack_command_id_i(12'd0),
    .task_ack_ready_o(),
    .matrix_done_protocol_error_o(),
    .scheduler_idle_o(),
    .scheduler_quiescent_o(),
    .engine_quiescent_o(engine_quiescent),
    .task_occupancy_o()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  initial begin
    int unsigned gap_cycles;

    clk = 1'b0;
    reset_n = 1'b0;
    abort = 1'b0;
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    dma_done_valid = 1'b0;
    dma_done_command_id = 12'd0;
    dma_done_status = NPU_STATUS_SUCCESS;
    dma_same_cycle_ready = 1'b0;
    vector_done_valid = 1'b0;
    vector_done_command_id = 12'd0;
    vector_done_status = NPU_STATUS_SUCCESS;
    complex_done_valid = 1'b0;
    complex_done_command_id = 12'd0;
    complex_done_status = NPU_STATUS_SUCCESS;
    task_query_valid = 1'b0;
    task_query_command_id = 12'd0;

    apply_reset();
    dma_same_cycle_ready = 1'b1;
    submit_command(make_command(6'd5, 10'h001, dma_payload()));
    submit_command(make_command(6'd5, 10'h002, dma_payload()));
    wait (dma_first_fire_count_q == 1);
    wait (dma_task_valid && !dma_task_ready &&
          (dma_task_command_id == 12'h002));
    if (engine_quiescent[0])
      $fatal(1, "DMA reported quiescent with active and staged work");
    repeat (3) @(posedge clk);
    @(negedge clk);
    if (!dma_task_valid || dma_task_ready ||
        (dma_task_command_id != 12'h002) ||
        (dma_second_fire_count_q != 0))
      $fatal(1, "DMA staged task was not held while the engine was busy");
    pulse_dma_done(12'h001);
    if ((dma_done_cycle_q != dma_second_fire_cycle_q) ||
        (dma_second_fire_count_q != 1) ||
        engine_quiescent[0] ||
        !dma_done_ready ||
        (dut.task_state_q[0] != NPU_TASK_SUCCESS) ||
        (dut.task_state_q[1] != NPU_TASK_RUNNING) ||
        (dut.task_command_id_q[dut.dma_active_slot_q] != 12'h002))
      $fatal(1, "DMA same-cycle completion/replacement order is incorrect");
    gap_cycles = dma_second_fire_cycle_q - dma_done_cycle_q;
    $display(
      "PREFETCH_GAP engine=DMA done_cycle=%0d next_fire_cycle=%0d edge_distance=%0d empty_cycles=0",
      dma_done_cycle_q, dma_second_fire_cycle_q, gap_cycles
    );
    dma_same_cycle_ready = 1'b0;
    dma_done_status = NPU_STATUS_ADDR_FAULT;
    pulse_dma_done(12'h002);
    expect_task_status(12'h002, NPU_STATUS_ADDR_FAULT);
    if (dma_second_fire_count_q != 1)
      $fatal(1, "DMA staged task fired more than once");
    if (!engine_quiescent[0])
      $fatal(1, "DMA did not become quiescent after its final completion");

    apply_reset();
    submit_command(make_command(6'd16, 10'h011, vector_payload()));
    submit_command(make_command(6'd16, 10'h012, vector_payload()));
    wait (vector_first_fire_count_q == 1);
    wait (vector_task_valid && !vector_task_ready &&
          (vector_task_command_id == 12'h012));
    if (engine_quiescent[2])
      $fatal(1, "Vector reported quiescent with active and staged work");
    repeat (3) @(posedge clk);
    @(negedge clk);
    if (!vector_task_valid || vector_task_ready ||
        (vector_task_command_id != 12'h012) ||
        (vector_second_fire_count_q != 0))
      $fatal(1, "Vector staged task was not held while the engine was busy");
    pulse_vector_done(12'h011);
    wait (vector_second_fire_count_q == 1);
    @(negedge clk);
    if ((vector_second_fire_cycle_q - vector_done_cycle_q) != 1 ||
        engine_quiescent[2] ||
        (dut.task_state_q[0] != NPU_TASK_SUCCESS) ||
        (dut.task_state_q[1] != NPU_TASK_RUNNING) ||
        (dut.task_command_id_q[dut.vector_active_slot_q] != 12'h012))
      $fatal(1, "Vector completion-to-dispatch order is incorrect");
    gap_cycles = vector_second_fire_cycle_q - vector_done_cycle_q - 1;
    $display(
      "PREFETCH_GAP engine=Vector done_cycle=%0d next_fire_cycle=%0d edge_distance=1 empty_cycles=%0d",
      vector_done_cycle_q, vector_second_fire_cycle_q, gap_cycles
    );
    vector_done_status = NPU_STATUS_BUS_SLVERR;
    pulse_vector_done(12'h012);
    expect_task_status(12'h012, NPU_STATUS_BUS_SLVERR);
    if (vector_second_fire_count_q != 1)
      $fatal(1, "Vector staged task fired more than once");
    if (!engine_quiescent[2])
      $fatal(1, "Vector did not become quiescent after its final completion");

    apply_reset();
    submit_command(make_command(6'd26, 10'h021, complex_payload()));
    submit_command(make_command(6'd26, 10'h022, complex_payload()));
    wait (complex_first_fire_count_q == 1);
    wait (complex_task_valid && !complex_task_ready &&
          (complex_task_command_id == 12'h022));
    if (engine_quiescent[3])
      $fatal(1, "Complex reported quiescent with active and staged work");
    repeat (3) @(posedge clk);
    @(negedge clk);
    if (!complex_task_valid || complex_task_ready ||
        (complex_task_command_id != 12'h022) ||
        (complex_second_fire_count_q != 0))
      $fatal(1, "Complex staged task was not held while the engine was busy");
    pulse_complex_done(12'h021);
    wait (complex_second_fire_count_q == 1);
    @(negedge clk);
    if ((complex_second_fire_cycle_q - complex_done_cycle_q) != 1 ||
        engine_quiescent[3] ||
        (dut.task_state_q[0] != NPU_TASK_SUCCESS) ||
        (dut.task_state_q[1] != NPU_TASK_RUNNING) ||
        (dut.task_command_id_q[dut.complex_active_slot_q] != 12'h022))
      $fatal(1, "Complex completion-to-dispatch order is incorrect");
    gap_cycles = complex_second_fire_cycle_q - complex_done_cycle_q - 1;
    $display(
      "PREFETCH_GAP engine=Complex done_cycle=%0d next_fire_cycle=%0d edge_distance=1 empty_cycles=%0d",
      complex_done_cycle_q, complex_second_fire_cycle_q, gap_cycles
    );
    complex_done_status = NPU_STATUS_NUMERIC_EXCEPTION;
    pulse_complex_done(12'h022);
    expect_task_status(12'h022, NPU_STATUS_NUMERIC_EXCEPTION);
    if (complex_second_fire_count_q != 1)
      $fatal(1, "Complex staged task fired more than once");
    if (!engine_quiescent[3])
      $fatal(1, "Complex did not become quiescent after its final completion");

    apply_reset();
    submit_command(make_command(6'd5, 10'h031, dma_payload()));
    submit_command(make_command(6'd5, 10'h032, dma_payload()));
    wait (dma_task_valid && !dma_task_ready &&
          (dma_task_command_id == 12'h032));
    @(negedge clk);
    abort = 1'b1;
    @(posedge clk);
    @(negedge clk);
    if (dut.lifecycle_rsp.dma_dispatch_valid_q || engine_quiescent[0])
      $fatal(1, "DMA abort released active work before completion");
    abort = 1'b0;
    pulse_dma_done(12'h031);
    if (!engine_quiescent[0])
      $fatal(1, "DMA abort did not become quiescent after active drain");

    $display("TB_SCHEDULER_DISPATCH_PREFETCH_PASS");
    $finish;
  end

endmodule
