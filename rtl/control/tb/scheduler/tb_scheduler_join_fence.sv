`timescale 1ns/1ps

module tb_scheduler_join_fence;
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;
  logic abort;

  logic         cfe_cmd_valid;
  logic         cfe_cmd_ready;
  logic [127:0] cfe_cmd;

  logic        dma_task_valid;
  logic        dma_task_ready;
  logic [11:0] dma_task_command_id;
  logic        dma_done_valid;
  logic        dma_done_ready;
  logic [11:0] dma_done_command_id;
  logic [7:0]  dma_done_status;

  logic        matrix_task_valid;
  logic [11:0] matrix_task_command_id;
  logic        matrix_done_valid;
  logic        matrix_done_ready;
  logic [11:0] matrix_done_command_id;
  logic [7:0]  matrix_done_status;
  logic        matrix_done_protocol_error;
  logic        complex_task_valid;
  logic [11:0] complex_task_command_id;
  logic        complex_done_ready;

  logic axi_test_valid = 1'b0, axi_test_ready;
  logic [63:0] axi_test_arg0 = '0, axi_test_arg1 = '0;
  logic axi_test_rsp_valid, axi_test_rsp_ready = 1'b1;
  logic [63:0] axi_test_rsp_data;
  logic        task_ack_valid;
  logic [11:0] task_ack_command_id;
  logic        task_ack_ready;

  logic        completion_valid;
  logic [11:0] completion_command_id;
  logic [3:0]  completion_engine;
  logic [7:0]  completion_opcode;
  logic [7:0]  completion_status;
  logic        scheduler_quiescent;
  logic [15:0] task_occupancy;
  logic task_query_valid;
  logic [11:0] task_query_command_id;
  logic task_query_found;
  logic [7:0] task_query_status;
  logic [31:0] task_query_error_info;

  logic        dma_dispatch_seen_q;
  logic [11:0] dma_dispatch_id_q;
  logic        matrix_dispatch_seen_q;
  logic [11:0] matrix_dispatch_id_q;
  logic        complex_dispatch_seen_q;
  logic [11:0] complex_dispatch_id_q;

  logic       completion_seen_q [0:15];
  logic [3:0] completion_engine_q [0:15];
  logic [7:0] completion_opcode_q [0:15];
  logic [7:0] completion_status_q [0:15];
  int unsigned cycle_q;
  int unsigned dma_fire_cycle_q [0:15];
  int unsigned dma_done_cycle_q [0:15];

  always #5 clk = ~clk;
  assign dma_task_ready = !dma_done_ready;

  function automatic logic [79:0] dma_payload();
    return {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
  endfunction

  function automatic logic [79:0] matrix_payload();
    return {
      14'h004, 14'h008, 14'h00c, 12'd0,
      6'd0, 6'd0, 6'd0,
      1'b0, NPU_DTYPE_INT32, 5'd0
    };
  endfunction

  function automatic logic [127:0] make_command(
    input logic [5:0] command_opcode,
    input logic [9:0] command_id,
    input logic [1:0] dtype,
    input logic [79:0] payload,
    input logic [7:0] wait0_event,
    input logic [7:0] wait1_event,
    input logic [7:0] signal_event
  );
    logic [127:0] command;
    begin
      command = 128'd0;
      command[127:122] = command_opcode;
      command[121:112] = command_id;
      command[111:104] = wait0_event;
      command[103:96] = wait1_event;
      command[95:88] = signal_event;
      command[81:80] = dtype;
      command[79:0] = payload;
      return command;
    end
  endfunction

  function automatic logic [127:0] make_ordered_nop(
    input logic [9:0] command_id
  );
    logic [127:0] command;
    begin
      command = make_command(
        6'd0, command_id, NPU_DTYPE_INT8, 80'd0,
        8'hff, 8'hff, 8'hff
      );
      command[84] = 1'b1;
      return command;
    end
  endfunction

  task automatic apply_reset;
    begin
      @(negedge clk);
      reset_n               = 1'b0;
      abort                 = 1'b0;
      cfe_cmd_valid         = 1'b0;
      cfe_cmd               = 128'd0;
      dma_done_valid        = 1'b0;
      dma_done_command_id   = 12'd0;
      dma_done_status       = NPU_STATUS_SUCCESS;
      matrix_done_valid     = 1'b0;
      matrix_done_command_id = 12'd0;
      matrix_done_status    = NPU_STATUS_SUCCESS;
      task_ack_valid        = 1'b0;
      task_ack_command_id   = 12'd0;
      repeat (4) @(posedge clk);
      @(negedge clk);
      reset_n = 1'b1;
      repeat (3) @(posedge clk);
    end
  endtask

  task automatic wait_for_dma_dispatch(
    input logic [11:0] expected_command_id
  );
    int unsigned cycles;
    begin
      cycles = 0;
      while ((!dma_dispatch_seen_q ||
              (dma_dispatch_id_q != expected_command_id)) &&
             (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (!dma_dispatch_seen_q ||
          (dma_dispatch_id_q != expected_command_id))
        $fatal(
          1,
          "DMA command %0d did not dispatch: ids=%0d/%0d/%0d/%0d states=%0d/%0d/%0d/%0d active=%0b",
          expected_command_id,
          dut.task_command_id_q[0],
          dut.task_command_id_q[1],
          dut.task_command_id_q[2],
          dut.task_command_id_q[3],
          dut.task_state_q[0],
          dut.task_state_q[1],
          dut.task_state_q[2],
          dut.task_state_q[3],
          dut.lifecycle_rsp.dma_active_q
        );
    end
  endtask

  task automatic wait_for_dma_stage(
    input logic [11:0] expected_command_id
  );
    int unsigned cycles;
    begin
      cycles = 0;
      while (!(dut.lifecycle_rsp.dma_dispatch_valid_q &&
               (dut.lifecycle_rsp.dma_dispatch_command_id_q == expected_command_id)) &&
             (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (!dut.lifecycle_rsp.dma_dispatch_valid_q ||
          (dut.lifecycle_rsp.dma_dispatch_command_id_q != expected_command_id))
        $fatal(1, "DMA command %0d was not prefetched",
               expected_command_id);
    end
  endtask

  task automatic check_dma_prefetch_gap(
    input logic [3:0] done_command_id,
    input logic [3:0] next_command_id
  );
    int unsigned edge_distance;
    begin
      wait_for_dma_dispatch({8'd0, next_command_id});
      edge_distance =
        dma_fire_cycle_q[next_command_id] -
        dma_done_cycle_q[done_command_id];
      if (edge_distance != 1)
        $fatal(
          1,
          "DMA %0d done to DMA %0d fire distance=%0d expected=1",
          done_command_id, next_command_id, edge_distance
        );
      $display(
        "PREFETCH_GAP engine=DMA done_id=%0d next_id=%0d done_cycle=%0d next_fire_cycle=%0d edge_distance=%0d empty_cycles=0",
        done_command_id,
        next_command_id,
        dma_done_cycle_q[done_command_id],
        dma_fire_cycle_q[next_command_id],
        edge_distance
      );
    end
  endtask

  task automatic wait_for_matrix_dispatch(
    input logic [11:0] expected_command_id
  );
    int unsigned cycles;
    begin
      cycles = 0;
      while ((!matrix_dispatch_seen_q ||
              (matrix_dispatch_id_q != expected_command_id)) &&
             (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (!matrix_dispatch_seen_q ||
          (matrix_dispatch_id_q != expected_command_id))
        $fatal(1, "Matrix command %0d did not dispatch",
               expected_command_id);
    end
  endtask

  task automatic submit_command(input logic [127:0] command);
    begin
      @(negedge clk);
      cfe_cmd       = command;
      cfe_cmd_valid = 1'b1;
      while (!cfe_cmd_ready) @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      cfe_cmd_valid = 1'b0;
      cfe_cmd       = 128'd0;
      while (dut.dispatch_frontend_rsp.cmd_admit_valid_q) @(negedge clk);
    end
  endtask

  task automatic wait_for_engine_pair;
    int unsigned cycles;
    begin
      cycles = 0;
      while (!(dma_dispatch_seen_q && matrix_dispatch_seen_q) &&
             (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (!(dma_dispatch_seen_q && matrix_dispatch_seen_q))
        $fatal(1, "producer engines did not accept both tasks");
      if ((dma_dispatch_id_q != 12'h001) ||
          (matrix_dispatch_id_q != 12'h002))
        $fatal(1, "producer command IDs changed at dispatch");
      if (!(dma_done_ready && matrix_done_ready))
        $fatal(1, "producer engines were not both active");
    end
  endtask

  task automatic wait_for_matrix_complex_pair;
    int unsigned cycles;
    begin
      cycles = 0;
      while (!(matrix_dispatch_seen_q && complex_dispatch_seen_q) &&
             (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (!(matrix_dispatch_seen_q && complex_dispatch_seen_q))
        $fatal(1, "Matrix and Complex tasks did not both dispatch");
      if ((matrix_dispatch_id_q != 12'h001) ||
          (complex_dispatch_id_q != 12'h002))
        $fatal(1, "Matrix/Complex command IDs changed at dispatch");
      if (!(matrix_done_ready && complex_done_ready))
        $fatal(1, "Matrix and Complex were not both active");
    end
  endtask

  task automatic complete_dma(
    input logic [11:0] expected_command_id,
    input logic [7:0] status
  );
    begin
      wait (dma_done_ready);
      if (dma_dispatch_id_q != expected_command_id)
        $fatal(1, "unexpected active DMA command");
      @(negedge clk);
      dma_done_command_id = expected_command_id;
      dma_done_status     = status;
      dma_done_valid      = 1'b1;
      @(posedge clk);
      @(negedge clk);
      dma_done_valid = 1'b0;
    end
  endtask

  task automatic complete_matrix(
    input logic [11:0] expected_command_id,
    input logic [7:0] status
  );
    begin
      wait (matrix_done_ready);
      if (matrix_dispatch_id_q != expected_command_id)
        $fatal(1, "unexpected active Matrix command");
      @(negedge clk);
      matrix_done_command_id = expected_command_id;
      matrix_done_status     = status;
      matrix_done_valid      = 1'b1;
      @(posedge clk);
      @(negedge clk);
      matrix_done_valid = 1'b0;
    end
  endtask

  task automatic acknowledge_task(input logic [11:0] command_id);
    int unsigned cycles;
    logic accepted;
    begin
      @(negedge clk);
      task_ack_command_id = command_id;
      task_ack_valid      = 1'b1;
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
          "command %0d was not ready for ACK: state=%0d notify=%0b",
          command_id,
          dut.task_state_q[0],
          dut.task_notify_q[0]
        );
      @(negedge clk);
      task_ack_valid      = 1'b0;
      task_ack_command_id = 12'd0;
    end
  endtask

  task automatic wait_for_event(
    input int unsigned event_id,
    input logic [2:0] expected_state
  );
    int unsigned cycles;
    begin
      cycles = 0;
      while ((dut.event_state_q[event_id] != expected_state) &&
             (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (dut.event_state_q[event_id] != expected_state)
        $fatal(
          1,
          "event %0d state=%0d expected=%0d",
          event_id,
          dut.event_state_q[event_id],
          expected_state
        );
    end
  endtask

  task automatic wait_for_completion(
    input int unsigned command_id,
    input logic [3:0] expected_engine,
    input logic [7:0] expected_opcode,
    input logic [7:0] expected_status
  );
    int unsigned cycles;
    begin
      cycles = 0;
      while (!completion_seen_q[command_id] && (cycles < 256)) begin
        @(negedge clk);
        cycles++;
      end
      if (!completion_seen_q[command_id])
        $fatal(1, "command %0d did not complete", command_id);
      if ((completion_engine_q[command_id] != expected_engine) ||
          (completion_opcode_q[command_id] != expected_opcode) ||
          (completion_status_q[command_id] != expected_status)) begin
        $fatal(
          1,
          "command %0d completion engine/opcode/status=%0h/%0h/%0h",
          command_id,
          completion_engine_q[command_id],
          completion_opcode_q[command_id],
          completion_status_q[command_id]
        );
      end
    end
  endtask

  task automatic expect_not_completed(
    input int unsigned command_id,
    input int unsigned cycles
  );
    begin
      repeat (cycles) @(posedge clk);
      @(negedge clk);
      if (completion_seen_q[command_id])
        $fatal(1, "command %0d completed too early", command_id);
    end
  endtask

  task automatic start_join(input logic join_or);
    logic [79:0] join_payload;
    begin
      submit_command(make_command(
        6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
        8'hff, 8'hff, 8'h01
      ));
      submit_command(make_command(
        6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
        8'hff, 8'hff, 8'h02
      ));
      join_payload = 80'd0;
      join_payload[75] = join_or;
      submit_command(make_command(
        6'd3, 10'h003, NPU_DTYPE_INT8, join_payload,
        8'h01, 8'h02, 8'h03
      ));
      wait_for_engine_pair();
      if ((dut.event_state_q[1] != NPU_EVENT_PENDING) ||
          (dut.event_state_q[2] != NPU_EVENT_PENDING) ||
          (dut.event_state_q[3] != NPU_EVENT_PENDING))
        $fatal(1, "join events were not pending before producer completion");
    end
  endtask

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_q <= 0;
      dma_dispatch_seen_q    <= 1'b0;
      dma_dispatch_id_q      <= 12'd0;
      matrix_dispatch_seen_q <= 1'b0;
      matrix_dispatch_id_q   <= 12'd0;
      complex_dispatch_seen_q <= 1'b0;
      complex_dispatch_id_q   <= 12'd0;
      for (int unsigned command_id = 0;
           command_id < 16; command_id++) begin
        dma_fire_cycle_q[command_id]       <= 0;
        dma_done_cycle_q[command_id]       <= 0;
        completion_seen_q[command_id]   <= 1'b0;
        completion_engine_q[command_id] <= 4'd0;
        completion_opcode_q[command_id] <= 8'd0;
        completion_status_q[command_id] <= 8'd0;
      end
    end else begin
      cycle_q <= cycle_q + 1;
      if (dma_task_valid && dma_task_ready) begin
        dma_dispatch_seen_q <= 1'b1;
        dma_dispatch_id_q   <= dma_task_command_id;
        dma_fire_cycle_q[dma_task_command_id[3:0]] <= cycle_q;
      end
      if (dma_done_valid && dma_done_ready) begin
        dma_done_cycle_q[dma_done_command_id[3:0]] <= cycle_q;
      end
      if (matrix_task_valid) begin
        if ((matrix_task_command_id == 12'h003) &&
            !((dut.task_state_q[1] == NPU_TASK_SUCCESS) ||
              (dut.task_state_q[1] == NPU_TASK_ERROR)))
          $fatal(1, "task after ordered command dispatched too early");
        matrix_dispatch_seen_q <= 1'b1;
        matrix_dispatch_id_q   <= matrix_task_command_id;
      end
      if (complex_task_valid) begin
        complex_dispatch_seen_q <= 1'b1;
        complex_dispatch_id_q   <= complex_task_command_id;
      end
      if (completion_valid) begin
        if (completion_command_id[11:4] != 8'd0)
          $fatal(1, "completion command ID exceeds test monitor range");
        completion_seen_q[completion_command_id[3:0]]   <= 1'b1;
        completion_engine_q[completion_command_id[3:0]] <=
          completion_engine;
        completion_opcode_q[completion_command_id[3:0]] <=
          completion_opcode;
        completion_status_q[completion_command_id[3:0]] <=
          completion_status;
      end
    end
  end

  always @(negedge clk) begin : check_resident_age_invariant
    integer resident_count;

    resident_count = 0;
    if (reset_n) begin
      for (int unsigned slot = 0; slot < 16; slot++) begin
        if (dut.task_state_q[slot] != NPU_TASK_FREE)
          resident_count++;
      end
      if (dut.task_table_count_q !== 5'(resident_count))
        $fatal(
          1, "resident count=%0d tracked=%0d",
          resident_count, dut.task_table_count_q
        );
      if (task_occupancy !==
          (16'(resident_count) +
           {15'd0, dut.dispatch_frontend_rsp.cmd_admit_valid_q}))
        $fatal(1, "reported task occupancy differs from resident table");
      if (dut.event_admission_rsp.free_found &&
          dut.ctl_fence_target_q[dut.free_slot])
        $fatal(1, "FENCE-protected free slot was selected for admission");

      for (int unsigned lhs = 0; lhs < 16; lhs++) begin
        if (dut.task_state_q[lhs] != NPU_TASK_FREE) begin
          if ({1'b0, dut.task_age_rank_q[lhs]} >=
              5'(resident_count))
            $fatal(1, "slot %0d age rank is outside resident count", lhs);
          for (int unsigned rhs = lhs + 1; rhs < 16; rhs++) begin
            if ((dut.task_state_q[rhs] != NPU_TASK_FREE) &&
                (dut.task_age_rank_q[lhs] ==
                 dut.task_age_rank_q[rhs]))
              $fatal(1, "resident slots %0d/%0d share an age rank",
                     lhs, rhs);
          end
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

    .matrix_task_valid_o(matrix_task_valid),
    .matrix_task_ready_i(1'b1),
    .matrix_task_opcode_o(),
    .matrix_task_command_id_o(matrix_task_command_id),
    .matrix_task_desc_flat_o(),
    .matrix_done_valid_i(matrix_done_valid),
    .matrix_done_ready_o(matrix_done_ready),
    .matrix_done_command_id_i(matrix_done_command_id),
    .matrix_done_status_i(matrix_done_status),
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

    .complex_task_valid_o(complex_task_valid),
    .complex_task_ready_i(1'b1),
    .complex_task_opcode_o(),
    .complex_task_command_id_o(complex_task_command_id),
    .complex_task_desc_flat_o(),
    .complex_done_valid_i(1'b0),
    .complex_done_ready_o(complex_done_ready),
    .complex_done_command_id_i(12'd0),
    .complex_done_status_i(NPU_STATUS_SUCCESS),
    .complex_done_fault_addr_i(48'd0),
    .complex_done_progress_i(64'd0),

    .completion_valid_o(completion_valid),
    .completion_ready_i(1'b1),
    .completion_command_id_o(completion_command_id),
    .completion_engine_o(completion_engine),
    .completion_opcode_o(completion_opcode),
    .completion_status_o(completion_status),
    .completion_fault_addr_o(),
    .completion_progress_o(),
    .completion_irq_success_o(),
    .completion_irq_error_o(),

    .axi_ctl_valid_i(axi_test_valid),
    .axi_ctl_ready_o(axi_test_ready),
    .axi_ctl_op_i(NPU_CTL_QUERY),
    .axi_ctl_arg0_i(axi_test_arg0),
    .axi_ctl_arg1_i(axi_test_arg1),
    .axi_ctl_cancel_i(1'b0),
    .axi_ctl_rsp_valid_o(axi_test_rsp_valid),
    .axi_ctl_rsp_ready_i(axi_test_rsp_ready),
    .axi_ctl_rsp_data_o(axi_test_rsp_data),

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
    .task_query_error_info_o(task_query_error_info),
    .task_query_done_flags_o(),

    .task_ack_valid_i(task_ack_valid),
    .task_ack_command_id_i(task_ack_command_id),
    .task_ack_ready_o(task_ack_ready),

    .matrix_done_protocol_error_o(matrix_done_protocol_error),
    .scheduler_idle_o(),
    .scheduler_quiescent_o(scheduler_quiescent),
    .engine_quiescent_o(),
    .task_occupancy_o(task_occupancy)
  );
  /* verilator lint_on PINCONNECTEMPTY */

  initial begin
    logic [79:0] fence_payload;
    logic [11:0] stale_wait_command_id;
    logic [11:0] reused_slot_command_id;
    logic [11:0] temporary_command_id;
    int unsigned cycles;

    clk                    = 1'b0;
    reset_n                = 1'b0;
    cfe_cmd_valid          = 1'b0;
    cfe_cmd                = 128'd0;
    dma_done_valid         = 1'b0;
    dma_done_command_id    = 12'd0;
    dma_done_status        = NPU_STATUS_SUCCESS;
    matrix_done_valid      = 1'b0;
    matrix_done_command_id = 12'd0;
    matrix_done_status     = NPU_STATUS_SUCCESS;
    task_ack_valid         = 1'b0;
    task_ack_command_id    = 12'd0;
    task_query_valid       = 1'b0;
    task_query_command_id  = 12'd0;

    apply_reset();
    submit_command(make_command(
      6'd12, 10'h001, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'hff
    ));
    submit_command(make_command(
      6'd38, 10'h002, NPU_DTYPE_INT32, 80'd0,
      8'hff, 8'hff, 8'hff
    ));
    wait_for_matrix_complex_pair();
    $display(
      "PASS: Matrix and Complex dispatch overlap command_ids=%03h,%03h",
      matrix_dispatch_id_q, complex_dispatch_id_q
    );

    apply_reset();
    start_join(1'b1);
    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    wait_for_event(1, NPU_EVENT_SUCCESS);
    wait_for_completion(
      3, NPU_ENGINE_CONTROL, NPU_OPCODE_EVENT_JOIN, NPU_STATUS_SUCCESS
    );
    wait_for_event(3, NPU_EVENT_SUCCESS);
    if (!matrix_done_ready || completion_seen_q[2])
      $fatal(1, "OR join waited for the second producer after one success");
    complete_matrix(12'h002, NPU_STATUS_SUCCESS);
    wait_for_completion(
      2, NPU_ENGINE_MATRIX, NPU_OPCODE_GEMM, NPU_STATUS_SUCCESS
    );
    $display("PASS: EVENT_JOIN OR continued after either producer succeeded");

    apply_reset();
    start_join(1'b1);
    complete_dma(12'h001, NPU_STATUS_BUS_SLVERR);
    wait_for_event(1, NPU_EVENT_ERROR);
    expect_not_completed(3, 8);
    if (dut.event_state_q[3] != NPU_EVENT_PENDING)
      $fatal(1, "OR join failed before both producer events failed");
    complete_matrix(12'h002, NPU_STATUS_BUS_SLVERR);
    wait_for_completion(
      3, NPU_ENGINE_CONTROL, NPU_OPCODE_EVENT_JOIN,
      NPU_STATUS_DEPENDENCY_FAILED
    );
    wait_for_event(3, NPU_EVENT_ERROR);
    $display("PASS: EVENT_JOIN OR failed only after both producers failed");

    apply_reset();
    start_join(1'b0);
    complete_dma(12'h001, NPU_STATUS_BUS_SLVERR);
    wait_for_event(1, NPU_EVENT_ERROR);
    wait_for_completion(
      3, NPU_ENGINE_CONTROL, NPU_OPCODE_EVENT_JOIN,
      NPU_STATUS_DEPENDENCY_FAILED
    );
    wait_for_event(3, NPU_EVENT_ERROR);
    if (!matrix_done_ready || completion_seen_q[2])
      $fatal(1, "AND join waited for the second producer after one failure");
    complete_matrix(12'h002, NPU_STATUS_SUCCESS);
    $display("PASS: EVENT_JOIN AND failed after either producer failed");

    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'h01
    ));
    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'h02
    ));
    wait_for_engine_pair();

    cycles = 0;
    while ((dut.u_dispatch_frontend.select_scan_slot_q != 4'd4) && (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (dut.u_dispatch_frontend.select_scan_slot_q != 4'd4)
      $fatal(1, "shared selection scan did not reach slot 4");
    complete_matrix(12'h002, NPU_STATUS_SUCCESS);

    cycles = 0;
    while (!((dut.u_dispatch_frontend.select_scan_slot_q == 4'd4) &&
             dut.u_dispatch_frontend.completion_scan_mask_q[1] &&
             dut.u_dispatch_frontend.event_publish_scan_mask_q[1]) &&
           (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.u_dispatch_frontend.completion_scan_mask_q[1] ||
        !dut.u_dispatch_frontend.event_publish_scan_mask_q[1])
      $fatal(1, "later task was not present in the scan snapshot");
    complete_dma(12'h001, NPU_STATUS_SUCCESS);

    wait_for_event(1, NPU_EVENT_SUCCESS);
    if (dut.event_state_q[2] != NPU_EVENT_PENDING)
      $fatal(1, "later Event was published before the earlier Event");
    wait_for_completion(
      1, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D, NPU_STATUS_SUCCESS
    );
    if (completion_seen_q[2])
      $fatal(1, "later completion was reported before the earlier task");
    wait_for_event(2, NPU_EVENT_SUCCESS);
    wait_for_completion(
      2, NPU_ENGINE_MATRIX, NPU_OPCODE_GEMM, NPU_STATUS_SUCCESS
    );
    $display(
      "PASS: new earlier notify restarts completion and Event selection"
    );

    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    wait_for_dma_dispatch(12'h001);
    fence_payload = 80'd0;
    fence_payload[79:76] = 4'b0001;
    submit_command(make_command(
      6'd4, 10'h002, NPU_DTYPE_INT8, fence_payload,
      8'hff, 8'hff, 8'hff
    ));

    cycles = 0;
    while ((dut.u_dispatch_frontend.select_scan_slot_q != 4'd4) && (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (dut.u_dispatch_frontend.select_scan_slot_q != 4'd4)
      $fatal(1, "shared Control scan did not reach slot 4");
    submit_command(make_command(
      6'd0, 10'h003, NPU_DTYPE_INT8, 80'd0,
      8'hff, 8'hff, 8'hff
    ));

    cycles = 0;
    while (!((dut.u_dispatch_frontend.select_scan_slot_q == 4'd4) &&
             dut.u_dispatch_frontend.control_scan_mask_q[2]) &&
           (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.u_dispatch_frontend.control_scan_mask_q[2])
      $fatal(1, "later Control task was not in the scan snapshot");
    if ((dut.task_state_q[2] != NPU_TASK_WAIT_EVENT) &&
        (dut.task_state_q[2] != NPU_TASK_READY))
      $fatal(1, "later Control task executed before the earlier task");
    complete_dma(12'h001, NPU_STATUS_SUCCESS);

    cycles = 0;
    while (!((dut.task_state_q[1] == NPU_TASK_SUCCESS) ||
             (dut.task_state_q[1] == NPU_TASK_ERROR)) &&
           (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (dut.task_state_q[1] != NPU_TASK_SUCCESS)
      $fatal(1, "earlier GLOBAL_FENCE did not complete successfully");
    wait_for_completion(
      2, NPU_ENGINE_CONTROL, NPU_OPCODE_GLOBAL_FENCE, NPU_STATUS_SUCCESS
    );
    if (completion_seen_q[3])
      $fatal(1, "later Control completion preceded the earlier task");
    wait_for_completion(
      3, NPU_ENGINE_CONTROL, NPU_OPCODE_NOP, NPU_STATUS_SUCCESS
    );
    $display("PASS: new earlier READY Control task restarts selection");

    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    wait_for_dma_dispatch(12'h001);
    submit_command(make_ordered_nop(10'h002));
    submit_command(make_command(
      6'd12, 10'h003, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'hff
    ));
    if (!dut.task_predecessor_mask_q[1][0] ||
        !dut.task_predecessor_mask_q[2][1])
      $fatal(1, "ordered predecessor masks were not captured");
    expect_not_completed(2, 8);
    if (matrix_dispatch_seen_q)
      $fatal(1, "task after ordered command dispatched too early");

    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    wait_for_completion(
      1, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D, NPU_STATUS_SUCCESS
    );
    wait_for_completion(
      2, NPU_ENGINE_CONTROL, NPU_OPCODE_NOP, NPU_STATUS_SUCCESS
    );
    wait_for_matrix_dispatch(12'h003);
    complete_matrix(12'h003, NPU_STATUS_SUCCESS);
    $display("PASS: ordered task waits for earlier work and blocks later work");

    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'hff
    ));
    wait_for_engine_pair();
    fence_payload = 80'd0;
    fence_payload[79:76] = 4'b0011;
    submit_command(make_command(
      6'd4, 10'h003, NPU_DTYPE_INT8, fence_payload,
      8'hff, 8'hff, 8'hff
    ));
    if (dut.task_predecessor_mask_q[2][1:0] != 2'b11)
      $fatal(1, "fence did not capture both active predecessors");
    expect_not_completed(3, 8);

    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    wait_for_completion(
      1, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D, NPU_STATUS_SUCCESS
    );
    acknowledge_task(12'h001);
    if ((dut.task_state_q[0] != NPU_TASK_FREE) ||
        dut.task_predecessor_mask_q[2][0])
      $fatal(1, "completed predecessor bit was not cleared before reuse");
    submit_command(make_command(
      6'd5, 10'h004, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    wait_for_dma_dispatch(12'h004);
    if ((dut.task_command_id_q[0] != 12'h004) ||
        dut.task_predecessor_mask_q[2][0])
      $fatal(1, "reused slot incorrectly blocked the fence");
    expect_not_completed(3, 8);

    complete_matrix(12'h002, NPU_STATUS_SUCCESS);
    wait_for_completion(
      2, NPU_ENGINE_MATRIX, NPU_OPCODE_GEMM, NPU_STATUS_SUCCESS
    );
    wait_for_completion(
      3, NPU_ENGINE_CONTROL, NPU_OPCODE_GLOBAL_FENCE, NPU_STATUS_SUCCESS
    );
    if (!dma_done_ready || (dma_dispatch_id_q != 12'h004))
      $fatal(1, "fence waited for the new occupant of a reused slot");
    complete_dma(12'h004, NPU_STATUS_SUCCESS);
    $display(
      "PASS: predecessor masks handle early completion and slot reuse"
    );

    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'hff
    ));
    wait_for_engine_pair();
    fence_payload = 80'd0;
    fence_payload[79:76] = 4'b0001;
    submit_command(make_command(
      6'd4, 10'h003, NPU_DTYPE_INT8, fence_payload,
      8'hff, 8'hff, 8'hff
    ));
    if (!dut.task_predecessor_mask_q[2][0] ||
        dut.task_predecessor_mask_q[2][1])
      $fatal(1, "GLOBAL_FENCE engine mask selected the wrong predecessors");
    expect_not_completed(3, 8);
    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    wait_for_completion(
      3, NPU_ENGINE_CONTROL, NPU_OPCODE_GLOBAL_FENCE,
      NPU_STATUS_SUCCESS
    );
    if (!matrix_done_ready || completion_seen_q[2])
      $fatal(1, "DMA-masked GLOBAL_FENCE waited for Matrix");
    complete_matrix(12'h002, NPU_STATUS_SUCCESS);
    $display("PASS: GLOBAL_FENCE ignored the unselected Matrix engine");

    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'h01
    ));
    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'h02
    ));
    submit_command(make_command(
      6'd5, 10'h003, NPU_DTYPE_INT8, dma_payload(),
      8'h01, 8'h02, 8'hff
    ));
    wait_for_engine_pair();
    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    wait_for_event(1, NPU_EVENT_SUCCESS);
    repeat (24) @(posedge clk);
    @(negedge clk);
    if (dma_done_ready || (dma_dispatch_id_q == 12'h003))
      $fatal(1, "ordinary task ignored its second Event dependency");
    complete_matrix(12'h002, NPU_STATUS_SUCCESS);
    wait_for_event(2, NPU_EVENT_SUCCESS);
    wait_for_dma_dispatch(12'h003);
    complete_dma(12'h003, NPU_STATUS_SUCCESS);
    wait_for_completion(
      3, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D, NPU_STATUS_SUCCESS
    );
    $display("PASS: ordinary task requires both Event dependencies");

    /*
     * Keep the second producer active while the first producer frees slot 0.
     * The new slot-0 waiter is then inspected on the edge that publishes the
     * second producer's Event.  Its registered scan result must already see
     * the terminal Event state.
     */
    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'h01
    ));
    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'h02
    ));
    wait_for_engine_pair();
    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    wait_for_event(1, NPU_EVENT_SUCCESS);
    wait_for_completion(
      1, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D, NPU_STATUS_SUCCESS
    );
    acknowledge_task(12'h001);
    submit_command(make_command(
      6'd5, 10'h003, NPU_DTYPE_INT8, dma_payload(),
      8'h02, 8'hff, 8'hff
    ));
    if ((dut.task_command_id_q[0] != 12'h003) ||
        (dut.task_state_q[0] != NPU_TASK_WAIT_EVENT))
      $fatal(
        1,
        "slot-0 waiter id/state=%0h/%0d slots1/2=%0h/%0d %0h/%0d event2=%0d",
        dut.task_command_id_q[0],
        dut.task_state_q[0],
        dut.task_command_id_q[1],
        dut.task_state_q[1],
        dut.task_command_id_q[2],
        dut.task_state_q[2],
        dut.event_state_q[2]
      );
    complete_matrix(12'h002, NPU_STATUS_SUCCESS);
    cycles = 0;
    while (!(dut.lifecycle_rsp.event_publish_pending_valid_q &&
             (dut.event_publish_pending_slot_q == 4'd1)) &&
           (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.lifecycle_rsp.event_publish_pending_valid_q)
      $fatal(1, "second producer Event was not selected for publication");
    if (dut.wait_scan_slot_q != 4'd0)
      $fatal(1, "Event publication did not align with slot-0 scan");
    @(posedge clk);
    @(negedge clk);
    if (!(dut.u_lifecycle.wait_eval_valid_q &&
          (dut.u_lifecycle.wait_eval_slot_q == 4'd0) &&
          dut.event_admission_rsp.wait_eval_dependency_success_q))
      $fatal(1, "slot scanner did not forward Event publication");
    @(posedge clk);
    @(negedge clk);
    if (dut.task_state_q[0] != NPU_TASK_READY)
      $fatal(1, "forwarded Event result did not release slot-0 waiter");
    $display("PASS: Event publication is forwarded into the slot scanner");

    /*
     * Slot 15 is the last waiter inspected after slot 0 observes the Event
     * publication.  The scanner crosses the other fifteen slots before its
     * registered decision identifies slot 15.
     */
    apply_reset();
    submit_command(make_command(
      6'd5, 10'h000, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'h01
    ));
    wait_for_dma_dispatch(12'h000);
    for (int unsigned command_id = 1;
         command_id < 16; command_id++) begin
      submit_command(make_command(
        6'd5, 10'(command_id), NPU_DTYPE_INT8, dma_payload(),
        8'h01, 8'hff, 8'hff
      ));
    end
    if ((dut.task_command_id_q[15] != 12'h00f) ||
        (dut.task_state_q[15] != NPU_TASK_WAIT_EVENT))
      $fatal(1, "slot-15 Event waiter was not admitted");
    complete_dma(12'h000, NPU_STATUS_SUCCESS);
    cycles = 0;
    while (!(dut.lifecycle_rsp.event_publish_pending_valid_q &&
             (dut.event_publish_pending_slot_q == 4'd0)) &&
           (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.lifecycle_rsp.event_publish_pending_valid_q)
      $fatal(1, "producer Event was not selected for publication");
    if (dut.wait_scan_slot_q != 4'd0)
      $fatal(1, "producer publication did not start at scan slot 0");
    @(posedge clk);
    @(negedge clk);
    if (dut.event_state_q[1] != NPU_EVENT_SUCCESS)
      $fatal(1, "producer Event was not published");
    cycles = 0;
    while (!(dut.u_lifecycle.wait_eval_valid_q &&
             (dut.u_lifecycle.wait_eval_slot_q == 4'd15) &&
             dut.event_admission_rsp.wait_eval_dependency_success_q) &&
           (cycles < 32)) begin
      @(posedge clk);
      @(negedge clk);
      cycles++;
    end
    if (cycles != 15)
      $fatal(1, "slot-15 scan delay=%0d expected=15", cycles);
    @(posedge clk);
    @(negedge clk);
    if (dut.task_state_q[15] != NPU_TASK_READY)
      $fatal(1, "slot-15 waiter did not become ready");
    $display("PASS: dependency scanner covers the 15-slot maximum delay");

    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'h01
    ));
    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
      8'h01, 8'hff, 8'hff
    ));
    wait_for_dma_dispatch(12'h001);
    if ((dut.task_state_q[1] != NPU_TASK_WAIT_EVENT) ||
        scheduler_quiescent)
      $fatal(1, "WAIT_EVENT task was reported quiescent");
    complete_dma(12'h001, NPU_STATUS_BUS_SLVERR);
    cycles = 0;
    while (!(dut.lifecycle_rsp.event_publish_pending_valid_q &&
             (dut.event_publish_pending_slot_q == 4'd0)) &&
           (cycles < 256)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.lifecycle_rsp.event_publish_pending_valid_q)
      $fatal(1, "failed producer Event did not reach publication");
    if ((dut.task_state_q[1] != NPU_TASK_WAIT_EVENT) ||
        scheduler_quiescent)
      $fatal(1, "Event publication made a waiting task quiescent");
    wait_for_event(1, NPU_EVENT_ERROR);
    cycles = 0;
    while ((dut.task_state_q[1] == NPU_TASK_WAIT_EVENT) &&
           (cycles < 32)) begin
      if (scheduler_quiescent)
        $fatal(1, "dependency scan was reported quiescent");
      @(negedge clk);
      cycles++;
    end
    if ((dut.task_state_q[1] != NPU_TASK_ERROR) ||
        (dut.u_lifecycle.task_status_q[1] != NPU_STATUS_DEPENDENCY_FAILED))
      $fatal(1, "ordinary waiter did not classify one ERROR as failure");
    task_query_command_id = 12'h002;
    task_query_valid = 1'b1;
    #1;
    if (!task_query_found ||
        (task_query_status != NPU_STATUS_DEPENDENCY_FAILED) ||
        (task_query_error_info[30:28] != 3'd6) ||
        (task_query_error_info[23:16] != NPU_STATUS_DEPENDENCY_FAILED)) begin
      $fatal(1, "dependency query did not preserve status/stage ABI");
    end
    task_query_valid = 1'b0;
    task_query_command_id = 12'd0;
    if (matrix_dispatch_seen_q)
      $fatal(1, "failed ordinary waiter reached the Matrix engine");
    wait_for_completion(
      2, NPU_ENGINE_MATRIX, NPU_OPCODE_GEMM,
      NPU_STATUS_DEPENDENCY_FAILED
    );
    cycles = 0;
    while (!scheduler_quiescent && (cycles < 128)) begin
      @(negedge clk);
      cycles++;
    end
    if (!scheduler_quiescent)
      $fatal(1, "terminal dependency result did not become quiescent");
    $display(
      "PASS: ordinary dependency failure and scheduler quiescence"
    );

    /*
     * Retain a successful wait-scan record for slot 1, then let that task
     * dispatch, terminate, and release the slot normally.  A new waiter with
     * a different command ID reuses slot 1 while Event 2 remains pending.
     * Re-presenting the retained record for one edge directly checks that the
     * command ID comparison prevents an old registered decision from changing
     * the new occupant.
     */
    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'h01
    ));
    wait_for_dma_dispatch(12'h001);
    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    wait_for_event(1, NPU_EVENT_SUCCESS);
    wait_for_completion(
      1, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D, NPU_STATUS_SUCCESS
    );
    acknowledge_task(12'h001);

    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'h02
    ));
    wait_for_matrix_dispatch(12'h002);
    submit_command(make_command(
      6'd5, 10'h003, NPU_DTYPE_INT8, dma_payload(),
      8'h01, 8'hff, 8'hff
    ));
    if ((dut.task_command_id_q[1] != 12'h003) ||
        (dut.task_state_q[1] != NPU_TASK_WAIT_EVENT))
      $fatal(1, "old waiter was not admitted into slot 1");
    cycles = 0;
    while (!(dut.u_lifecycle.wait_eval_valid_q &&
             (dut.u_lifecycle.wait_eval_slot_q == 4'd1) &&
             dut.event_admission_rsp.wait_eval_dependency_success_q) &&
           (cycles < 32)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.u_lifecycle.wait_eval_valid_q)
      $fatal(1, "old waiter scan result was not registered");
    stale_wait_command_id = dut.u_lifecycle.wait_eval_command_id_q;
    if (stale_wait_command_id != dut.task_command_id_q[1])
      $fatal(1, "registered old waiter command ID did not match slot 1");

    wait_for_dma_dispatch(12'h003);
    complete_dma(12'h003, NPU_STATUS_SUCCESS);
    wait_for_completion(
      3, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D, NPU_STATUS_SUCCESS
    );
    acknowledge_task(12'h003);
    if (dut.task_state_q[1] != NPU_TASK_FREE)
      $fatal(1, "old waiter slot was not released");

    submit_command(make_command(
      6'd5, 10'h004, NPU_DTYPE_INT8, dma_payload(),
      8'h02, 8'hff, 8'hff
    ));
    if ((dut.task_command_id_q[1] != 12'h004) ||
        (dut.task_state_q[1] != NPU_TASK_WAIT_EVENT) ||
        (dut.u_lifecycle.task_status_q[1] != NPU_STATUS_SUCCESS))
      $fatal(1, "new waiter did not reuse slot 1 in WAIT_EVENT");
    reused_slot_command_id = dut.task_command_id_q[1];
    if (reused_slot_command_id == stale_wait_command_id)
      $fatal(1, "reused slot did not receive a new command ID");

    @(negedge clk);
    force dut.u_lifecycle.wait_eval_valid_q = 1'b1;
    force dut.u_lifecycle.wait_eval_slot_q = 4'd1;
    force dut.u_lifecycle.wait_eval_command_id_q = stale_wait_command_id;
    force dut.event_admission_rsp.wait_eval_dependency_success_q = 1'b1;
    force dut.event_admission_rsp.wait_eval_dependency_failed_q = 1'b0;
    @(posedge clk);
    @(negedge clk);
    if ((dut.task_state_q[1] != NPU_TASK_WAIT_EVENT) ||
        (dut.u_lifecycle.task_status_q[1] != NPU_STATUS_SUCCESS) ||
        (dut.task_command_id_q[1] != reused_slot_command_id))
      $fatal(
        1,
        "stale wait result changed reused slot state/status/command ID"
      );
    release dut.u_lifecycle.wait_eval_valid_q;
    release dut.u_lifecycle.wait_eval_slot_q;
    release dut.u_lifecycle.wait_eval_command_id_q;
    release dut.event_admission_rsp.wait_eval_dependency_success_q;
    release dut.event_admission_rsp.wait_eval_dependency_failed_q;

    complete_matrix(12'h002, NPU_STATUS_SUCCESS);
    wait_for_event(2, NPU_EVENT_SUCCESS);
    wait_for_dma_dispatch(12'h004);
    complete_dma(12'h004, NPU_STATUS_SUCCESS);
    $display(
      "PASS: stale WAIT_EVENT result cannot modify a reused task slot"
    );

    /*
     * Queue four DMA tasks while the first task keeps the engine occupied.
     * Dispatch must follow the compact resident age.
     */
    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    wait_for_dma_dispatch(12'h001);
    submit_command(make_command(
      6'd5, 10'h002, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    submit_command(make_command(
      6'd5, 10'h003, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    submit_command(make_command(
      6'd5, 10'h004, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    if ((dut.task_age_rank_q[0] != 4'd0) ||
        (dut.task_age_rank_q[1] != 4'd1) ||
        (dut.task_age_rank_q[2] != 4'd2) ||
        (dut.task_age_rank_q[3] != 4'd3))
      $fatal(1, "resident age did not follow submission order");

    wait_for_dma_stage(12'h002);
    if (!dma_done_ready || (dma_dispatch_id_q != 12'h001))
      $fatal(1, "DMA command 2 was not staged while command 1 was active");
    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    check_dma_prefetch_gap(4'h1, 4'h2);
    wait_for_dma_stage(12'h003);
    complete_dma(12'h002, NPU_STATUS_SUCCESS);
    check_dma_prefetch_gap(4'h2, 4'h3);
    wait_for_dma_stage(12'h004);
    complete_dma(12'h003, NPU_STATUS_SUCCESS);
    check_dma_prefetch_gap(4'h3, 4'h4);
    complete_dma(12'h004, NPU_STATUS_SUCCESS);
    for (int unsigned command_id = 1;
         command_id <= 4; command_id++) begin
      wait_for_completion(
        command_id, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D,
        NPU_STATUS_SUCCESS
      );
      acknowledge_task(12'(command_id));
    end
    if (dut.task_table_count_q != 5'd0)
      $fatal(1, "task count did not return to zero after ordered queue");
    $display("PASS: compact resident age preserves oldest dispatch");

    /*
     * Release two different terminal slots through the direct ACK and
     * Control-ACK paths on the same edge that admission commits a new task.
     * The survivor must be the new rank-zero occupant and the resident count
     * must change by minus one overall.
     */
    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'hff
    ));
    wait_for_engine_pair();
    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    complete_matrix(12'h002, NPU_STATUS_SUCCESS);
    wait_for_completion(
      1, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D,
      NPU_STATUS_SUCCESS
    );
    wait_for_completion(
      2, NPU_ENGINE_MATRIX, NPU_OPCODE_GEMM,
      NPU_STATUS_SUCCESS
    );
    wait (!dut.task_notify_q[0] && !dut.task_notify_q[1]);
    // Exercise the real QUERY/ACK interface. A constant-tied control input
    // must not be replaced by forcing internal synthesized control registers.
    @(negedge clk);
    axi_test_arg0 = 64'd2;
    axi_test_arg1 = 64'd4;
    axi_test_rsp_ready = 1'b0;
    axi_test_valid = 1'b1;
    while (!axi_test_ready) @(negedge clk);
    @(posedge clk); @(negedge clk);
    axi_test_valid = 1'b0;
    while (!axi_test_rsp_valid) @(negedge clk);
    if (axi_test_rsp_data != 64'd0 || !dut.control_transaction_rsp.ctl_ack_release_q ||
        dut.ctl_ack_slot_q != 4'd1)
      $fatal(1,"real AXI ACK did not select completed task 2");


    @(negedge clk);
    cfe_cmd = make_command(
      6'd5, 10'h003, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    );
    cfe_cmd_valid = 1'b1;
    while (!cfe_cmd_ready) @(negedge clk);
    @(posedge clk);
    @(negedge clk);
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    if (!dut.dispatch_frontend_rsp.cmd_admit_valid_q ||
        (dut.cmd_admit_slot_q != 4'd2))
      $fatal(1, "replacement task was not staged in free slot 2");

    task_ack_command_id = 12'h001;
    task_ack_valid = 1'b1;
    axi_test_rsp_ready = 1'b1;
    #1;
    if (!task_ack_ready || !dut.dispatch_frontend_rsp.cmd_accept ||
        (dut.task_release_count != 2'd2))
      $fatal(1, "dual release and admission were not aligned");
    @(posedge clk);
    @(negedge clk);
    axi_test_arg0 = 64'd0;
    axi_test_arg1 = 64'd0;
    task_ack_valid = 1'b0;
    task_ack_command_id = 12'd0;
    if ((dut.task_state_q[0] != NPU_TASK_FREE) ||
        (dut.task_state_q[1] != NPU_TASK_FREE) ||
        (dut.task_command_id_q[2] != 12'h003) ||
        (dut.task_age_rank_q[2] != 4'd0) ||
        (dut.task_table_count_q != 5'd1) ||
        (task_occupancy != 16'd1))
      $fatal(1, "dual release plus admission corrupted rank/count");
    $display("PASS: two releases and one admission share one edge");

    /*
     * Keep one Matrix producer and one DMA waiter resident while slot 2 is
     * submitted, completed, and acknowledged repeatedly.  The waiter must
     * retain rank 1 and remain attached to Event 2.
     */
    apply_reset();
    submit_command(make_command(
      6'd12, 10'h001, NPU_DTYPE_INT8, matrix_payload(),
      8'hff, 8'hff, 8'h02
    ));
    wait_for_matrix_dispatch(12'h001);
    submit_command(make_command(
      6'd5, 10'h002, NPU_DTYPE_INT8, dma_payload(),
      8'h02, 8'hff, 8'hff
    ));
    if ((dut.task_state_q[1] != NPU_TASK_WAIT_EVENT) ||
        (dut.task_age_rank_q[1] != 4'd1))
      $fatal(1, "long-lived waiter was not admitted at rank 1");

    for (int unsigned reuse = 0; reuse < 32; reuse++) begin
      temporary_command_id = reuse[0] ? 12'h004 : 12'h003;
      submit_command(make_command(
        6'd5, temporary_command_id[9:0],
        NPU_DTYPE_INT8, dma_payload(),
        8'hff, 8'hff, 8'hff
      ));
      wait_for_dma_dispatch(temporary_command_id);
      complete_dma(temporary_command_id, NPU_STATUS_SUCCESS);
      acknowledge_task(temporary_command_id);
      if ((dut.task_state_q[1] != NPU_TASK_WAIT_EVENT) ||
          (dut.task_command_id_q[1] != 12'h002) ||
          (dut.task_age_rank_q[1] != 4'd1) ||
          (dut.task_state_q[2] != NPU_TASK_FREE) ||
          (dut.task_table_count_q != 5'd2))
        $fatal(1, "slot reuse changed resident waiter age/state");
    end
    complete_matrix(12'h001, NPU_STATUS_SUCCESS);
    wait_for_event(2, NPU_EVENT_SUCCESS);
    wait_for_dma_dispatch(12'h002);
    complete_dma(12'h002, NPU_STATUS_SUCCESS);
    $display(
      "PASS: WAIT_EVENT survives long slot reuse"
    );

    apply_reset();
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'h01
    ));
    wait_for_dma_dispatch(12'h001);
    complete_dma(12'h001, NPU_STATUS_SUCCESS);
    wait_for_event(1, NPU_EVENT_SUCCESS);
    wait_for_completion(
      1, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D, NPU_STATUS_SUCCESS
    );
    acknowledge_task(12'h001);
    submit_command(make_command(
      6'd5, 10'h002, NPU_DTYPE_INT8, dma_payload(),
      8'h01, 8'hff, 8'hff
    ));
    cycles = 0;
    while (!(dut.u_lifecycle.wait_eval_valid_q &&
             (dut.u_lifecycle.wait_eval_slot_q == 4'd0) &&
             dut.event_admission_rsp.wait_eval_dependency_success_q) &&
           (cycles < 32)) begin
      @(negedge clk);
      cycles++;
    end
    if (!dut.u_lifecycle.wait_eval_valid_q)
      $fatal(1, "wait result was not registered before abort");
    abort = 1'b1;
    @(posedge clk);
    @(negedge clk);
    if ((dut.task_state_q[0] != NPU_TASK_ERROR) ||
        (dut.u_lifecycle.task_status_q[0] != NPU_STATUS_ABORTED) ||
        dut.u_lifecycle.wait_eval_valid_q ||
        (dut.task_table_count_q != 5'd1) ||
        (task_occupancy != 16'd1))
      $fatal(1, "abort did not override a registered wait result");
    abort = 1'b0;
    repeat (2) @(posedge clk);
    if (dut.task_state_q[0] == NPU_TASK_READY)
      $fatal(1, "aborted waiter changed to READY");
    wait_for_completion(
      2, NPU_ENGINE_DMA, NPU_OPCODE_DMA_COPY_1D,
      NPU_STATUS_ABORTED
    );
    acknowledge_task(12'h002);
    if ((dut.task_table_count_q != 5'd0) ||
        (task_occupancy != 16'd0))
      $fatal(1, "ACK did not release the aborted terminal record");
    submit_command(make_command(
      6'd5, 10'h003, NPU_DTYPE_INT8, dma_payload(),
      8'hff, 8'hff, 8'hff
    ));
    wait_for_dma_dispatch(12'h003);
    if ((dut.task_table_count_q != 5'd1) ||
        (dut.task_age_rank_q[0] != 4'd0))
      $fatal(1, "new task did not reuse rank zero after abort ACK");
    complete_dma(12'h003, NPU_STATUS_SUCCESS);
    $display(
      "PASS: abort preserves occupancy until ACK and permits clean reuse"
    );

    $display(
      "PASS: scheduler EVENT_JOIN and masked GLOBAL_FENCE directed test %0b",
      matrix_done_protocol_error
    );
    $finish;
  end

  initial begin
    #200000;
    $fatal(1, "scheduler EVENT_JOIN/GLOBAL_FENCE test timeout");
  end

endmodule
