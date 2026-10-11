module tb_scheduler_ctl_smoke;
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;
  logic abort;

  logic cfe_cmd_valid;
  logic cfe_cmd_ready;
  logic [127:0] cfe_cmd;

  logic cmd_id_lookup_ready;
  logic cmd_id_lookup_rsp_valid;
  logic cmd_id_busy;

  logic dma_task_valid;
  logic [7:0] dma_task_opcode;
  logic [11:0] dma_task_command_id;
  logic [2047:0] dma_task_desc_flat;
  logic dma_done_valid;
  logic dma_done_ready;
  logic [11:0] dma_done_command_id;
  logic [7:0] dma_done_status;
  logic [47:0] dma_done_fault_addr;
  logic [63:0] dma_done_progress;
  logic dma_seen_q;
  logic [7:0] dma_accepted_opcode_q;
  logic [11:0] dma_accepted_command_id_q;
  logic [31:0] dma_accepted_user_tag_q;

  logic matrix_task_valid;
  logic [7:0] matrix_task_opcode;
  logic [11:0] matrix_task_command_id;
  logic [2047:0] matrix_task_desc_flat;
  logic matrix_done_valid;
  logic matrix_done_ready;
  logic [11:0] matrix_done_command_id;
  logic [7:0] matrix_done_status;
  logic [47:0] matrix_done_fault_addr;
  logic [63:0] matrix_done_progress;
  logic matrix_done_protocol_error;
  logic matrix_seen_q;
  logic [7:0] matrix_accepted_opcode_q;
  logic [11:0] matrix_accepted_command_id_q;
  logic [31:0] matrix_accepted_user_tag_q;

  logic vector_task_valid;
  logic [7:0] vector_task_opcode;
  logic [11:0] vector_task_command_id;
  logic [2047:0] vector_task_desc_flat;
  logic vector_done_ready;
  logic complex_task_valid;
  logic [7:0] complex_task_opcode;
  logic [11:0] complex_task_command_id;
  logic [2047:0] complex_task_desc_flat;
  logic complex_done_ready;

  logic completion_valid;
  logic [11:0] completion_command_id;
  logic [3:0] completion_engine;
  logic [7:0] completion_opcode;
  logic [7:0] completion_status;
  logic [47:0] completion_fault_addr;
  logic [63:0] completion_progress;
  logic completion_irq_success;
  logic completion_irq_error;
  int unsigned completion_count;

  logic ctl_valid;
  logic ctl_ready;
  logic [1:0] ctl_op;
  logic [63:0] ctl_arg0;
  logic [63:0] ctl_arg1;
  logic ctl_rsp_valid;
  logic ctl_rsp_ready;
  logic [63:0] ctl_rsp_data;
  logic ctl_cancel;
  logic event_query_valid;
  logic [11:0] event_query_ref;
  logic event_query_found;
  logic [2:0] event_query_state;
  logic [11:0] event_query_producer_command_id;
  logic task_query_found;
  logic [3:0] task_query_state;
  logic [7:0] task_query_status;
  logic [47:0] task_query_fault_addr;
  logic [63:0] task_query_progress;
  logic [31:0] task_query_user_tag;
  logic [11:0] task_query_signal_event;
  logic [31:0] task_query_error_info;
  logic [15:0] task_query_done_flags;
  logic task_ack_valid;
  logic [11:0] task_ack_command_id;
  logic task_ack_ready;
  logic scheduler_idle;
  logic scheduler_quiescent;
  logic [3:0] engine_quiescent;
  logic [15:0] task_occupancy;

  logic event_table_test_init_done;
  logic event_table_test_write_valid;
  logic [3:0] event_table_test_write_addr;
  logic [18:0] event_table_test_write_data;
  logic event_table_test_read0_valid;
  logic [3:0] event_table_test_read0_addr;
  logic event_table_test_read0_rsp_valid;
  logic [18:0] event_table_test_read0_data;
  logic event_table_test_read3_valid;
  logic [3:0] event_table_test_read3_addr;
  logic event_table_test_read3_rsp_valid;
  logic [18:0] event_table_test_read3_data;

  always #5 clk = ~clk;

  function automatic logic [127:0] make_command(
    input logic [5:0] command_opcode,
    input logic [9:0] command_id,
    input logic [1:0] dtype,
    input logic [79:0] payload,
    input logic [7:0] signal_event
  );
    logic [127:0] command;
    begin
      command = 128'd0;
      command[127:122] = command_opcode;
      command[121:112] = command_id;
      command[111:104] = 8'hff;
      command[103:96] = 8'hff;
      command[95:88] = signal_event;
      command[81:80] = dtype;
      command[79:0] = payload;
      return command;
    end
  endfunction

  /* verilator lint_off PINCONNECTEMPTY */
  npu_event_table_sync #(
    .EVENT_COUNT(16)
  ) u_event_table_test (
    .clk_i(clk),
    .reset_n(reset_n),
    .clear_i(1'b0),
    .init_done_o(event_table_test_init_done),
    .write_valid_i(event_table_test_write_valid),
    .write_addr_i(event_table_test_write_addr),
    .write_data_i(event_table_test_write_data),
    .read0_valid_i(event_table_test_read0_valid),
    .read0_addr_i(event_table_test_read0_addr),
    .read0_valid_o(event_table_test_read0_rsp_valid),
    .read0_data_o(event_table_test_read0_data),
    .read1_valid_i(1'b0),
    .read1_addr_i(4'd0),
    .read1_valid_o(),
    .read1_data_o(),
    .read2_valid_i(1'b0),
    .read2_addr_i(4'd0),
    .read2_valid_o(),
    .read2_data_o(),
    .read3_valid_i(event_table_test_read3_valid),
    .read3_addr_i(event_table_test_read3_addr),
    .read3_valid_o(event_table_test_read3_rsp_valid),
    .read3_data_o(event_table_test_read3_data),
    .read4_valid_i(1'b0),
    .read4_addr_i(4'd0),
    .read4_valid_o(),
    .read4_data_o()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  npu_task_scheduler #(
    .TASK_SLOTS(16),
    .EVENT_COUNT(255)
  ) u_scheduler (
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
    .cmd_id_lookup_ready_o(cmd_id_lookup_ready),
    .cmd_id_lookup_id_i(10'd0),
    .cmd_id_lookup_rsp_valid_o(cmd_id_lookup_rsp_valid),
    .cmd_id_busy_o(cmd_id_busy),

    .dma_task_valid_o(dma_task_valid),
    .dma_task_ready_i(1'b1),
    .dma_task_opcode_o(dma_task_opcode),
    .dma_task_command_id_o(dma_task_command_id),
    .dma_task_desc_flat_o(dma_task_desc_flat),
    .dma_done_valid_i(dma_done_valid),
    .dma_done_ready_o(dma_done_ready),
    .dma_done_command_id_i(dma_done_command_id),
    .dma_done_status_i(dma_done_status),
    .dma_done_fault_addr_i(dma_done_fault_addr),
    .dma_done_progress_i(dma_done_progress),

    .matrix_task_valid_o(matrix_task_valid),
    .matrix_task_ready_i(1'b1),
    .matrix_task_opcode_o(matrix_task_opcode),
    .matrix_task_command_id_o(matrix_task_command_id),
    .matrix_task_desc_flat_o(matrix_task_desc_flat),
    .matrix_done_valid_i(matrix_done_valid),
    .matrix_done_ready_o(matrix_done_ready),
    .matrix_done_command_id_i(matrix_done_command_id),
    .matrix_done_status_i(matrix_done_status),
    .matrix_done_fault_addr_i(matrix_done_fault_addr),
    .matrix_done_progress_i(matrix_done_progress),

    .vector_task_valid_o(vector_task_valid),
    .vector_task_ready_i(1'b1),
    .vector_task_opcode_o(vector_task_opcode),
    .vector_task_command_id_o(vector_task_command_id),
    .vector_task_desc_flat_o(vector_task_desc_flat),
    .vector_done_valid_i(1'b0),
    .vector_done_ready_o(vector_done_ready),
    .vector_done_command_id_i(12'd0),
    .vector_done_status_i(NPU_STATUS_SUCCESS),
    .vector_done_fault_addr_i(48'd0),
    .vector_done_progress_i(64'd0),

    .complex_task_valid_o(complex_task_valid),
    .complex_task_ready_i(1'b1),
    .complex_task_opcode_o(complex_task_opcode),
    .complex_task_command_id_o(complex_task_command_id),
    .complex_task_desc_flat_o(complex_task_desc_flat),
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
    .completion_fault_addr_o(completion_fault_addr),
    .completion_progress_o(completion_progress),
    .completion_irq_success_o(completion_irq_success),
    .completion_irq_error_o(completion_irq_error),

    .axi_ctl_valid_i(ctl_valid),
    .axi_ctl_ready_o(ctl_ready),
    .axi_ctl_op_i(ctl_op),
    .axi_ctl_arg0_i(ctl_arg0),
    .axi_ctl_arg1_i(ctl_arg1),
    .axi_ctl_cancel_i(ctl_cancel),
    .axi_ctl_rsp_valid_o(ctl_rsp_valid),
    .axi_ctl_rsp_ready_i(ctl_rsp_ready),
    .axi_ctl_rsp_data_o(ctl_rsp_data),

    .event_query_valid_i(event_query_valid),
    .event_query_ref_i(event_query_ref),
    .event_query_found_o(event_query_found),
    .event_query_state_o(event_query_state),
    .event_query_producer_command_id_o(
      event_query_producer_command_id
    ),

    .task_query_valid_i(1'b0),
    .task_query_command_id_i(12'd0),
    .task_query_found_o(task_query_found),
    .task_query_state_o(task_query_state),
    .task_query_status_o(task_query_status),
    .task_query_fault_addr_o(task_query_fault_addr),
    .task_query_progress_o(task_query_progress),
    .task_query_user_tag_o(task_query_user_tag),
    .task_query_signal_event_o(task_query_signal_event),
    .task_query_error_info_o(task_query_error_info),
    .task_query_done_flags_o(task_query_done_flags),

    .task_ack_valid_i(task_ack_valid),
    .task_ack_command_id_i(task_ack_command_id),
    .task_ack_ready_o(task_ack_ready),

    .matrix_done_protocol_error_o(matrix_done_protocol_error),
    .scheduler_idle_o(scheduler_idle),
    .scheduler_quiescent_o(scheduler_quiescent),
    .engine_quiescent_o(engine_quiescent),
    .task_occupancy_o(task_occupancy)
  );

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      completion_count <= 0;
    end else if (completion_valid) begin
      completion_count <= completion_count + 1;
      if ((completion_fault_addr != 48'd0)
          || completion_irq_success || completion_irq_error) begin
        $fatal(1, "completion sideband data is incorrect");
      end
      unique case (completion_command_id)
        12'h001: begin
          if ((completion_engine != NPU_ENGINE_DMA)
              || (completion_opcode != NPU_OPCODE_DMA_COPY_1D)
              || (completion_status != NPU_STATUS_SUCCESS)) begin
            $fatal(1, "DMA completion metadata is incorrect");
          end
        end
        12'h002: begin
          if ((completion_engine != NPU_ENGINE_MATRIX)
              || (completion_opcode != NPU_OPCODE_GEMM)
              || (completion_status != NPU_STATUS_SUCCESS)) begin
            $fatal(1, "Matrix completion metadata is incorrect");
          end
        end
        12'h003: begin
          if ((completion_engine != NPU_ENGINE_CONTROL)
              || (completion_opcode != NPU_OPCODE_EVENT_REARM)
              || (completion_status != NPU_STATUS_SUCCESS)) begin
            $fatal(1, "EVENT_REARM completion metadata is incorrect");
          end
        end
        12'h004: begin
          if ((completion_engine != NPU_ENGINE_CONTROL)
              || (completion_opcode != NPU_OPCODE_EVENT_SIGNAL)
              || (completion_status != NPU_STATUS_SUCCESS)) begin
            $fatal(1, "EVENT_SIGNAL completion metadata is incorrect");
          end
        end
        12'h005: begin
          if ((completion_engine != NPU_ENGINE_DMA)
              || (completion_opcode != NPU_OPCODE_DMA_COPY_1D)
              || (completion_status != NPU_STATUS_BAD_DESC)) begin
            $fatal(1, "failed DMA completion metadata is incorrect");
          end
        end
        12'h006: begin
          if ((completion_engine != NPU_ENGINE_MATRIX)
              || (completion_opcode != NPU_OPCODE_GEMM)
              || (completion_status != NPU_STATUS_ADDR_FAULT)) begin
            $fatal(1, "failed Matrix completion metadata is incorrect");
          end
        end
        12'h008: begin
          if ((completion_engine != NPU_ENGINE_DMA)
              || (completion_opcode != NPU_OPCODE_DMA_COPY_1D)
              || (completion_status != NPU_STATUS_ABORTED)) begin
            $fatal(1, "aborted DMA completion metadata is incorrect");
          end
        end
        default: $fatal(1, "unexpected completion command ID");
      endcase
      if ((completion_command_id == 12'h001)
          && (completion_progress != 64'h123)) begin
        $fatal(1, "DMA progress was not retained");
      end
      if ((completion_command_id == 12'h002)
          && (completion_progress != 64'h456)) begin
        $fatal(1, "Matrix progress was not retained");
      end
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      dma_seen_q                    <= 1'b0;
      dma_accepted_opcode_q         <= 8'd0;
      dma_accepted_command_id_q     <= 12'd0;
      dma_accepted_user_tag_q       <= 32'd0;
      matrix_seen_q                 <= 1'b0;
      matrix_accepted_opcode_q      <= 8'd0;
      matrix_accepted_command_id_q  <= 12'd0;
      matrix_accepted_user_tag_q    <= 32'd0;
    end else begin
      if (dma_task_valid) begin
        if ((dma_task_desc_flat[64 +: 64] != 64'h100)
            || (dma_task_desc_flat[256 +: 64] != 64'h200)
            || (dma_task_desc_flat[16'h48 * 8 +: 32] != 32'd4)) begin
          $fatal(1, "DMA dispatch changed descriptor data");
        end
        dma_seen_q                <= 1'b1;
        dma_accepted_opcode_q     <= dma_task_opcode;
        dma_accepted_command_id_q <= dma_task_command_id;
        dma_accepted_user_tag_q   <= dma_task_desc_flat[511:480];
      end
      if (matrix_task_valid) begin
        if ((matrix_task_desc_flat[64 +: 64] != 64'h100)
            || (matrix_task_desc_flat[128 +: 64] != 64'h200)
            || (matrix_task_desc_flat[256 +: 64] != 64'h300)
            || (matrix_task_desc_flat[16'h40 * 8 +: 32] != 32'd1)
            || (matrix_task_desc_flat[16'h44 * 8 +: 32] != 32'd1)
            || (matrix_task_desc_flat[16'h48 * 8 +: 32] != 32'd1)) begin
          $fatal(1, "Matrix dispatch changed descriptor data");
        end
        matrix_seen_q                <= 1'b1;
        matrix_accepted_opcode_q     <= matrix_task_opcode;
        matrix_accepted_command_id_q <= matrix_task_command_id;
        matrix_accepted_user_tag_q   <= matrix_task_desc_flat[511:480];
      end
    end
  end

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
    end
  endtask

  task automatic start_ctl(
    input logic [1:0] operation,
    input logic [63:0] argument0,
    input logic [63:0] argument1
  );
    begin
      @(negedge clk);
      ctl_op    = operation;
      ctl_arg0  = argument0;
      ctl_arg1  = argument1;
      ctl_valid = 1'b1;
      while (!ctl_ready) @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      ctl_valid = 1'b0;
      ctl_op    = 2'd0;
      ctl_arg0  = 64'd0;
      ctl_arg1  = 64'd0;
    end
  endtask

  task automatic receive_ctl(output logic [63:0] response);
    begin
      wait (ctl_rsp_valid);
      response = ctl_rsp_data;
      @(posedge clk);
      @(negedge clk);
    end
  endtask

  task automatic ctl_request(
    input logic [1:0] operation,
    input logic [63:0] argument0,
    input logic [63:0] argument1,
    output logic [63:0] response
  );
    begin
      start_ctl(operation, argument0, argument1);
      receive_ctl(response);
    end
  endtask

  task automatic complete_dma(
    input logic [7:0] status,
    input logic [63:0] progress
  );
    begin
      @(negedge clk);
      dma_done_command_id = dma_accepted_command_id_q;
      dma_done_status     = status;
      dma_done_fault_addr = 48'd0;
      dma_done_progress   = progress;
      dma_done_valid      = 1'b1;
      while (!dma_done_ready) @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      dma_done_valid = 1'b0;
    end
  endtask

  task automatic complete_matrix(
    input logic [7:0] status,
    input logic [63:0] progress
  );
    begin
      @(negedge clk);
      matrix_done_command_id = matrix_accepted_command_id_q;
      matrix_done_status     = status;
      matrix_done_fault_addr = 48'd0;
      matrix_done_progress   = progress;
      matrix_done_valid      = 1'b1;
      while (!matrix_done_ready) @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      matrix_done_valid = 1'b0;
    end
  endtask

  initial begin
    logic [63:0] response;
    logic [63:0] held_response;
    logic [79:0] payload;
    logic [3:0] fence_ack_slot;

    clk                    = 1'b0;
    reset_n                = 1'b0;
    abort                  = 1'b0;
    cfe_cmd_valid          = 1'b0;
    cfe_cmd                = 128'd0;
    dma_done_valid         = 1'b0;
    dma_done_command_id    = 12'd0;
    dma_done_status        = NPU_STATUS_SUCCESS;
    dma_done_fault_addr    = 48'd0;
    dma_done_progress      = 64'd0;
    matrix_done_valid      = 1'b0;
    matrix_done_command_id = 12'd0;
    matrix_done_status     = NPU_STATUS_SUCCESS;
    matrix_done_fault_addr = 48'd0;
    matrix_done_progress   = 64'd0;
    ctl_valid              = 1'b0;
    ctl_op                 = 2'd0;
    ctl_arg0               = 64'd0;
    ctl_arg1               = 64'd0;
    ctl_cancel             = 1'b0;
    ctl_rsp_ready          = 1'b1;
    event_query_valid      = 1'b0;
    event_query_ref        = 12'd0;
    task_ack_valid         = 1'b0;
    task_ack_command_id    = 12'd0;
    event_table_test_write_valid = 1'b0;
    event_table_test_write_addr = 4'd0;
    event_table_test_write_data = 19'd0;
    event_table_test_read0_valid = 1'b0;
    event_table_test_read0_addr = 4'd0;
    event_table_test_read3_valid = 1'b0;
    event_table_test_read3_addr = 4'd0;

    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    /*
     * Hold requests at the scheduler inputs while the Event memories are
     * being cleared.  Neither request interface may accept work early.
     */
    @(negedge clk);
    cfe_cmd = make_command(
      6'd1, 10'h3f0, NPU_DTYPE_INT8, 80'd0, 8'h7e);
    cfe_cmd_valid = 1'b1;
    ctl_op = NPU_CTL_WAIT;
    ctl_arg0 = 64'h07e;
    ctl_arg1 = 64'd1;
    ctl_valid = 1'b1;
    event_query_ref = 12'h07e;
    event_query_valid = 1'b1;
    while (!u_scheduler.event_table_init_done) begin
      @(negedge clk);
      if (!u_scheduler.event_table_init_done
          && (cfe_cmd_ready || ctl_ready || event_query_found
              || u_scheduler.dispatch_frontend_rsp.cmd_admit_valid_q
              || u_scheduler.control_transaction_rsp.ctl_active_q)) begin
        $fatal(1, "request was accepted during Event initialization");
      end
    end
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    ctl_valid = 1'b0;
    ctl_op = 2'd0;
    ctl_arg0 = 64'd0;
    ctl_arg1 = 64'd0;
    event_query_valid = 1'b0;
    event_query_ref = 12'd0;
    @(negedge clk);
    if (!cfe_cmd_ready || !ctl_ready) begin
      $fatal(1, "request interfaces did not open after Event initialization");
    end

    if (!event_table_test_init_done)
      $fatal(1, "standalone Event table did not finish initialization");

    /*
     * A query request may share the command-capture edge that starts an
     * Event reservation.  The reservation is selected in the query response
     * cycle, so the decoded forwarding shortcut must expose PENDING and the
     * new producer without adding a response cycle.
     */
    @(negedge clk);
    cfe_cmd = make_command(
      6'd1, 10'h3e0, NPU_DTYPE_INT8, 80'd0, 8'h09);
    cfe_cmd_valid = 1'b1;
    event_query_ref = 12'h009;
    event_query_valid = 1'b1;
    #1;
    if (!cfe_cmd_ready)
      $fatal(1, "Event-query forwarding test command was not ready");
    @(posedge clk);
    @(negedge clk);
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    event_query_valid = 1'b0;
    #1;
    if (!event_query_found ||
        (event_query_state != NPU_EVENT_PENDING) ||
        (event_query_producer_command_id != 12'h3e0)) begin
      $fatal(1, "response-cycle command reservation was not decoded");
    end
    event_query_ref = 12'd0;

    /* Restore the original test's empty scheduler and completion count. */
    reset_n = 1'b0;
    repeat (2) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;
    wait (u_scheduler.event_table_init_done && event_table_test_init_done);
    @(negedge clk);

    /*
     * A write accepted with a read request must replace the old block-RAM
     * value in that request's registered response.
     */
    event_table_test_write_valid = 1'b1;
    event_table_test_write_addr = 4'h3;
    event_table_test_write_data = {
      12'h155, 4'ha, NPU_EVENT_SUCCESS
    };
    event_table_test_read0_valid = 1'b1;
    event_table_test_read0_addr = 4'h3;
    @(posedge clk);
    @(negedge clk);
    event_table_test_write_valid = 1'b0;
    event_table_test_read0_valid = 1'b0;
    #1;
    if (!event_table_test_read0_rsp_valid ||
        (event_table_test_read0_data !=
         {12'h155, 4'ha, NPU_EVENT_SUCCESS})) begin
      $fatal(1, "request-cycle Event write was not forwarded");
    end

    /*
     * A write may also arrive after the read request, during the registered
     * response cycle.  The response-cycle forwarding path has higher
     * priority than the request-cycle register and block-RAM output.
     */
    @(negedge clk);
    event_table_test_read3_valid = 1'b1;
    event_table_test_read3_addr = 4'h4;
    @(posedge clk);
    @(negedge clk);
    event_table_test_read3_valid = 1'b0;
    event_table_test_write_valid = 1'b1;
    event_table_test_write_addr = 4'h4;
    event_table_test_write_data = {
      12'h2aa, 4'h5, NPU_EVENT_PENDING
    };
    #1;
    if (!event_table_test_read3_rsp_valid ||
        (event_table_test_read3_data !=
         {12'h2aa, 4'h5, NPU_EVENT_PENDING})) begin
      $fatal(1, "response-cycle Event write was not forwarded");
    end
    @(posedge clk);
    @(negedge clk);
    event_table_test_write_valid = 1'b0;
    event_table_test_write_addr = 4'd0;
    event_table_test_write_data = 19'd0;

    /*
     * A software FENCE may be presented on the same cycle that CFE hands a
     * command to the scheduler.  The FENCE must wait through the registered
     * admission stage so its task snapshot includes that command.
     */
    payload = {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
    cfe_cmd = make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, payload, 8'hff);
    cfe_cmd_valid = 1'b1;
    ctl_op = NPU_CTL_FENCE;
    ctl_arg0 = 64'h1;
    ctl_arg1 = 64'd100;
    ctl_valid = 1'b1;
    #1;
    if (!cfe_cmd_ready || ctl_ready) begin
      $fatal(1, "same-cycle FENCE did not wait for command capture");
    end
    @(posedge clk);
    @(negedge clk);
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    if (ctl_ready) begin
      $fatal(1, "FENCE bypassed the command admission register");
    end
    @(posedge clk);
    @(negedge clk);
    if (!ctl_ready) begin
      $fatal(1, "FENCE stayed blocked after task-table admission");
    end
    @(posedge clk);
    @(negedge clk);
    ctl_valid = 1'b0;
    ctl_op = 2'd0;
    ctl_arg0 = 64'd0;
    ctl_arg1 = 64'd0;

    wait (dma_seen_q && dma_done_ready);
    complete_dma(NPU_STATUS_SUCCESS, 64'h123);
    receive_ctl(response);
    if (response[7:0] != NPU_STATUS_SUCCESS) begin
      $fatal(1, "same-cycle FENCE missed the captured command");
    end

    reset_n = 1'b0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    wait (u_scheduler.event_table_init_done);
    @(negedge clk);

    /*
     * Present command admission and a WAIT for that command's Event on the
     * same cycle.  Both requests are accepted; the Event-memory response must
     * see the reservation written on its response cycle.
     */
    payload = {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
    cfe_cmd = make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, payload, 8'h7d);
    cfe_cmd_valid = 1'b1;
    ctl_op = NPU_CTL_WAIT;
    ctl_arg0 = 64'h07d;
    ctl_arg1 = 64'd100;
    ctl_valid = 1'b1;
    #1;
    if (!cfe_cmd_ready || !ctl_ready) begin
      $fatal(1, "simultaneous command and control requests were not ready");
    end
    @(posedge clk);
    @(negedge clk);
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    ctl_valid = 1'b0;
    ctl_op = 2'd0;
    ctl_arg0 = 64'd0;
    ctl_arg1 = 64'd0;

    wait (dma_seen_q && dma_done_ready);
    complete_dma(NPU_STATUS_SUCCESS, 64'h123);
    receive_ctl(response);
    if ((response[2:0] != NPU_EVENT_SUCCESS)
        || (response[19:8] != 12'h001)) begin
      $fatal(1, "simultaneous command and WAIT lost Event reservation");
    end

    /*
     * Restore the original test's initial conditions.  Reset also repeats
     * the Event-memory initialization sequence after the arbitration check.
     */
    reset_n = 1'b0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    wait (u_scheduler.event_table_init_done);
    @(negedge clk);
    if (!cfe_cmd_ready || !ctl_ready) begin
      $fatal(1, "interfaces did not reopen after arbitration test reset");
    end

    payload = {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
    submit_command(make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, payload, 8'h00));
    payload = {
      14'h004, 14'h008, 14'h00c, 12'd0,
      6'd0, 6'd0, 6'd0,
      1'b0, NPU_DTYPE_INT32, 5'd0
    };
    submit_command(make_command(
      6'd12, 10'h002, NPU_DTYPE_INT8, payload, 8'hff));

    wait (dma_seen_q && matrix_seen_q
          && dma_done_ready && matrix_done_ready);
    if ((dma_accepted_opcode_q != NPU_OPCODE_DMA_COPY_1D)
        || (matrix_accepted_opcode_q != NPU_OPCODE_GEMM)
        || (dma_accepted_user_tag_q != 32'h0000_0001)
        || (matrix_accepted_user_tag_q != 32'h0000_0002)) begin
      $fatal(1, "engine dispatch data mismatch");
    end

    ctl_request(NPU_CTL_WAIT, 64'h000, 64'd3, response);
    if (response[7:0] != NPU_STATUS_TIMEOUT) begin
      $fatal(1, "WAIT did not time out a pending event");
    end

    start_ctl(NPU_CTL_FENCE, 64'h1, 64'd100);
    complete_dma(NPU_STATUS_SUCCESS, 64'h123);
    receive_ctl(response);
    if (response[7:0] != NPU_STATUS_SUCCESS) begin
      $fatal(1, "DMA-only FENCE did not complete successfully");
    end
    if (!matrix_done_ready) begin
      $fatal(1, "DMA-only FENCE waited for the Matrix engine");
    end

    start_ctl(NPU_CTL_FENCE, 64'h2, 64'd100);
    complete_matrix(NPU_STATUS_SUCCESS, 64'h456);
    receive_ctl(response);
    if (response[7:0] != NPU_STATUS_SUCCESS) begin
      $fatal(1, "Matrix-only FENCE did not complete successfully");
    end

    wait (completion_count == 2);
    repeat (2) @(posedge clk);

    ctl_request(NPU_CTL_WAIT, 64'h000, 64'd10, response);
    if ((response[2:0] != NPU_EVENT_SUCCESS)
        || (response[19:8] != 12'h001)) begin
      $fatal(1, "WAIT result did not identify the event producer");
    end

    ctl_request(NPU_CTL_QUERY, 64'h001, 64'd3, response);
    if (response != 64'h123) begin
      $fatal(1, "QUERY progress did not return the engine count");
    end

    ctl_request(NPU_CTL_QUERY, 64'h001, 64'd0, response);
    if ((response[23:12] != 12'h001)
        || (response[11:4] != NPU_STATUS_SUCCESS)
        || (response[3:0] != 4'd3)) begin
      $fatal(1, "QUERY status result is malformed");
    end

    ctl_request(NPU_CTL_QUERY, 64'h001, 64'd4, response);
    if (response != 64'd0) begin
      $fatal(1, "QUERY ACK did not release a terminal task");
    end

    ctl_request(NPU_CTL_QUERY, 64'h001, 64'd0, response);
    if ((response[11:4] != NPU_STATUS_NOT_FOUND)
        || (response[3:0] != 4'd0)) begin
      $fatal(1, "released task was still visible");
    end

    ctl_request(NPU_CTL_QUERY, 64'h002, 64'd7, response);
    if (response[7:0] != NPU_STATUS_BAD_DESC) begin
      $fatal(1, "reserved QUERY selector was not rejected");
    end

    ctl_request(NPU_CTL_QUERY, 64'h401, 64'd0, response);
    if (response[7:0] != NPU_STATUS_BAD_DESC) begin
      $fatal(1, "QUERY accepted nonzero command-ID reserved bits");
    end

    submit_command(make_command(
      6'd2, 10'h003, NPU_DTYPE_INT8, 80'd0, 8'h00));
`ifndef SYNTHESIS
    wait ((completion_count == 3)
          && (u_scheduler.event_state_q[0] == NPU_EVENT_FREE)
          && (u_scheduler.event_generation_q[0] == 4'd1));
`else
    wait (completion_count == 3);
`endif

    submit_command(make_command(
      6'd1, 10'h004, NPU_DTYPE_INT8, 80'd0, 8'h00));
`ifndef SYNTHESIS
    wait ((completion_count == 4)
          && (u_scheduler.event_state_q[0] == NPU_EVENT_SUCCESS)
          && (u_scheduler.event_generation_q[0] == 4'd1));
`else
    wait (completion_count == 4);
`endif

    @(negedge clk);
    event_query_ref = 12'h100;
    event_query_valid = 1'b1;
    @(posedge clk);
    @(negedge clk);
    event_query_valid = 1'b0;
    #1;
    if (!event_query_found
        || (event_query_state != NPU_EVENT_SUCCESS)
        || (event_query_producer_command_id != 12'h004)) begin
      $fatal(1, "Event query did not return the signaled entry");
    end
    event_query_ref = 12'd0;

    ctl_request(NPU_CTL_WAIT, 64'h000, 64'd10, response);
    if ((response[2:0] != NPU_EVENT_SUCCESS)
        || (response[19:8] != 12'h004)) begin
      $fatal(1, "WAIT did not resolve the current event generation");
    end

    payload = {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
    submit_command(make_command(
      6'd5, 10'h005, NPU_DTYPE_INT8, payload, 8'hff));
    payload = {
      14'h004, 14'h008, 14'h00c, 12'd0,
      6'd0, 6'd0, 6'd0,
      1'b0, NPU_DTYPE_INT32, 5'd0
    };
    submit_command(make_command(
      6'd12, 10'h006, NPU_DTYPE_INT8, payload, 8'hff));
    wait ((dma_accepted_command_id_q == 12'h005)
          && (matrix_accepted_command_id_q == 12'h006)
          && dma_done_ready && matrix_done_ready);

    start_ctl(NPU_CTL_FENCE, 64'h3, 64'd300);
    complete_matrix(NPU_STATUS_ADDR_FAULT, 64'h600);
    complete_dma(NPU_STATUS_BAD_DESC, 64'h500);
    receive_ctl(response);
    if (response[7:0] != NPU_STATUS_BAD_DESC) begin
      $fatal(1, "FENCE did not report the older failed task");
    end

    wait (completion_count == 6);
    repeat (2) @(posedge clk);

    /*
     * A captured terminal task cannot be acknowledged until its scan result
     * has been retained.  This prevents slot reuse from hiding that result.
     */
    ctl_rsp_ready = 1'b0;
    start_ctl(NPU_CTL_FENCE, 64'h1, 64'd100);
    @(negedge clk);
    task_ack_command_id = 12'h005;
    task_ack_valid      = 1'b1;
    #1;
    if (task_ack_ready) begin
      $fatal(1, "ACK was accepted before the FENCE retained the result");
    end
    while (!task_ack_ready) @(negedge clk);
    @(posedge clk);
    @(negedge clk);
    task_ack_valid      = 1'b0;
    task_ack_command_id = 12'd0;
    wait (ctl_rsp_valid);
    response = ctl_rsp_data;
    if (response[7:0] != NPU_STATUS_BAD_DESC) begin
      $fatal(1, "FENCE lost a task released after its scan");
    end
    ctl_rsp_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);

    /*
     * Accept a FENCE and a direct ACK together.  The FENCE must retain the
     * terminal result captured before the ACK releases and reuses the slot.
     */
    @(negedge clk);
    ctl_op              = NPU_CTL_FENCE;
    ctl_arg0            = 64'h2;
    ctl_arg1            = 64'd100;
    ctl_valid           = 1'b1;
    task_ack_command_id = 12'h006;
    task_ack_valid      = 1'b1;
    #1;
    if (!ctl_ready || !task_ack_ready) begin
      $fatal(1, "FENCE and ACK were not ready before the shared edge");
    end
    fence_ack_slot = u_scheduler.ack_select;
    @(posedge clk);
    @(negedge clk);
    if ((u_scheduler.task_state_q[fence_ack_slot] != NPU_TASK_FREE) ||
        !u_scheduler.ctl_fence_target_q[fence_ack_slot] ||
        !u_scheduler.event_admission_rsp.free_found ||
        (u_scheduler.free_slot == fence_ack_slot)) begin
      $fatal(
        1,
        "FENCE did not protect the released slot while other slots remained free"
      );
    end
    ctl_valid           = 1'b0;
    ctl_op              = 2'd0;
    ctl_arg0            = 64'd0;
    ctl_arg1            = 64'd0;
    task_ack_valid      = 1'b0;
    task_ack_command_id = 12'd0;
    receive_ctl(response);
    if (response[7:0] != NPU_STATUS_ADDR_FAULT) begin
      $fatal(1, "FENCE lost a terminal task released at acceptance");
    end
    if (u_scheduler.ctl_fence_target_q != '0)
      $fatal(1, "completed FENCE kept its released slot protected");

    /*
     * A pending QUERY response owns the control response registers until
     * software accepts it.  A new FENCE request must remain backpressured.
     */
    ctl_rsp_ready = 1'b0;
    start_ctl(NPU_CTL_QUERY, 64'h002, 64'd0);
    wait (ctl_rsp_valid);
    held_response = ctl_rsp_data;
    @(negedge clk);
    ctl_op    = NPU_CTL_FENCE;
    ctl_arg0  = 64'h3;
    ctl_arg1  = 64'd100;
    ctl_valid = 1'b1;
    repeat (4) begin
      @(negedge clk);
      if (ctl_ready || !ctl_rsp_valid
          || (ctl_rsp_data != held_response)
          || u_scheduler.control_transaction_rsp.ctl_active_q) begin
        $fatal(1, "stalled QUERY response was overwritten");
      end
    end
    ctl_valid     = 1'b0;
    ctl_op        = 2'd0;
    ctl_arg0      = 64'd0;
    ctl_arg1      = 64'd0;
    ctl_rsp_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    if (ctl_rsp_valid) begin
      $fatal(1, "QUERY response did not complete after backpressure");
    end

    payload = {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
    submit_command(make_command(
      6'd5, 10'h007, NPU_DTYPE_INT8, payload, 8'hff));
    wait ((dma_accepted_command_id_q == 12'h007) && dma_done_ready);
    start_ctl(NPU_CTL_FENCE, 64'h1, 64'd100);
    wait (u_scheduler.control_transaction_rsp.ctl_active_q);
    repeat (3) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b0;
    #1;
    if (u_scheduler.control_transaction_rsp.ctl_active_q || ctl_rsp_valid
        || (u_scheduler.ctl_fence_target_q != '0)
        || (u_scheduler.ctl_fence_scan_slot_q != '0)) begin
      $fatal(1, "reset did not clear the FENCE scan state");
    end
    repeat (2) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;
    wait (u_scheduler.event_table_init_done);
    @(negedge clk);
    event_query_ref = 12'h000;
    event_query_valid = 1'b1;
    @(posedge clk);
    @(negedge clk);
    event_query_valid = 1'b0;
    #1;
    if (event_query_found || (event_query_state != NPU_EVENT_FREE)) begin
      $fatal(1, "reset initialization did not clear an old Event entry");
    end
    event_query_ref = 12'd0;

    @(negedge clk);
    cfe_cmd = make_command(
      6'd5, 10'h055, NPU_DTYPE_INT8, payload, 8'hff);
    cfe_cmd_valid = 1'b1;
    while (!cfe_cmd_ready) @(negedge clk);
    @(posedge clk);
    @(negedge clk);
    if (!u_scheduler.dispatch_frontend_rsp.cmd_admit_valid_q) begin
      $fatal(1, "command was not captured by the admission stage");
    end
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    abort = 1'b1;
    if (cfe_cmd_ready) begin
      $fatal(1, "command ready remained asserted during abort");
    end
    @(posedge clk);
    @(negedge clk);
    if (u_scheduler.dispatch_frontend_rsp.cmd_admit_valid_q || (task_occupancy != 16'd0)
        || !scheduler_idle) begin
      $fatal(1, "abort did not discard a pending admitted command");
    end
    abort = 1'b0;

    submit_command(make_command(
      6'd5, 10'h008, NPU_DTYPE_INT8, payload, 8'hff));
    wait ((dma_accepted_command_id_q == 12'h008) && dma_done_ready);
    ctl_request(NPU_CTL_FENCE, 64'h1, 64'd0, response);
    if (response[7:0] != NPU_STATUS_TIMEOUT) begin
      $fatal(1, "zero-cycle FENCE did not time out a live task");
    end
    start_ctl(NPU_CTL_FENCE, 64'h1, 64'd100);
    wait (u_scheduler.control_transaction_rsp.ctl_active_q);
    @(negedge clk);
    ctl_cancel = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ctl_cancel = 1'b0;
    repeat (2) @(posedge clk);
    if (u_scheduler.control_transaction_rsp.ctl_active_q || ctl_rsp_valid
        || (u_scheduler.ctl_fence_target_q != '0)) begin
      $fatal(1, "FENCE cancel did not clear the active scan");
    end

    start_ctl(NPU_CTL_FENCE, 64'h1, 64'd100);
    wait (u_scheduler.control_transaction_rsp.ctl_active_q);
    @(negedge clk);
    abort = 1'b1;
    @(posedge clk);
    @(negedge clk);
    abort = 1'b0;
    if (u_scheduler.control_transaction_rsp.ctl_active_q || ctl_rsp_valid) begin
      $fatal(1, "abort did not cancel the active FENCE request");
    end
    ctl_request(NPU_CTL_FENCE, 64'h1, 64'd100, response);
    if (response[7:0] != NPU_STATUS_ABORTED) begin
      $fatal(1, "new FENCE did not report the aborted task");
    end
    @(negedge clk);
    abort = 1'b1;
    complete_dma(NPU_STATUS_SUCCESS, 64'h999);
    repeat (2) @(posedge clk);
    if (!scheduler_quiescent || scheduler_idle ||
        (task_occupancy == 16'd0)) begin
      $fatal(1, "aborted terminal record blocked scheduler quiescence");
    end
    abort = 1'b0;

    $display(
      "PASS: scheduler WAIT, registered FENCE scan, QUERY and ACK signature=%0b",
      ^{
        cmd_id_lookup_ready, cmd_id_lookup_rsp_valid, cmd_id_busy,
        dma_task_desc_flat, matrix_task_desc_flat,
        vector_task_valid, vector_task_opcode, vector_task_command_id,
        vector_task_desc_flat, vector_done_ready,
        complex_task_valid, complex_task_opcode, complex_task_command_id,
        complex_task_desc_flat, complex_done_ready,
        event_query_found, event_query_state,
        event_query_producer_command_id,
        task_query_found, task_query_state, task_query_status,
        task_query_fault_addr, task_query_progress, task_query_user_tag,
        task_query_signal_event, task_query_error_info,
        task_query_done_flags, task_ack_ready,
        matrix_done_protocol_error,
        scheduler_idle, scheduler_quiescent, engine_quiescent,
        task_occupancy
      }
    );
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "scheduler control smoke test timeout");
  end

endmodule
