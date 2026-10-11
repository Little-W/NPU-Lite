`timescale 1ns/1ps

module tb_inline_scheduler_smoke;
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;
  logic cfe_cmd_valid;
  logic cfe_cmd_ready;
  logic [127:0] cfe_cmd;
  logic dma_task_valid;
  logic dma_task_ready;
  logic [7:0] dma_task_opcode;
  logic [11:0] dma_task_command_id;
  logic [2047:0] dma_task_desc;
  logic dma_done_valid;
  logic [11:0] dma_done_command_id;
  logic matrix_task_valid;
  logic [7:0] matrix_task_opcode;
  logic [11:0] matrix_task_command_id;
  logic [2047:0] matrix_task_desc;
  logic vector_task_valid;
  logic [7:0] vector_task_opcode;
  logic [11:0] vector_task_command_id;
  logic [2047:0] vector_task_desc;
  logic complex_task_valid;
  logic [7:0] complex_task_opcode;
  logic [11:0] complex_task_command_id;
  logic [2047:0] complex_task_desc;
  logic completion_valid;
  logic completion_ready;
  logic [11:0] completion_command_id;
  logic [3:0] completion_engine;
  logic [7:0] completion_opcode;
  logic [7:0] completion_status;
  logic [47:0] completion_fault_addr;
  logic [63:0] completion_progress;
  logic completion_irq_success;
  logic completion_irq_error;
  logic lookup_ready;
  logic lookup_rsp_valid;
  logic lookup_busy;
  logic dma_done_ready;
  logic matrix_done_ready;
  logic matrix_done_protocol_error;
  logic vector_done_ready;
  logic complex_done_ready;
  logic ctl_ready;
  logic ctl_rsp_valid;
  logic [63:0] ctl_rsp_data;
  logic event_query_found;
  logic [2:0] event_query_state;
  logic [11:0] event_query_producer;
  logic task_query_found;
  logic [3:0] task_query_state;
  logic [7:0] task_query_status;
  logic [47:0] task_query_fault;
  logic [63:0] task_query_progress;
  logic [31:0] task_query_tag;
  logic [11:0] task_query_signal;
  logic [31:0] task_query_error;
  logic [15:0] task_query_flags;
  logic task_ack_ready;
  logic scheduler_idle;
  logic scheduler_quiescent;
  logic [3:0] engine_quiescent;
  logic [15:0] task_occupancy;
  logic [127:0] decode_cmd;
  logic decode_valid;
  logic [3:0] decode_engine;
  logic [7:0] decode_opcode;
  logic [2047:0] decode_desc;
  logic [47:0] scheduler_input_base;
  logic [47:0] scheduler_weight_base;
  logic [47:0] scheduler_work_base;
  logic [47:0] scheduler_output_base;
  logic [47:0] scheduler_kv_base;
  logic [19:0] scheduler_param_l1_base;

  always #5 clk = ~clk;

  function automatic logic [127:0] make_command(
    input logic [5:0] command_opcode,
    input logic [9:0] command_id,
    input logic [1:0] dtype,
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
      command[81:80] = dtype;
      command[79:0] = payload;
      return command;
    end
  endfunction

  function automatic logic [79:0] payload_for_opcode(
    input logic [5:0] command_opcode
  );
    logic [79:0] result;
    begin
      result = 80'd0;
      unique case (command_opcode)
        6'd4:
          result[79:76] = 4'hf;
        6'd5, 6'd6:
          result = {
            28'h000_0100, 28'h000_0200, 20'd4,
            NPU_DTYPE_INT8, 1'b0, 1'b0
          };
        6'd7:
          result = {28'h000_0200, 20'd4, 32'h1234_5678};
        6'd8:
          result = {
            28'h000_0100, 28'h000_0200,
            8'd2, 8'd2, NPU_DTYPE_INT8, 2'd0, 4'd0
          };
        6'd9, 6'd10:
          result = {
            28'h000_0100, 28'h000_0200, 8'd2, 8'd4, 8'd8
          };
        6'd11, 6'd45:
          result = {
            28'h800_0100, 16'h0010, 16'h0020, 8'd0, 12'd15
          };
        6'd12, 6'd14, 6'd34:
          result = {
            14'h004, 14'h008, 14'h00c, 12'd0,
            6'd0, 6'd0, 6'd0,
            1'b0, NPU_DTYPE_INT32, 5'd0
          };
        6'd15, 6'd33:
          result = {
            14'd0, 14'd0, 14'h00c, 12'd0,
            6'd0, 6'd0, 6'd0,
            1'b0, NPU_DTYPE_INT32, 5'd0
          };
        6'd13:
          result = {
            14'h004, 14'h008, 14'h00c,
            6'd0, 6'd0, 6'd0, 6'd0,
            1'b0, NPU_DTYPE_INT32, 5'd0, 6'd0
          };
        6'd35:
          result = {
            14'h004, 14'h008, 14'h00c,
            6'd15, 6'd15, 14'd1023, 12'd0
          };
        6'd16, 6'd17, 6'd18, 6'd20, 6'd21:
          result = {
            16'h0010, 16'h0020, 16'h0000,
            16'h0030, 5'd0, 5'd0, 2'd0, 2'd0, 2'd0
          };
        6'd19:
          result = {
            16'h0010, 16'h0020, 16'h0040, 16'h0030,
            5'd0, 5'd0, 2'd0, 2'd0, 2'd0
          };
        6'd22:
          result = {
            16'h0010, 16'h0020, 16'h4000, 16'h0030,
            5'd0, 5'd0, 2'd0, 2'd0, 2'd0
          };
        6'd23:
          result = {
            16'h0010, 16'h0020, 16'h0040, 16'h0030,
            5'd0, 5'd0, 2'd0, 2'd0, 2'd0
          };
        6'd24:
          result = {
            16'h0010, 16'hffff, 16'h0001, 16'h0030,
            5'd0, 5'd0, 2'd0, 2'd0, 2'd0
          };
        6'd25:
          result = {
            16'h0010, 16'h0000, 16'h0000, 16'h0030,
            5'd0, 5'd0, 2'd0, 2'd0, 2'd0
          };
        6'd26:
          result = {
            16'h0010, 16'h0000, 16'h0020, 5'd0, 8'd0,
            2'd0, 4'd0, 4'd0, NPU_DTYPE_INT8, 2'd0, 5'd0
          };
        6'd27:
          result = {
            16'h0010, 16'h0000, 16'h0020, 5'd0, 8'd0,
            2'd0, 1'b0, 4'd0, 4'd0, NPU_DTYPE_INT8, 6'd0
          };
        6'd28:
          result = {
            16'h0010, 16'h0040, 16'h0020, 5'd0, 8'd0,
            1'b0, 2'd0, 4'd0, 4'd0, 4'd0,
            NPU_DTYPE_INT8, 2'd0
          };
        6'd29:
          result = {
            16'h0010, 16'h0040, 16'h0020, 5'd0, 8'd1, 19'd0
          };
        6'd30:
          result = {
            16'h0010, 16'h0000, 16'h0020, 5'd0, 8'd0,
            2'd0, 17'd0
          };
        6'd31: begin
          result[79:64] = 16'h0010;
          result[63:48] = 16'h0000;
          result[47:32] = 16'h0080;
          result[31:27] = 5'd1;
          result[26:19] = 8'd14;
          result[18:0] = 19'd4;
        end
        6'd32:
          result = {
            16'h0010, 16'h0040, 16'h0020, 5'd0, 8'd0,
            4'd0, 4'd0, 4'd0, NPU_DTYPE_INT8, 5'd0
          };
        6'd36:
          result = {
            16'h0010, 16'h0040, 16'h0020, 5'd0, 8'd0,
            16'h0080, 2'd0, 1'b1
          };
        6'd37: begin
          result[79:64] = 16'h0010;
          result[47:32] = 16'h0020;
          result[31:27] = 5'd0;
          result[26:19] = 8'd0;
          result[18:3] = 16'h0080;
          result[2:1] = NPU_DTYPE_INT8;
          result[0] = 1'b1;
        end
        6'd38: begin
          result[79:64] = 16'h0010;
          result[63:48] = 16'h0040;
          result[47:32] = 16'h0080;
          result[31:27] = 5'd1;
          result[26:19] = 8'd14;
          result[18:0] = 19'd0;
        end
        6'd39: begin
          result[79:64] = 16'h0010;
          result[63:48] = 16'h0000;
          result[47:32] = 16'h0080;
          result[31:27] = 5'd0;
          result[26:19] = 8'd14;
          result[18:17] = 2'd0;
          result[16:14] = 3'd0;
          result[13:0] = 14'd0;
        end
        6'd40, 6'd51: begin
          result[79:64] = 16'h0010;
          result[63:48] = 16'h0040;
          result[47:32] = 16'h0080;
          result[31:27] = 5'd1;
          result[26:19] = 8'd14;
          result[18:1] = 18'd0;
          result[0] = 1'b1;
        end
        6'd41: begin
          result[79:64] = 16'h0010;
          result[63:48] = 16'h0000;
          result[47:32] = 16'h0080;
          result[31:27] = 5'd1;
          result[26:19] = 8'd14;
          result[18:3] = 16'h00c0;
          result[2:1] = NPU_DTYPE_INT16;
          result[0] = 1'b1;
        end
        6'd42: begin
          result[79:64] = 16'h0010;
          result[63:48] = 16'h0000;
          result[47:32] = 16'h0080;
          result[31:27] = 5'd0;
          result[26:19] = 8'd14;
          result[18:17] = 2'd0;
          result[16:14] = 3'd0;
          result[13:0] = 14'd0;
        end
        6'd43: begin
          result[79:64] = 16'h0010;
          result[63:48] = 16'h0040;
          result[47:32] = 16'h0080;
          result[31:27] = 5'd1;
          result[26:19] = 8'd14;
          result[18:1] = 18'd0;
          result[0] = 1'b1;
        end
        6'd47: begin
          result[79:64] = 16'h0010;
          result[63:48] = 16'h0040;
          result[47:32] = 16'h0080;
          result[31:27] = 5'd1;
          result[26:19] = 8'd14;
          result[18:0] = 19'd0;
        end
        default: begin
        end
      endcase
      return result;
    end
  endfunction

  task automatic submit(input logic [127:0] command);
    begin
      @(negedge clk);
      cfe_cmd = command;
      cfe_cmd_valid = 1'b1;
      while (!cfe_cmd_ready) @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      cfe_cmd_valid = 1'b0;
      cfe_cmd = 128'd0;
      while (dut.dispatch_frontend_rsp.cmd_admit_valid_q) @(negedge clk);
    end
  endtask

  npu_inline_desc_decode u_decode_smoke (
    .cmd_i(decode_cmd),
    .input_base_i(48'h0001_0000),
    .weight_base_i(48'h0002_0000),
    .work_base_i(48'h0003_0000),
    .output_base_i(48'h0004_0000),
    .kv_base_i(48'h0005_0000),
    .param_l1_base_i(20'h00800),
    .valid_o(decode_valid),
    .engine_o(decode_engine),
    .opcode_o(decode_opcode),
    .desc_flat_o(decode_desc)
  );

  npu_task_scheduler #(
    .TASK_SLOTS(16),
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
    .input_base_i(scheduler_input_base),
    .weight_base_i(scheduler_weight_base),
    .work_base_i(scheduler_work_base),
    .output_base_i(scheduler_output_base),
    .kv_base_i(scheduler_kv_base),
    .param_l1_base_i(scheduler_param_l1_base),
    .cmd_id_lookup_valid_i(1'b0),
    .cmd_id_lookup_ready_o(lookup_ready),
    .cmd_id_lookup_id_i(10'd0),
    .cmd_id_lookup_rsp_valid_o(lookup_rsp_valid),
    .cmd_id_busy_o(lookup_busy),
    .dma_task_valid_o(dma_task_valid),
    .dma_task_ready_i(dma_task_ready),
    .dma_task_opcode_o(dma_task_opcode),
    .dma_task_command_id_o(dma_task_command_id),
    .dma_task_desc_flat_o(dma_task_desc),
    .dma_done_valid_i(dma_done_valid),
    .dma_done_ready_o(dma_done_ready),
    .dma_done_command_id_i(dma_done_command_id),
    .dma_done_status_i(NPU_STATUS_SUCCESS),
    .dma_done_fault_addr_i(48'd0),
    .dma_done_progress_i(64'd0),
    .matrix_task_valid_o(matrix_task_valid),
    .matrix_task_ready_i(1'b0),
    .matrix_task_opcode_o(matrix_task_opcode),
    .matrix_task_command_id_o(matrix_task_command_id),
    .matrix_task_desc_flat_o(matrix_task_desc),
    .matrix_done_valid_i(1'b0),
    .matrix_done_ready_o(matrix_done_ready),
    .matrix_done_command_id_i(12'd0),
    .matrix_done_status_i(NPU_STATUS_SUCCESS),
    .matrix_done_fault_addr_i(48'd0),
    .matrix_done_progress_i(64'd0),
    .vector_task_valid_o(vector_task_valid),
    .vector_task_ready_i(1'b0),
    .vector_task_opcode_o(vector_task_opcode),
    .vector_task_command_id_o(vector_task_command_id),
    .vector_task_desc_flat_o(vector_task_desc),
    .vector_done_valid_i(1'b0),
    .vector_done_ready_o(vector_done_ready),
    .vector_done_command_id_i(12'd0),
    .vector_done_status_i(NPU_STATUS_SUCCESS),
    .vector_done_fault_addr_i(48'd0),
    .vector_done_progress_i(64'd0),
    .complex_task_valid_o(complex_task_valid),
    .complex_task_ready_i(1'b0),
    .complex_task_opcode_o(complex_task_opcode),
    .complex_task_command_id_o(complex_task_command_id),
    .complex_task_desc_flat_o(complex_task_desc),
    .complex_done_valid_i(1'b0),
    .complex_done_ready_o(complex_done_ready),
    .complex_done_command_id_i(12'd0),
    .complex_done_status_i(NPU_STATUS_SUCCESS),
    .complex_done_fault_addr_i(48'd0),
    .complex_done_progress_i(64'd0),
    .completion_valid_o(completion_valid),
    .completion_ready_i(completion_ready),
    .completion_command_id_o(completion_command_id),
    .completion_engine_o(completion_engine),
    .completion_opcode_o(completion_opcode),
    .completion_status_o(completion_status),
    .completion_fault_addr_o(completion_fault_addr),
    .completion_progress_o(completion_progress),
    .completion_irq_success_o(completion_irq_success),
    .completion_irq_error_o(completion_irq_error),
    .axi_ctl_valid_i(1'b0),
    .axi_ctl_ready_o(ctl_ready),
    .axi_ctl_op_i(2'd0),
    .axi_ctl_arg0_i(64'd0),
    .axi_ctl_arg1_i(64'd0),
    .axi_ctl_cancel_i(1'b0),
    .axi_ctl_rsp_valid_o(ctl_rsp_valid),
    .axi_ctl_rsp_ready_i(1'b1),
    .axi_ctl_rsp_data_o(ctl_rsp_data),
    .event_query_valid_i(1'b0),
    .event_query_ref_i(12'd0),
    .event_query_found_o(event_query_found),
    .event_query_state_o(event_query_state),
    .event_query_producer_command_id_o(event_query_producer),
    .task_query_valid_i(1'b0),
    .task_query_command_id_i(12'd0),
    .task_query_found_o(task_query_found),
    .task_query_state_o(task_query_state),
    .task_query_status_o(task_query_status),
    .task_query_fault_addr_o(task_query_fault),
    .task_query_progress_o(task_query_progress),
    .task_query_user_tag_o(task_query_tag),
    .task_query_signal_event_o(task_query_signal),
    .task_query_error_info_o(task_query_error),
    .task_query_done_flags_o(task_query_flags),
    .task_ack_valid_i(1'b0),
    .task_ack_command_id_i(12'd0),
    .task_ack_ready_o(task_ack_ready),
    .matrix_done_protocol_error_o(matrix_done_protocol_error),
    .scheduler_idle_o(scheduler_idle),
    .scheduler_quiescent_o(scheduler_quiescent),
    .engine_quiescent_o(engine_quiescent),
    .task_occupancy_o(task_occupancy)
  );

  initial begin
    logic [79:0] dma_payload;
    logic [79:0] matrix_payload;
    logic [79:0] vector_payload;
    logic [79:0] complex_payload;
    logic [79:0] requant_payload;
    logic [127:0] event_command;
    int unsigned scan_wait_cycles;

    clk = 1'b0;
    reset_n = 1'b0;
    cfe_cmd_valid = 1'b0;
    completion_ready = 1'b1;
    dma_task_ready = 1'b0;
    dma_done_valid = 1'b0;
    dma_done_command_id = 12'd0;
    cfe_cmd = 128'd0;
    decode_cmd = 128'd0;
    scheduler_input_base = 48'h0001_0000;
    scheduler_weight_base = 48'h0002_0000;
    scheduler_work_base = 48'h0003_0000;
    scheduler_output_base = 48'h0004_0000;
    scheduler_kv_base = 48'h0005_0000;
    scheduler_param_l1_base = 20'h00800;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    repeat (2) @(posedge clk);

    for (int unsigned opcode_index = 0; opcode_index <= 47; opcode_index++) begin
      decode_cmd = make_command(
        6'(opcode_index), 10'h3ff,
        (opcode_index >= 37 || opcode_index == 31) ? NPU_DTYPE_INT32 :
        opcode_index == 29 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8,
        payload_for_opcode(6'(opcode_index))
      );
      if (opcode_index == 1 || opcode_index == 2) begin
        decode_cmd[95:88] = 8'h01;
      end else if (opcode_index == 3) begin
        decode_cmd[111:104] = 8'h01;
        decode_cmd[103:96] = 8'h02;
        decode_cmd[95:88] = 8'h03;
      end
      #1;
      if (!decode_valid ||
          decode_engine != npu_cmd_engine_from_opcode(6'(opcode_index)) ||
          decode_opcode != npu_cmd_expanded_opcode(6'(opcode_index)) ||
          decode_desc[15:8] !=
            {4'd0, npu_cmd_engine_from_opcode(6'(opcode_index))} ||
          decode_desc[31:16] !=
            npu_desc_bytes_for_engine(
              npu_cmd_engine_from_opcode(6'(opcode_index))) ||
          decode_desc[511:480] != 32'h0000_03ff) begin
        $fatal(1, "128-bit instruction expansion failed for opcode %0d", opcode_index);
      end
    end

    /* Opcode 48 is deliberately descriptor-only: its FP32 source, A8 codes,
     * 128-bit wide scratch and output-scale bindings cannot be represented by
     * the 80-bit inline payload.  The command map must recognize it, while
     * the inline decoder must refuse an attempted cmd128 encoding. */
    decode_cmd = make_command(6'd48, 10'h3ff, NPU_DTYPE_INT32, 80'd0);
    #1;
    if (decode_valid ||
        npu_cmd_engine_from_opcode(6'd48) != NPU_ENGINE_MATRIX ||
        npu_cmd_expanded_opcode(6'd48) != NPU_OPCODE_GROUP_REQUANT_GEMM) begin
      $fatal(1, "GROUP_REQUANT opcode map or descriptor-only inline rejection failed");
    end

    submit(make_command(
      6'd44, 10'h3e0, NPU_DTYPE_INT8, {4'd3, 76'd0}
    ));
    wait (dut.weight_window_q == 4'd3);
    #1;
    if (dut.effective_weight_base != scheduler_weight_base + 48'h0300_0000)
      $fatal(1, "ordered weight window did not update the decoder base");
    submit(make_command(
      6'd44, 10'h3e1, NPU_DTYPE_INT8, 80'd0
    ));
    wait (dut.weight_window_q == 4'd0);

    submit(make_command(
      6'd46, 10'h3e2, NPU_DTYPE_INT8, {8'h82, 72'd0}
    ));
    wait (dut.kv_window_q == 8'h82);
    #1;
    if (dut.effective_kv_base != scheduler_kv_base + 48'h8200_0000)
      $fatal(1, "ordered KV window did not update the decoder base");
    submit(make_command(
      6'd46, 10'h3e3, NPU_DTYPE_INT8, 80'd0
    ));
    wait (dut.kv_window_q == 8'd0);

    /* A dense reusable Event pool is retired by one range command.  The
     * scheduler must stream one Event-table entry per cycle and advance each
     * generation exactly once without reserving the range header as a new
     * signal Event. */
    for (int unsigned event_index = 0; event_index < 4; event_index++) begin
      event_command = make_command(
        6'd1, 10'(10'h3d0 + event_index), NPU_DTYPE_INT8, 80'd0
      );
      event_command[95:88] = 8'(event_index);
      submit(event_command);
    end
    wait ((dut.event_state_q[0] == NPU_EVENT_SUCCESS) &&
          (dut.event_state_q[1] == NPU_EVENT_SUCCESS) &&
          (dut.event_state_q[2] == NPU_EVENT_SUCCESS) &&
          (dut.event_state_q[3] == NPU_EVENT_SUCCESS));
    event_command = make_command(
      6'd52, 10'h3d4, NPU_DTYPE_INT8, 80'd0
    );
    event_command[95:88] = 8'd3;
    submit(event_command);
    wait ((dut.event_state_q[0] == NPU_EVENT_FREE) &&
          (dut.event_state_q[1] == NPU_EVENT_FREE) &&
          (dut.event_state_q[2] == NPU_EVENT_FREE) &&
          (dut.event_state_q[3] == NPU_EVENT_FREE));
    if ((dut.event_generation_q[0] != 4'd1) ||
        (dut.event_generation_q[1] != 4'd1) ||
        (dut.event_generation_q[2] != 4'd1) ||
        (dut.event_generation_q[3] != 4'd1)) begin
      $fatal(1, "EVENT_REARM_RANGE did not advance the dense pool once");
    end
    reset_n = 1'b0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    repeat (2) @(posedge clk);

    decode_cmd = make_command(
      6'd38, 10'h025, NPU_DTYPE_INT32, payload_for_opcode(6'd38)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_ADD_I ||
        decode_desc[448 +: 32] != 32'h0000_108a ||
        decode_desc[16'h4c * 8 +: 32] != 32'd16 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd64)
      $fatal(1, "raw FP32_ADD instruction expansion is incorrect");

    decode_cmd[81:80] = NPU_DTYPE_INT16;
    decode_cmd[18:0] = 19'd0;
    #1;
    if (!decode_valid || decode_desc[448 +: 32] != 32'h0000_10cf ||
        decode_desc[16'h50 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd32)
      $fatal(1, "raw FP16 SIMD ADD instruction expansion is incorrect");

    decode_cmd = make_command(
      6'd39, 10'h026, NPU_DTYPE_INT32, payload_for_opcode(6'd39)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_SUM_I ||
        decode_desc[448 +: 32] != 32'h0000_1082 ||
        decode_desc[16'h4c * 8 +: 32] != 32'd17 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd0 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd8 ||
        decode_desc[16'hac * 8 +: 8] != 8'd0)
      $fatal(1, "raw FP32_SUM instruction expansion is incorrect");

    decode_cmd[81:80] = NPU_DTYPE_INT16;
    #1;
    if (!decode_valid || decode_desc[448 +: 32] != 32'h0000_10c3 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd0 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd8)
      $fatal(1, "raw FP16 SIMD SUM instruction expansion is incorrect");

    decode_cmd = make_command(
      6'd40, 10'h027, NPU_DTYPE_INT32, payload_for_opcode(6'd40)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_MAC_I ||
        decode_desc[448 +: 32] != 32'h0000_108a ||
        decode_desc[16'h4c * 8 +: 32] != 32'd18 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd64 ||
        decode_desc[16'hac * 8 +: 8] != 8'd1)
      $fatal(1, "FP32_MAC instruction expansion is incorrect");

    decode_cmd[81:80] = NPU_DTYPE_INT16;
    decode_cmd[18:0] = 19'd0;
    #1;
    if (!decode_valid || decode_desc[448 +: 32] != 32'h0000_10cf ||
        decode_desc[16'h50 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd32)
      $fatal(1, "FP16 SIMD MAC instruction expansion is incorrect");

    decode_cmd = make_command(
      6'd41, 10'h028, NPU_DTYPE_INT32, payload_for_opcode(6'd41)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_REQUANT_I ||
        decode_desc[448 +: 32] != 32'h0001_90c2 ||
        decode_desc[16'h4c * 8 +: 32] != 32'd19 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd0 ||
        decode_desc[16'h58 * 8 +: 32] != 32'd0 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd30 ||
        decode_desc[16'ha0 * 8 +: 64] != 64'hc00)
      $fatal(1, "FP32_REQUANTIZE instruction expansion is incorrect");

    requant_payload = payload_for_opcode(6'd37);
    requant_payload[26:19] = 8'd4;
    requant_payload[2:1] = NPU_DTYPE_INT4;
    decode_cmd = make_command(
      6'd37, 10'h02a, NPU_DTYPE_INT16, requant_payload
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_REQUANTIZE_I ||
        decode_desc[448 +: 32] != 32'h0000_9003 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd10 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd3)
      $fatal(1, "INT16 to packed INT4 REQUANTIZE expansion is incorrect");

    requant_payload = payload_for_opcode(6'd37);
    requant_payload[26:19] = 8'd4;
    requant_payload[3] = 1'b1;
    decode_cmd = make_command(
      6'd37, 10'h02a, NPU_DTYPE_INT16, requant_payload
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_REQUANTIZE_I ||
        decode_desc[448 +: 32] != 32'h0002_9043 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd16 ||
        decode_desc[16'ha0 * 8 +: 64] != 64'h800)
      $fatal(1, "compact-A INT8 REQUANTIZE expansion is incorrect");

    requant_payload = payload_for_opcode(6'd41);
    requant_payload[26:19] = 8'd4;
    requant_payload[2:1] = NPU_DTYPE_INT4;
    decode_cmd = make_command(
      6'd41, 10'h02b, NPU_DTYPE_INT32, requant_payload
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_REQUANT_I ||
        decode_desc[448 +: 32] != 32'h0001_9002 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd24 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd3)
      $fatal(1, "FP32 to packed INT4 REQUANTIZE expansion is incorrect");

    requant_payload = payload_for_opcode(6'd41);
    requant_payload[31:27] = 5'd0;
    requant_payload[2:1] = NPU_DTYPE_INT8;
    requant_payload[3] = 1'b1;
    decode_cmd = make_command(
      6'd41, 10'h02b, NPU_DTYPE_INT32, requant_payload
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_REQUANT_I ||
        decode_desc[448 +: 32] != 32'h0003_9042 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd32 ||
        decode_desc[16'ha0 * 8 +: 64] != 64'hc00)
      $fatal(1, "compact-A FP32_REQUANTIZE expansion is incorrect");

    decode_cmd = make_command(
      6'd42, 10'h029, NPU_DTYPE_INT8, payload_for_opcode(6'd42)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_ARGMAX_I ||
        decode_desc[448 +: 32] != 32'h0000_1095 ||
        decode_desc[16'h4c * 8 +: 32] != 32'd20 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd15 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd0 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd4 ||
        decode_desc[16'hac * 8 +: 8] != 8'd0)
      $fatal(1, "ARGMAX instruction expansion is incorrect");

    vector_payload = payload_for_opcode(6'd42);
    vector_payload[13] = 1'b1;
    decode_cmd = make_command(
      6'd42, 10'h02a, NPU_DTYPE_INT32, vector_payload
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_ARGMAX_I ||
        decode_desc[448 +: 32] != 32'h0001_10aa ||
        decode_desc[16'h4c * 8 +: 32] != 32'd20)
      $fatal(1, "binary32 ARGMAX instruction expansion is incorrect");

    decode_cmd = make_command(
      6'd43, 10'h02c, NPU_DTYPE_INT32, payload_for_opcode(6'd43)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_REDUCE_MAC_I ||
        decode_desc[448 +: 32] != 32'h0000_108a ||
        decode_desc[16'h4c * 8 +: 32] != 32'd18 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd64 ||
        decode_desc[16'hac * 8 +: 8] != 8'd1)
      $fatal(1, "FP32_REDUCE_MAC instruction expansion is incorrect");

    vector_payload = 80'd0;
    vector_payload[79:64] = 16'h0010;
    vector_payload[63:48] = 16'h0040;
    vector_payload[47:32] = 16'h0030;
    vector_payload[31:27] = 5'd1;
    vector_payload[26:19] = 8'd7;
    vector_payload[18:3] = 16'h0080;
    vector_payload[2:0] = 3'b111;
    decode_cmd = make_command(
      6'd40, 10'h028, NPU_DTYPE_INT32, vector_payload
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_MAC_I ||
        decode_desc[448 +: 32] != 32'h0000_10aa ||
        decode_desc[16'h18 * 8 +: 64] != 64'h0000_0000_0000_0800 ||
        decode_desc[16'h40 * 8 +: 32] != 32'd2 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd0 ||
        decode_desc[16'h58 * 8 +: 32] != 32'd16 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd32 ||
        decode_desc[16'hac * 8 +: 8] != 8'd7)
      $fatal(1, "row-scaled FP32_MAC instruction expansion is incorrect");

    decode_cmd = make_command(
      6'd51, 10'h029, NPU_DTYPE_INT32, vector_payload
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_FP32_MUL_SCALE_I ||
        decode_desc[448 +: 32] != 32'h0000_10aa ||
        decode_desc[16'h4c * 8 +: 32] != 32'd18 ||
        decode_desc[16'hac * 8 +: 8] != 8'd7)
      $fatal(1, "FP32_MUL_SCALE instruction expansion is incorrect");

    vector_payload = {
      16'h0010, 16'h0020, 16'h0000, 16'h0030,
      5'd1, 5'd4, 2'd0, 2'd0, 2'd0
    };
    decode_cmd = make_command(
      6'd16, 10'h020, NPU_DTYPE_INT4, vector_payload
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_VECTOR ||
        decode_desc[448 +: 2] != NPU_DTYPE_INT4 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd1 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd3 ||
        decode_desc[16'h6c * 8 +: 32] != 32'd3)
      $fatal(1, "packed INT4 inline Vector row stride is incorrect");

    decode_cmd = make_command(
      6'd18, 10'h021, NPU_DTYPE_INT4, vector_payload
    );
    #1;
    if (!decode_valid ||
        decode_desc[448 +: 2] != NPU_DTYPE_INT4 ||
        decode_desc[448 + 7 -: 2] != NPU_DTYPE_INT32 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd3 ||
        decode_desc[16'h6c * 8 +: 32] != 32'd20)
      $fatal(1, "packed INT4 inline Vector MUL decode is incorrect");

    matrix_payload = {
      14'h004, 14'h008, 14'h00c, 12'd0,
      6'd0, 6'd0, 6'd0,
      1'b0, NPU_DTYPE_INT32, 5'd0
    };
    decode_cmd = make_command(
      6'd12, 10'h022, NPU_DTYPE_INT4, matrix_payload
    );
    #1;
    if (decode_valid)
      $fatal(1, "Matrix INT4 command became legal before production restore");

    decode_cmd = make_command(
      6'd5, 10'h023, NPU_DTYPE_INT4, payload_for_opcode(6'd5)
    );
    #1;
    if (decode_valid)
      $fatal(1, "DMA accepted packed INT4 source instead of raw byte view");
    decode_cmd = make_command(
      6'd5, 10'h024, NPU_DTYPE_INT8, payload_for_opcode(6'd5)
    );
    decode_cmd[3:2] = NPU_DTYPE_INT4;
    #1;
    if (decode_valid)
      $fatal(1, "DMA accepted packed INT4 destination conversion");

    begin
      logic [79:0] transpose_payload;

      transpose_payload = 80'd0;
      transpose_payload[79:52] = 28'h000_4000;
      transpose_payload[51:24] = 28'h001_0000;
      transpose_payload[23:16] = 8'd16;
      transpose_payload[15:8] = 8'd64;
      transpose_payload[7:6] = NPU_DTYPE_INT16;
      transpose_payload[5:0] = 6'd32; // 512-byte source row stride
      decode_cmd = make_command(
        6'd8, 10'h025, NPU_DTYPE_INT16, transpose_payload
      );
      #1;
      if (!decode_valid ||
          decode_desc[16'h60 * 8 +: 32] != 32'd512 ||
          decode_desc[16'h78 * 8 +: 32] != 32'd32 ||
          decode_desc[16'h98 * 8 +: 64] != 64'd7808 ||
          decode_desc[16'ha0 * 8 +: 64] != 64'd2048)
        $fatal(1, "strided inline transpose descriptor decode is incorrect");

      transpose_payload[5:0] = 6'd4;
      decode_cmd = make_command(
        6'd8, 10'h026, NPU_DTYPE_INT16, transpose_payload
      );
      #1;
      if (decode_valid)
        $fatal(1, "inline transpose accepted a source stride smaller than its row");
    end

    begin
      logic [79:0] qactivation_payload;
      logic [18:0] qactivation_meta;

      qactivation_payload = 80'd0;
      qactivation_meta =
        (19'(16'h0084) << 3) | (19'(2'd1) << 1) | 19'd1;
      qactivation_payload[79:64] = 16'h0010;
      qactivation_payload[47:32] = 16'h0030;
      qactivation_payload[31:27] = 5'd1;
      qactivation_payload[26:19] = 8'd7;
      qactivation_payload[18:0] = qactivation_meta;
      decode_cmd = make_command(
        6'd26, 10'h001, NPU_DTYPE_INT8, qactivation_payload
      );
      #1;
      if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
          decode_opcode != NPU_OPCODE_VACT_I ||
          decode_desc[16'h4c * 8 +: 32] != 32'd1 ||
          decode_desc[448 + 15] != 1'b1 ||
          decode_desc[448 + 16] != 1'b1 ||
          decode_desc[448 + 14 -: 2] != 2'd0 ||
          decode_desc[16'ha0 * 8 +: 64] != 64'h0000_0840 ||
          decode_desc[16'h94 * 8 +: 32] != 32'd0 ||
          decode_desc[16'h98 * 8 +: 32] != 32'd0)
        $fatal(1, "quantized activation instruction expansion is incorrect");
      // The otherwise-zero low alignment bit is the cached SiLU stream
      // hint.  It keeps the aligned QLT1 address and expands function 3 to
      // the internal function-26 scheduling alias.
      qactivation_payload[2:1] = 2'd3;
      qactivation_payload[3] = 1'b1;
      decode_cmd = make_command(
        6'd26, 10'h001, NPU_DTYPE_INT8, qactivation_payload
      );
      #1;
      if (!decode_valid ||
          decode_desc[16'h4c * 8 +: 32] != 32'd26 ||
          decode_desc[16'ha0 * 8 +: 64] != 64'h0000_0840)
        $fatal(1, "cached quantized activation expansion is incorrect");
      qactivation_payload[4] = 1'b1;
      decode_cmd = make_command(
        6'd26, 10'h001, NPU_DTYPE_INT8, qactivation_payload
      );
      #1;
      if (decode_valid)
        $fatal(1, "quantized activation accepted a misaligned parameter record");
    end

    begin
      logic [79:0] qsoftmax_payload;
      logic [18:0] qsoftmax_meta;

      qsoftmax_payload = 80'd0;
      qsoftmax_meta = (19'(16'h0088) << 3) | 19'd1;
      qsoftmax_payload[79:64] = 16'h0010;
      qsoftmax_payload[47:32] = 16'h0030;
      qsoftmax_payload[31:27] = 5'd1;
      qsoftmax_payload[26:19] = 8'd7;
      qsoftmax_payload[18:0] = qsoftmax_meta;
      decode_cmd = make_command(
        6'd27, 10'h001, NPU_DTYPE_INT8, qsoftmax_payload
      );
      #1;
      if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
          decode_opcode != NPU_OPCODE_VSOFTMAX_I ||
          decode_desc[16'h4c * 8 +: 32] != 32'd4 ||
          decode_desc[448 + 15] != 1'b1 ||
          decode_desc[448 + 16] != 1'b1 ||
          decode_desc[448 + 14 -: 2] != 2'd0 ||
          decode_desc[16'ha0 * 8 +: 64] != 64'h0000_0880 ||
          decode_desc[16'hac * 8 +: 8] != 8'd0 ||
          decode_desc[16'h94 * 8 +: 32] != 32'hc180_0000 ||
          decode_desc[16'h98 * 8 +: 32] != 32'h4180_0000)
        $fatal(1, "quantized Softmax instruction expansion is incorrect");
      qsoftmax_payload[31:27] = 5'd0;
      qsoftmax_payload[18:0] =
        (19'(16'h0088) << 3) | (19'd2 << 1) | 19'd1;
      decode_cmd = make_command(
        6'd27, 10'h001, NPU_DTYPE_INT8, qsoftmax_payload
      );
      #1;
      if (!decode_valid ||
          decode_desc[16'ha0 * 8 +: 64] != 64'h0000_0880 ||
          decode_desc[16'hac * 8 +: 8] != 8'd2)
        $fatal(1, "quantized Softmax slice role decode is incorrect");
      qsoftmax_payload[18:0] =
        (19'(16'h0088) << 3) | (19'd7 << 1) | 19'd1;
      decode_cmd = make_command(
        6'd27, 10'h001, NPU_DTYPE_INT8, qsoftmax_payload
      );
      #1;
      if (decode_valid)
        $fatal(1, "quantized Softmax accepted reserved slice role");
    end

    begin
      logic [79:0] qnorm_payload;
      logic [18:0] qnorm_meta;

      qnorm_payload = 80'd0;
      qnorm_meta = (19'(16'h008c) << 2) | 19'd1;
      qnorm_payload[79:64] = 16'h0010;
      qnorm_payload[63:48] = 16'h0020;
      qnorm_payload[47:32] = 16'h0030;
      qnorm_payload[31:27] = 5'd1;
      qnorm_payload[26:19] = 8'd7;
      qnorm_payload[18:0] = qnorm_meta;
      decode_cmd = make_command(
        6'd28, 10'h001, NPU_DTYPE_INT8, qnorm_payload
      );
      #1;
      if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
          decode_opcode != NPU_OPCODE_VNORM_I ||
          decode_desc[16'h4c * 8 +: 32] != 32'd5 ||
          decode_desc[448 + 15] != 1'b1 ||
          decode_desc[448 + 16] != 1'b1 ||
          decode_desc[448 + 14 -: 2] != 2'd0 ||
          decode_desc[16'ha0 * 8 +: 64] != 64'h0000_08c0 ||
          decode_desc[16'hac * 8 +: 8] != 8'd0 ||
          decode_desc[128 +: 64] != 64'h0000_0200 ||
          decode_desc[192 +: 64] != 64'h0000_0240 ||
          decode_desc[16'h90 * 8 +: 32] != 32'd0)
        $fatal(1, "quantized normalization instruction expansion is incorrect");
      qnorm_payload[31:27] = 5'd0;
      qnorm_payload[18:0] =
        (19'(16'h008c) << 2) | (19'd2 << 1) | 19'd1;
      decode_cmd = make_command(
        6'd28, 10'h001, NPU_DTYPE_INT8, qnorm_payload
      );
      #1;
      if (!decode_valid ||
          decode_desc[16'ha0 * 8 +: 64] != 64'h0000_08c0 ||
          decode_desc[16'hac * 8 +: 8] != 8'd2)
        $fatal(1, "quantized normalization slice role decode is incorrect");

      qnorm_meta = (19'd1 << 18) | (19'(16'h008c) << 2) | 19'd1;
      qnorm_payload[63:48] = 16'hffff;
      qnorm_payload[18:0] = qnorm_meta;
      decode_cmd = make_command(
        6'd28, 10'h001, NPU_DTYPE_INT8, qnorm_payload
      );
      #1;
      if (!decode_valid ||
          decode_desc[16'h4c * 8 +: 32] != 32'd6 ||
          decode_desc[128 +: 64] != 64'h000f_fff0 ||
          decode_desc[192 +: 64] != 64'd0)
        $fatal(1, "quantized RMSNorm rejected gamma at the L1 upper boundary");
      qnorm_payload[18:0] =
        (19'd1 << 18) | (19'(16'h008c) << 2) |
        (19'd3 << 1) | 19'd1;
      decode_cmd = make_command(
        6'd28, 10'h001, NPU_DTYPE_INT8, qnorm_payload
      );
      #1;
      if (decode_valid)
        $fatal(1, "quantized RMSNorm accepted reduce1 slice role");
    end

    begin
      logic [79:0] raw_norm_payload;

      raw_norm_payload = 80'd0;
      raw_norm_payload[79:64] = 16'h0010;
      raw_norm_payload[63:48] = 16'h0020;
      raw_norm_payload[47:32] = 16'h0030;
      raw_norm_payload[31:27] = 5'd1;
      raw_norm_payload[26:19] = 8'd4;
      // RMSNorm, epsilon profile 0, INT32 destination and raw-FP32 bit 1.
      raw_norm_payload[18:0] = (19'd1 << 18) | (19'd2 << 2) | 19'd2;
      decode_cmd = make_command(
        6'd28, 10'h001, NPU_DTYPE_INT32, raw_norm_payload
      );
      #1;
      if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
          decode_opcode != NPU_OPCODE_VNORM_I ||
          decode_desc[16'h4c * 8 +: 32] != 32'd6 ||
          decode_desc[448 +: 32] != 32'h0001_30aa ||
          decode_desc[16'hac * 8 +: 8] != 8'd0 ||
          decode_desc[16'haf * 8 +: 8] != 8'd1 ||
          decode_desc[16'h70 * 8 +: 32] != 32'h3f80_0000 ||
          decode_desc[16'h74 * 8 +: 32] != 32'h3f80_0000 ||
          decode_desc[16'h7c * 8 +: 32] != 32'h3f80_0000)
        $fatal(1, "raw-FP32 RMSNorm inline expansion is incorrect");

      raw_norm_payload[18:0] = (19'd1 << 18) | (19'd1 << 4) |
                                  (19'd2 << 2) | 19'd2;
      decode_cmd = make_command(
        6'd28, 10'h001, NPU_DTYPE_INT32, raw_norm_payload
      );
      #1;
      if (!decode_valid ||
          decode_desc[16'hac * 8 +: 8] != 8'd1 ||
          decode_desc[16'haf * 8 +: 8] != 8'd1 ||
          decode_desc[16'h7c * 8 +: 32] != 32'h3f80_0000)
        $fatal(1, "raw-FP32 RMSNorm slice role decode is incorrect");

      raw_norm_payload[18:0] = (19'd1 << 18) | (19'd3 << 4) |
                                  (19'd2 << 2) | 19'd2;
      decode_cmd = make_command(
        6'd28, 10'h001, NPU_DTYPE_INT32, raw_norm_payload
      );
      #1;
      if (decode_valid)
        $fatal(1, "raw-FP32 RMSNorm accepted REDUCE1 role");
    end

    decode_cmd = make_command(
      6'd47, 10'h001, NPU_DTYPE_INT32, payload_for_opcode(6'd47)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_MIXED_FMA_I ||
        decode_desc[448 +: 32] != 32'h0000_108a ||
        decode_desc[16'h4c * 8 +: 32] != 32'd21 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd64)
      $fatal(1, "FP32 MIXED_FMA instruction expansion is incorrect");

    decode_cmd[81:80] = NPU_DTYPE_INT16;
    #1;
    if (!decode_valid || decode_desc[448 +: 32] != 32'h0000_10cf ||
        decode_desc[16'h50 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h54 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd32)
      $fatal(1, "FP16 MIXED_FMA instruction expansion is incorrect");

    decode_cmd = make_command(
      6'd31, 10'h001, NPU_DTYPE_INT32, payload_for_opcode(6'd31)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
        decode_opcode != NPU_OPCODE_I2F_I ||
        decode_desc[16'h4c * 8 +: 32] != 32'd22 ||
        decode_desc[16'hac * 8 +: 19] != 19'd4 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd64 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd64)
      $fatal(1, "FP32 I2F instruction expansion is incorrect");

    decode_cmd[81:80] = NPU_DTYPE_INT16;
    decode_cmd[18:0] = 19'h024;
    #1;
    if (!decode_valid || decode_opcode != NPU_OPCODE_F2I_I ||
        decode_desc[448 +: 32] != 32'h0000_10c3 ||
        decode_desc[16'hac * 8 +: 19] != 19'h024 ||
        decode_desc[16'h50 * 8 +: 32] != 32'd32 ||
        decode_desc[16'h5c * 8 +: 32] != 32'd32)
      $fatal(1, "FP16 SIMD F2I instruction expansion is incorrect");

    decode_cmd = make_command(
      6'd47, 10'h001, NPU_DTYPE_INT16, payload_for_opcode(6'd47)
    );
    decode_cmd[18:0] = 19'(1 | (1 << 1) | (4 << 2) | (7 << 7));
    #1;
    if (!decode_valid ||
        decode_desc[16'hac * 8 +: 19] !=
          19'(1 | (1 << 1) | (4 << 2) | (7 << 7)))
      $fatal(1, "MIXED_FMA fixed-point metadata was not preserved");

    begin
      logic [79:0] qadd_payload;
      logic [18:0] qadd_meta;

      qadd_payload = 80'd0;
      qadd_meta = (19'(16'h0080) << 3) | (19'(2'd3) << 1) | 19'd1;
      qadd_payload[79:64] = 16'h0010;
      qadd_payload[63:48] = 16'h0020;
      qadd_payload[47:32] = 16'h0030;
      qadd_payload[31:27] = 5'd1;
      qadd_payload[26:19] = 8'd7;
      qadd_payload[18:0] = qadd_meta;
      decode_cmd = make_command(
        6'd32, 10'h001, NPU_DTYPE_INT8, qadd_payload
      );
      #1;
      if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
          decode_opcode != NPU_OPCODE_VADD_RESCALE_I ||
          decode_desc[448 + 15] != 1'b1 ||
          decode_desc[448 + 16] != 1'b0 ||
          decode_desc[448 + 14 -: 2] != 2'd0 ||
          decode_desc[16'ha0 * 8 +: 64] != 64'h0000_0800 ||
          decode_desc[16'had * 8 +: 8] != 8'd3 ||
          decode_desc[16'h54 * 8 +: 32] != 32'd0)
        $fatal(1, "integer ADD rescale instruction expansion is incorrect");
      qadd_payload[3] = 1'b1;
      decode_cmd = make_command(
        6'd32, 10'h001, NPU_DTYPE_INT8, qadd_payload
      );
      #1;
      if (decode_valid)
        $fatal(1, "integer ADD accepted a misaligned parameter record");

      qadd_payload[3] = 1'b0;
      decode_cmd = make_command(
        6'd36, 10'h001, NPU_DTYPE_INT8, qadd_payload
      );
      #1;
      if (!decode_valid || decode_engine != NPU_ENGINE_COMPLEX ||
          decode_opcode != NPU_OPCODE_VMUL_RESCALE_I ||
          decode_desc[448 + 15] != 1'b1 ||
          decode_desc[448 + 16] != 1'b0 ||
          decode_desc[16'h4c * 8 +: 32] != 32'd13 ||
          decode_desc[16'ha0 * 8 +: 64] != 64'h0000_0800)
        $fatal(1, "integer MUL rescale instruction expansion is incorrect");
      qadd_payload[0] = 1'b0;
      decode_cmd = make_command(
        6'd36, 10'h001, NPU_DTYPE_INT8, qadd_payload
      );
      #1;
      if (decode_valid)
        $fatal(1, "integer MUL accepted missing parameter mode");
    end

    decode_cmd = make_command(
      6'd35, 10'h002, NPU_DTYPE_INT8, payload_for_opcode(6'd35)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_MATRIX ||
        decode_opcode != NPU_OPCODE_DIRECT_GEMM ||
        decode_desc[16'h40 * 8 +: 32] != 32'd16 ||
        decode_desc[16'h44 * 8 +: 32] != 32'd16 ||
        decode_desc[16'h48 * 8 +: 32] != 32'd1024 ||
        decode_desc[16'h60 * 8 +: 32] != 32'd32768 ||
        decode_desc[16'h64 * 8 +: 32] != 32'd16384 ||
        decode_desc[16'h68 * 8 +: 32] != 32'd1024 ||
        decode_desc[16'h90 * 8 +: 8] != 8'd7 ||
        decode_desc[16'h91 * 8 +: 8] != 8'd8 ||
        decode_desc[16'h92 * 8 +: 8] != 8'd11) begin
      $fatal(1, "direct Matrix instruction expansion is incorrect");
    end

    decode_cmd = make_command(
      6'd35, 10'h002, NPU_DTYPE_INT4, payload_for_opcode(6'd35)
    );
    #1;
    if (decode_valid)
      $fatal(1, "Direct Matrix accepted the disabled W4A4 mode");

    decode_cmd = make_command(
      6'd35, 10'h002, NPU_DTYPE_INT8, payload_for_opcode(6'd35)
    );
    decode_cmd[11:6] = 6'd3;
    #1;
    if (!decode_valid ||
        decode_desc[16'h5c * 8 + 5] != 1'b1 ||
        decode_desc[16'h30 * 8 +: 64] != 64'h0000_0000_0000_08c0 ||
        decode_desc[16'h9c * 8 +: 32] != 32'd16 ||
        decode_desc[16'ha8 * 8 +: 32] != 32'd192)
      $fatal(1, "direct Matrix requant profile expansion is incorrect");

    /* M/N use only their low four bits.  Their formerly unused high bits
     * extend the requant profile without changing the 16x16 shape. */
    decode_cmd[37:36] = 2'd3;
    decode_cmd[31:30] = 2'd0;
    decode_cmd[11:6] = 6'd9;
    #1;
    if (!decode_valid ||
        decode_desc[16'h40 * 8 +: 32] != 32'd16 ||
        decode_desc[16'h44 * 8 +: 32] != 32'd16 ||
        decode_desc[16'h30 * 8 +: 64] != 64'h0000_0000_0000_ca40)
      $fatal(1, "direct Matrix 10-bit requant profile expansion is incorrect");

    decode_cmd = make_command(
      6'd35, 10'h003, NPU_DTYPE_INT8, payload_for_opcode(6'd35)
    );
    decode_cmd[3] = 1'b1;
    #1;
    if (!decode_valid ||
        decode_desc[448 +: 2] != NPU_DTYPE_INT8 ||
        decode_desc[450 +: 2] != NPU_DTYPE_INT4 ||
        decode_desc[16'h58 * 8 +: 32] != 32'd8 ||
        decode_desc[16'h60 * 8 +: 32] != 32'd16384 ||
        decode_desc[16'h64 * 8 +: 32] != 32'd8192 ||
        decode_desc[16'h90 * 8 +: 8] != 8'd12 ||
        decode_desc[16'h91 * 8 +: 8] != 8'd13)
      $fatal(1, "direct W4A8 instruction expansion is incorrect");

    decode_cmd = make_command(
      6'd35, 10'h003, NPU_DTYPE_INT8, payload_for_opcode(6'd35)
    );
    decode_cmd[32 +: 6] = 6'd0;
    decode_cmd[1] = 1'b1;
    decode_cmd[2] = 1'b1;
    decode_cmd[3] = 1'b1;
    decode_cmd[4] = 1'b1;
    #1;
    if (!decode_valid ||
        decode_desc[16'h40 * 8 +: 32] != 32'd1 ||
        decode_desc[16'h5c * 8 + 10] != 1'b1 ||
        decode_desc[16'h60 * 8 +: 32] != 32'd1024 ||
        decode_desc[16'h64 * 8 +: 32] != 32'd8192 ||
        decode_desc[16'h68 * 8 +: 32] != 32'd2048) begin
      $fatal(1, "direct native-Q4 block partial expansion is incorrect");
    end
    decode_cmd[2] = 1'b0;
    #1;
    if (decode_valid)
      $fatal(1, "direct block partial mode accepted non-compact C");

    decode_cmd = make_command(
      6'd35, 10'h004, NPU_DTYPE_INT8, payload_for_opcode(6'd35)
    );
    decode_cmd[32 +: 6] = 6'd0;
    decode_cmd[1] = 1'b1;
    decode_cmd[2] = 1'b1;
    decode_cmd[5] = 1'b1;
    #1;
    if (!decode_valid ||
        decode_desc[448 +: 2] != NPU_DTYPE_INT8 ||
        decode_desc[450 +: 2] != NPU_DTYPE_INT8 ||
        decode_desc[16'h40 * 8 +: 32] != 32'd1 ||
        decode_desc[16'h5c * 8 + 11] != 1'b1 ||
        decode_desc[16'h60 * 8 +: 32] != 32'd2048 ||
        decode_desc[16'h64 * 8 +: 32] != 32'd16384 ||
        decode_desc[16'h68 * 8 +: 32] != 32'd4096 ||
        decode_desc[16'h90 * 8 +: 8] != 8'd7 ||
        decode_desc[16'h91 * 8 +: 8] != 8'd8) begin
      $fatal(1,
             "direct native-Q6 W6A8 expansion is incorrect valid=%0b a=%0d b=%0d m=%0d flags=%08x ra=%0d rb=%0d rc=%0d pa=%0d pb=%0d",
             decode_valid, decode_desc[448 +: 2], decode_desc[450 +: 2],
             decode_desc[16'h40 * 8 +: 32],
             decode_desc[16'h5c * 8 +: 32],
             decode_desc[16'h60 * 8 +: 32],
             decode_desc[16'h64 * 8 +: 32],
             decode_desc[16'h68 * 8 +: 32],
             decode_desc[16'h90 * 8 +: 8],
             decode_desc[16'h91 * 8 +: 8]);
    end
    decode_cmd[25:12] = 14'd2048;
    #1;
    if (decode_valid)
      $fatal(1, "direct native-Q6 accepted K=2049");
    decode_cmd[25:12] = 14'd1023;
    decode_cmd[3] = 1'b1;
    #1;
    if (decode_valid)
      $fatal(1, "direct native-Q6 accepted simultaneous packed INT4 mode");

    decode_cmd = make_command(
      6'd35, 10'h004, NPU_DTYPE_INT8, payload_for_opcode(6'd35)
    );
    decode_cmd[32 +: 6] = 6'd0;
    decode_cmd[2] = 1'b1;
    decode_cmd[3] = 1'b1;
    decode_cmd[5] = 1'b1;
    decode_cmd[6] = 1'b1;
    #1;
    if (!decode_valid ||
        decode_desc[450 +: 2] != NPU_DTYPE_INT4 ||
        decode_desc[16'h5c * 8 + 5] != 1'b1 ||
        decode_desc[16'h5c * 8 + 11] != 1'b0 ||
        decode_desc[16'h5c * 8 + 13] != 1'b1 ||
        decode_desc[16'ha8 * 8 +: 32] != 32'd128) begin
      $fatal(1, "direct compact MQR2 expansion is incorrect");
    end

    decode_cmd[36] = 1'b1;
    #1;
    if (!decode_valid ||
        decode_desc[16'h5c * 8 + 13] != 1'b1 ||
        decode_desc[16'h5c * 8 + 14] != 1'b1 ||
        decode_desc[16'ha8 * 8 +: 32] != 32'd64 ||
        decode_desc[384 +: 20] != 20'h04840) begin
      $fatal(1,
             "direct ultra-compact MQR3 expansion is incorrect valid=%0b flags=%08x region=%0d addr=%05x profile=%0d",
             decode_valid, decode_desc[16'h5c * 8 +: 32],
             decode_desc[16'ha8 * 8 +: 32], decode_desc[384 +: 20],
             {decode_cmd[37:36], decode_cmd[31:30], decode_cmd[11:6]});
    end

    decode_cmd = make_command(
      6'd35, 10'h004, NPU_DTYPE_INT4, payload_for_opcode(6'd35)
    );
    decode_cmd[3] = 1'b1;
    #1;
    if (decode_valid)
      $fatal(1, "direct W4A8 accepted non-INT8 activations");

    decode_cmd = make_command(
      6'd24, 10'h001, NPU_DTYPE_INT8, payload_for_opcode(6'd24)
    );
    decode_cmd[2] = 1'b1;
    #1;
    if (decode_valid)
      $fatal(1, "VCLAMP accepted a nonzero reserved broadcast field");

    decode_cmd = make_command(
      6'd18, 10'h001, NPU_DTYPE_INT4,
      payload_for_opcode(6'd18)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_VECTOR ||
        decode_desc[448 +: 2] != NPU_DTYPE_INT4 ||
        decode_desc[450 +: 2] != NPU_DTYPE_INT4 ||
        decode_desc[454 +: 2] != NPU_DTYPE_INT32)
      $fatal(1, "VMUL_I rejected packed INT4 widening pair");
    decode_cmd = make_command(
      6'd18, 10'h001, NPU_DTYPE_INT32,
      payload_for_opcode(6'd18)
    );
    #1;
    if (decode_valid)
      $fatal(1, "VMUL_I accepted INT32 input dtype");
    decode_cmd = make_command(
      6'd19, 10'h001, NPU_DTYPE_INT4,
      payload_for_opcode(6'd19)
    );
    #1;
    if (!decode_valid || decode_engine != NPU_ENGINE_VECTOR ||
        decode_desc[448 +: 2] != NPU_DTYPE_INT4 ||
        decode_desc[450 +: 2] != NPU_DTYPE_INT4 ||
        decode_desc[452 +: 2] != NPU_DTYPE_INT32 ||
        decode_desc[454 +: 2] != NPU_DTYPE_INT32)
      $fatal(1, "VFMA_I rejected packed INT4 widening pair");
    decode_cmd = make_command(
      6'd19, 10'h001, NPU_DTYPE_INT32,
      payload_for_opcode(6'd19)
    );
    #1;
    if (decode_valid)
      $fatal(1, "VFMA_I accepted INT32 input dtype");

    requant_payload = {
      14'h004, 14'h008, 14'h00c, 12'h010,
      6'd0, 6'd0, 6'd0,
      1'b0, NPU_DTYPE_INT8, 5'd19
    };
    decode_cmd = make_command(
      6'd12, 10'h001, NPU_DTYPE_INT8, requant_payload
    );
    #1;
    if (!decode_valid ||
        !decode_desc[16'hb0 * 8] ||
        decode_desc[16'hb1 * 8 +: 8] != 8'd19 ||
        decode_desc[320 +: 64] != 64'h400 ||
        decode_desc[448 + 3 -: 2] != NPU_DTYPE_INT8 ||
        !decode_desc[16'h5c * 8 + 2] ||
        decode_desc[16'h9c * 8 +: 32] != 32'd1) begin
      $fatal(1, "inline Matrix output scaling fields are incorrect");
    end
    decode_cmd = make_command(
      6'd12, 10'h001, NPU_DTYPE_RESERVED,
      payload_for_opcode(6'd12)
    );
    #1;
    if (decode_valid)
      $fatal(1, "inline Matrix accepted reserved input dtype");
    decode_cmd = make_command(
      6'd12, 10'h001, NPU_DTYPE_INT32,
      payload_for_opcode(6'd12)
    );
    #1;
    if (decode_valid)
      $fatal(1, "inline Matrix accepted INT32 input dtype");
    requant_payload[7] = 1'b1;
    requant_payload[37:26] = 12'd0;
    requant_payload[6:5] = NPU_DTYPE_INT32;
    requant_payload[4:0] = 5'd0;
    decode_cmd = make_command(
      6'd12, 10'h002, NPU_DTYPE_INT16, requant_payload
    );
    #1;
    if (decode_valid)
      $fatal(1, "inline Matrix accepted a nonzero reserved operand field");
    requant_payload[79:66] = 14'd0;
    requant_payload[65:52] = 14'd0;
    requant_payload[13:8] = 6'd0;
    requant_payload[7] = 1'b0;
    decode_cmd = make_command(
      6'd15, 10'h003, NPU_DTYPE_INT16, requant_payload
    );
    #1;
    if (!decode_valid ||
        decode_desc[64 +: 192] != 192'd0 ||
        decode_desc[16'h48 * 8 +: 32] != 32'd0 ||
        decode_desc[448 +: 2] != NPU_DTYPE_INT8 ||
        decode_desc[450 +: 2] != NPU_DTYPE_INT8 ||
        decode_desc[452 +: 2] != NPU_DTYPE_INT8 ||
        decode_desc[454 +: 2] != NPU_DTYPE_INT32)
      $fatal(1, "inline Matrix ZERO fields are incorrect");
    requant_payload[79:66] = 14'h004;
    decode_cmd = make_command(
      6'd15, 10'h004, NPU_DTYPE_INT16, requant_payload
    );
    #1;
    if (decode_valid)
      $fatal(1, "inline Matrix ZERO accepted a nonzero A reference");
    matrix_payload = {
      14'h004, 14'h008, 14'h00c,
      6'd0, 6'd0, 6'd0, 6'd0,
      1'b0, NPU_DTYPE_INT8, 5'd13, 6'd0
    };
    decode_cmd = make_command(
      6'd13, 10'h005, NPU_DTYPE_INT8, matrix_payload
    );
    #1;
    if (!decode_valid ||
        decode_desc[448 + 3 -: 2] != NPU_DTYPE_INT8 ||
        decode_desc[16'hb1 * 8 +: 8] != 8'd13 ||
        decode_desc[16'h4c * 8 +: 32] != 32'd1)
      $fatal(1, "inline Matrix BMM fields are incorrect");
    decode_cmd = make_command(
      6'd13, 10'h005, NPU_DTYPE_RESERVED,
      payload_for_opcode(6'd13)
    );
    #1;
    if (decode_valid)
      $fatal(1, "inline Matrix BMM accepted reserved input dtype");
    decode_cmd = make_command(
      6'd13, 10'h005, NPU_DTYPE_INT32,
      payload_for_opcode(6'd13)
    );
    #1;
    if (decode_valid)
      $fatal(1, "inline Matrix BMM accepted INT32 input dtype");
    matrix_payload[13] = 1'b1;
    decode_cmd = make_command(
      6'd13, 10'h006, NPU_DTYPE_INT8, matrix_payload
    );
    #1;
    if (decode_valid)
      $fatal(1, "inline Matrix BMM accepted a nonzero reserved operand field");
    matrix_payload[13] = 1'b0;
    matrix_payload[0] = 1'b1;
    decode_cmd = make_command(
      6'd13, 10'h007, NPU_DTYPE_INT8, matrix_payload
    );
    #1;
    if (decode_valid)
      $fatal(1, "inline Matrix BMM accepted a reserved payload bit");
    decode_cmd = 128'd0;

    dma_payload = payload_for_opcode(6'd5);
    event_command = make_command(
      6'd5, 10'h007, NPU_DTYPE_INT8, dma_payload
    );
    event_command[95:88] = 8'h07;
    submit(event_command);
    wait (dma_task_valid);
    if (dma_task_command_id != 12'h007)
      $fatal(1, "unexpected DMA producer %03x", dma_task_command_id);
    @(negedge clk);
    dma_task_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    dma_task_ready = 1'b0;

    event_command = make_command(
      6'd5, 10'h008, NPU_DTYPE_INT8, dma_payload
    );
    event_command[111:104] = 8'h07;
    submit(event_command);

    completion_ready = 1'b0;
    submit(make_command(6'd0, 10'h009, NPU_DTYPE_INT8, 80'd0));
    wait (completion_valid);
    if (completion_command_id != 12'h009)
      $fatal(1, "unexpected held completion %03x",
             completion_command_id);

    wait (dma_done_ready);
    @(negedge clk);
    dma_done_command_id = 12'h007;
    dma_done_valid = 1'b1;
    @(posedge clk);
    @(negedge clk);
    dma_done_valid = 1'b0;
    wait (dut.event_state_q[7] == NPU_EVENT_SUCCESS);
    wait (dma_task_valid && dma_task_command_id == 12'h008);
    @(negedge clk);
    dma_task_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    dma_task_ready = 1'b0;
    wait (dma_done_ready);
    @(negedge clk);
    dma_done_command_id = 12'h008;
    dma_done_valid = 1'b1;
    @(posedge clk);
    @(negedge clk);
    dma_done_valid = 1'b0;
    repeat (6) @(posedge clk);
    if (!completion_valid || completion_command_id != 12'h009 ||
        completion_engine != NPU_ENGINE_CONTROL ||
        completion_opcode != NPU_OPCODE_NOP ||
        completion_status != NPU_STATUS_SUCCESS ||
        completion_fault_addr != 48'd0 ||
        completion_progress != 64'd0)
      $fatal(1, "completion changed while ready was low");

    event_command = make_command(
      6'd2, 10'h00a, NPU_DTYPE_INT8, 80'd0
    );
    event_command[95:88] = 8'h07;
    submit(event_command);
    wait ((dut.event_state_q[7] == NPU_EVENT_FREE) &&
          (dut.event_generation_q[7] == 4'd1));
    repeat (3) @(posedge clk);
    if ((dut.event_state_q[7] != NPU_EVENT_FREE) ||
        (dut.event_generation_q[7] != 4'd1)) begin
      $fatal(1, "EVENT_REARM was treated as an ordinary signal");
    end
    if (!completion_valid || completion_command_id != 12'h009)
      $fatal(1, "held completion changed during EVENT_REARM");
    completion_ready = 1'b1;
    repeat (10) @(posedge clk);

    /*
     * Build a terminal Event and enqueue EVENT_REARM.  Hold a new waiter at
     * the CFE input while the Control snapshot and synchronous Event read
     * execute.  Admission remains paused until EVENT_REARM advances the Event
     * generation, and the waiter is checked against the updated Event state
     * after admission resumes.
     */
    event_command = make_command(
      6'd5, 10'h00b, NPU_DTYPE_INT8, dma_payload
    );
    event_command[95:88] = 8'h08;
    submit(event_command);
    wait (dma_task_valid && dma_task_command_id == 12'h00b);
    @(negedge clk);
    dma_task_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    dma_task_ready = 1'b0;
    wait (dma_done_ready);
    @(negedge clk);
    dma_done_command_id = 12'h00b;
    dma_done_valid = 1'b1;
    @(posedge clk);
    @(negedge clk);
    dma_done_valid = 1'b0;
    wait ((dut.event_state_q[8] == NPU_EVENT_SUCCESS) &&
          (dut.event_generation_q[8] == 4'd0));

    event_command = make_command(
      6'd2, 10'h00c, NPU_DTYPE_INT8, 80'd0
    );
    event_command[95:88] = 8'h08;
    submit(event_command);

    event_command = make_command(
      6'd5, 10'h00d, NPU_DTYPE_INT8, dma_payload
    );
    event_command[111:104] = 8'h08;
    scan_wait_cycles = 0;
    while (!dut.dispatch_frontend_rsp.control_exec_task_valid &&
           (scan_wait_cycles < 256)) begin
      @(negedge clk);
      scan_wait_cycles++;
    end
    if (!dut.dispatch_frontend_rsp.control_exec_task_valid)
      $fatal(1, "Control execution did not select EVENT_REARM within 256 cycles");
    if ((dut.task_opcode_q[dut.control_exec_slot_q] !=
         NPU_OPCODE_EVENT_REARM) ||
        (dut.u_event_admission.control_rearm_current_ref != 12'h008)) begin
      $fatal(1, "Control execution selected the wrong EVENT_REARM task");
    end
    cfe_cmd = event_command;
    cfe_cmd_valid = 1'b1;
    if (cfe_cmd_ready)
      $fatal(1, "CFE admission was not paused for Control execution");
    @(posedge clk);
    if (dut.dispatch_frontend_rsp.cmd_capture ||
        !dut.dispatch_frontend_rsp.control_exec_task_valid ||
        (dut.task_opcode_q[dut.control_exec_slot_q] !=
         NPU_OPCODE_EVENT_REARM) ||
        (dut.u_event_admission.control_rearm_current_ref != 12'h008)) begin
      $fatal(
        1,
        "CFE accepted a waiter while EVENT_REARM executed"
      );
    end
    @(negedge clk);
    scan_wait_cycles = 0;
    while (!cfe_cmd_ready && (scan_wait_cycles < 16)) begin
      if (dut.dispatch_frontend_rsp.cmd_capture)
        $fatal(1, "CFE accepted a waiter before EVENT_REARM completed");
      @(posedge clk);
      @(negedge clk);
      scan_wait_cycles++;
    end
    if (!cfe_cmd_ready)
      $fatal(1, "CFE admission did not resume after EVENT_REARM completed");
    if ((dut.event_state_q[8] != NPU_EVENT_FREE) ||
        (dut.event_generation_q[8] != 4'd1)) begin
      $fatal(1, "EVENT_REARM did not advance Event 8 to generation 1");
    end
    @(posedge clk);
    @(negedge clk);
    if (!dut.dispatch_frontend_rsp.cmd_admit_valid_q ||
        dut.event_admission_rsp.cmd_accept_static_valid ||
        (dut.event_admission_rsp.cmd_admit_wait0_resolved != 12'h108)) begin
      $fatal(
        1,
        "resumed waiter was not checked against Event generation 1"
      );
    end
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    while (dut.dispatch_frontend_rsp.cmd_admit_valid_q) @(negedge clk);

    wait (completion_valid && completion_command_id == 12'h00c);
    if ((completion_engine != NPU_ENGINE_CONTROL) ||
        (completion_opcode != NPU_OPCODE_EVENT_REARM) ||
        (completion_status != NPU_STATUS_SUCCESS)) begin
      $fatal(
        1,
        "EVENT_REARM did not complete successfully: status=%0d",
        completion_status
      );
    end
    if ((dut.event_state_q[8] != NPU_EVENT_FREE) ||
        (dut.event_generation_q[8] != 4'd1)) begin
      $fatal(1, "completed EVENT_REARM changed Event 8 unexpectedly");
    end

    wait (completion_valid && completion_command_id == 12'h00d);
    if ((completion_engine != NPU_ENGINE_DMA) ||
        (completion_opcode != NPU_OPCODE_DMA_COPY_1D) ||
        (completion_status != NPU_STATUS_BAD_DESC)) begin
      $fatal(1, "stale Event waiter completed with status %0d",
             completion_status);
    end
    if (dma_task_valid && dma_task_command_id == 12'h00d)
      $fatal(1, "stale Event waiter reached the DMA engine");
    if ((dut.event_state_q[8] != NPU_EVENT_FREE) ||
        (dut.event_generation_q[8] != 4'd1)) begin
      $fatal(1, "rejected waiter changed Event 8 generation");
    end

    submit(make_command(6'd0, 10'h011, NPU_DTYPE_INT8, 80'd0));

    /*
     * LSC accepts global-base writes only while the full core is idle.
     * This scheduler-only test therefore updates its direct base inputs
     * before submitting the engine tasks that consume them.
     */
    scheduler_input_base = 48'h0006_0000;
    scheduler_weight_base = 48'h0007_0000;
    scheduler_work_base = 48'h0008_0000;
    scheduler_output_base = 48'h0009_0000;
    scheduler_kv_base = 48'h000a_0000;
    scheduler_param_l1_base = 20'h01000;

    /* Exercise GATHER_ND's nonzero index_base through the scheduler's
     * compact DMA descriptor staging.  COPY_1D does not consume descriptor
     * bits [191:128], so it cannot detect accidental removal of this field. */
    dma_payload = {
      28'h900_0100, 16'h1000, 16'h0600, 8'd0, 12'd895
    };
    submit(make_command(
      6'd11, 10'h3ff, NPU_DTYPE_INT8, dma_payload
    ));

    matrix_payload = payload_for_opcode(6'd35);
    matrix_payload[11:6] = 6'd3;
    submit(make_command(
      6'd35, 10'h013, NPU_DTYPE_INT8, matrix_payload
    ));

    vector_payload = {
      16'h0010, 16'h0020, 16'h0000, 16'h0030,
      5'd0, 5'd0, 2'd0, 2'd0, 2'd0
    };
    submit(make_command(
      6'd16, 10'h014, NPU_DTYPE_INT8, vector_payload
    ));

    complex_payload = {
      16'h0010, 16'h0000, 16'h0020,
      5'd0, 8'd0,
      2'd0, 4'd0, 4'd0, NPU_DTYPE_INT8, 2'd0, 5'd0
    };
    submit(make_command(
      6'd26, 10'h015, NPU_DTYPE_INT8, complex_payload
    ));

    wait (dma_task_valid && matrix_task_valid &&
          vector_task_valid && complex_task_valid);
    repeat (2) @(posedge clk);

    if (dma_task_opcode != NPU_OPCODE_DMA_GATHER_ND ||
        dma_task_command_id != 12'h3ff ||
        dma_task_desc[15:8] != {4'd0, NPU_ENGINE_DMA} ||
        dma_task_desc[64 +: 64] != 64'h6_0100 ||
        dma_task_desc[128 +: 64] != 64'h1_0000 ||
        dma_task_desc[256 +: 64] != 64'h6000 ||
        dma_task_desc[16'h44 * 8 +: 8] != 8'd15 ||
        dma_task_desc[16'h48 * 8 +: 32] != 32'd896)
      $fatal(1, "DMA command expansion mismatch");
    if (matrix_task_opcode != NPU_OPCODE_DIRECT_GEMM ||
        matrix_task_command_id != 12'h013 ||
        matrix_task_desc[15:8] != {4'd0, NPU_ENGINE_MATRIX} ||
        matrix_task_desc[16'h40 * 8 +: 32] != 32'd16 ||
        matrix_task_desc[16'h44 * 8 +: 32] != 32'd16 ||
        matrix_task_desc[16'h48 * 8 +: 32] != 32'd1024 ||
        matrix_task_desc[16'h30 * 8 +: 64] != 64'h0000_0000_0000_10c0)
      $fatal(1, "Matrix command expansion mismatch");
    if (vector_task_opcode != NPU_OPCODE_VADD_I ||
        vector_task_command_id != 12'h014 ||
        vector_task_desc[15:8] != {4'd0, NPU_ENGINE_VECTOR} ||
        vector_task_desc[16'h40 * 8 +: 32] != 32'd1 ||
        vector_task_desc[16'h44 * 8 +: 32] != 32'd1)
      $fatal(1, "Vector command expansion mismatch");
    if (complex_task_opcode != NPU_OPCODE_VACT_I ||
        complex_task_command_id != 12'h015 ||
        complex_task_desc[15:8] != {4'd0, NPU_ENGINE_COMPLEX} ||
        complex_task_desc[16'h40 * 8 +: 32] != 32'd1 ||
        complex_task_desc[16'h44 * 8 +: 32] != 32'd1 ||
        complex_task_desc[16'h70 * 8 +: 32] != 32'h3f80_0000)
      $fatal(1, "Complex command expansion mismatch");

    $display(
      "PASS: 128-bit instructions directly expand all engine classes %0b",
      ^{
        dma_task_desc, matrix_task_desc, vector_task_desc,
        complex_task_desc,
        completion_valid, completion_command_id, completion_engine,
        completion_opcode, completion_status, completion_fault_addr,
        completion_progress, completion_irq_success, completion_irq_error,
        lookup_ready, lookup_rsp_valid, lookup_busy,
        dma_done_ready, matrix_done_ready, vector_done_ready,
        complex_done_ready, ctl_ready, ctl_rsp_valid, ctl_rsp_data,
        event_query_found, event_query_state, event_query_producer,
        task_query_found, task_query_state, task_query_status,
        task_query_fault, task_query_progress, task_query_tag,
        task_query_signal, task_query_error, task_query_flags,
        task_ack_ready, matrix_done_protocol_error,
        scheduler_idle, scheduler_quiescent, engine_quiescent,
        task_occupancy,
        decode_cmd, decode_valid, decode_engine, decode_opcode, decode_desc
      }
    );
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "inline scheduler smoke test timeout");
  end

endmodule
