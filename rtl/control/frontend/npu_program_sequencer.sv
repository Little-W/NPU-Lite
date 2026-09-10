`timescale 1ns/1ps

/*
 * Fetch a compile-time cmd128 program from system memory and keep the task
 * scheduler populated without per-command CPU MMIO.  The fetched words still
 * pass through npu_cmd_frontend, so opcode, format, dependency, and duplicate
 * command-ID checks are identical to host-submitted commands.
 */
module npu_program_sequencer #(
  parameter int unsigned MAX_OUTSTANDING = 8,
  parameter int unsigned CMD_FIFO_DEPTH = 8,
  parameter int unsigned PREFETCH_COMMANDS = 8,
  localparam int unsigned OUTSTANDING_W =
    (MAX_OUTSTANDING <= 1) ? 1 : $clog2(MAX_OUTSTANDING + 1),
  localparam int unsigned PREFETCH_INDEX_W =
    (PREFETCH_COMMANDS <= 1) ? 1 : $clog2(PREFETCH_COMMANDS),
  localparam int unsigned PREFETCH_COUNT_W =
    $clog2(PREFETCH_COMMANDS + 1),
  localparam int unsigned PREFETCH_BEAT_W =
    $clog2((PREFETCH_COMMANDS * 2) + 1)
) (
  input  logic        clk_i,
  input  logic        reset_n,
  input  logic        abort_i,
  input  logic        start_i,
  input  logic        clear_i,
  input  logic [47:0] program_addr_i,
  input  logic [31:0] command_count_i,

  output logic        busy_o,
  output logic        done_o,
  output logic        error_o,
  output logic [7:0]  error_status_o,
  output logic [31:0] submitted_count_o,
  output logic [31:0] completed_count_o,

  output logic        mif_req_valid_o,
  input  logic        mif_req_ready_i,
  output logic        mif_req_write_o,
  output logic [47:0] mif_req_addr_o,
  output logic [63:0] mif_req_wdata_o,
  output logic [7:0]  mif_req_wstrb_o,
  output logic [7:0]  mif_req_burst_len_o,
  input  logic        mif_rsp_valid_i,
  output logic        mif_rsp_ready_o,
  input  logic [63:0] mif_rsp_rdata_i,
  input  logic [2:0]  mif_rsp_status_i,

  output logic        cmd_valid_o,
  input  logic        cmd_ready_i,
  output logic [63:0] cmd_data_o,
  output logic        cmd_first_o,
  output logic        cmd_last_o,
  input  logic        cmd_rsp_valid_i,
  output logic        cmd_rsp_ready_o,
  input  logic [63:0] cmd_rsp_data_i,

  input  logic        completion_valid_i,
  output logic        completion_ready_o,
  input  logic [11:0] completion_command_id_i,
  input  logic [7:0]  completion_status_i,
  output logic        task_ack_valid_o,
  output logic [11:0] task_ack_command_id_o,
  input  logic        task_ack_ready_i
);
  import npu_rtl_pkg::*;

  typedef enum logic [3:0] {
    SEQ_IDLE,
    SEQ_FETCH_REQUEST,
    SEQ_FETCH_BURST,
    SEQ_LOAD_COMMAND,
    SEQ_SEND_LOW,
    SEQ_SEND_HIGH,
    SEQ_WAIT_RESPONSE,
    SEQ_WAIT_SLOT,
    SEQ_WAIT_BARRIER_BEFORE,
    SEQ_WAIT_BARRIER_AFTER,
    SEQ_ABORT_DRAIN_MIF,
    SEQ_WAIT_DRAIN
  } sequencer_state_e;

  sequencer_state_e state_q;
  logic busy_q;
  logic done_q;
  logic error_q;
  logic [7:0] error_status_q;
  logic [47:0] cursor_q;
  logic [31:0] total_count_q;
  logic [31:0] submitted_count_q;
  logic [31:0] completed_count_q;
  logic [OUTSTANDING_W-1:0] outstanding_q;
  logic [127:0] command_buffer_q [0:PREFETCH_COMMANDS-1];
  logic [PREFETCH_COUNT_W-1:0] fetch_command_count_q;
  logic [PREFETCH_COUNT_W-1:0] buffered_count_q;
  logic [PREFETCH_INDEX_W-1:0] buffered_index_q;
  logic [PREFETCH_BEAT_W-1:0] fetch_beats_remaining_q;
  logic [PREFETCH_BEAT_W-1:0] fetch_beat_index_q;
  logic [63:0] command_low_q;
  logic [63:0] command_high_q;
  logic barrier_command_q;
  logic halted_q;
  logic ack_pending_q;
  logic [11:0] ack_command_id_q;

  logic [48:0] program_last_byte;
  logic program_range_overflow;
  logic command_response_fire;
  logic command_response_success;
  logic completion_fire;
  logic task_ack_fire;
  logic ack_pending_after_events;
  logic [OUTSTANDING_W:0] outstanding_after_events;
  logic [31:0] remaining_command_count;
  logic [8:0] commands_to_4k_boundary;
  logic [PREFETCH_COUNT_W-1:0] next_fetch_command_count;
  logic loaded_command_is_barrier;
  logic buffered_command_remains;

  assign program_last_byte =
    {1'b0, program_addr_i}
    + ({17'd0, command_count_i} << 4) - 49'd1;
  assign program_range_overflow = program_last_byte[48]
    || (program_last_byte[47:0] < program_addr_i);

  assign busy_o = busy_q;
  assign done_o = done_q;
  assign error_o = error_q;
  assign error_status_o = error_status_q;
  assign submitted_count_o = submitted_count_q;
  assign completed_count_o = completed_count_q;

  assign remaining_command_count = total_count_q - submitted_count_q;
  assign commands_to_4k_boundary =
    9'((13'd4096 - {1'b0, cursor_q[11:0]}) >> 4);
  always_comb begin
    next_fetch_command_count = PREFETCH_COUNT_W'(PREFETCH_COMMANDS);
    if (remaining_command_count < PREFETCH_COMMANDS) begin
      next_fetch_command_count = PREFETCH_COUNT_W'(remaining_command_count);
    end
    if (commands_to_4k_boundary < 9'(next_fetch_command_count)) begin
      next_fetch_command_count = PREFETCH_COUNT_W'(commands_to_4k_boundary);
    end
  end

  assign mif_req_valid_o = busy_q && !halted_q
                         && !abort_i
                         && (state_q == SEQ_FETCH_REQUEST)
                         && (submitted_count_q < total_count_q)
                         && (outstanding_q < OUTSTANDING_W'(MAX_OUTSTANDING));
  assign mif_req_write_o = 1'b0;
  assign mif_req_addr_o = cursor_q;
  assign mif_req_wdata_o = 64'd0;
  assign mif_req_wstrb_o = 8'd0;
  assign mif_req_burst_len_o =
    ({4'd0, next_fetch_command_count} << 1) - 1'b1;
  assign mif_rsp_ready_o = busy_q &&
    ((state_q == SEQ_FETCH_BURST) ||
     (state_q == SEQ_ABORT_DRAIN_MIF));

  always_comb begin
    cmd_valid_o = 1'b0;
    cmd_data_o = 64'd0;
    cmd_first_o = 1'b0;
    cmd_last_o = 1'b0;
    if (busy_q && !abort_i && (state_q == SEQ_SEND_LOW)) begin
      cmd_valid_o = 1'b1;
      cmd_data_o = command_low_q;
      cmd_first_o = 1'b1;
    end else if (busy_q && !abort_i && (state_q == SEQ_SEND_HIGH)) begin
      cmd_valid_o = 1'b1;
      cmd_data_o = command_high_q;
      cmd_last_o = 1'b1;
    end
  end

  assign cmd_rsp_ready_o = busy_q && !abort_i
                         && (state_q == SEQ_WAIT_RESPONSE);
  assign command_response_fire = cmd_rsp_valid_i && cmd_rsp_ready_o;
  assign command_response_success = command_response_fire
    && (cmd_rsp_data_i[19:12] == NPU_STATUS_SUCCESS)
    && (cmd_rsp_data_i[11:0] == {2'd0, command_high_q[57:48]})
    && (cmd_rsp_data_i[27:20] <= 8'(CMD_FIFO_DEPTH))
    && (cmd_rsp_data_i[63:28] == 0);

  assign loaded_command_is_barrier =
    (npu_cmd_engine(command_buffer_q[buffered_index_q]) ==
     NPU_ENGINE_CONTROL) &&
    ((npu_cmd_opcode(command_buffer_q[buffered_index_q]) ==
      NPU_OPCODE_EVENT_REARM) ||
     (npu_cmd_opcode(command_buffer_q[buffered_index_q]) ==
      NPU_OPCODE_SET_WEIGHT_WINDOW) ||
     (npu_cmd_opcode(command_buffer_q[buffered_index_q]) ==
      NPU_OPCODE_SET_KV_WINDOW));
  assign buffered_command_remains =
    (PREFETCH_COUNT_W'(buffered_index_q) + 1'b1) < buffered_count_q;

  /*
   * Scheduler ACK becomes legal one cycle after the terminal completion is
   * consumed: completion_ready clears the task's notify bit, and only then
   * task_ack_ready may assert.  Keep one completion ID locally to separate
   * those handshakes and permit one completion per cycle once the pipe is
   * full.
   */
  assign task_ack_valid_o = busy_q && ack_pending_q;
  assign task_ack_command_id_o = ack_command_id_q;
  assign task_ack_fire = task_ack_valid_o && task_ack_ready_i;
  assign completion_ready_o = !busy_q ||
                            ((!abort_i || halted_q) &&
                             (!ack_pending_q || task_ack_ready_i));
  assign completion_fire = completion_valid_i && completion_ready_o;

  always_comb begin
    ack_pending_after_events = ack_pending_q && !task_ack_fire;
    if (completion_fire && busy_q) begin
      ack_pending_after_events = 1'b1;
    end
  end

  always_comb begin
    outstanding_after_events = {1'b0, outstanding_q};
    if (command_response_success) begin
      outstanding_after_events = outstanding_after_events + 1'b1;
    end
    if (completion_fire &&
        ((outstanding_q != 0) || command_response_success)) begin
      outstanding_after_events = outstanding_after_events - 1'b1;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= SEQ_IDLE;
      busy_q <= 1'b0;
      done_q <= 1'b0;
      error_q <= 1'b0;
      error_status_q <= NPU_STATUS_SUCCESS;
      cursor_q <= 48'd0;
      total_count_q <= 32'd0;
      submitted_count_q <= 32'd0;
      completed_count_q <= 32'd0;
      outstanding_q <= '0;
      fetch_command_count_q <= '0;
      buffered_count_q <= '0;
      buffered_index_q <= '0;
      fetch_beats_remaining_q <= '0;
      fetch_beat_index_q <= '0;
      command_low_q <= 64'd0;
      command_high_q <= 64'd0;
      barrier_command_q <= 1'b0;
      halted_q <= 1'b0;
      ack_pending_q <= 1'b0;
      ack_command_id_q <= 12'd0;
    end else begin
      if (clear_i && !busy_q) begin
        done_q <= 1'b0;
        error_q <= 1'b0;
        error_status_q <= NPU_STATUS_SUCCESS;
      end

      if (start_i && !busy_q) begin
        done_q <= 1'b0;
        error_q <= 1'b0;
        error_status_q <= NPU_STATUS_SUCCESS;
        cursor_q <= program_addr_i;
        total_count_q <= command_count_i;
        submitted_count_q <= 32'd0;
        completed_count_q <= 32'd0;
        outstanding_q <= '0;
        fetch_command_count_q <= '0;
        buffered_count_q <= '0;
        buffered_index_q <= '0;
        fetch_beats_remaining_q <= '0;
        fetch_beat_index_q <= '0;
        halted_q <= 1'b0;
        ack_pending_q <= 1'b0;
        barrier_command_q <= 1'b0;
        if (command_count_i == 0) begin
          busy_q <= 1'b0;
          done_q <= 1'b1;
          error_q <= 1'b1;
          error_status_q <= NPU_STATUS_BAD_DESC;
          state_q <= SEQ_IDLE;
        end else if ((program_addr_i[3:0] != 0) ||
                     program_range_overflow) begin
          busy_q <= 1'b0;
          done_q <= 1'b1;
          error_q <= 1'b1;
          error_status_q <= NPU_STATUS_ADDR_FAULT;
          state_q <= SEQ_IDLE;
        end else begin
          busy_q <= 1'b1;
          state_q <= SEQ_FETCH_REQUEST;
        end
      end else if (abort_i && busy_q && !halted_q) begin
        /*
         * The scheduler may accept the ACK for the completion that raised
         * program_error in this same cycle.  Preserve that handshake while
         * entering drain mode; otherwise ack_pending_q keeps an ID whose
         * task slot has already been released and SEQ_WAIT_DRAIN can never
         * finish.
         */
        outstanding_q <= outstanding_after_events[OUTSTANDING_W-1:0];
        ack_pending_q <= ack_pending_after_events;
        error_q <= 1'b1;
        if (!error_q) begin
          error_status_q <= NPU_STATUS_ABORTED;
        end
        halted_q <= 1'b1;
        if (state_q == SEQ_FETCH_BURST) begin
          if (mif_rsp_valid_i && mif_rsp_ready_o &&
              (fetch_beats_remaining_q == 1)) begin
            fetch_beats_remaining_q <= '0;
            state_q <= SEQ_WAIT_DRAIN;
          end else begin
            if (mif_rsp_valid_i && mif_rsp_ready_o) begin
              fetch_beats_remaining_q <= fetch_beats_remaining_q - 1'b1;
            end
            state_q <= SEQ_ABORT_DRAIN_MIF;
          end
        end else begin
          state_q <= SEQ_WAIT_DRAIN;
        end
      end else if (busy_q) begin
        outstanding_q <= outstanding_after_events[OUTSTANDING_W-1:0];
        ack_pending_q <= ack_pending_after_events;

        if (completion_fire) begin
          ack_command_id_q <= completion_command_id_i;
        end

        if (completion_fire) begin
          if ((outstanding_q == 0) && !command_response_success) begin
            error_q <= 1'b1;
            if (!error_q) begin
              error_status_q <= NPU_STATUS_BAD_DESC;
            end
          end else begin
            completed_count_q <= completed_count_q + 1'b1;
            if (completion_status_i != NPU_STATUS_SUCCESS) begin
              error_q <= 1'b1;
              if (!error_q) begin
                error_status_q <= completion_status_i;
              end
            end
          end
        end

        unique case (state_q)
          SEQ_FETCH_REQUEST: begin
            if (halted_q || (submitted_count_q == total_count_q)) begin
              state_q <= SEQ_WAIT_DRAIN;
            end else if (outstanding_q >=
                         OUTSTANDING_W'(MAX_OUTSTANDING)) begin
              state_q <= SEQ_WAIT_SLOT;
            end else if (mif_req_valid_o && mif_req_ready_i) begin
              fetch_command_count_q <= next_fetch_command_count;
              fetch_beats_remaining_q <=
                PREFETCH_BEAT_W'(next_fetch_command_count << 1);
              fetch_beat_index_q <= '0;
              cursor_q <= cursor_q + 48'(next_fetch_command_count << 4);
              state_q <= SEQ_FETCH_BURST;
            end
          end

          SEQ_FETCH_BURST: begin
            if (mif_rsp_valid_i && mif_rsp_ready_o) begin
              fetch_beats_remaining_q <= fetch_beats_remaining_q - 1'b1;
              fetch_beat_index_q <= fetch_beat_index_q + 1'b1;
              if (mif_rsp_status_i != NPU_MEM_OK) begin
                error_q <= 1'b1;
                if (!error_q) begin
                  error_status_q <= npu_mem_to_task_status(mif_rsp_status_i);
                end
                halted_q <= 1'b1;
                buffered_count_q <= '0;
                state_q <= (fetch_beats_remaining_q == 1)
                  ? SEQ_WAIT_DRAIN : SEQ_ABORT_DRAIN_MIF;
              end else begin
                if (!fetch_beat_index_q[0]) begin
                  command_buffer_q[
                    fetch_beat_index_q[PREFETCH_INDEX_W:1]
                  ][63:0]
                    <= mif_rsp_rdata_i;
                end else begin
                  command_buffer_q[
                    fetch_beat_index_q[PREFETCH_INDEX_W:1]
                  ][127:64]
                    <= mif_rsp_rdata_i;
                end
                if (fetch_beats_remaining_q == 1) begin
                  buffered_count_q <= fetch_command_count_q;
                  buffered_index_q <= '0;
                  state_q <= SEQ_LOAD_COMMAND;
                end
              end
            end
          end

          SEQ_ABORT_DRAIN_MIF: begin
            if (mif_rsp_valid_i && mif_rsp_ready_o) begin
              fetch_beats_remaining_q <= fetch_beats_remaining_q - 1'b1;
              if (fetch_beats_remaining_q == 1) begin
                state_q <= SEQ_WAIT_DRAIN;
              end
            end
          end

          SEQ_LOAD_COMMAND: begin
            command_low_q <= command_buffer_q[buffered_index_q][63:0];
            command_high_q <= command_buffer_q[buffered_index_q][127:64];
            barrier_command_q <= loaded_command_is_barrier;
            if (loaded_command_is_barrier &&
                ((outstanding_after_events != 0) ||
                 ack_pending_after_events)) begin
              state_q <= SEQ_WAIT_BARRIER_BEFORE;
            end else begin
              state_q <= SEQ_SEND_LOW;
            end
          end

          SEQ_WAIT_BARRIER_BEFORE: begin
            if (halted_q) begin
              state_q <= SEQ_WAIT_DRAIN;
            end else if ((outstanding_after_events == 0) &&
                         !ack_pending_after_events) begin
              state_q <= SEQ_SEND_LOW;
            end
          end

          SEQ_SEND_LOW: begin
            if (cmd_valid_o && cmd_ready_i) begin
              state_q <= SEQ_SEND_HIGH;
            end
          end

          SEQ_SEND_HIGH: begin
            if (cmd_valid_o && cmd_ready_i) begin
              state_q <= SEQ_WAIT_RESPONSE;
            end
          end

          SEQ_WAIT_RESPONSE: begin
            if (command_response_fire) begin
              if (!command_response_success) begin
                error_q <= 1'b1;
                if (!error_q) begin
                  error_status_q <=
                    (cmd_rsp_data_i[19:12] == NPU_STATUS_SUCCESS)
                      ? NPU_STATUS_BAD_DESC : cmd_rsp_data_i[19:12];
                end
                halted_q <= 1'b1;
                state_q <= SEQ_WAIT_DRAIN;
              end else begin
                submitted_count_q <= submitted_count_q + 1'b1;
                if (barrier_command_q) begin
                  state_q <= SEQ_WAIT_BARRIER_AFTER;
                end else if (submitted_count_q + 1'b1 == total_count_q) begin
                  state_q <= SEQ_WAIT_DRAIN;
                end else if (outstanding_after_events >=
                             (OUTSTANDING_W + 1)'(MAX_OUTSTANDING)) begin
                  state_q <= SEQ_WAIT_SLOT;
                end else if (buffered_command_remains) begin
                  buffered_index_q <= buffered_index_q + 1'b1;
                  state_q <= SEQ_LOAD_COMMAND;
                end else begin
                  buffered_count_q <= '0;
                  state_q <= SEQ_FETCH_REQUEST;
                end
              end
            end
          end

          SEQ_WAIT_SLOT: begin
            if (halted_q) begin
              state_q <= SEQ_WAIT_DRAIN;
            end else if (outstanding_after_events <
                         (OUTSTANDING_W + 1)'(MAX_OUTSTANDING)) begin
              if (buffered_command_remains) begin
                buffered_index_q <= buffered_index_q + 1'b1;
                state_q <= SEQ_LOAD_COMMAND;
              end else begin
                buffered_count_q <= '0;
                state_q <= SEQ_FETCH_REQUEST;
              end
            end
          end

          SEQ_WAIT_BARRIER_AFTER: begin
            if (halted_q) begin
              state_q <= SEQ_WAIT_DRAIN;
            end else if ((outstanding_after_events == 0) &&
                         !ack_pending_after_events) begin
              if (submitted_count_q == total_count_q) begin
                state_q <= SEQ_IDLE;
                busy_q <= 1'b0;
                done_q <= 1'b1;
              end else if (buffered_command_remains) begin
                buffered_index_q <= buffered_index_q + 1'b1;
                state_q <= SEQ_LOAD_COMMAND;
              end else begin
                buffered_count_q <= '0;
                state_q <= SEQ_FETCH_REQUEST;
              end
            end
          end

          SEQ_WAIT_DRAIN: begin
            if ((outstanding_after_events == 0) &&
                !ack_pending_after_events) begin
              state_q <= SEQ_IDLE;
              busy_q <= 1'b0;
              done_q <= 1'b1;
            end
          end

          default: begin
            state_q <= SEQ_IDLE;
            busy_q <= 1'b0;
            done_q <= 1'b1;
            error_q <= 1'b1;
            error_status_q <= NPU_STATUS_BAD_DESC;
          end
        endcase
      end
    end
  end

  initial begin
    if ((MAX_OUTSTANDING == 0) || (MAX_OUTSTANDING > 32)) begin
      $error("MAX_OUTSTANDING must be in 1..32");
    end
    if ((CMD_FIFO_DEPTH == 0) || (CMD_FIFO_DEPTH > 255)) begin
      $error("CMD_FIFO_DEPTH must be in 1..255");
    end
    if ((PREFETCH_COMMANDS == 0) || (PREFETCH_COMMANDS > 8)) begin
      $error("PREFETCH_COMMANDS must be in 1..8");
    end
  end

endmodule
