`timescale 1ns/1ps

module tb_program_sequencer #(parameter int MIF_DATA_W=64);
  localparam int MIF_BYTES=MIF_DATA_W/8;
  import npu_rtl_pkg::*;

  localparam int unsigned PROGRAM_COMMANDS = 1032;
  localparam int unsigned WINDOW = 4;
  localparam int unsigned REARM_INDEX = 4;
  localparam int unsigned KV_WINDOW_INDEX = 9;
  localparam logic [47:0] PROGRAM_BASE = 48'h0000_0001_0000;

  logic clk;
  logic reset_n;
  logic abort;
  logic start;
  logic clear;
  logic [47:0] program_addr;
  logic [31:0] command_count;
  logic [31:0] runtime_position;
  logic [31:0] runtime_valid_tokens;
  logic busy;
  logic done;
  logic error;
  logic [7:0] error_status;
  logic [31:0] submitted_count;
  logic [31:0] completed_count;

  logic mif_req_valid;
  logic mif_req_ready;
  logic mif_req_write;
  logic [47:0] mif_req_addr;
  logic [MIF_DATA_W-1:0] mif_req_wdata;
  logic [MIF_BYTES-1:0] mif_req_wstrb;
  logic [7:0] mif_req_burst_len;
  logic mif_rsp_valid;
  logic mif_rsp_ready;
  logic [MIF_DATA_W-1:0] mif_rsp_rdata;
  logic [2:0] mif_rsp_status;

  logic cmd_valid;
  logic cmd_ready;
  logic [63:0] cmd_data;
  logic cmd_first;
  logic cmd_last;
  logic cmd_rsp_valid;
  logic cmd_rsp_ready;
  logic [63:0] cmd_rsp_data;

  logic completion_valid;
  logic completion_ready;
  logic [11:0] completion_command_id;
  logic [7:0] completion_status;
  logic task_ack_valid;
  logic [11:0] task_ack_command_id;
  logic task_ack_ready;

  logic [127:0] command_memory [0:PROGRAM_COMMANDS-1];
  logic memory_pending_q;
  logic [4:0] memory_beat_index_q;
  logic [4:0] memory_beats_remaining_q;
  logic [10:0] memory_base_command_q;
  logic [47:0] memory_base_addr_q;
  logic [31:0] memory_request_count_q;
  logic [31:0] memory_read_beats_q,double_push_cycles_q;
  logic [10:0] memory_error_command;
  logic memory_error_enable;

  logic [63:0] captured_low_q;
  logic response_pending_q;
  logic [11:0] response_id_q;
  logic [31:0] response_index_q;
  logic [31:0] accepted_count_q;
  logic [31:0] response_error_command;
  logic response_error_enable;

  logic [11:0] accepted_ids [0:31];
  logic [31:0] accepted_write_q;
  logic [31:0] completed_read_q;
  logic release_completions;
  logic completion_pending_q;
  logic completion_error_enable;
  logic [31:0] ack_count_q;
  logic [31:0] max_outstanding_q;
  logic [11:0] consumed_completion_id_q;
  logic [10:0] expected_command_index;
  logic patch_expectation;
  logic loop_patch_expectation = 0;
  logic [63:0] patch_expected_low;
  logic [63:0] patch_expected_high;

  function automatic logic [MIF_DATA_W-1:0] memory_word(input logic [47:0] address);
    integer index;
    for(integer word_index=0;word_index<MIF_DATA_W/64;word_index++)begin
      index=integer'((address+48'(word_index*8)-PROGRAM_BASE)>>4);
      memory_word[word_index*64+:64]=command_memory[index][((address+48'(word_index*8))>>3 & 1)*64+:64];
    end
  endfunction
  function automatic logic [2:0] memory_status(input logic [47:0] address);
    memory_status=NPU_MEM_OK;
    for(integer word_index=0;word_index<MIF_DATA_W/64;word_index++)
      if(memory_error_enable && ((address+48'(word_index*8)-PROGRAM_BASE)>>4)==48'(memory_error_command))
        memory_status=NPU_MEM_SLVERR;
  endfunction
  assign expected_command_index =
    11'((program_addr - PROGRAM_BASE) >> 4) + 11'(dut.processed_count_q);

  always #5 clk = ~clk;

  function automatic logic [127:0] make_nop(input logic [9:0] id);
    logic [127:0] value;
    begin
      value = 128'd0;
      value[127:122] = 6'd0;
      value[121:112] = id;
      value[111:104] = 8'hff;
      value[103:96] = 8'hff;
      value[95:88] = 8'hff;
      return value;
    end
  endfunction

  function automatic logic [127:0] make_event_rearm(
    input logic [9:0] id
  );
    logic [127:0] value;
    begin
      value = make_nop(id);
      value[127:122] = 6'd2;
      value[95:88] = 8'd0;
      return value;
    end
  endfunction

  function automatic logic [127:0] make_kv_window(
    input logic [9:0] id,
    input logic [7:0] window
  );
    logic [127:0] value;
    begin
      value = make_nop(id);
      value[127:122] = 6'd46;
      value[79:72] = window;
      return value;
    end
  endfunction

  function automatic logic [127:0] make_context_guard(
    input logic [9:0] id,
    input logic [1:0] predicate,
    input logic [31:0] compare_value,
    input logic [15:0] skip_commands
  );
    logic [127:0] value;
    begin
      value = make_nop(id);
      value[127:122] = NPU_CMD_FIELD_CONTEXT_GUARD;
      value[81:80] = NPU_DTYPE_INT8;
      value[79:78] = predicate;
      value[63:48] = skip_commands;
      value[31:0] = compare_value;
      return value;
    end
  endfunction

  function automatic logic [127:0] make_context_patch(
    input logic [9:0] id,
    input logic [1:0] target,
    input logic [7:0] wrap_log2,
    input logic [15:0] stride_bytes,
    input logic signed [21:0] position_bias
  );
    logic [127:0] value;
    begin
      value = make_nop(id);
      value[127:122] = NPU_CMD_FIELD_CONTEXT_GUARD;
      value[111:88] = 24'd0;
      value[87:80] = NPU_CONTEXT_META_PATCH_MARKER;
      value[63:48] = stride_bytes;
      value[79:66] = position_bias[21:8];
      value[39:32] = wrap_log2;
      value[47:40] = position_bias[7:0];
      value[23:0] = NPU_CONTEXT_PATCH_MAGIC;
      value[65:64] = target;
      return value;
    end
  endfunction

  function automatic logic [127:0] make_context_loop_begin(
    input logic [15:0] body_commands,
    input logic [7:0] chunk_log2
  );
    logic [127:0] value;
    begin
      value = 128'd0;
      value[127:122] = NPU_CMD_FIELD_CONTEXT_GUARD;
      value[87:80] = NPU_CONTEXT_META_LOOP_BEGIN_MARKER;
      value[63:48] = body_commands;
      value[39:32] = chunk_log2;
      value[23:0] = NPU_CONTEXT_LOOP_MAGIC;
      return value;
    end
  endfunction

  function automatic logic [127:0] make_context_loop_end();
    logic [127:0] value;
    begin
      value = 128'd0;
      value[127:122] = NPU_CMD_FIELD_CONTEXT_GUARD;
      value[87:80] = NPU_CONTEXT_META_LOOP_END_MARKER;
      value[23:0] = NPU_CONTEXT_LOOP_MAGIC;
      return value;
    end
  endfunction

  npu_program_sequencer #(
    .MAX_OUTSTANDING(WINDOW), .MIF_DATA_W(MIF_DATA_W),
    .CMD_FIFO_DEPTH(8)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .abort_i(abort),
    .start_i(start),
    .clear_i(clear),
    .program_addr_i(program_addr),
    .command_count_i(command_count),
    .runtime_position_i(runtime_position),
    .runtime_valid_tokens_i(runtime_valid_tokens),
    .busy_o(busy),
    .done_o(done),
    .error_o(error),
    .error_status_o(error_status),
    .submitted_count_o(submitted_count),
    .completed_count_o(completed_count),
    .mif_req_valid_o(mif_req_valid),
    .mif_req_ready_i(mif_req_ready),
    .mif_req_write_o(mif_req_write),
    .mif_req_addr_o(mif_req_addr),
    .mif_req_wdata_o(mif_req_wdata),
    .mif_req_wstrb_o(mif_req_wstrb),
    .mif_req_burst_len_o(mif_req_burst_len),
    .mif_rsp_valid_i(mif_rsp_valid),
    .mif_rsp_ready_o(mif_rsp_ready),
    .mif_rsp_rdata_i(mif_rsp_rdata),
    .mif_rsp_status_i(mif_rsp_status),
    .cmd_valid_o(cmd_valid),
    .cmd_ready_i(cmd_ready),
    .cmd_data_o(cmd_data),
    .cmd_first_o(cmd_first),
    .cmd_last_o(cmd_last),
    .cmd_rsp_valid_i(cmd_rsp_valid),
    .cmd_rsp_ready_o(cmd_rsp_ready),
    .cmd_rsp_data_i(cmd_rsp_data),
    .completion_valid_i(completion_valid),
    .completion_ready_o(completion_ready),
    .completion_command_id_i(completion_command_id),
    .completion_status_i(completion_status),
    .task_ack_valid_o(task_ack_valid),
    .task_ack_command_id_o(task_ack_command_id),
    .task_ack_ready_i(task_ack_ready)
  );

  assign mif_req_ready = !memory_pending_q;
  assign cmd_ready = 1'b1;
  assign task_ack_ready = 1'b1;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      memory_pending_q <= 1'b0;
      memory_beat_index_q <= 5'd0;
      memory_beats_remaining_q <= 5'd0;
      memory_base_command_q <= 11'd0;
      memory_base_addr_q <= 0;
      memory_request_count_q <= 32'd0;
      memory_read_beats_q <= 0;
      double_push_cycles_q <= 0;
      mif_rsp_valid <= 1'b0;
      mif_rsp_rdata <= 64'd0;
      mif_rsp_status <= NPU_MEM_OK;
    end else begin
      if(dut.fetch_push_count==2)double_push_cycles_q<=double_push_cycles_q+1'b1;
      if (mif_rsp_valid && mif_rsp_ready) begin
        memory_read_beats_q<=memory_read_beats_q+1'b1;
        if (memory_beats_remaining_q == 1) begin
          mif_rsp_valid <= 1'b0;
          memory_pending_q <= 1'b0;
          memory_beat_index_q <= 5'd0;
          memory_beats_remaining_q <= 5'd0;
        end else begin
          memory_beat_index_q <= memory_beat_index_q + 1'b1;
          memory_beats_remaining_q <= memory_beats_remaining_q - 1'b1;
          mif_rsp_rdata <= memory_word(memory_base_addr_q+48'((integer'(memory_beat_index_q)+1)*MIF_BYTES));
          mif_rsp_status <= memory_status(memory_base_addr_q+48'((integer'(memory_beat_index_q)+1)*MIF_BYTES));
        end
      end
      if (mif_req_valid && mif_req_ready) begin
        if (mif_req_write || (mif_req_wdata != 0) ||
            (mif_req_wstrb != 0) || (MIF_DATA_W==64 && !mif_req_burst_len[0]) ||
            (mif_req_burst_len > 15) ||
            (mif_req_addr < PROGRAM_BASE) ||
            ((mif_req_addr & 48'(MIF_BYTES-1)) != 0) ||
            ({1'b0, mif_req_addr[11:0]} +
             ({5'd0, mif_req_burst_len} + 1'b1) * MIF_BYTES > 4096)) begin
          $fatal(1, "invalid program MIF request");
        end
        memory_base_command_q <=
          11'((mif_req_addr - PROGRAM_BASE) >> 4);
        memory_base_addr_q <= mif_req_addr;
        memory_request_count_q <= memory_request_count_q + 1'b1;
        memory_pending_q <= 1'b1;
        memory_beat_index_q <= 5'd0;
        memory_beats_remaining_q <= 5'(mif_req_burst_len + 1'b1);
        mif_rsp_valid <= 1'b1;
        mif_rsp_rdata <= memory_word(mif_req_addr);
        mif_rsp_status <= memory_status(mif_req_addr);
      end
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      captured_low_q <= 64'd0;
      response_pending_q <= 1'b0;
      response_id_q <= 12'd0;
      response_index_q <= 32'd0;
      accepted_count_q <= 32'd0;
      cmd_rsp_valid <= 1'b0;
      cmd_rsp_data <= 64'd0;
      accepted_write_q <= 32'd0;
    end else begin
      if (cmd_rsp_valid && cmd_rsp_ready) begin
        cmd_rsp_valid <= 1'b0;
        response_pending_q <= 1'b0;
        response_index_q <= response_index_q + 1'b1;
        if (cmd_rsp_data[19:12] == NPU_STATUS_SUCCESS) begin
          accepted_ids[accepted_write_q[4:0]] <= response_id_q;
          accepted_write_q <= accepted_write_q + 1'b1;
          accepted_count_q <= accepted_count_q + 1'b1;
        end
      end
      if (cmd_valid && cmd_ready) begin
        if (cmd_first && !cmd_last) begin
          captured_low_q <= cmd_data;
        end else if (!cmd_first && cmd_last && !response_pending_q) begin
          if ((program_addr == PROGRAM_BASE) &&
              (response_index_q == REARM_INDEX) &&
              (ack_count_q != REARM_INDEX)) begin
            $fatal(1, "EVENT_REARM was submitted before older tasks drained");
          end
          if ((program_addr == PROGRAM_BASE) &&
              (response_index_q > REARM_INDEX) &&
              (ack_count_q <= REARM_INDEX)) begin
            $fatal(1, "command crossed an incomplete EVENT_REARM barrier");
          end
          if ((program_addr == PROGRAM_BASE) &&
              (response_index_q == KV_WINDOW_INDEX) &&
              (ack_count_q != KV_WINDOW_INDEX)) begin
            $fatal(1, "SET_KV_WINDOW was submitted before older tasks drained");
          end
          if ((program_addr == PROGRAM_BASE) &&
              (response_index_q > KV_WINDOW_INDEX) &&
              (ack_count_q <= KV_WINDOW_INDEX)) begin
            $fatal(1, "command crossed an incomplete SET_KV_WINDOW barrier");
          end
          if (!loop_patch_expectation && (!patch_expectation || response_index_q != 0) &&
              (captured_low_q !=
               command_memory[expected_command_index][63:0] ||
               cmd_data != command_memory[expected_command_index][127:64])) begin
            $fatal(1, "sequencer changed a fetched command");
          end
          if (patch_expectation && response_index_q == 0 &&
              (captured_low_q != patch_expected_low ||
               cmd_data != patch_expected_high)) begin
            $fatal(1, "context patch produced the wrong AREF");
          end
          if (loop_patch_expectation && response_index_q < 512) begin
            logic [127:0] expected_loop_command;
            int unsigned chunk, valid_length;
            chunk = response_index_q / 2;
            if (!response_index_q[0]) begin
              expected_loop_command = command_memory[2];
              expected_loop_command[47:24] = 24'h100 + 24'(chunk*128*8);
            end else begin
              expected_loop_command = command_memory[4];
              valid_length = runtime_valid_tokens - chunk*128;
              if(valid_length>128) valid_length=128;
              expected_loop_command[6:0] = 7'(valid_length-1);
              if(chunk!=0) expected_loop_command[18:17]=2'd1;
            end
            if ({cmd_data,captured_low_q} !== expected_loop_command)
              $fatal(1,"32K loop patch mismatch response=%0d expected=%h actual=%h",response_index_q,expected_loop_command,{cmd_data,captured_low_q});
          end
          response_pending_q <= 1'b1;
          response_id_q <= {2'd0, cmd_data[57:48]};
          cmd_rsp_valid <= 1'b1;
          cmd_rsp_data <= 64'd0;
          cmd_rsp_data[11:0] <= {2'd0, cmd_data[57:48]};
          cmd_rsp_data[19:12] <=
            response_error_enable &&
            (response_index_q == response_error_command)
              ? NPU_STATUS_BAD_DESC : NPU_STATUS_SUCCESS;
          cmd_rsp_data[27:20] <= 8'd7;
        end else begin
          $fatal(1, "invalid command beat framing");
        end
      end
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      completed_read_q <= 32'd0;
      completion_pending_q <= 1'b0;
      completion_valid <= 1'b0;
      completion_command_id <= 12'd0;
      completion_status <= NPU_STATUS_SUCCESS;
      ack_count_q <= 32'd0;
      max_outstanding_q <= 32'd0;
      consumed_completion_id_q <= 12'd0;
    end else begin
      if (32'(dut.outstanding_q) > max_outstanding_q) begin
        max_outstanding_q <= 32'(dut.outstanding_q);
      end
      if (task_ack_valid && task_ack_ready) begin
        if (task_ack_command_id != consumed_completion_id_q) begin
          $fatal(1, "completion ACK did not match the task");
        end
        ack_count_q <= ack_count_q + 1'b1;
      end
      if (completion_valid && completion_ready) begin
        consumed_completion_id_q <= completion_command_id;
        completion_valid <= 1'b0;
        completion_pending_q <= 1'b0;
        completed_read_q <= completed_read_q + 1'b1;
      end
      if (!completion_pending_q && release_completions &&
          (completed_read_q < accepted_write_q)) begin
        completion_pending_q <= 1'b1;
        completion_valid <= 1'b1;
        completion_command_id <= accepted_ids[completed_read_q[4:0]];
        completion_status <=
          completion_error_enable && (completed_read_q == 0)
            ? NPU_STATUS_BUS_DECERR : NPU_STATUS_SUCCESS;
      end
    end
  end

  task automatic pulse_reset;
    begin
      reset_n = 1'b0;
      repeat (4) @(posedge clk);
      @(negedge clk);
      reset_n = 1'b1;
    end
  endtask

  task automatic launch(
    input logic [47:0] address,
    input logic [31:0] count
  );
    begin
      @(negedge clk);
      program_addr = address;
      command_count = count;
      start = 1'b1;
      @(negedge clk);
      start = 1'b0;
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    abort = 1'b0;
    start = 1'b0;
    clear = 1'b0;
    program_addr = PROGRAM_BASE;
    command_count = PROGRAM_COMMANDS;
    runtime_position = 32'd0;
    runtime_valid_tokens = 32'd1;
    memory_error_enable = 1'b0;
    memory_error_command = 11'd0;
    response_error_enable = 1'b0;
    response_error_command = 32'd0;
    release_completions = 1'b0;
    completion_error_enable = 1'b0;
    patch_expectation = 1'b0;
    patch_expected_low = 64'd0;
    patch_expected_high = 64'd0;
    for (int unsigned index = 0; index < PROGRAM_COMMANDS; index++) begin
      command_memory[index] = make_nop(10'(index + 1));
    end
    command_memory[REARM_INDEX] = make_event_rearm(10'(REARM_INDEX + 1));
    command_memory[KV_WINDOW_INDEX] = make_kv_window(
      10'(KV_WINDOW_INDEX + 1), 8'h81
    );

    pulse_reset();
    launch(PROGRAM_BASE, PROGRAM_COMMANDS);
    wait (submitted_count == WINDOW);
    repeat (20) @(posedge clk);
    if (!busy || done || error || completed_count != 0 ||
        submitted_count != WINDOW || memory_request_count_q != 2 ||
        dut.fetched_count_q != 16 ||
        max_outstanding_q != WINDOW) begin
      $fatal(1,
        "sequencer window mismatch busy=%0d done=%0d error=%0d completed=%0d submitted=%0d requests=%0d max=%0d state=%0d",
        busy, done, error, completed_count, submitted_count,
        memory_request_count_q, max_outstanding_q, dut.state_q);
    end
    release_completions = 1'b1;
    wait (done);
    if (busy || error || (submitted_count != PROGRAM_COMMANDS) ||
        (completed_count != PROGRAM_COMMANDS) ||
        (accepted_count_q != PROGRAM_COMMANDS) ||
        (ack_count_q != PROGRAM_COMMANDS) ||
        (memory_request_count_q !=
         ((PROGRAM_COMMANDS + 7) / 8))) begin
      $fatal(1, "successful program counters/status are incorrect");
    end
    if(memory_read_beats_q != PROGRAM_COMMANDS*128/MIF_DATA_W ||
       (MIF_DATA_W==256 && double_push_cycles_q==0))
      $fatal(1,"fetch width not used");
    $display("FETCH_NATIVE_WIDTH_PASS bits=%0d commands=%0d physical_beats=%0d dual_write_cycles=%0d",
      MIF_DATA_W,PROGRAM_COMMANDS,memory_read_beats_q,double_push_cycles_q);
    @(negedge clk);
    clear = 1'b1;
    @(negedge clk);
    clear = 1'b0;
    if (done || error) begin
      $fatal(1, "clear did not reset sticky program status");
    end

    /* A short tail beginning at the last cmd128 slot of a page must issue a
     * one-command burst followed by one eight-command burst. */
    pulse_reset();
    release_completions = 1'b1;
    launch(PROGRAM_BASE + 48'd4080, 9);
    wait (done);
    if (error || submitted_count != 9 || completed_count != 9 ||
        memory_request_count_q != 2) begin
      $fatal(1, "tail/4KiB burst split is incorrect");
    end

    pulse_reset();
    launch(PROGRAM_BASE + 48'd8, 1);
    if (!done || !error || error_status != NPU_STATUS_ADDR_FAULT || busy) begin
      $fatal(1, "unaligned program was not rejected");
    end

    pulse_reset();
    fork
      begin
        launch(PROGRAM_BASE, 8);
      end
      begin
        wait (mif_req_valid && mif_req_ready);
        @(negedge clk);
        abort = 1'b1;
        @(negedge clk);
        abort = 1'b0;
      end
    join
    wait (done);
    if (!error || error_status != NPU_STATUS_ABORTED || busy ||
        memory_pending_q) begin
      $fatal(1, "abort did not drain an in-flight MIF burst");
    end

    pulse_reset();
    release_completions=1;
    fork
      begin launch(PROGRAM_BASE,8);end
      begin
        wait(dut.state_q==npu_program_sequencer_pkg::SEQ_SEND_HIGH);
        @(negedge clk);abort=1;
        @(negedge clk);abort=0;
      end
    join
    wait(done);
    if(!error || error_status!=NPU_STATUS_ABORTED || submitted_count!=1 ||
       completed_count!=1 || ack_count_q!=1 || response_pending_q || memory_pending_q)
      $fatal(1,"abort stranded a partially submitted cmd128");

    pulse_reset();
    memory_error_enable = 1'b1;
    memory_error_command = 11'd3;
    launch(PROGRAM_BASE, 8);
    wait (done);
    if (!error || error_status != NPU_STATUS_BUS_SLVERR ||
        submitted_count > memory_error_command ||
        completed_count != submitted_count || memory_pending_q) begin
      $fatal(1, "MIF failure was not drained and reported");
    end
    memory_error_enable = 1'b0;

    pulse_reset();
    response_error_enable = 1'b1;
    launch(PROGRAM_BASE, 1);
    wait (done);
    if (!error || error_status != NPU_STATUS_BAD_DESC ||
        submitted_count != 0) begin
      $fatal(1, "command admission failure was not reported");
    end
    response_error_enable = 1'b0;

    pulse_reset();
    completion_error_enable = 1'b1;
    release_completions = 1'b1;
    launch(PROGRAM_BASE, 1);
    wait (done);
    if (!error || error_status != NPU_STATUS_BUS_DECERR ||
        submitted_count != 1 || completed_count != 1 || ack_count_q != 1) begin
      $fatal(1, "task completion failure was not ACKed and reported");
    end

    /* Exercise the exact collision that previously stranded drain mode: an
     * external abort arrives on the cycle that the last completion is
     * consumed.  The completion count and its pending ACK must both survive
     * the state transition. */
    completion_error_enable = 1'b0;
    release_completions = 1'b0;
    pulse_reset();
    launch(PROGRAM_BASE, 1);
    wait (accepted_count_q == 1);
    release_completions = 1'b1;
    wait (completion_valid);
    @(negedge clk);
    abort = 1'b1;
    @(negedge clk);
    abort = 1'b0;
    wait (done);
    if (!error || error_status != NPU_STATUS_ABORTED || busy ||
        submitted_count != 1 || completed_count != 1 || ack_count_q != 1 ||
        dut.outstanding_q != 0 || dut.ack_pending_q) begin
      $fatal(1, "completion/abort collision did not drain the final task");
    end

    /* The launch-time context selects active blocks inside one reusable
     * max-context command image.  Guards themselves are never submitted to
     * the command frontend and skipped command IDs never become visible. */
    pulse_reset();
    release_completions = 1'b1;
    runtime_position = 32'd7;
    runtime_valid_tokens = 32'd8;
    command_memory[0] = make_context_guard(10'd1, 2'd0, 32'd16, 16'd3);
    command_memory[1] = make_nop(10'd2);
    command_memory[2] = make_nop(10'd3);
    command_memory[3] = make_nop(10'd4);
    command_memory[4] = make_nop(10'd5);
    launch(PROGRAM_BASE, 5);
    wait (done);
    if (error || submitted_count != 1 || completed_count != 1 ||
        accepted_count_q != 1 || accepted_ids[0] != 12'd5 ||
        dut.processed_count_q != 5) begin
      $fatal(1, "valid-token context guard did not skip its inactive tile");
    end

    pulse_reset();
    release_completions = 1'b1;
    runtime_position = 32'd16;
    runtime_valid_tokens = 32'd17;
    launch(PROGRAM_BASE, 5);
    wait (done);
    if (error || submitted_count != 4 || completed_count != 4 ||
        accepted_count_q != 4 || accepted_ids[0] != 12'd2 ||
        accepted_ids[3] != 12'd5 || dut.processed_count_q != 5) begin
      $fatal(1, "valid-token context guard skipped an active tile");
    end

    /* A patch record is consumed by the sequencer and the following command
     * is dispatched with only its 24-bit AREF offset relocated. */
    pulse_reset();
    release_completions = 1'b1;
    patch_expectation = 1'b1;
    runtime_position = 32'd3;
    runtime_valid_tokens = 32'd4;
    command_memory[0] = make_context_patch(
      10'd1, 2'd0, 8'd15, 16'd512, 22'sd0);
    command_memory[1] = make_nop(10'd2);
    command_memory[1][127:122] = 6'd12;
    command_memory[1][75:64] = 12'ha00;
    command_memory[1][63:52] = 12'h100;
    patch_expected_low = command_memory[1][63:0];
    patch_expected_high = command_memory[1][127:64];
    patch_expected_low = (patch_expected_low & ~64'hfff0_0000_0000_0000) |
                         (64'h700 << 52);
    launch(PROGRAM_BASE, 2);
    wait (done);
    if (error || submitted_count != 1 || completed_count != 1 ||
        accepted_count_q != 1 || dut.processed_count_q != 2) begin
      $fatal(1, "context patch command was not dispatched");
    end
    patch_expectation = 1'b0;

    /* A signed chunk bias relocates the same command graph to the previous
     * 128-token KV tile.  The effective position is formed before the ring
     * mask, so position 128 with bias -128 addresses offset zero. */
    pulse_reset();
    release_completions = 1'b1;
    patch_expectation = 1'b1;
    runtime_position = 32'd128;
    runtime_valid_tokens = 32'd129;
    command_memory[0] = make_context_patch(
      10'd1, 2'd0, 8'd15, 16'd512, -22'sd128);
    command_memory[1] = make_nop(10'd2);
    command_memory[1][127:122] = 6'd12;
    command_memory[1][75:64] = 12'ha00;
    command_memory[1][63:52] = 12'h100;
    patch_expected_low = command_memory[1][63:0];
    patch_expected_high = command_memory[1][127:64];
    launch(PROGRAM_BASE, 2);
    wait (done);
    if (error || submitted_count != 1 || completed_count != 1 ||
        accepted_count_q != 1 || dut.processed_count_q != 2) begin
      $fatal(1, "signed context patch command was not dispatched");
    end
    patch_expectation = 1'b0;

    /* A valid-length patch uses the launch token count rather than an AREF
     * address.  Position 129 is the second token in a static eight-token
     * online chunk when the patch bias is -128, so metadata [6:0] becomes 1
     * (valid_length-1).
     */
    pulse_reset();
    release_completions = 1'b1;
    patch_expectation = 1'b1;
    runtime_position = 32'd129;
    runtime_valid_tokens = 32'd130;
    command_memory[0] = make_context_patch(
      10'd1, 2'd2, 8'd0, 16'd0, -22'sd128);
    command_memory[1] = make_nop(10'd2);
    command_memory[1][127:122] = 6'd49;
    command_memory[1][26:19] = 8'd7;
    command_memory[1][81:80] = NPU_DTYPE_INT16;
    command_memory[1][6:0] = 7'd7;
    patch_expected_low = command_memory[1][63:0];
    patch_expected_high = command_memory[1][127:64];
    patch_expected_low[6:0] = 7'd1;
    launch(PROGRAM_BASE, 2);
    wait (done);
    if (error || submitted_count != 1 || completed_count != 1 ||
        accepted_count_q != 1 || dut.processed_count_q != 2) begin
      $fatal(1, "online valid-length context patch was not dispatched");
    end
    patch_expectation = 1'b0;

    /* A large inactive body must be skipped by moving the DDR cursor rather
     * than fetching every command through the 16-entry FIFO.  The first
     * burst contains the guard and a prefix of its body; after the guard is
     * consumed the next request should begin at command 33. */
    pulse_reset();
    release_completions = 1'b1;
    runtime_position = 32'd0;
    runtime_valid_tokens = 32'd1;
    command_memory[0] = make_context_guard(
      10'd1, 2'd0, 32'd64, 16'd32);
    for (int unsigned index = 1; index < 33; index++) begin
      command_memory[index] = make_nop(10'(index + 1));
    end
    command_memory[33] = make_nop(10'd34);
    launch(PROGRAM_BASE, 34);
    wait (done);
    if (error || submitted_count != 1 || completed_count != 1 ||
        accepted_count_q != 1 || accepted_ids[0] != 12'd34 ||
        dut.processed_count_q != 34 || memory_request_count_q != 2 ||
        dut.cursor_q != PROGRAM_BASE + 48'd544) begin
      $fatal(1,
        "large context guard did not jump cursor submitted=%0d completed=%0d accepted=%0d id=%0d processed=%0d requests=%0d cursor=%h",
        submitted_count, completed_count, accepted_count_q, accepted_ids[0],
        dut.processed_count_q, memory_request_count_q, dut.cursor_q);
    end

    /* One physical two-command body serves all runtime chunks.  A 257-token
     * launch requires three passes, then execution continues after END. */
    pulse_reset();
    release_completions = 1'b1;
    runtime_position = 32'd256;
    runtime_valid_tokens = 32'd257;
    command_memory[0] = make_context_loop_begin(16'd2, 8'd7);
    command_memory[1] = make_nop(10'd2);
    command_memory[2] = make_nop(10'd3);
    command_memory[3] = make_context_loop_end();
    command_memory[4] = make_nop(10'd5);
    launch(PROGRAM_BASE, 5);
    wait (done);
    if (error || submitted_count != 7 || completed_count != 7 ||
        accepted_count_q != 7 || accepted_ids[0] != 12'd2 ||
        accepted_ids[1] != 12'd3 || accepted_ids[2] != 12'd2 ||
        accepted_ids[5] != 12'd3 || accepted_ids[6] != 12'd5 ||
        dut.loop_active_q || dut.processed_count_q != 5) begin
      $fatal(1,
        "fixed context loop failed error=%0d submitted=%0d completed=%0d accepted=%0d processed=%0d iteration=%0d",
        error, submitted_count, completed_count, accepted_count_q,
        dut.processed_count_q, dut.loop_iteration_q);
    end

    for(int context_case=0;context_case<2;context_case++)begin
      pulse_reset();
      release_completions=1;
      loop_patch_expectation=1;
      runtime_valid_tokens=32768-context_case;
      runtime_position=runtime_valid_tokens-1;
      command_memory[0]=make_context_loop_begin(16'd4,8'd7);
      command_memory[1]=make_context_patch(10'd2,2'd1,8'h92,16'd8,22'sd0);
      command_memory[2]=make_nop(10'd3);
      command_memory[2][47:24]=24'h100;
      command_memory[3]=make_context_patch(10'd4,2'd2,8'h80,16'd0,22'sd0);
      command_memory[4]=make_nop(10'd5);
      command_memory[4][127:122]=6'd49;
      command_memory[4][26:19]=8'd127;
      command_memory[4][81:80]=NPU_DTYPE_INT16;
      command_memory[4][6:0]=7'd127;
      command_memory[5]=make_context_loop_end();
      command_memory[6]=make_nop(10'd7);
      launch(PROGRAM_BASE,7);
      wait(done);
      if(error || submitted_count!=513 || completed_count!=513 || accepted_count_q!=513 || dut.processed_count_q!=7 || dut.loop_active_q)
        $fatal(1,"32K patch loop incomplete context=%0d error=%0d submitted=%0d completed=%0d",runtime_valid_tokens,error,submitted_count,completed_count);
      $display("SEQ_LOOP_PATCH_PASS context=%0d submitted=%0d",runtime_valid_tokens,submitted_count);
      loop_patch_expectation=0;
    end

    // 32K KV 环回边界防护测试 1：恰好贴合 16 MiB 单层 KV 窗口末尾（32640*512 + 65536 == 16 MiB）应放行。
    pulse_reset();
    release_completions = 1'b1;
    patch_expectation = 1'b1;
    runtime_position = 32'd32640;
    runtime_valid_tokens = 32'd32768;
    command_memory[0] = make_context_patch(10'd1, 2'd0, 8'd15, 16'd512, 22'sd0);
    command_memory[1] = make_nop(10'd2);
    command_memory[1][127:122] = 6'd5;            // DMA_COPY_1D
    command_memory[1][81:80] = NPU_DTYPE_INT8;    // src_dtype = INT8
    command_memory[1][79:76] = 4'h9;              // KV region selector
    command_memory[1][75:64] = 12'h000;           // src_aref offset[23:12] = 0
    command_memory[1][63:52] = 12'h000;           // src_aref offset[11:0]  = 0
    command_memory[1][23:4]  = 20'd65536;         // 128 * 512 B = 65536 B
    command_memory[1][3:2]   = NPU_DTYPE_INT8;
    patch_expected_low = command_memory[1][63:0];
    patch_expected_high = command_memory[1][127:64];
    patch_expected_low[63:52] = 12'h000;
    patch_expected_high[11:0] = 12'hff0;          // 32640 * 512 = 0xff0000
    launch(PROGRAM_BASE, 2);
    wait (done);
    if (error || submitted_count != 1 || completed_count != 1 ||
        accepted_count_q != 1 || dut.processed_count_q != 2) begin
      $fatal(1, "32K KV exact-fit DMA patch unexpectedly failed error=%0d status=%0d",
        error, error_status);
    end
    patch_expectation = 1'b0;

    // 32K KV 环回边界防护测试 2：position >= 32768 环回后整块 65536 B DMA 跨越 16 MiB 窗口末尾（0xff0200 + 0x10000 > 16 MiB），必须 fail-closed 报 ADDR_FAULT。
    pulse_reset();
    release_completions = 1'b1;
    runtime_position = 32'd32768;
    runtime_valid_tokens = 32'd32768;
    command_memory[0] = make_context_patch(10'd1, 2'd0, 8'd15, 16'd512, -22'sd127);
    command_memory[1] = make_nop(10'd2);
    command_memory[1][127:122] = 6'd5;            // DMA_COPY_1D
    command_memory[1][81:80] = NPU_DTYPE_INT8;    // src_dtype = INT8
    command_memory[1][79:76] = 4'h9;
    command_memory[1][75:64] = 12'h000;
    command_memory[1][63:52] = 12'h000;
    command_memory[1][23:4]  = 20'd65536;         // 128 * 512 B = 65536 B
    command_memory[1][3:2]   = NPU_DTYPE_INT8;
    launch(PROGRAM_BASE, 2);
    wait (done);
    if (!error || error_status != NPU_STATUS_ADDR_FAULT ||
        submitted_count != 0 || completed_count != 0) begin
      $fatal(1, "32K KV wrap-around end-of-transfer overflow was not rejected error=%0d status=%0d submitted=%0d",
        error, error_status, submitted_count);
    end

    // 32K KV 环回边界防护测试 3：子窗口环回（wrap_log2=10, 512 KiB 环）内 DMA 末端跨环回边界，必须 fail-closed 报 ADDR_FAULT。
    pulse_reset();
    release_completions = 1'b1;
    runtime_position = 32'd1000;
    runtime_valid_tokens = 32'd1024;
    command_memory[0] = make_context_patch(10'd1, 2'd1, 8'd10, 16'd512, 22'sd0);
    command_memory[1] = make_nop(10'd2);
    command_memory[1][127:122] = 6'd5;            // DMA_COPY_1D
    command_memory[1][81:80] = NPU_DTYPE_INT16;
    command_memory[1][47:24] = 24'h000000;        // dst_aref offset = 0
    command_memory[1][23:4]  = 20'd32768;         // 32768 * 2 B = 65536 B
    command_memory[1][3:2]   = NPU_DTYPE_INT16;   // dst_dtype = INT16
    launch(PROGRAM_BASE, 2);
    wait (done);
    if (!error || error_status != NPU_STATUS_ADDR_FAULT ||
        submitted_count != 0 || completed_count != 0) begin
      $fatal(1, "sub-16MiB ring wrap-around DMA overflow was not rejected error=%0d status=%0d submitted=%0d",
        error, error_status, submitted_count);
    end
    $display("SEQ_KV_WRAP_BOUNDS_PASS exact_fit 32k_wrap_reject ring_wrap_reject");

    $display(
      "PASS: program sequencer window=%0d commands=%0d id_wraps=%0d",
      WINDOW, PROGRAM_COMMANDS, PROGRAM_COMMANDS / 1024
    );
    $finish;
  end

  initial begin
    #1000000;
    $fatal(1, "program sequencer timeout width=%0d state=%0d fetch=%0d buffered=%0d fetched=%0d submitted=%0d remaining=%0d beat=%0d requests=%0d",
      MIF_DATA_W,dut.state_q,dut.fetch_state_q,dut.buffer_count_q,dut.fetched_count_q,
      submitted_count,dut.fetch_beats_remaining_q,dut.fetch_beat_index_q,memory_request_count_q);
  end

  always @(posedge clk)if($test$plusargs("trace_fetch") && $time<4000 && reset_n)
    if((mif_req_valid && mif_req_ready) || (mif_rsp_valid && mif_rsp_ready) || cmd_valid)
      $display("FETCH_TRACE t=%0t state=%0d fetch=%0d request=%0d addr=%h len=%0d response=%0d data=%h push=%0d count=%0d issued=%0d command=%0d",
        $time,dut.state_q,dut.fetch_state_q,mif_req_valid && mif_req_ready,mif_req_addr,mif_req_burst_len,
        mif_rsp_valid && mif_rsp_ready,mif_rsp_rdata,dut.fetch_push_count,dut.buffer_count_q,
        submitted_count,cmd_valid);

endmodule
