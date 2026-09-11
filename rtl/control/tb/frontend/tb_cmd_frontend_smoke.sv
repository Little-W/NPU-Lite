module tb_cmd_frontend_smoke;
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;

  logic cmd_valid;
  logic cmd_ready;
  logic [63:0] cmd_data;
  logic cmd_first;
  logic cmd_last;
  logic cmd_rsp_valid;
  logic cmd_rsp_ready;
  logic [63:0] cmd_rsp_data;
  logic ts_cmd_valid;
  logic ts_cmd_ready;
  logic [127:0] ts_cmd;
  logic lookup_valid;
  logic lookup_ready;
  logic [9:0] lookup_id;
  logic lookup_rsp_valid;
  logic lookup_busy;
  logic lookup_pending_q;
  logic [9:0] expected_lookup_id;
  logic cfe_idle;
  logic cfe_error;
  logic cmd_accepted;
  int unsigned cfe_error_count;
  int unsigned cmd_accepted_count;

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

  npu_cmd_frontend u_cfe (
    .clk_i(clk),
    .reset_n(reset_n),
    .quiesce_i(1'b0),
    .axi_cmd_valid_i(cmd_valid),
    .axi_cmd_ready_o(cmd_ready),
    .axi_cmd_data_i(cmd_data),
    .axi_cmd_first_i(cmd_first),
    .axi_cmd_last_i(cmd_last),
    .axi_cmd_rsp_valid_o(cmd_rsp_valid),
    .axi_cmd_rsp_ready_i(cmd_rsp_ready),
    .axi_cmd_rsp_data_o(cmd_rsp_data),
    .ts_cmd_valid_o(ts_cmd_valid),
    .ts_cmd_ready_i(ts_cmd_ready),
    .ts_cmd_o(ts_cmd),
    .cmd_id_lookup_valid_o(lookup_valid),
    .cmd_id_lookup_ready_i(lookup_ready),
    .cmd_id_lookup_id_o(lookup_id),
    .cmd_id_lookup_rsp_valid_i(lookup_rsp_valid),
    .cmd_id_busy_i(lookup_busy),
    .cfe_idle_o(cfe_idle),
    .cfe_error_o(cfe_error),
    .cmd_accepted_o(cmd_accepted)
  );

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      lookup_pending_q <= 1'b0;
      lookup_rsp_valid <= 1'b0;
      lookup_busy      <= 1'b0;
    end else begin
      lookup_rsp_valid <= lookup_pending_q;
      lookup_pending_q <= lookup_valid && lookup_ready;
      if (lookup_valid && lookup_ready) begin
        if (lookup_id != expected_lookup_id) begin
          $fatal(1, "CFE lookup used the wrong command ID");
        end
        lookup_busy <= 1'b0;
      end
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cfe_error_count   <= 0;
      cmd_accepted_count <= 0;
    end else begin
      if (cfe_error) begin
        cfe_error_count <= cfe_error_count + 1;
      end
      if (cmd_accepted) begin
        cmd_accepted_count <= cmd_accepted_count + 1;
      end
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
    end else if (lookup_valid || lookup_rsp_valid || cmd_rsp_valid) begin
      $display("TRACE: t=%0t lookup_v=%0b lookup_rsp=%0b cmd_rsp=%0b state=%0d",
               $time, lookup_valid, lookup_rsp_valid, cmd_rsp_valid,
               u_cfe.state_q);
    end
  end

  task automatic check_cmd_response(
    input logic [11:0] expected_id,
    input logic [7:0] expected_status
  );
    begin
      if ((cmd_rsp_data[11:0] != expected_id)
          || (cmd_rsp_data[19:12] != expected_status)
          || (cmd_rsp_data[27:20] > 8'd8)
          || (cmd_rsp_data[63:28] != 36'd0)) begin
        $fatal(1, "CFE response fields are incorrect");
      end
    end
  endtask

  task automatic check_cmd_response_with_free(
    input logic [11:0] expected_id,
    input logic [7:0] expected_status,
    input logic [7:0] expected_free_entries
  );
    begin
      check_cmd_response(expected_id, expected_status);
      if (cmd_rsp_data[27:20] != expected_free_entries) begin
        $fatal(
          1,
          "CFE free-entry count mismatch: expected=%0d actual=%0d",
          expected_free_entries, cmd_rsp_data[27:20]
        );
      end
    end
  endtask

  task automatic send_cmd_beat(
    input logic [63:0] data,
    input logic first,
    input logic last
  );
    begin
      @(negedge clk);
      cmd_data  = data;
      cmd_first = first;
      cmd_last  = last;
      cmd_valid = 1'b1;
      while (!cmd_ready) @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      cmd_valid = 1'b0;
      cmd_data  = 64'd0;
      cmd_first = 1'b0;
      cmd_last  = 1'b0;
    end
  endtask

  task automatic submit_command(
    input logic [127:0] command,
    input logic [7:0] expected_status,
    input logic [7:0] expected_free_entries
  );
    begin
      expected_lookup_id = command[121:112];
      send_cmd_beat(command[63:0], 1'b1, 1'b0);
      send_cmd_beat(command[127:64], 1'b0, 1'b1);
      wait (cmd_rsp_valid);
      check_cmd_response_with_free(
        {2'd0, command[121:112]},
        expected_status,
        expected_free_entries
      );
      @(posedge clk);
    end
  endtask

  initial begin
    logic [63:0] low_word;
    logic [63:0] high_word;
    logic [127:0] command;
    logic [79:0] command_payload;
    logic [127:0] queued_commands [0:7];
    logic [127:0] simultaneous_commands [0:2];
    logic [127:0] replace_commands [0:1];
    logic [127:0] full_replace_command;
    logic [127:0] stalled_command;
    logic [63:0] held_response;

    clk            = 1'b0;
    reset_n        = 1'b0;
    cmd_valid      = 1'b0;
    cmd_data       = 64'd0;
    cmd_first      = 1'b0;
    cmd_last       = 1'b0;
    cmd_rsp_ready  = 1'b1;
    ts_cmd_ready   = 1'b0;
    lookup_ready   = 1'b1;
    expected_lookup_id = 10'h001;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    repeat (2) @(posedge clk);

    command_payload = {
      28'h000_0100, 28'h000_0200, 20'd4,
      NPU_DTYPE_INT8, 1'b0, 1'b0
    };
    command = make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, command_payload
    );
    low_word = command[63:0];
    high_word = command[127:64];

    send_cmd_beat(low_word, 1'b1, 1'b0);
    $display("INFO: CFE low beat accepted");
    repeat (3) begin
      @(posedge clk);
      if (ts_cmd_valid || cmd_rsp_valid) begin
        $fatal(1, "CFE exposed a partial 128-bit instruction");
      end
    end
    send_cmd_beat(high_word, 1'b0, 1'b1);
    $display("INFO: CFE high beat accepted");
    wait (cmd_rsp_valid);
    $display("INFO: CFE response observed");
    check_cmd_response(12'h001, NPU_STATUS_SUCCESS);
    wait (ts_cmd_valid);
    if (ts_cmd != {high_word, low_word}) begin
      $fatal(1, "CFE changed 128-bit instruction data");
    end
    ts_cmd_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;

    command = make_command(
      6'd5, 10'h3ff, NPU_DTYPE_INT8, command_payload
    );
    command[87:84] = 4'b1010;
    command[83:82] = 2'd2;
    if ((npu_cmd_command_id(command) != 12'h3ff) ||
        (npu_cmd_header_flags(command) != 12'h085) ||
        (npu_cmd_wait0(command) != NPU_EVENT_NONE) ||
        (npu_cmd_wait1(command) != NPU_EVENT_NONE) ||
        (npu_cmd_signal(command) != NPU_EVENT_NONE)) begin
      $fatal(1, "128-bit instruction header fields decode incorrectly");
    end
    expected_lookup_id = 10'h3ff;
    send_cmd_beat(command[63:0], 1'b1, 1'b0);
    send_cmd_beat(command[127:64], 1'b0, 1'b1);
    wait (cmd_rsp_valid);
    check_cmd_response(12'h3ff, NPU_STATUS_SUCCESS);
    wait (ts_cmd_valid);
    if (ts_cmd != command) begin
      $fatal(1, "CFE changed 128-bit instruction data");
    end
    ts_cmd_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;

    command = make_command(
      6'd5, 10'h0f0, NPU_DTYPE_INT8, command_payload
    );
    expected_lookup_id = 10'h0f0;
    cmd_rsp_ready = 1'b0;
    send_cmd_beat(command[63:0], 1'b1, 1'b0);
    send_cmd_beat(command[127:64], 1'b0, 1'b1);
    wait (cmd_rsp_valid);
    check_cmd_response_with_free(
      12'h0f0, NPU_STATUS_SUCCESS, 8'd7
    );
    held_response = cmd_rsp_data;
    wait (ts_cmd_valid);
    @(negedge clk);
    ts_cmd_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;
    repeat (3) begin
      @(posedge clk);
      if (!cmd_rsp_valid || (cmd_rsp_data != held_response)) begin
        $fatal(1, "CFE response changed while backpressured");
      end
    end
    @(negedge clk);
    cmd_rsp_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    if (cmd_rsp_valid) begin
      $fatal(1, "CFE response remained valid after its handshake");
    end

    for (int unsigned command_index = 0;
         command_index < 8;
         command_index++) begin
      queued_commands[command_index] = make_command(
        6'd5,
        10'(10'h100 + command_index),
        NPU_DTYPE_INT8,
        command_payload
      );
      submit_command(
        queued_commands[command_index],
        NPU_STATUS_SUCCESS,
        8'(7 - command_index)
      );

      if (command_index == 0) begin
        wait (ts_cmd_valid);
        stalled_command = ts_cmd;
        repeat (4) begin
          @(posedge clk);
          if (!ts_cmd_valid || (ts_cmd != stalled_command)) begin
            $fatal(1, "CFE output register changed while stalled");
          end
        end

        submit_command(
          queued_commands[0],
          NPU_STATUS_BAD_DESC,
          8'd7
        );
      end
    end

    command = make_command(
      6'd5, 10'h108, NPU_DTYPE_INT8, command_payload
    );
    submit_command(command, NPU_STATUS_BAD_DESC, 8'd0);
    if (!ts_cmd_valid || (ts_cmd != queued_commands[0])) begin
      $fatal(1, "CFE full FIFO changed the pending output command");
    end

    /*
     * Admit one command while a full ring is being drained.  The first two
     * old commands leave on consecutive cycles; the new command reuses the
     * first freed address and must appear after the six remaining commands.
     */
    full_replace_command = make_command(
      6'd5, 10'h109, NPU_DTYPE_INT8, command_payload
    );
    fork
      begin
        submit_command(
          full_replace_command, NPU_STATUS_SUCCESS, 8'd1
        );
      end
      begin
        wait ((u_cfe.state_q == 3'd3) && lookup_rsp_valid);
        @(negedge clk);
        if (!ts_cmd_valid || (ts_cmd != queued_commands[0])) begin
          $fatal(1, "CFE full-ring replacement lost the first command");
        end
        ts_cmd_ready = 1'b1;
        @(posedge clk);
        @(negedge clk);
        if (!ts_cmd_valid || (ts_cmd != queued_commands[1])) begin
          $fatal(1, "CFE full-ring replacement lost the second command");
        end
        @(posedge clk);
        @(negedge clk);
        ts_cmd_ready = 1'b0;
      end
    join

    if (!ts_cmd_valid || (ts_cmd != queued_commands[2])) begin
      $fatal(1, "CFE full-ring replacement prefetched the wrong command");
    end

    @(negedge clk);
    ts_cmd_ready = 1'b1;
    for (int unsigned command_index = 2;
         command_index < 9;
         command_index++) begin
      logic [127:0] expected_command;
      if (command_index < 8) begin
        expected_command = queued_commands[command_index];
      end else begin
        expected_command = full_replace_command;
      end
      if (!ts_cmd_valid
          || (ts_cmd != expected_command)) begin
        $fatal(
          1,
          "CFE full-ring order mismatch at command %0d",
          command_index
        );
      end
      @(posedge clk);
      @(negedge clk);
    end
    ts_cmd_ready = 1'b0;
    if (ts_cmd_valid) begin
      $fatal(1, "CFE output stayed valid after continuous dequeue");
    end

    simultaneous_commands[0] = make_command(
      6'd5, 10'h120, NPU_DTYPE_INT8, command_payload
    );
    simultaneous_commands[1] = make_command(
      6'd5, 10'h121, NPU_DTYPE_INT8, command_payload
    );
    simultaneous_commands[2] = make_command(
      6'd5, 10'h122, NPU_DTYPE_INT8, command_payload
    );
    submit_command(
      simultaneous_commands[0], NPU_STATUS_SUCCESS, 8'd7
    );
    submit_command(
      simultaneous_commands[1], NPU_STATUS_SUCCESS, 8'd6
    );

    fork
      begin
        submit_command(
          simultaneous_commands[2], NPU_STATUS_SUCCESS, 8'd6
        );
      end
      begin
        wait (u_cfe.state_q == 3'd4);
        @(negedge clk);
        if (!ts_cmd_valid
            || (ts_cmd != simultaneous_commands[0])) begin
          $fatal(1, "CFE lost the head command before paired transfer");
        end
        ts_cmd_ready = 1'b1;
        @(posedge clk);
        @(negedge clk);
        ts_cmd_ready = 1'b0;
      end
    join

    if (!ts_cmd_valid || (ts_cmd != simultaneous_commands[1])) begin
      $fatal(1, "CFE failed to prefetch during paired enqueue/dequeue");
    end
    @(negedge clk);
    ts_cmd_ready = 1'b1;
    if (!ts_cmd_valid || (ts_cmd != simultaneous_commands[1])) begin
      $fatal(1, "CFE returned the wrong first prefetched command");
    end
    @(posedge clk);
    @(negedge clk);
    if (!ts_cmd_valid || (ts_cmd != simultaneous_commands[2])) begin
      $fatal(1, "CFE returned the wrong command after paired transfer");
    end
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;
    if (ts_cmd_valid) begin
      $fatal(1, "CFE retained data after paired-transfer dequeue");
    end

    replace_commands[0] = make_command(
      6'd5, 10'h130, NPU_DTYPE_INT8, command_payload
    );
    replace_commands[1] = make_command(
      6'd5, 10'h131, NPU_DTYPE_INT8, command_payload
    );
    submit_command(replace_commands[0], NPU_STATUS_SUCCESS, 8'd7);
    fork
      begin
        submit_command(
          replace_commands[1], NPU_STATUS_SUCCESS, 8'd7
        );
      end
      begin
        wait (u_cfe.state_q == 3'd4);
        @(negedge clk);
        if (!ts_cmd_valid || (ts_cmd != replace_commands[0])) begin
          $fatal(1, "CFE head changed before output replacement");
        end
        ts_cmd_ready = 1'b1;
        @(posedge clk);
        @(negedge clk);
        ts_cmd_ready = 1'b0;
      end
    join
    if (!ts_cmd_valid || (ts_cmd != replace_commands[1])) begin
      $fatal(1, "CFE did not replace a consumed registered output");
    end
    @(negedge clk);
    ts_cmd_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;
    if (ts_cmd_valid) begin
      $fatal(1, "CFE output remained valid after replacement dequeue");
    end

    command_payload = {
      28'h800_0100, 16'h0010, 16'h0020, 8'd0, 12'd15
    };
    command = make_command(
      6'd11, 10'h03b, NPU_DTYPE_INT8, command_payload
    );
    submit_command(command, NPU_STATUS_SUCCESS, 8'd7);
    wait (ts_cmd_valid);
    if (ts_cmd != command)
      $fatal(1, "enabled opcode 11 changed before scheduler output");
    @(negedge clk);
    ts_cmd_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;

    command_payload = {
      16'h0010, 16'h0040, 16'h0020, 5'd0, 8'd1, 19'd0
    };
    command = make_command(
      6'd29, 10'h03c, NPU_DTYPE_INT16, command_payload
    );
    submit_command(command, NPU_STATUS_SUCCESS, 8'd7);
    wait (ts_cmd_valid);
    if (ts_cmd != command)
      $fatal(1, "enabled opcode 29 changed before scheduler output");
    @(negedge clk);
    ts_cmd_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;

    command_payload = {
      16'h0010, 16'h0000, 16'h0020, 5'd0, 8'd1, 19'd4
    };
    command = make_command(
      6'd31, 10'h03d, NPU_DTYPE_INT32, command_payload
    );
    submit_command(command, NPU_STATUS_SUCCESS, 8'd7);
    wait (ts_cmd_valid);
    if (ts_cmd != command)
      $fatal(1, "enabled I2F opcode changed before scheduler output");
    @(negedge clk);
    ts_cmd_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;

    /* Opcode 35 is the aligned DIRECT_GEMM form.  Submit a complete
     * instruction here so the command FIFO test covers the newly valid
     * Matrix opcode instead of treating it as an illegal encoding. */
    command_payload = {
      14'h040, 14'h080, 14'h0c0,
      6'd15, 6'd15, 9'd4, 17'd0
    };
    command = make_command(
      6'd35, 10'h03e, NPU_DTYPE_INT8, command_payload
    );
    expected_lookup_id = 10'h03e;
    send_cmd_beat(command[63:0], 1'b1, 1'b0);
    send_cmd_beat(command[127:64], 1'b0, 1'b1);
    wait (cmd_rsp_valid);
    check_cmd_response(12'h03e, NPU_STATUS_SUCCESS);
    wait (ts_cmd_valid);
    if (ts_cmd != command) begin
      $fatal(1, "DIRECT_GEMM changed while stored in the command FIFO");
    end
    @(negedge clk);
    ts_cmd_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    ts_cmd_ready = 1'b0;

    expected_lookup_id = 10'h001;
    send_cmd_beat(low_word, 1'b1, 1'b0);
    send_cmd_beat(high_word, 1'b1, 1'b0);
    wait (cmd_rsp_valid);
    $display("INFO: malformed CFE response observed");
    check_cmd_response(12'h001, NPU_STATUS_BAD_DESC);
    if (ts_cmd_valid) begin
      $fatal(1, "malformed CMD reached the scheduler output");
    end
    @(posedge clk);

    command = make_command(
      6'd5, 10'h001, NPU_DTYPE_INT8, command_payload
    );
    low_word = command[63:0];
    send_cmd_beat(low_word, 1'b1, 1'b0);
    wait (cmd_rsp_valid);
    check_cmd_response(12'h001, NPU_STATUS_TIMEOUT);
    if (ts_cmd_valid) begin
      $fatal(1, "timed-out CMD reached the scheduler output");
    end
    @(posedge clk);

    @(negedge clk);

    if (!cfe_idle || (cmd_accepted_count != 21)
        || (cfe_error_count != 4)) begin
      $fatal(
        1,
        "CFE state/count error: cfe_idle=%0b accepted=%0d errors=%0d",
        cfe_idle, cmd_accepted_count, cfe_error_count
      );
    end

    $display(
      "PASS: CFE BRAM prefetch, full-ring, atomic, opcode, and timeout checks"
    );
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "smoke test timeout");
  end

endmodule
