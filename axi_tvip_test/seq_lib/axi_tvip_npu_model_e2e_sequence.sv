class axi_tvip_npu_model_e2e_sequence
    extends axi_tvip_npu_single_core_sequence;
  localparam int unsigned MAX_COMMANDS = 256;
  localparam int unsigned MAX_BATCHES = 64;
  localparam int unsigned MAX_EXPECTED_BYTES = 65536;
  localparam int unsigned MAX_TRACE_POINTS = 128;
  localparam int unsigned MAX_TRACE_EXPECTED_BYTES = 65536;
  localparam int unsigned METADATA_WORDS = 128;
  localparam bit [63:0] METADATA_MAGIC = 64'h4e50_554d_4f44_4c31;
  localparam bit [63:0] METADATA_VERSION = 64'd4;
  localparam bit [63:0] RUNTIME_CONFIG_MAGIC =
      64'h4e50_5543_4647_3100;

  string model_kind;
  string artifact_dir;

  bit [127:0] fixture_commands [0:MAX_COMMANDS-1];
  bit [7:0] fixture_batch_sizes [0:MAX_BATCHES-1];
  bit [7:0] expected_bytes [0:MAX_EXPECTED_BYTES-1];
  bit [63:0] l1_trace_points [0:MAX_TRACE_POINTS-1];
  bit [7:0] l1_trace_expected_bytes
      [0:MAX_TRACE_EXPECTED_BYTES-1];
  bit [63:0] metadata [0:METADATA_WORDS-1];
  bit [63:0] runtime_address_config [0:7];
  bit model_failed;
  int unsigned warning_count_at_start;
  int unsigned error_count_at_start;

  `uvm_object_utils(axi_tvip_npu_model_e2e_sequence)

  function new(string name = "axi_tvip_npu_model_e2e_sequence");
    super.new(name);
  endfunction

  function automatic string artifact_path(input string filename);
    return {artifact_dir, "/", filename};
  endfunction

  function automatic bit opcode_legal(input bit [5:0] opcode);
    return (opcode <= 6'd34) &&
           (opcode != 6'd11) &&
           (opcode != 6'd29) &&
           (opcode != 6'd31);
  endfunction

  task body();
    warning_count_at_start =
      uvm_report_server::get_server().get_severity_count(UVM_WARNING);
    error_count_at_start =
      uvm_report_server::get_server().get_severity_count(UVM_ERROR);
    model_failed = 1'b0;
    if ((axi_vif == null) || (system_vif == null)) begin
      `uvm_fatal(
        "NPU_MODEL",
        "AXI or single-core system virtual interface is null"
      )
    end
    if (model_kind == "") begin
      `uvm_fatal("NPU_MODEL", "model_kind is empty")
    end

    wait (axi_vif.areset_n === 1'b1);
    repeat (4) @(system_vif.monitor_cb);
    if (system_vif.monitor_cb.full_core_mode !== 1'b1) begin
      `uvm_fatal(
        "NPU_MODEL",
        "model testcase requires +NPU_SINGLE_CORE"
      )
    end

    if (!$value$plusargs(
          "NPU_MODEL_ARTIFACT_DIR=%s", artifact_dir
        )) begin
      artifact_dir = {
        "/home/yusen/opt/axi_tvip_test/generated_models/",
        model_kind
      };
    end

    next_axi_id = 8'h60;
    system_vif.system_memory_backpressure_enable = 1'b1;
    system_vif.clear_memory();
    foreach (command_words[index]) begin
      command_words[index] = 128'd0;
    end
    foreach (fixture_commands[index]) begin
      fixture_commands[index] = 128'd0;
    end
    foreach (fixture_batch_sizes[index]) begin
      fixture_batch_sizes[index] = 8'd0;
    end
    foreach (expected_bytes[index]) begin
      expected_bytes[index] = 8'd0;
    end
    foreach (l1_trace_points[index]) begin
      l1_trace_points[index] = 64'd0;
    end
    foreach (l1_trace_expected_bytes[index]) begin
      l1_trace_expected_bytes[index] = 8'd0;
    end
    foreach (metadata[index]) begin
      metadata[index] = 64'd0;
    end
    foreach (runtime_address_config[index]) begin
      runtime_address_config[index] = 64'd0;
    end

    load_artifacts();
    log_input_data();
    run_compiled_model();
    check_outputs();
    check_software_assist();
    check_axi_master_activity();
  endtask

  task automatic load_artifacts();
    int unsigned command_count;
    int unsigned expected_count;

    $readmemh(artifact_path("metadata.hex"), metadata);
    $readmemh(
      artifact_path("runtime_address_config.hex"),
      runtime_address_config
    );
    if (metadata[0] !== METADATA_MAGIC ||
        metadata[13] !== METADATA_VERSION) begin
      `uvm_fatal(
        "NPU_MODEL",
        $sformatf(
          "%s metadata header mismatch: magic=0x%016h version=%0d",
          model_kind,
          metadata[0],
          metadata[13]
        )
      )
    end

    command_count = int'(metadata[1]);
    expected_count = int'(metadata[3] + metadata[11]);
    if ((command_count == 0) || (command_count > MAX_COMMANDS) ||
        (metadata[2] == 0) || (metadata[2] > MAX_BATCHES) ||
        (expected_count == 0) ||
        (expected_count > MAX_EXPECTED_BYTES) ||
        (metadata[4] == 0) || (metadata[4] > 8) ||
        (metadata[7] > 8) ||
        (metadata[10] > 2) ||
        ((metadata[10] == 0) != (metadata[11] == 0)) ||
        (metadata[12] != metadata[3]) ||
        (metadata[14] == 0) ||
        (metadata[14] > MAX_TRACE_POINTS) ||
        (metadata[15] == 0) ||
        (metadata[15] > MAX_TRACE_EXPECTED_BYTES) ||
        (metadata[21] > metadata[22]) ||
        (|metadata[16][2:0]) || (|metadata[17][2:0]) ||
        (|metadata[18][2:0]) || (|metadata[19][2:0]) ||
        (|metadata[20][2:0]) || (|metadata[21][2:0]) ||
        (|metadata[22][2:0]) ||
        (metadata[16] < metadata[21]) ||
        (metadata[17] < metadata[21]) ||
        (metadata[18] < metadata[21]) ||
        (metadata[19] < metadata[21]) ||
        (metadata[20] < metadata[21]) ||
        (metadata[16] > metadata[22]) ||
        (metadata[17] > metadata[22]) ||
        (metadata[18] > metadata[22]) ||
        (metadata[19] > metadata[22]) ||
        (metadata[20] > metadata[22])) begin
      `uvm_fatal("NPU_MODEL", "artifact metadata exceeds UVM limits")
    end
    if ((metadata[23] < 8) || (metadata[23] > (1 << 20)) ||
        (|metadata[23][2:0]) || (metadata[28] > metadata[23])) begin
      `uvm_fatal("NPU_MODEL", "artifact L1 configuration is invalid")
    end
    if ((runtime_address_config[0] !== RUNTIME_CONFIG_MAGIC) ||
        (runtime_address_config[1] !== metadata[16]) ||
        (runtime_address_config[2] !== metadata[17]) ||
        (runtime_address_config[3] !== metadata[18]) ||
        (runtime_address_config[4] !== metadata[19]) ||
        (runtime_address_config[5] !== metadata[20]) ||
        (runtime_address_config[6] !== metadata[21]) ||
        (runtime_address_config[7] !== metadata[22])) begin
      `uvm_fatal(
        "NPU_MODEL",
        "metadata addresses differ from the generated C configuration"
      )
    end
    if ((model_kind == "finite_l1_exchange") &&
        ((metadata[23] != 256) ||
         (metadata[24] < 4) ||
         (metadata[25] < 2) ||
         (metadata[26] < 2) ||
         (metadata[27] < 2) ||
         (metadata[28] > metadata[23]))) begin
      `uvm_fatal(
        "NPU_MODEL",
        "finite-L1 compiler schedule lacks repeated data exchanges"
      )
    end

    $readmemh(
      artifact_path("commands.hex"),
      fixture_commands,
      0,
      command_count - 1
    );
    $readmemh(
      artifact_path("batches.hex"),
      fixture_batch_sizes,
      0,
      int'(metadata[2]) - 1
    );
    $readmemh(
      artifact_path("expected.hex"),
      expected_bytes,
      0,
      expected_count - 1
    );
    $readmemh(
      artifact_path("l1_trace_points.hex"),
      l1_trace_points,
      0,
      int'(metadata[14]) - 1
    );
    $readmemh(
      artifact_path("l1_trace_expected.hex"),
      l1_trace_expected_bytes,
      0,
      int'(metadata[15]) - 1
    );
    system_vif.load_memory_hex(artifact_path("system_init.hex"));

    for (int unsigned index = 0; index < command_count; index++) begin
      if (!opcode_legal(fixture_commands[index][127:122])) begin
        `uvm_fatal(
          "NPU_MODEL",
          $sformatf(
            "%s command[%0d] has illegal opcode %0d",
            model_kind,
            index,
            fixture_commands[index][127:122]
          )
        )
      end
    end

    `uvm_info(
      "NPU_MODEL",
      $sformatf(
        {"artifact model=%s commands=%0d batches=%0d weights=%0d ",
         "L1=%0d load/reload/spill=%0d/%0d/%0d reuse=%0d ",
         "system=0x%0h..0x%0h opcode=[127:122] ",
         "command_id=[121:112]"},
        model_kind,
        command_count,
        metadata[2],
        metadata[6],
        metadata[23],
        metadata[24],
        metadata[25],
        metadata[26],
        metadata[27],
        metadata[21],
        metadata[22]
      ),
      UVM_LOW
    )
  endtask

  task automatic log_input_data();
    int unsigned input_count;

    input_count = int'(metadata[7]);
    for (int unsigned input_index = 0;
         input_index < input_count;
         input_index++) begin
      longint unsigned address;
      int unsigned bytes;
      string values;

      address = metadata[96 + 2 * input_index];
      bytes = int'(metadata[97 + 2 * input_index]);
      values = "";
      for (int unsigned byte_index = 0;
           byte_index < bytes;
           byte_index++) begin
        values = {
          values,
          $sformatf(
            "%s%0d",
            byte_index == 0 ? "" : ",",
            $signed(
              system_vif.system_memory[
                int'(address + byte_index)
              ]
            )
          )
        };
      end
      `uvm_info(
        "NPU_MODEL",
        $sformatf(
          "%s input[%0d] addr=0x%0h bytes=%0d values=[%s]",
          model_kind,
          input_index,
          address,
          bytes,
          values
        ),
        UVM_LOW
      )
    end
  endtask

  task automatic run_compiled_model();
    int unsigned command_count;
    int unsigned batch_count;
    int unsigned command_offset;
    int unsigned trace_point_index;
    int unsigned trace_expected_offset;
    bit [63:0] fence_result;
    bit [63:0] csr_value;

    command_count = int'(metadata[1]);
    batch_count = int'(metadata[2]);
    command_offset = 0;
    trace_point_index = 0;
    trace_expected_offset = 0;

    write_word(64'h0000_0080, 64'd0);
    write_word(64'h0000_0088, metadata[22]);
    write_word(64'h0000_0058, metadata[16]);
    write_word(64'h0000_0060, metadata[17]);
    write_word(64'h0000_0068, metadata[18]);
    write_word(64'h0000_0070, metadata[19]);
    write_word(64'h0000_0078, metadata[20]);
    write_word(64'h0000_0080, metadata[21]);
    do_read(64'h0000_0058, csr_value);
    check_equal64("C-config input base", csr_value, metadata[16]);
    do_read(64'h0000_0060, csr_value);
    check_equal64("C-config weight base", csr_value, metadata[17]);
    do_read(64'h0000_0068, csr_value);
    check_equal64("C-config work base", csr_value, metadata[18]);
    do_read(64'h0000_0070, csr_value);
    check_equal64("C-config output base", csr_value, metadata[19]);
    do_read(64'h0000_0078, csr_value);
    check_equal64("C-config KV base", csr_value, metadata[20]);
    do_read(64'h0000_0080, csr_value);
    check_equal64("C-config AXI base", csr_value, metadata[21]);
    do_read(64'h0000_0088, csr_value);
    check_equal64("C-config AXI limit", csr_value, metadata[22]);
    write_word(64'h0000_0040, 64'h1);
    write_word(64'h0000_00f0, 64'h1);
    repeat (4) @(system_vif.monitor_cb);
    if (system_vif.monitor_cb.accept_new_cmd !== 1'b1) begin
      model_failed = 1'b1;
      `uvm_error(
        "NPU_MODEL",
        "NPU did not accept commands after CORE_CONTROL.START"
      )
    end

    for (int unsigned batch = 0; batch < batch_count; batch++) begin
      int unsigned batch_commands;

      batch_commands = int'(fixture_batch_sizes[batch]);
      if ((batch_commands == 0) || (batch_commands > 8) ||
          (command_offset + batch_commands > command_count)) begin
        `uvm_fatal(
          "NPU_MODEL",
          $sformatf("%s batch %0d has invalid size", model_kind, batch)
        )
      end

      for (int unsigned item = 0; item < batch_commands; item++) begin
        command_words[item] =
            fixture_commands[command_offset + item];
      end
      submit_commands(batch_commands);
      for (int unsigned item = 0; item < batch_commands; item++) begin
        read_command_response(
          {2'd0, fixture_commands[
            command_offset + item
          ][121:112]}
        );
      end

      ctl_request(2'd3, 64'hf, 64'd1000000, fence_result);
      if (fence_result[7:0] != 8'h00) begin
        model_failed = 1'b1;
        `uvm_error(
          "NPU_MODEL",
          $sformatf(
            "%s batch %0d FENCE status=0x%02h",
            model_kind,
            batch,
            fence_result[7:0]
          )
        )
      end
      check_l1_trace_for_batch(
        batch,
        trace_point_index,
        trace_expected_offset
      );

      for (int unsigned item = 0; item < batch_commands; item++) begin
        bit [11:0] command_id;
        bit [63:0] progress;

        command_id = {
          2'd0,
          fixture_commands[command_offset + item][121:112]
        };
        check_task_status(command_id, 8'h00);
        query_task(command_id, 3'd3, progress);
        `uvm_info(
          "NPU_MODEL",
          $sformatf(
            {"%s batch=%0d command_id=%0d opcode=%0d ",
             "wait0=%0d wait1=%0d signal=%0d progress=%0d"},
            model_kind,
            batch,
            command_id,
            fixture_commands[command_offset + item][127:122],
            fixture_commands[command_offset + item][111:104],
            fixture_commands[command_offset + item][103:96],
            fixture_commands[command_offset + item][95:88],
            progress
          ),
          UVM_LOW
        )
        acknowledge_task(command_id);
      end
      command_offset += batch_commands;
    end

    if (command_offset != command_count) begin
      `uvm_fatal("NPU_MODEL", "batch list does not cover all commands")
    end
    if (trace_point_index != metadata[14] ||
        trace_expected_offset != metadata[15]) begin
      `uvm_fatal("NPU_MODEL", "L1 trace list is not fully consumed")
    end
    repeat (4) @(system_vif.monitor_cb);
    if (system_vif.monitor_cb.core_idle !== 1'b1) begin
      model_failed = 1'b1;
      `uvm_error(
        "NPU_MODEL",
        "core did not become idle after task acknowledgements"
      )
    end
  endtask

  task automatic check_l1_trace_for_batch(
      input int unsigned batch,
      ref int unsigned trace_point_index,
      ref int unsigned trace_expected_offset
  );
    while (trace_point_index < metadata[14] &&
           l1_trace_points[trace_point_index][63:56] == batch[7:0]) begin
      bit [63:0] point;
      int unsigned command_id;
      int unsigned opcode;
      int unsigned address;
      int unsigned bytes;
      bit [63:0] current_word;
      longint unsigned current_word_address;
      string actual_values;
      string expected_values;
      bit point_failed;

      point = l1_trace_points[trace_point_index];
      command_id = int'(point[55:46]);
      opcode = int'(point[45:40]);
      address = int'(point[39:22]);
      bytes = int'(point[21:6]);
      current_word = 64'd0;
      current_word_address = 64'hffff_ffff_ffff_ffff;
      actual_values = "";
      expected_values = "";
      point_failed = 1'b0;

      if (bytes == 0 ||
          trace_expected_offset + bytes > metadata[15]) begin
        `uvm_fatal("NPU_MODEL", "invalid L1 trace point")
      end
      for (int unsigned byte_index = 0;
           byte_index < bytes;
           byte_index++) begin
        longint unsigned byte_address;
        longint unsigned word_address;
        int unsigned lane;
        bit [7:0] actual;
        bit [7:0] expected;

        byte_address = address + byte_index;
        word_address = byte_address & ~64'h7;
        lane = int'(byte_address[2:0]);
        if (word_address != current_word_address) begin
          l1_read_word(20'(word_address), current_word);
          current_word_address = word_address;
        end
        actual = current_word[lane*8 +: 8];
        expected =
          l1_trace_expected_bytes[trace_expected_offset + byte_index];
        if (byte_index < 32) begin
          actual_values = {
            actual_values,
            $sformatf(
              "%s%0d",
              byte_index == 0 ? "" : ",",
              $signed(actual)
            )
          };
          expected_values = {
            expected_values,
            $sformatf(
              "%s%0d",
              byte_index == 0 ? "" : ",",
              $signed(expected)
            )
          };
        end
        if (actual !== expected) begin
          point_failed = 1'b1;
          model_failed = 1'b1;
        end
      end
      if (bytes > 32) begin
        actual_values = {actual_values, ",..."};
        expected_values = {expected_values, ",..."};
      end
      `uvm_info(
        "NPU_MODEL_TRACE",
        $sformatf(
          {"batch=%0d command_id=%0d opcode=%0d l1_addr=0x%0h ",
           "bytes=%0d actual=[%s] expected=[%s] status=%s"},
          batch,
          command_id,
          opcode,
          address,
          bytes,
          actual_values,
          expected_values,
          point_failed ? "MISMATCH" : "MATCH"
        ),
        UVM_LOW
      )
      if (point_failed) begin
        `uvm_error(
          "NPU_MODEL_TRACE",
          $sformatf(
            {"L1 trace mismatch batch=%0d command_id=%0d ",
             "opcode=%0d addr=0x%0h bytes=%0d"},
            batch,
            command_id,
            opcode,
            address,
            bytes
          )
        )
      end
      trace_expected_offset += bytes;
      trace_point_index++;
    end
    if (trace_point_index < metadata[14] &&
        l1_trace_points[trace_point_index][63:56] < batch[7:0]) begin
      `uvm_fatal("NPU_MODEL", "L1 trace batches are not sorted")
    end
  endtask

  task automatic check_outputs();
    int unsigned output_count;
    int unsigned compared_bytes;

    output_count = int'(metadata[4]);
    compared_bytes = 0;
    for (int unsigned output_index = 0;
         output_index < output_count;
         output_index++) begin
      longint unsigned address;
      int unsigned bytes;
      int unsigned expected_offset;
      string actual_values;
      string expected_values;

      address = metadata[64 + 3 * output_index];
      bytes = int'(metadata[65 + 3 * output_index]);
      expected_offset = int'(metadata[66 + 3 * output_index]);
      actual_values = "";
      expected_values = "";
      for (int unsigned byte_index = 0;
           byte_index < bytes;
           byte_index++) begin
        bit [7:0] actual;
        bit [7:0] expected;

        actual = system_vif.system_memory[
          int'(address + byte_index)
        ];
        expected = expected_bytes[expected_offset + byte_index];
        actual_values = {
          actual_values,
          $sformatf(
            "%s%0d",
            byte_index == 0 ? "" : ",",
            $signed(actual)
          )
        };
        expected_values = {
          expected_values,
          $sformatf(
            "%s%0d",
            byte_index == 0 ? "" : ",",
            $signed(expected)
          )
        };
        if (actual !== expected) begin
          model_failed = 1'b1;
          `uvm_error(
            "NPU_MODEL",
            $sformatf(
              {"%s output[%0d] byte[%0d] addr=0x%0h ",
               "expected=0x%02h actual=0x%02h"},
              model_kind,
              output_index,
              byte_index,
              address + byte_index,
              expected,
              actual
            )
          )
        end
        compared_bytes++;
      end
      `uvm_info(
        "NPU_MODEL",
        $sformatf(
          {"%s output[%0d] addr=0x%0h bytes=%0d ",
           "actual=[%s] expected=[%s]"},
          model_kind,
          output_index,
          address,
          bytes,
          actual_values,
          expected_values
        ),
        UVM_LOW
      )
    end
    if (compared_bytes != metadata[3]) begin
      `uvm_fatal(
        "NPU_MODEL",
        "output bindings do not cover the expected byte image"
      )
    end
  endtask

  task automatic check_software_assist();
    int unsigned assist_kind;
    int unsigned assist_bytes;
    int unsigned expected_offset;

    assist_kind = int'(metadata[10]);
    assist_bytes = int'(metadata[11]);
    expected_offset = int'(metadata[12]);
    if (assist_kind == 0)
      return;

    if (assist_kind == 1) begin
      string actual_values;
      string expected_values;

      if (model_kind != "gru" || assist_bytes != 3 ||
          metadata[4] != 4 || metadata[7] < 2) begin
        `uvm_fatal("NPU_MODEL", "invalid GRU software-assist metadata")
      end
      actual_values = "";
      expected_values = "";
      for (int unsigned lane = 0; lane < 3; lane++) begin
        int z_q;
        int r_q;
        int candidate_x_q;
        int candidate_h_q;
        int h_previous_q;
        int h_current_q;
        int expected_q;
        int status;

        z_q = $signed(system_vif.system_memory[
          int'(metadata[64] + lane)
        ]);
        r_q = $signed(system_vif.system_memory[
          int'(metadata[67] + lane)
        ]);
        candidate_x_q = $signed(system_vif.system_memory[
          int'(metadata[70] + lane)
        ]);
        candidate_h_q = $signed(system_vif.system_memory[
          int'(metadata[73] + lane)
        ]);
        h_previous_q = $signed(system_vif.system_memory[
          int'(metadata[98] + lane)
        ]);
        status = npu_recurrent_assist_pkg::npu_dpi_gru_update_lane(
          z_q,
          r_q,
          candidate_x_q,
          candidate_h_q,
          h_previous_q,
          h_current_q
        );
        expected_q = $signed(
          expected_bytes[expected_offset + lane]
        );
        actual_values = {
          actual_values,
          $sformatf("%s%0d", lane == 0 ? "" : ",", h_current_q)
        };
        expected_values = {
          expected_values,
          $sformatf("%s%0d", lane == 0 ? "" : ",", expected_q)
        };
        `uvm_info(
          "NPU_MODEL",
          $sformatf(
            {"gru lane=%0d z=%0d r=%0d candidate_x=%0d ",
             "candidate_h=%0d h_prev=%0d h_t=%0d"},
            lane,
            z_q,
            r_q,
            candidate_x_q,
            candidate_h_q,
            h_previous_q,
            h_current_q
          ),
          UVM_LOW
        )
        if (status != 0 || h_current_q != expected_q) begin
          model_failed = 1'b1;
          `uvm_error(
            "NPU_MODEL",
            $sformatf(
              {"gru software lane=%0d status=%0d ",
               "expected=%0d actual=%0d"},
              lane,
              status,
              expected_q,
              h_current_q
            )
          )
        end
      end
      `uvm_info(
        "NPU_MODEL",
        $sformatf(
          "gru software_output h_t actual=[%s] expected=[%s]",
          actual_values,
          expected_values
        ),
        UVM_LOW
      )
    end else begin
      string cell_actual_values;
      string cell_expected_values;
      string hidden_actual_values;
      string hidden_expected_values;

      if (model_kind != "lstm" || assist_bytes != 6 ||
          metadata[4] != 4 || metadata[7] < 3) begin
        `uvm_fatal("NPU_MODEL", "invalid LSTM software-assist metadata")
      end
      cell_actual_values = "";
      cell_expected_values = "";
      hidden_actual_values = "";
      hidden_expected_values = "";
      for (int unsigned lane = 0; lane < 3; lane++) begin
        int input_gate_q;
        int forget_gate_q;
        int candidate_q;
        int output_gate_q;
        int cell_previous_q;
        int cell_current_q;
        int hidden_current_q;
        int expected_cell_q;
        int expected_hidden_q;
        int status;

        input_gate_q = $signed(system_vif.system_memory[
          int'(metadata[64] + lane)
        ]);
        forget_gate_q = $signed(system_vif.system_memory[
          int'(metadata[67] + lane)
        ]);
        candidate_q = $signed(system_vif.system_memory[
          int'(metadata[70] + lane)
        ]);
        output_gate_q = $signed(system_vif.system_memory[
          int'(metadata[73] + lane)
        ]);
        cell_previous_q = $signed(system_vif.system_memory[
          int'(metadata[100] + lane)
        ]);
        status = npu_recurrent_assist_pkg::npu_dpi_lstm_update_lane(
          input_gate_q,
          forget_gate_q,
          candidate_q,
          output_gate_q,
          cell_previous_q,
          cell_current_q,
          hidden_current_q
        );
        expected_cell_q = $signed(
          expected_bytes[expected_offset + lane]
        );
        expected_hidden_q = $signed(
          expected_bytes[expected_offset + 3 + lane]
        );
        cell_actual_values = {
          cell_actual_values,
          $sformatf(
            "%s%0d", lane == 0 ? "" : ",", cell_current_q
          )
        };
        cell_expected_values = {
          cell_expected_values,
          $sformatf(
            "%s%0d", lane == 0 ? "" : ",", expected_cell_q
          )
        };
        hidden_actual_values = {
          hidden_actual_values,
          $sformatf(
            "%s%0d", lane == 0 ? "" : ",", hidden_current_q
          )
        };
        hidden_expected_values = {
          hidden_expected_values,
          $sformatf(
            "%s%0d", lane == 0 ? "" : ",", expected_hidden_q
          )
        };
        `uvm_info(
          "NPU_MODEL",
          $sformatf(
            {"lstm lane=%0d i=%0d f=%0d g=%0d o=%0d c_prev=%0d ",
             "c_t=%0d h_t=%0d"},
            lane,
            input_gate_q,
            forget_gate_q,
            candidate_q,
            output_gate_q,
            cell_previous_q,
            cell_current_q,
            hidden_current_q
          ),
          UVM_LOW
        )
        if (status != 0 || cell_current_q != expected_cell_q ||
            hidden_current_q != expected_hidden_q) begin
          model_failed = 1'b1;
          `uvm_error(
            "NPU_MODEL",
            $sformatf(
              {"lstm software lane=%0d status=%0d expected_c=%0d ",
               "actual_c=%0d expected_h=%0d actual_h=%0d"},
              lane,
              status,
              expected_cell_q,
              cell_current_q,
              expected_hidden_q,
              hidden_current_q
            )
          )
        end
      end
      `uvm_info(
        "NPU_MODEL",
        $sformatf(
          "lstm software_output c_t actual=[%s] expected=[%s]",
          cell_actual_values,
          cell_expected_values
        ),
        UVM_LOW
      )
      `uvm_info(
        "NPU_MODEL",
        $sformatf(
          "lstm software_output h_t actual=[%s] expected=[%s]",
          hidden_actual_values,
          hidden_expected_values
        ),
        UVM_LOW
      )
    end
  endtask

  task automatic check_axi_master_activity();
    bit [31:0] reads;
    bit [31:0] writes;

    reads = system_vif.monitor_cb.system_memory_read_handshakes;
    writes = system_vif.monitor_cb.system_memory_write_handshakes;
    if (system_vif.monitor_cb.system_memory_protocol_error !== 1'b0) begin
      model_failed = 1'b1;
      `uvm_error("NPU_MODEL", "AXI Master system-memory protocol error")
    end
    if (system_vif.monitor_cb.irq_exception !== 1'b0) begin
      model_failed = 1'b1;
      `uvm_error("NPU_MODEL", "NPU asserted irq_exception")
    end
    if (system_vif.monitor_cb.irq_error !== 1'b0) begin
      model_failed = 1'b1;
      `uvm_error("NPU_MODEL", "NPU asserted irq_error")
    end
    if (system_vif.monitor_cb.wdt_reset_req !== 1'b0) begin
      model_failed = 1'b1;
      `uvm_error("NPU_MODEL", "NPU asserted wdt_reset_req")
    end
    if ((reads < metadata[8]) || (writes < metadata[9])) begin
      model_failed = 1'b1;
      `uvm_error(
        "NPU_MODEL",
        $sformatf(
          {"%s AXI Master activity is too small: ",
           "reads=%0d minimum=%0d writes=%0d minimum=%0d"},
          model_kind,
          reads,
          metadata[8],
          writes,
          metadata[9]
        )
      )
    end
    for (int unsigned index = 0; index < reads; index++) begin
      if ((system_vif.system_memory_read_address_log[index] <
           metadata[21]) ||
          (system_vif.system_memory_read_address_log[index] >
           metadata[22])) begin
        model_failed = 1'b1;
        `uvm_error(
          "NPU_MODEL",
          $sformatf(
            "AXI read beat %0d address 0x%0h is outside 0x%0h..0x%0h",
            index,
            system_vif.system_memory_read_address_log[index],
            metadata[21],
            metadata[22]
          )
        )
      end
    end
    for (int unsigned index = 0; index < writes; index++) begin
      if ((system_vif.system_memory_write_address_log[index] <
           metadata[21]) ||
          (system_vif.system_memory_write_address_log[index] >
           metadata[22])) begin
        model_failed = 1'b1;
        `uvm_error(
          "NPU_MODEL",
          $sformatf(
            "AXI write beat %0d address 0x%0h is outside 0x%0h..0x%0h",
            index,
            system_vif.system_memory_write_address_log[index],
            metadata[21],
            metadata[22]
          )
        )
      end
    end
    if ((model_kind == "finite_l1_exchange") &&
        ((reads < (metadata[24] + metadata[25])) ||
         (writes < metadata[26]) ||
         (system_vif.monitor_cb.system_memory_ar_stall_cycles == 0) ||
         (system_vif.monitor_cb.system_memory_aw_stall_cycles == 0) ||
         (system_vif.monitor_cb.system_memory_w_stall_cycles == 0))) begin
      model_failed = 1'b1;
      `uvm_error(
        "NPU_MODEL",
        "finite-L1 traffic or AXI backpressure coverage is incomplete"
      )
    end
    if (uvm_report_server::get_server().get_severity_count(UVM_WARNING) !=
        warning_count_at_start)
      model_failed = 1'b1;
    if (uvm_report_server::get_server().get_severity_count(UVM_ERROR) !=
        error_count_at_start)
      model_failed = 1'b1;
    if (model_failed) begin
      `uvm_info(
        "NPU_MODEL",
        $sformatf(
          {"MODEL_E2E_FAIL model=%s commands=%0d batches=%0d ",
           "axi_master_reads=%0d axi_master_writes=%0d ",
           "hardware_output_bytes=%0d software_output_bytes=%0d"},
          model_kind,
          metadata[1],
          metadata[2],
          reads,
          writes,
          metadata[3],
          metadata[11]
        ),
        UVM_NONE
      )
      `uvm_fatal(
        "NPU_MODEL",
        "model comparison, status, interrupt, or AXI check failed"
      )
    end
    `uvm_info(
      "NPU_MODEL",
      $sformatf(
        {"MODEL_E2E_PASS model=%s commands=%0d batches=%0d ",
         "axi_master_reads=%0d axi_master_writes=%0d ",
         "hardware_output_bytes=%0d software_output_bytes=%0d ",
         "load/reload/spill=%0d/%0d/%0d reused_l1=%0d ",
         "system=0x%0h..0x%0h"},
        model_kind,
        metadata[1],
        metadata[2],
        reads,
        writes,
        metadata[3],
        metadata[11],
        metadata[24],
        metadata[25],
        metadata[26],
        metadata[27],
        metadata[21],
        metadata[22]
      ),
      UVM_NONE
    )
  endtask
endclass
