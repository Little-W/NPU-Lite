class axi_tvip_npu_finite_l1_dma_sequence
    extends axi_tvip_npu_single_core_sequence;
  localparam tvip_axi_address FL_CSR_CORE_CONTROL =
      64'h0000_0040;
  localparam tvip_axi_address FL_CSR_INPUT_BASE =
      64'h0000_0058;
  localparam tvip_axi_address FL_CSR_WEIGHT_BASE =
      64'h0000_0060;
  localparam tvip_axi_address FL_CSR_WORK_BASE =
      64'h0000_0068;
  localparam tvip_axi_address FL_CSR_OUTPUT_BASE =
      64'h0000_0070;
  localparam tvip_axi_address FL_CSR_KV_BASE =
      64'h0000_0078;
  localparam tvip_axi_address FL_CSR_M_AXI_ADDR_BASE =
      64'h0000_0080;
  localparam tvip_axi_address FL_CSR_M_AXI_ADDR_LIMIT =
      64'h0000_0088;
  localparam tvip_axi_address FL_CSR_L1_EXTERNAL_CONTROL =
      64'h0000_00f0;
  localparam tvip_axi_address FL_L1_AXI_BASE =
      64'h0010_0000;

  localparam bit [5:0] FL_OPCODE_DMA_COPY_1D = 6'd5;
  localparam bit [5:0] FL_OPCODE_VADD_I = 6'd16;
  localparam bit [1:0] FL_DTYPE_INT8 = 2'd1;
  localparam bit [1:0] FL_CTL_FENCE = 2'd3;
  localparam bit [7:0] FL_EVENT_NONE = 8'hff;
  localparam bit [7:0] FL_STATUS_SUCCESS = 8'h00;

  localparam bit [47:0] INPUT_BASE = 48'h0000_0001_0000;
  localparam bit [47:0] WEIGHT_BASE = 48'h0000_0001_8000;
  localparam bit [47:0] WORK_BASE = 48'h0000_0002_0000;
  localparam bit [47:0] OUTPUT_BASE = 48'h0000_0002_8000;
  localparam bit [47:0] KV_BASE = 48'h0000_0003_0000;
  localparam bit [47:0] M_AXI_BASE = 48'h0000_0001_0000;
  localparam bit [47:0] M_AXI_LIMIT = 48'h0000_0003_0ff8;

  localparam bit [63:0] REGION_A_ADDRESS = 64'h0000_0000_0001_0100;
  localparam bit [63:0] REGION_B_ADDRESS = 64'h0000_0000_0001_8180;
  localparam bit [63:0] INTERMEDIATE_ADDRESS =
      64'h0000_0000_0002_8200;

  localparam bit [27:0] REGION_A_AREF = 28'h900_0100;
  localparam bit [27:0] REGION_B_AREF = 28'ha00_0180;
  localparam bit [27:0] INTERMEDIATE_AREF = 28'hc00_0200;
  localparam bit [27:0] L1_REGION_A_AREF = 28'h000_0000;
  localparam bit [27:0] L1_REGION_B_AREF = 28'h000_0040;
  localparam bit [27:0] L1_INTERMEDIATE_AREF = 28'h000_0080;

  localparam bit [19:0] L1_REGION_A = 20'h00000;
  localparam bit [19:0] L1_REGION_B = 20'h00040;
  localparam bit [19:0] L1_INTERMEDIATE = 20'h00080;
  localparam int unsigned REGION_BYTES = 32;
  localparam int unsigned EXPECTED_SYSTEM_READS = 16;
  localparam int unsigned EXPECTED_SYSTEM_WRITES = 4;

  typedef bit [7:0] byte_array_t [0:REGION_BYTES-1];

  byte_array_t region_a;
  byte_array_t region_b;
  byte_array_t intermediate;
  byte_array_t output_initial;

  function new(
      string name = "axi_tvip_npu_finite_l1_dma_sequence"
  );
    super.new(name);
    set_automatic_phase_objection(1);
  endfunction

  task body();
    if ((axi_vif == null) || (system_vif == null)) begin
      `uvm_fatal(
        "FINITE_L1_DMA",
        "AXI or single-core system virtual interface is null"
      )
    end

    wait (axi_vif.areset_n === 1'b1);
    repeat (4) @(system_vif.monitor_cb);
    if (system_vif.monitor_cb.full_core_mode !== 1'b1) begin
      `uvm_fatal(
        "FINITE_L1_DMA",
        "finite-L1 DMA testcase requires +NPU_SINGLE_CORE"
      )
    end

    next_axi_id = 8'h80;
    system_vif.system_memory_backpressure_enable = 1'b1;
    system_vif.clear_memory();
    foreach (command_words[index]) begin
      command_words[index] = 128'd0;
    end

    initialize_patterns();
    preload_system_memory();
    configure_address_registers();

    write_word(FL_CSR_CORE_CONTROL, 64'h1);
    write_word(FL_CSR_L1_EXTERNAL_CONTROL, 64'h1);
    repeat (4) @(system_vif.monitor_cb);
    expect_true(
      "NPU did not accept commands after start",
      system_vif.monitor_cb.accept_new_cmd === 1'b1
    );

    check_finite_l1_range();
    run_exchange();
    check_system_axi_trace();
    check_final_status();

    `uvm_info(
      "FINITE_L1_DMA",
      $sformatf(
        "finite-L1 DMA exchange completed: L1=256 bytes, reads=%0d, writes=%0d, AR/AW/W stalls=%0d/%0d/%0d",
        system_vif.monitor_cb.system_memory_read_handshakes,
        system_vif.monitor_cb.system_memory_write_handshakes,
        system_vif.monitor_cb.system_memory_ar_stall_cycles,
        system_vif.monitor_cb.system_memory_aw_stall_cycles,
        system_vif.monitor_cb.system_memory_w_stall_cycles
      ),
      UVM_NONE
    )
  endtask

  task automatic expect_true(
      input string label,
      input bit condition
  );
    if (!condition) begin
      `uvm_error("FINITE_L1_DMA", label)
    end
  endtask

  task automatic initialize_patterns();
    int signed a_value;
    int signed b_value;

    for (int unsigned index = 0; index < REGION_BYTES; index++) begin
      a_value = ((int'(index) * 7 + 3) % 61) - 30;
      b_value = ((int'(index) * 11 + 5) % 51) - 25;
      region_a[index] = a_value[7:0];
      region_b[index] = b_value[7:0];
      intermediate[index] = (a_value + b_value);
      output_initial[index] = 8'ha5 ^ index[7:0];
    end
  endtask

  task automatic preload_system_memory();
    for (int unsigned index = 0; index < REGION_BYTES; index++) begin
      system_vif.write_byte(
        REGION_A_ADDRESS + 64'(index),
        region_a[index]
      );
      system_vif.write_byte(
        REGION_B_ADDRESS + 64'(index),
        region_b[index]
      );
      system_vif.write_byte(
        INTERMEDIATE_ADDRESS + 64'(index),
        output_initial[index]
      );
    end
  endtask

  task automatic configure_address_registers();
    bit [63:0] value;

    write_word(FL_CSR_INPUT_BASE, {16'd0, INPUT_BASE});
    write_word(FL_CSR_WEIGHT_BASE, {16'd0, WEIGHT_BASE});
    write_word(FL_CSR_WORK_BASE, {16'd0, WORK_BASE});
    write_word(FL_CSR_OUTPUT_BASE, {16'd0, OUTPUT_BASE});
    write_word(FL_CSR_KV_BASE, {16'd0, KV_BASE});
    write_word(FL_CSR_M_AXI_ADDR_BASE, {16'd0, M_AXI_BASE});
    write_word(FL_CSR_M_AXI_ADDR_LIMIT, {16'd0, M_AXI_LIMIT});

    do_read(FL_CSR_INPUT_BASE, value);
    check_equal64("input base", value, {16'd0, INPUT_BASE});
    do_read(FL_CSR_WEIGHT_BASE, value);
    check_equal64("weight base", value, {16'd0, WEIGHT_BASE});
    do_read(FL_CSR_WORK_BASE, value);
    check_equal64("work base", value, {16'd0, WORK_BASE});
    do_read(FL_CSR_OUTPUT_BASE, value);
    check_equal64("output base", value, {16'd0, OUTPUT_BASE});
    do_read(FL_CSR_KV_BASE, value);
    check_equal64("KV base", value, {16'd0, KV_BASE});
    do_read(FL_CSR_M_AXI_ADDR_BASE, value);
    check_equal64("M_AXI allowed base", value, {16'd0, M_AXI_BASE});
    do_read(FL_CSR_M_AXI_ADDR_LIMIT, value);
    check_equal64("M_AXI allowed limit", value, {16'd0, M_AXI_LIMIT});
  endtask

  task automatic read_word_expect_response(
      input tvip_axi_address address,
      input tvip_axi_response expected_response
  );
    tvip_axi_master_read_sequence read_sequence;
    tvip_axi_id transaction_id;

    transaction_id = tvip_axi_id'(next_axi_id[7:0]);
    next_axi_id++;
    `tue_do_with(read_sequence, {
      id           == local::transaction_id;
      address      == local::address;
      burst_length == 1;
      burst_size   == 8;
      burst_type   == TVIP_AXI_INCREMENTING_BURST;
      memory_type  == TVIP_AXI_DEVICE_NON_BUFFERABLE;
      protection   == '0;
      qos          == '0;
      response_ready_delay.size() == 1;
      response_ready_delay[0] inside {[0:2]};
      start_delay inside {[0:2]};
    })

    if ((read_sequence.response.size() != 1) ||
        (read_sequence.data.size() != 1)) begin
      `uvm_error(
        "FINITE_L1_DMA",
        $sformatf(
          "read at 0x%0h returned response_count=%0d data_count=%0d",
          address,
          read_sequence.response.size(),
          read_sequence.data.size()
        )
      )
    end
    else if (read_sequence.response[0] != expected_response) begin
      `uvm_error(
        "FINITE_L1_DMA",
        $sformatf(
          "read at 0x%0h expected response %0d, got %0d",
          address,
          expected_response,
          read_sequence.response[0]
        )
      )
    end
  endtask

  task automatic check_finite_l1_range();
    bit [63:0] value;

    l1_write_word(20'h000f8, 64'hf1e2_d3c4_b5a6_9788);
    l1_read_word(20'h000f8, value);
    check_equal64(
      "last valid 256-byte L1 beat",
      value,
      64'hf1e2_d3c4_b5a6_9788
    );
    read_word_expect_response(
      FL_L1_AXI_BASE + 64'h100,
      TVIP_AXI_SLAVE_ERROR
    );
  endtask

  function automatic bit [79:0] dma_payload(
      input bit [27:0] source,
      input bit [27:0] destination
  );
    return {
      source,
      destination,
      20'(REGION_BYTES),
      FL_DTYPE_INT8,
      1'b0,
      1'b0
    };
  endfunction

  task automatic run_dma(
      input bit [9:0] command_id,
      input bit [27:0] source,
      input bit [27:0] destination
  );
    bit [63:0] result;

    command_words[0] = make_command(
      FL_OPCODE_DMA_COPY_1D,
      command_id,
      FL_DTYPE_INT8,
      dma_payload(source, destination),
      FL_EVENT_NONE,
      FL_EVENT_NONE,
      FL_EVENT_NONE
    );
    submit_commands(1);
    read_command_response({2'd0, command_id});
    ctl_request(FL_CTL_FENCE, 64'h1, 64'd200000, result);
    expect_true(
      $sformatf("DMA 0x%03h fence failed", command_id),
      result[7:0] === FL_STATUS_SUCCESS
    );
    check_task_status({2'd0, command_id}, FL_STATUS_SUCCESS);
    query_task({2'd0, command_id}, 3'd3, result);
    check_equal64(
      $sformatf("DMA 0x%03h progress", command_id),
      result,
      REGION_BYTES
    );
    acknowledge_task({2'd0, command_id});
  endtask

  task automatic run_vector_add();
    bit [79:0] payload;
    bit [63:0] result;

    payload = {
      16'h0000,
      16'h0004,
      16'h0000,
      16'h0008,
      5'd0,
      5'd31,
      2'd0,
      2'd0,
      2'd0
    };
    command_words[0] = make_command(
      FL_OPCODE_VADD_I,
      10'h203,
      FL_DTYPE_INT8,
      payload,
      FL_EVENT_NONE,
      FL_EVENT_NONE,
      FL_EVENT_NONE
    );
    submit_commands(1);
    read_command_response(12'h203);
    ctl_request(FL_CTL_FENCE, 64'h4, 64'd200000, result);
    expect_true(
      "vector-add fence failed",
      result[7:0] === FL_STATUS_SUCCESS
    );
    check_task_status(12'h203, FL_STATUS_SUCCESS);
    query_task(12'h203, 3'd3, result);
    check_equal64("vector-add progress", result, REGION_BYTES);
    acknowledge_task(12'h203);
  endtask

  task automatic check_l1_bytes(
      input string label,
      input bit [19:0] base_address,
      input byte_array_t expected
  );
    bit [63:0] actual;

    for (int unsigned word_index = 0;
         word_index < REGION_BYTES / 8;
         word_index++) begin
      l1_read_word(
        base_address + 20'(word_index * 8),
        actual
      );
      for (int unsigned lane = 0; lane < 8; lane++) begin
        if (actual[lane*8 +: 8] !==
            expected[word_index*8 + lane]) begin
          `uvm_error(
            "FINITE_L1_DMA",
            $sformatf(
              "%s byte %0d mismatch: expected=0x%02h actual=0x%02h",
              label,
              word_index*8 + lane,
              expected[word_index*8 + lane],
              actual[lane*8 +: 8]
            )
          )
        end
      end
    end
  endtask

  task automatic check_system_bytes(
      input string label,
      input bit [63:0] base_address,
      input byte_array_t expected
  );
    for (int unsigned index = 0; index < REGION_BYTES; index++) begin
      if (system_vif.system_memory[int'(base_address + index)] !==
          expected[index]) begin
        `uvm_error(
          "FINITE_L1_DMA",
          $sformatf(
            "%s byte %0d mismatch: expected=0x%02h actual=0x%02h",
            label,
            index,
            expected[index],
            system_vif.system_memory[int'(base_address + index)]
          )
        )
      end
    end
  endtask

  task automatic run_exchange();
    bit overwritten_value_seen;

    `uvm_info(
      "FINITE_L1_DMA",
      "load A/B, calculate, write back, reuse L1, and reload",
      UVM_LOW
    )

    run_dma(10'h201, REGION_A_AREF, L1_REGION_A_AREF);
    check_l1_bytes("region A load", L1_REGION_A, region_a);

    run_dma(10'h202, REGION_B_AREF, L1_REGION_B_AREF);
    check_l1_bytes("region B load", L1_REGION_B, region_b);

    run_vector_add();
    check_l1_bytes(
      "vector intermediate",
      L1_INTERMEDIATE,
      intermediate
    );

    run_dma(10'h204, L1_INTERMEDIATE_AREF, INTERMEDIATE_AREF);
    check_system_bytes(
      "system intermediate",
      INTERMEDIATE_ADDRESS,
      intermediate
    );

    run_dma(10'h205, REGION_A_AREF, L1_INTERMEDIATE_AREF);
    check_l1_bytes(
      "reused L1 slot after overwrite",
      L1_INTERMEDIATE,
      region_a
    );
    overwritten_value_seen = 1'b0;
    for (int unsigned index = 0; index < REGION_BYTES; index++) begin
      if (region_a[index] != intermediate[index]) begin
        overwritten_value_seen = 1'b1;
      end
    end
    expect_true(
      "overwrite pattern did not differ from the intermediate",
      overwritten_value_seen
    );

    run_dma(10'h206, INTERMEDIATE_AREF, L1_INTERMEDIATE_AREF);
    check_l1_bytes(
      "reloaded intermediate",
      L1_INTERMEDIATE,
      intermediate
    );

    check_system_bytes("source region A", REGION_A_ADDRESS, region_a);
    check_system_bytes("source region B", REGION_B_ADDRESS, region_b);
    check_system_bytes(
      "final system intermediate",
      INTERMEDIATE_ADDRESS,
      intermediate
    );
  endtask

  function automatic bit [63:0] expected_read_address(
      input int unsigned transaction_index
  );
    int unsigned beat_index;

    beat_index = transaction_index % 4;
    if (transaction_index < 4) begin
      return REGION_A_ADDRESS + 64'(beat_index * 8);
    end
    if (transaction_index < 8) begin
      return REGION_B_ADDRESS + 64'(beat_index * 8);
    end
    if (transaction_index < 12) begin
      return REGION_A_ADDRESS + 64'(beat_index * 8);
    end
    return INTERMEDIATE_ADDRESS + 64'(beat_index * 8);
  endfunction

  function automatic bit [63:0] expected_write_data(
      input int unsigned transaction_index
  );
    bit [63:0] value;
    int unsigned byte_index;

    value = 64'd0;
    for (int unsigned lane = 0; lane < 8; lane++) begin
      byte_index = transaction_index * 8 + lane;
      value[lane*8 +: 8] = intermediate[byte_index];
    end
    return value;
  endfunction

  task automatic check_system_axi_trace();
    bit [63:0] expected_address;
    bit [7:0] expected_strobe;
    bit [63:0] expected_data;

    repeat (4) @(system_vif.monitor_cb);
    expect_true(
      "unexpected system-memory read count",
      system_vif.monitor_cb.system_memory_read_handshakes ===
        EXPECTED_SYSTEM_READS
    );
    expect_true(
      "unexpected system-memory AW count",
      system_vif.monitor_cb.system_memory_aw_handshakes ===
        EXPECTED_SYSTEM_WRITES
    );
    expect_true(
      "unexpected system-memory write count",
      system_vif.monitor_cb.system_memory_write_handshakes ===
        EXPECTED_SYSTEM_WRITES
    );

    for (int unsigned index = 0;
         index < EXPECTED_SYSTEM_READS;
         index++) begin
      expected_address = expected_read_address(index);
      if (system_vif.system_memory_read_address_log[index] !==
          expected_address) begin
        `uvm_error(
          "FINITE_L1_DMA",
          $sformatf(
            "system AR %0d address mismatch: expected=0x%0h actual=0x%0h",
            index,
            expected_address,
            system_vif.system_memory_read_address_log[index]
          )
        )
      end
    end

    for (int unsigned index = 0;
         index < EXPECTED_SYSTEM_WRITES;
         index++) begin
      expected_address =
          INTERMEDIATE_ADDRESS + 64'(index * 8);
      expected_strobe = 8'hff;
      expected_data = expected_write_data(index);
      if (system_vif.system_memory_write_address_log[index] !==
          expected_address) begin
        `uvm_error(
          "FINITE_L1_DMA",
          $sformatf(
            "system AW %0d address mismatch: expected=0x%0h actual=0x%0h",
            index,
            expected_address,
            system_vif.system_memory_write_address_log[index]
          )
        )
      end
      if (system_vif.system_memory_write_strobe_log[index] !==
          expected_strobe) begin
        `uvm_error(
          "FINITE_L1_DMA",
          $sformatf(
            "system W %0d strobe mismatch: expected=0x%02h actual=0x%02h",
            index,
            expected_strobe,
            system_vif.system_memory_write_strobe_log[index]
          )
        )
      end
      if (system_vif.system_memory_write_data_log[index] !==
          expected_data) begin
        `uvm_error(
          "FINITE_L1_DMA",
          $sformatf(
            "system W %0d data mismatch: expected=0x%016h actual=0x%016h",
            index,
            expected_data,
            system_vif.system_memory_write_data_log[index]
          )
        )
      end
    end

    expect_true(
      "AR backpressure was not exercised",
      system_vif.monitor_cb.system_memory_ar_stall_cycles > 0
    );
    expect_true(
      "AW backpressure was not exercised",
      system_vif.monitor_cb.system_memory_aw_stall_cycles > 0
    );
    expect_true(
      "W backpressure was not exercised",
      system_vif.monitor_cb.system_memory_w_stall_cycles > 0
    );
    expect_true(
      "system-memory model detected an AXI protocol error",
      system_vif.monitor_cb.system_memory_protocol_error === 1'b0
    );
  endtask

  task automatic check_final_status();
    repeat (8) @(system_vif.monitor_cb);
    expect_true(
      "watchdog unexpectedly requested reset",
      system_vif.monitor_cb.wdt_reset_req === 1'b0
    );
    expect_true(
      "masked interrupt unexpectedly asserted",
      (system_vif.monitor_cb.irq_done === 1'b0) &&
      (system_vif.monitor_cb.irq_exception === 1'b0) &&
      (system_vif.monitor_cb.irq_error === 1'b0)
    );
    expect_true(
      "NPU did not return to idle",
      system_vif.monitor_cb.core_idle === 1'b1
    );
  endtask

  `uvm_object_utils(axi_tvip_npu_finite_l1_dma_sequence)
endclass
