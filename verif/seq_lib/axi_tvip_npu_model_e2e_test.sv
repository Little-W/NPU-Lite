class axi_tvip_npu_model_e2e_test_base extends uvm_test;
  tvip_axi_configuration axi_cfg;
  tvip_axi_master_agent master_agent;
  tvip_axi_vif axi_vif;
  npu_single_core_system_vif system_vif;

  function new(
      string name = "axi_tvip_npu_model_e2e_test_base",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction

  virtual function string selected_model();
    return "";
  endfunction

  function void build_phase(uvm_phase phase);
    super.build_phase(phase);
    if (!uvm_config_db#(tvip_axi_vif)::get(
          this, "", "vif", axi_vif
        )) begin
      `uvm_fatal("NPU_MODEL", "missing tvip_axi_vif config")
    end
    if (!uvm_config_db#(npu_single_core_system_vif)::get(
          this, "", "single_core_system_vif", system_vif
        )) begin
      `uvm_fatal(
        "NPU_MODEL",
        "missing npu_single_core_system_vif config"
      )
    end

    axi_cfg = tvip_axi_configuration::type_id::create("axi_cfg");
    axi_cfg.vif = axi_vif;
    if (!axi_cfg.randomize() with {
      protocol == TVIP_AXI4;
      id_width == 8;
      address_width == 24;
      max_burst_length == 16;
      data_width == 64;
      qos_range[0] == 0;
      qos_range[1] == 0;
      response_ordering == TVIP_AXI_IN_ORDER;
      outstanding_responses == 0;
      enable_response_interleaving == 0;
      reset_by_agent == 0;
      request_start_delay.min_delay == 0;
      request_start_delay.max_delay == 2;
      write_data_delay.min_delay == 0;
      write_data_delay.mid_delay[0] == 1;
      write_data_delay.mid_delay[1] == 1;
      write_data_delay.max_delay == 2;
      write_data_delay.weight_zero_delay == 1;
      write_data_delay.weight_short_delay == 1;
      write_data_delay.weight_long_delay == 1;
      bready_delay.min_delay == 0;
      bready_delay.max_delay == 2;
      rready_delay.min_delay == 0;
      rready_delay.max_delay == 2;
      default_bready == 1;
      default_rready == 1;
    }) begin
      `uvm_fatal("NPU_MODEL", "AXI configuration randomization failed")
    end

    master_agent = tvip_axi_master_agent::type_id::create(
      "master_agent", this
    );
    master_agent.set_configuration(axi_cfg);
  endfunction

  task main_phase(uvm_phase phase);
    axi_tvip_npu_model_e2e_sequence sequence_h;

    phase.raise_objection(this);
    sequence_h = axi_tvip_npu_model_e2e_sequence::type_id::create(
      "npu_model_e2e_sequence"
    );
    sequence_h.axi_vif = axi_vif;
    sequence_h.system_vif = system_vif;
    sequence_h.model_kind = selected_model();
    sequence_h.start(master_agent.sequencer);
    phase.drop_objection(this);
  endtask

  function void report_phase(uvm_phase phase);
    uvm_report_server server;

    super.report_phase(phase);
    server = uvm_report_server::get_server();
    if ((server.get_severity_count(UVM_WARNING) == 0) &&
        (server.get_severity_count(UVM_ERROR) == 0) &&
        (server.get_severity_count(UVM_FATAL) == 0)) begin
      `uvm_info(
        "NPU_MODEL",
        $sformatf(
          "NpuModelE2EEpilog: Passed model=%s",
          selected_model()
        ),
        UVM_NONE
      )
      `uvm_info("NPU_MODEL", "TvipAxiTestEpilog: Passed", UVM_NONE)
    end
  endfunction
endclass

class axi_tvip_npu_finite_l1_model_e2e_test
    extends axi_tvip_npu_model_e2e_test_base;
  function new(
      string name = "axi_tvip_npu_finite_l1_model_e2e_test",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction
  virtual function string selected_model();
    return "finite_l1_exchange";
  endfunction
  `uvm_component_utils(axi_tvip_npu_finite_l1_model_e2e_test)
endclass

class axi_tvip_npu_transformer_e2e_test
    extends axi_tvip_npu_model_e2e_test_base;
  function new(
      string name = "axi_tvip_npu_transformer_e2e_test",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction
  virtual function string selected_model();
    return "transformer";
  endfunction
  `uvm_component_utils(axi_tvip_npu_transformer_e2e_test)
endclass

class axi_tvip_npu_rnn_e2e_test
    extends axi_tvip_npu_model_e2e_test_base;
  function new(
      string name = "axi_tvip_npu_rnn_e2e_test",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction
  virtual function string selected_model();
    return "rnn";
  endfunction
  `uvm_component_utils(axi_tvip_npu_rnn_e2e_test)
endclass

class axi_tvip_npu_gru_e2e_test
    extends axi_tvip_npu_model_e2e_test_base;
  function new(
      string name = "axi_tvip_npu_gru_e2e_test",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction
  virtual function string selected_model();
    return "gru";
  endfunction
  `uvm_component_utils(axi_tvip_npu_gru_e2e_test)
endclass

class axi_tvip_npu_lstm_e2e_test
    extends axi_tvip_npu_model_e2e_test_base;
  function new(
      string name = "axi_tvip_npu_lstm_e2e_test",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction
  virtual function string selected_model();
    return "lstm";
  endfunction
  `uvm_component_utils(axi_tvip_npu_lstm_e2e_test)
endclass

class axi_tvip_npu_cnn_e2e_test
    extends axi_tvip_npu_model_e2e_test_base;
  function new(
      string name = "axi_tvip_npu_cnn_e2e_test",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction
  virtual function string selected_model();
    return "cnn";
  endfunction
  `uvm_component_utils(axi_tvip_npu_cnn_e2e_test)
endclass

class axi_tvip_npu_direct_gemm_e2e_test
    extends axi_tvip_npu_model_e2e_test_base;
  function new(
      string name = "axi_tvip_npu_direct_gemm_e2e_test",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction
  virtual function string selected_model();
    return "direct_gemm";
  endfunction
  `uvm_component_utils(axi_tvip_npu_direct_gemm_e2e_test)
endclass
