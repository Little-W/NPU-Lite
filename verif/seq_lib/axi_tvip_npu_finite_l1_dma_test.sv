class axi_tvip_npu_finite_l1_dma_test
    extends axi_tvip_npu_single_core_test;
  function new(
      string name = "axi_tvip_npu_finite_l1_dma_test",
      uvm_component parent = null
  );
    super.new(name, parent);
  endfunction

  task main_phase(uvm_phase phase);
    axi_tvip_npu_finite_l1_dma_sequence sequence_h;

    phase.raise_objection(this);
    sequence_h =
        axi_tvip_npu_finite_l1_dma_sequence::type_id::create(
          "npu_finite_l1_dma_sequence"
        );
    sequence_h.axi_vif = axi_vif;
    sequence_h.system_vif = system_vif;
    sequence_h.start(master_agent.sequencer);
    phase.drop_objection(this);
  endtask

  function void report_phase(uvm_phase phase);
    uvm_report_server server;

    super.report_phase(phase);
    server = uvm_report_server::get_server();
    if ((server.get_severity_count(UVM_ERROR) == 0) &&
        (server.get_severity_count(UVM_FATAL) == 0)) begin
      `uvm_info(
        "FINITE_L1_DMA",
        "\nFINITE_L1_DMA_PASS\nFiniteL1DmaEpilog: Passed",
        UVM_NONE
      )
    end
  endfunction

  `uvm_component_utils(axi_tvip_npu_finite_l1_dma_test)
endclass
