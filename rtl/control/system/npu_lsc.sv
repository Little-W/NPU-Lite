module npu_lsc #(
  parameter int unsigned L1_BANKS = 16,
  parameter int unsigned L1_BYTES = 2 * 1024 * 1024
) (
  input  logic        clk_i,
  input  logic        reset_n,
  input  npu_rtl_pkg::npu_numeric_event_t numeric_event_i,
  input  npu_rtl_pkg::npu_numeric_event_t numeric_secondary_event_i,

  input  logic        reg_req_valid_i,
  output logic        reg_req_ready_o,
  input  logic        reg_req_write_i,
  input  logic        reg_req_space_i,
  input  logic [15:0] reg_req_addr_i,
  input  logic [63:0] reg_req_wdata_i,
  input  logic [7:0]  reg_req_wstrb_i,
  output logic        reg_rsp_valid_o,
  input  logic        reg_rsp_ready_i,
  output logic [63:0] reg_rsp_rdata_o,
  output logic [1:0]  reg_rsp_status_o,

  input  logic        cmd_ingress_idle_i,
  input  logic        cfe_idle_i,
  input  logic        ts_idle_i,
  input  logic        ts_quiescent_i,
  input  logic [3:0]  eng_quiescent_i,
  input  logic        l1_idle_i,
  input  logic        l1_write_idle_i,
  input  logic        mif_idle_i,
  input  logic        s_axi_idle_i,
  input  logic        program_idle_i,
  input  logic        program_busy_i,
  input  logic        program_done_i,
  input  logic        program_error_i,
  input  logic [7:0]  program_error_status_i,
  input  logic [31:0] program_submitted_count_i,
  input  logic [31:0] program_completed_count_i,

  input  logic        soft_reset_req_i,
  input  logic        internal_soft_reset_done_i,
  input  logic        power_down_req_i,
  output logic        soft_reset_done_o,
  output logic        power_down_ack_o,
  output logic        accept_new_cmd_o,
  output logic        cfe_quiesce_o,
  output logic        ts_quiesce_o,
  output logic [3:0]  eng_abort_o,
  output logic        single_step_pulse_o,
  output logic        internal_soft_reset_pulse_o,
  output logic        core_idle_o,
  output logic        program_start_pulse_o,
  output logic        program_clear_pulse_o,
  output logic [47:0] program_addr_o,
  output logic [31:0] program_command_count_o,
  output logic [31:0] program_position_o,
  output logic [31:0] program_valid_tokens_o,

  input  logic        task_terminal_valid_i,
  output logic        task_terminal_ready_o,
  input  logic [11:0] task_command_id_i,
  input  logic [3:0]  task_engine_i,
  input  logic [7:0]  task_opcode_i,
  input  logic [7:0]  task_status_i,
  input  logic [47:0] task_fault_addr_i,
  input  logic        task_irq_on_success_i,
  input  logic        task_irq_on_error_i,

  input  logic        interface_error_valid_i,
  input  logic [7:0]  interface_error_status_i,
  input  logic [47:0] interface_error_addr_i,
  output logic        interface_error_clear_o,

  input  logic        wdt_timeout_i,
  output logic        wdt_enable_o,
  output logic [31:0] wdt_timeout_cycles_o,
  output logic        wdt_kick_o,

  output logic        irq_done_o,
  output logic        irq_exception_o,
  output logic        irq_error_o,

  output logic [47:0] input_base_o,
  output logic [47:0] weight_base_o,
  output logic [47:0] work_base_o,
  output logic [47:0] output_base_o,
  output logic [47:0] kv_base_o,
  output logic [47:0] m_axi_addr_base_o,
  output logic [47:0] m_axi_addr_limit_o,
  output logic [20:0] param_l1_base_o,
  output logic [21:0] param_l1_limit_o,
  output logic        param_lock_o,
  output logic        l1_host_access_enable_o,
  output logic [7:0]  module_clk_enable_o
);
  import npu_rtl_pkg::*;

  typedef enum logic [1:0] {
    RESET_IDLE,
    RESET_DRAIN,
    RESET_WAIT_INTERNAL,
    RESET_DONE
  } reset_state_e;

  logic rsp_valid_q;
  logic [63:0] rsp_data_q;
  logic [1:0] rsp_status_q;

  logic start_q;
  logic stop_q;
  logic [2:0] irq_status_q;
  logic [2:0] irq_mask_q;
  logic fault_valid_q;
  logic [11:0] fault_command_id_q;
  logic [3:0] fault_engine_q;
  logic [7:0] fault_opcode_q;
  logic [7:0] fault_status_q;
  logic [47:0] fault_addr_q;
  logic [2:0] reset_reason_q;
  logic [47:0] input_base_q;
  logic [47:0] weight_base_q;
  logic [47:0] work_base_q;
  logic [47:0] output_base_q;
  logic [47:0] kv_base_q;
  logic [47:0] m_axi_addr_base_q;
  logic [47:0] m_axi_addr_limit_q;
  logic [20:0] param_l1_base_q;
  logic [21:0] param_l1_limit_q;
  logic param_lock_q;
  logic l1_host_access_enable_q;
  logic [7:0] module_clk_enable_q;
  logic wdt_enable_q;
  logic [31:0] wdt_timeout_cycles_q;
  logic [47:0] program_addr_q;
  logic [31:0] program_command_count_q;
  logic [31:0] program_position_q;
  logic [31:0] program_valid_tokens_q;
  logic program_done_d_q;
  logic program_error_d_q;
  logic program_busy_d_q;
  logic [31:0] program_completed_d_q;
  logic program_done_latched_q;
  logic program_error_latched_q;
  logic [7:0] program_error_status_latched_q;
  reset_state_e reset_state_q;
  logic csr_soft_reset_req_q;

  logic [63:0] csr_read_data;
  logic config_idle;
  logic all_drain_idle;
  logic reset_requested;
  logic [48:0] program_last_beat_addr;
  logic program_range_valid;

  function automatic logic [63:0] write_mask(input logic [7:0] strobe);
    logic [63:0] mask;
    begin
      mask = 64'd0;
      for (int unsigned byte_idx = 0; byte_idx < 8; byte_idx++) begin
        mask[byte_idx*8 +: 8] = {8{strobe[byte_idx]}};
      end
      return mask;
    end
  endfunction

  function automatic logic [63:0] merge_write(
    input logic [63:0] old_value,
    input logic [63:0] new_value,
    input logic [7:0]  strobe
  );
    logic [63:0] mask;
    begin
      mask = write_mask(strobe);
      return (old_value & ~mask) | (new_value & mask);
    end
  endfunction

  function automatic logic [47:0] merge_write48(
    input logic [47:0] old_value,
    input logic [47:0] new_value,
    input logic [5:0]  strobe
  );
    logic [47:0] merged_value;
    begin
      merged_value = old_value;
      for (int unsigned byte_idx = 0; byte_idx < 6; byte_idx++) begin
        if (strobe[byte_idx]) begin
          merged_value[byte_idx*8 +: 8] =
              new_value[byte_idx*8 +: 8];
        end
      end
      return merged_value;
    end
  endfunction

  assign reg_req_ready_o  = !rsp_valid_q;
  assign reg_rsp_valid_o  = rsp_valid_q;
  assign reg_rsp_rdata_o  = rsp_data_q;
  assign reg_rsp_status_o = rsp_status_q;

  assign config_idle = cmd_ingress_idle_i
                     && cfe_idle_i
                     && ts_idle_i
                     && (&eng_quiescent_i)
                     && l1_idle_i
                     && mif_idle_i
                     && program_idle_i;
  assign core_idle_o = config_idle && s_axi_idle_i;
  assign all_drain_idle = ts_quiescent_i
                        && (&eng_quiescent_i)
                        && l1_idle_i
                        && mif_idle_i
                        && program_idle_i
                        && s_axi_idle_i;
  assign reset_requested = soft_reset_req_i || csr_soft_reset_req_q;

  assign accept_new_cmd_o = start_q && !stop_q
                          && (reset_state_q == RESET_IDLE)
                          && !power_down_req_i;
  assign cfe_quiesce_o = (reset_state_q != RESET_IDLE)
                       || ((power_down_req_i || stop_q)
                           && cmd_ingress_idle_i && program_idle_i);
  assign ts_quiesce_o  = (reset_state_q != RESET_IDLE)
                       || ((power_down_req_i || stop_q)
                           && cmd_ingress_idle_i && program_idle_i
                           && cfe_idle_i);
  assign eng_abort_o   = {4{reset_state_q == RESET_DRAIN}};
  assign soft_reset_done_o = reset_state_q == RESET_DONE;
  assign power_down_ack_o = power_down_req_i && core_idle_o && stop_q;
  assign task_terminal_ready_o = 1'b1;

  assign irq_done_o      = irq_status_q[0] && !irq_mask_q[0];
  assign irq_exception_o = irq_status_q[1] && !irq_mask_q[1];
  assign irq_error_o     = irq_status_q[2] && !irq_mask_q[2];

  assign input_base_o          = input_base_q;
  assign weight_base_o         = weight_base_q;
  assign work_base_o           = work_base_q;
  assign output_base_o         = output_base_q;
  assign kv_base_o             = kv_base_q;
  assign m_axi_addr_base_o     = m_axi_addr_base_q;
  assign m_axi_addr_limit_o    = m_axi_addr_limit_q;
  assign param_l1_base_o       = param_l1_base_q;
  assign param_l1_limit_o      = param_l1_limit_q;
  assign param_lock_o          = param_lock_q;
  assign l1_host_access_enable_o = l1_host_access_enable_q;
  assign module_clk_enable_o   = module_clk_enable_q;
  assign wdt_enable_o          = wdt_enable_q;
  assign wdt_timeout_cycles_o  = wdt_timeout_cycles_q;
  assign program_addr_o = program_addr_q;
  assign program_command_count_o = program_command_count_q;
  assign program_position_o = program_position_q;
  assign program_valid_tokens_o = program_valid_tokens_q;

  assign program_last_beat_addr = {1'b0, program_addr_q}
    + ({17'd0, program_command_count_q} << 4) - 49'd8;
  assign program_range_valid = (program_command_count_q != 0)
    && !program_last_beat_addr[48]
    && (program_addr_q >= m_axi_addr_base_q)
    && (program_last_beat_addr[47:0] <= m_axi_addr_limit_q);

  logic [2:0] numeric_status, numeric_clear;
  logic [2:0][31:0] numeric_count;
  logic [2:0][15:0] numeric_first_command;
  // 诊断保持到软件主动清除，软件复位计算流水不会清除 LSC 中的记录。
  assign numeric_clear = {3{reg_req_valid_i && reg_req_ready_o &&
    reg_req_write_i && !reg_req_space_i && reg_req_addr_i == 16'h0380 &&
    reg_req_wstrb_i[0]}} & reg_req_wdata_i[2:0];
  npu_numeric_monitor u_numeric_monitor (
    .clk_i, .reset_n, .event_i(numeric_event_i), .secondary_event_i(numeric_secondary_event_i), .clear_i(numeric_clear),
    .status_o(numeric_status), .count_o(numeric_count),
    .first_command_o(numeric_first_command)
  );

  always_comb begin
    csr_read_data = 64'd0;
    if (!reg_req_space_i) begin
      unique case (reg_req_addr_i)
        16'h0000: csr_read_data = 64'h0000_0001_0001_0001;
        /*
         * Base ISA plus external 256-byte descriptor fetch, GROUP_REQUANT v2 and
         * Dynamic-A8 and cached GROUP_REQUANT_INLINE.  Software must check these bits
         * before submitting descriptor-only fields 48/50 or field 55.
         */
        16'h0008: csr_read_data = 64'h0000_0000_0000_1fe7;
        16'h0010: csr_read_data = {32'd0, 8'd8, 8'd40, 8'd48, 8'd64};
        16'h0018: csr_read_data = {16'd0, 8'd5, 8'(L1_BANKS), 32'(L1_BYTES)};
        16'h0020: csr_read_data = {36'd0, 4'b1011, 8'd8, 8'd16, 8'd8};
        16'h0028: csr_read_data = {46'd0, 10'h3ff, 8'd8};
        16'h0030: csr_read_data = {16'd0, 16'd4096, 7'd0, 4'b0001,
                                  13'h1fff, 8'd4};
        16'h0040: csr_read_data = {62'd0, stop_q, start_q};
        /*
         * A CSR read makes s_axi_idle_i false while the response is in
         * flight.  Report functional idle here so the read transaction does
         * not clear its own IDLE indication and defeat software polling.
         */
        16'h0048: csr_read_data = {
          58'd0,
          (reset_state_q != RESET_IDLE),
          (config_idle && stop_q),
          fault_valid_q,
          accept_new_cmd_o,
          !config_idle,
          config_idle
        };
        16'h0058: csr_read_data = {16'd0, input_base_q};
        16'h0060: csr_read_data = {16'd0, weight_base_q};
        16'h0068: csr_read_data = {16'd0, work_base_q};
        16'h0070: csr_read_data = {16'd0, output_base_q};
        16'h0078: csr_read_data = {16'd0, kv_base_q};
        16'h0080: csr_read_data = {16'd0, m_axi_addr_base_q};
        16'h0088: csr_read_data = {16'd0, m_axi_addr_limit_q};
        16'h00a0: csr_read_data = {61'd0, irq_status_q};
        16'h00a8: csr_read_data = {61'd0, irq_mask_q};
        16'h00b0: csr_read_data = fault_valid_q
                                 ? {52'd0, fault_command_id_q} : 64'd0;
        16'h00b8: csr_read_data = fault_valid_q
                                 ? {16'd0, fault_addr_q} : 64'd0;
        16'h00c0: csr_read_data = fault_valid_q
                                 ? {44'd0, fault_opcode_q, fault_engine_q,
                                    fault_status_q} : 64'd0;
        16'h00d0: csr_read_data = {43'd0, param_l1_base_q};
        16'h00d8: csr_read_data = {42'd0, param_l1_limit_q};
        16'h00e0: csr_read_data = {63'd0, param_lock_q};
        16'h00e8: csr_read_data = {61'd0, reset_reason_q};
        16'h00f0: csr_read_data = {63'd0, l1_host_access_enable_q};
        16'h02c0: csr_read_data = {63'd0, wdt_enable_q};
        16'h02c8: csr_read_data = {32'd0, wdt_timeout_cycles_q};
        16'h02d0: csr_read_data = {56'd0, module_clk_enable_q};
        16'h0300: csr_read_data = {16'd0, program_addr_q};
        16'h0308: csr_read_data = {32'd0, program_command_count_q};
        16'h0310: csr_read_data = 64'd0;
        16'h0318: csr_read_data = {
          48'd0, program_error_status_latched_q, 5'd0,
          program_error_latched_q, program_done_latched_q, program_busy_i
        };
        16'h0320: csr_read_data = {32'd0, program_submitted_count_i};
        16'h0328: csr_read_data = {32'd0, program_completed_count_i};
        16'h0330: csr_read_data = {
          program_valid_tokens_q, program_position_q
        };
        16'h0380: csr_read_data = {61'd0,numeric_status};
        16'h0388: csr_read_data = {32'd0,numeric_count[0]};
        16'h0390: csr_read_data = {32'd0,numeric_count[1]};
        16'h0398: csr_read_data = {32'd0,numeric_count[2]};
        16'h03a0: csr_read_data = {48'd0,numeric_first_command[0]};
        16'h03a8: csr_read_data = {48'd0,numeric_first_command[1]};
        16'h03b0: csr_read_data = {48'd0,numeric_first_command[2]};
        default:  csr_read_data = 64'd0;
      endcase
    end
  end

  always_ff @(posedge clk_i) begin
    if (!reset_n) begin
      rsp_valid_q                  <= 1'b0;
      rsp_data_q                   <= 64'd0;
      rsp_status_q                 <= 2'b00;
      start_q                      <= 1'b0;
      stop_q                       <= 1'b1;
      irq_status_q                 <= 3'd0;
      irq_mask_q                   <= 3'b111;
      fault_valid_q                <= 1'b0;
      fault_command_id_q           <= 12'd0;
      fault_engine_q               <= 4'd0;
      fault_opcode_q               <= 8'd0;
      fault_status_q               <= NPU_STATUS_SUCCESS;
      fault_addr_q                 <= 48'd0;
      reset_reason_q               <= 3'b001;
      input_base_q                 <= 48'd0;
      weight_base_q                <= 48'd0;
      work_base_q                  <= 48'd0;
      output_base_q                <= 48'd0;
      kv_base_q                    <= 48'd0;
      m_axi_addr_base_q            <= 48'd0;
      m_axi_addr_limit_q           <= 48'h00ff_ffff_fff8;
      param_l1_base_q              <= 21'd0;
      param_l1_limit_q             <= 22'd0;
      param_lock_q                 <= 1'b0;
      l1_host_access_enable_q      <= 1'b0;
      module_clk_enable_q          <= 8'hff;
      wdt_enable_q                 <= 1'b0;
      wdt_timeout_cycles_q         <= 32'd0;
      program_addr_q               <= 48'd0;
      program_command_count_q      <= 32'd0;
      program_position_q           <= 32'd0;
      program_valid_tokens_q       <= 32'd1;
      program_done_d_q             <= 1'b0;
      program_error_d_q            <= 1'b0;
      program_busy_d_q             <= 1'b0;
      program_completed_d_q        <= 32'd0;
      program_done_latched_q       <= 1'b0;
      program_error_latched_q      <= 1'b0;
      program_error_status_latched_q <= 8'd0;
      reset_state_q                <= RESET_IDLE;
      csr_soft_reset_req_q         <= 1'b0;
      single_step_pulse_o          <= 1'b0;
      internal_soft_reset_pulse_o  <= 1'b0;
      interface_error_clear_o      <= 1'b0;
      wdt_kick_o                   <= 1'b0;
      program_start_pulse_o        <= 1'b0;
      program_clear_pulse_o        <= 1'b0;
    end else begin
      single_step_pulse_o         <= 1'b0;
      internal_soft_reset_pulse_o <= 1'b0;
      interface_error_clear_o     <= 1'b0;
      wdt_kick_o                  <= 1'b0;
      program_start_pulse_o       <= 1'b0;
      program_clear_pulse_o       <= 1'b0;
      program_done_d_q            <= program_done_i;
      program_error_d_q           <= program_error_i;
      program_busy_d_q            <= program_busy_i;
      program_completed_d_q       <= program_completed_count_i;

      if (rsp_valid_q && reg_rsp_ready_i) begin
        rsp_valid_q <= 1'b0;
      end

      if (reg_req_valid_i && reg_req_ready_o) begin
        rsp_valid_q  <= 1'b1;
        rsp_data_q   <= reg_req_write_i ? 64'd0 : csr_read_data;
        rsp_status_q <= (reg_req_addr_i[2:0] == 3'd0) ? 2'b00 : 2'b10;

        if (reg_req_write_i && (reg_req_addr_i[2:0] == 3'd0)
            && !reg_req_space_i) begin
          unique case (reg_req_addr_i)
            16'h0000, 16'h0008, 16'h0010, 16'h0018,
            16'h0020, 16'h0028, 16'h0030, 16'h0048,
            16'h00b0, 16'h00b8, 16'h00c0, 16'h00e8,
            16'h0388, 16'h0390, 16'h0398,
            16'h03a0, 16'h03a8, 16'h03b0: begin
              rsp_status_q <= 2'b10;
            end

            16'h0040: begin
              if ((|(reg_req_wdata_i & write_mask(reg_req_wstrb_i)
                    & ~64'hf))
                  || (reg_req_wdata_i[0] && reg_req_wdata_i[1])) begin
                rsp_status_q <= 2'b10;
              end else begin
                if (reg_req_wdata_i[0]) begin
                  start_q <= 1'b1;
                  stop_q  <= 1'b0;
                end
                if (reg_req_wdata_i[1]) begin
                  start_q <= 1'b0;
                  stop_q  <= 1'b1;
                end
                if (reg_req_wdata_i[2]) begin
                  csr_soft_reset_req_q <= 1'b1;
                end
                if (reg_req_wdata_i[3] && stop_q && config_idle) begin
                  single_step_pulse_o <= 1'b1;
                end
              end
            end

            16'h0058: begin
              if (!config_idle || (|reg_req_wdata_i[63:40])
                  || (|reg_req_wdata_i[2:0])) begin
                rsp_status_q <= 2'b10;
              end else begin
                input_base_q <= merge_write48(input_base_q,
                                              reg_req_wdata_i[47:0],
                                              reg_req_wstrb_i[5:0]);
              end
            end
            16'h0060: begin
              if (!config_idle || (|reg_req_wdata_i[63:40])
                  || (|reg_req_wdata_i[2:0])) begin
                rsp_status_q <= 2'b10;
              end else begin
                weight_base_q <= merge_write48(weight_base_q,
                                               reg_req_wdata_i[47:0],
                                               reg_req_wstrb_i[5:0]);
              end
            end
            16'h0068: begin
              if (!config_idle || (|reg_req_wdata_i[63:40])
                  || (|reg_req_wdata_i[2:0])) begin
                rsp_status_q <= 2'b10;
              end else begin
                work_base_q <= merge_write48(work_base_q,
                                             reg_req_wdata_i[47:0],
                                             reg_req_wstrb_i[5:0]);
              end
            end
            16'h0070: begin
              if (!config_idle || (|reg_req_wdata_i[63:40])
                  || (|reg_req_wdata_i[2:0])) begin
                rsp_status_q <= 2'b10;
              end else begin
                output_base_q <= merge_write48(output_base_q,
                                               reg_req_wdata_i[47:0],
                                               reg_req_wstrb_i[5:0]);
              end
            end
            16'h0078: begin
              if (!config_idle || (|reg_req_wdata_i[63:40])
                  || (|reg_req_wdata_i[2:0])) begin
                rsp_status_q <= 2'b10;
              end else begin
                kv_base_q <= merge_write48(kv_base_q,
                                           reg_req_wdata_i[47:0],
                                           reg_req_wstrb_i[5:0]);
              end
            end
            16'h0080: begin
              if (!config_idle || (|reg_req_wdata_i[63:40])
                  || (|reg_req_wdata_i[2:0])
                  || (reg_req_wdata_i[47:0] > m_axi_addr_limit_q)) begin
                rsp_status_q <= 2'b10;
              end else begin
                m_axi_addr_base_q <= reg_req_wdata_i[47:0];
              end
            end
            16'h0088: begin
              if (!config_idle || (|reg_req_wdata_i[63:40])
                  || (|reg_req_wdata_i[2:0])
                  || (reg_req_wdata_i[47:0] < m_axi_addr_base_q)) begin
                rsp_status_q <= 2'b10;
              end else begin
                m_axi_addr_limit_q <= reg_req_wdata_i[47:0];
              end
            end
            16'h00a0: begin
              irq_status_q <= irq_status_q
                            & ~(reg_req_wdata_i[2:0]
                                & {3{reg_req_wstrb_i[0]}});
            end
            16'h00a8: begin
              if (|reg_req_wdata_i[63:3]) begin
                rsp_status_q <= 2'b10;
              end else begin
                irq_mask_q <= reg_req_wdata_i[2:0];
              end
            end
            16'h00c8: begin
              if (reg_req_wdata_i[0] && reg_req_wstrb_i[0]) begin
                fault_valid_q          <= 1'b0;
                interface_error_clear_o <= 1'b1;
              end
            end
            16'h00d0: begin
              if (!config_idle || (|reg_req_wdata_i[63:21])
                  || (|reg_req_wdata_i[2:0])
                  || ({1'b0, reg_req_wdata_i[20:0]} > param_l1_limit_q)) begin
                rsp_status_q <= 2'b10;
              end else begin
                param_l1_base_q <= reg_req_wdata_i[20:0];
              end
            end
            16'h00d8: begin
              if (!config_idle || (|reg_req_wdata_i[63:22])
                  || (|reg_req_wdata_i[2:0])
                  || (reg_req_wdata_i[21:0] < {1'b0, param_l1_base_q})
                  || (reg_req_wdata_i[21:0] > 22'(L1_BYTES))) begin
                rsp_status_q <= 2'b10;
              end else begin
                param_l1_limit_q <= reg_req_wdata_i[21:0];
              end
            end
            16'h00e0: begin
              if (reg_req_wdata_i[0] && reg_req_wstrb_i[0]) begin
                if (!l1_write_idle_i) begin
                  rsp_status_q <= 2'b10;
                end else begin
                  param_lock_q <= 1'b1;
                end
              end
            end
            16'h00f0: begin
              if (|reg_req_wdata_i[63:1]) begin
                rsp_status_q <= 2'b10;
              end else begin
                l1_host_access_enable_q <= reg_req_wdata_i[0];
              end
            end
            16'h02c0: begin
              if (|reg_req_wdata_i[63:2]) begin
                rsp_status_q <= 2'b10;
              end else begin
                wdt_enable_q <= reg_req_wdata_i[0];
                if (reg_req_wdata_i[1]) begin
                  wdt_kick_o <= 1'b1;
                end
              end
            end
            16'h02c8: begin
              if (|reg_req_wdata_i[63:32]) begin
                rsp_status_q <= 2'b10;
              end else begin
                wdt_timeout_cycles_q <= reg_req_wdata_i[31:0];
              end
            end
            16'h02d0: begin
              if (|reg_req_wdata_i[63:8]) begin
                rsp_status_q <= 2'b10;
              end else begin
                module_clk_enable_q <= reg_req_wdata_i[7:0];
              end
            end
            16'h0300: begin
              if (!config_idle || (|reg_req_wdata_i[63:40])
                  || (|reg_req_wdata_i[3:0])) begin
                rsp_status_q <= 2'b10;
              end else begin
                program_addr_q <= merge_write48(
                  program_addr_q, reg_req_wdata_i[47:0],
                  reg_req_wstrb_i[5:0]
                );
              end
            end
            16'h0308: begin
              if (!config_idle || (|reg_req_wdata_i[63:32])) begin
                rsp_status_q <= 2'b10;
              end else begin
                if (reg_req_wstrb_i[0])
                  program_command_count_q[7:0] <= reg_req_wdata_i[7:0];
                if (reg_req_wstrb_i[1])
                  program_command_count_q[15:8] <= reg_req_wdata_i[15:8];
                if (reg_req_wstrb_i[2])
                  program_command_count_q[23:16] <= reg_req_wdata_i[23:16];
                if (reg_req_wstrb_i[3])
                  program_command_count_q[31:24] <= reg_req_wdata_i[31:24];
              end
            end
            16'h0310: begin
              if ((|reg_req_wdata_i[63:2])
                  || (reg_req_wdata_i[0] && reg_req_wdata_i[1])
                  || (reg_req_wdata_i[0]
                      && (!config_idle || !accept_new_cmd_o
                          || !program_range_valid))
                  || (reg_req_wdata_i[1] && !program_idle_i)) begin
                rsp_status_q <= 2'b10;
              end else begin
                if (reg_req_wdata_i[0] && reg_req_wstrb_i[0]) begin
                  program_start_pulse_o <= 1'b1;
                end
                if (reg_req_wdata_i[1] && reg_req_wstrb_i[0]) begin
                  program_clear_pulse_o <= 1'b1;
                  /* Keep the legacy PROGRAM_CONTROL.CLEAR operation
                   * compatible with the explicit status W1C. */
                  program_done_latched_q <= 1'b0;
                  program_error_latched_q <= 1'b0;
                  program_error_status_latched_q <= 8'd0;
                end
              end
            end
            /* PROGRAM_STATUS[2:1] are sticky terminal flags.  They use
             * write-one-to-clear semantics so software explicitly retires
             * the event before arming the next program. */
            16'h0318: begin
              if ((|(reg_req_wdata_i & write_mask(reg_req_wstrb_i)
                    & ~64'h6))) begin
                rsp_status_q <= 2'b10;
              end else begin
                if (reg_req_wdata_i[1] && reg_req_wstrb_i[0]) begin
                  program_done_latched_q <= 1'b0;
                end
                if (reg_req_wdata_i[2] && reg_req_wstrb_i[0]) begin
                  program_error_latched_q <= 1'b0;
                  program_error_status_latched_q <= 8'd0;
                end
              end
            end
            16'h0330: begin
              if (!config_idle || (reg_req_wstrb_i != 8'hff) ||
                  (reg_req_wdata_i[63:32] == 0) ||
                  (reg_req_wdata_i[63:32] >
                   NPU_PROGRAM_CONTEXT_MAX_TOKENS) ||
                  (reg_req_wdata_i[31:0] <
                   reg_req_wdata_i[63:32] - 1'b1)) begin
                rsp_status_q <= 2'b10;
              end else begin
                program_position_q <= reg_req_wdata_i[31:0];
                program_valid_tokens_q <= reg_req_wdata_i[63:32];
              end
            end
            default: begin
            end
          endcase
        end
      end

      if (program_done_i && !program_done_d_q) begin
        program_done_latched_q <= 1'b1;
        if (program_error_i) begin
          program_error_latched_q        <= 1'b1;
          program_error_status_latched_q <= program_error_status_i;
          irq_status_q[2] <= 1'b1;
        end else begin
          irq_status_q[0] <= 1'b1;
        end
      end

      /* The sequencer's program_done pulse can be narrower than the
       * register/PLIC bridge sampling interval.  A busy falling edge with
       * equal non-zero submitted/completed counters is the same terminal
       * event, and latches DONE until software acknowledges it.  Qualifying
       * on the falling edge prevents an idle completed program from
       * reasserting the interrupt after every ACK. */
      if (program_busy_d_q && !program_busy_i &&
          (program_submitted_count_i != 32'd0) &&
          (program_completed_count_i == program_submitted_count_i) &&
          !program_error_i) begin
        program_done_latched_q <= 1'b1;
        irq_status_q[0] <= 1'b1;
      end

      /* Some sequencers keep program_busy asserted until the final status
       * read, so there is no observable busy falling edge.  The monotonic
       * completed counter is an equivalent terminal event and is sampled
       * here to make DONE sticky before the value crosses the PLIC bridge. */
      if ((program_completed_count_i != 32'd0) &&
          (program_completed_count_i == program_submitted_count_i) &&
          (program_completed_count_i != program_completed_d_q) &&
          !program_error_i) begin
        program_done_latched_q <= 1'b1;
        irq_status_q[0] <= 1'b1;
      end

      /* Preserve an error even when the sequencer only exposes it for one
       * cycle.  The delayed copy prevents an already-observed level from
       * reasserting the flag after a software W1C. */
      if (program_error_i && !program_error_d_q) begin
        program_error_latched_q        <= 1'b1;
        program_error_status_latched_q <= program_error_status_i;
        /* error_o is normally asserted together with done_o, but the
         * sequencer can expose an error level while the completion pulse is
         * already gone.  Keep the PLIC cause sticky for that case too. */
        irq_status_q[2] <= 1'b1;
      end

      if (task_terminal_valid_i && task_terminal_ready_o) begin
        if ((task_status_i == NPU_STATUS_SUCCESS)
            && task_irq_on_success_i) begin
          irq_status_q[0] <= 1'b1;
        end else if ((task_status_i != NPU_STATUS_SUCCESS)
                     && task_irq_on_error_i) begin
          if ((task_status_i == NPU_STATUS_TIMEOUT)
              || (task_status_i == NPU_STATUS_NUMERIC_EXCEPTION)) begin
            irq_status_q[1] <= 1'b1;
          end else begin
            irq_status_q[2] <= 1'b1;
          end
        end
        if ((task_status_i != NPU_STATUS_SUCCESS) && !fault_valid_q) begin
          fault_valid_q      <= 1'b1;
          fault_command_id_q <= task_command_id_i;
          fault_engine_q     <= task_engine_i;
          fault_opcode_q     <= task_opcode_i;
          fault_status_q     <= task_status_i;
          fault_addr_q       <= task_fault_addr_i;
        end
      end else if (interface_error_valid_i && !fault_valid_q) begin
        fault_valid_q      <= 1'b1;
        fault_command_id_q <= 12'hfff;
        fault_engine_q     <= 4'd0;
        fault_opcode_q     <= 8'd0;
        fault_status_q     <= interface_error_status_i;
        fault_addr_q       <= interface_error_addr_i;
        irq_status_q[2]    <= 1'b1;
      end else if (program_done_i && !program_done_d_q
                   && program_error_i && !fault_valid_q) begin
        fault_valid_q      <= 1'b1;
        fault_command_id_q <= 12'hfff;
        fault_engine_q     <= 4'd0;
        fault_opcode_q     <= 8'd0;
        fault_status_q     <= program_error_status_i;
        fault_addr_q       <= program_addr_q
                            + {12'd0, program_submitted_count_i, 4'd0};
      end else if (wdt_timeout_i && !fault_valid_q) begin
        fault_valid_q      <= 1'b1;
        fault_command_id_q <= 12'hfff;
        fault_engine_q     <= 4'd0;
        fault_opcode_q     <= 8'd0;
        fault_status_q     <= NPU_STATUS_TIMEOUT;
        fault_addr_q       <= 48'd0;
        irq_status_q[2]    <= 1'b1;
        reset_reason_q[2]  <= 1'b1;
      end

      unique case (reset_state_q)
        RESET_IDLE: begin
          if (reset_requested) begin
            start_q      <= 1'b0;
            stop_q       <= 1'b1;
            reset_state_q <= RESET_DRAIN;
          end
        end
        RESET_DRAIN: begin
          if (all_drain_idle) begin
            internal_soft_reset_pulse_o <= 1'b1;
            reset_reason_q[1]           <= 1'b1;
            param_lock_q                <= 1'b0;
            l1_host_access_enable_q     <= 1'b0;
            irq_status_q                <= 3'd0;
            reset_state_q               <= RESET_WAIT_INTERNAL;
          end
        end
        RESET_WAIT_INTERNAL: begin
          if (internal_soft_reset_done_i) begin
            csr_soft_reset_req_q <= 1'b0;
            reset_state_q        <= RESET_DONE;
          end
        end
        RESET_DONE: begin
          if (!soft_reset_req_i && !csr_soft_reset_req_q) begin
            reset_state_q <= RESET_IDLE;
          end
        end
        default: reset_state_q <= RESET_IDLE;
      endcase
    end
  end

endmodule
