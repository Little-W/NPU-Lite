`timescale 1ns/1ps

/* CModel-vs-RTL 0-LSB parity testbench for Matrix MQR2 / MQR3 / MQR4
 * (desc v2 16B wide, desc v3 8B compact wide, desc v4 Dual-A8 & batch4,
 * profile v2 8B & profile v3 4B compact, affine W4 zero_point, row_scale,
 * RNE rounding & INT16 saturation boundaries). */
module tb_npu_cmodel_rtl_mqr_parity #(
  parameter int unsigned PHYSICAL_PE_COUNT = 16
);
  import npu_engine_pkg::*;

  localparam integer MEM_BYTES = 262144;

  logic clk;
  logic reset_n;
  logic stall_mode;

  logic task_valid;
  logic task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic task_outer_supported;
  logic local_psum_valid;
  logic matrix_pe_issue;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;

  logic l1_req_valid, l1_req_ready, l1_req_write;
  logic [20:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid, l1_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;

  logic panel_req_valid, panel_req_ready, panel_req_write;
  logic panel_req_b_only, panel_req_compact_a;
  logic [1:0] panel_req_dtype;
  logic [20:0] panel_req_a_base, panel_req_b_base, panel_req_c_base;
  logic [14:0] panel_req_group;
  logic [2:0] panel_req_pair;
  logic [16*64-1:0] panel_req_wdata;
  logic panel_rsp_valid, panel_rsp_ready;
  logic [32*64-1:0] panel_rsp_rdata;
  logic [2:0] panel_rsp_status;
  logic panel_pending_q;
  logic [32*64-1:0] panel_data_q;

  logic fast_req_valid, fast_req_ready, fast_rsp_valid, fast_rsp_ready;
  logic [20:0] fast_req_addr;
  logic [3:0] fast_req_mask;
  logic [255:0] fast_rsp_data, fast_snapshot;
  logic [2:0] fast_rsp_status;
  logic fast_fifo_valid, fast_fifo_ready;
  logic [322:0] fast_head;
  longint unsigned fast_clock_q;

  wire fast_request_allowed = !stall_mode || (fast_clock_q % 7 != 0);
  wire fast_response_allowed = !stall_mode || (fast_clock_q % 11 >= 3);
  wire fast_bad = ({1'b0, fast_req_addr} + 22'd32) > 22'(MEM_BYTES);
  assign fast_req_ready = fast_fifo_ready && fast_request_allowed;
  assign fast_rsp_valid = fast_fifo_valid && (fast_clock_q >= fast_head[322:259]) && fast_response_allowed;
  assign {fast_rsp_status, fast_rsp_data} = fast_head[258:0];

  always_comb begin
    fast_snapshot = '0;
    for (integer j = 0; j < 32; j++) begin
      if (fast_req_valid && !fast_bad)
        fast_snapshot[j*8 +: 8] = l1.mem[fast_req_addr + j];
    end
  end

  npu_sync_fifo #(
    .WIDTH(323), .DEPTH(8), .CUT_READY(1), .REGISTER_STORAGE(1)
  ) u_fast_responses (
    .clk_i(clk), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(fast_req_valid && fast_request_allowed),
    .s_ready_o(fast_fifo_ready),
    .s_data_i({fast_clock_q + 64'd3, fast_bad ? 3'd1 : 3'd0, fast_snapshot}),
    .m_valid_o(fast_fifo_valid),
    .m_ready_i(fast_rsp_valid && fast_rsp_ready),
    .m_data_o(fast_head),
    .empty_after_o()
  );

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n)
      fast_clock_q <= 64'd0;
    else
      fast_clock_q <= fast_clock_q + 64'd1;
  end

  npu_matrix_engine #(
    .OUTER_ENABLE(1'b1),
    .SCALAR_ENABLE(1'b0),
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),
    .W4A8_ONLY(1'b0),
    .MQR1_REQUANT_ENABLE(1'b1),
    .BASE_MUL_ROWS(8),
    .BASE_MUL_COLS(16)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .fast_l1_req_valid_o(fast_req_valid),
    .fast_l1_req_ready_i(fast_req_ready),
    .fast_l1_req_addr_o(fast_req_addr),
    .fast_l1_req_mask_o(fast_req_mask),
    .fast_l1_rsp_valid_i(fast_rsp_valid),
    .fast_l1_rsp_ready_o(fast_rsp_ready),
    .fast_l1_rsp_data_i(fast_rsp_data),
    .fast_l1_rsp_status_i(fast_rsp_status),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .task_outer_supported_o(task_outer_supported),
    .local_psum_valid_o(local_psum_valid),
    .matrix_pe_issue_o(matrix_pe_issue),
    /* verilator lint_off PINCONNECTEMPTY */
    .matrix_compute_window_cycles_o(),
    .matrix_active_step_cycles_o(),
    .matrix_active_pe_slots_o(),
    .matrix_available_pe_slots_o(),
    .numeric_event_o(),
    .shared_pe_req_valid_i(1'b0),
    .shared_pe_req_ready_o(),
    .shared_pe_req_local_tag_i(11'd0),
    .shared_pe_req_elementwise_i(1'b1),
    .shared_pe_req_dtype_a_i(NPU_DTYPE_INT8),
    .shared_pe_req_dtype_b_i(NPU_DTYPE_INT8),
    .shared_pe_req_group_enable_i(4'b0001),
    .shared_pe_req_operand_a_i('0),
    .shared_pe_req_operand_b_i('0),
    .shared_pe_rsp_valid_o(),
    .shared_pe_rsp_local_tag_o(),
    .shared_pe_rsp_elementwise_o(),
    .shared_pe_rsp_dtype_a_o(),
    .shared_pe_rsp_dtype_b_o(),
    .shared_pe_rsp_group_enable_o(),
    .shared_pe_rsp_pair_valid_o(),
    .shared_pe_rsp_error_o(),
    .shared_pe_rsp_dot_contributions_o(),
    .shared_pe_rsp_element_count_o(),
    .shared_pe_rsp_elements_o(),
    /* verilator lint_on PINCONNECTEMPTY */
    .done_valid_o(done_valid),
    .done_ready_i(1'b1),
    .done_status_o(done_status),
    .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .l1_req_valid_o(l1_req_valid),
    .l1_req_ready_i(l1_req_ready),
    .l1_req_write_o(l1_req_write),
    .l1_req_addr_o(l1_req_addr),
    .l1_req_wdata_o(l1_req_wdata),
    .l1_req_wstrb_o(l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid),
    .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata),
    .l1_rsp_status_i(l1_rsp_status),
    .panel_req_valid_o(panel_req_valid),
    .panel_req_ready_i(panel_req_ready),
    .panel_req_write_o(panel_req_write),
    .panel_req_b_only_o(panel_req_b_only),
    .panel_req_compact_a_o(panel_req_compact_a),
    .panel_req_dtype_o(panel_req_dtype),
    .panel_req_a_base_o(panel_req_a_base),
    .panel_req_b_base_o(panel_req_b_base),
    .panel_req_c_base_o(panel_req_c_base),
    .panel_req_group_o(panel_req_group),
    .panel_req_pair_o(panel_req_pair),
    .panel_req_wdata_o(panel_req_wdata),
    .panel_rsp_valid_i(panel_rsp_valid),
    .panel_rsp_ready_o(panel_rsp_ready),
    .panel_rsp_rdata_i(panel_rsp_rdata),
    .panel_rsp_status_i(panel_rsp_status)
  );

  npu_pipelined_memory_model #(
    .ADDR_W(21),
    .MEM_BYTES(MEM_BYTES),
    .QUEUE_DEPTH(16),
    .RESPONSE_LATENCY(4)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .stall_mode_i(stall_mode),
    .req_valid_i(l1_req_valid),
    .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status)
  );

  assign panel_req_ready = !panel_pending_q || (panel_rsp_valid && panel_rsp_ready);
  assign panel_rsp_valid = panel_pending_q;
  assign panel_rsp_rdata = panel_data_q;
  assign panel_rsp_status = 3'd0;

  function automatic logic panel_lane_enabled(input integer lane);
    if (panel_req_write || panel_req_dtype == NPU_DTYPE_INT32)
      return lane < 16;
    if (panel_req_b_only)
      return lane >= 16 && lane < 32;
    if (lane < 16)
      return 1'b1;
    if (panel_req_dtype == NPU_DTYPE_INT4)
      return lane < 32;
    if (panel_req_dtype == NPU_DTYPE_INT8)
      return lane < 24;
    return lane < 20;
  endfunction

  function automatic integer panel_lane_address(input integer lane);
    logic [20:0] address;
    if (panel_req_write || panel_req_dtype == NPU_DTYPE_INT32)
      address = panel_req_c_base + ({18'd0, panel_req_pair} << 7) + 21'(lane << 3);
    else if (lane < 16)
      address = panel_req_a_base +
        (panel_req_compact_a ? 21'd0 : ({6'd0, panel_req_group} << 7)) + 21'(lane << 3);
    else
      address = panel_req_b_base +
        ({6'd0, panel_req_group} <<
         (panel_req_dtype == NPU_DTYPE_INT4 ? 7 :
          panel_req_dtype == NPU_DTYPE_INT8 ? 6 : 5)) + 21'((lane - 16) << 3);
    return 32'(address);
  endfunction

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      panel_pending_q <= 1'b0;
      panel_data_q <= '0;
    end else begin
      if (panel_rsp_valid && panel_rsp_ready)
        panel_pending_q <= 1'b0;
      if (panel_req_valid && panel_req_ready) begin
        panel_pending_q <= 1'b1;
        for (integer lane = 0; lane < 32; lane = lane + 1) begin
          if (panel_lane_enabled(lane)) begin
            panel_data_q[lane*64 +: 64] <= {
              l1.mem[panel_lane_address(lane) + 7],
              l1.mem[panel_lane_address(lane) + 6],
              l1.mem[panel_lane_address(lane) + 5],
              l1.mem[panel_lane_address(lane) + 4],
              l1.mem[panel_lane_address(lane) + 3],
              l1.mem[panel_lane_address(lane) + 2],
              l1.mem[panel_lane_address(lane) + 1],
              l1.mem[panel_lane_address(lane)]
            };
            if (panel_req_write && lane < 16) begin
              for (integer b = 0; b < 8; b = b + 1)
                l1.mem[panel_lane_address(lane) + b] = panel_req_wdata[lane*64 + b*8 +: 8];
            end
          end else begin
            panel_data_q[lane*64 +: 64] <= 64'd0;
          end
        end
      end
    end
  end

  wire unused_tb_signals = ^{task_outer_supported, local_psum_valid, matrix_pe_issue, fast_req_mask};

  always #5 clk = ~clk;

  initial begin
    string vec_path;
    integer fd, rc;
    string tok, case_name;
    integer case_id, n_regions, n_cmds, c_idx, cmd_idx, cmd_op, n_checks, r_idx, b_idx;
    integer reg_addr, reg_len, chk_addr, chk_len;
    longint unsigned exp_progress;
    integer byte_val;
    integer passed_cases, passed_cmds, total_bytes_checked, total_cases;
    integer timeout;

    clk = 1'b0;
    reset_n = 1'b0;
    stall_mode = $test$plusargs("l1_stalls");
    task_valid = 1'b0;
    opcode = NPU_MATRIX_GROUP_REQUANT_GEMM;
    command_id = 12'h200;
    desc = '0;
    passed_cases = 0;
    passed_cmds = 0;
    total_bytes_checked = 0;
    total_cases = -1;

    if (!$value$plusargs("vectors=%s", vec_path))
      $fatal(1, "Missing +vectors=<path>");

    for (integer i = 0; i < MEM_BYTES; i++)
      l1.mem[i] = 8'd0;

    repeat (5) @(posedge clk);
    reset_n = 1'b1;
    repeat (2) @(posedge clk);

    fd = $fopen(vec_path, "r");
    if (fd == 0)
      $fatal(1, "Cannot open vector file %s", vec_path);

    while ($fscanf(fd, "%s", tok) == 1) begin
      if (tok == "TOTAL_CASES") begin
        rc = $fscanf(fd, "%d", total_cases);
        if (rc != 1) $fatal(1, "Failed reading TOTAL_CASES");
      end else if (tok == "CASE") begin
        rc = $fscanf(fd, "%d %s", case_id, case_name);
        if (rc != 2) $fatal(1, "Failed reading CASE header");

        for (integer i = 0; i < 32'h16000; i++)
          l1.mem[i] = 8'd0;

        rc = $fscanf(fd, "%s %d", tok, n_regions);
        if (rc != 2 || tok != "MEM_INIT")
          $fatal(1, "Case %0d: expected MEM_INIT", case_id);
        for (r_idx = 0; r_idx < n_regions; r_idx++) begin
          rc = $fscanf(fd, "%s %x %d", tok, reg_addr, reg_len);
          if (rc != 3 || tok != "REGION")
            $fatal(1, "Case %0d: expected REGION", case_id);
          for (b_idx = 0; b_idx < reg_len; b_idx++) begin
            rc = $fscanf(fd, "%x", byte_val);
            if (rc != 1) $fatal(1, "Case %0d: failed reading REGION byte", case_id);
            l1.mem[reg_addr + b_idx] = byte_val[7:0];
          end
        end

        rc = $fscanf(fd, "%s %d", tok, n_cmds);
        if (rc != 2 || tok != "NUM_CMDS")
          $fatal(1, "Case %0d: expected NUM_CMDS", case_id);

        for (c_idx = 0; c_idx < n_cmds; c_idx++) begin
          rc = $fscanf(fd, "%s %d %x %d", tok, cmd_idx, cmd_op, exp_progress);
          if (rc != 4 || tok != "CMD")
            $fatal(1, "Case %0d cmd %0d: expected CMD", case_id, c_idx);

          rc = $fscanf(fd, "%s", tok);
          if (rc != 1 || tok != "DESC")
            $fatal(1, "Case %0d cmd %0d: expected DESC", case_id, c_idx);
          desc = '0;
          for (b_idx = 0; b_idx < 256; b_idx++) begin
            rc = $fscanf(fd, "%x", byte_val);
            if (rc != 1) $fatal(1, "Case %0d cmd %0d: failed reading DESC", case_id, c_idx);
            desc[b_idx*8 +: 8] = byte_val[7:0];
          end

          timeout = 0;
          while (!task_ready && timeout < 2000) begin
            @(posedge clk);
            timeout++;
          end
          if (!task_ready)
            $fatal(1, "Case %0d (%s) cmd %0d: task_ready timeout", case_id, case_name, cmd_idx);

          @(negedge clk);
          opcode = cmd_op[7:0];
          command_id = 12'((case_id << 4) | cmd_idx);
          task_valid = 1'b1;
          @(negedge clk);
          task_valid = 1'b0;

          timeout = 0;
          while (!done_valid && timeout < 200000) begin
            @(posedge clk);
            timeout++;
          end
          if (!done_valid)
            $fatal(1, "Case %0d (%s) cmd %0d: TIMEOUT after %0d cycles (gr_state=%0d)",
                   case_id, case_name, cmd_idx, timeout,
                   dut.u_group_requant_controller.control_q.state_q);
          if (done_status != NPU_STATUS_SUCCESS)
            $fatal(1, "Case %0d (%s) cmd %0d: status=%0d fault=%h (expected SUCCESS)",
                   case_id, case_name, cmd_idx, done_status, done_fault_addr);
          if (done_progress != exp_progress)
            $fatal(1, "Case %0d (%s) cmd %0d: progress=%0d expected=%0d",
                   case_id, case_name, cmd_idx, done_progress, exp_progress);

          rc = $fscanf(fd, "%s %d", tok, n_checks);
          if (rc != 2 || tok != "CHECK_REGIONS")
            $fatal(1, "Case %0d cmd %0d: expected CHECK_REGIONS", case_id, c_idx);

          for (r_idx = 0; r_idx < n_checks; r_idx++) begin
            rc = $fscanf(fd, "%s %x %d", tok, chk_addr, chk_len);
            if (rc != 3 || tok != "CHECK")
              $fatal(1, "Case %0d cmd %0d: expected CHECK", case_id, c_idx);
            for (b_idx = 0; b_idx < chk_len; b_idx++) begin
              rc = $fscanf(fd, "%x", byte_val);
              if (rc != 1) $fatal(1, "Case %0d cmd %0d: failed reading CHECK byte", case_id, c_idx);
              if (l1.mem[chk_addr + b_idx] !== byte_val[7:0]) begin
                $fatal(1, "Case %0d (%s) cmd %0d MISMATCH at L1[0x%06x] (off=%0d): got=0x%02x expected=0x%02x",
                       case_id, case_name, cmd_idx, chk_addr + b_idx, b_idx,
                       l1.mem[chk_addr + b_idx], byte_val[7:0]);
              end
              total_bytes_checked++;
            end
          end

          rc = $fscanf(fd, "%s", tok);
          if (rc != 1 || tok != "END_CMD")
            $fatal(1, "Case %0d cmd %0d: expected END_CMD, got %s", case_id, c_idx, tok);

          @(posedge clk);
          passed_cmds++;
        end

        rc = $fscanf(fd, "%s", tok);
        if (rc != 1 || tok != "END_CASE")
          $fatal(1, "Case %0d: expected END_CASE, got %s", case_id, tok);
        passed_cases++;
      end else begin
        $fatal(1, "Unexpected token: %s", tok);
      end
    end

    $fclose(fd);
    if (total_cases <= 0 || passed_cases != total_cases)
      $fatal(1, "Case count mismatch: passed=%0d total=%0d", passed_cases, total_cases);

    $display("MQR_CMODEL_RTL_PARITY_PASS pe=%0d cases=%0d cmds=%0d bytes=%0d stalls=%0d",
             PHYSICAL_PE_COUNT, passed_cases, passed_cmds, total_bytes_checked, stall_mode);
    $finish;
  end
endmodule
