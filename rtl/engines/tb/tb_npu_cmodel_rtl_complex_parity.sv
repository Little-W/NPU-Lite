module tb_npu_cmodel_rtl_complex_parity #(
  parameter bit FP16_FMA_ENABLED = 1'b1,
  parameter int ONLINE_LANES = 4,
  parameter bit NATIVE_FMA_FAST_PATH = 1'b0
);
  import npu_engine_pkg::*;

  logic clk;
  logic reset_n;
  logic task_valid;
  logic task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic done_valid;
  logic done_ready;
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

  logic l1_write_req_valid, l1_write_req_ready;
  logic [20:0] l1_write_req_addr;
  logic [63:0] l1_write_req_wdata;
  logic [7:0] l1_write_req_wstrb;
  logic l1_write_rsp_valid, l1_write_rsp_ready;
  logic [2:0] l1_write_rsp_status;

  npu_rtl_pkg::npu_numeric_event_t numeric_event;
  wire unused_write_intent;
  wire [20:0] unused_write_intent_addr;

  // 128-bit PV wide-read responder matching tb_npu_complex_engine.sv.
  logic wide_req_valid, wide_req_ready, wide_rsp_valid, wide_rsp_ready;
  logic [20:0] wide_req_addr;
  logic [127:0] wide_rsp_data, wide_snapshot;
  logic [2:0] wide_rsp_status;
  logic wide_fifo_valid, wide_fifo_ready;
  logic [194:0] wide_head;
  longint unsigned wide_clock_q;
  integer wide_accepts, wide_returns;
  wire wide_allow = !$test$plusargs("stall") || (wide_clock_q % 7 != 2);
  wire wide_response_allow = !$test$plusargs("stall") || (wide_clock_q % 11 >= 3);

  assign wide_req_ready = wide_fifo_ready && wide_allow;
  assign wide_rsp_valid = wide_fifo_valid && (wide_clock_q >= wide_head[194:131]) && wide_response_allow;
  assign {wide_rsp_status, wide_rsp_data} = wide_head[130:0];

  always_comb begin
    wide_snapshot = 128'd0;
    for (integer b = 0; b < 16; b = b + 1) begin
      if (wide_req_valid && (wide_req_addr + b < 2097152))
        wide_snapshot[b * 8 +: 8] = l1.mem[wide_req_addr + b];
    end
  end

  npu_sync_fifo #(
    .WIDTH(195), .DEPTH(16), .CUT_READY(1), .REGISTER_STORAGE(1)
  ) wide_responses (
    .clk_i(clk), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(wide_req_valid && wide_allow), .s_ready_o(wide_fifo_ready),
    .s_data_i({wide_clock_q + 64'd4, 3'd0, wide_snapshot}),
    .m_valid_o(wide_fifo_valid), .m_ready_i(wide_rsp_valid && wide_rsp_ready),
    .m_data_o(wide_head), .empty_after_o()
  );

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      wide_clock_q <= 64'd0;
      wide_accepts <= 0;
      wide_returns <= 0;
    end else begin
      wide_clock_q <= wide_clock_q + 64'd1;
      if (wide_req_valid && wide_req_ready) wide_accepts <= wide_accepts + 1;
      if (wide_rsp_valid && wide_rsp_ready) wide_returns <= wide_returns + 1;
    end
  end

  always_ff @(posedge clk) begin
    if (reset_n && done_valid) begin
      if (wide_accepts != wide_returns || wide_fifo_valid)
        $fatal(1, "Complex completed with pending PV wide reads");
    end
  end

  npu_complex_engine #(
    .ONLINE_LANES(ONLINE_LANES),
    .NATIVE_FMA_FAST_PATH(NATIVE_FMA_FAST_PATH),
    .RMS_A8_CACHE_DEPTH(256),
    .ENABLE_FP16_MIXED_PIPELINE(FP16_FMA_ENABLED)
  ) dut (
    .pv_read_valid_o(wide_req_valid),
    .pv_read_ready_i(wide_req_ready),
    .pv_read_addr_o(wide_req_addr),
    .pv_read_rsp_valid_i(wide_rsp_valid),
    .pv_read_rsp_ready_o(wide_rsp_ready),
    .pv_read_rsp_data_i(wide_rsp_data),
    .pv_read_rsp_status_i(wide_rsp_status),
    .numeric_event_o(numeric_event),
    .write_intent_o(unused_write_intent),
    .write_intent_addr_o(unused_write_intent_addr),
    .external_write_hazard_i(1'b0),
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .done_valid_o(done_valid),
    .done_ready_i(done_ready),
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
    .l1_write_req_valid_o(l1_write_req_valid),
    .l1_write_req_ready_i(l1_write_req_ready),
    .l1_write_req_addr_o(l1_write_req_addr),
    .l1_write_req_wdata_o(l1_write_req_wdata),
    .l1_write_req_wstrb_o(l1_write_req_wstrb),
    .l1_write_rsp_valid_i(l1_write_rsp_valid),
    .l1_write_rsp_ready_o(l1_write_rsp_ready),
    .l1_write_rsp_status_i(l1_write_rsp_status)
  );

  npu_pipelined_dual_memory_model #(
    .ADDR_W(21), .MEM_BYTES(2097152), .QUEUE_DEPTH(16)
  ) l1 (
    .stall_mode_i($test$plusargs("stall")),
    .clk_i(clk), .reset_n(reset_n),
    .read_req_valid_i(l1_req_valid), .read_req_ready_o(l1_req_ready),
    .read_req_addr_i(l1_req_addr), .read_req_write_i(l1_req_write),
    .read_req_data_i(l1_req_wdata), .read_req_strb_i(l1_req_wstrb),
    .read_rsp_valid_o(l1_rsp_valid), .read_rsp_ready_i(l1_rsp_ready),
    .read_rsp_data_o(l1_rsp_rdata), .read_rsp_status_o(l1_rsp_status),
    .write_req_valid_i(l1_write_req_valid), .write_req_ready_o(l1_write_req_ready),
    .write_req_addr_i(l1_write_req_addr), .write_req_data_i(l1_write_req_wdata),
    .write_req_strb_i(l1_write_req_wstrb), .write_rsp_valid_o(l1_write_rsp_valid),
    .write_rsp_ready_i(l1_write_rsp_ready), .write_rsp_status_o(l1_write_rsp_status)
  );

  always #5 clk = ~clk;

  task automatic run_task(output integer cycles_o);
    integer cyc;
    begin
      cyc = 0;
      @(posedge clk);
      task_valid <= 1'b1;
      while (!task_ready) begin
        @(posedge clk);
        cyc = cyc + 1;
        if (cyc > 200000) $fatal(1, "Timeout waiting for task_ready");
      end
      @(posedge clk);
      task_valid <= 1'b0;
      cyc = 1;
      while (!done_valid) begin
        @(posedge clk);
        cyc = cyc + 1;
        if (cyc > 500000) $fatal(1, "Timeout waiting for done_valid");
      end
      cycles_o = cyc;
    end
  endtask

  string vec_path;
  integer fd;
  integer rc;
  string tag;
  string case_name;
  logic [7:0] case_opcode;
  integer keep_l1;
  longint unsigned expected_progress;
  integer num_inits, num_checks;
  integer r_idx, b_idx;
  integer reg_addr, reg_len;
  logic [7:0] byte_val;
  integer cycles;
  integer total_cases, failed_cases, total_bytes_checked;
  integer case_mismatches;
  integer expected_end_cases;
  integer clear_idx;

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    opcode = 8'h00;
    command_id = 12'h500;
    desc = 2048'd0;
    total_cases = 0;
    failed_cases = 0;
    total_bytes_checked = 0;

    if (!$value$plusargs("vectors=%s", vec_path)) begin
      vec_path = "../../cmodel/build/complex_parity_vectors.txt";
    end

    fd = $fopen(vec_path, "r");
    if (fd == 0) begin
      $fatal(1, "Failed to open vector file: %s", vec_path);
    end

    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    repeat (2) @(posedge clk);

    forever begin
      rc = $fscanf(fd, "%s", tag);
      if (rc != 1) $fatal(1, "Unexpected EOF in vector file before END");
      if (tag == "END") begin
        rc = $fscanf(fd, "%d", expected_end_cases);
        if (rc != 1 || expected_end_cases != total_cases) begin
          $fatal(1, "END case count mismatch: got %0d expected %0d",
                 total_cases, expected_end_cases);
        end
        break;
      end
      if (tag != "CASE") begin
        $fatal(1, "Expected CASE token, got '%s'", tag);
      end

      rc = $fscanf(fd, "%s %h %d %d %d %d",
                   case_name, case_opcode, keep_l1, expected_progress,
                   num_inits, num_checks);
      if (rc != 6) $fatal(1, "Malformed CASE header");

      rc = $fscanf(fd, "%s %h", tag, desc);
      if (rc != 2 || tag != "DESC") begin
        $fatal(1, "Malformed DESC line in case %s", case_name);
      end

      if (keep_l1 == 0) begin
        for (clear_idx = 0; clear_idx < 262144; clear_idx = clear_idx + 1) begin
          l1.mem[clear_idx] = 8'h00;
        end
      end

      for (r_idx = 0; r_idx < num_inits; r_idx = r_idx + 1) begin
        rc = $fscanf(fd, "%s %h %d", tag, reg_addr, reg_len);
        if (rc != 3 || tag != "INIT") begin
          $fatal(1, "Malformed INIT header in case %s", case_name);
        end
        for (b_idx = 0; b_idx < reg_len; b_idx = b_idx + 1) begin
          rc = $fscanf(fd, "%h", byte_val);
          if (rc != 1) $fatal(1, "Malformed INIT byte in case %s", case_name);
          l1.mem[reg_addr + b_idx] = byte_val;
        end
      end

      opcode = case_opcode;
      command_id = command_id + 12'd1;
      run_task(cycles);

      case_mismatches = 0;
      if (done_status !== NPU_STATUS_SUCCESS) begin
        $display("FAIL %s: done_status=%02x fault_addr=%012x (expected SUCCESS)",
                 case_name, done_status, done_fault_addr);
        case_mismatches = case_mismatches + 1;
      end
      if (done_progress !== expected_progress) begin
        $display("FAIL %s: done_progress=%0d expected=%0d",
                 case_name, done_progress, expected_progress);
        case_mismatches = case_mismatches + 1;
      end

      for (r_idx = 0; r_idx < num_checks; r_idx = r_idx + 1) begin
        rc = $fscanf(fd, "%s %h %d", tag, reg_addr, reg_len);
        if (rc != 3 || tag != "CHECK") begin
          $fatal(1, "Malformed CHECK header in case %s", case_name);
        end
        for (b_idx = 0; b_idx < reg_len; b_idx = b_idx + 1) begin
          rc = $fscanf(fd, "%h", byte_val);
          if (rc != 1) $fatal(1, "Malformed CHECK byte in case %s", case_name);
          if (l1.mem[reg_addr + b_idx] !== byte_val) begin
            if (case_mismatches < 8) begin
              $display("MISMATCH %s addr=0x%06x (+%0d): rtl=%02x cmodel=%02x",
                       case_name, reg_addr + b_idx, b_idx,
                       l1.mem[reg_addr + b_idx], byte_val);
            end
            case_mismatches = case_mismatches + 1;
          end
          total_bytes_checked = total_bytes_checked + 1;
        end
      end

      if (case_mismatches == 0) begin
        $display("PASS %-30s opcode=0x%02x progress=%0d cycles=%0d",
                 case_name, case_opcode, done_progress, cycles);
      end else begin
        $display("FAIL %-30s mismatches=%0d", case_name, case_mismatches);
        failed_cases = failed_cases + 1;
      end
      total_cases = total_cases + 1;
    end

    $fclose(fd);

    if (failed_cases != 0) begin
      $fatal(1, "CMODEL_RTL_COMPLEX_PARITY_FAIL failed=%0d/%0d bytes=%0d",
             failed_cases, total_cases, total_bytes_checked);
    end
    $display("CMODEL_RTL_COMPLEX_PARITY_PASS cases=%0d bytes=%0d stall=%0d",
             total_cases, total_bytes_checked, $test$plusargs("stall"));
    $finish;
  end
endmodule
