`timescale 1ns/1ps

// W4A8 GROUP_REQUANT 周期级气泡与 PE 利用率基准测试平台。
// 采用 SoC 生产配置 (128-PE, FAST_L1_DATA_W=4096, 2 拍流水 L1)，运行多 tile ACCUM -> REDUCE -> FINAL，
// 逐列校验 0-LSB 数值等价性，并按 SoC 遥测口径精确统计各状态机阶段气泡与 PE 利用率。
module tb_npu_matrix_group_requant_bubble_bench #(
  parameter int unsigned PHYSICAL_PE_COUNT = 128,
  parameter int unsigned FAST_L1_DATA_W    = 4096,
  parameter int unsigned L1_LATENCY        = 2
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;

  localparam integer FAST_BYTES   = FAST_L1_DATA_W / 8;
  localparam integer MEM_BYTES    = 65536;
  localparam integer ACT_BASE     = 'h0000;
  localparam integer WEIGHT_BASE  = 'h0800;
  localparam integer PROFILE_BASE = 'h3000;
  localparam integer SCRATCH_BASE = 'h3800;
  localparam integer STATE_BASE   = 'h3C00;
  localparam integer SUMMARY_BASE = 'h3D00;
  localparam integer SCALE_BASE   = 'h3E00;
  localparam integer WIDE_BASE    = 'h4000;
  localparam integer SHIFT_BASE   = 'h4400;
  localparam integer OUT_BASE     = 'h4800;

  logic clk, reset_n, stall_mode;
  npu_rtl_pkg::npu_numeric_event_t numeric_event;
  logic task_valid, task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;

  logic [63:0] compute_window_cycles;
  logic [63:0] active_step_cycles;
  logic [63:0] active_pe_slots;
  logic [63:0] available_pe_slots;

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

  // 参数化宽读口 (4096-bit) L1 BFM
  logic fast_req_valid, fast_req_ready, fast_rsp_valid, fast_rsp_ready;
  logic [20:0] fast_req_addr;
  logic [FAST_L1_DATA_W/64-1:0] fast_req_mask;
  logic [FAST_L1_DATA_W-1:0] fast_rsp_data, fast_snapshot;
  logic [2:0] fast_rsp_status;
  logic fast_fifo_valid, fast_fifo_ready;
  localparam integer FAST_FIFO_W = 64 + 3 + FAST_L1_DATA_W;
  logic [FAST_FIFO_W-1:0] fast_head;
  longint unsigned fast_clock_q;
  integer fast_accepts, fast_returns;
  wire fast_bad = ({1'b0, fast_req_addr} + 22'(FAST_BYTES)) > 22'(MEM_BYTES);
  assign fast_req_ready = fast_fifo_ready;
  assign fast_rsp_valid = fast_fifo_valid && (fast_clock_q >= fast_head[FAST_FIFO_W-1 -: 64]);
  assign {fast_rsp_status, fast_rsp_data} = fast_head[FAST_L1_DATA_W+2:0];

  always_comb begin
    fast_snapshot = '0;
    for (integer j = 0; j < FAST_BYTES; j++) begin
      if (fast_req_valid && !fast_bad)
        fast_snapshot[j*8 +: 8] = l1.mem[32'(fast_req_addr) + j];
    end
  end

  npu_sync_fifo #(.WIDTH(FAST_FIFO_W), .DEPTH(8), .CUT_READY(1), .REGISTER_STORAGE(1)) u_fast_responses (
    .clk_i(clk), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(fast_req_valid), .s_ready_o(fast_fifo_ready),
    .s_data_i({fast_clock_q + 64'(L1_LATENCY), fast_bad ? 3'd1 : 3'd0, fast_snapshot}),
    .m_valid_o(fast_fifo_valid), .m_ready_i(fast_rsp_valid && fast_rsp_ready),
    .m_data_o(fast_head), .empty_after_o()
  );

  npu_matrix_engine #(
    .OUTER_ENABLE(1'b1),
    .SCALAR_ENABLE(1'b0),
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),
    .FAST_L1_DATA_W(FAST_L1_DATA_W),
    .W4A8_ONLY(1'b1),
    .MQR1_REQUANT_ENABLE(1'b0),
    .BASE_MUL_ROWS(8),
    .BASE_MUL_COLS(16)
  ) dut (
    .clk_i(clk), .reset_n(reset_n),
    .fast_l1_req_valid_o(fast_req_valid), .fast_l1_req_ready_i(fast_req_ready),
    .fast_l1_req_addr_o(fast_req_addr), .fast_l1_req_mask_o(fast_req_mask),
    .fast_l1_rsp_valid_i(fast_rsp_valid), .fast_l1_rsp_ready_o(fast_rsp_ready),
    .fast_l1_rsp_data_i(fast_rsp_data), .fast_l1_rsp_status_i(fast_rsp_status),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .opcode_i(opcode), .desc_i(desc), .command_id_i(command_id),
    .numeric_event_o(numeric_event),
    .task_outer_supported_o(), .local_psum_valid_o(),
    .matrix_pe_issue_o(),
    .matrix_compute_window_cycles_o(compute_window_cycles),
    .matrix_active_step_cycles_o(active_step_cycles),
    .matrix_active_pe_slots_o(active_pe_slots),
    .matrix_available_pe_slots_o(available_pe_slots),
    .shared_pe_req_valid_i(1'b0), .shared_pe_req_ready_o(),
    .shared_pe_req_local_tag_i(11'd0),
    .shared_pe_req_elementwise_i(1'b1),
    .shared_pe_req_dtype_a_i(NPU_DTYPE_INT8),
    .shared_pe_req_dtype_b_i(NPU_DTYPE_INT8),
    .shared_pe_req_group_enable_i(4'b0001),
    .shared_pe_req_operand_a_i('0), .shared_pe_req_operand_b_i('0),
    .shared_pe_rsp_valid_o(), .shared_pe_rsp_local_tag_o(),
    .shared_pe_rsp_elementwise_o(), .shared_pe_rsp_dtype_a_o(),
    .shared_pe_rsp_dtype_b_o(), .shared_pe_rsp_group_enable_o(),
    .shared_pe_rsp_pair_valid_o(), .shared_pe_rsp_error_o(),
    .shared_pe_rsp_dot_contributions_o(),
    .shared_pe_rsp_element_count_o(), .shared_pe_rsp_elements_o(),
    .done_valid_o(done_valid), .done_ready_i(1'b1),
    .done_status_o(done_status), .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .l1_req_valid_o(l1_req_valid), .l1_req_ready_i(l1_req_ready),
    .l1_req_write_o(l1_req_write), .l1_req_addr_o(l1_req_addr),
    .l1_req_wdata_o(l1_req_wdata), .l1_req_wstrb_o(l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid), .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata), .l1_rsp_status_i(l1_rsp_status),
    .panel_req_valid_o(panel_req_valid), .panel_req_ready_i(panel_req_ready),
    .panel_req_write_o(panel_req_write), .panel_req_b_only_o(panel_req_b_only),
    .panel_req_compact_a_o(panel_req_compact_a), .panel_req_dtype_o(panel_req_dtype),
    .panel_req_a_base_o(panel_req_a_base), .panel_req_b_base_o(panel_req_b_base),
    .panel_req_c_base_o(panel_req_c_base), .panel_req_group_o(panel_req_group),
    .panel_req_pair_o(panel_req_pair), .panel_req_wdata_o(panel_req_wdata),
    .panel_rsp_valid_i(panel_rsp_valid), .panel_rsp_ready_o(panel_rsp_ready),
    .panel_rsp_rdata_i(panel_rsp_rdata), .panel_rsp_status_i(panel_rsp_status)
  );

  npu_pipelined_memory_model #(
    .ADDR_W(21), .MEM_BYTES(MEM_BYTES), .RESPONSE_LATENCY(L1_LATENCY)
  ) l1 (
    .clk_i(clk), .reset_n(reset_n), .stall_mode_i(stall_mode),
    .req_valid_i(l1_req_valid), .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write), .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata), .req_wstrb_i(l1_req_wstrb),
    .rsp_valid_o(l1_rsp_valid), .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata), .rsp_status_o(l1_rsp_status)
  );

  assign panel_req_ready = !panel_pending_q || (panel_rsp_valid && panel_rsp_ready);
  assign panel_rsp_valid = panel_pending_q;
  assign panel_rsp_rdata = panel_data_q;
  assign panel_rsp_status = 3'd0;

  function automatic logic panel_lane_enabled(input integer lane);
    if (panel_req_write || panel_req_dtype == NPU_DTYPE_INT32) return lane < 16;
    if (panel_req_b_only) return lane >= 16 && lane < 32;
    if (lane < 16) return 1'b1;
    if (panel_req_dtype == NPU_DTYPE_INT4) return lane < 32;
    if (panel_req_dtype == NPU_DTYPE_INT8) return lane < 24;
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
        ({6'd0, panel_req_group} << (panel_req_dtype == NPU_DTYPE_INT4 ? 7 :
         panel_req_dtype == NPU_DTYPE_INT8 ? 6 : 5)) + 21'((lane - 16) << 3);
    return 32'(address);
  endfunction

  always @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      panel_pending_q <= 1'b0;
      panel_data_q <= '0;
      fast_clock_q <= 64'd0;
      fast_accepts <= 0;
      fast_returns <= 0;
    end else begin
      fast_clock_q <= fast_clock_q + 64'd1;
      if (fast_req_valid && fast_req_ready) fast_accepts <= fast_accepts + 1;
      if (fast_rsp_valid && fast_rsp_ready) fast_returns <= fast_returns + 1;
      if (panel_rsp_valid && panel_rsp_ready) panel_pending_q <= 1'b0;
      if (panel_req_valid && panel_req_ready) begin
        panel_pending_q <= 1'b1;
        for (integer lane = 0; lane < 32; lane = lane + 1) begin
          if (panel_lane_enabled(lane)) begin
            if (panel_req_write && lane < 16) begin
              for (integer b = 0; b < 8; b = b + 1)
                l1.mem[panel_lane_address(lane) + b] = panel_req_wdata[lane*64 + b*8 +: 8];
            end
            panel_data_q[lane*64 +: 64] <= {
              l1.mem[panel_lane_address(lane) + 7],
              l1.mem[panel_lane_address(lane) + 6],
              l1.mem[panel_lane_address(lane) + 5],
              l1.mem[panel_lane_address(lane) + 4],
              l1.mem[panel_lane_address(lane) + 3],
              l1.mem[panel_lane_address(lane) + 2],
              l1.mem[panel_lane_address(lane) + 1],
              l1.mem[panel_lane_address(lane) + 0]
            };
          end
        end
      end
    end
  end

  integer l1_acc_q, l1_rsp_q;
  integer cycle_count;
  logic measure_en;
  integer st_cnt [0:63];
  integer pe_active_cycles_q;

  always @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_count <= 0;
      l1_acc_q <= 0;
      l1_rsp_q <= 0;
      pe_active_cycles_q <= 0;
      for (integer i = 0; i < 64; i++) st_cnt[i] = 0;
    end else begin
      cycle_count <= cycle_count + 1;
      if (l1_req_valid && l1_req_ready) l1_acc_q <= l1_acc_q + 1;
      if (l1_rsp_valid && l1_rsp_ready) l1_rsp_q <= l1_rsp_q + 1;
      if (done_valid && (l1_acc_q != l1_rsp_q))
        $fatal(1, "DONE with outstanding L1 %0d/%0d", l1_acc_q, l1_rsp_q);
      if (done_valid && (fast_accepts != fast_returns || fast_fifo_valid))
        $fatal(1, "DONE with outstanding fast L1 %0d/%0d", fast_accepts, fast_returns);
      if (measure_en) begin
        st_cnt[dut.u_group_requant_controller.control_q.state_q[5:0]] =
          st_cnt[dut.u_group_requant_controller.control_q.state_q[5:0]] + 1;
        if (dut.g_outer_engine.u_multi_dtype_outer_engine.g_parallel_group.u_execution.active_o)
          pe_active_cycles_q <= pe_active_cycles_q + 1;
      end
    end
  end

  always #5 clk = ~clk;

  task automatic write_u32(input integer addr, input logic [31:0] v);
    for (integer b = 0; b < 4; b++) l1.mem[addr + b] = v[b*8 +: 8];
  endtask
  task automatic write_u64(input integer addr, input logic [63:0] v);
    for (integer b = 0; b < 8; b++) l1.mem[addr + b] = v[b*8 +: 8];
  endtask
  function automatic logic signed [15:0] read_s16(input integer addr);
    return $signed({l1.mem[addr + 1], l1.mem[addr]});
  endfunction
  task automatic write_int4(input integer addr, input integer col, input logic signed [3:0] v);
    if ((col & 1) == 0) l1.mem[addr][3:0] = v[3:0];
    else                l1.mem[addr][7:4] = v[3:0];
  endtask
  task automatic put8(input integer off, input logic [7:0] v);   desc[off*8 +: 8]  = v; endtask
  task automatic put16(input integer off, input logic [15:0] v); desc[off*8 +: 16] = v; endtask
  task automatic put32(input integer off, input logic [31:0] v); desc[off*8 +: 32] = v; endtask
  task automatic put64(input integer off, input logic [63:0] v); desc[off*8 +: 64] = v; endtask

  function automatic integer act_val(input integer k);
    return 3 + ((k * 7 + 5) % 21) - 10;
  endfunction
  function automatic integer w_zero(input integer g, input integer col);
    return ((g * 3 + col) % 5) - 2;
  endfunction
  function automatic integer w_code(input integer k, input integer col);
    return ((k * 3 + col * 5 + 1) % 16) - 8;
  endfunction

  function automatic integer rne_reference(input integer value, input integer shift);
    integer magnitude, quotient, remainder, half;
    begin
      if (shift <= 60) return value * (1 << (60 - shift));
      magnitude = value < 0 ? -value : value;
      quotient  = magnitude >> (shift - 60);
      remainder = magnitude & ((1 << (shift - 60)) - 1);
      half      = 1 << (shift - 60 - 1);
      if (remainder > half || (remainder == half && ((quotient & 1) != 0))) quotient++;
      return value < 0 ? -quotient : quotient;
    end
  endfunction

  task automatic load_tile_data(input integer tile_idx, input integer num_groups, input integer total_n);
    integer addr, gcol, zp;
    begin
      for (integer i = 0; i < num_groups * 1024; i++) l1.mem[WEIGHT_BASE + i] = 8'd0;
      for (integer i = 0; i < 64 + num_groups * 16 * 8; i++) l1.mem[PROFILE_BASE + i] = 8'd0;
      write_u32(PROFILE_BASE + 0,  32'h3452_514d);
      write_u32(PROFILE_BASE + 4,  32'd2);
      write_u32(PROFILE_BASE + 8,  32'd128);
      write_u32(PROFILE_BASE + 12, 32'(num_groups));
      write_u32(PROFILE_BASE + 16, 32'(total_n));
      write_u32(PROFILE_BASE + 28, 32'd8);
      for (integer g = 0; g < num_groups; g++) begin
        for (integer lc = 0; lc < 16; lc++) begin
          gcol = tile_idx * 16 + lc;
          zp = w_zero(g, gcol);
          addr = PROFILE_BASE + 64 + (g * 16 + lc) * 8;
          write_u32(addr, 32'h4000_0000);
          l1.mem[addr + 4] = 8'd30;
          l1.mem[addr + 5] = zp[7:0];
          for (integer k = 0; k < 128; k++) begin
            addr = WEIGHT_BASE + g * 1024 + (k / 8) * 64 + (k % 8) * 8 + lc / 2;
            write_int4(addr, lc, 4'(w_code(g * 128 + k, gcol)));
          end
        end
      end
    end
  endtask

  task automatic make_desc(
    input integer phase, input integer tile_idx, input integer num_tiles,
    input integer num_groups, input integer phase_flags
  );
    integer k_dim, n_dim, wide_b, shift_b, out_b;
    begin
      k_dim   = num_groups * 128;
      n_dim   = num_tiles * 16;
      wide_b  = WIDE_BASE + tile_idx * 128;
      shift_b = SHIFT_BASE + tile_idx * 16;
      out_b   = OUT_BASE + tile_idx * 32;
      desc = '0;
      put8('h00, 8'd3); put8('h01, 8'd2); put16('h02, 16'd256);
      put64('h08, 64'd0);
      put64('h10, 64'(WEIGHT_BASE));
      put64('h18, 64'(PROFILE_BASE));
      put64('h20, phase == 3 ? 64'(out_b) : 64'(SCRATCH_BASE));
      put64('h28, 64'(ACT_BASE));
      put64('h30, 64'(wide_b));
      put32('h38, 32'h0000_10c2);
      put32('h40, 32'd1);
      put32('h44, 32'(n_dim));
      put32('h48, 32'(k_dim));
      put32('h50, 32'(tile_idx * 16));
      put32('h54, 32'd16);
      put32('h58, 32'(phase));
      put32('h5c, 32'(phase_flags));
      put64('h60, 64'd1024);
      put64('h68, 64'(num_groups * 1024));
      put64('h70, 64'(64 + num_groups * 16 * 8));
      put64('h78, 64'd64);
      put64('h80, 64'(k_dim));
      put64('h88, 64'd128);
      put64('h90, 64'(shift_b));
      put64('h98, 64'd0);
      put64('ha0, 64'(SCALE_BASE));
      put32('ha8, 32'd16);
      put32('hac, 32'd0);
      put32('hb0, 32'd4);
      put32('hb4, 32'd0);
      put64('hb8, 64'(STATE_BASE));
      put32('hc0, 32'd64);
      put32('hc4, 32'(num_tiles));
      put64('hc8, 64'(SUMMARY_BASE));
      put32('hd0, 32'(num_tiles * 32));
      put32('hd4, 32'd32);
    end
  endtask

  task automatic submit_task(input integer expected_progress, output integer elapsed_cycles);
    integer timeout, start_c;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin @(posedge clk); timeout++; end
      if (!task_ready) $fatal(1, "task_ready timeout");
      start_c = cycle_count;
      @(negedge clk); task_valid = 1'b1;
      @(negedge clk); task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 200000) begin @(posedge clk); timeout++; end
      if (!done_valid) $fatal(1, "done_valid timeout state=%0d", dut.u_group_requant_controller.control_q.state_q);
      if (done_status != NPU_STATUS_SUCCESS)
        $fatal(1, "task failed status=%0d fault=%h state=%0d",
               done_status, done_fault_addr, dut.u_group_requant_controller.control_q.state_q);
      if (done_progress != 64'(expected_progress))
        $fatal(1, "progress=%0d expected=%0d", done_progress, expected_progress);
      elapsed_cycles = cycle_count - start_c;
      @(posedge clk);
    end
  endtask

  task automatic run_workload(input string tag, input integer num_tiles, input integer num_groups);
    integer expected_dot [0:63];
    integer accum_cyc, reduce_cyc, final_cyc, task_cyc, total_cyc;
    integer expected_shift, expected_val, got_val;
    integer pe_act0, pe_act_d;
    integer prof_c, act_c, dwait_c, pipe_wait_c, acc_pipe_c, tile_max_c, wide_lo_c, shift_wr_c;
    integer red_read_c, red_max0_c, red_wr_c;
    integer fin_shift_c, fin_wide_c, fin_aprep_c, fin_align_c, fin_store_c;
    begin
      for (integer i = 0; i < MEM_BYTES; i++) l1.mem[i] = 8'd0;
      for (integer i = 0; i < 64; i++) st_cnt[i] = 0;

      for (integer k = 0; k < num_groups * 128; k++)
        l1.mem[ACT_BASE + k] = 8'(act_val(k));
      for (integer col = 0; col < num_tiles * 16; col++) begin
        expected_dot[col] = 0;
        for (integer k = 0; k < num_groups * 128; k++)
          expected_dot[col] += act_val(k) * (w_code(k, col) - w_zero(k / 128, col));
      end

      write_u32(STATE_BASE + 0,  32'h5354_344d);
      write_u32(STATE_BASE + 4,  32'd2);
      write_u32(STATE_BASE + 8,  32'd1);
      write_u32(STATE_BASE + 12, 32'(num_tiles));
      write_u32(STATE_BASE + 20, 32'h3f80_0000);
      write_u64(STATE_BASE + 24, 64'h0000_001e_4000_0000);

      pe_act0 = pe_active_cycles_q;
      accum_cyc = 0; reduce_cyc = 0; final_cyc = 0;

      measure_en = 1'b1;
      for (integer t = 0; t < num_tiles; t++) begin
        load_tile_data(t, num_groups, num_tiles * 16);
        make_desc(1, t, num_tiles, num_groups, (t == 0 ? 1 : 0) | (t == num_tiles - 1 ? 2 : 0));
        submit_task(16, task_cyc);
        accum_cyc += task_cyc;
      end

      make_desc(2, 0, num_tiles, num_groups, 3);
      submit_task(num_tiles, task_cyc);
      reduce_cyc = task_cyc;
      expected_shift = {24'd0, l1.mem[STATE_BASE + 30]};

      for (integer t = 0; t < num_tiles; t++) begin
        make_desc(3, t, num_tiles, num_groups, (t == 0 ? 1 : 0) | (t == num_tiles - 1 ? 2 : 0));
        submit_task(16, task_cyc);
        final_cyc += task_cyc;
        for (integer lc = 0; lc < 16; lc++) begin
          expected_val = rne_reference(expected_dot[t * 16 + lc], expected_shift);
          got_val = 32'(read_s16(OUT_BASE + t * 32 + lc * 2));
          if (got_val !== expected_val)
            $fatal(1, "%s FINAL tile=%0d col=%0d got=%0d expected=%0d dot=%0d shift=%0d",
                   tag, t, lc, got_val, expected_val, expected_dot[t * 16 + lc], expected_shift);
        end
      end
      measure_en = 1'b0;

      total_cyc = accum_cyc + reduce_cyc + final_cyc;
      pe_act_d  = pe_active_cycles_q - pe_act0;

      prof_c      = st_cnt[STATE0] + st_cnt[PROF_HEAD] + st_cnt[PROF_ENTRY];
      act_c       = st_cnt[ACT_SUM] + st_cnt[CACHE_SUM];
      dwait_c     = st_cnt[DIRECT_WAIT];
      pipe_wait_c = st_cnt[PIPE_WAIT];
      acc_pipe_c  = st_cnt[ACC_PIPE];
      tile_max_c  = st_cnt[TILE_MAX_SHIFT_PREP] + st_cnt[TILE_MAX_PREP] + st_cnt[TILE_MAX_COMMIT];
      wide_lo_c   = st_cnt[WIDE_LO];
      shift_wr_c  = st_cnt[SHIFT_WR];

      red_read_c  = st_cnt[RED0] + st_cnt[RED1] + st_cnt[RED2] + st_cnt[RED3];
      red_max0_c  = st_cnt[RED_MAX0];
      red_wr_c    = st_cnt[RED_MAX1] + st_cnt[RED_CONTROL] + st_cnt[RED_COUNTS] +
                    st_cnt[RED_FLAGS] + st_cnt[RED_STATE_SCALE] + st_cnt[RED_OUTPUT_SCALE];

      fin_shift_c = st_cnt[FIN_SHIFT];
      fin_wide_c  = st_cnt[FIN_WIDE0];
      fin_aprep_c = st_cnt[FIN_ALIGN_PREP];
      fin_align_c = st_cnt[FIN_ALIGN];
      fin_store_c = st_cnt[FIN_STORE_PREP] + st_cnt[FIN_STORE] + st_cnt[FIN_COUNT_WR];

      $display("BENCH[%s] tiles=%0d groups=%0d total=%0d (ACCUM=%0d REDUCE=%0d FINAL=%0d) MEM_REQ/WAIT=%0d/%0d",
               tag, num_tiles, num_groups, total_cyc, accum_cyc, reduce_cyc, final_cyc,
               st_cnt[MEM_REQ], st_cnt[MEM_WAIT]);
      $display("  ACCUM:  profile=%0d(H=%0d,E=%0d) act_sum=%0d d_wait=%0d p_wait=%0d acc_pipe=%0d tile_max=%0d wide_lo=%0d shift_wr=%0d",
               prof_c, st_cnt[PROF_HEAD], st_cnt[PROF_ENTRY], act_c, dwait_c, pipe_wait_c,
               acc_pipe_c, tile_max_c, wide_lo_c, shift_wr_c);
      $display("  REDUCE: total=%0d (red_read=%0d max0=%0d red_wr=%0d, excl MEM_REQ/WAIT)",
               reduce_cyc, red_read_c, red_max0_c, red_wr_c);
      $display("  FINAL:  total=%0d (shift=%0d wide=%0d align_prep=%0d align=%0d store=%0d, excl MEM_REQ/WAIT)",
               final_cyc, fin_shift_c, fin_wide_c, fin_aprep_c, fin_align_c, fin_store_c);
      $display("  PE_ACTIVE: direct_exec_cycles=%0d (%.2f%% of total, %.2f%% of ACCUM)",
               pe_act_d, (100.0 * pe_act_d) / total_cyc, (100.0 * pe_act_d) / accum_cyc);
    end
  endtask

  initial begin
    stall_mode = $test$plusargs("l1_stalls");
    clk = 1'b0; reset_n = 1'b0; task_valid = 1'b0; measure_en = 1'b0;
    opcode = NPU_MATRIX_GROUP_REQUANT_GEMM; command_id = 12'h123; desc = '0;
    repeat (5) @(posedge clk);
    reset_n = 1'b1;

    run_workload("N64_K512_G4",  4, 4);
    run_workload("N64_K1024_G8", 4, 8);
    $display("tb_npu_matrix_group_requant_bubble_bench PASS");
    $finish;
  end
endmodule
