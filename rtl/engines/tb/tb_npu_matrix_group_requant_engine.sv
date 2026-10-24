`timescale 1ns/1ps

/* End-to-end GROUP_REQUANT v2 execution test. The Matrix wrapper shares its configured
 * physical PEs behind a sixteen-lane logical interface; GROUP_REQUANT must issue the existing
 * Direct W4A8 path rather than instantiate a second multiply array.
 * Six-cycle, multi-outstanding L1 validates whole-tile FINAL prefetch and drain;
 * +l1_stalls and +final_fault=0/3/15 exercise backpressure and error returns. */
module tb_npu_matrix_group_requant_engine #(
  parameter bit W4A8_PROFILE = 1'b0,
  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter integer L1_BASE_OFFSET = 0
);
  logic stall_mode, inject_fault, fault_seen;
  integer fault_index, accepted_count, response_count, max_pending;
  logic [2:0] model_status;
  logic [47:0] observed_fault;
  integer final_shift_reads, final_wide_reads;
  integer cycle_count;
  import npu_engine_pkg::*;

  localparam integer MEM_BYTES = L1_BASE_OFFSET + 12288;
  localparam integer ACT_BASE = L1_BASE_OFFSET + 'h000;
  localparam integer BATCH_ACT_BASE = L1_BASE_OFFSET + 'h1000;
  localparam integer WEIGHT_BASE = L1_BASE_OFFSET + 'h100;
  localparam integer PROFILE_BASE = L1_BASE_OFFSET + 'ha00;
  localparam integer SCRATCH_BASE = L1_BASE_OFFSET + 'hb40;
  localparam integer WIDE0_BASE = L1_BASE_OFFSET + 'hb80;
  localparam integer SHIFT0_BASE = L1_BASE_OFFSET + 'hc80;
  localparam integer STATE_BASE = L1_BASE_OFFSET + 'hcc0;
  localparam integer SUMMARY_BASE = L1_BASE_OFFSET + 'hd00;
  localparam integer BATCH_STATE_BASE = L1_BASE_OFFSET + 'he00;
  localparam integer BATCH_SUMMARY_BASE = L1_BASE_OFFSET + 'hf00;
  localparam integer BATCH_WIDE_BASE = L1_BASE_OFFSET + 'h1800;
  localparam integer BATCH_SHIFT_BASE = L1_BASE_OFFSET + 'h1a00;
  localparam integer BATCH_OUTPUT_BASE = L1_BASE_OFFSET + 'h1b00;
  localparam integer SCALE_BASE = L1_BASE_OFFSET + 'hd40;
  localparam integer WIDE1_BASE = L1_BASE_OFFSET + 'hd80;
  localparam integer SHIFT1_BASE = L1_BASE_OFFSET + 'hda0;

  logic clk, reset_n;
  npu_rtl_pkg::npu_numeric_event_t numeric_event;
  logic [2:0] numeric_status, numeric_clear = 0;
  logic [2:0][31:0] numeric_count;
  logic [2:0][15:0] numeric_first;
  npu_numeric_monitor u_numeric_monitor (
    .clk_i(clk), .reset_n, .event_i(numeric_event), .secondary_event_i('0), .clear_i(numeric_clear),
    .status_o(numeric_status), .count_o(numeric_count),
    .first_command_o(numeric_first)
  );
  logic task_valid, task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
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
  integer direct_task_count;
  integer pe_issue_count;
  integer activation_sum_read_count;
  integer shift0_write_count;
  integer shift1_write_count;
  integer activation_reads_after_first_tile;
  integer first_accum_cycles;
  integer second_accum_cycles;
  logic matrix_pe_issue;
  integer expected_dot [0:63];
  integer expected_shift;

  logic fast_req_valid,fast_req_ready,fast_rsp_valid,fast_rsp_ready;
  logic [20:0] fast_req_addr;
  logic [255:0] fast_rsp_data,fast_snapshot;
  logic [2:0] fast_rsp_status;
  logic fast_fifo_valid,fast_fifo_ready;
  logic [322:0] fast_head;
  longint unsigned fast_clock_q;
  integer fast_accepts,fast_returns;
  wire fast_request_allowed=!stall_mode || fast_clock_q%7!=0;
  wire fast_response_allowed=!stall_mode || fast_clock_q%11>=3;
  wire fast_bad=({1'b0,fast_req_addr}+22'd32)>MEM_BYTES;
  assign fast_req_ready=fast_fifo_ready && fast_request_allowed;
  assign fast_rsp_valid=fast_fifo_valid && fast_clock_q>=fast_head[322:259] && fast_response_allowed;
  assign {fast_rsp_status,fast_rsp_data}=fast_head[258:0];
  always_comb begin
    fast_snapshot=0;
    for(integer j=0;j<32;j++)
      if(fast_req_valid && !fast_bad)fast_snapshot[j*8+:8]=l1.mem[fast_req_addr+j];
  end
  // 与普通端口共享同一byte image；此BFM验证完整数值/协议，不用于bank带宽成绩。
  npu_sync_fifo #(.WIDTH(323),.DEPTH(8),.CUT_READY(1),.REGISTER_STORAGE(1)) u_fast_responses(
    .clk_i(clk),.reset_n,.clear_i(1'b0),
    .s_valid_i(fast_req_valid && fast_request_allowed),.s_ready_o(fast_fifo_ready),
    .s_data_i({fast_clock_q+64'd6,fast_bad ? 3'd1 : 3'd0,fast_snapshot}),
    .m_valid_o(fast_fifo_valid),.m_ready_i(fast_rsp_valid && fast_rsp_ready),.m_data_o(fast_head),.empty_after_o());
  always_ff @(posedge clk or negedge reset_n)
    if(!reset_n)begin fast_clock_q<=0;fast_accepts<=0;fast_returns<=0;end
    else begin
      fast_clock_q<=fast_clock_q+1'b1;
      if(fast_req_valid && fast_req_ready)fast_accepts<=fast_accepts+1;
      if(fast_rsp_valid && fast_rsp_ready)fast_returns<=fast_returns+1;
      if(done_valid && (fast_accepts!=fast_returns || fast_fifo_valid))
        $fatal(1,"GROUP_REQUANT done before wide read drain");
    end

  npu_matrix_engine #(
    .OUTER_ENABLE(1'b1), .SCALAR_ENABLE(1'b0), .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),
    .W4A8_ONLY(W4A8_PROFILE),
    .MQR1_REQUANT_ENABLE(!W4A8_PROFILE),
    .BASE_MUL_ROWS(8), .BASE_MUL_COLS(16)
  ) dut (
    .clk_i(clk), .reset_n(reset_n),
    .fast_l1_req_valid_o(fast_req_valid),.fast_l1_req_ready_i(fast_req_ready),
    .fast_l1_req_addr_o(fast_req_addr),.fast_l1_rsp_valid_i(fast_rsp_valid),
    .fast_l1_rsp_ready_o(fast_rsp_ready),.fast_l1_rsp_data_i(fast_rsp_data),.fast_l1_rsp_status_i(fast_rsp_status),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .opcode_i(opcode), .desc_i(desc), .command_id_i(12'h055),
    .numeric_event_o(numeric_event),
    .task_outer_supported_o(), .local_psum_valid_o(),
    .matrix_pe_issue_o(matrix_pe_issue), .matrix_compute_window_cycles_o(),
    .matrix_active_step_cycles_o(), .matrix_active_pe_slots_o(),
    .matrix_available_pe_slots_o(),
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
    .panel_req_valid_o(panel_req_valid),
    .panel_req_ready_i(panel_req_ready),
    .panel_req_write_o(panel_req_write),
    .panel_req_b_only_o(panel_req_b_only),
    .panel_req_compact_a_o(panel_req_compact_a),
    .panel_req_dtype_o(panel_req_dtype),
    .panel_req_a_base_o(panel_req_a_base),
    .panel_req_b_base_o(panel_req_b_base),
    .panel_req_c_base_o(panel_req_c_base),
    .panel_req_group_o(panel_req_group), .panel_req_pair_o(panel_req_pair),
    .panel_req_wdata_o(panel_req_wdata),
    .panel_rsp_valid_i(panel_rsp_valid),
    .panel_rsp_ready_o(panel_rsp_ready),
    .panel_rsp_rdata_i(panel_rsp_rdata),
    .panel_rsp_status_i(panel_rsp_status)
  );

  npu_pipelined_memory_model #(
    .ADDR_W(21), .MEM_BYTES(MEM_BYTES), .RESPONSE_LATENCY(6)
  ) l1 (
    .clk_i(clk), .reset_n(reset_n), .stall_mode_i(stall_mode),
    .req_valid_i(l1_req_valid), .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write), .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata), .req_wstrb_i(l1_req_wstrb),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready), .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(model_status)
  );

  initial begin
    stall_mode = $test$plusargs("l1_stalls");
    inject_fault = $value$plusargs("final_fault=%d", fault_index);
  end
  assign l1_rsp_status = inject_fault && !fault_seen &&
      desc['h58*8 +: 32] == 3 &&
      dut.u_group_requant_controller.sel_final_wide &&
      dut.u_group_requant_controller.control_q.final_wide_rsp_q == 6'(fault_index)
      ? 3'd2 : model_status;
  always @(posedge clk) begin
    if (!reset_n) begin
      accepted_count = 0; response_count = 0; max_pending = 0;
      fault_seen = 0; final_shift_reads = 0; final_wide_reads = 0;
    end else begin
      if (l1_req_valid && l1_req_ready) begin
        accepted_count++;
        if (!l1_req_write && desc['h58*8 +: 32] == 3) begin
          if (l1_req_addr >= SHIFT0_BASE && l1_req_addr < SHIFT0_BASE+16)
            final_shift_reads++;
          if (l1_req_addr >= WIDE0_BASE && l1_req_addr < WIDE0_BASE+128)
            final_wide_reads++;
        end
      end
      if (l1_rsp_valid && l1_rsp_ready) begin
        response_count++;
        if (inject_fault && l1_rsp_status == 2) fault_seen = 1;
      end
      if (accepted_count-response_count > max_pending)
        max_pending = accepted_count-response_count;
      if (done_valid && accepted_count != response_count)
        $fatal(1,"DONE with outstanding L1 %0d/%0d",accepted_count,response_count);
    end
  end

  assign panel_req_ready = !panel_pending_q ||
    (panel_rsp_valid && panel_rsp_ready);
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
      address = {1'b0,panel_req_c_base} +
        ({18'd0,panel_req_pair} << 7) + 21'(lane << 3);
    else if (lane < 16)
      address = {1'b0,panel_req_a_base} +
        (panel_req_compact_a ? 21'd0 :
         ({6'd0,panel_req_group} << 7)) + 21'(lane << 3);
    else
      address = {1'b0,panel_req_b_base} +
        ({6'd0,panel_req_group} <<
         (panel_req_dtype == NPU_DTYPE_INT4 ? 7 :
          panel_req_dtype == NPU_DTYPE_INT8 ? 6 : 5)) +
        21'((lane-16) << 3);
    return 32'(address);
  endfunction

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      panel_pending_q <= 1'b0;
      panel_data_q <= '0;
      direct_task_count <= 0;
      pe_issue_count <= 0;
      activation_sum_read_count <= 0;
      shift0_write_count <= 0;
      shift1_write_count <= 0;
    end else begin
      if (panel_rsp_valid && panel_rsp_ready)
        panel_pending_q <= 1'b0;
      if (panel_req_valid && panel_req_ready) begin
        panel_pending_q <= 1'b1;
        for (integer lane=0; lane<32; lane=lane+1) begin
          if (panel_lane_enabled(lane)) begin
            if (panel_req_write && lane < 16)
              for (integer byte_index=0; byte_index<8; byte_index++)
                l1.mem[panel_lane_address(lane)+byte_index] <=
                  panel_req_wdata[lane*64+byte_index*8 +: 8];
            panel_data_q[lane*64 +: 64] <= {
              l1.mem[panel_lane_address(lane)+7],
              l1.mem[panel_lane_address(lane)+6],
              l1.mem[panel_lane_address(lane)+5],
              l1.mem[panel_lane_address(lane)+4],
              l1.mem[panel_lane_address(lane)+3],
              l1.mem[panel_lane_address(lane)+2],
              l1.mem[panel_lane_address(lane)+1],
              l1.mem[panel_lane_address(lane)]};
          end else panel_data_q[lane*64 +: 64] <= 64'd0;
        end
      end
      if (dut.group_requant_direct_task_valid && dut.multi_dtype_outer_task_ready)
        direct_task_count <= direct_task_count + 1;
      if (matrix_pe_issue)
        pe_issue_count <= pe_issue_count + 1;
      if (l1_req_valid && l1_req_ready && !l1_req_write &&
          l1_req_addr >= ACT_BASE && l1_req_addr < ACT_BASE+256)
        activation_sum_read_count <= activation_sum_read_count + 1;
      if (l1_req_valid && l1_req_ready && l1_req_write &&
          l1_req_addr >= SHIFT0_BASE && l1_req_addr < SHIFT0_BASE+16)
        shift0_write_count <= shift0_write_count + 1;
      if (l1_req_valid && l1_req_ready && l1_req_write &&
          l1_req_addr >= SHIFT1_BASE && l1_req_addr < SHIFT1_BASE+16)
        shift1_write_count <= shift1_write_count + 1;
    end
  end

  always #5 clk = ~clk;

  task automatic write_u32(input integer address, input logic [31:0] value);
    for (integer byte_index=0; byte_index<4; byte_index++)
      l1.mem[address+byte_index] = value[byte_index*8 +: 8];
  endtask

  task automatic write_u64(input integer address, input logic [63:0] value);
    for (integer byte_index=0; byte_index<8; byte_index++)
      l1.mem[address+byte_index] = value[byte_index*8 +: 8];
  endtask

  function automatic logic [31:0] read_u32(input integer address);
    return {l1.mem[address+3],l1.mem[address+2],
            l1.mem[address+1],l1.mem[address]};
  endfunction

  function automatic logic [63:0] read_u64(input integer address);
    return {l1.mem[address+7],l1.mem[address+6],
            l1.mem[address+5],l1.mem[address+4],
            l1.mem[address+3],l1.mem[address+2],
            l1.mem[address+1],l1.mem[address]};
  endfunction

  function automatic logic signed [15:0] read_s16(input integer address);
    return $signed({l1.mem[address+1],l1.mem[address]});
  endfunction

  task automatic put8(input integer offset, input logic [7:0] value);
    desc[offset*8 +: 8] = value;
  endtask
  task automatic put16(input integer offset, input logic [15:0] value);
    desc[offset*8 +: 16] = value;
  endtask
  task automatic put32(input integer offset, input logic [31:0] value);
    desc[offset*8 +: 32] = value;
  endtask
  task automatic put64(input integer offset, input logic [63:0] value);
    desc[offset*8 +: 64] = value;
  endtask

  function automatic integer activation_value(input integer k);
    return 5 + (k % 16);
  endfunction

  function automatic integer weight_zero_value(
    input integer group, input integer column
  );
    if (column == 0) return -8;
    return ((group + column) % 5) - 2;
  endfunction

  function automatic integer weight_code_value(
    input integer k, input integer column
  );
    if (column == 0) return 7;
    return ((k*3 + column*5 + 1) % 16) - 8;
  endfunction

  task automatic write_int4(
    input integer address, input integer column,
    input logic signed [3:0] value
  );
    if ((column & 1) == 0)
      l1.mem[address][3:0] = value[3:0];
    else
      l1.mem[address][7:4] = value[3:0];
  endtask

  task automatic load_tile(input integer base_column, input integer columns);
    integer address;
    integer global_column;
    integer zero_point;
    begin
      for (integer index=0; index<2304; index++)
        l1.mem[WEIGHT_BASE+index] = 8'd0;
      for (integer index=0; index<384; index++)
        l1.mem[PROFILE_BASE+index] = 8'd0;
      write_u32(PROFILE_BASE+0, 32'h3452_514d);
      write_u32(PROFILE_BASE+4, 32'd2);
      write_u32(PROFILE_BASE+8, 32'd128);
      write_u32(PROFILE_BASE+12, 32'd2);
      write_u32(PROFILE_BASE+16, 32'd17);
      write_u32(PROFILE_BASE+28, 32'd8);
      for (integer group=0; group<2; group++)
        for (integer local_column=0; local_column<columns; local_column++) begin
          global_column = base_column + local_column;
          zero_point = weight_zero_value(group, global_column);
          address = PROFILE_BASE+64+(group*columns+local_column)*8;
          write_u32(address, 32'h4000_0000);
          l1.mem[address+4] = 8'd30;
          l1.mem[address+5] = zero_point[7:0];
          for (integer k=0; k<128; k++) begin
            address = WEIGHT_BASE+group*1024+(k/8)*64+
                      (k%8)*8+local_column/2;
            write_int4(address, local_column,
              4'(weight_code_value(group*128+k,global_column)));
          end
        end
    end
  endtask

  task automatic load_dense_tile(input integer columns);
    integer address;
    begin
      for (integer index=0; index<2304; index++)
        l1.mem[WEIGHT_BASE+index] = 8'd0;
      for (integer index=0; index<384; index++)
        l1.mem[PROFILE_BASE+index] = 8'd0;
      write_u32(PROFILE_BASE+0, 32'h3452_514d);
      write_u32(PROFILE_BASE+4, 32'd2);
      write_u32(PROFILE_BASE+8, 32'd128);
      write_u32(PROFILE_BASE+12, 32'd2);
      write_u32(PROFILE_BASE+16, 32'd17);
      write_u32(PROFILE_BASE+28, 32'd8);
      for (integer group=0; group<2; group++)
        for (integer local_column=0; local_column<columns; local_column++) begin
          address = PROFILE_BASE+64+(group*columns+local_column)*8;
          write_u32(address, 32'h4000_0000);
          l1.mem[address+4] = 8'd30;
          l1.mem[address+5] = 8'hf8;
          for (integer k=0; k<128; k++) begin
            address = WEIGHT_BASE+group*1024+(k/8)*64+
                      (k%8)*8+local_column/2;
            write_int4(address, local_column, 4'sd7);
          end
        end
    end
  endtask

  task automatic make_desc(
    input integer phase, input integer base_column, input integer columns,
    input integer phase_flags, input integer wide_base, input integer shift_base
  );
    begin
      desc = '0;
      put8('h00,8'd3); put8('h01,8'd2); put16('h02,16'd256);
      put64('h08,64'd0); put64('h10,64'(WEIGHT_BASE));
      put64('h18,64'(PROFILE_BASE)); put64('h20,64'(SCRATCH_BASE));
      put64('h28,64'(ACT_BASE)); put64('h30,64'(wide_base));
      put32('h38,32'h0000_10c2);
      put32('h40,32'd1); put32('h44,32'd17); put32('h48,32'd256);
      put32('h50,32'(base_column)); put32('h54,32'(columns));
      put32('h58,32'(phase)); put32('h5c,32'(phase_flags));
      put64('h60,64'd1024); put64('h68,64'd2048);
      put64('h70,64'(64+2*columns*8)); put64('h78,64'd64);
      put64('h80,64'd256); put64('h88,64'(columns*8));
      put64('h90,64'(shift_base)); put64('h98,64'd0);
      put64('ha0,64'(SCALE_BASE)); put32('ha8,32'(columns));
      put32('hac,32'd0); put32('hb0,32'd4); put32('hb4,32'd0);
      put64('hb8,64'(STATE_BASE)); put32('hc0,32'd64);
      put32('hc4,32'd2); put64('hc8,64'(SUMMARY_BASE));
      put32('hd0,32'd64); put32('hd4,32'd32);
    end
  endtask

  task automatic make_batch_desc(
    input integer phase, input integer phase_flags
  );
    begin
      make_desc(phase,0,16,phase_flags,WIDE0_BASE,SHIFT0_BASE);
      put8('h00,8'd4);
      put32('h40,32'd4);
      put32('h44,32'd16);
      put32('hc4,32'd1);
      put64('h60,64'd4096);
      put64('h78,64'd128);
      put64('h80,64'd1024);
      put64('h88,64'd512);
      put32('ha8,32'd64);
      put32('hb0,32'd16);
      put32('hc0,32'd256);
      put32('hd0,32'd128);
      put64('hb8,64'(BATCH_STATE_BASE));
      put64('hc8,64'(BATCH_SUMMARY_BASE));
      put64('h28,64'(BATCH_ACT_BASE));
      put64('h20,64'(BATCH_OUTPUT_BASE));
      put64('h30,64'(BATCH_WIDE_BASE));
      put64('h90,64'(BATCH_SHIFT_BASE));
    end
  endtask

  task automatic submit_success(input integer expected_progress);
    integer timeout;
    integer start_cycle;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk); timeout++;
      end
      if (!task_ready) $fatal(1,"GROUP_REQUANT task ready timeout");
      start_cycle = cycle_count;
      @(negedge clk); task_valid = 1'b1;
      @(negedge clk); task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 100000) begin
        @(posedge clk); timeout++;
      end
      if (!done_valid) $fatal(1,"GROUP_REQUANT task timeout state=%0d",dut.u_group_requant_controller.control_q.state_q);
      if (done_status != NPU_STATUS_SUCCESS)
        $fatal(1,"GROUP_REQUANT status=%0d fault=%h state=%0d valid=%0d rows=%0d row=%0d n=%0d k=%0d tiles=%0d cols=%0d phase=%0d first/last=%0d/%0d accum/reduce/final=%0d/%0d/%0d counts=%0d/%0d prog=%0d statecnt=%0d stateflags=%h bytes(src/act/wide/shift/state/sum/scale/out)=%0d/%0d/%0d/%0d/%0d/%0d/%0d/%0d",
               done_status,done_fault_addr,dut.u_group_requant_controller.control_q.state_q,
               dut.u_group_requant_controller.desc_valid,dut.u_group_requant_controller.desc_rows,
               dut.u_group_requant_controller.control_q.batch_row_q,
               dut.u_group_requant_controller.desc_n,dut.u_group_requant_controller.desc_k,
               dut.u_group_requant_controller.desc_total_tiles,
               dut.u_group_requant_controller.desc_tile_cols,
               dut.u_group_requant_controller.desc_phase,dut.u_group_requant_controller.desc_first,
               dut.u_group_requant_controller.desc_last,dut.u_group_requant_controller.control_q.accum_count_q,
               dut.u_group_requant_controller.control_q.reduce_count_q,dut.u_group_requant_controller.control_q.final_count_q,
               dut.u_group_requant_controller.control_q.state_rsp_q,dut.u_group_requant_controller.control_q.state_req_q,
               dut.u_group_requant_controller.control_q.progress_q,dut.u_group_requant_controller.control_q.state_total_q,
               dut.u_group_requant_controller.control_q.state_flags_q,
               desc['h60*8+:64],desc['h80*8+:64],
               desc['h88*8+:64],desc['ha8*8+:32],desc['hc0*8+:32],
               desc['hd0*8+:32],desc['hb0*8+:32],desc['h78*8+:64]);
      if (done_progress != 64'(expected_progress))
        $fatal(1,"GROUP_REQUANT progress=%0d expected=%0d",done_progress,expected_progress);
      $display("GROUP_REQUANT_PHASE_CYCLES version=%0d phase=%0d columns=%0d cycles=%0d",
               desc[7:0], desc['h58*8 +: 32], desc['h54*8 +: 32],
               cycle_count-start_cycle);
      if (desc['h58*8 +: 32] == 1 && desc['h50*8 +: 32] == 0)
        first_accum_cycles = cycle_count-start_cycle;
      if (desc['h58*8 +: 32] == 1 && desc['h50*8 +: 32] == 16)
        second_accum_cycles = cycle_count-start_cycle;
      @(posedge clk);
    end
  endtask

  task automatic submit_status(input logic [7:0] expected_status);
    integer timeout;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk); timeout++;
      end
      if (!task_ready) $fatal(1,"GROUP_REQUANT task ready timeout");
      @(negedge clk); task_valid = 1'b1;
      @(negedge clk); task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 100000) begin
        @(posedge clk); timeout++;
      end
      observed_fault = done_fault_addr;
      if (!done_valid || done_status != expected_status)
        $fatal(1,"GROUP_REQUANT status=%0d expected=%0d state=%0d",
               done_status,expected_status,dut.u_group_requant_controller.control_q.state_q);
      @(posedge clk);
    end
  endtask

  function automatic integer rne_reference(input integer value, input integer shift);
    integer magnitude, quotient, remainder, half;
    begin
      if (shift <= 60)
        return value * (1 << (60-shift));
      magnitude = value < 0 ? -value : value;
      quotient = magnitude >> (shift-60);
      remainder = magnitude & ((1 << (shift-60))-1);
      half = 1 << (shift-60-1);
      if (remainder > half || (remainder == half && (quotient & 1)))
        quotient++;
      return value < 0 ? -quotient : quotient;
    end
  endfunction

  initial begin
    integer maximum;
    integer expected;
    clk = 1'b0; reset_n = 1'b0; task_valid = 1'b0; cycle_count = 0;
    opcode = NPU_MATRIX_GROUP_REQUANT_GEMM; command_id = 12'h447; desc = '0;
    for (integer index=0; index<MEM_BYTES; index++) l1.mem[index] = 8'd0;
    repeat (5) @(posedge clk); reset_n = 1'b1;

    for (integer k=0; k<256; k++)
      l1.mem[ACT_BASE+k] = 8'(activation_value(k));
    for (integer column=0; column<17; column++) begin
      expected_dot[column] = 0;
      for (integer k=0; k<256; k++)
        expected_dot[column] += activation_value(k) *
          (weight_code_value(k,column)-weight_zero_value(k/128,column));
    end

    /* Post-DYNAMIC_A8 M4TS: READY, two tiles, M_A=2^30, N_A=30. */
    write_u32(STATE_BASE+0,32'h5354_344d);
    write_u32(STATE_BASE+4,32'd2);
    write_u32(STATE_BASE+8,32'd1);
    write_u32(STATE_BASE+12,32'd2);
    write_u32(STATE_BASE+20,32'h3f80_0000);
    write_u64(STATE_BASE+24,64'h0000_001e_4000_0000);

    load_tile(0,16);
    make_desc(1,0,16,1,WIDE0_BASE,SHIFT0_BASE);
    submit_success(16);
    if (read_u32(STATE_BASE+48) != 1)
      $fatal(1,"first ACCUM did not publish count=1");
    if (shift0_write_count != 2)
      $fatal(1,"16-column common shifts used %0d writes expected=2",
             shift0_write_count);
    activation_reads_after_first_tile = activation_sum_read_count;
    // 128-PE模式的Direct A走独立256-bit口，下面只统计窄口的affine校正读。
    /* The wrapper-level single-beat handshake exposes two accepted request
     * cycles per 64-bit read in this latency model: 16 beats/group, 2 groups. */
    if (activation_reads_after_first_tile != (PHYSICAL_PE_COUNT==128 ? 0 : 64))
      $fatal(1,"first ACCUM activation-sum request cycles=%0d; wide feeder removes Direct reads from the narrow port",
             activation_reads_after_first_tile);

    load_tile(16,1);
    make_desc(1,16,1,2,WIDE1_BASE,SHIFT1_BASE);
    submit_success(1);
    if (read_u32(STATE_BASE+48) != 2)
      $fatal(1,"second ACCUM did not publish count=2");
    if (shift1_write_count != 1)
      $fatal(1,"1-column common shift used %0d writes expected=1",
             shift1_write_count);
    /* The second tile still consumes one Direct-array A stream (32 accepted
     * request cycles in this wrapper model).  The cached group sums remove
     * the other 32 cycles that the original controller read solely for
     * affine zero-point correction. */
    if (activation_sum_read_count-activation_reads_after_first_tile != (PHYSICAL_PE_COUNT==128 ? 0 : 32))
      $fatal(1,"second ACCUM activation reads=%0d; cached affine sums must not be re-read",
             activation_sum_read_count-activation_reads_after_first_tile);
    if (second_accum_cycles >= first_accum_cycles)
      $fatal(1,"cached ACCUM cycles=%0d did not improve first=%0d",
             second_accum_cycles,first_accum_cycles);

    make_desc(2,0,16,3,WIDE0_BASE,SHIFT0_BASE);
    submit_success(2);
    expected_shift = l1.mem[STATE_BASE+30];
    maximum = 0;
    for (integer column=0; column<17; column++)
      if ((expected_dot[column] < 0 ? -expected_dot[column] :
           expected_dot[column]) > maximum)
        maximum = expected_dot[column] < 0 ? -expected_dot[column] :
                  expected_dot[column];
    if (maximum != 48000 || expected_shift != 61)
      $fatal(1,"reference maximum/shift got max=%0d shift=%0d global=%h s0=%h/%h s1=%h/%h scaled=%h threshold=%h",
             maximum,expected_shift,dut.u_group_requant_controller.control_q.global_max_q,
             read_u64(SUMMARY_BASE+16),read_u64(SUMMARY_BASE+24),
             read_u64(SUMMARY_BASE+48),read_u64(SUMMARY_BASE+56),
             dut.u_group_requant_controller.control_q.scaled_max_q,
             dut.u_group_requant_controller.control_q.scale_threshold_q);

    make_desc(3,0,16,1,WIDE0_BASE,SHIFT0_BASE);
    if (inject_fault) begin
      submit_status(NPU_STATUS_ADDR_FAULT);
      if (!fault_seen || observed_fault != 48'(WIDE0_BASE+fault_index*8) ||
          accepted_count != response_count || l1.count_q != 0)
        $fatal(1,"FINAL fault/drain mismatch fault=%h expected=%h L1=%0d/%0d queue=%0d",
          observed_fault,48'(WIDE0_BASE+fault_index*8),
          accepted_count,response_count,l1.count_q);
      $display("GROUP_REQUANT_FINAL_FAULT_PASS index=%0d max_pending=%0d",fault_index,max_pending);
      $finish;
    end
    submit_success(16);
    if (final_shift_reads != 2 || final_wide_reads != 16)
      $fatal(1,"FINAL reads shifts=%0d wide=%0d expected=2/16",
          final_shift_reads,final_wide_reads);
    $display("GROUP_REQUANT_FINAL_PREFETCH_READS shifts=%0d wide=%0d max_pending=%0d",
        final_shift_reads,final_wide_reads,max_pending);
    for (integer column=0; column<16; column++) begin
      expected = rne_reference(expected_dot[column],expected_shift);
      if (read_s16(SCRATCH_BASE+column*2) !== expected)
        $fatal(1,"FINAL0 col=%0d got=%0d expected=%0d dot=%0d",
               column,read_s16(SCRATCH_BASE+column*2),expected,
               expected_dot[column]);
    end

    make_desc(3,16,1,2,WIDE1_BASE,SHIFT1_BASE);
    submit_success(1);
    expected = rne_reference(expected_dot[16],expected_shift);
    if (read_s16(SCRATCH_BASE) !== expected)
      $fatal(1,"FINAL1 got=%0d expected=%0d dot=%0d",
             read_s16(SCRATCH_BASE),expected,expected_dot[16]);
    if (read_u32(STATE_BASE+56) != 2)
      $fatal(1,"FINAL did not publish count=2");
    if(PHYSICAL_PE_COUNT==128 && fast_accepts!=36*direct_task_count)
      $fatal(1,"large Matrix did not execute every group through the wide feeder: %0d/%0d",fast_accepts,direct_task_count);
    $display("GROUP_REQUANT_MATRIX_PROFILE physical_pe=%0d first_accum=%0d second_accum=%0d wide_reads=%0d pe_steps=%0d",
      PHYSICAL_PE_COUNT,first_accum_cycles,second_accum_cycles,fast_accepts,pe_issue_count);
    if (direct_task_count != 4 || pe_issue_count == 0)
      $fatal(1,"GROUP_REQUANT did not reuse Direct array direct=%0d pe_issue=%0d",
             direct_task_count,pe_issue_count);
    $display("PASS: GROUP_REQUANT v3 compact-wide K=256 N=17 Direct reuse direct=%0d pe_issue=%0d shift=%0d",
             direct_task_count,pe_issue_count,expected_shift);

    /* GROUP_REQUANT v4 batches four rows with one static descriptor.  Keep all four
     * activation vectors and M4TS states distinct, then check each row's
     * accumulation, REDUCE shift, and packed INT16 output independently. */
    for (integer row=0; row<4; row++) begin
      for (integer k=0; k<256; k++)
        l1.mem[BATCH_ACT_BASE+row*256+k] = 8'(row == 0
          ? activation_value(k) : 3+row+(k%11));
      for (integer index=0; index<64; index++)
        l1.mem[BATCH_STATE_BASE+row*64+index] = 8'd0;
      write_u32(BATCH_STATE_BASE+row*64+0,32'h5354_344d);
      write_u32(BATCH_STATE_BASE+row*64+4,32'd2);
      write_u32(BATCH_STATE_BASE+row*64+8,32'd1);
      write_u32(BATCH_STATE_BASE+row*64+12,32'd1);
      write_u32(BATCH_STATE_BASE+row*64+20,32'h3f80_0000);
      write_u64(BATCH_STATE_BASE+row*64+24,64'h0000_001e_4000_0000);
      for (integer column=0; column<16; column++) begin
        expected_dot[row*16+column] = 0;
        for (integer k=0; k<256; k++)
          expected_dot[row*16+column] += (row == 0
            ? activation_value(k) : 3+row+(k%11)) *
            (weight_code_value(k,column)-weight_zero_value(k/128,column));
      end
    end
    for (integer index=0; index<128; index++)
      l1.mem[BATCH_SUMMARY_BASE+index] = 8'd0;
    load_tile(0,16);
    write_u32(PROFILE_BASE+16,32'd16);
    make_batch_desc(1,3);
    submit_success(64);
    for (integer row=0; row<4; row++)
      if (read_u32(BATCH_STATE_BASE+row*64+48) != 1)
        $fatal(1,"batch ACCUM row=%0d did not publish count=1",row);

    make_batch_desc(2,3);
    submit_success(4);
    for (integer row=0; row<4; row++) begin
      expected_shift = l1.mem[BATCH_STATE_BASE+row*64+30];
      maximum = 0;
      for (integer column=0; column<16; column++)
        if ((expected_dot[row*16+column] < 0
             ? -expected_dot[row*16+column] : expected_dot[row*16+column])
            > maximum)
          maximum = expected_dot[row*16+column] < 0
            ? -expected_dot[row*16+column] : expected_dot[row*16+column];
      if (read_u64(BATCH_SUMMARY_BASE+row*32+16) == 64'd0 || maximum == 0)
        $fatal(1,"batch REDUCE row=%0d missing row-local summary",row);
    end

    make_batch_desc(3,3);
    submit_success(64);
    for (integer row=0; row<4; row++) begin
      expected_shift = l1.mem[BATCH_STATE_BASE+row*64+30];
      for (integer column=0; column<16; column++) begin
        expected = rne_reference(expected_dot[row*16+column],expected_shift);
        if (read_s16(BATCH_OUTPUT_BASE+row*32+column*2) !== expected)
          $fatal(1,"batch FINAL row=%0d col=%0d got=%0d expected=%0d",
                 row,column,read_s16(BATCH_OUTPUT_BASE+row*32+column*2),expected);
      end
    end
    $display("PASS: GROUP_REQUANT v4 four-row accumulate/reduce/final");

    // 最后一个tile仅有3列；新首地址包含列偏移，row stride仍由全N=19生成。
    for(integer row=0;row<4;row++)begin
      for(integer b=0;b<24;b++)
        l1.mem[L1_BASE_OFFSET+'h2000+row*152+b]=l1.mem[BATCH_WIDE_BASE+row*128+b];
      for(integer b=0;b<3;b++)
        l1.mem[L1_BASE_OFFSET+'h2400+row*24+b]=l1.mem[BATCH_SHIFT_BASE+row*16+b];
      for(integer b=0;b<40;b++)l1.mem[L1_BASE_OFFSET+'h2500+row*40+b]=8'ha5;
      for(integer b=0;b<64;b++)
        l1.mem[L1_BASE_OFFSET+'h2600+row*64+b]=l1.mem[BATCH_STATE_BASE+row*64+b];
      write_u32(L1_BASE_OFFSET+'h2600+row*64+12,2);
      write_u32(L1_BASE_OFFSET+'h2600+row*64+48,2);
      write_u32(L1_BASE_OFFSET+'h2600+row*64+52,2);
      write_u32(L1_BASE_OFFSET+'h2600+row*64+56,1);
    end
    make_batch_desc(3,2);
    put32('h44,19);put32('h50,16);put32('h54,3);put32('hc4,2);
    put64('h30,64'(L1_BASE_OFFSET+'h2000));put64('h88,480);
    put64('h90,64'(L1_BASE_OFFSET+'h2400));put32('ha8,75);
    put64('h20,64'(L1_BASE_OFFSET+'h2500));put64('h78,126);
    put64('hb8,64'(L1_BASE_OFFSET+'h2600));
    put64('hc8,64'(L1_BASE_OFFSET+'h2800));put32('hd0,256);
    submit_success(12);
    for(integer row=0;row<4;row++)begin
      expected_shift=l1.mem[L1_BASE_OFFSET+'h2600+row*64+30];
      for(integer column=0;column<3;column++)begin
        expected=rne_reference(expected_dot[row*16+column],expected_shift);
        if(read_s16(L1_BASE_OFFSET+'h2500+row*40+column*2)!==expected)
          $fatal(1,"batch tail row=%0d col=%0d mismatch",row,column);
      end
      if(l1.mem[L1_BASE_OFFSET+'h2500+row*40+6]!=8'ha5)
        $fatal(1,"batch tail overwrote row padding row=%0d",row);
    end
    $display("PASS: GROUP_REQUANT v4 N19 four-row tail exact regions and strobes");


    /* A dense high-amplitude row needs output_shift=64.  This guards the
     * 0..126 M4TS shift contract and catches the former artificial 63 limit. */
    for (integer k=0; k<256; k++)
      l1.mem[ACT_BASE+k] = 8'd127;
    for (integer index=0; index<128; index++)
      l1.mem[STATE_BASE+index] = 8'd0;
    write_u32(STATE_BASE+0,32'h5354_344d);
    write_u32(STATE_BASE+4,32'd2);
    write_u32(STATE_BASE+8,32'd1);
    write_u32(STATE_BASE+12,32'd2);
    write_u32(STATE_BASE+20,32'h3f80_0000);
    write_u64(STATE_BASE+24,64'h0000_001e_4000_0000);

    load_dense_tile(16);
    make_desc(1,0,16,1,WIDE0_BASE,SHIFT0_BASE);
    submit_success(16);
    load_dense_tile(1);
    make_desc(1,16,1,2,WIDE1_BASE,SHIFT1_BASE);
    submit_success(1);
    make_desc(2,0,16,3,WIDE0_BASE,SHIFT0_BASE);
    submit_success(2);
    expected_shift = l1.mem[STATE_BASE+30];
    if (expected_shift != 64)
      $fatal(1,"dense GROUP_REQUANT output shift=%0d expected=64",expected_shift);
    write_u32(STATE_BASE+60,read_u32(STATE_BASE+60)|32'd1);
    make_desc(3,0,16,1,WIDE0_BASE,SHIFT0_BASE);
    submit_status(NPU_STATUS_BAD_DESC);
    write_u32(STATE_BASE+60,32'h4180_0000);
    make_desc(3,0,16,1,WIDE0_BASE,SHIFT0_BASE);
    submit_success(16);
    for (integer column=0; column<16; column++)
      if (read_s16(SCRATCH_BASE+column*2) !== 16'sd30480)
        $fatal(1,"dense FINAL col=%0d got=%0d expected=30480",
               column,read_s16(SCRATCH_BASE+column*2));
    make_desc(3,16,1,2,WIDE1_BASE,SHIFT1_BASE);
    submit_success(1);
    if (read_s16(SCRATCH_BASE) !== 16'sd30480)
      $fatal(1,"dense FINAL tail got=%0d expected=30480",
             read_s16(SCRATCH_BASE));
    $display("PASS: dense GROUP_REQUANT shift=%0d accepts state range 0..126",
             expected_shift);

    /* Legacy v2 keeps two 64-bit beats per accumulator.  Exercise the same
     * streaming writer across the 32-beat full tile and two-beat tail. */
    for (integer index=0; index<128; index++)
      l1.mem[STATE_BASE+index] = 8'd0;
    write_u32(STATE_BASE+0,32'h5354_344d);
    write_u32(STATE_BASE+4,32'd2);
    write_u32(STATE_BASE+8,32'd1);
    write_u32(STATE_BASE+12,32'd2);
    write_u32(STATE_BASE+20,32'h3f80_0000);
    write_u64(STATE_BASE+24,64'h0000_001e_4000_0000);
    for (integer k=0; k<256; k++)
      l1.mem[ACT_BASE+k] = 8'(activation_value(k));
    for (integer column=0; column<17; column++) begin
      expected_dot[column] = 0;
      for (integer k=0; k<256; k++)
        expected_dot[column] += activation_value(k) *
          (weight_code_value(k,column)-weight_zero_value(k/128,column));
    end
    load_tile(0,16);
    make_desc(1,0,16,1,WIDE0_BASE,SHIFT0_BASE);
    put8('h00,8'd2); put64('h88,64'd256);
    submit_success(16);
    load_tile(16,1);
    make_desc(1,16,1,2,WIDE1_BASE,SHIFT1_BASE);
    put8('h00,8'd2); put64('h88,64'd16);
    submit_success(1);
    make_desc(2,0,16,3,WIDE0_BASE,SHIFT0_BASE);
    put8('h00,8'd2); put64('h88,64'd256);
    submit_success(2);
    expected_shift = l1.mem[STATE_BASE+30];
    make_desc(3,0,16,1,WIDE0_BASE,SHIFT0_BASE);
    put8('h00,8'd2); put64('h88,64'd256);
    submit_success(16);
    for (integer column=0; column<16; column++) begin
      expected = rne_reference(expected_dot[column],expected_shift);
      if (read_s16(SCRATCH_BASE+column*2) !== expected)
        $fatal(1,"legacy v2 FINAL col=%0d got=%0d expected=%0d",
               column,read_s16(SCRATCH_BASE+column*2),expected);
    end
    make_desc(3,16,1,2,WIDE1_BASE,SHIFT1_BASE);
    put8('h00,8'd2); put64('h88,64'd16);
    submit_success(1);
    expected = rne_reference(expected_dot[16],expected_shift);
    if (read_s16(SCRATCH_BASE) !== expected)
      $fatal(1,"legacy v2 FINAL tail got=%0d expected=%0d",
             read_s16(SCRATCH_BASE),expected);
    $display("PASS: GROUP_REQUANT v2 legacy-wide streaming write and readback");
    // Real FINAL tasks: saturation must remain a successful task and preserve producer ID.
    @(negedge clk); numeric_clear=7;
    @(negedge clk); numeric_clear=0;
    for (integer sign_test=0; sign_test<2; sign_test++) begin
      integer output_exponent;
      write_u32(STATE_BASE+56,1);
      l1.mem[STATE_BASE+30]=1;
      output_exponent = 1-integer'(l1.mem[STATE_BASE+29])-integer'(l1.mem[STATE_BASE+28]);
      write_u32(STATE_BASE+60,32'(127+output_exponent)<<23);
      l1.mem[SHIFT1_BASE]=l1.mem[STATE_BASE+29];
      write_u64(WIDE1_BASE,sign_test==0 ? 64'h0000_0000_7fff_ffff : 64'hffff_ffff_8000_0000);
      write_u64(WIDE1_BASE+8,sign_test==0 ? 64'd0 : 64'hffff_ffff_ffff_ffff);
      submit_success(1);
      if (read_s16(SCRATCH_BASE) !== (sign_test==0 ? 32767 : -32768))
        $fatal(1,"FINAL did not saturate expected sign");
    end
    repeat(8) @(negedge clk);
    if (numeric_status != 1 || numeric_count[0] != 2 || numeric_first[0] != 16'h2055)
      $fatal(1,"FINAL diagnostics count/status/producer incorrect: %h %0d %h",
             numeric_status,numeric_count[0],numeric_first[0]);
    $display("PASS: real GROUP_REQUANT FINAL reports two legal saturations once each");
    write_u32(STATE_BASE+56,1);
    write_u64(WIDE1_BASE,0);
    write_u64(WIDE1_BASE+8,1); // legacy high word is not a sign extension
    submit_status(NPU_STATUS_NUMERIC_EXCEPTION);
    repeat(8) @(negedge clk);
    if (numeric_status != 3 || numeric_count[1] != 1 || numeric_first[1] != 16'h2055)
      $fatal(1,"internal range error was not reported once");
    load_tile(16,1);
    write_u32(STATE_BASE+48,1);
    make_desc(1,16,1,2,WIDE1_BASE,SHIFT1_BASE);
    write_u32(PROFILE_BASE+64,read_u32(PROFILE_BASE+64) | 1);
    submit_status(NPU_STATUS_BAD_DESC);
    repeat(12) @(negedge clk);
    if (numeric_status != 7 || numeric_count[0] != 2 ||
        numeric_count[1] != 1 || numeric_count[2] != 1 || numeric_first[2] != 16'h2055)
      $fatal(1,"invalid scale was not distinguished from overflow: status=%h counts=%0d/%0d/%0d id=%h",
             numeric_status,numeric_count[0],numeric_count[1],numeric_count[2],numeric_first[2]);
    $display("PASS: real GROUP_REQUANT range and profile errors remain separate sticky categories");
    $finish;
  end

  always @(posedge clk) begin
    if (!reset_n) cycle_count <= 0;
    else cycle_count <= cycle_count + 1;
  end
endmodule
