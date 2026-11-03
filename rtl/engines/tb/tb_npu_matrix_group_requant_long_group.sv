`timescale 1ns/1ps

/* End-to-end compact GROUP_REQUANT v3 long-group regression. The physical PE count
 * is explicit; GROUP_REQUANT must issue the existing
 * Direct W4A8 path rather than instantiate a second multiply array. */
module tb_npu_matrix_group_requant_long_group #(
  parameter bit W4A8_PROFILE = 1'b0,
  parameter int unsigned PHYSICAL_PE_COUNT = 16
);
  // 每个 group 共 256 个物理 PE 步骤；宽阵列缩短发射拍数，窗口另含一次准入拍。
  localparam int unsigned EXPECTED_STEPS = 256 / PHYSICAL_PE_COUNT;
  localparam int unsigned EXPECTED_WINDOW = EXPECTED_STEPS + 1;
  integer test_k, test_groups;
  logic [63:0] perf_window, perf_steps, perf_active_slots, perf_available_slots;
  longint sum_window=0,sum_steps=0,sum_active_slots=0,sum_available_slots=0;
  integer last_direct_cycle=0, interval_min=100000, interval_max=0, interval_sum=0;
  longint sum_direct_task_cycles=0;
  integer direct_completions=0, panel_read_count=0, panel_read_start=0;
  always @(posedge clk) if (reset_n) begin
    cycle_count=cycle_count+1;
    if (dut.multi_dtype_outer_done_valid && dut.group_requant_direct_done_ready) begin
      sum_window+=perf_window;sum_steps+=perf_steps;
      sum_active_slots+=perf_active_slots;sum_available_slots+=perf_available_slots;
      sum_direct_task_cycles+=cycle_count-last_direct_cycle;
      direct_completions++;
      if (direct_completions<=3 || direct_completions==test_groups)
        $display("GROUP_REQUANT_DIRECT_CHILD group=%0d task_cycles=%0d pe_window=%0d panel_reads=%0d",
          direct_completions-1,cycle_count-last_direct_cycle,perf_window,
          panel_read_count-panel_read_start);
    end
    if (panel_req_valid && panel_req_ready && !panel_req_write)
      panel_read_count++;
    if (dut.group_requant_direct_task_valid && dut.multi_dtype_outer_task_ready) begin
      if (direct_task_count>0) begin
        interval_min=(cycle_count-last_direct_cycle)<interval_min ? (cycle_count-last_direct_cycle) : interval_min;
        interval_max=(cycle_count-last_direct_cycle)>interval_max ? (cycle_count-last_direct_cycle) : interval_max;
        interval_sum+=cycle_count-last_direct_cycle;
      end
      last_direct_cycle=cycle_count;
      panel_read_start=panel_read_count;
    end
  end
  integer cycle_count;
  integer child_state_cycles [0:31];
  integer child_panel_wait_cycles, child_l1_wait_cycles;
  integer profiled_children=0;
  integer child_scratch_writes=0;
  logic child_active = 1'b0;
  wire [4:0] direct_state =
    dut.g_outer_engine.u_multi_dtype_outer_engine.u_controller.state_q;

  // State occupancy is not PE activity: a COMPUTE state can contain idle
  // slots. Keep physical window, task duration and backpressure separate.
  always @(posedge clk) if (reset_n) begin
    if (dut.multi_dtype_outer_l1_req_valid &&
        dut.g_outer_engine.u_multi_dtype_outer_engine.l1_req_ready_i &&
        dut.multi_dtype_outer_l1_req_write) begin
      child_scratch_writes++;
      $fatal(1,"GROUP_REQUANT registered-result child issued an unnecessary scratch write");
    end
    if (child_active) begin
      child_state_cycles[direct_state]++;
      if (panel_req_valid && !panel_req_ready)
        child_panel_wait_cycles++;
      if (dut.multi_dtype_outer_l1_req_valid &&
          !dut.g_outer_engine.u_multi_dtype_outer_engine.l1_req_ready_i)
        child_l1_wait_cycles++;
    end
    if (dut.multi_dtype_outer_done_valid && dut.group_requant_direct_done_ready) begin
      if (dut.multi_dtype_outer_done_status==NPU_STATUS_SUCCESS &&
          dut.g_outer_engine.u_multi_dtype_outer_engine.compute_datapath_pipeline_pending)
        $fatal(1,"result-only DONE overtook an in-flight product or capture");
      if (profiled_children<3 || profiled_children+1==test_groups) begin
        for (integer state_index=0; state_index<32; state_index++)
          if (child_state_cycles[state_index]!=0)
            $display("GROUP_REQUANT_CHILD_STATE group=%0d state=%0d cycles=%0d",
              profiled_children,state_index,child_state_cycles[state_index]);
        $display("GROUP_REQUANT_CHILD_BACKPRESSURE group=%0d panel_wait=%0d scalar_l1_wait=%0d",
          profiled_children,child_panel_wait_cycles,child_l1_wait_cycles);
      end
      profiled_children++;
      child_active=1'b0;
    end
    if (dut.group_requant_direct_task_valid && dut.multi_dtype_outer_task_ready) begin
      for (integer state_index=0; state_index<32; state_index++)
        child_state_cycles[state_index]=0;
      child_panel_wait_cycles=0;
      child_l1_wait_cycles=0;
      child_active=1'b1;
    end
  end
  import npu_engine_pkg::*;

  localparam integer MEM_BYTES = 131072;
  localparam integer ACT_BASE = 'h000;
  localparam integer BATCH_ACT_BASE = 'h1000;
  localparam integer WEIGHT_BASE = 'h4000;
  localparam integer PROFILE_BASE = 'h14000;
  localparam integer SCRATCH_BASE = 'h18000;
  localparam integer WIDE0_BASE = 'h18400;
  localparam integer SHIFT0_BASE = 'h18500;
  localparam integer STATE_BASE = 'h18600;
  localparam integer SUMMARY_BASE = 'h18700;
  localparam integer BATCH_STATE_BASE = 'he00;
  localparam integer BATCH_SUMMARY_BASE = 'he80;
  localparam integer SCALE_BASE = 'h18800;
  localparam integer WIDE1_BASE = 'hd80;
  localparam integer SHIFT1_BASE = 'hda0;

  logic clk, reset_n;
  logic task_valid, task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;
  logic l1_req_valid, l1_req_ready, l1_req_write;
  logic [19:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid, l1_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;
  logic panel_req_valid, panel_req_ready, panel_req_write;
  logic panel_req_b_only, panel_req_compact_a;
  logic [1:0] panel_req_dtype;
  logic [19:0] panel_req_a_base, panel_req_b_base, panel_req_c_base;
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
  integer expected_dot [0:31];
  integer expected_shift;
  // 与宽 SoC 使用相同的 4096-bit 原生读取口；旧 testbench 未接此口，128 PE 会永久等待。
  localparam int FAST_DATA_W=4096;
  logic fast_valid,fast_ready,fast_response_valid,fast_response_ready;
  logic [20:0] fast_address;
  logic [FAST_DATA_W/64-1:0] fast_mask;
  logic [FAST_DATA_W-1:0] fast_response_data;
  logic [2:0] fast_response_status;
  integer native_reads=0;
  assign fast_ready=!fast_response_valid || fast_response_ready;
  always_ff @(posedge clk or negedge reset_n) begin
    if(!reset_n)begin
      fast_response_valid<=0;fast_response_data<=0;fast_response_status<=0;
      native_reads<=0;
    end else if(fast_ready)begin
      fast_response_valid<=fast_valid;
      if(fast_valid)begin
        native_reads<=native_reads+1;
        fast_response_data<=0;
        fast_response_status<=fast_address[2:0]!=0 ? 3'd3 : 3'd0;
        for(integer lane=0;lane<FAST_DATA_W/64;lane++)if(fast_mask[lane])begin
          if(int'(fast_address)+lane*8>MEM_BYTES-8)fast_response_status<=3'd2;
          else for(integer b=0;b<8;b++)
            fast_response_data[lane*64+b*8+:8]<=l1.mem[int'(fast_address)+lane*8+b];
        end
      end
    end
  end

  npu_matrix_engine #(
    .OUTER_ENABLE(1'b1), .SCALAR_ENABLE(1'b0),
    .W4A8_ONLY(W4A8_PROFILE), .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),
    .FAST_L1_DATA_W(FAST_DATA_W),
    .MQR1_REQUANT_ENABLE(!W4A8_PROFILE),
    .BASE_MUL_ROWS(8), .BASE_MUL_COLS(16)
  ) dut (
    .clk_i(clk), .reset_n(reset_n),
    .fast_l1_req_valid_o(fast_valid),.fast_l1_req_ready_i(fast_ready),
    .fast_l1_req_addr_o(fast_address),.fast_l1_req_mask_o(fast_mask),
    .fast_l1_rsp_valid_i(fast_response_valid),.fast_l1_rsp_ready_o(fast_response_ready),
    .fast_l1_rsp_data_i(fast_response_data),.fast_l1_rsp_status_i(fast_response_status),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .opcode_i(opcode), .desc_i(desc),
    .task_outer_supported_o(), .local_psum_valid_o(),
    .matrix_pe_issue_o(matrix_pe_issue), .matrix_compute_window_cycles_o(perf_window),
    .matrix_active_step_cycles_o(perf_steps), .matrix_active_pe_slots_o(perf_active_slots),
    .matrix_available_pe_slots_o(perf_available_slots),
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

  // A controlled L1 service comparison. This does not model DDR traffic or
  // change the production memory path; default regressions remain unchanged.
`ifdef GROUP_REQUANT_PIPELINED_L1_TEST
  npu_pipelined_memory_model #(
    .ADDR_W(20), .MEM_BYTES(MEM_BYTES),
    .QUEUE_DEPTH(16), .RESPONSE_LATENCY(2)
  ) l1 (
`else
  npu_single_beat_memory_model #(
    .ADDR_W(20), .MEM_BYTES(MEM_BYTES)
  ) l1 (
`endif
    .clk_i(clk), .reset_n(reset_n),
    .req_valid_i(l1_req_valid), .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write), .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata), .req_wstrb_i(l1_req_wstrb),
`ifdef GROUP_REQUANT_PIPELINED_L1_TEST
    .stall_mode_i(1'b0),
`else
    .req_burst_len_i(8'd0),
`endif
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready), .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status)
  );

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
    integer address, zero_point;
    write_u32(PROFILE_BASE,32'h3452514d);
    write_u32(PROFILE_BASE+4,3);write_u32(PROFILE_BASE+8,128);
    write_u32(PROFILE_BASE+12,32'(test_groups));write_u32(PROFILE_BASE+16,16);
    write_u32(PROFILE_BASE+20,30);write_u32(PROFILE_BASE+28,4);
    for(integer g=0;g<test_groups;g++)
      for(integer col=0;col<columns;col++) begin
        zero_point=weight_zero_value(g,col);
        write_u32(PROFILE_BASE+64+(g*columns+col)*4,
                  32'(zero_point & 15)<<24);
        for(integer k=0;k<128;k++) begin
          address=WEIGHT_BASE+g*1024+(k/8)*64+(k%8)*8+col/2;
          write_int4(address,col,4'(weight_code_value(g*128+k,col)));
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
      put32('hd0,32'd32); put32('hd4,32'd32);
      put32('h44,16);put32('h48,32'(test_k));put32('hc4,1);
      put64('h60,64'(test_k*4));put64('h68,64'(test_groups*1024));
      put64('h70,64'(64+test_groups*columns*4));put64('h80,64'(test_k));
    end
  endtask

  task automatic make_batch_desc(
    input integer phase, input integer phase_flags
  );
    begin
      make_desc(phase,0,16,phase_flags,WIDE0_BASE,SHIFT0_BASE);
      put8('h00,8'd4);
      put32('h40,32'd2);
      put32('h44,32'd16);
      put32('hc4,32'd1);
      put64('h60,64'd2048);
      put64('h78,64'd64);
      put64('h80,64'd512);
      put64('h88,64'd256);
      put32('ha8,32'd32);
      put32('hb0,32'd8);
      put32('hc0,32'd128);
      put32('hd0,32'd64);
      put64('hb8,64'(BATCH_STATE_BASE));
      put64('hc8,64'(BATCH_SUMMARY_BASE));
      put64('h28,64'(BATCH_ACT_BASE));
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
    integer expected;
    logic signed [63:0] wide_expected;
    test_k=4864;
    if ($value$plusargs("K=%d",test_k)) begin end
    test_groups=test_k/128;
    clk=0;reset_n=0;task_valid=0;cycle_count=0;
    opcode=NPU_MATRIX_GROUP_REQUANT_GEMM;command_id=12'h447;desc='0;
    for(integer i=0;i<MEM_BYTES;i++) l1.mem[i]=0;
    repeat(5) @(posedge clk);reset_n=1;
    for(integer k=0;k<test_k;k++) l1.mem[ACT_BASE+k]=8'(activation_value(k));
    for(integer col=0;col<16;col++) begin
      expected_dot[col]=0;
      for(integer k=0;k<test_k;k++) expected_dot[col]+=activation_value(k)*
          (weight_code_value(k,col)-weight_zero_value(k/128,col));
    end
    write_u32(STATE_BASE,32'h5354344d);write_u32(STATE_BASE+4,2);
    write_u32(STATE_BASE+8,1);write_u32(STATE_BASE+12,1);
    write_u32(STATE_BASE+20,32'h3f800000);
    write_u64(STATE_BASE+24,64'h0000001e40000000);
    load_tile(0,16);make_desc(1,0,16,3,WIDE0_BASE,SHIFT0_BASE);submit_success(16);
    for(integer col=0;col<16;col++) begin
      wide_expected=64'(expected_dot[col])*64'sh40000000;
      if(read_u64(WIDE0_BASE+col*8)!==wide_expected || l1.mem[SHIFT0_BASE+col]!=30)
        $fatal(1,"long ACCUM K=%0d col=%0d wide mismatch got=%h expected=%h",test_k,col,
               read_u64(WIDE0_BASE+col*8),wide_expected);
    end
    make_desc(2,0,16,3,WIDE0_BASE,SHIFT0_BASE);submit_success(1);
    expected_shift=l1.mem[STATE_BASE+30];
    make_desc(3,0,16,3,WIDE0_BASE,SHIFT0_BASE);submit_success(16);
    for(integer col=0;col<16;col++) begin
      expected=rne_reference(expected_dot[col],expected_shift);
      if(read_s16(SCRATCH_BASE+col*2)!==expected)
        $fatal(1,"long FINAL K=%0d col=%0d got=%0d expected=%0d",test_k,col,
               read_s16(SCRATCH_BASE+col*2),expected);
    end
    if (direct_task_count!=test_groups || pe_issue_count!=test_groups*EXPECTED_STEPS)
      $fatal(1,"long group PE count=%0d tasks=%0d",pe_issue_count,direct_task_count);
    if (sum_window != test_groups*EXPECTED_WINDOW || sum_steps != test_groups*EXPECTED_STEPS ||
        sum_active_slots != test_groups*256 || sum_available_slots != test_groups*EXPECTED_WINDOW*PHYSICAL_PE_COUNT)
      $fatal(1,"physical counters window=%0d steps=%0d active=%0d available=%0d",
          sum_window,sum_steps,sum_active_slots,sum_available_slots);
    $display("GROUP_REQUANT_PHYSICAL_WINDOW cycles=%0d logical_steps=%0d active_slots=%0d available_slots=%0d",sum_window,sum_steps,sum_active_slots,sum_available_slots);
    $display("GROUP_REQUANT_CHILD_OCCUPANCY total_task_cycles=%0d pe_window_cycles=%0d idle_cycles=%0d",
        sum_direct_task_cycles,sum_window,sum_direct_task_cycles-sum_window);
    $display("GROUP_REQUANT_LONG_STEADY K=%0d groups=%0d interval_min=%0d interval_max=%0d interval_sum=%0d",test_k,test_groups,interval_min,interval_max,interval_sum);
    $display("PASS: long GROUP_REQUANT K=%0d groups=%0d exact wide/one-RNE output pe_issue=%0d",test_k,test_groups,pe_issue_count);
    $finish;
  end
endmodule
