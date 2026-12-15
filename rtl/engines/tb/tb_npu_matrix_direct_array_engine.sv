`timescale 1ns/1ps

module tb_npu_matrix_direct_array_engine #(
  parameter bit W4A8_PROFILE = 1'b0,
  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter int unsigned L1_BASE_OFFSET = 0
);
  import npu_engine_pkg::*;

  /* Reserve independent A, B, and C panel regions. */
  localparam integer PHYSICAL_PHASES = PHYSICAL_PE_COUNT>=16 ? 1 : 16/PHYSICAL_PE_COUNT;
  localparam integer MEM_BYTES = L1_BASE_OFFSET + 262144;
  localparam integer A_BASE = L1_BASE_OFFSET + 0;
  localparam integer B_BASE = L1_BASE_OFFSET + 65536;
  localparam integer C_BASE = L1_BASE_OFFSET + 131072;
  localparam integer PARAM_BASE = L1_BASE_OFFSET + 196608;

  logic clk;
  logic reset_n;
  logic task_valid;
  logic task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic task_supported;
  logic direct_array_candidate;
  logic local_psum_valid;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;
  logic l1_req_valid;
  logic l1_req_ready;
  logic l1_req_write;
  logic [20:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid;
  logic l1_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;
  logic panel_req_valid;
  logic panel_req_ready;
  logic panel_req_write;
  logic panel_req_b_only;
  logic panel_req_compact_a;
  logic [1:0] panel_req_dtype;
  logic [20:0] panel_req_a_base;
  logic [20:0] panel_req_b_base;
  logic [20:0] panel_req_c_base;
  logic [14:0] panel_req_group;
  logic [2:0] panel_req_pair;
  logic [16*64-1:0] panel_req_wdata;
  logic panel_rsp_valid;
  logic panel_rsp_ready;
  logic [32*64-1:0] panel_rsp_rdata;
  logic [2:0] panel_rsp_status;
  logic array_uop_valid;
  logic array_uop_ready;
  logic [1:0] array_uop_mode;
  logic array_uop_start;
  logic array_uop_last;
  logic [1:0] array_uop_dtype;
  logic [15:0] array_uop_row_mask;
  logic [15:0] array_uop_col_mask;
  logic [16*32-1:0] array_uop_row_operands;
  logic [16*32-1:0] array_uop_col_operands;
  logic [2:0] array_uop_result_pair;
  logic array_uop_rsp_valid;
  logic [16*48-1:0] array_uop_rsp_low;
  logic [16*48-1:0] array_uop_rsp_high;
  logic panel_pending_q;
  int unsigned panel_delay_q;
  int unsigned panel_sequence_q;
  wire panel_gaps = $test$plusargs("panel_gaps");
  logic [32*64-1:0] panel_data_q;
  logic [2:0] panel_status_q;
  logic panel_req_stalled_q;
  logic [1109:0] panel_req_payload_q;
  logic panel_rsp_stalled_q;
  logic [32*64+3-1:0] panel_rsp_payload_q;
  integer panel_req_backpressure_cycles;
  integer cycle_count;
  integer l1_read_request_count;
  integer b_only_request_count;
  integer state_cycle_count [0:31];

  // Keep performance telemetry tied to the controller's encoded state order.
  // The values deliberately mirror npu_matrix_direct_array_controller.state_t;
  // a mislabeled state profile can otherwise send optimization work to the
  // wrong pipeline stage even though the numerical test passes.
  localparam integer ST_VALIDATE = 1;
  localparam integer ST_VALIDATE_AWQ = 2;
  localparam integer ST_PARAM_REQ0 = 3;
  localparam integer ST_PARAM_WAIT0 = 4;
  localparam integer ST_PARAM_REQ1 = 5;
  localparam integer ST_PARAM_WAIT1 = 6;
  localparam integer ST_PARAM_CHECK = 7;
  localparam integer ST_TILE_SETUP = 8;
  localparam integer ST_ACCUM_LOAD = 9;
  localparam integer ST_A_CACHE_REQ = 10;
  localparam integer ST_PANEL_PRIME = 11;
  localparam integer ST_PANEL_WAIT = 12;
  localparam integer ST_COMPUTE = 13;
  localparam integer ST_COMPUTE_DRAIN = 14;
  localparam integer ST_OUT_PREP = 15;
  localparam integer ST_OUT_STORE = 16;
  localparam integer ST_OUT_WAIT = 17;
  localparam integer ST_QUANT_ISSUE = 18;
  localparam integer ST_QUANT_DRAIN = 19;
  localparam integer ST_QUANT_STORE = 20;
  localparam integer ST_QUANT_WAIT = 21;
  localparam integer ST_BLOCK_CLEAR = 22;
  localparam integer ST_DONE = 23;
  logic [511:0] public_raw_result;
  logic wide_valid,wide_ready,wide_rsp_valid,wide_rsp_ready;
  logic [20:0] wide_addr;logic [255:0] wide_data;
  logic [20:0] wide_queue_addr[16];integer wide_queue_due[16];
  integer wide_read_q,wide_write_q,wide_count_q,wide_cycle_q;
  integer wide_case_count,case_max_pe,wide_weight_requests;
  // 1/2注入A首拍或B中段读错误；3/4注入C写/累加种子读错误。
  integer inject_fault=0;
  wire [20:0] injected_addr=inject_fault==1 ? A_BASE : B_BASE+21'd160;
  wire [2:0] wide_status=(inject_fault==1 || inject_fault==2) &&
      wide_queue_addr[wide_read_q]==injected_addr ? 3'd1 : 3'd0;
  wire wide_fire=wide_valid && wide_ready;
  wire wide_return=wide_rsp_valid && wide_rsp_ready;
  assign wide_ready=wide_count_q<8 && (!panel_gaps || wide_cycle_q%5!=0);
  assign wide_rsp_valid=wide_count_q!=0 && wide_cycle_q>=wide_queue_due[wide_read_q];
  always_comb begin
    wide_data=0;
    for(integer b=0;b<32;b++)wide_data[b*8+:8]=l1.mem[wide_queue_addr[wide_read_q]+b];
  end
  always @(posedge clk or negedge reset_n)begin
    if(!reset_n)begin wide_weight_requests<=0;wide_read_q<=0;wide_write_q<=0;wide_count_q<=0;wide_cycle_q<=0;case_max_pe<=0;end
    else begin
      wide_cycle_q<=wide_cycle_q+1;
      if(task_valid && task_ready)case_max_pe<=0;
      else if(dut.u_datapath.array_physical_active_pe_count>case_max_pe)
        case_max_pe<=dut.u_datapath.array_physical_active_pe_count;
      if(wide_fire)begin
        if(wide_addr>=B_BASE && wide_addr<C_BASE)wide_weight_requests<=wide_weight_requests+1;
        wide_queue_addr[wide_write_q]<=wide_addr;wide_queue_due[wide_write_q]<=wide_cycle_q+3;
        wide_write_q<=(wide_write_q+1)%16;
      end
      if(wide_return)wide_read_q<=(wide_read_q+1)%16;
      case({wide_fire,wide_return})
        2'b10:wide_count_q<=wide_count_q+1;
        2'b01:wide_count_q<=wide_count_q-1;
        default:begin end
      endcase
    end
  end
  logic matrix_array_issue;
  logic [63:0] compute_window_cycles;
  logic [63:0] active_step_cycles;
  logic [63:0] active_pe_slots;
  logic [63:0] available_pe_slots;

  wire [1109:0] panel_req_payload = {
    panel_req_write,
    panel_req_b_only,
    panel_req_compact_a,
    panel_req_dtype,
    panel_req_a_base,
    panel_req_b_base,
    panel_req_c_base,
    panel_req_group,
    panel_req_pair,
    panel_req_write ? panel_req_wdata : 1024'd0
  };
  wire [32*64+3-1:0] panel_rsp_payload = {
    panel_rsp_status,
    panel_rsp_rdata
  };

  wire unused_task_outputs = ^{
    task_ready, local_psum_valid, matrix_array_issue,
    array_uop_rsp_high[16*48-1:3*48]
  };

  npu_matrix_direct_array_engine #(
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),.W4A8_ONLY(W4A8_PROFILE)) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .result_only_i(1'b0),
    .fast_l1_req_valid_o(wide_valid),.fast_l1_req_ready_i(wide_ready),.fast_l1_req_addr_o(wide_addr),
    .fast_l1_rsp_valid_i(wide_rsp_valid),.fast_l1_rsp_ready_o(wide_rsp_ready),
    .fast_l1_rsp_data_i(wide_data),.fast_l1_rsp_status_i(wide_status),
    .task_supported_o(task_supported),
    .direct_array_candidate_o(direct_array_candidate),
    .local_psum_valid_o(local_psum_valid),
    .matrix_array_issue_o(matrix_array_issue),
    .compute_window_cycles_o(compute_window_cycles),
    .active_step_cycles_o(active_step_cycles),
    .active_pe_slots_o(active_pe_slots),
    .available_pe_slots_o(available_pe_slots),
    .direct_result_o(public_raw_result),
    .array_uop_valid_i(array_uop_valid),
    .array_uop_ready_o(array_uop_ready),
    .array_uop_mode_i(array_uop_mode),
    .array_uop_start_i(array_uop_start),
    .array_uop_last_i(array_uop_last),
    .array_uop_dtype_i(array_uop_dtype),
    .array_uop_row_mask_i(array_uop_row_mask),
    .array_uop_col_mask_i(array_uop_col_mask),
    .array_uop_row_operands_i(array_uop_row_operands),
    .array_uop_col_operands_i(array_uop_col_operands),
    .array_uop_result_pair_i(array_uop_result_pair),
    .array_uop_rsp_valid_o(array_uop_rsp_valid),
    .array_uop_rsp_low_o(array_uop_rsp_low),
    .array_uop_rsp_high_o(array_uop_rsp_high),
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
    .RESPONSE_LATENCY(2)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .stall_mode_i(1'b0),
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

  wire panel_slot_ready =
    !panel_pending_q || (panel_rsp_valid && panel_rsp_ready);
  assign panel_req_ready = panel_slot_ready &&
    (!panel_gaps || cycle_count[1:0] != 2'd0);
  assign panel_rsp_valid = panel_pending_q && panel_delay_q == 0;
  assign panel_rsp_rdata = panel_data_q;
  assign panel_rsp_status = panel_status_q;

  function automatic logic panel_lane_enabled(input integer lane);
    begin
      if (panel_req_write || panel_req_dtype == NPU_DTYPE_INT32)
        panel_lane_enabled = lane < 16;
      else if (panel_req_b_only)
        panel_lane_enabled = lane >= 16 && lane < 32;
      else if (lane < 16)
        panel_lane_enabled = 1'b1;
      else if (panel_req_dtype == NPU_DTYPE_INT4)
        panel_lane_enabled = lane < 32;
      else if (panel_req_dtype == NPU_DTYPE_INT8)
        panel_lane_enabled = lane < 24;
      else
        panel_lane_enabled = lane < 20;
    end
  endfunction

  function automatic integer unsigned panel_lane_address(input integer lane);
    logic [20:0] address;
    begin
      if (panel_req_write || panel_req_dtype == NPU_DTYPE_INT32) begin
        address = {1'b0, panel_req_c_base} +
          ({18'd0, panel_req_pair} << 7) + 21'(lane << 3);
      end else if (lane < 16) begin
        address = {1'b0, panel_req_a_base} +
          (panel_req_compact_a ? 21'd0 :
           ({6'd0, panel_req_group} << 7)) + 21'(lane << 3);
      end else begin
        address = {1'b0, panel_req_b_base} +
          ({6'd0, panel_req_group} <<
            (panel_req_dtype == NPU_DTYPE_INT4 ? 7 :
             (panel_req_dtype == NPU_DTYPE_INT8 ? 6 : 5))) +
          21'((lane - 16) << 3);
      end
      panel_lane_address = 32'(address);
    end
  endfunction

  always @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      panel_pending_q <= 1'b0;
      panel_delay_q <= 0;
      panel_sequence_q <= 0;
      panel_data_q <= '0;
      panel_status_q <= '0;
      panel_req_stalled_q <= 1'b0;
      panel_req_payload_q <= '0;
      panel_rsp_stalled_q <= 1'b0;
      panel_rsp_payload_q <= '0;
      panel_req_backpressure_cycles <= 0;
      b_only_request_count <= 0;
    end else begin
      if (panel_req_stalled_q &&
          (!panel_req_valid || panel_req_payload !== panel_req_payload_q))
        $fatal(1, "panel request changed while backpressured");
      if (panel_rsp_stalled_q &&
          (!panel_rsp_valid || panel_rsp_payload !== panel_rsp_payload_q))
        $fatal(1, "panel response changed while backpressured");
      panel_req_stalled_q <= panel_req_valid && !panel_req_ready;
      panel_rsp_stalled_q <= panel_rsp_valid && !panel_rsp_ready;
      if (panel_req_valid && !panel_req_ready) begin
        panel_req_payload_q <= panel_req_payload;
        panel_req_backpressure_cycles <= panel_req_backpressure_cycles + 1;
      end
      if (panel_rsp_valid && !panel_rsp_ready)
        panel_rsp_payload_q <= panel_rsp_payload;
      if (panel_delay_q != 0) panel_delay_q <= panel_delay_q - 1;
      if (panel_rsp_valid && panel_rsp_ready)
        panel_pending_q <= 1'b0;
      if (panel_req_valid && panel_req_ready) begin
        if (panel_req_b_only && !panel_req_write)
          b_only_request_count <= b_only_request_count + 1;
        panel_pending_q <= 1'b1;
        panel_delay_q <= panel_gaps ? panel_sequence_q % 4 : 0;
        panel_sequence_q <= panel_sequence_q + 1;
        for (integer lane = 0; lane < 32; lane++) begin
          if (panel_lane_enabled(lane)) begin
            if (panel_req_write) begin
              for (integer byte_idx = 0; byte_idx < 8; byte_idx++) begin
                if (lane < 16) begin
                  l1.mem[panel_lane_address(lane) + byte_idx] <=
                    panel_req_wdata[lane*64 + byte_idx*8 +: 8];
                end
              end
            end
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
          end else begin
            panel_data_q[lane*64 +: 64] <= 64'd0;
          end
        end
        panel_status_q <= ((inject_fault==3 && panel_req_write) ||
                           (inject_fault==4 && !panel_req_write && panel_req_dtype==NPU_DTYPE_INT32))
                          ? 3'd1 : 3'd0;
      end
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      l1_read_request_count <= 0;
      for (integer state_index = 0; state_index < 32; state_index++)
        state_cycle_count[state_index] <= 0;
    end else begin
      state_cycle_count[dut.u_controller.state_q] <=
        state_cycle_count[dut.u_controller.state_q] + 1;
      if (l1_req_valid && l1_req_ready && !l1_req_write)
      l1_read_request_count <= l1_read_request_count + 1;
    end
  end

  always #5 clk = ~clk;

  function automatic integer a_value(
    input logic [1:0] dtype,
    input integer row,
    input integer k
  );
    integer raw;
    begin
      if (dtype == npu_engine_pkg::NPU_DTYPE_INT16 &&
          $test$plusargs("saturate_int16")) begin
        a_value = 32767;
      end else begin
      raw = ((row * 3 + k * 5 + 1) % 13) - 6;
      a_value = dtype == npu_engine_pkg::NPU_DTYPE_INT16 ? raw * 127 : raw;
      end
    end
  endfunction

  function automatic integer b_value(
    input logic [1:0] dtype,
    input integer k,
    input integer col
  );
    integer raw;
    begin
      if (dtype == npu_engine_pkg::NPU_DTYPE_INT16 &&
          $test$plusargs("saturate_int16")) begin
        b_value = 32767;
      end else begin
      raw = ((k * 7 + col * 2 + 3) % 11) - 5;
      b_value = dtype == npu_engine_pkg::NPU_DTYPE_INT16 ? raw * 113 : raw;
      end
    end
  endfunction

  function automatic integer q6_b_value(
    input integer k,
    input integer col
  );
    begin
      q6_b_value = ((k * 13 + col * 11 + 7) % 64) - 32;
    end
  endfunction

  function automatic integer b_offset(
    input logic [1:0] dtype,
    input integer k,
    input integer col,
    input integer n_size
  );
    integer element_index;
    integer element_bytes;
    begin
      element_bytes = dtype == npu_engine_pkg::NPU_DTYPE_INT16 ? 2 : 1;
      element_index = ((((k / 16) * ((n_size + 7) / 8) +
                         (col / 8)) * 16 + (k % 16)) * 8) +
                       (col % 8);
      b_offset = element_index * element_bytes;
    end
  endfunction

  task automatic write_value(
    input integer address,
    input logic [1:0] dtype,
    input logic signed [15:0] value
  );
    begin
      l1.mem[address] = value[7:0];
      if (dtype == npu_engine_pkg::NPU_DTYPE_INT16)
        l1.mem[address + 1] = value[15:8];
    end
  endtask

  task automatic run_w4a8_grouped_requant_case(
    input integer k_size,
    input string label
  );
    integer address;
    integer timeout;
    integer expected;
    integer expected_partial;
    integer group_count;
    bit checked_intermediate;
    integer state_before [0:31];
    begin
      checked_intermediate = 1'b0;
      group_count = k_size / 128;
      for (integer state_index = 0; state_index < 32; state_index++)
        state_before[state_index] = state_cycle_count[state_index];
      for (integer index = 0; index < MEM_BYTES; index++)
        l1.mem[index] = 8'd0;
      for (integer k = 0; k < k_size; k++) begin
        l1.mem[A_BASE + k] = 8'(a_value(NPU_DTYPE_INT8, 0, k));
        for (integer col = 0; col < 16; col++) begin
          address = B_BASE + (k / 8) * 64 + (k % 8) * 8 + col / 2;
          write_int4(address, col, 4'(b_value(NPU_DTYPE_INT8, k, col)));
        end
      end
      for (integer group = 0; group < k_size / 128; group++) begin
        address = PARAM_BASE + group * 192;
        write_mem_word(address + 0, 32'h3152_514d);
        write_mem_word(address + 4,
                       group + 1 < k_size / 128 ? 32'd6 : 32'd5);
        write_mem_word(address + 8, 32'd0);
        write_mem_word(address + 12, 32'd0);
        /* Partial groups retain the full INT32 domain.  Only the final
         * group applies the descriptor's INT8 output clamp. */
        write_mem_word(address + 16,
                       group + 1 < k_size / 128
                         ? 32'h8000_0000 : 32'(-128));
        write_mem_word(address + 20,
                       group + 1 < k_size / 128
                         ? 32'h7fff_ffff : 32'd127);
        write_mem_word(address + 24, 32'd128);
        write_mem_word(address + 28, 32'd16);
        write_mem_word(address + 32, 32'd64);
        for (integer col = 0; col < 16; col++) begin
          write_mem_word(address + 64 + col * 8, 32'h4000_0000);
          l1.mem[address + 64 + col * 8 + 4] = 8'd30;
        end
      end

      desc = '0;
      opcode = NPU_MATRIX_DIRECT_GEMM;
      set_byte('h00, 8'h01);
      set_byte('h01, 8'h02);
      desc['h02 * 8 +: 16] = 16'd256;
      set_dword('h08, 64'(A_BASE));
      set_dword('h10, 64'(B_BASE));
      set_dword('h20, 64'(C_BASE));
      set_dword('h30, 64'(PARAM_BASE));
      set_word('h38, {24'd0, NPU_DTYPE_INT32, NPU_DTYPE_INT32,
                      NPU_DTYPE_INT4, NPU_DTYPE_INT8});
      set_word('h40, 32'd1);
      set_word('h44, 32'd16);
      set_word('h48, 32'(k_size));
      set_word('h4c, 32'd1);
      set_word('h5c, 32'h0000_13a0);
      set_word('h60, 32'd256);
      set_word('h64, 32'd2048);
      set_word('h68, 32'd64);
      set_byte('h90, 8'd12);
      set_byte('h91, 8'd13);
      set_byte('h92, 8'd11);
      #1;
      if (!task_supported || !direct_array_candidate)
        $fatal(1, "grouped W4A8 requant descriptor was not accepted");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 10000) begin
        @(posedge clk);
        timeout++;
        /* The first intermediate response batch must update every column
         * before the next group's parameter fetch proceeds.  Distinct
         * column data catches an off-by-one response/pair association. */
        if (!checked_intermediate && k_size >= 256 &&
            dut.u_controller.awq_group_index_q == 6'd1 &&
            dut.u_controller.state_q >= 1 &&
            /* A profile may have arrived while the previous group's
             * epilogue drained, in which case control proceeds through
             * PARAM_CHECK (7) rather than reissuing PARAM_REQ0..WAIT1. */
            dut.u_controller.state_q <= 7) begin
          for (integer col = 0; col < 16; col++) begin
            expected_partial = 0;
            for (integer k = 0; k < 128; k++)
              expected_partial += a_value(NPU_DTYPE_INT8, 0, k) *
                                  b_value(NPU_DTYPE_INT8, k, col);
            if (dut.u_controller.prior_result_q[col] != expected_partial)
              $fatal(1,
                     "grouped intermediate col=%0d got=%0d expected=%0d",
                     col, dut.u_controller.prior_result_q[col],
                     expected_partial);
          end
          checked_intermediate = 1'b1;
        end
      end
      if (!done_valid || done_status != NPU_STATUS_SUCCESS) begin
        $display("grouped debug magic=%h reserved=%h entrybytes=%0d groupsize=%0d count=%0d dtype=%0d perout=%b min=%0d max=%0d entry15=%h",
                 dut.u_controller.requant_header_q[31:0],
                 dut.u_controller.requant_header_q[63:35],
                 dut.u_controller.requant_header_q[287:256],
                 dut.u_controller.u_requant_issue.requant_group_size,
                 dut.u_controller.u_requant_issue.requant_entry_count,
                 dut.u_controller.u_requant_issue.requant_output_dtype,
                 dut.u_controller.u_requant_issue.requant_per_output,
                 $signed(dut.u_controller.u_requant_issue.requant_activation_min),
                 $signed(dut.u_controller.u_requant_issue.requant_activation_max),
                 dut.u_controller.requant_entry_q[15]);
        for (integer debug_entry = 0; debug_entry < 16; debug_entry++)
          if (dut.u_controller.requant_entry_q[debug_entry][31:0] == 0 ||
              dut.u_controller.requant_entry_q[debug_entry][31] ||
              dut.u_controller.requant_entry_q[debug_entry][39:32] == 0 ||
              dut.u_controller.requant_entry_q[debug_entry][39:38] != 0 ||
              dut.u_controller.requant_entry_q[debug_entry][47:44] !=
                {4{dut.u_controller.requant_entry_q[debug_entry][43]}})
            $display("invalid grouped entry[%0d]=%h", debug_entry,
                     dut.u_controller.requant_entry_q[debug_entry]);
        $fatal(1, "grouped W4A8 requant failed status=%0d state=%0d fault=%h valid=%b header=%h entry0=%h logical_k=%0d",
               done_status, dut.u_controller.state_q, done_fault_addr,
               dut.u_controller.requant_params_valid,
               dut.u_controller.requant_header_q,
               dut.u_controller.requant_entry_q[0],
               dut.u_controller.logical_k_q);
      end
      $display("DIRECT_ARRAY_W4A8_GROUPED_PROFILE %s K=%0d cycles=%0d param=%0d setup=%0d accum_load=%0d acache=%0d prime=%0d panel_wait=%0d compute=%0d compute_drain=%0d outprep=%0d outstore=%0d outwait=%0d quant_issue=%0d quant_drain=%0d quant_store=%0d quant_wait=%0d block_clear=%0d done=%0d pe_window=%0d pe_step=%0d pe_active=%0d pe_available=%0d",
               label, k_size, timeout,
               state_cycle_count[ST_VALIDATE]-state_before[ST_VALIDATE] +
                 state_cycle_count[ST_VALIDATE_AWQ]-state_before[ST_VALIDATE_AWQ] +
                 state_cycle_count[ST_PARAM_REQ0]-state_before[ST_PARAM_REQ0] +
                 state_cycle_count[ST_PARAM_WAIT0]-state_before[ST_PARAM_WAIT0] +
                 state_cycle_count[ST_PARAM_REQ1]-state_before[ST_PARAM_REQ1] +
                 state_cycle_count[ST_PARAM_WAIT1]-state_before[ST_PARAM_WAIT1] +
                 state_cycle_count[ST_PARAM_CHECK]-state_before[ST_PARAM_CHECK],
               state_cycle_count[ST_TILE_SETUP]-state_before[ST_TILE_SETUP],
               state_cycle_count[ST_ACCUM_LOAD]-state_before[ST_ACCUM_LOAD],
               state_cycle_count[ST_A_CACHE_REQ]-state_before[ST_A_CACHE_REQ],
               state_cycle_count[ST_PANEL_PRIME]-state_before[ST_PANEL_PRIME],
               state_cycle_count[ST_PANEL_WAIT]-state_before[ST_PANEL_WAIT],
               state_cycle_count[ST_COMPUTE]-state_before[ST_COMPUTE],
               state_cycle_count[ST_COMPUTE_DRAIN]-state_before[ST_COMPUTE_DRAIN],
               state_cycle_count[ST_OUT_PREP]-state_before[ST_OUT_PREP],
               state_cycle_count[ST_OUT_STORE]-state_before[ST_OUT_STORE],
               state_cycle_count[ST_OUT_WAIT]-state_before[ST_OUT_WAIT],
               state_cycle_count[ST_QUANT_ISSUE]-state_before[ST_QUANT_ISSUE],
               state_cycle_count[ST_QUANT_DRAIN]-state_before[ST_QUANT_DRAIN],
               state_cycle_count[ST_QUANT_STORE]-state_before[ST_QUANT_STORE],
               state_cycle_count[ST_QUANT_WAIT]-state_before[ST_QUANT_WAIT],
               state_cycle_count[ST_BLOCK_CLEAR]-state_before[ST_BLOCK_CLEAR],
               state_cycle_count[ST_DONE]-state_before[ST_DONE],
               compute_window_cycles, active_step_cycles,
               active_pe_slots, available_pe_slots);
      for (integer col = 0; col < 16; col++) begin
        expected = 0;
        for (integer k = 0; k < k_size; k++)
          expected += a_value(NPU_DTYPE_INT8, 0, k) *
                      b_value(NPU_DTYPE_INT8, k, col);
        if (expected > 127)
          expected = 127;
        else if (expected < -128)
          expected = -128;
        if (32'($signed(l1.mem[C_BASE + col])) != expected)
          $fatal(1, "grouped W4A8 requant %s col=%0d got=%0d expected=%0d",
                 label, col, $signed(l1.mem[C_BASE + col]), expected);
      end
      if (!checked_intermediate)
        $fatal(1, "grouped W4A8 %s did not verify intermediate result",
               label);
      if (done_progress != 64'd16)
        $fatal(1, "grouped W4A8 requant progress=%0d", done_progress);
      if (active_step_cycles != (64'(group_count) * 64'd16) ||
          active_pe_slots != (64'(group_count) * 64'd256) ||
          (!panel_gaps &&
           (compute_window_cycles != (64'(group_count) * 64'(16*PHYSICAL_PHASES+1)) ||
            available_pe_slots != (64'(group_count) * 64'((16*PHYSICAL_PHASES+1)*PHYSICAL_PE_COUNT)))) ||
          (panel_gaps && available_pe_slots < active_pe_slots))
        $fatal(1,
               "grouped W4A8 %s PE counters window=%0d step=%0d active=%0d available=%0d",
               label, compute_window_cycles, active_step_cycles,
               active_pe_slots, available_pe_slots);
      $display("DIRECT_ARRAY_W4A8_GROUPED_REQUANT_PASS %s cycles=%0d",
               label, timeout);
      @(negedge clk);
    end
  endtask

  task automatic write_int4(
    input integer address,
    input integer k,
    input logic signed [3:0] value
  );
    begin
      if (address < 0 || address >= MEM_BYTES)
        $fatal(1, "INT4 test write address out of range: %0d", address);
      if ((k & 1) == 0)
        l1.mem[address][3:0] = value[3:0];
      else
        l1.mem[address][7:4] = value[3:0];
    end
  endtask

  function automatic integer read_s32(input integer address);
    logic signed [31:0] value;
    begin
      value = {l1.mem[address + 3], l1.mem[address + 2],
               l1.mem[address + 1], l1.mem[address]};
      read_s32 = value;
    end
  endfunction

  task automatic set_byte(input integer byte_index, input logic [7:0] value);
    begin
      desc[byte_index * 8 +: 8] = value;
    end
  endtask

  task automatic set_word(input integer byte_index, input logic [31:0] value);
    begin
      desc[byte_index * 8 +: 32] = value;
    end
  endtask

  task automatic set_dword(input integer byte_index, input logic [63:0] value);
    begin
      desc[byte_index * 8 +: 64] = value;
    end
  endtask

  task automatic write_mem_word(
    input integer address,
    input logic [31:0] value
  );
    begin
      l1.mem[address] = value[7:0];
      l1.mem[address + 1] = value[15:8];
      l1.mem[address + 2] = value[23:16];
      l1.mem[address + 3] = value[31:24];
    end
  endtask

  task automatic run_w4a8_requant_case(input integer n_size = 16, input bit output_int16=0);
    localparam integer K_SIZE = 16;
    integer address;
    integer timeout;
    integer dot;
    integer activation_sum;
    integer weight_sum;
    integer expected;
    integer input_zero_point;
    integer weight_zero_point;
    integer output_zero_point;
    integer prior_result;
    integer output_min,output_max,actual;
    begin
      output_min=output_int16?-32768:-128;output_max=output_int16?32767:127;
      input_zero_point = -3;
      weight_zero_point = -2;
      output_zero_point = 3;
      prior_result = 5;
      for (integer index = 0; index < MEM_BYTES; index++)
        l1.mem[index] = 8'd0;

      activation_sum = 0;
      for (integer k = 0; k < K_SIZE; k++) begin
        address = A_BASE + (k / 8) * 8 + (k % 8);
        write_value(address, NPU_DTYPE_INT8,
                    16'(a_value(NPU_DTYPE_INT8, 0, k)));
        activation_sum += a_value(NPU_DTYPE_INT8, 0, k);
      end
      for (integer k = 0; k < K_SIZE; k++)
        for (integer col = 0; col < 16; col++) begin
          address = B_BASE + (k / 8) * 64 +
            (k % 8) * 8 + col / 2;
          write_int4(address, col,
                     4'(b_value(NPU_DTYPE_INT8, k, col)));
        end

      /* MQR1: INT8/INT16 output, per-output affine entries, K=16. */
      write_mem_word(PARAM_BASE + 0, 32'h3152_514d);
      write_mem_word(PARAM_BASE + 4, output_int16?32'd7:32'd5);
      write_mem_word(PARAM_BASE + 8, 32'(input_zero_point));
      write_mem_word(PARAM_BASE + 12, 32'(output_zero_point));
      write_mem_word(PARAM_BASE + 16, 32'(output_min));
      write_mem_word(PARAM_BASE + 20, 32'(output_max));
      write_mem_word(PARAM_BASE + 24, 32'(K_SIZE));
      write_mem_word(PARAM_BASE + 28, 32'd16);
      write_mem_word(PARAM_BASE + 32, 32'd64);
      for (integer col = 0; col < 16; col++) begin
        weight_sum = 0;
        for (integer k = 0; k < K_SIZE; k++)
          weight_sum += b_value(NPU_DTYPE_INT8, k, col);
        write_mem_word(PARAM_BASE + 64 + col * 8, 32'h4000_0000);
        l1.mem[PARAM_BASE + 64 + col * 8 + 4] = 8'd30;
        l1.mem[PARAM_BASE + 64 + col * 8 + 5] =
          weight_zero_point[7:0];
        l1.mem[PARAM_BASE + 64 + col * 8 + 6] = weight_sum[7:0];
        l1.mem[PARAM_BASE + 64 + col * 8 + 7] = weight_sum[15:8];
      end

      desc = '0;
      opcode = NPU_MATRIX_DIRECT_GEMM;
      set_byte('h00, 8'h01);
      set_byte('h01, 8'h02);
      desc['h02 * 8 +: 16] = 16'd256;
      set_dword('h08, 64'(A_BASE));
      set_dword('h10, 64'(B_BASE));
      set_dword('h20, 64'(C_BASE));
      set_dword('h30, 64'(PARAM_BASE));
      set_word('h38, {24'd0, NPU_DTYPE_INT32, NPU_DTYPE_INT32,
                      NPU_DTYPE_INT4, NPU_DTYPE_INT8});
      set_word('h40, 32'd1);
      set_word('h44, 32'(n_size));
      set_word('h48, 32'(K_SIZE));
      set_word('h4c, 32'd1);
      set_word('h5c, 32'h0000_03a0);
      set_word('h60, 32'd16);
      set_word('h64, 32'd128);
      set_word('h68, 32'd16);
      set_byte('h90, 8'd12);
      set_byte('h91, 8'd13);
      set_byte('h92, 8'd11);
      #1;
      if (!task_supported || !direct_array_candidate)
        $fatal(1, "W4A8 requant descriptor was not accepted");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 2000) begin
        @(posedge clk);
        timeout++;
      end
      if (!done_valid || done_status != NPU_STATUS_SUCCESS)
        $fatal(1, "W4A8 requant failed status=%0d state=%0d fault=%h",
               done_status, dut.u_controller.state_q, done_fault_addr);
      for (integer col = 0; col < n_size; col++) begin
        dot = 0;
        weight_sum = 0;
        for (integer k = 0; k < K_SIZE; k++) begin
          dot += a_value(NPU_DTYPE_INT8, 0, k) *
                 b_value(NPU_DTYPE_INT8, k, col);
          weight_sum += b_value(NPU_DTYPE_INT8, k, col);
        end
        expected = dot - weight_zero_point * activation_sum
          - input_zero_point * weight_sum
          + K_SIZE * input_zero_point * weight_zero_point
          + output_zero_point;
        if (expected > output_max)
          expected = output_max;
        else if (expected < output_min)
          expected = output_min;
        actual=output_int16 ? 32'($signed({l1.mem[C_BASE+col*2+1],l1.mem[C_BASE+col*2]})) : 32'($signed(l1.mem[C_BASE+col]));
        if(actual!=expected)
          $fatal(1, "W4A8 requant col=%0d got=%0d expected=%0d raw=%0d",
                 col,actual,expected,dot);
      end
      if (done_progress != 64'(n_size))
        $fatal(1, "W4A8 requant progress=%0d", done_progress);
      $display("DIRECT_ARRAY_W4A8_REQUANT_PASS cycles=%0d", timeout);
      @(negedge clk);

      /* A continuation reads the complete old INT32 C tile first, then adds
       * it after this K group's affine scaling.  This is the required path
       * when adjacent AWQ groups use different scale records. */
      for (integer col = 0; col < 16; col++)
        write_mem_word(C_BASE + col * 4, 32'(prior_result));
      set_word('h5c, 32'h0000_03e0);
      #1;
      if (!task_supported || !direct_array_candidate)
        $fatal(1, "W4A8 requant continuation was not accepted");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 2000) begin
        @(posedge clk);
        timeout++;
      end
      if (!done_valid || done_status != NPU_STATUS_SUCCESS)
        $fatal(1, "W4A8 requant continuation failed status=%0d state=%0d fault=%h",
               done_status, dut.u_controller.state_q, done_fault_addr);
      for (integer col = 0; col < n_size; col++) begin
        dot = 0;
        weight_sum = 0;
        for (integer k = 0; k < K_SIZE; k++) begin
          dot += a_value(NPU_DTYPE_INT8, 0, k) *
                 b_value(NPU_DTYPE_INT8, k, col);
          weight_sum += b_value(NPU_DTYPE_INT8, k, col);
        end
        expected = dot - weight_zero_point * activation_sum
          - input_zero_point * weight_sum
          + K_SIZE * input_zero_point * weight_zero_point
          + prior_result + output_zero_point;
        if (expected > output_max)
          expected = output_max;
        else if (expected < output_min)
          expected = output_min;
        actual=output_int16 ? 32'($signed({l1.mem[C_BASE+col*2+1],l1.mem[C_BASE+col*2]})) : 32'($signed(l1.mem[C_BASE+col]));
        if(actual!=expected)
          $fatal(1, "W4A8 requant continuation col=%0d got=%0d expected=%0d",
                 col,actual,expected);
      end
      if (done_progress != 64'(n_size))
        $fatal(1, "W4A8 requant continuation progress=%0d", done_progress);
      $display("DIRECT_ARRAY_W4A8_REQUANT_ACCUM_PASS cycles=%0d", timeout);
      @(negedge clk);

      /* MQR2 removes the repeated MQR1 header.  Its per-lane shift byte
       * carries the selected output dtype and its zero-point byte carries the A marker
       * plus a signed INT4 weight zero point. */
      input_zero_point = 0;
      output_zero_point = 0;
      for (integer col = 0; col < 16; col++) begin
        weight_sum = 0;
        for (integer k = 0; k < K_SIZE; k++)
          weight_sum += b_value(NPU_DTYPE_INT8, k, col);
        write_mem_word(PARAM_BASE + col * 8, 32'h4000_0000);
        l1.mem[PARAM_BASE + col * 8 + 4] = output_int16?8'hde:8'h5e;
        l1.mem[PARAM_BASE + col * 8 + 5] = 8'hae;
        l1.mem[PARAM_BASE + col * 8 + 6] = weight_sum[7:0];
        l1.mem[PARAM_BASE + col * 8 + 7] = weight_sum[15:8];
        l1.mem[C_BASE + col] = 8'd0;
      end
      set_word('h5c, 32'h0000_23a0);
      set_word('ha8, 32'd128);
      #1;
      if (!task_supported || !direct_array_candidate)
        $fatal(1, "W4A8 compact MQR2 descriptor was not accepted");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 2000) begin
        @(posedge clk);
        timeout++;
      end
      if (!done_valid || done_status != NPU_STATUS_SUCCESS)
        $fatal(1, "W4A8 compact MQR2 failed status=%0d state=%0d fault=%h",
               done_status, dut.u_controller.state_q, done_fault_addr);
      for (integer col = 0; col < n_size; col++) begin
        dot = 0;
        for (integer k = 0; k < K_SIZE; k++)
          dot += a_value(NPU_DTYPE_INT8, 0, k) *
                 b_value(NPU_DTYPE_INT8, k, col);
        expected = dot - weight_zero_point * activation_sum;
        if (expected > output_max)
          expected = output_max;
        else if (expected < output_min)
          expected = output_min;
        actual=output_int16 ? 32'($signed({l1.mem[C_BASE+col*2+1],l1.mem[C_BASE+col*2]})) : 32'($signed(l1.mem[C_BASE+col]));
        if(actual!=expected)
          $fatal(1, "W4A8 compact MQR2 col=%0d got=%0d expected=%0d",
                 col,actual,expected);
      end
      if (done_progress != 64'(n_size))
        $fatal(1, "W4A8 compact MQR2 progress=%0d", done_progress);
      $display("DIRECT_ARRAY_W4A8_COMPACT_MQR2_PASS cycles=%0d", timeout);
      @(negedge clk);

      /* MQR3 stores the same symmetric affine parameters in one 32-bit word
       * per lane.  The test multiplier reconstructs exactly to 0x40000000. */
      for (integer col = 0; col < 16; col++) begin
        write_mem_word(PARAM_BASE + col * 4, output_int16?32'hf9e0_0000:32'h79e0_0000);
        l1.mem[C_BASE + col] = 8'd0;
      end
      set_word('h5c, 32'h0000_63a0);
      set_word('ha8, 32'd64);
      #1;
      if (!task_supported || !direct_array_candidate)
        $fatal(1, "W4A8 ultra-compact MQR3 descriptor was not accepted");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 2000) begin
        @(posedge clk);
        timeout++;
      end
      if (!done_valid || done_status != NPU_STATUS_SUCCESS)
        $fatal(1, "W4A8 ultra-compact MQR3 failed status=%0d state=%0d fault=%h",
               done_status, dut.u_controller.state_q, done_fault_addr);
      for (integer col = 0; col < n_size; col++) begin
        dot = 0;
        for (integer k = 0; k < K_SIZE; k++)
          dot += a_value(NPU_DTYPE_INT8, 0, k) *
                 b_value(NPU_DTYPE_INT8, k, col);
        expected = dot - weight_zero_point * activation_sum;
        if (expected > output_max)
          expected = output_max;
        else if (expected < output_min)
          expected = output_min;
        actual=output_int16 ? 32'($signed({l1.mem[C_BASE+col*2+1],l1.mem[C_BASE+col*2]})) : 32'($signed(l1.mem[C_BASE+col]));
        if(actual!=expected)
          $fatal(1, "W4A8 ultra-compact MQR3 col=%0d got=%0d expected=%0d",
                 col,actual,expected);
      end
      if (done_progress != 64'(n_size))
        $fatal(1, "W4A8 ultra-compact MQR3 progress=%0d", done_progress);
      $display("DIRECT_ARRAY_W4A8_ULTRA_COMPACT_MQR3_PASS cycles=%0d", timeout);
      @(negedge clk);
    end
  endtask



  task automatic run_case(
    input logic [1:0] dtype,
    input integer m_size,
    input integer n_size,
    input integer k_size,
    input integer c_seed,
    input bit compact_a,
    input bit compact_c,
    input string label,
    input bit b_int4 = 1'b0,
    input bit q4_block_partials = 1'b0,
    input bit q6_block_partials = 1'b0
  );
    integer address;
    longint signed expected;
    integer timeout;
    integer compute_cycles;
    integer a_tile_stride;
    integer b_tile_stride;
    integer expected_groups;
    integer expected_contexts;
    integer compact_group_bytes;
    integer l1_read_count_before;
    integer b_only_count_before;
    integer required_steps,split,phases,wide_weights_before;bit wide_case;
    begin
      if (b_int4) begin
        a_tile_stride = ((k_size + 7) / 8) * 128;
        b_tile_stride = ((k_size + 7) / 8) * 64;
        expected_groups = (k_size + 7) / 8;
      end else if (dtype == npu_engine_pkg::NPU_DTYPE_INT4) begin
        a_tile_stride = ((k_size + 15) / 16) * 128;
        b_tile_stride = ((k_size + 15) / 16) * 128;
        expected_groups = (k_size + 15) / 16;
      end else if (dtype == npu_engine_pkg::NPU_DTYPE_INT8) begin
        a_tile_stride = ((k_size + 3) / 4) * 128;
        b_tile_stride = ((k_size + 3) / 4) * 64;
        expected_groups = (k_size + 3) / 4;
      end else begin
        a_tile_stride = k_size * 128;
        b_tile_stride = k_size * 32;
        expected_groups = k_size;
      end
      if (b_int4 || dtype == npu_engine_pkg::NPU_DTYPE_INT4)
        compact_group_bytes = m_size * 8;
      else if (dtype == npu_engine_pkg::NPU_DTYPE_INT8)
        compact_group_bytes = ((m_size + 1) / 2) * 8;
      else
        compact_group_bytes = ((m_size + 3) / 4) * 8;
      if (compact_a)
        a_tile_stride = compact_group_bytes;
      if (m_size == 1)
        expected_contexts = (n_size + 15) / 16;
      else if (m_size == 2)
        expected_contexts = (n_size + 7) / 8;
      else
        expected_contexts = ((m_size + 3) / 4) * ((n_size + 3) / 4);
      for (integer index = 0; index < MEM_BYTES; index++)
        l1.mem[index] = 8'd0;
      wide_weights_before=wide_weight_requests;
      l1_read_count_before = l1_read_request_count;
      b_only_count_before = b_only_request_count;
      for (integer row = 0; row < m_size; row++)
        for (integer k = 0; k < k_size; k++) begin
          if (dtype == npu_engine_pkg::NPU_DTYPE_INT4) begin
            address = compact_a
              ? A_BASE + (k / 16) * compact_group_bytes +
                row * 8 + (k % 16) / 2
              : A_BASE + (row / 16) * a_tile_stride +
                (k / 16) * 128 + (row % 16) * 8 + (k % 16) / 2;
            write_int4(address, k, 4'(a_value(dtype, row, k)));
          end else begin
            if (compact_a)
              address = A_BASE +
                (b_int4
                  ? (k / 8) * compact_group_bytes + row * 8 + (k % 8)
                  : dtype == npu_engine_pkg::NPU_DTYPE_INT8
                  ? (k / 4) * compact_group_bytes + row * 4 + (k % 4)
                  : k * compact_group_bytes + row * 2);
            else
              address = A_BASE + (row / 16) * a_tile_stride +
                (b_int4
                  ? (k / 8) * 128 + (row % 16) * 8 + (k % 8)
                  : dtype == npu_engine_pkg::NPU_DTYPE_INT8
                  ? (k / 4) * 128 + (row % 16) * 8 + (k % 4)
                  : k * 128 + (row % 16) * 8);
            write_value(address, dtype, 16'(a_value(dtype, row, k)));
          end
        end
      for (integer k = 0; k < k_size; k++)
        for (integer col = 0; col < n_size; col++) begin
          if (b_int4) begin
            address = B_BASE + (col / 16) * b_tile_stride +
              (k / 8) * 64 + (k % 8) * 8 + (col % 16) / 2;
            write_int4(address, col, 4'(b_value(dtype, k, col)));
          end else if (dtype == npu_engine_pkg::NPU_DTYPE_INT4) begin
            address = B_BASE + (col / 16) * b_tile_stride +
              (k / 16) * 128 + (col % 16) * 8 + (k % 16) / 2;
            write_int4(address, k, 4'(b_value(dtype, k, col)));
          end else if (q6_block_partials) begin
            address = B_BASE + (col / 16) * b_tile_stride +
              (k / 4) * 64 + (k % 4) * 16 + (col % 16);
            /* Q6 occupies the low six bits.  Set both padding bits so an
             * accidental INT8 interpretation produces a different value. */
            l1.mem[address] = 8'hc0 | 8'(q6_b_value(k, col));
          end else begin
            address = B_BASE + (col / 16) * b_tile_stride +
              (dtype == npu_engine_pkg::NPU_DTYPE_INT8
                ? (k / 4) * 64 + (k % 4) * 16 + (col % 16)
                : k * 32 + (col % 16) * 2);
            write_value(address, dtype, 16'(b_value(dtype, k, col)));
          end
        end
      if (dtype == npu_engine_pkg::NPU_DTYPE_INT4 && k_size[0] &&
          !compact_a) begin
        for (integer row = 0; row < m_size; row++) begin
          address = A_BASE + (row / 16) * a_tile_stride +
            ((k_size - 1) / 16) * 128 + (row % 16) * 8 +
            ((k_size - 1) % 16) / 2;
          if (l1.mem[address][7:4] != 4'd0)
            $fatal(1, "%s A odd-tail padding is nonzero", label);
        end
        for (integer col = 0; col < n_size; col++) begin
          address = B_BASE + (col / 16) * b_tile_stride +
            ((k_size - 1) / 16) * 128 + (col % 16) * 8 +
            ((k_size - 1) % 16) / 2;
          if (l1.mem[address][7:4] != 4'd0)
            $fatal(1, "%s B odd-tail padding is nonzero", label);
        end
      end
      if (c_seed != 0) begin
        for (integer row = 0; row < m_size; row++) begin
          for (integer col = 0; col < n_size; col++) begin
            address = compact_c
              ? C_BASE + col * 4
              : C_BASE +
                ((row / 16) * (n_size / 16) + (col / 16)) * 1024 +
                ((col % 16) / 2) * 16 * 8 + (row % 16) * 8 +
                ((col % 2) * 4);
            l1.mem[address] = c_seed[7:0];
            l1.mem[address + 1] = c_seed[15:8];
            l1.mem[address + 2] = c_seed[23:16];
            l1.mem[address + 3] = c_seed[31:24];
          end
        end
      end
      if (q4_block_partials || q6_block_partials) begin
        for (integer index = 0; index <
             ((k_size + (q6_block_partials ? 15 : 31)) /
              (q6_block_partials ? 16 : 32)) * 64; index++)
          l1.mem[C_BASE + index] = 8'ha5;
      end

      desc = '0;
      opcode = npu_engine_pkg::NPU_MATRIX_DIRECT_GEMM;
      set_byte('h00, 8'h01);
      set_byte('h01, 8'h02);
      desc['h02 * 8 +: 16] = 16'd256;
      set_dword('h08, 64'(A_BASE));
      set_dword('h10, 64'(B_BASE));
      set_dword('h20, 64'(C_BASE));
      set_word('h38, {24'd0, npu_engine_pkg::NPU_DTYPE_INT32,
                      npu_engine_pkg::NPU_DTYPE_INT32,
                      b_int4 ? npu_engine_pkg::NPU_DTYPE_INT4 : dtype,
                      dtype});
      set_word('h40, m_size);
      set_word('h44, n_size);
      set_word('h48, k_size);
      set_word('h4c, 32'd1);
      set_word(
        'h5c,
        (c_seed == 0 ? 32'h0000_0080 : 32'h0000_00c0) |
        (compact_a ? 32'h0000_0100 : 32'd0) |
        (compact_c ? 32'h0000_0200 : 32'd0) |
        (q4_block_partials ? 32'h0000_0400 : 32'd0) |
        (q6_block_partials ? 32'h0000_0800 : 32'd0)
      );
      set_word('h60, a_tile_stride);
      set_word('h64, b_tile_stride);
      set_word(
        'h68,
        q6_block_partials ? ((k_size + 15) / 16) * 64 :
        q4_block_partials ? ((k_size + 31) / 32) * 64 :
                            (compact_c ? 32'd64 : 32'd1024)
      );
      if (b_int4) begin
        set_byte('h90, 8'd12);
        set_byte('h91, 8'd13);
      end else if (dtype == npu_engine_pkg::NPU_DTYPE_INT16) begin
        set_byte('h90, 8'd9);
        set_byte('h91, 8'd10);
      end else begin
        set_byte('h90, 8'd7);
        set_byte('h91, 8'd8);
      end
      set_byte('h92, 8'd11);
      if($test$plusargs("native_contract"))begin
        desc['h38*8+12]=1'b1;
        set_word('h60,expected_groups*(compact_a ? compact_group_bytes : 128));
      end
      #1;
      if (!task_supported || !direct_array_candidate)
        $fatal(1, "%s descriptor was not accepted", label);
      wide_case=PHYSICAL_PE_COUNT==128 && dut.fast_candidate;
      if(PHYSICAL_PE_COUNT==128 && !q4_block_partials && !q6_block_partials &&
          dtype!=npu_engine_pkg::NPU_DTYPE_INT4 && !wide_case)
        $fatal(1,"%s canonical shape did not use unified wide tile",label);
      split=m_size<=1 ? 8 : m_size<=2 ? 4 : m_size<=4 ? 2 : 1;
      required_steps=wide_case ? ((expected_groups+split-1)/split)*(m_size>8 ? 2 : 1) : expected_groups*expected_contexts;
      phases=PHYSICAL_PE_COUNT>=16 ? 1 : 16/PHYSICAL_PE_COUNT;
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      compute_cycles = 0;
      while (!done_valid && timeout < 200000) begin
        @(posedge clk);
        timeout++;
        if (matrix_array_issue)
          compute_cycles++;
      end
      if (!done_valid)
        $fatal(1,
               "%s timeout state=%0d group=%0d/%0d context=%0d a_group=%0d b_group=%0d accum_req=%0d accum_rsp=%0d output_pair=%0d output_rsp=%0d l1_vr=%b%b panel_vr=%b%b compute_vr=%b%b pipe=%b accum_active=%b array_ab_vr=%b%b/%b%b",
               label, dut.u_controller.state_q,
               dut.u_controller.compute_group_q,
               dut.u_controller.request_group_q,
               dut.u_controller.spatial_context_q,
               dut.u_controller.spatial_a_group_q,
               dut.u_controller.spatial_b_group_q,
               dut.u_controller.accum_request_count_q,
               dut.u_controller.accum_response_count_q,
               dut.u_controller.output_pair_q,
               dut.u_controller.output_response_count_q,
               l1_req_valid, l1_req_ready,
               panel_req_valid, panel_req_ready,
               dut.compute_step, dut.compute_step_ready,
               dut.compute_pipeline_pending,
               dut.u_datapath.accum_load_active_q,
               dut.u_datapath.array_a_valid, dut.u_datapath.array_a_ready,
               dut.u_datapath.array_b_valid, dut.u_datapath.array_b_ready);
      if(inject_fault!=0)begin
        if(done_status!=memory_status_to_task(3'd1) || done_progress!=0 ||
            done_fault_addr!=(inject_fault<=2 ? 48'(injected_addr) : 48'(C_BASE)))
          $fatal(1,"%s wrong fault status=%0d address=%h",label,done_status,done_fault_addr);
        if(wide_count_q!=0)$fatal(1,"%s failed to drain wide responses",label);
        $display("UNIFIED_TILE_FAULT_PASS %s status=%0d cycles=%0d",label,done_status,timeout);
        @(negedge clk);
        return;
      end
      if (done_status != npu_engine_pkg::NPU_STATUS_SUCCESS)
        $fatal(1, "%s status=%0d fault=%h", label, done_status,
               done_fault_addr);
      if (done_progress != (q6_block_partials
          ? ((64'(k_size) + 15) / 16) * n_size
          : (q4_block_partials
              ? ((64'(k_size) + 31) / 32) * n_size : m_size * n_size)))
        $fatal(1, "%s progress=%0d", label, done_progress);
      if (compute_cycles != required_steps)
        $fatal(1, "%s logical array steps=%0d expected=%0d",
               label, compute_cycles, required_steps);
      if (active_step_cycles != required_steps)
        $fatal(1, "%s accepted logical steps=%0d expected=%0d",
               label, active_step_cycles,
               required_steps);
      if (!wide_case && !panel_gaps &&
          (compute_window_cycles <
             expected_groups * expected_contexts * phases ||
           compute_window_cycles >
             expected_groups * expected_contexts * (phases+1) + 1))
        $fatal(1, "%s configured-PE compute window=%0d outside [%0d,%0d]",
               label, compute_window_cycles,
               expected_groups * expected_contexts * phases,
               expected_groups * expected_contexts * (phases+1) + 1);
      if (active_pe_slots !=
          expected_groups * m_size * n_size)
        $fatal(1, "%s active PE slots=%0d expected=%0d", label,
               active_pe_slots,
               expected_groups * m_size * n_size);
      if (available_pe_slots != compute_window_cycles * PHYSICAL_PE_COUNT)
        $fatal(1, "%s available PE slots=%0d window-derived=%0d", label,
               available_pe_slots, compute_window_cycles * PHYSICAL_PE_COUNT);
      if (!wide_case && (dtype == npu_engine_pkg::NPU_DTYPE_INT4 || b_int4 ||
           q6_block_partials) &&
          m_size == 1) begin
        if (l1_read_request_count - l1_read_count_before !=
            expected_groups + ((compact_c && c_seed != 0) ? 8 : 0))
          $fatal(1, "%s L1 read count=%0d expected=%0d", label,
                 l1_read_request_count - l1_read_count_before,
                 expected_groups + ((compact_c && c_seed != 0) ? 8 : 0));
        if (b_only_request_count - b_only_count_before != expected_groups)
          $fatal(1, "%s B-only panel count=%0d expected=%0d", label,
                 b_only_request_count - b_only_count_before,
                 expected_groups);
      end
      if (q4_block_partials || q6_block_partials) begin
        for (integer block = 0; block <
             (k_size + (q6_block_partials ? 15 : 31)) /
             (q6_block_partials ? 16 : 32); block++) begin
          for (integer col = 0; col < n_size; col++) begin
            expected = 64'd0;
            for (integer k = block * (q6_block_partials ? 16 : 32);
                 k < k_size &&
                 k < (block + 1) * (q6_block_partials ? 16 : 32); k++)
              expected += a_value(dtype, 0, k) *
                (q6_block_partials
                  ? 64'(q6_b_value(k, col))
                  : 64'(b_value(dtype, k, col)));
            address = C_BASE + block * 64 + col * 4;
            if (read_s32(address) != $signed(expected[31:0]))
              $fatal(1, "%s block=%0d col=%0d got=%0d expected=%0d",
                     label, block, col, read_s32(address), expected);
          end
          for (integer col = n_size; col < 16; col++) begin
            address = C_BASE + block * 64 + col * 4;
            if (read_s32(address) != 0)
              $fatal(1, "%s block=%0d tail col=%0d was not zero",
                     label, block, col);
          end
        end
      end else begin
        for (integer row = 0; row < m_size; row++)
          for (integer col = 0; col < n_size; col++) begin
            expected = 64'(c_seed);
            for (integer k = 0; k < k_size; k++)
              expected += a_value(dtype, row, k) * b_value(dtype, k, col);
            if (expected > 64'sd2147483647)
              expected = 64'sd2147483647;
            else if (expected < -64'sd2147483648)
              expected = -64'sd2147483648;
            address = compact_c
              ? C_BASE + col * 4
              : C_BASE +
                ((row / 16) * (n_size / 16) + (col / 16)) * 1024 +
                ((col % 16) / 2) * 16 * 8 + (row % 16) * 8 +
                ((col % 2) * 4);
            if (read_s32(address) != $signed(expected[31:0]))
              $fatal(1, "%s row=%0d col=%0d got=%0d expected=%0d",
                     label, row, col, read_s32(address), expected);
          end
      end
      if(wide_case)begin
        if(wide_weight_requests-wide_weights_before!=expected_groups*(dtype==NPU_DTYPE_INT16 ? 1 : 2))
          $fatal(1,"%s re-read weights across row blocks",label);
        if(wide_case_count===32'bx)wide_case_count=0;
        wide_case_count++;
        if(n_size==16 && (m_size==1 || m_size==2 || m_size==4 || m_size==8 || m_size==16) &&
            expected_groups>=split && case_max_pe!=128)
          $fatal(1,"%s did not activate all128 physical PEs",label);
        $display("UNIFIED_TILE_PASS shape=%0dx%0dx%0d dtype=%0d w4=%0d steps=%0d max_pe=%0d",m_size,k_size,n_size,dtype,b_int4,compute_cycles,case_max_pe);
      end
      // GROUP_REQUANT receives the original low INT32 partial, while the normal
      // output saturates. Verify both contracts independently, including
      // overflow; a compressed result tile must not saturate this raw port.
      if (!q4_block_partials && !q6_block_partials) begin
        for (integer col = 0; col < n_size; col++) begin
          expected = 64'(c_seed);
          for (integer k = 0; k < k_size; k++)
            expected += a_value(dtype, 0, k) * b_value(dtype, k, col);
          if (dut.direct_result_o[col*32 +: 32] != expected[31:0])
            $fatal(1, "%s raw partial col=%0d got=%h expected=%h",
              label, col, dut.direct_result_o[col*32 +: 32], expected[31:0]);
        end
      end
      // One accepted logical step occupies four physical phases. Slot
      // counters include every enabled physical PE in those phases; dividing
      // the logical-step count by cycles understates occupancy by up to 4x.
      // These two ratios also include spatial underfill, unlike pe_space's
      // independent shape/padding ratio. Whole-task occupancy includes load,
      // drain and output waits and must remain separate from window occupancy.
      $display("DIRECT_ARRAY_PASS %s M=%0d N=%0d K=%0d cycles=%0d logical_steps=%0d physical_window=%0d active_slots=%0d available_slots=%0d pe_time_x1000=%0d pe_steady_x1000=%0d pe_space_x1000=%0d",
               label, m_size, n_size, k_size, timeout, compute_cycles,
               compute_window_cycles, active_pe_slots, available_pe_slots,
               (active_pe_slots * 1000) / (64'(timeout) * PHYSICAL_PE_COUNT),
               (active_pe_slots * 1000) / available_pe_slots,
               (m_size * n_size * 1000) /
                 (expected_contexts * 16));
      @(negedge clk);
    end
  endtask



  task automatic submit_array_uop;
    integer timeout;
    integer accept_cycle;
    begin
      timeout = 0;
      @(negedge clk);
      array_uop_valid = 1'b1;
      while (!array_uop_ready && timeout < 20) begin
        @(posedge clk);
        timeout++;
      end
      if (!array_uop_ready)
        $fatal(1, "array micro-op request timeout");
      @(posedge clk);
      #1;
      accept_cycle = cycle_count;
      @(negedge clk);
      array_uop_valid = 1'b0;
      timeout = 0;
      while (!array_uop_rsp_valid && timeout < 20) begin
        @(negedge clk);
        timeout++;
      end
      if (!array_uop_rsp_valid)
        $fatal(1, "array micro-op response timeout");
      if (cycle_count - accept_cycle < (PHYSICAL_PE_COUNT >= 16 ? 5 : 7) ||
          cycle_count - accept_cycle > 8)
        $fatal(
          1,
          "array micro-op latency=%0d outside configured 5/7..8 cycles",
          cycle_count - accept_cycle
        );
    end
  endtask

  task automatic run_array_uop_mask_case;
    logic signed [47:0] row0_col1;
    logic signed [47:0] row2_col1;
    begin
      array_uop_mode = 2'd0;
      array_uop_start = 1'b1;
      array_uop_last = 1'b1;
      array_uop_dtype = NPU_DTYPE_INT8;
      array_uop_row_mask = 16'h0005;
      array_uop_col_mask = 16'h0002;
      array_uop_row_operands = '0;
      array_uop_col_operands = '0;
      array_uop_result_pair = 3'd0;
      array_uop_row_operands[0*32 +: 32] = {
        8'(-4), 8'(3), 8'(-2), 8'(1)
      };
      array_uop_row_operands[2*32 +: 32] = {
        8'(3), 8'(-1), 8'(1), 8'(2)
      };
      array_uop_col_operands[1*32 +: 32] = {
        8'(-1), 8'(2), 8'(4), 8'(-3)
      };
      submit_array_uop();
      row0_col1 = $signed(array_uop_rsp_high[0*48 +: 48]);
      row2_col1 = $signed(array_uop_rsp_high[2*48 +: 48]);
      if (row0_col1 != -48'sd1 || row2_col1 != -48'sd7)
        $fatal(
          1,
          "masked array micro-op mismatch row0=%0d row2=%0d",
          row0_col1, row2_col1
        );
      if (array_uop_rsp_low != '0 ||
          array_uop_rsp_high[1*48 +: 48] != 48'd0)
        $fatal(1, "masked array micro-op updated an inactive PE");
      $display("ARRAY_UOP_MASK_PASS");
      @(negedge clk);
    end
  endtask

  task automatic run_array_uop_int16_case;
    logic signed [47:0] product;
    begin
      array_uop_mode = 2'd0;
      array_uop_start = 1'b1;
      array_uop_last = 1'b1;
      array_uop_dtype = NPU_DTYPE_INT16;
      array_uop_row_mask = 16'h0001;
      array_uop_col_mask = 16'h0001;
      array_uop_row_operands = '0;
      array_uop_col_operands = '0;
      array_uop_row_operands[15:0] = 16'sd30000;
      array_uop_col_operands[15:0] = -16'sd2;
      array_uop_result_pair = 3'd0;
      submit_array_uop();
      product = $signed(array_uop_rsp_low[47:0]);
      if (product != -48'sd60000)
        $fatal(1, "INT16 array micro-op product=%0d", product);
      $display("ARRAY_UOP_INT16_PASS");
      @(negedge clk);
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    opcode = npu_engine_pkg::NPU_MATRIX_DIRECT_GEMM;
    command_id = 12'd0;
    desc = '0;
    array_uop_valid = 1'b0;
    array_uop_mode = 2'd0;
    array_uop_start = 1'b0;
    array_uop_last = 1'b0;
    array_uop_dtype = NPU_DTYPE_INT8;
    array_uop_row_mask = 16'd0;
    array_uop_col_mask = 16'd0;
    array_uop_row_operands = '0;
    array_uop_col_operands = '0;
    array_uop_result_pair = 3'd0;
    cycle_count = 0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    // GQA 批量 QK 的真实宽阵列服务测量；每个形状仍逐元素校验。
    if ($test$plusargs("only_attention_batch")) begin
      run_case(NPU_DTYPE_INT16,1,16,64,0,1,1,"attention_m1");
      run_case(NPU_DTYPE_INT16,2,16,64,0,1,0,"attention_m2");
      run_case(NPU_DTYPE_INT16,4,16,64,0,1,0,"attention_m4");
      run_case(NPU_DTYPE_INT16,7,16,64,0,1,0,"attention_m7");
      $display("ATTENTION_BATCH_ALL_PASS");$finish;
    end
    if($test$plusargs("only_int16_requant")) begin
      run_w4a8_requant_case(16,1);run_w4a8_requant_case(7,1);run_w4a8_requant_case(1,1);
      $display("MATRIX_INT16_REQUANT_PASS affine per_column prior_after_scale tail");$finish;
    end
    if ($test$plusargs("only_grouped_profile")) begin
      run_w4a8_grouped_requant_case(256, "grouped_k256");
      run_w4a8_grouped_requant_case(896, "qwen_k896");
      run_w4a8_grouped_requant_case(1024, "qwen_k1024");
      run_w4a8_grouped_requant_case(1280, "qwen_k1280");
      run_w4a8_grouped_requant_case(4864, "qwen_down_proj_k4864");
      $finish;
    end

    if ($test$plusargs("only_int8_m1_k1")) begin
      run_case(npu_engine_pkg::NPU_DTYPE_INT8, 1, 16, 1, 37, 1'b1, 1'b1,
               "int8_decode_m1_k1_compact_c_accumulate");
      $display("TB_NPU_MATRIX_DIRECT_ARRAY_ENGINE_PASS");
      $finish;
    end

    if ($test$plusargs("only_w4a8_base")) begin
      run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 16, 0, 1'b1, 1'b0,
               "w4a8_m16_n16_k16", 1'b1);
      $display("TB_NPU_MATRIX_W4A8_BASE_PASS");
      $finish;
    end

    @(negedge clk);
    array_uop_valid = 1'b1;
    array_uop_mode = 2'd1;
    array_uop_row_mask = 16'h0001;
    array_uop_col_mask = 16'h0001;
    #1;
    if (array_uop_ready)
      $fatal(1, "reserved array micro-op mode was accepted");
    array_uop_valid = 1'b0;
    array_uop_mode = 2'd0;

    run_array_uop_mask_case();
    run_array_uop_int16_case();
    run_w4a8_requant_case();
    run_w4a8_requant_case(1);
    run_w4a8_requant_case(7);
    run_w4a8_requant_case(8);
    run_w4a8_requant_case(9);
    run_w4a8_requant_case(15);
    run_w4a8_grouped_requant_case(256, "grouped_k256");
    run_w4a8_grouped_requant_case(896, "qwen_k896");
    run_w4a8_grouped_requant_case(1024, "qwen_k1024");
    run_w4a8_grouped_requant_case(1280, "qwen_k1280");
    run_w4a8_grouped_requant_case(4864, "qwen_down_proj_k4864");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 1, 16, 128, 0, 1'b1, 1'b1, "w4-full-1x16", 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 2, 16, 128, 0, 1'b1, 1'b0, "w4-full-2x16", 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 4, 16, 128, 0, 1'b1, 1'b0, "w4-full-4x16", 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 8, 16, 128, 0, 1'b1, 1'b0, "w4-full-8x16", 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 128, 0, 1'b1, 1'b0, "w4-full-16x16", 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 3, 7, 129, 0, 1'b1, 1'b0, "w4-irregular-tail", 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 9, 16, 65, 0, 1'b1, 1'b0, "w4-two-row-blocks", 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 7, 11, 9, 0, 1'b1, 1'b0,
             "int8_general_compact_a");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 4, 13, 17, 0, 1'b1, 1'b0,
             "w4a8_general_compact_a", 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 1, 16, 1024, 0, 1'b1, 1'b1,
             "w4a8_decode_m1_cached_a", 1'b1);
    /* This is the smallest normal-INT8 decode tile that reloads compact C.
     * LFM T17 uses this exact M=1/N=16/K=1 continuation form. */
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 1, 16, 1, 37, 1'b1, 1'b1,
             "int8_decode_m1_k1_compact_c_accumulate");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 1, 13, 65, 0, 1'b1, 1'b1,
             "w4a8_native_q4_block_partials", 1'b1, 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 1, 16, 2048, 0, 1'b1, 1'b1,
             "q6_native_w6a8_block_partials", 1'b0, 1'b0, 1'b1);
    run_case(npu_engine_pkg::NPU_DTYPE_INT16, 5, 9, 3, 0, 1'b1, 1'b0,
             "int16_general_compact_a");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 2, 16, 33, 0, 1'b0, 1'b0,
             "int8_m2_2x8");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 2, 16, 9, 12345, 1'b0, 1'b0,
             "int8_m2_accumulate");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 5, 0, 1'b0, 1'b0,
             "int8_single_tile_tail_k");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 5, 37, 1'b0, 1'b0,
             "int8_accumulate_c");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 5,
             32'sh7fff_ffff, 1'b0, 1'b0, "int8_positive_seed_saturation");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 5,
             32'sh8000_0000, 1'b0, 1'b0, "int8_negative_seed_saturation");
    run_case(npu_engine_pkg::NPU_DTYPE_INT16, 16, 16, 3,
             32'sh7fff_ffff, 1'b0, 1'b0, "int16_positive_seed_saturation");
    run_case(npu_engine_pkg::NPU_DTYPE_INT16, 16, 16, 3,
             32'sh8000_0000, 1'b0, 1'b0, "int16_negative_seed_saturation");
    if (!$test$plusargs("skip_max_k"))
      run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 1024, 0, 1'b0, 1'b0,
               "int8_single_tile_k1024");
    run_case(npu_engine_pkg::NPU_DTYPE_INT16, 16, 16, 3, 0, 1'b0, 1'b0,
             "int16_single_tile");
    run_case(npu_engine_pkg::NPU_DTYPE_INT16, 16, 16, 5, 0, 1'b0, 1'b0,
             "int16_second_tile_sequence");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 8, 0, 1'b0, 1'b0,
             "int8_second_tile_sequence");
    if(PHYSICAL_PE_COUNT==128)begin
      inject_fault=1;
      run_case(NPU_DTYPE_INT8,4,16,128,0,1,0,"wide_A_fault",1);
      inject_fault=2;
      run_case(NPU_DTYPE_INT8,4,16,128,0,1,0,"wide_B_fault",1);
      inject_fault=3;
      run_case(NPU_DTYPE_INT8,4,16,128,0,1,0,"wide_output_fault",1);
      inject_fault=4;
      run_case(NPU_DTYPE_INT8,4,16,128,37,1,0,"wide_C_seed_fault",1);
      inject_fault=0;
      run_case(NPU_DTYPE_INT8,4,16,128,37,1,0,"wide_fault_recovery",1);
    end
    if (panel_gaps && panel_req_backpressure_cycles == 0)
      $fatal(1, "panel_gaps did not exercise request backpressure");
    if (panel_gaps)
      $display("DIRECT_ARRAY_BACKPRESSURE_PASS cycles=%0d",
               panel_req_backpressure_cycles);
    $display("TB_NPU_MATRIX_DIRECT_ARRAY_ENGINE_PASS");
    $finish;
  end

  always_ff @(posedge clk or negedge reset_n)
    if (!reset_n)
      cycle_count <= 0;
    else
      cycle_count <= cycle_count + 1;
endmodule
