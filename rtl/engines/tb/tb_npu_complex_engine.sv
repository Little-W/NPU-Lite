module tb_npu_complex_engine #(parameter bit FP16_FMA_ENABLED=1'b1, parameter int ONLINE_LANES=4,
  parameter bit NATIVE_FMA_FAST_PATH=1'b0);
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
  logic l1_write_req_valid, l1_write_req_ready;
  logic [20:0] l1_write_req_addr;
  logic [63:0] l1_write_req_wdata;
  logic [7:0] l1_write_req_wstrb;
  logic l1_write_rsp_valid, l1_write_rsp_ready;
  logic [2:0] l1_write_rsp_status;
  logic signed [7:0] expected_byte;
  integer round_index;
  integer hold_index;
  integer qact256_cycles;
  integer qact_lut_build_cycles;
  integer qact_lut_hit_cycles;
  integer qact_lut_static_cycles;
  integer rms_a8_8_cycles;
  integer rms_a8_896_cycles;
  integer qadd128_cycles;
  integer qadd256_cycles;
  integer qadd_int16_128_cycles;
  integer qadd_int16_256_cycles;
  integer qmul128_cycles;
  integer qmul256_cycles;
  integer qmul_int16_256_cycles;
  integer requant128_cycles;
  integer requant256_cycles;
  integer requant_int8_int8_256_cycles;
  integer requant_int32_int16_256_cycles;
  integer requant_int16_int8_256_cycles;
  integer requant_int16_int16_256_cycles;
  integer requant_int16_int16_inplace_256_cycles;
  integer requant_int8_int16_256_cycles;
  integer argmax256_cycles;
  integer argmax_tiled40_cycles;
  integer argmax_tiled256_cycles;
  integer dynamic_ready_publish_count;
  logic [39:0] rne_product, rne_quotient, rne_remainder, rne_halfway;
  logic [7:0] rne_shift, rne_expected, rne_actual;
  logic rne_negative;
  integer rne_test_index;
  wire [7:0] test_quotient, test_rounded, test_code;
  wire test_overflow,test_guard,test_sticky;
  npu_unsigned_round_shift #(.WIDTH(40),.KEPT_BITS(8)) u_test_round_shift(
    .magnitude_i(rne_product),.shift_i(rne_shift),.quotient_o(test_quotient),
    .upper_nonzero_o(test_overflow),.guard_o(test_guard),.sticky_o(test_sticky));
  assign test_rounded=test_quotient+{7'd0,test_guard&&(test_sticky||test_quotient[0])};
  assign test_code=rne_negative?
    ((test_overflow||test_quotient>=128||test_rounded>=128)?8'h80:(~test_rounded)+8'd1):
    ((test_overflow||test_quotient>=127||test_rounded>=127)?8'h7f:test_rounded);

  logic dynamic_monitor_enable;
  npu_rtl_pkg::npu_numeric_event_t numeric_event;
  logic [2:0] numeric_clear=0,numeric_status;
  logic [2:0][31:0] numeric_count;
  logic [2:0][15:0] numeric_first;
  npu_numeric_monitor u_numeric_monitor (
    .clk_i(clk),.reset_n,.event_i(numeric_event),.secondary_event_i('0),
    .clear_i(numeric_clear),.status_o(numeric_status),.count_o(numeric_count),
    .first_command_o(numeric_first)
  );

  logic wide_req_valid,wide_req_ready,wide_rsp_valid,wide_rsp_ready;
  logic [20:0] wide_req_addr;
  logic [127:0] wide_rsp_data,wide_snapshot;
  logic [2:0] wide_rsp_status;
  logic wide_fifo_valid,wide_fifo_ready;
  logic [194:0] wide_head;
  longint unsigned wide_clock_q;
  integer wide_accepts,wide_returns;
  wire wide_allow=!$test$plusargs("stall") || wide_clock_q%7!=2;
  wire wide_response_allow=!$test$plusargs("stall") || wide_clock_q%11>=3;
  assign wide_req_ready=wide_fifo_ready && wide_allow;
  assign wide_rsp_valid=wide_fifo_valid && wide_clock_q>=wide_head[194:131] && wide_response_allow;
  assign {wide_rsp_status,wide_rsp_data}=wide_head[130:0];
  always_comb begin
    wide_snapshot=0;
    for(integer b=0;b<16;b++)
      if(wide_req_valid && wide_req_addr+b<2097152)wide_snapshot[b*8+:8]=l1.mem[wide_req_addr+b];
  end
  npu_sync_fifo #(.WIDTH(195),.DEPTH(16),.CUT_READY(1),.REGISTER_STORAGE(1)) wide_responses(
    .clk_i(clk),.reset_n,.clear_i(1'b0),
    .s_valid_i(wide_req_valid && wide_allow),.s_ready_o(wide_fifo_ready),
    .s_data_i({wide_clock_q+64'd4,3'd0,wide_snapshot}),
    .m_valid_o(wide_fifo_valid),.m_ready_i(wide_rsp_valid && wide_rsp_ready),.m_data_o(wide_head),.empty_after_o());
  always_ff @(posedge clk or negedge reset_n)
    if(!reset_n)begin wide_clock_q<=0;wide_accepts<=0;wide_returns<=0;end
    else begin
      wide_clock_q<=wide_clock_q+1'b1;
      if(wide_req_valid && wide_req_ready)wide_accepts<=wide_accepts+1;
      if(wide_rsp_valid && wide_rsp_ready)wide_returns<=wide_returns+1;
    end

  always_ff @(posedge clk)if(reset_n && done_valid)assert(wide_accepts==wide_returns && !wide_fifo_valid)
    else $fatal(1,"Complex completed with pending PV wide reads");

  wire unused_complex_write_intent;
  wire [20:0] unused_complex_write_intent_addr;
  // Exercise the Qwen stream-only cache allocation: K=896 still fits in the
  // 256-beat source/gamma windows (1024 INT16 elements).
  npu_complex_engine #(.ONLINE_LANES(ONLINE_LANES),.NATIVE_FMA_FAST_PATH(NATIVE_FMA_FAST_PATH),
    .RMS_A8_CACHE_DEPTH(256),.ENABLE_FP16_MIXED_PIPELINE(FP16_FMA_ENABLED)) dut (
    .pv_read_valid_o(wide_req_valid),.pv_read_ready_i(wide_req_ready),.pv_read_addr_o(wide_req_addr),
    .pv_read_rsp_valid_i(wide_rsp_valid),.pv_read_rsp_ready_o(wide_rsp_ready),
    .pv_read_rsp_data_i(wide_rsp_data),.pv_read_rsp_status_i(wide_rsp_status),
    .numeric_event_o(numeric_event),
    .write_intent_o(unused_complex_write_intent),
    .write_intent_addr_o(unused_complex_write_intent_addr),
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
    .stall_mode_i($test$plusargs("stall")), .clk_i(clk), .reset_n(reset_n),
    .read_req_valid_i(l1_req_valid), .read_req_ready_o(l1_req_ready),
    .read_req_addr_i(l1_req_addr), .read_req_write_i(l1_req_write),
    .read_req_data_i(l1_req_wdata), .read_req_strb_i(l1_req_wstrb),
    .read_rsp_valid_o(l1_rsp_valid),
    .read_rsp_ready_i(l1_rsp_ready), .read_rsp_data_o(l1_rsp_rdata),
    .read_rsp_status_o(l1_rsp_status),
    .write_req_valid_i(l1_write_req_valid), .write_req_ready_o(l1_write_req_ready),
    .write_req_addr_i(l1_write_req_addr), .write_req_data_i(l1_write_req_wdata),
    .write_req_strb_i(l1_write_req_wstrb), .write_rsp_valid_o(l1_write_rsp_valid),
    .write_rsp_ready_i(l1_write_rsp_ready), .write_rsp_status_o(l1_write_rsp_status)
  );

  // Integer ABI golden values from integer_requant.reference_qrequant.
  // Covers INT32 limits, negative ties, and every supported right shift.
  localparam logic [31:0] Q31_INPUT [0:7] = '{32'h80000000, 32'h7fffffff, 32'hfffeffff, 32'h00010001, 32'hfffffffd, 32'hffffffff, 32'h00000001, 32'h00000003};
  localparam logic [15:0] Q31_EXPECTED [0:255] = '{
    16'h8000, 16'h7fff, 16'h8000, 16'h7fff, 16'hfff7, 16'hfff8, 16'hfffa, 16'hfffb,
    16'h8000, 16'h7fff, 16'h9ff8, 16'h5ffa, 16'hfff8, 16'hfff8, 16'hfffa, 16'hfffa,
    16'h8000, 16'h7fff, 16'hcff9, 16'h2ff9, 16'hfff8, 16'hfff9, 16'hfff9, 16'hfffa,
    16'h8000, 16'h7fff, 16'he7f9, 16'h17f9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hf3f9, 16'h0bf9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hf9f9, 16'h05f9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hfcf9, 16'h02f9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hfe79, 16'h0179, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hff39, 16'h00b9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hff99, 16'h0059, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hffc9, 16'h0029, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hffe1, 16'h0011, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hffed, 16'h0005, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hfff3, 16'hffff, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hfff6, 16'hfffc, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h8000, 16'h7fff, 16'hfff7, 16'hfffb, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'h9ff9, 16'h5ff9, 16'hfff8, 16'hfffa, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hcff9, 16'h2ff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'he7f9, 16'h17f9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hf3f9, 16'h0bf9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hf9f9, 16'h05f9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hfcf9, 16'h02f9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hfe79, 16'h0179, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hff39, 16'h00b9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hff99, 16'h0059, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hffc9, 16'h0029, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hffe1, 16'h0011, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hffed, 16'h0005, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hfff3, 16'hffff, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hfff6, 16'hfffc, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hfff7, 16'hfffa, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9,
    16'hfff8, 16'hfffa, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9, 16'hfff9
  };

  always #5 clk = ~clk;

  // Packed streams connect directly to the 64-bit L1 port.  The production
  // L1 rejects unaligned beats, so keep the unit-level memory model from
  // hiding alignment defects in mixed-width requantization.
  always @(posedge clk) begin
    if (dut.task_router_rsp.stream_quant_q && l1_req_valid && l1_req_ready &&
        l1_req_addr[2:0] != 3'd0)
      $fatal(1, "packed quant stream issued unaligned L1 beat %05x",
             l1_req_addr);
  end

  task automatic put8(input integer offset, input logic [7:0] value);
    desc[offset * 8 +: 8] = value;
  endtask

  task automatic put16(input integer offset, input logic [15:0] value);
    desc[offset * 8 +: 16] = value;
  endtask

  task automatic put32(input integer offset, input logic [31:0] value);
    desc[offset * 8 +: 32] = value;
  endtask

  task automatic put64(input integer offset, input logic [63:0] value);
    desc[offset * 8 +: 64] = value;
  endtask

  task automatic l1_put32(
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

  task automatic l1_put16(
    input integer address,
    input logic [15:0] value
  );
    begin
      l1.mem[address] = value[7:0];
      l1.mem[address + 1] = value[15:8];
    end
  endtask

  function automatic logic [31:0] l1_get32(input integer address);
    return {l1.mem[address + 3], l1.mem[address + 2],
            l1.mem[address + 1], l1.mem[address]};
  endfunction

  function automatic logic [7:0] dynamic_expected_byte(input integer index);
    case (index)
      0: dynamic_expected_byte = 8'h7f;
      1: dynamic_expected_byte = 8'h81;
      2: dynamic_expected_byte = 8'h05;
      3: dynamic_expected_byte = 8'hfb;
      4: dynamic_expected_byte = 8'h01;
      5: dynamic_expected_byte = 8'hff;
      6, 7: dynamic_expected_byte = 8'h00; // +/-0.5: RNE tie to even.
      8: dynamic_expected_byte = 8'h02;    // 2.5: RNE tie to even.
      9: dynamic_expected_byte = 8'h04;    // 3.5: RNE tie to even.
      10: dynamic_expected_byte = 8'h7e;
      11: dynamic_expected_byte = 8'h82;
      12, 13: dynamic_expected_byte = 8'h00;
      14: dynamic_expected_byte = 8'h2a;
      15: dynamic_expected_byte = 8'hd6;
      default: dynamic_expected_byte = 8'h07;
    endcase
  endfunction

  // A8_READY is the state ownership handoff.  At its request boundary all
  // A8 payload and every other M4TS state beat must already be visible.
  always @(posedge clk) begin
    if (!reset_n) begin
      dynamic_ready_publish_count <= 0;
    end else if (dynamic_monitor_enable && l1_req_valid && l1_req_ready &&
                 l1_req_write && l1_req_addr == 20'h24008 &&
                 l1_req_wdata[0]) begin
      dynamic_ready_publish_count <= dynamic_ready_publish_count + 1;
      for (int byte_index = 0; byte_index < 17; byte_index++)
        if (l1.mem['h25000 + byte_index] !==
            dynamic_expected_byte(byte_index))
          $fatal(1, "DYNAMIC_A8 published before byte %0d was ready",
                 byte_index);
      if (l1_get32('h24010) !== 32'h3f80_0000 ||
          l1_get32('h24014) !== 32'h3f80_0000 ||
          l1_get32('h24018) !== 32'h4000_0000 ||
          l1.mem['h2401c] !== 8'd30)
        $fatal(1, "DYNAMIC_A8 published before scale/Q31 state was ready");
      for (int state_index = 'h24020; state_index < 'h24040;
           state_index++)
        if (l1.mem[state_index] !== 8'd0)
          $fatal(1, "DYNAMIC_A8 published before state byte %05x cleared",
                 state_index);
    end else if (dynamic_monitor_enable && l1_req_valid && l1_req_ready &&
                 l1_req_write && l1_req_addr == 20'h21208 &&
                 l1_req_wdata[0]) begin
      dynamic_ready_publish_count <= dynamic_ready_publish_count + 1;
      if ($signed(l1.mem['h21300]) != 18 ||
          $signed(l1.mem['h21301]) != -36 ||
          $signed(l1.mem['h21302]) != 54 ||
          $signed(l1.mem['h21303]) != -73 ||
          $signed(l1.mem['h21304]) != 91 ||
          $signed(l1.mem['h21305]) != -109 ||
          $signed(l1.mem['h21306]) != 127 ||
        l1.mem['h21307] != 8'h5a)
        $fatal(1, "RMS_A8 code mismatch at publish: %0d %0d %0d %0d %0d %0d %0d tail=%02x",
            $signed(l1.mem['h21300]), $signed(l1.mem['h21301]),
            $signed(l1.mem['h21302]), $signed(l1.mem['h21303]),
            $signed(l1.mem['h21304]), $signed(l1.mem['h21305]),
            $signed(l1.mem['h21306]), l1.mem['h21307]);
      if (l1_get32('h21210) == 0 ||
          l1_get32('h21210) >= 32'h7f80_0000 ||
          l1_get32('h21218) == 0 ||
          l1_get32('h21218) > 32'h7fff_ffff ||
          l1.mem['h2121c] == 0)
        $fatal(1, "RMS_A8 published before scale/Q31 state was ready");
      for (int rms_state_index = 'h21220;
           rms_state_index < 'h21240; rms_state_index++)
        if (l1.mem[rms_state_index] !== 8'd0)
          $fatal(1, "RMS_A8 published before state byte %05x cleared",
                 rms_state_index);
    end
  end

  task automatic submit_and_expect(input logic [7:0] expected_status);
    integer timeout;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!task_ready)
        $fatal(1, "complex task_ready timeout");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 20000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!done_valid)
        $fatal(1, "complex done timeout dyn_state=%0d issue=%0d read=%0d fma_issue=%0d fma_rsp=%0d wr_rsp=%0d tags=%0b out=%0b",
            dut.u_dynamic_a8_stream.u_a8.state_q,
            dut.u_dynamic_a8_stream.u_a8.pass2_issue_q,
            dut.u_dynamic_a8_stream.u_a8.pass2_read_rsp_q,
            dut.u_dynamic_a8_stream.u_a8.pass2_fma_issue_q,
            dut.u_dynamic_a8_stream.u_a8.pass2_fma_rsp_q,
            dut.u_dynamic_a8_stream.u_a8.pass2_write_rsp_q,
            dut.u_dynamic_a8_stream.u_a8.tag_m_valid,
            dut.u_dynamic_a8_stream.u_a8.out_m_valid);
      if (done_status !== expected_status)
        $fatal(1, "complex status %02x expected %02x fault=%012x",
               done_status, expected_status, done_fault_addr);
      if (done_fault_addr !== 48'd0)
        $fatal(1, "complex unexpected fault address %012x",
               done_fault_addr);
    end
  endtask

  task automatic submit_and_expect_fault(
    input logic [7:0] expected_status,
    input logic [47:0] expected_fault_addr
  );
    integer timeout;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!task_ready)
        $fatal(1, "complex task_ready timeout");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 20000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!done_valid)
        $fatal(1, "complex done timeout");
      if (done_status !== expected_status)
        $fatal(1, "complex status %02x expected %02x",
               done_status, expected_status);
      if (done_fault_addr !== expected_fault_addr)
        $fatal(1, "complex fault address %012x expected %012x",
               done_fault_addr, expected_fault_addr);
    end
  endtask

  // Records the post-accept latency of a representative LFM INT8 SiLU tile.
  // Keep this separate from the generic completion task so ordinary functional
  // checks retain their short, failure-oriented timeout.
  task automatic submit_and_measure(
    input logic [7:0] expected_status,
    output integer measured_cycles
  );
    integer timeout;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!task_ready)
        $fatal(1, "complex task_ready timeout");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      measured_cycles = 0;
      while (!done_valid && timeout < 300000) begin
        @(posedge clk);
        timeout = timeout + 1;
        measured_cycles = measured_cycles + 1;
      end
      if (!done_valid)
        $fatal(1, "complex measured completion timeout");
      if (done_status !== expected_status)
        $fatal(1, "complex measured status %02x expected %02x fault=%012x",
               done_status, expected_status, done_fault_addr);
      if (done_fault_addr !== 48'd0)
        $fatal(1, "complex measured unexpected fault address %012x",
               done_fault_addr);
    end
  endtask

  task automatic setup_fp_task(
    input logic [7:0] task_opcode,
    input logic [31:0] task_function,
    input logic [63:0] src0_address,
    input logic [63:0] src1_address,
    input logic [63:0] src2_address,
    input logic [63:0] dst_address,
    input logic [31:0] element_count,
    input logic [31:0] src0_scale,
    input logic [31:0] src1_scale,
    input logic [31:0] src2_scale,
    input logic [31:0] dst_scale,
    input logic [31:0] epsilon
  );
    begin
      opcode = task_opcode;
      desc = '0;
      put8('h00, 8'h01);
      put8('h01, 8'h04);
      put16('h02, 16'd256);
      put64('h08, src0_address);
      put64('h10, src1_address);
      put64('h18, src2_address);
      put64('h20, dst_address);
      put32('h38, 32'h0001_3055);
      put32('h40, 32'd1);
      put32('h44, element_count);
      put32('h48, element_count);
      put32('h4c, task_function);
      put32('h50, element_count);
      put32('h54, 32'd0);
      put32('h58, 32'd0);
      put32('h5c, element_count);
      put32('h6c, 32'd0);
      put32('h70, src0_scale);
      put32('h74, src1_scale);
      put32('h78, src2_scale);
      put32('h7c, dst_scale);
      put32('h90, epsilon);
      if (task_opcode == NPU_COMPLEX_ACT ||
          task_opcode == NPU_COMPLEX_SOFTMAX) begin
        put32('h94, 32'hc180_0000);
        put32('h98, 32'h4180_0000);
      end
      put8('h9c, 8'd0);
      put8('h9d, 8'd0);
      put8('h9e, 8'd0);
      put8('h9f, 8'd0);
    end
  endtask

  task automatic check_dynamic_int8(
    input logic [63:0] source_word,
    input logic [31:0] source_scale_bits,
    input logic [31:0] clipping_bits,
    input logic [63:0] expected_word,
    input logic [31:0] expected_scale_bits
  );
    begin
      for (int lane = 0; lane < 8; lane++) begin
        l1.mem['h26000 + lane] = source_word[lane*8 +: 8];
        l1.mem['h28000 + lane] = 8'h5a;
      end
      l1_put32('h27000, 32'h5354_344d); l1_put32('h27004, 32'd2);
      l1_put32('h27008, 32'd0); l1_put32('h2700c, 32'd1);
      l1_put32('h27010, source_scale_bits);
      l1_put32('h27014, clipping_bits);
      for (int state_index = 'h27018; state_index < 'h27040;
           state_index++)
        l1.mem[state_index] = 8'ha5;
      setup_fp_task(
        NPU_COMPLEX_DYNAMIC_A8, 32'd24,
        64'h26000, 64'h27000, 64'd0, 64'h28000, 32'd8,
        32'd0, 32'd0, 32'd0, 32'd0, 32'd0
      );
      put32('h38, 32'h0001_1045);
      put32('h50, 32'd8); put32('h54, 32'd64); put32('h5c, 32'd8);
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (done_progress != 8 || l1_get32('h27008) !== 32'd1 ||
          l1_get32('h27010) !== expected_scale_bits)
        $fatal(1,
               "DYNAMIC_A8 INT8 state/scale mismatch source=%016x clip=%08x got=%08x expected=%08x",
               source_word, clipping_bits, l1_get32('h27010),
               expected_scale_bits);
      for (int lane = 0; lane < 8; lane++)
        if (l1.mem['h28000 + lane] !== expected_word[lane*8 +: 8])
          $fatal(1, "DYNAMIC_A8 INT8 lane %0d got %02x expected %02x",
                 lane, l1.mem['h28000 + lane], expected_word[lane*8 +: 8]);
    end
  endtask

`ifdef COMPLEX_PIPELINED_TEST
  `include "tb_npu_complex_score_requant_cases.svh"
  `include "tb_npu_complex_engine_stream_cases.svh"
  `include "tb_npu_complex_fp16_wide_sum_cases.svh"
  `include "tb_npu_complex_l1_upper_half_cases.svh"
  `include "tb_npu_complex_f2i_numeric_cases.svh"
  `include "tb_npu_rope_numeric_cases.svh"
  `include "tb_npu_integer_argmax_cases.svh"
`endif

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    opcode = NPU_COMPLEX_ACT;
    command_id = 12'h401;
    desc = '0;
    dynamic_monitor_enable = 1'b0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

`ifdef COMPLEX_PIPELINED_TEST
    if($test$plusargs("score_requant_only")) begin
      check_score_requant_batches();$finish;
    end
    if($test$plusargs("f2i_numeric_only")) begin
      check_f2i_numeric_edges(); $finish;
    end
    if($test$plusargs("l1_upper_half_only")) begin
      check_complex_l1_upper_half(); $finish;
    end
    if($test$plusargs("argmax16_only")) begin
      check_int16_tiled_argmax();$finish;
    end
    if($test$plusargs("rope_numeric_only")) begin
      check_rope_numeric_events();
      $finish;
    end
    if($test$plusargs("wide_only")) begin
      check_fp16_wide_sum();
      $display("FP16_WIDE_SUM_INTEGER_ONLY_PASS fp16_fma_enabled=%0d",FP16_FMA_ENABLED);
      $finish;
    end
`endif

    // 测试八条 Dynamic A8 lane 共用的移位组件，使用独立宽商/余数作为参考。
    // 覆盖小于、等于和超过 40 位乘积范围的 shift。
    for (rne_test_index = 0; rne_test_index < 2048;
         rne_test_index = rne_test_index + 1) begin
      rne_product = {8'($urandom), $urandom};
      rne_shift = rne_test_index < 256 ? 8'(rne_test_index) :
                  8'($urandom);
      rne_negative = rne_test_index[0];
      rne_quotient = rne_shift >= 40 ? 40'd0 :
                     rne_product >> rne_shift;
      rne_remainder = 40'd0;
      rne_halfway = 40'd0;
      if (rne_shift != 0 && rne_shift < 40) begin
        rne_remainder = rne_product &
                        ((40'd1 << rne_shift) - 40'd1);
        rne_halfway = 40'd1 << (rne_shift - 8'd1);
      end else if (rne_shift == 40) begin
        rne_remainder = rne_product;
        rne_halfway = 40'd1 << 39;
      end
      if (rne_shift != 0 && rne_shift <= 40 &&
          (rne_remainder > rne_halfway ||
           (rne_remainder == rne_halfway && rne_quotient[0])))
        rne_quotient = rne_quotient + 1'b1;
      if (rne_negative) begin
        rne_expected = rne_quotient >= 128 ? 8'h80 :
                       (~rne_quotient[7:0]) + 1'b1;
      end else begin
        rne_expected = rne_quotient >= 127 ? 8'h7f :
                       rne_quotient[7:0];
      end
      #1;
      rne_actual = test_code;
      if (rne_actual !== rne_expected)
        $fatal(1, "DYNAMIC_A8 RNE mismatch product=%h shift=%0d neg=%0d got=%h expected=%h",
               rne_product, rne_shift, rne_negative, rne_actual,
               rne_expected);
    end

    // Qwen split-half RoPE.  The coefficient row stores cos[H/2]
    // followed by sin[H/2], all in signed Q1.15.
    l1_put16('h080, 16'(1000));
    l1_put16('h082, 16'(2000));
    l1_put16('h084, 16'(3000));
    l1_put16('h086, 16'(4000));
    l1_put16('h0a0, 16'h7fff);
    l1_put16('h0a2, 16'd0);
    l1_put16('h0a4, 16'd0);
    l1_put16('h0a6, 16'h7fff);
    setup_fp_task(
      NPU_COMPLEX_ROPE, 32'd15,
      64'h080, 64'h0a0, 64'd0, 64'h0c0, 32'd4,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10cf);
    put32('h50, 32'd8);
    put32('h54, 32'd8);
    put32('h5c, 32'd8);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4 ||
        $signed({l1.mem['h0c1], l1.mem['h0c0]}) != 1000 ||
        $signed({l1.mem['h0c3], l1.mem['h0c2]}) != -4000 ||
        $signed({l1.mem['h0c5], l1.mem['h0c4]}) != 3000 ||
        $signed({l1.mem['h0c7], l1.mem['h0c6]}) != 2000)
      $fatal(1, "complex RoPE Q1.15 result mismatch got=%h %h %h %h progress=%0d",
        {l1.mem['h0c1],l1.mem['h0c0]}, {l1.mem['h0c3],l1.mem['h0c2]},
        {l1.mem['h0c5],l1.mem['h0c4]}, {l1.mem['h0c7],l1.mem['h0c6]}, done_progress);

    // Four pairs exceed the two elastic pipeline stages.  Identity
    // coefficients verify that the controller drains an old result and then
    // retries the already captured pair without losing or reordering data.
    for (round_index = 0; round_index < 8;
         round_index = round_index + 1) begin
      l1_put16('h800 + round_index * 2, 16'(round_index * 257 - 700));
      l1_put16(
        'h820 + round_index * 2,
        round_index < 4 ? 16'h7fff : 16'd0
      );
    end
    setup_fp_task(
      NPU_COMPLEX_ROPE, 32'd15,
      64'h800, 64'h820, 64'd0, 64'h840, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10cf);
    put32('h50, 32'd16);
    put32('h54, 32'd16);
    put32('h5c, 32'd16);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 8)
      $fatal(1, "complex pipelined RoPE progress %0d expected 8",
             done_progress);
    for (round_index = 0; round_index < 8;
         round_index = round_index + 1) begin
      if ($signed({l1.mem['h841 + round_index * 2],
                   l1.mem['h840 + round_index * 2]}) !=
          $signed(16'(round_index * 257 - 700)))
        $fatal(1, "complex pipelined RoPE result %0d mismatch",
               round_index);
    end

    // Raw FP32 residual add uses two arithmetic lanes and padded 64-bit rows.
    l1_put32('h900, 32'h3f80_0000);
    l1_put32('h904, 32'h3f00_0000);
    l1_put32('h908, 32'h7f80_0000);
    l1_put32('h940, 32'h4000_0000);
    l1_put32('h944, 32'hbe80_0000);
    l1_put32('h948, 32'hff80_0000);
    setup_fp_task(
      NPU_COMPLEX_FP32_ADD, 32'd16,
      64'h900, 64'h940, 64'd0, 64'h980, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_108a);
    put32('h50, 32'd16);
    put32('h54, 32'd16);
    put32('h5c, 32'd16);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 3 ||
        {l1.mem['h983], l1.mem['h982], l1.mem['h981], l1.mem['h980]} !=
            32'h4040_0000 ||
        {l1.mem['h987], l1.mem['h986], l1.mem['h985], l1.mem['h984]} !=
            32'h3e80_0000 ||
        {l1.mem['h98b], l1.mem['h98a], l1.mem['h989], l1.mem['h988]} !=
            32'h7fc0_0000)
      $fatal(1, "complex FP32_ADD result mismatch");

    // The legacy ADD opcode uses the same two mixed-FMA units. Selecting
    // INT16 containers changes the issue width from FP32x2 to FP16x8.
    l1_put16('h1800, 16'h3c00); l1_put16('h1802, 16'h4000);
    l1_put16('h1804, 16'h4200); l1_put16('h1806, 16'h4400);
    l1_put16('h1808, 16'hbc00); l1_put16('h180a, 16'hc000);
    l1_put16('h180c, 16'h3800); l1_put16('h180e, 16'h0000);
    for (int lane = 0; lane < 8; lane++)
      l1_put16('h1840 + lane*2, 16'h3c00);
    setup_fp_task(
      NPU_COMPLEX_FP32_ADD, 32'd16,
      64'h1800, 64'h1840, 64'd0, 64'h1880, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10cf);
    put32('h50, 32'd16); put32('h54, 32'd16); put32('h5c, 32'd16);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 8 ||
        {l1.mem['h1881], l1.mem['h1880]} != 16'h4000 ||
        {l1.mem['h1883], l1.mem['h1882]} != 16'h4200 ||
        {l1.mem['h1885], l1.mem['h1884]} != 16'h4400 ||
        {l1.mem['h1887], l1.mem['h1886]} != 16'h4500 ||
        {l1.mem['h1889], l1.mem['h1888]} != 16'h0000 ||
        {l1.mem['h188b], l1.mem['h188a]} != 16'hbc00 ||
        {l1.mem['h188d], l1.mem['h188c]} != 16'h3e00 ||
        {l1.mem['h188f], l1.mem['h188e]} != 16'h3c00)
      $fatal(1, "complex FP16 SIMD8 ADD result mismatch");

    // The ordinary MAC opcode selects the identical FP16x8 fused datapath
    // when all three public containers are INT16/binary16.
    for (int lane = 0; lane < 8; lane++) begin
      l1_put16('h1900 + lane*2, 16'h3c00);
      l1_put16('h1940 + lane*2, 16'h4000);
      l1_put16('h1980 + lane*2, 16'h4200);
    end
    setup_fp_task(
      NPU_COMPLEX_FP32_MAC, 32'd18,
      64'h1900, 64'h1940, 64'd0, 64'h1980, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10cf);
    put32('h50, 32'd16); put32('h54, 32'd16); put32('h5c, 32'd16);
    submit_and_expect(NPU_STATUS_SUCCESS);
    for (int lane = 0; lane < 8; lane++)
      if ({l1.mem['h1981 + lane*2], l1.mem['h1980 + lane*2]} != 16'h4500)
        $fatal(1, "complex FP16 SIMD8 MAC mismatch lane %0d", lane);

    // Public mixed FMA: two FP32 lanes are issued together and the final
    // destination word is also the in-place C operand.
    l1_put32('hf00, 32'h3fc0_0000);
    l1_put32('hf04, 32'hbf80_0000);
    l1_put32('hf08, 32'h7f80_0000);
    l1_put32('hf40, 32'h4000_0000);
    l1_put32('hf44, 32'h4040_0000);
    l1_put32('hf48, 32'h0000_0000);
    l1_put32('hf80, 32'hbf00_0000);
    l1_put32('hf84, 32'h3f80_0000);
    l1_put32('hf88, 32'h3f80_0000);
    setup_fp_task(
      NPU_COMPLEX_MIXED_FMA, 32'd21,
      64'hf00, 64'hf40, 64'd0, 64'hf80, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_108a);
    put32('h50, 32'd16);
    put32('h54, 32'd16);
    put32('h5c, 32'd16);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 3 ||
        {l1.mem['hf83], l1.mem['hf82], l1.mem['hf81], l1.mem['hf80]} !=
            32'h4020_0000 ||
        {l1.mem['hf87], l1.mem['hf86], l1.mem['hf85], l1.mem['hf84]} !=
            32'hc000_0000 ||
        {l1.mem['hf8b], l1.mem['hf8a], l1.mem['hf89], l1.mem['hf88]} !=
            32'h7fc0_0000)
      $fatal(1, "complex FP32 MIXED_FMA result mismatch");

    // The same instruction may interpret all three operands as signed Q
    // values, convert them through the shared FMA frontend, then requantize
    // the fused result back to the requested fractional-bit position.
    l1_put32('hf00, 32'd24);  l1_put32('hf04, -32'sd16);
    l1_put32('hf40, 32'd32);  l1_put32('hf44, 32'd48);
    l1_put32('hf80, -32'sd8); l1_put32('hf84, 32'd8);
    setup_fp_task(
      NPU_COMPLEX_MIXED_FMA, 32'd21,
      64'hf00, 64'hf40, 64'd0, 64'hf80, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_108a);
    put32('h50, 32'd8); put32('h54, 32'd8); put32('h5c, 32'd8);
    put32('hac, 32'h0000_0213); // fixed in/out, Qin=Qout=4
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 2 ||
        {l1.mem['hf83], l1.mem['hf82], l1.mem['hf81], l1.mem['hf80]} != 32'd40 ||
        {l1.mem['hf87], l1.mem['hf86], l1.mem['hf85], l1.mem['hf84]} != -32'sd40)
      $fatal(1, "complex fixed-Q FP32 MIXED_FMA mismatch");

    // Opcode 31 is the dedicated fixed-to-floating conversion. The output
    // remains in the same-width container but carries raw binary32 bits.
    l1_put32('hf00, 32'd40); l1_put32('hf04, -32'sd8);
    setup_fp_task(
      NPU_COMPLEX_I2F, 32'd22,
      64'hf00, 64'd0, 64'd0, 64'hf80, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_1082);
    put32('h50, 32'd8); put32('h5c, 32'd8); put32('hac, 32'd4);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 2 ||
        {l1.mem['hf83], l1.mem['hf82], l1.mem['hf81], l1.mem['hf80]} != 32'h4020_0000 ||
        {l1.mem['hf87], l1.mem['hf86], l1.mem['hf85], l1.mem['hf84]} != 32'hbf00_0000)
      $fatal(1, "complex dedicated I2F mismatch");

    // The direction bit on the same conversion opcode selects the dedicated
    // pipelined F2I path. Q4 output uses nearest-even rounding and saturation.
    l1_put32('h1b00, 32'h4020_0000); l1_put32('h1b04, 32'hbf00_0000);
    setup_fp_task(
      NPU_COMPLEX_I2F, 32'd22,
      64'h1b00, 64'd0, 64'd0, 64'h1b40, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_1082);
    put32('h50, 32'd8); put32('h5c, 32'd8); put32('hac, 32'h24);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 2 ||
        {l1.mem['h1b43], l1.mem['h1b42], l1.mem['h1b41], l1.mem['h1b40]} != 32'd40 ||
        {l1.mem['h1b47], l1.mem['h1b46], l1.mem['h1b45], l1.mem['h1b44]} != -32'sd8)
      $fatal(1, "complex dedicated FP32 F2I mismatch");

    for (int lane = 0; lane < 8; lane++)
      l1_put16('h1b80 + lane*2, lane[0] ? 16'hb800 : 16'h4100);
    setup_fp_task(
      NPU_COMPLEX_I2F, 32'd22,
      64'h1b80, 64'd0, 64'd0, 64'h1bc0, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10c3);
    put32('h50, 32'd16); put32('h5c, 32'd16); put32('hac, 32'h24);
    submit_and_expect(NPU_STATUS_SUCCESS);
    for (int lane = 0; lane < 8; lane++)
      if ($signed({l1.mem['h1bc1 + lane*2], l1.mem['h1bc0 + lane*2]}) !=
          (lane[0] ? -16'sd8 : 16'sd40))
        $fatal(1, "complex dedicated FP16 F2I mismatch lane %0d", lane);

    // Each physical mixed FMA carries four binary16 lanes, so both units
    // consume and produce eight packed lanes per issue.
    l1_put16('h1000, 16'h3c00); l1_put16('h1002, 16'hbc00);
    l1_put16('h1004, 16'h7bff); l1_put16('h1006, 16'h7c00);
    l1_put16('h1008, 16'h0001); l1_put16('h100a, 16'h3c00);
    l1_put16('h100c, 16'h4000); l1_put16('h100e, 16'h4200);
    l1_put16('h1040, 16'h4000); l1_put16('h1042, 16'h4200);
    l1_put16('h1044, 16'h4000); l1_put16('h1046, 16'h0000);
    l1_put16('h1048, 16'h3c00); l1_put16('h104a, 16'h3c00);
    l1_put16('h104c, 16'h4000); l1_put16('h104e, 16'h4400);
    l1_put16('h1080, 16'h3800); l1_put16('h1082, 16'h3c00);
    l1_put16('h1084, 16'h0000); l1_put16('h1086, 16'h3c00);
    l1_put16('h1088, 16'h0000); l1_put16('h108a, 16'hbc00);
    l1_put16('h108c, 16'hc000); l1_put16('h108e, 16'hc600);
    setup_fp_task(
      NPU_COMPLEX_MIXED_FMA, 32'd21,
      64'h1000, 64'h1040, 64'd0, 64'h1080, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10cf);
    put32('h50, 32'd16);
    put32('h54, 32'd16);
    put32('h5c, 32'd16);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 8 ||
        {l1.mem['h1081], l1.mem['h1080]} != 16'h4100 ||
        {l1.mem['h1083], l1.mem['h1082]} != 16'hc000 ||
        {l1.mem['h1085], l1.mem['h1084]} != 16'h7c00 ||
        {l1.mem['h1087], l1.mem['h1086]} != 16'h7e00 ||
        {l1.mem['h1089], l1.mem['h1088]} != 16'h0001 ||
        {l1.mem['h108b], l1.mem['h108a]} != 16'h0000 ||
        {l1.mem['h108d], l1.mem['h108c]} != 16'h4000 ||
        {l1.mem['h108f], l1.mem['h108e]} != 16'h4600)
      $fatal(1, "complex FP16 SIMD8 MIXED_FMA result mismatch");

    for (int lane = 0; lane < 8; lane++) begin
      l1_put16('h1000 + lane*2, 16'd16);
      l1_put16('h1040 + lane*2, 16'd16);
      l1_put16('h1080 + lane*2, 16'd0);
    end
    setup_fp_task(
      NPU_COMPLEX_MIXED_FMA, 32'd21,
      64'h1000, 64'h1040, 64'd0, 64'h1080, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10cf);
    put32('h50, 32'd16); put32('h54, 32'd16); put32('h5c, 32'd16);
    put32('hac, 32'h0000_0213);
    submit_and_expect(NPU_STATUS_SUCCESS);
    for (int lane = 0; lane < 8; lane++)
      if ({l1.mem['h1081 + lane*2], l1.mem['h1080 + lane*2]} != 16'd16)
        $fatal(1, "complex fixed-Q FP16 MIXED_FMA mismatch lane %0d", lane);

    // Matrix INT32 accumulators are converted, scaled and accumulated without
    // a CPU floating-point loop.
    l1_put32('hb00, 32'hffff_fffe);
    l1_put32('hb04, 32'd4);
    l1_put32('hb08, 32'd7);
    l1_put32('hb40, 32'h3f00_0000);
    l1_put32('hb44, 32'h3f00_0000);
    l1_put32('hb48, 32'h3f00_0000);
    l1_put32('hb80, 32'h3f80_0000);
    l1_put32('hb84, 32'h3f80_0000);
    l1_put32('hb88, 32'h3f80_0000);
    setup_fp_task(
      NPU_COMPLEX_FP32_MAC, 32'd18,
      64'hb00, 64'hb40, 64'd0, 64'hb80, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_108a);
    put32('h50, 32'd16);
    put32('h54, 32'd16);
    put32('h5c, 32'd16);
    put8('hac, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 3 ||
        {l1.mem['hb83], l1.mem['hb82], l1.mem['hb81], l1.mem['hb80]} !=
            32'h0000_0000 ||
        {l1.mem['hb87], l1.mem['hb86], l1.mem['hb85], l1.mem['hb84]} !=
            32'h4040_0000 ||
        {l1.mem['hb8b], l1.mem['hb8a], l1.mem['hb89], l1.mem['hb88]} !=
            32'h4090_0000)
      $fatal(1, "complex FP32_MAC result mismatch");

    // Native Q4_0 block partials share one destination row.  The stream
    // drains each row before starting the next so the accumulator dependency
    // remains exact while one command replaces one command per Q4 block.
    l1_put32('hd00, -32'sd2);
    l1_put32('hd04, 32'd4);
    l1_put32('hd08, 32'd7);
    l1_put32('hd40, 32'd6);
    l1_put32('hd44, -32'sd2);
    l1_put32('hd48, 32'd1);
    l1_put32('hd80, 32'd1);
    l1_put32('hd84, 32'd1);
    l1_put32('hd88, -32'sd3);
    l1_put32('hc00, 32'h3f00_0000);
    l1_put32('hc04, 32'h3f00_0000);
    l1_put32('hc08, 32'h3f00_0000);
    l1_put32('hc40, 32'h3f80_0000);
    l1_put32('hc44, 32'h4000_0000);
    l1_put32('hc48, 32'h3e80_0000);
    l1_put32('hc80, 32'h4000_0000);
    l1_put32('hc84, 32'h3f00_0000);
    l1_put32('hc88, 32'h3f80_0000);
    l1_put32('he00, 32'h3f80_0000);
    l1_put32('he04, 32'h3f80_0000);
    l1_put32('he08, 32'h3f80_0000);
    setup_fp_task(
      NPU_COMPLEX_FP32_REDUCE_MAC, 32'd18,
      64'hd00, 64'hc00, 64'd0, 64'he00, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_108a);
    put32('h40, 32'd3);
    put32('h50, 32'd64);
    put32('h54, 32'd64);
    put32('h5c, 32'd64);
    put8('hac, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 9 ||
        {l1.mem['he03], l1.mem['he02], l1.mem['he01], l1.mem['he00]} !=
            32'h4100_0000 ||
        {l1.mem['he07], l1.mem['he06], l1.mem['he05], l1.mem['he04]} !=
            32'hbf00_0000 ||
        {l1.mem['he0b], l1.mem['he0a], l1.mem['he09], l1.mem['he08]} !=
            32'h3fe0_0000)
      $fatal(1, "complex FP32_REDUCE_MAC result mismatch");

    // Per-row activation scale and feature-broadcast weight scales reuse the
    // same two multiplier lanes in two successive pipeline passes.
    l1_put32('hb00, 32'hffff_fffe);
    l1_put32('hb04, 32'd4);
    l1_put32('hb08, 32'd7);
    l1_put32('hb10, 32'd2);
    l1_put32('hb14, 32'hffff_fffc);
    l1_put32('hb18, 32'd1);
    l1_put32('hb40, 32'h3f00_0000);
    l1_put32('hb44, 32'h3f00_0000);
    l1_put32('hb48, 32'h3f00_0000);
    l1_put32('hb80, 32'h3f80_0000);
    l1_put32('hb84, 32'h3f80_0000);
    l1_put32('hb88, 32'h3f80_0000);
    l1_put32('hb90, 32'h3f80_0000);
    l1_put32('hb94, 32'h3f80_0000);
    l1_put32('hb98, 32'h3f80_0000);
    l1_put32('hbc0, 32'h3e80_0000);
    l1_put32('hbd0, 32'h4000_0000);
    setup_fp_task(
      NPU_COMPLEX_FP32_MAC, 32'd18,
      64'hb00, 64'hb40, 64'hbc0, 64'hb80, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10aa);
    put32('h40, 32'd2);
    put32('h50, 32'd16);
    put32('h54, 32'd0);
    put32('h58, 32'd16);
    put32('h5c, 32'd16);
    put8('hac, 8'd7);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 6 ||
        {l1.mem['hb83], l1.mem['hb82], l1.mem['hb81], l1.mem['hb80]} !=
            32'h3f40_0000 ||
        {l1.mem['hb87], l1.mem['hb86], l1.mem['hb85], l1.mem['hb84]} !=
            32'h3fc0_0000 ||
        {l1.mem['hb8b], l1.mem['hb8a], l1.mem['hb89], l1.mem['hb88]} !=
            32'h3ff0_0000 ||
        {l1.mem['hb93], l1.mem['hb92], l1.mem['hb91], l1.mem['hb90]} !=
            32'h4040_0000 ||
        {l1.mem['hb97], l1.mem['hb96], l1.mem['hb95], l1.mem['hb94]} !=
            32'hc040_0000 ||
        {l1.mem['hb9b], l1.mem['hb9a], l1.mem['hb99], l1.mem['hb98]} !=
            32'h4000_0000)
      $fatal(1, "complex row-scaled FP32_MAC result mismatch");

    // Bias-free Matrix epilogues imply C=0 and therefore skip the destination
    // read while retaining the same two-pass FP32 multiply pipeline.
    l1_put32('hb80, 32'h42c8_0000);
    l1_put32('hb84, 32'h42c8_0000);
    l1_put32('hb88, 32'h42c8_0000);
    setup_fp_task(
      NPU_COMPLEX_FP32_MUL_SCALE, 32'd18,
      64'hb00, 64'hb40, 64'hbc0, 64'hb80, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10aa);
    put32('h40, 32'd1);
    put32('h50, 32'd16);
    put32('h54, 32'd0);
    put32('h58, 32'd16);
    put32('h5c, 32'd16);
    put8('hac, 8'd7);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 3 ||
        {l1.mem['hb83], l1.mem['hb82], l1.mem['hb81], l1.mem['hb80]} !=
            32'hbe80_0000 ||
        {l1.mem['hb87], l1.mem['hb86], l1.mem['hb85], l1.mem['hb84]} !=
            32'h3f00_0000 ||
        {l1.mem['hb8b], l1.mem['hb8a], l1.mem['hb89], l1.mem['hb88]} !=
            32'h3f60_0000)
      $fatal(1, "complex FP32_MUL_SCALE result mismatch");

    // Raw FP32 reduction takes one packed two-element beat per scan cycle.
    for (round_index = 0; round_index < 16;
         round_index = round_index + 1)
      l1_put32('h9c0 + round_index * 4, 32'h3f80_0000);
    setup_fp_task(
      NPU_COMPLEX_FP32_SUM, 32'd17,
      64'h9c0, 64'd0, 64'd0, 64'ha40, 32'd16,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_1082);
    put32('h50, 32'd64);
    put32('h54, 32'd0);
    put32('h5c, 32'd8);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 1 ||
        {l1.mem['ha43], l1.mem['ha42], l1.mem['ha41], l1.mem['ha40]} !=
            32'h4180_0000)
      $fatal(1, "complex FP32_SUM result mismatch");

    // FP16 SUM consumes eight packed lanes per block. The output remains one
    // binary16 scalar in an eight-byte row record for slice compatibility.
    for (round_index = 0; round_index < 8;
         round_index = round_index + 1)
      l1_put16('h1a00 + round_index * 2, 16'h3c00);
    setup_fp_task(
      NPU_COMPLEX_FP32_SUM, 32'd17,
      64'h1a00, 64'd0, 64'd0, 64'h1a40, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_10c3);
    put32('h50, 32'd16); put32('h54, 32'd0); put32('h5c, 32'd8);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 1 ||
        {l1.mem['h1a41], l1.mem['h1a40]} != 16'h4800)
      $fatal(1, "complex FP16 SUM result mismatch");

    // A compiled output scale converts raw FP32 accumulators directly into
    // the next integer activation without a CPU floating-point boundary.
    l1_put32('he00, 32'h3f80_0000);
    l1_put32('he04, 32'hbf80_0000);
    l1_put32('he08, 32'h4040_0000);
    l1_put32('he40, 32'h3152_4651);
    l1_put32('he44, 32'h3f00_0000);
    l1_put32('he48, 32'd1);
    l1_put32('he4c, 32'hffff_fffe);
    l1_put32('he50, 32'd4);
    for (round_index = 5; round_index < 16;
         round_index = round_index + 1)
      l1_put32('he40 + round_index * 4, 32'd0);
    setup_fp_task(
      NPU_COMPLEX_FP32_REQUANTIZE, 32'd19,
      64'he00, 64'd0, 64'd0, 64'he80, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9042);
    put32('h50, 32'd16);
    put32('h54, 32'd0);
    put32('h58, 32'd0);
    put32('h5c, 32'd3);
    put64('ha0, 64'he40);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 3 ||
        $signed(l1.mem['he80]) != 3 ||
        $signed(l1.mem['he81]) != -1 ||
        $signed(l1.mem['he82]) != 4)
      $fatal(1, "complex FP32_REQUANTIZE result mismatch: %0d %0d %0d",
             $signed(l1.mem['he80]),
             $signed(l1.mem['he81]),
             $signed(l1.mem['he82]));

    for (round_index = 0; round_index < 8;
         round_index = round_index + 1)
      l1.mem['hec0 + round_index] = 8'ha5;
    setup_fp_task(
      NPU_COMPLEX_FP32_REQUANTIZE, 32'd19,
      64'he00, 64'd0, 64'd0, 64'hec0, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0003_9042);
    put32('h50, 32'd16);
    put32('h54, 32'd0);
    put32('h58, 32'd0);
    put32('h5c, 32'd8);
    put64('ha0, 64'he40);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 3 ||
        $signed(l1.mem['hec0]) != 3 ||
        $signed(l1.mem['hec1]) != -1 ||
        $signed(l1.mem['hec2]) != 4)
      $fatal(1, "complex compact-A FP32_REQUANTIZE result mismatch");
    for (round_index = 3; round_index < 8;
         round_index = round_index + 1)
      if (l1.mem['hec0 + round_index] != 8'ha5)
        $fatal(1, "compact-A FP32_REQUANTIZE overwrote padding");

    // QFR2经过完整Complex路由；0.5码的tie和相邻FP32值必须严格区分。
    for(round_index=0;round_index<16;round_index++)l1_put32('he00+4*round_index,0);
    l1_put32('he00,32'h3e19999a);l1_put32('he04,32'h3e19999b);
    l1_put32('he08,32'hbe19999a);l1_put32('he0c,32'hbe19999b);
    l1_put32('he40,32'h32524651);l1_put32('he44,32'h3e99999a);
    l1_put32('he48,0);l1_put32('he4c,32'hffff8000);l1_put32('he50,32767);
    for(round_index=5;round_index<16;round_index++)l1_put32('he40+4*round_index,0);
    setup_fp_task(NPU_COMPLEX_FP32_REQUANTIZE,32'd19,
      64'he00,64'd0,64'd0,64'he80,32'd16,32'd0,32'd0,32'd0,32'd0,32'd0);
    put32('h38,32'h000190c2);put32('h50,32'd64);put32('h54,0);
    put32('h58,0);put32('h5c,32'd32);put64('ha0,64'he40);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if(done_progress!=16 || {l1.mem['he81],l1.mem['he80]}!=0 ||
       {l1.mem['he83],l1.mem['he82]}!=16'd1 ||
       {l1.mem['he85],l1.mem['he84]}!=0 ||
       {l1.mem['he87],l1.mem['he86]}!=16'hffff)$fatal(1,"QFR2 full engine tie mismatch");

    l1.mem['h100] = 8'hfe;
    l1.mem['h101] = 8'h00;
    l1.mem['h102] = 8'h02;

    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd0,
      64'h100, 64'd0, 64'd0, 64'h180, 32'd3,
      32'h3f80_0000, 32'd0, 32'd0, 32'h3e80_0000, 32'd0
    );

    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 3)
      $fatal(1, "complex progress %0d expected 3", done_progress);
    if ($signed(l1.mem['h180]) != 0 ||
        $signed(l1.mem['h181]) != 2 ||
        $signed(l1.mem['h182]) != 4)
      $fatal(1, "complex sigmoid mismatch: %0d %0d %0d",
             $signed(l1.mem['h180]),
             $signed(l1.mem['h181]),
             $signed(l1.mem['h182]));

    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd1,
      64'h100, 64'd0, 64'd0, 64'h190, 32'd3,
      32'h3f80_0000, 32'd0, 32'd0, 32'h3e80_0000, 32'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h190]) != -4 ||
        $signed(l1.mem['h191]) != 0 ||
        $signed(l1.mem['h192]) != 4)
      $fatal(1, "complex tanh mismatch: %0d %0d %0d",
             $signed(l1.mem['h190]),
             $signed(l1.mem['h191]),
             $signed(l1.mem['h192]));

    l1.mem['h110] = 8'd0;
    l1.mem['h111] = 8'd0;
    setup_fp_task(
      NPU_COMPLEX_SOFTMAX, 32'd4,
      64'h110, 64'd0, 64'd0, 64'h1a0, 32'd2,
      32'h3f80_0000, 32'd0, 32'd0, 32'h3e80_0000, 32'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h1a0]) != 2 ||
        $signed(l1.mem['h1a1]) != 2)
      $fatal(1, "complex softmax mismatch: %0d %0d",
             $signed(l1.mem['h1a0]),
             $signed(l1.mem['h1a1]));

    l1.mem['h360] = 8'd0;
    l1.mem['h361] = 8'd0;
    l1.mem['h362] = 8'd0;
    l1.mem['h368] = 8'd0;
    l1.mem['h369] = 8'd0;
    l1.mem['h36a] = 8'd0;
    setup_fp_task(
      NPU_COMPLEX_SOFTMAX, 32'd4,
      64'h360, 64'd0, 64'd0, 64'h3a0, 32'd3,
      32'h3f80_0000, 32'd0, 32'd0, 32'h3e80_0000, 32'd0
    );
    put32('h40, 32'd2);
    put32('h50, 32'd8);
    put32('h5c, 32'd8);
    put32('h6c, 32'd2);
    put32('hb4, 32'd0);
    put32('hb8, 32'd0);
    put32('hbc, 32'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 6)
      $fatal(1, "complex causal softmax progress %0d expected 6",
             done_progress);
    if ($signed(l1.mem['h3a0]) != 4 ||
        $signed(l1.mem['h3a1]) != 0 ||
        $signed(l1.mem['h3a2]) != 0 ||
        $signed(l1.mem['h3a8]) != 2 ||
        $signed(l1.mem['h3a9]) != 2 ||
        $signed(l1.mem['h3aa]) != 0)
      $fatal(1, "complex causal softmax row result mismatch");

    // Exercise the dedicated ONLINE_SOFTMAX_PV opcode through the Complex
    // task router and shared L1 port, not only through its leaf-module test.
    // Scores [0,1] with value rows [1,2] should normalize to about 1.731.
    for (integer pv_lane = 0; pv_lane < 64; pv_lane++) begin
      l1_put32('h600 + pv_lane * 4, 32'h3f80_0000);
      l1_put32('h700 + pv_lane * 4, 32'h4000_0000);
    end
    l1_put32('h500, 32'h0000_0000);
    l1_put32('h504, 32'h3f80_0000);
    opcode = NPU_COMPLEX_ONLINE_SOFTMAX_PV;
    desc = '0;
    put8('h00, 8'h01);
    put8('h01, 8'h04);
    put16('h02, 16'd256);
    put64('h08, 64'h500);
    put64('h10, 64'h600);
    put64('h20, 64'h8000);
    put32('h38, 32'h0000_008a); // INT32 score, value and destination
    put32('h40, 32'd1);
    put32('h44, 32'd2);
    put32('h48, 32'd2);
    put32('h4c, 32'd23);
    put32('h50, 32'd8);
    put32('h54, 32'd256);
    put32('h5c, 32'd4);
    put8('h9f, 8'd0); // INIT_UPDATE
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (l1_get32('h8000) != 32'h4f53_5056 ||
        l1_get32('h800c) == 0)
      $fatal(1, "online PV INIT did not commit state/progress=%0d",
             done_progress);
    put8('h9f, 8'd2); // FINAL
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 64 ||
        l1_get32('h8010) < 32'h3fdc_28f6 ||
        l1_get32('h8010) > 32'h3fde_b852)
      $fatal(1, "online PV engine route result=%h progress=%0d",
             l1_get32('h8010), done_progress);

    // Check every logical lane, not just the first shared-FMA result.
    for (integer pv_lane=0; pv_lane<64; pv_lane++)
      if (l1_get32('h8010 + pv_lane*4) < 32'h3fdc_28f6 ||
          l1_get32('h8010 + pv_lane*4) > 32'h3fde_b852)
        $fatal(1,"online raw PV lane mismatch lane=%0d",pv_lane);

    // Compact INT16 INIT followed by UPDATE exercises both pair phases and
    // state merges. Equal zero scores give the exact lane-wise average:
    // ((lane-32) + (lane+32))/2 = lane, independently for all 64 lanes.
    l1_put16('h500,16'd0);
    for (integer pv_lane=0; pv_lane<64; pv_lane++)
      l1_put16('h600 + pv_lane*2,16'(pv_lane-32));
    put32('h38,32'h0000_108f);
    put32('h44,32'd1); put32('h48,32'd1);
    put32('h50,32'd16); put32('h54,32'd128);
    put8('h9f,8'd0); put32('hac,32'd0);
    submit_and_expect(NPU_STATUS_SUCCESS);
    for (integer pv_lane=0; pv_lane<64; pv_lane++)
      l1_put16('h600 + pv_lane*2,16'(pv_lane+32));
    put8('h9f,8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    put8('h9f,8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);
    for (integer pv_lane=0; pv_lane<64; pv_lane++) begin
      logic [31:0] expected_lane, actual_lane;
      expected_lane=fp32_from_int(64'(pv_lane));
      actual_lane=l1_get32('h8010 + pv_lane*4);
      if ((pv_lane==0 && actual_lane[30:0]!=0) ||
          (pv_lane!=0 && (actual_lane+2<expected_lane || actual_lane>expected_lane+2)))
        $fatal(1,"online compact PV merged lane=%0d actual=%h expected=%h",
               pv_lane,actual_lane,expected_lane);
    end
    $display("ONLINE_PV_ALL64_RAW_AND_INT16_MERGE_PASS");

    // A rising FP32 maximum rescales old state by exp(-ln(2)) ~= 1/2.
    // The 64 nonuniform results must equal (0.5*old + new)/1.5.
    put32('h38,32'h0000_008a);
    put32('h50,32'd8); put32('h54,32'd256);
    l1_put32('h500,32'd0);
    for(integer pv_lane=0;pv_lane<64;pv_lane++)
      l1_put32('h600+pv_lane*4,fp32_from_int(64'(pv_lane-32)));
    put8('h9f,8'd0); submit_and_expect(NPU_STATUS_SUCCESS);
    l1_put32('h500,32'h3f31_7218);
    for(integer pv_lane=0;pv_lane<64;pv_lane++)
      l1_put32('h600+pv_lane*4,fp32_from_int(64'(pv_lane+32)));
    put8('h9f,8'd1); submit_and_expect(NPU_STATUS_SUCCESS);
    put8('h9f,8'd2); submit_and_expect(NPU_STATUS_SUCCESS);
    for(integer pv_lane=0;pv_lane<64;pv_lane++) begin
      logic[31:0] expected_lane,error_lane;
      expected_lane=fp32_div(fp32_add(
          fp32_mul(fp32_from_int(64'(pv_lane-32)),32'h3f00_0000),
          fp32_from_int(64'(pv_lane+32))),32'h3fc0_0000);
      error_lane=fp32_abs(fp32_sub(l1_get32('h8010+pv_lane*4),expected_lane));
      if(error_lane>32'h3a83_126f)
        $fatal(1,"rising-max PV mismatch lane=%0d result=%h target=%h error=%h",
               pv_lane,l1_get32('h8010+pv_lane*4),expected_lane,error_lane);
    end
    $display("ONLINE_PV_ALL64_RISING_MAX_PASS");

    // Production router + shared scalar/vector FMA must retain the residual
    // of a cancelling product. Separate MUL/ADD would produce exact zero.
    l1_put32('h500, 32'hbe80_0000);
    l1_put32('h8008, 32'd0);
    l1_put32('h800c, 32'h3f80_0000);
    for (integer pv_lane=0; pv_lane<64; pv_lane++) begin
      l1_put32('h600+pv_lane*4, 32'h3f80_0001);
      l1_put32('h8010+pv_lane*4, 32'hbf47_5f7f);
    end
    put8('h9f, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    for (integer pv_lane=0; pv_lane<64; pv_lane++)
      if (l1_get32('h8010+pv_lane*4) !== 32'hb2e2_820c)
        $fatal(1,"shared PV FMA cancellation lane=%0d result=%h",
               pv_lane,l1_get32('h8010+pv_lane*4));
    $display("ONLINE_PV_SHARED_FABRIC_FMA_CANCELLATION_PASS");
`ifdef COMPLEX_PIPELINED_TEST
    check_long_online_pv();
    check_fp16_wide_sum();
    check_rope_numeric_events();
    check_int16_tiled_argmax();
`endif


    l1.mem['h120] = 8'hff;
    l1.mem['h121] = 8'h01;
    l1.mem['h130] = 8'h01;
    l1.mem['h131] = 8'h01;
    l1.mem['h140] = 8'h00;
    l1.mem['h141] = 8'h00;
    setup_fp_task(
      NPU_COMPLEX_NORM, 32'd5,
      64'h120, 64'h130, 64'h140, 64'h1b0, 32'd2,
      32'h3f80_0000, 32'h3f80_0000,
      32'h3f80_0000, 32'h3f80_0000, 32'h38d1_b717
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h1b0]) != -1 ||
        $signed(l1.mem['h1b1]) != 1)
      $fatal(1, "complex layernorm mismatch: %0d %0d",
             $signed(l1.mem['h1b0]),
             $signed(l1.mem['h1b1]));

    // Raw-FP32 RMSNorm keeps binary32 payloads in INT32 containers. The
    // metadata bit is deliberate: an INT32 NORM without it is rejected,
    // rather than being accidentally treated as a legacy fixed-point row.
    for (round_index = 0; round_index < 4; round_index = round_index + 1) begin
      l1_put32('h1d00 + round_index * 4, 32'h3f80_0000);
      l1_put32('h1d40 + round_index * 4, 32'h4000_0000);
    end
    setup_fp_task(
      NPU_COMPLEX_NORM, 32'd6,
      64'h1d00, 64'h1d40, 64'd0, 64'h1d80, 32'd4,
      32'h3f80_0000, 32'h3f80_0000,
      32'd0, 32'h3f80_0000, 32'h3586_37bd
    );
    put32('h38, 32'h0001_308a);
    put32('h50, 32'd16); put32('h54, 32'd16); put32('h5c, 32'd16);
    put8('hac, 8'd0);
    put8('haf, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "raw FP32 RMSNorm progress %0d expected 4", done_progress);
    for (round_index = 0; round_index < 4; round_index = round_index + 1)
      if (l1_get32('h1d80 + round_index * 4) < 32'h3ff0_0000 ||
          l1_get32('h1d80 + round_index * 4) > 32'h4000_0000)
        $fatal(1, "raw FP32 RMSNorm result %0d is not binary32 near 2: %08x",
               round_index, l1_get32('h1d80 + round_index * 4));

    put8('haf, 8'd0);
    submit_and_expect(NPU_STATUS_BAD_DESC);

    // The hidden dimension is 896, so a raw FP32 RMSNorm must be able to
    // retain its reduction state across <=256-element pieces.  Exercise two
    // four-element pieces and ensure metadata role [AC] never aliases the
    // FP32-container dst scale.
    for (round_index = 0; round_index < 8; round_index = round_index + 1) begin
      l1_put32('h1e00 + round_index * 4, 32'h3f80_0000);
      l1_put32('h1e40 + round_index * 4, 32'h4000_0000);
    end
    setup_fp_task(
      NPU_COMPLEX_NORM, 32'd6,
      64'h1e00, 64'h1e40, 64'd0, 64'h1e80, 32'd4,
      32'h3f80_0000, 32'h3f80_0000,
      32'd0, 32'h3f80_0000, 32'h3586_37bd
    );
    put32('h38, 32'h0001_308a);
    put32('h50, 32'd16); put32('h54, 32'd16); put32('h5c, 32'd16);
    put8('hac, 8'd1); put8('haf, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 0)
      $fatal(1, "raw FP32 RMSNorm partial reduction produced progress");

    setup_fp_task(
      NPU_COMPLEX_NORM, 32'd6,
      64'h1e10, 64'h1e50, 64'd0, 64'h1e90, 32'd4,
      32'h3f80_0000, 32'h3f80_0000,
      32'd0, 32'h3f80_0000, 32'h3586_37bd
    );
    put32('h38, 32'h0001_308a);
    put32('h50, 32'd16); put32('h54, 32'd16); put32('h5c, 32'd16);
    put8('hac, 8'd2); put8('haf, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 0)
      $fatal(1, "raw FP32 RMSNorm final reduction produced progress");

    setup_fp_task(
      NPU_COMPLEX_NORM, 32'd6,
      64'h1e00, 64'h1e40, 64'd0, 64'h1e80, 32'd4,
      32'h3f80_0000, 32'h3f80_0000,
      32'd0, 32'h3f80_0000, 32'h3586_37bd
    );
    put32('h38, 32'h0001_308a);
    put32('h50, 32'd16); put32('h54, 32'd16); put32('h5c, 32'd16);
    put8('hac, 8'd5); put8('haf, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "raw FP32 RMSNorm partial output progress %0d", done_progress);

    setup_fp_task(
      NPU_COMPLEX_NORM, 32'd6,
      64'h1e10, 64'h1e50, 64'd0, 64'h1e90, 32'd4,
      32'h3f80_0000, 32'h3f80_0000,
      32'd0, 32'h3f80_0000, 32'h3586_37bd
    );
    put32('h38, 32'h0001_308a);
    put32('h50, 32'd16); put32('h54, 32'd16); put32('h5c, 32'd16);
    put8('hac, 8'd6); put8('haf, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "raw FP32 RMSNorm final output progress %0d", done_progress);
    for (round_index = 0; round_index < 8; round_index = round_index + 1)
      if (l1_get32('h1e80 + round_index * 4) < 32'h3ff0_0000 ||
          l1_get32('h1e80 + round_index * 4) > 32'h4000_0000)
        $fatal(1, "raw FP32 RMSNorm sliced result %0d: %08x",
               round_index, l1_get32('h1e80 + round_index * 4));

    l1.mem['h300] = 8'd1;
    l1.mem['h301] = 8'd2;
    l1.mem['h302] = 8'd3;
    l1.mem['h308] = 8'hff;
    l1.mem['h309] = 8'hfe;
    l1.mem['h30a] = 8'd4;
    setup_fp_task(
      NPU_COMPLEX_STAT, 32'd7,
      64'h300, 64'd0, 64'd0, 64'h340, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_1095);
    put32('h40, 32'd2);
    put32('h50, 32'd8);
    put32('h5c, 32'd8);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 2)
      $fatal(1, "complex stat progress %0d expected 2",
             done_progress);
    if ($signed({
          l1.mem['h343], l1.mem['h342],
          l1.mem['h341], l1.mem['h340]
        }) != 32'sd6 ||
        $signed({
          l1.mem['h34b], l1.mem['h34a],
          l1.mem['h349], l1.mem['h348]
        }) != 32'sd1)
      $fatal(1, "complex stat row address mismatch");

    // Integer ARGMAX keeps the first maximum and carries its global index
    // across independently addressed 256-element vocabulary slices.
    for (round_index = 0; round_index < 512;
         round_index = round_index + 1)
      l1.mem['h1000 + round_index] = 8'hfb;
    l1.mem['h1000 + 100] = 8'd126;
    l1.mem['h1100 + 44] = 8'd127;
    l1.mem['h1100 + 45] = 8'd127;
    setup_fp_task(
      NPU_COMPLEX_ARGMAX, 32'd20,
      64'h1000, 64'd0, 64'd0, 64'h1200, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_1095);
    put32('h50, 32'd256);
    put32('h5c, 32'd4);
    put8('hac, 8'd1);
    submit_and_measure(NPU_STATUS_SUCCESS, argmax256_cycles);
    if (done_progress != 0)
      $fatal(1, "partial ARGMAX unexpectedly produced progress");
    $display("COMPLEX_ARGMAX_INT8_256 cycles=%0d", argmax256_cycles);

    setup_fp_task(
      NPU_COMPLEX_ARGMAX, 32'd20,
      64'h1100, 64'd0, 64'd0, 64'h1200, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_1095);
    put32('h50, 32'd256);
    put32('h5c, 32'd4);
    put8('hac, 8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 1 ||
        {l1.mem['h1203], l1.mem['h1202],
         l1.mem['h1201], l1.mem['h1200]} != 32'd300)
      $fatal(1, "sliced ARGMAX result mismatch");

    // Matrix compact C stores 16 valid INT8 columns per 64-byte tile.
    for (round_index = 0; round_index < 128;
         round_index = round_index + 1)
      l1.mem['h1300 + round_index] = 8'hf8;
    l1.mem['h1300 + 64 + 5] = 8'd125;
    setup_fp_task(
      NPU_COMPLEX_ARGMAX, 32'd20,
      64'h1300, 64'd0, 64'd0, 64'h1400, 32'd37,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0002_1095);
    put32('h50, 32'd160);
    put32('h5c, 32'd4);
    put8('hac, 8'd0);
    submit_and_measure(NPU_STATUS_SUCCESS, argmax_tiled40_cycles);
    if (done_progress != 1 ||
        {l1.mem['h1403], l1.mem['h1402],
         l1.mem['h1401], l1.mem['h1400]} != 32'd21)
      $fatal(1, "Matrix tiled-C ARGMAX result mismatch");
    if (argmax_tiled40_cycles >= 100)
      $fatal(1, "Matrix tiled-C ARGMAX stream too slow: %0d cycles",
             argmax_tiled40_cycles);
    $display("COMPLEX_ARGMAX_TILED_INT8_37 cycles=%0d",
             argmax_tiled40_cycles);

    // Full 256-column slices exercise all 32 stream reads and verify that
    // the persistent reduction index advances by the logical element count,
    // rather than by the 64-byte Matrix tile footprint.
    for (round_index = 0; round_index < 2048;
         round_index = round_index + 1)
      l1.mem['h4000 + round_index] = 8'hfb;
    l1.mem['h4000 + (100 / 16) * 64 + (100 % 16)] = 8'd126;
    l1.mem['h4400 + (44 / 16) * 64 + (44 % 16)] = 8'd127;
    l1.mem['h4400 + (45 / 16) * 64 + (45 % 16)] = 8'd127;
    setup_fp_task(
      NPU_COMPLEX_ARGMAX, 32'd20,
      64'h4000, 64'd0, 64'd0, 64'h4800, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0002_1095);
    put32('h50, 32'd1024);
    put32('h5c, 32'd4);
    put8('hac, 8'd1);
    submit_and_measure(NPU_STATUS_SUCCESS, argmax_tiled256_cycles);
    if (done_progress != 0 || argmax_tiled256_cycles >= 400)
      $fatal(1, "Matrix tiled-C partial ARGMAX stream mismatch cycles=%0d",
             argmax_tiled256_cycles);

    setup_fp_task(
      NPU_COMPLEX_ARGMAX, 32'd20,
      64'h4400, 64'd0, 64'd0, 64'h4800, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0002_1095);
    put32('h50, 32'd1024);
    put32('h5c, 32'd4);
    put8('hac, 8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 1 || l1_get32('h4800) != 32'd300)
      $fatal(1, "Matrix tiled-C sliced ARGMAX result mismatch");
    $display("COMPLEX_ARGMAX_TILED_INT8_256 cycles=%0d",
             argmax_tiled256_cycles);

    // The same sliced reduction compares raw IEEE-754 binary32 words when
    // internal_fp32_enable is set. Equal maxima still select the first index.
    l1_put32('h1240, 32'h3f80_0000);
    l1_put32('h1244, 32'h4110_0000);
    l1_put32('h1248, 32'hc000_0000);
    l1_put32('h1260, 32'h4100_0000);
    l1_put32('h1264, 32'h4110_0000);
    l1_put32('h1268, 32'h40e0_0000);
    setup_fp_task(
      NPU_COMPLEX_ARGMAX, 32'd20,
      64'h1240, 64'd0, 64'd0, 64'h1280, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_10aa);
    put32('h50, 32'd12);
    put32('h5c, 32'd4);
    put8('hac, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 0)
      $fatal(1, "partial binary32 ARGMAX unexpectedly produced progress");

    setup_fp_task(
      NPU_COMPLEX_ARGMAX, 32'd20,
      64'h1260, 64'd0, 64'd0, 64'h1280, 32'd3,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_10aa);
    put32('h50, 32'd12);
    put32('h5c, 32'd4);
    put8('hac, 8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 1 ||
        {l1.mem['h1283], l1.mem['h1282],
         l1.mem['h1281], l1.mem['h1280]} != 32'd1)
      $fatal(1, "sliced binary32 ARGMAX result mismatch");

    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd0,
      64'h100, 64'd0, 64'd0, 64'h1c0, 32'd3,
      32'h7fc0_0000, 32'd0, 32'd0, 32'h3e80_0000, 32'd0
    );
    submit_and_expect(NPU_STATUS_BAD_DESC);
    if (done_progress != 0)
      $fatal(1, "invalid FP32 scale changed progress");

    put32('h70, 32'h3f80_0000);
    desc['h38 * 8 + 8 +: 2] = 2'd1;
    submit_and_expect(NPU_STATUS_BAD_DESC);

    l1.mem['h200] = 8'hfe;
    l1.mem['h201] = 8'hff;
    l1.mem['h202] = 8'h02;
    l1.mem['h203] = 8'h00;
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd0,
      64'h200, 64'd0, 64'd0, 64'h220, 32'd2,
      32'h3f80_0000, 32'd0, 32'd0, 32'h3e80_0000, 32'd0
    );
    put32('h38, 32'h0001_30c3);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed({l1.mem['h221], l1.mem['h220]}) != 16'sd0 ||
        $signed({l1.mem['h223], l1.mem['h222]}) != 16'sd4)
      $fatal(1, "complex INT16 sigmoid mismatch: %0d %0d",
             $signed({l1.mem['h221], l1.mem['h220]}),
             $signed({l1.mem['h223], l1.mem['h222]}));

    l1.mem['h230] = 8'h01;
    l1.mem['h240] = 8'h00;
    for (round_index = 0; round_index < 4;
         round_index = round_index + 1) begin
      setup_fp_task(
        NPU_COMPLEX_ADD_RESCALE, 32'd12,
        64'h230, 64'h240, 64'd0,
        64'h250 + 64'(round_index), 32'd1,
        32'h3f80_0000, 32'h3f80_0000,
        32'd0, 32'h4000_0000, 32'd0
      );
      put32(
        'h38,
        32'h0001_3055 | (32'(round_index) << 10)
      );
      submit_and_expect(NPU_STATUS_SUCCESS);
      expected_byte = round_index == 2 ? 8'sd1 : 8'sd0;
      if ($signed(l1.mem['h250 + round_index]) !=
          expected_byte)
        $fatal(
          1,
          "positive half round mode %0d got %0d expected %0d",
          round_index,
          $signed(l1.mem['h250 + round_index]),
          expected_byte
        );
    end

    l1.mem['h230] = 8'hff;
    for (round_index = 0; round_index < 4;
         round_index = round_index + 1) begin
      setup_fp_task(
        NPU_COMPLEX_ADD_RESCALE, 32'd12,
        64'h230, 64'h240, 64'd0,
        64'h260 + 64'(round_index), 32'd1,
        32'h3f80_0000, 32'h3f80_0000,
        32'd0, 32'h4000_0000, 32'd0
      );
      put32(
        'h38,
        32'h0001_3055 | (32'(round_index) << 10)
      );
      submit_and_expect(NPU_STATUS_SUCCESS);
      expected_byte = round_index == 3 ? -8'sd1 : 8'sd0;
      if ($signed(l1.mem['h260 + round_index]) !=
          expected_byte)
        $fatal(
          1,
          "negative half round mode %0d got %0d expected %0d",
          round_index,
          $signed(l1.mem['h260 + round_index]),
          expected_byte
        );
    end

    l1.mem['h270] = 8'h7f;
    l1.mem['h271] = 8'h80;
    l1.mem['h280] = 8'h7f;
    l1.mem['h281] = 8'h80;
    setup_fp_task(
      NPU_COMPLEX_ADD_RESCALE, 32'd12,
      64'h270, 64'h280, 64'd0, 64'h290, 32'd2,
      32'h3f80_0000, 32'h3f80_0000,
      32'd0, 32'h3f00_0000, 32'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h290]) != 127 ||
        $signed(l1.mem['h291]) != -128)
      $fatal(
        1,
        "complex F2I clipping mismatch: %0d %0d",
        $signed(l1.mem['h290]),
        $signed(l1.mem['h291])
      );

    l1.mem['h1ffff8] = 8'h00;
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd0,
      64'h001f_fff8, 64'd0, 64'd0,
      64'h0000_02b0, 32'd1,
      32'h3f80_0000, 32'd0, 32'd0,
      32'h3e80_0000, 32'd0
    );
    put32('h40, 32'd2);
    put32('h50, 32'd8);
    put32('h5c, 32'd8);
    submit_and_expect_fault(
      NPU_STATUS_ADDR_FAULT, 48'h0000_0020_0000
    );
    if (done_progress != 1)
      $fatal(1, "complex row overflow progress %0d expected 1",
             done_progress);

    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd0,
      64'h100, 64'd0, 64'd0, 64'h2c0, 32'd1,
      32'h3f80_0000, 32'd0, 32'd0,
      32'h3e80_0000, 32'd0
    );
    put32('h40, 32'd2);
    put32('h50, 32'h0020_0000);
    submit_and_expect(NPU_STATUS_ADDR_FAULT);
    if (done_progress != 0)
      $fatal(1, "complex high stride changed progress");

    l1.mem['h500] = -8'sd10;
    l1.mem['h501] = 8'sd3;
    l1.mem['h502] = 8'sd20;
    l1.mem['h503] = 8'sd127;
    l1.mem['h504] = -8'sd20;
    l1.mem['h505] = 8'sd0;
    l1.mem['h506] = 8'sd50;
    l1.mem['h507] = 8'sd100;
    l1.mem['h510] = 8'sd10;
    l1_put32('h400, 32'h3144_4151);
    l1_put32('h404, 32'sd3);
    l1_put32('h408, -32'sd5);
    l1_put32('h40c, -32'sd7);
    l1_put32('h410, 32'sd1073741824);
    l1_put32('h414, 32'sd1073741824);
    l1_put32('h418, 32'sd1073741824);
    l1_put32('h41c, -32'sd1);
    l1_put32('h420, 32'sd0);
    l1_put32('h424, -32'sd16);
    l1_put32('h428, 32'sd20);
    l1_put32('h42c, -32'sd128);
    l1_put32('h430, 32'sd127);
    l1_put32('h434, 32'd0);
    l1_put32('h438, 32'd0);
    l1_put32('h43c, 32'd0);
    setup_fp_task(
      NPU_COMPLEX_ADD_RESCALE, 32'd12,
      64'h500, 64'h510, 64'd0, 64'h520, 32'd4,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9055);
    put32('h40, 32'd2);
    put32('h50, 32'd4);
    put32('h54, 32'd0);
    put32('h5c, 32'd4);
    put64('ha0, 64'h400);
    put8('had, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 8)
      $fatal(1, "complex QADD progress %0d expected 8", done_progress);
    if ($signed(l1.mem['h520]) != -1 ||
        $signed(l1.mem['h521]) != 25 ||
        $signed(l1.mem['h522]) != 59 ||
        $signed(l1.mem['h523]) != 127 ||
        $signed(l1.mem['h524]) != -21 ||
        $signed(l1.mem['h525]) != 19 ||
        $signed(l1.mem['h526]) != 119 ||
        $signed(l1.mem['h527]) != 127)
      $fatal(
        1,
        "complex QADD result mismatch: %0d %0d %0d %0d %0d %0d %0d %0d",
        $signed(l1.mem['h520]), $signed(l1.mem['h521]),
        $signed(l1.mem['h522]), $signed(l1.mem['h523]),
        $signed(l1.mem['h524]), $signed(l1.mem['h525]),
        $signed(l1.mem['h526]), $signed(l1.mem['h527])
      );

    l1_put32('h600, 32'h314c_4d51);
    l1_put32('h604, 32'sd0);
    l1_put32('h608, 32'sd0);
    l1_put32('h60c, 32'sd0);
    l1_put32('h610, 32'sd1610612736);
    l1_put32('h614, 32'sd1);
    l1_put32('h618, -32'sd128);
    l1_put32('h61c, 32'sd127);
    l1_put32('h620, 32'd0);
    l1_put32('h624, 32'd0);
    l1_put32('h628, 32'd0);
    l1_put32('h62c, 32'd0);
    l1_put32('h630, 32'd0);
    l1_put32('h634, 32'd0);
    l1_put32('h638, 32'd0);
    l1_put32('h63c, 32'd0);
    setup_fp_task(
      NPU_COMPLEX_MUL_RESCALE, 32'd13,
      64'h500, 64'h510, 64'd0, 64'h5b0, 32'd4,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9055);
    put32('h40, 32'd2);
    put32('h50, 32'd4);
    put32('h54, 32'd0);
    put32('h5c, 32'd4);
    put64('ha0, 64'h600);
    put8('had, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 8)
      $fatal(1, "complex QMUL progress %0d expected 8", done_progress);
    if ($signed(l1.mem['h5b0]) != -128 ||
        $signed(l1.mem['h5b1]) != 45 ||
        $signed(l1.mem['h5b2]) != 127 ||
        $signed(l1.mem['h5b3]) != 127 ||
        $signed(l1.mem['h5b4]) != -128 ||
        $signed(l1.mem['h5b5]) != 0 ||
        $signed(l1.mem['h5b6]) != 127 ||
        $signed(l1.mem['h5b7]) != 127)
      $fatal(
        1,
        "complex QMUL result mismatch: %0d %0d %0d %0d %0d %0d %0d %0d",
        $signed(l1.mem['h5b0]), $signed(l1.mem['h5b1]),
        $signed(l1.mem['h5b2]), $signed(l1.mem['h5b3]),
        $signed(l1.mem['h5b4]), $signed(l1.mem['h5b5]),
        $signed(l1.mem['h5b6]), $signed(l1.mem['h5b7])
      );

    l1_put32('h700, -32'sd20);
    l1_put32('h704, -32'sd5);
    l1_put32('h708, -32'sd1);
    l1_put32('h70c, 32'sd0);
    l1_put32('h710, 32'sd1);
    l1_put32('h714, 32'sd5);
    l1_put32('h718, 32'sd20);
    l1_put32('h71c, 32'sh7fff_ffff);
    l1_put32('h640, 32'h3151_5251);
    l1_put32('h644, -32'sd3);
    l1_put32('h648, 32'sd1073741824);
    l1_put32('h64c, 32'sd0);
    l1_put32('h650, -32'sd10);
    l1_put32('h654, 32'sd10);
    l1_put32('h658, 32'd0);
    l1_put32('h65c, 32'd0);
    l1_put32('h660, 32'd0);
    l1_put32('h664, 32'd0);
    l1_put32('h668, 32'd0);
    l1_put32('h66c, 32'd0);
    l1_put32('h670, 32'd0);
    l1_put32('h674, 32'd0);
    l1_put32('h678, 32'd0);
    l1_put32('h67c, 32'd0);
    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h700, 64'd0, 64'd0, 64'h5c0, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9042);
    put32('h50, 32'd32);
    put32('h5c, 32'd8);
    put64('ha0, 64'h640);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 8)
      $fatal(1, "complex REQUANTIZE progress %0d expected 8", done_progress);
    if ($signed(l1.mem['h5c0]) != -10 ||
        $signed(l1.mem['h5c1]) != -5 ||
        $signed(l1.mem['h5c2]) != -3 ||
        $signed(l1.mem['h5c3]) != -3 ||
        $signed(l1.mem['h5c4]) != -2 ||
        $signed(l1.mem['h5c5]) != 0 ||
        $signed(l1.mem['h5c6]) != 7 ||
        $signed(l1.mem['h5c7]) != 10)
      $fatal(
        1,
        "complex REQUANTIZE result mismatch: %0d %0d %0d %0d %0d %0d %0d %0d",
        $signed(l1.mem['h5c0]), $signed(l1.mem['h5c1]),
        $signed(l1.mem['h5c2]), $signed(l1.mem['h5c3]),
        $signed(l1.mem['h5c4]), $signed(l1.mem['h5c5]),
        $signed(l1.mem['h5c6]), $signed(l1.mem['h5c7])
      );

    for (round_index = 0; round_index < 16;
         round_index = round_index + 1)
      l1.mem['h620 + round_index] = 8'ha5;
    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h700, 64'd0, 64'd0, 64'h620, 32'd8,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0002_9042);
    put32('h50, 32'd32);
    put32('h5c, 32'd16);
    put64('ha0, 64'h640);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h620]) != -10 ||
        $signed(l1.mem['h621]) != -5 ||
        $signed(l1.mem['h622]) != -3 ||
        $signed(l1.mem['h623]) != -3 ||
        $signed(l1.mem['h628]) != -2 ||
        $signed(l1.mem['h629]) != 0 ||
        $signed(l1.mem['h62a]) != 7 ||
        $signed(l1.mem['h62b]) != 10)
      $fatal(1, "complex compact-A REQUANTIZE result mismatch");
    for (round_index = 4; round_index < 8;
         round_index = round_index + 1) begin
      if (l1.mem['h620 + round_index] != 8'ha5 ||
          l1.mem['h628 + round_index] != 8'ha5)
        $fatal(1, "compact-A REQUANTIZE overwrote padding");
    end

    for (int shift_case = 0; shift_case <= 31; shift_case++) begin
      for (int item = 0; item < 8; item++)
        l1_put32('h700 + item * 4, Q31_INPUT[item]);
      l1_put32('h644, -32'sd7);
      l1_put32('h648, 32'h6000_0000);
      l1_put32('h64c, -shift_case);
      l1_put32('h650, -32'sd32768);
      l1_put32('h654, 32'sd32767);
      setup_fp_task(
        NPU_COMPLEX_REQUANTIZE, 32'd14,
        64'h700, 64'd0, 64'd0, 64'h5e0, 32'd8,
        32'd0, 32'd0, 32'd0, 32'd0, 32'd0
      );
      put32('h38, 32'h0000_90c2);
      put32('h50, 32'd32);
      put32('h5c, 32'd16);
      put64('ha0, 64'h640);
      submit_and_expect(NPU_STATUS_SUCCESS);
      for (int item = 0; item < 8; item++)
        if ({l1.mem['h5e1 + item*2], l1.mem['h5e0 + item*2]} !=
            Q31_EXPECTED[shift_case*8 + item])
          $fatal(1, "Q31 shift=%0d input=%0d mismatch", shift_case, item);
    end

    l1.mem['h530] = 8'sd2;
    l1.mem['h531] = 8'sd6;
    l1.mem['h532] = 8'sd10;
    l1.mem['h533] = 8'sd14;
    l1.mem['h534] = 8'sd18;
    l1_put32('h440, 32'h3154_4151);
    l1_put32('h444, 32'h3f00_0000);
    l1_put32('h448, 32'h3c00_0000);
    l1_put32('h44c, 32'sd10);
    l1_put32('h450, -32'sd64);
    l1_put32('h454, 32'hc180_0000);
    l1_put32('h458, 32'h4180_0000);
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd0,
      64'h530, 64'd0, 64'd0, 64'h540, 32'd5,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('h94, 32'd0);
    put32('h98, 32'd0);
    put64('ha0, 64'h440);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 5)
      $fatal(1, "complex QACT progress %0d expected 5", done_progress);
    if ($signed(l1.mem['h540]) != -62 ||
        $signed(l1.mem['h541]) != -49 ||
        $signed(l1.mem['h542]) != 0 ||
        $signed(l1.mem['h543]) != 49 ||
        $signed(l1.mem['h544]) != 62)
      $fatal(
        1,
        "complex QACT result mismatch: %0d %0d %0d %0d %0d",
        $signed(l1.mem['h540]), $signed(l1.mem['h541]),
        $signed(l1.mem['h542]), $signed(l1.mem['h543]),
        $signed(l1.mem['h544])
      );

    // The static LFM decode path uses one 256-element INT8 SiLU tile.  Its
    // element throughput must be measured independently from DMA/MIF traffic:
    // this test drives the supported quantized ABI and verifies all repeated input
    // lanes produce the same output value.
    for (round_index = 0; round_index < 256;
         round_index = round_index + 1) begin
      case (round_index % 5)
        0: l1.mem['h7000 + round_index] = 8'sd2;
        1: l1.mem['h7000 + round_index] = 8'sd6;
        2: l1.mem['h7000 + round_index] = 8'sd10;
        3: l1.mem['h7000 + round_index] = 8'sd14;
        default: l1.mem['h7000 + round_index] = 8'sd18;
      endcase
    end
    l1_put32('h7400, 32'h3154_4151);
    l1_put32('h7404, 32'h3f00_0000);
    l1_put32('h7408, 32'h3c00_0000);
    l1_put32('h740c, 32'sd10);
    l1_put32('h7410, -32'sd64);
    l1_put32('h7414, 32'hc180_0000);
    l1_put32('h7418, 32'h4180_0000);
    for (round_index = 7; round_index < 16;
         round_index = round_index + 1)
      l1_put32('h7400 + round_index * 4, 32'd0);
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd3,
      64'h7000, 64'd0, 64'd0, 64'h7200, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('h94, 32'd0);
    put32('h98, 32'd0);
    put64('ha0, 64'h7400);
    submit_and_measure(NPU_STATUS_SUCCESS, qact256_cycles);
    if (done_progress != 256)
      $fatal(1, "complex QACT SiLU-256 progress %0d expected 256",
             done_progress);
    if ($signed(l1.mem['h7200]) != -73 ||
        $signed(l1.mem['h7201]) != -95 ||
        $signed(l1.mem['h7202]) != -64 ||
        $signed(l1.mem['h7203]) != 127 ||
        $signed(l1.mem['h7204]) != 127)
      $fatal(1, "complex QACT SiLU-256 golden prefix mismatch");
    for (round_index = 5; round_index < 256;
         round_index = round_index + 1)
      if (l1.mem['h7200 + round_index] !=
          l1.mem['h7200 + (round_index % 5)])
        $fatal(1, "complex QACT SiLU-256 periodic output mismatch at %0d",
               round_index);
    $display(
      "COMPLEX_QACT_SILU_INT8_256 cycles=%0d outputs=%0d,%0d,%0d,%0d,%0d",
      qact256_cycles,
      $signed(l1.mem['h7200]), $signed(l1.mem['h7201]),
      $signed(l1.mem['h7202]), $signed(l1.mem['h7203]),
      $signed(l1.mem['h7204])
    );

    // Exhaustively preserve legacy RTL semantics before enabling the static
    // QLT1 cache.  Raw byte 0 maps to signed -128 and raw byte 255 maps to
    // +127, so this catches both table-index ordering and zero-point errors.
    for (round_index = 0; round_index < 256;
         round_index = round_index + 1)
      l1.mem['h7800 + round_index] = round_index[7:0];
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd3,
      64'h7800, 64'd0, 64'd0, 64'h7a00, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('h94, 32'd0);
    put32('h98, 32'd0);
    put64('ha0, 64'h7400);
    submit_and_measure(NPU_STATUS_SUCCESS, qact256_cycles);
    if (done_progress != 256)
      $fatal(1, "complex raw-domain QACT progress %0d expected 256",
             done_progress);

    // QLT1 requests a table built from the exact legacy math sequence once
    // for this static record.  The first launch includes that build; the
    // second launch proves the per-layer table cache is reused.
    l1_put32('h7400, 32'h3154_4c51);
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd3,
      64'h7800, 64'd0, 64'd0, 64'h7c00, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('h94, 32'd0);
    put32('h98, 32'd0);
    put64('ha0, 64'h7400);
    submit_and_measure(NPU_STATUS_SUCCESS, qact_lut_build_cycles);
    if (done_progress != 256)
      $fatal(1, "complex QLT1 build progress %0d expected 256",
             done_progress);
    for (round_index = 0; round_index < 256;
         round_index = round_index + 1)
      if (l1.mem['h7c00 + round_index] != l1.mem['h7a00 + round_index])
        $fatal(1,
          "complex QLT1 table mismatch at raw byte %0d legacy=%0d lut=%0d",
          round_index,
          $signed(l1.mem['h7a00 + round_index]),
          $signed(l1.mem['h7c00 + round_index]));

    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd26,
      64'h7800, 64'd0, 64'd0, 64'h7e00, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('h94, 32'd0);
    put32('h98, 32'd0);
    put64('ha0, 64'h7400);
    submit_and_measure(NPU_STATUS_SUCCESS, qact_lut_hit_cycles);
    if (done_progress != 256)
      $fatal(1, "complex QLT1 hit progress %0d expected 256",
             done_progress);
    for (round_index = 0; round_index < 256;
         round_index = round_index + 1)
      if (l1.mem['h7e00 + round_index] != l1.mem['h7a00 + round_index])
        $fatal(1, "complex QLT1 cache mismatch at raw byte %0d", round_index);
    if (qact_lut_hit_cycles >= qact256_cycles / 8)
      $fatal(1, "complex QLT1 hit latency %0d did not beat legacy %0d",
             qact_lut_hit_cycles, qact256_cycles);
    $display(
      "COMPLEX_QACT_LUT_INT8_256 legacy=%0d build=%0d hit=%0d",
      qact256_cycles, qact_lut_build_cycles, qact_lut_hit_cycles
    );

    // A compiler-provided table uses QLT1 word 7 as its aligned L1 base.
    // Change one numeric key field so this launch cannot reuse the table
    // built above, then compare the preloaded table against a fresh legacy
    // reference for every signed INT8 input code.
    for (round_index = 0; round_index < 16;
         round_index = round_index + 1)
      l1_put32('h7500 + round_index * 4, 32'd0);
    l1_put32('h7500, 32'h3154_4151);
    l1_put32('h7504, 32'h3f00_0000);
    l1_put32('h7508, 32'h3c00_0000);
    l1_put32('h750c, 32'sd10);
    l1_put32('h7510, -32'sd64);
    l1_put32('h7514, 32'hc180_0000);
    l1_put32('h7518, 32'h40f0_0000);
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd3,
      64'h7800, 64'd0, 64'd0, 64'h8000, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('h94, 32'd0);
    put32('h98, 32'd0);
    put64('ha0, 64'h7500);
    submit_and_measure(NPU_STATUS_SUCCESS, qact256_cycles);
    for (round_index = 0; round_index < 256;
         round_index = round_index + 1)
      l1.mem['h8200 + round_index] =
        l1.mem['h8000 + (round_index ^ 32'h0000_0080)];
    l1_put32('h7500, 32'h3154_4c51);
    l1_put32('h751c, 32'h0000_8200);
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd26,
      64'h7800, 64'd0, 64'd0, 64'h8400, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('h94, 32'd0);
    put32('h98, 32'd0);
    put64('ha0, 64'h7500);
    submit_and_measure(NPU_STATUS_SUCCESS, qact_lut_static_cycles);
    for (round_index = 0; round_index < 256;
         round_index = round_index + 1)
      if (l1.mem['h8400 + round_index] != l1.mem['h8000 + round_index])
        $fatal(1, "complex static QLT1 mismatch at raw byte %0d",
               round_index);
    if (qact_lut_static_cycles >= qact_lut_build_cycles / 8)
      $fatal(1, "complex static QLT1 latency %0d did not beat build %0d",
             qact_lut_static_cycles, qact_lut_build_cycles);
    $display("COMPLEX_QACT_STATIC_LUT_INT8_256 cycles=%0d",
             qact_lut_static_cycles);

    // QLT1 caches the quantized output, including its rounding result.  A
    // non-RNE descriptor must be rejected rather than reusing the RNE table.
    setup_fp_task(
      NPU_COMPLEX_ACT, 32'd3,
      64'h7800, 64'd0, 64'd0, 64'h7e00, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9455);
    put32('h94, 32'd0);
    put32('h98, 32'd0);
    put64('ha0, 64'h7400);
    submit_and_expect_fault(NPU_STATUS_BAD_DESC, 48'h0000_0000_7400);

    l1.mem['h550] = -8'sd7;
    l1.mem['h551] = -8'sd7;
    l1.mem['h552] = -8'sd7;
    l1.mem['h553] = -8'sd7;
    l1_put32('h480, 32'h314d_5351);
    l1_put32('h484, 32'h3e99_999a);
    l1_put32('h488, 32'h3b80_0000);
    l1_put32('h48c, -32'sd7);
    l1_put32('h490, -32'sd128);
    setup_fp_task(
      NPU_COMPLEX_SOFTMAX, 32'd4,
      64'h550, 64'd0, 64'd0, 64'h560, 32'd4,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('hb0, 32'd4);
    put64('ha0, 64'h480);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "complex QSOFTMAX progress %0d expected 4", done_progress);
    if ($signed(l1.mem['h560]) != -64 ||
        $signed(l1.mem['h561]) != -64 ||
        $signed(l1.mem['h562]) != -64 ||
        $signed(l1.mem['h563]) != -64)
      $fatal(
        1,
        "complex QSOFTMAX result mismatch: %0d %0d %0d %0d",
        $signed(l1.mem['h560]), $signed(l1.mem['h561]),
        $signed(l1.mem['h562]), $signed(l1.mem['h563])
      );

    // The same four logits are split across six instructions.  Reduction
    // commands retain only global max/sum state and do not write output.
    setup_fp_task(
      NPU_COMPLEX_SOFTMAX, 32'd4,
      64'h550, 64'd0, 64'd0, 64'h600, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('hb0, 32'd2);
    put64('ha0, 64'h480);
    put8('hac, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 0)
      $fatal(1, "complex sliced QSOFTMAX reduce0 partial wrote data");

    setup_fp_task(
      NPU_COMPLEX_SOFTMAX, 32'd4,
      64'h552, 64'd0, 64'd0, 64'h600, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put32('hb0, 32'd2);
    put64('ha0, 64'h480);
    put8('hac, 8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);

    put64('h08, 64'h550);
    put8('hac, 8'd3);
    submit_and_expect(NPU_STATUS_SUCCESS);
    put64('h08, 64'h552);
    put8('hac, 8'd4);
    submit_and_expect(NPU_STATUS_SUCCESS);

    put64('h08, 64'h550);
    put64('h20, 64'h600);
    put8('hac, 8'd5);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 2)
      $fatal(1, "complex sliced QSOFTMAX output partial progress");
    put64('h08, 64'h552);
    put64('h20, 64'h602);
    put8('hac, 8'd6);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h600]) != -64 ||
        $signed(l1.mem['h601]) != -64 ||
        $signed(l1.mem['h602]) != -64 ||
        $signed(l1.mem['h603]) != -64)
      $fatal(1, "complex sliced QSOFTMAX global result mismatch");

    // RMSNorm uses one global square-sum pass followed by replayed output
    // slices. Per-slice normalization would incorrectly produce 4,4,4,4.
    l1.mem['h610] = 8'sd1;
    l1.mem['h611] = 8'sd1;
    l1.mem['h612] = 8'sd2;
    l1.mem['h613] = 8'sd2;
    l1.mem['h620] = 8'sd1;
    l1.mem['h621] = 8'sd1;
    l1.mem['h622] = 8'sd1;
    l1.mem['h623] = 8'sd1;
    l1_put32('h500, 32'h314d_4e51);
    l1_put32('h504, 32'h3f80_0000);
    l1_put32('h508, 32'h3f80_0000);
    l1_put32('h50c, 32'd0);
    l1_put32('h510, 32'h3e80_0000);
    l1_put32('h514, 32'h38d1_b717);
    for (round_index = 6; round_index < 16;
         round_index = round_index + 1)
      l1_put32('h500 + round_index * 4, 32'd0);

    setup_fp_task(
      NPU_COMPLEX_NORM, 32'd6,
      64'h610, 64'h620, 64'd0, 64'h630, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put64('ha0, 64'h500);
    put8('hac, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    put64('h08, 64'h612);
    put64('h10, 64'h622);
    put8('hac, 8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);
    put64('h08, 64'h610);
    put64('h10, 64'h620);
    put64('h20, 64'h630);
    put8('hac, 8'd5);
    submit_and_expect(NPU_STATUS_SUCCESS);
    put64('h08, 64'h612);
    put64('h10, 64'h622);
    put64('h20, 64'h632);
    put8('hac, 8'd6);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h630]) != 3 ||
        $signed(l1.mem['h631]) != 3 ||
        $signed(l1.mem['h632]) != 5 ||
        $signed(l1.mem['h633]) != 5)
      $fatal(1, "complex sliced QRMSNORM global result mismatch");

    // Sliced INT16 RMSNorm replay must preserve the full signed source,
    // including -32768. The output scale 1/4 makes the independent oracle
    // [-5,-3,3,5], with all four outputs far from the INT16 clipping limits.
    l1_put16('h610, 16'h8000); l1_put16('h612, 16'hc000);
    l1_put16('h614, 16'h4000); l1_put16('h616, 16'h7fff);
    for (round_index = 0; round_index < 4; round_index++)
      l1_put16('h620 + round_index*2, 16'h7fff);
    l1_put32('h504, 32'h3800_0000);
    l1_put32('h508, 32'h3800_0000);
    setup_fp_task(NPU_COMPLEX_NORM, 32'd6,
      64'h610, 64'h620, 64'd0, 64'h630, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0);
    put32('h38, 32'h0001_9000 | (32'(NPU_DTYPE_INT16) << 6) |
          (32'(NPU_DTYPE_INT16) << 2) | 32'(NPU_DTYPE_INT16));
    put32('h50, 32'd4); put32('h5c, 32'd4);
    put64('ha0, 64'h500); put8('hac, 8'd1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    put64('h08, 64'h614); put64('h10, 64'h624); put8('hac, 8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);
    put64('h08, 64'h610); put64('h10, 64'h620);
    put64('h20, 64'h630); put8('hac, 8'd5);
    submit_and_expect(NPU_STATUS_SUCCESS);
    put64('h08, 64'h614); put64('h10, 64'h624);
    put64('h20, 64'h634); put8('hac, 8'd6);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed({l1.mem['h631], l1.mem['h630]}) != -5 ||
        $signed({l1.mem['h633], l1.mem['h632]}) != -3 ||
        $signed({l1.mem['h635], l1.mem['h634]}) != 3 ||
        $signed({l1.mem['h637], l1.mem['h636]}) != 5)
      $fatal(1, "INT16 norm cache sign/replay mismatch");
    $display("COMPLEX_NORM_INT16_CACHE_SIGN_PASS");

    l1.mem['h570] = 8'sd4;
    l1.mem['h571] = 8'sd6;
    l1.mem['h580] = 8'sd4;
    l1.mem['h581] = 8'sd4;
    l1.mem['h590] = -8'sd2;
    l1.mem['h591] = -8'sd2;
    l1_put32('h4c0, 32'h314d_4e51);
    l1_put32('h4c4, 32'h3f80_0000);
    l1_put32('h4c8, 32'h3f80_0000);
    l1_put32('h4cc, 32'h3f80_0000);
    l1_put32('h4d0, 32'h3f80_0000);
    l1_put32('h4d4, 32'h38d1_b717);
    l1_put32('h4d8, 32'sd5);
    l1_put32('h4dc, 32'sd3);
    l1_put32('h4e0, -32'sd2);
    l1_put32('h4e4, 32'sd10);
    l1_put32('h4e8, 32'd0);
    l1_put32('h4ec, 32'd0);
    l1_put32('h4f0, 32'd0);
    l1_put32('h4f4, 32'd0);
    l1_put32('h4f8, 32'd0);
    l1_put32('h4fc, 32'd0);
    setup_fp_task(
      NPU_COMPLEX_NORM, 32'd5,
      64'h570, 64'h580, 64'h590, 64'h5a0, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_9055);
    put64('ha0, 64'h4c0);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 2)
      $fatal(1, "complex QNORM progress %0d expected 2", done_progress);
    if ($signed(l1.mem['h5a0]) != 9 ||
        $signed(l1.mem['h5a1]) != 11)
      $fatal(
        1,
        "complex QNORM result mismatch: %0d %0d",
        $signed(l1.mem['h5a0]), $signed(l1.mem['h5a1])
      );

    l1.mem['h230] = 8'h01;
    setup_fp_task(
      NPU_COMPLEX_ADD_RESCALE, 32'd12,
      64'h230, 64'h240, 64'd0, 64'h2a0, 32'd1,
      32'h3f80_0000, 32'h3f80_0000,
      32'd0, 32'h3f80_0000, 32'd0
    );
    do @(posedge clk); while (!task_ready);
    @(negedge clk);
    done_ready = 1'b0;
    submit_and_expect(NPU_STATUS_SUCCESS);
    for (hold_index = 0; hold_index < 4;
         hold_index = hold_index + 1) begin
      @(posedge clk);
      if (!done_valid || done_status != NPU_STATUS_SUCCESS ||
          done_progress != 1 || task_ready)
        $fatal(1, "complex completion backpressure changed outputs");
    end
    if ($signed(l1.mem['h2a0]) != 1)
      $fatal(1, "complex backpressure result mismatch");
    @(negedge clk);
    done_ready = 1'b1;
    do @(posedge clk); while (!task_ready);

    // Descriptor-only GROUP_REQUANT DYNAMIC_A8.  absmax=127 and clip=1 make the
    // binary32 scale and reciprocal exactly 1, so the full two-pass stream,
    // shared FP lanes, RNE, packing and M4TS publication have exact goldens.
    l1_put32('h20000, 32'h42fe_0000); l1_put32('h20004, 32'hc2fe_0000);
    l1_put32('h20008, 32'h40a0_0000); l1_put32('h2000c, 32'hc0a0_0000);
    l1_put32('h20010, 32'h3f80_0000); l1_put32('h20014, 32'hbf80_0000);
    l1_put32('h20018, 32'h3f00_0000); l1_put32('h2001c, 32'hbf00_0000);
    l1_put32('h20020, 32'h4020_0000); l1_put32('h20024, 32'h4060_0000);
    l1_put32('h20028, 32'h42fd_0000); l1_put32('h2002c, 32'hc2fd_0000);
    l1_put32('h20030, 32'h0000_0000); l1_put32('h20034, 32'h8000_0000);
    l1_put32('h20038, 32'h4228_0000); l1_put32('h2003c, 32'hc228_0000);
    l1_put32('h20040, 32'h40e0_0000);
    l1_put32('h20044, 32'h7fc0_0000); // Odd-row padding is not consumed.
    l1_put32('h24000, 32'h5354_344d); l1_put32('h24004, 32'd2);
    l1_put32('h24008, 32'd0); l1_put32('h2400c, 32'd7);
    l1_put32('h24010, 32'hdead_beef); l1_put32('h24014, 32'h3f80_0000);
    for (int state_index = 'h24018; state_index < 'h24040;
         state_index++)
      l1.mem[state_index] = 8'ha5;
    for (int byte_index = 0; byte_index < 24; byte_index++)
      l1.mem['h25000 + byte_index] = 8'h5a;
    setup_fp_task(
      NPU_COMPLEX_DYNAMIC_A8, 32'd24,
      64'h20000, 64'h24000, 64'd0, 64'h25000, 32'd17,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_1046);
    put32('h50, 32'd72); put32('h54, 32'd64); put32('h5c, 32'd24);
    dynamic_ready_publish_count = 0;
    dynamic_monitor_enable = 1'b1;
    submit_and_expect(NPU_STATUS_SUCCESS);
    dynamic_monitor_enable = 1'b0;
    if (done_progress != 17 || dynamic_ready_publish_count != 1)
      $fatal(1, "DYNAMIC_A8 progress/publication mismatch %0d/%0d",
             done_progress, dynamic_ready_publish_count);
    if (l1_get32('h24008) !== 32'd1 || l1_get32('h2400c) !== 32'd7 ||
        l1_get32('h24010) !== 32'h3f80_0000 ||
        l1_get32('h24014) !== 32'h3f80_0000 ||
        l1_get32('h24018) !== 32'h4000_0000 ||
        l1.mem['h2401c] !== 8'd30 || l1.mem['h2401d] !== 8'd0 ||
        l1.mem['h2401e] !== 8'd0 || l1.mem['h2401f] !== 8'd0)
      $fatal(1, "DYNAMIC_A8 final M4TS header mismatch");
    for (int byte_index = 0; byte_index < 17; byte_index++)
      if (l1.mem['h25000 + byte_index] !==
          dynamic_expected_byte(byte_index))
        $fatal(1, "DYNAMIC_A8 byte %0d got %02x expected %02x",
               byte_index, l1.mem['h25000 + byte_index],
               dynamic_expected_byte(byte_index));
    for (int byte_index = 17; byte_index < 24; byte_index++)
      if (l1.mem['h25000 + byte_index] !== 8'h5a)
        $fatal(1, "DYNAMIC_A8 odd tail overwrote byte %0d", byte_index);

    // Function 25 fuses symmetric INT16 RMSNorm and Dynamic A8.  The common
    // inverse-RMS factor cancels from the codes, so this seven-element vector
    // checks a partial four-lane tail, product/max reduction, one fixed-point
    // scale, packing, and final M4TS publication.
    for (int rms_index = 0; rms_index < 8; rms_index++) begin
      case (rms_index)
        0: l1_put16('h21000 + rms_index * 2, 16'(1));
        1: l1_put16('h21000 + rms_index * 2, 16'(-2));
        2: l1_put16('h21000 + rms_index * 2, 16'(3));
        3: l1_put16('h21000 + rms_index * 2, 16'(-4));
        4: l1_put16('h21000 + rms_index * 2, 16'(5));
        5: l1_put16('h21000 + rms_index * 2, 16'(-6));
        6: l1_put16('h21000 + rms_index * 2, 16'(7));
        default: l1_put16('h21000 + rms_index * 2, 16'(-8));
      endcase
      l1_put16('h21100 + rms_index * 2, 16'd2);
      l1.mem['h21300 + rms_index] = 8'h5a;
    end
    l1_put32('h21200, 32'h5354_344d); l1_put32('h21204, 32'd2);
    l1_put32('h21208, 32'd0); l1_put32('h2120c, 32'd7);
    l1_put32('h21210, 32'hdead_beef); l1_put32('h21214, 32'h3f80_0000);
    for (int rms_state = 'h21218; rms_state < 'h21240; rms_state++)
      l1.mem[rms_state] = 8'ha5;
    for (int rms_param = 'h21240; rms_param < 'h21280; rms_param++)
      l1.mem[rms_param] = 8'd0;
    l1_put32('h21240, 32'h314d_4e51);
    l1_put32('h21244, 32'h3e00_0000); // residual scale 0.125
    l1_put32('h21248, 32'h3e80_0000); // gamma scale 0.25
    l1_put32('h21250, 32'h3f80_0000); // required positive output scale
    l1_put32('h21254, 32'h3727_c5ac); // epsilon 1e-5
    setup_fp_task(
      NPU_COMPLEX_DYNAMIC_A8, 32'd25,
      64'h21000, 64'h21100, 64'h21200, 64'h21300, 32'd7,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put64('h28, 64'h21240);
    put32('h38, 32'h0001_105f);
    put32('h50, 32'd16); put32('h54, 32'd16);
    put32('h58, 32'd64); put32('h5c, 32'd8);
    dynamic_ready_publish_count = 0;
    dynamic_monitor_enable = 1'b1;
    submit_and_measure(NPU_STATUS_SUCCESS, rms_a8_8_cycles);
    dynamic_monitor_enable = 1'b0;
    if (done_progress != 7 || dynamic_ready_publish_count != 1 ||
        l1_get32('h21208) !== 32'd1 || l1_get32('h2120c) !== 32'd7 ||
        l1_get32('h21210) == 0 || l1_get32('h21210) >= 32'h7f80_0000 ||
        l1_get32('h21218) == 0 || l1_get32('h21218) > 32'h7fff_ffff ||
        l1.mem['h2121c] == 0)
      $fatal(1, "RMS_A8 state/progress/publication mismatch");
    if ($signed(l1.mem['h21300]) != 18 ||
        $signed(l1.mem['h21301]) != -36 ||
        $signed(l1.mem['h21302]) != 54 ||
        $signed(l1.mem['h21303]) != -73 ||
        $signed(l1.mem['h21304]) != 91 ||
        $signed(l1.mem['h21305]) != -109 ||
        $signed(l1.mem['h21306]) != 127 ||
        l1.mem['h21307] != 8'h5a)
      $fatal(1, "RMS_A8 code vector mismatch");
    $display("COMPLEX_RMS_A8_INT16_7_TAIL cycles=%0d", rms_a8_8_cycles);

    // A static M4TS mode applies the compiler-provided output scale after
    // RMSNorm. Reusing the dynamic result scale must reproduce the same A8
    // codes and preserve STATIC_OUTPUT_SCALE when A8_READY is published.
    begin
      logic [31:0] dynamic_scale_bits;
      dynamic_scale_bits = l1_get32('h21210);
      l1_put32('h21208, 32'd2);
      l1_put32('h2120c, 32'd7);
      l1_put32('h21210, 32'hdead_beef);
      l1_put32('h21214, 32'h3f80_0000);
      l1_put32('h21250, dynamic_scale_bits);
      for (int rms_state = 'h21218; rms_state < 'h21240; rms_state++)
        l1.mem[rms_state] = 8'ha5;
      for (int rms_index = 0; rms_index < 8; rms_index++)
        l1.mem['h21300 + rms_index] = 8'h5a;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (done_progress != 7 || l1_get32('h21208) !== 32'd3 ||
          l1_get32('h21210) !== dynamic_scale_bits)
        $fatal(1, "RMS_A8 static output scale state mismatch");
      if ($signed(l1.mem['h21300]) != 18 ||
          $signed(l1.mem['h21301]) != -36 ||
          $signed(l1.mem['h21302]) != 54 ||
          $signed(l1.mem['h21303]) != -73 ||
          $signed(l1.mem['h21304]) != 91 ||
          $signed(l1.mem['h21305]) != -109 ||
          $signed(l1.mem['h21306]) != 127 ||
          l1.mem['h21307] != 8'h5a)
        $fatal(1, "RMS_A8 static output scale code mismatch");
    end

    // The Qwen2.5 hidden-width case is the throughput contract.  Uniform
    // positive codes also exercise every source beat, destination beat and
    // state publication without making the golden dependent on FP rounding.
    for (int rms_index = 0; rms_index < 896; rms_index++) begin
      l1_put16('h30000 + rms_index * 2, 16'd1);
      l1_put16('h31000 + rms_index * 2, 16'd1);
      l1.mem['h33000 + rms_index] = 8'h5a;
    end
    l1_put32('h32000, 32'h5354_344d); l1_put32('h32004, 32'd2);
    l1_put32('h32008, 32'd0); l1_put32('h3200c, 32'd7);
    l1_put32('h32010, 32'hdead_beef); l1_put32('h32014, 32'h3f80_0000);
    for (int rms_state = 'h32018; rms_state < 'h32040; rms_state++)
      l1.mem[rms_state] = 8'ha5;
    for (int rms_param = 'h32040; rms_param < 'h32080; rms_param++)
      l1.mem[rms_param] = 8'd0;
    l1_put32('h32040, 32'h314d_4e51);
    l1_put32('h32044, 32'h3e00_0000);
    l1_put32('h32048, 32'h3e80_0000);
    l1_put32('h32050, 32'h3f80_0000);
    l1_put32('h32054, 32'h3727_c5ac);
    setup_fp_task(
      NPU_COMPLEX_DYNAMIC_A8, 32'd25,
      64'h30000, 64'h31000, 64'h32000, 64'h33000, 32'd896,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put64('h28, 64'h32040);
    put32('h38, 32'h0001_105f);
    put32('h50, 32'd1792); put32('h54, 32'd1792);
    put32('h58, 32'd64); put32('h5c, 32'd896);
    submit_and_measure(NPU_STATUS_SUCCESS, rms_a8_896_cycles);
    if (done_progress != 896 || l1_get32('h32008) !== 32'd1)
      $fatal(1, "RMS_A8 K=896 state/progress mismatch");
    for (int rms_index = 0; rms_index < 896; rms_index++)
      if ($signed(l1.mem['h33000 + rms_index]) != 127)
        $fatal(1, "RMS_A8 K=896 code mismatch at %0d", rms_index);
    $display("COMPLEX_RMS_A8_INT16_896 cycles=%0d", rms_a8_896_cycles);

    // Fixed-source mode keeps the source INT8 row packed, scans and scales
    // eight lanes per 64-bit beat, and uses state+16 as source_scale until the
    // final A8_READY publication overwrites it.  Cover the deployment alpha
    // values, signed max=1/127/128, saturation, and +/-63.5 RNE ties.
    check_dynamic_int8(
      64'hff01_00ff_0100_ff01, 32'h3d00_0000, 32'h3f80_0000,
      64'h817f_0081_7f00_817f, 32'h3981_0204
    );
    check_dynamic_int8(
      64'h2000_ff01_c040_817f, 32'h3d00_0000, 32'h3f7a_e148,
      64'h2100_ff01_bf41_807f, 32'h3cfa_e147
    );
    check_dynamic_int8(
      64'h2000_ff01_c040_7f80, 32'h3d00_0000, 32'h3f73_3333,
      64'h2100_ff01_bd43_7f80, 32'h3cf5_1d6e
    );
    check_dynamic_int8(
      64'h00ff_0100_ff01_fe02, 32'h3d00_0000, 32'h3f80_0000,
      64'h00c0_4000_c040_817f, 32'h3a01_0204
    );

    // The dedicated validator deliberately exceeds the common Complex
    // length<=256 route.  Exercise its architectural K=4864 upper bound and
    // the exact all-zero scale floor state.
    for (int byte_index = 0; byte_index < 19456; byte_index++)
      l1.mem['h60000 + byte_index] = 8'd0;
    for (int byte_index = 0; byte_index < 4864; byte_index++)
      l1.mem['h80000 + byte_index] = 8'h5a;
    l1_put32('h70000, 32'h5354_344d); l1_put32('h70004, 32'd2);
    l1_put32('h70008, 32'd0); l1_put32('h7000c, 32'd38);
    l1_put32('h70010, 32'hdead_beef); l1_put32('h70014, 32'h3f80_0000);
    for (int byte_index = 'h70018; byte_index < 'h70040; byte_index++)
      l1.mem[byte_index] = 8'ha5;
    setup_fp_task(
      NPU_COMPLEX_DYNAMIC_A8, 32'd24,
      64'h60000, 64'h70000, 64'd0, 64'h80000, 32'd4864,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_1046);
    put32('h50, 32'd19456); put32('h54, 32'd64);
    put32('h5c, 32'd4864);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4864 || l1_get32('h70008) !== 32'd1 ||
        l1_get32('h7000c) !== 32'd38 ||
        l1_get32('h70010) !== 32'h3380_0000 ||
        l1_get32('h70014) !== 32'h3f80_0000 ||
        l1_get32('h70018) !== 32'h4000_0000 ||
        l1.mem['h7001c] !== 8'd54)
      $fatal(1, "DYNAMIC_A8 K=4864 zero-row state mismatch");
    for (int byte_index = 0; byte_index < 4864; byte_index++)
      if (l1.mem['h80000 + byte_index] !== 8'd0)
        $fatal(1, "DYNAMIC_A8 K=4864 byte %0d is not zero", byte_index);

    // A non-finite source fails closed after clearing stale A8_READY and
    // does not publish a new state or touch the destination.
    l1_put32('h20000, 32'h7fc0_0000); l1_put32('h20004, 32'h0000_0000);
    l1_put32('h24008, 32'd0); l1_put32('h2400c, 32'd7);
    l1_put32('h24014, 32'h3f80_0000);
    l1.mem['h25000] = 8'h5a;
    setup_fp_task(
      NPU_COMPLEX_DYNAMIC_A8, 32'd24,
      64'h20000, 64'h24000, 64'd0, 64'h25000, 32'd2,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0001_1046);
    put32('h50, 32'd8); put32('h54, 32'd64); put32('h5c, 32'd8);
    submit_and_expect_fault(NPU_STATUS_NUMERIC_EXCEPTION, 48'h20000);
    if (l1_get32('h24008) !== 32'd0 || l1.mem['h25000] !== 8'h5a)
      $fatal(1, "DYNAMIC_A8 numeric exception published or wrote A8");

    // Representative 256-element integer post-op latencies.  These are the
    // tile sizes emitted by the Qwen compiler and guard the CModel timing
    // contract against treating a scalar compatibility controller as an
    // eight-lane stream.
    for (int byte_index = 0; byte_index < 256; byte_index++) begin
      l1.mem['h30000 + byte_index] = byte_index[7:0];
      l1.mem['h30200 + byte_index] = 8'd1;
      l1.mem['h30400 + byte_index] = 8'ha5;
      l1.mem['h30600 + byte_index] = 8'ha5;
      l1.mem['h30800 + byte_index] = 8'ha5;
      l1_put32('h31000 + byte_index * 4, byte_index - 128);
    end

    l1_put32('h32000, 32'h3144_4151);
    l1_put32('h32004, 32'sd0);
    l1_put32('h32008, 32'sd0);
    l1_put32('h3200c, 32'sd0);
    l1_put32('h32010, 32'sd1073741824);
    l1_put32('h32014, 32'sd1073741824);
    l1_put32('h32018, 32'sd1073741824);
    l1_put32('h3201c, -32'sd1);
    l1_put32('h32020, 32'sd0);
    l1_put32('h32024, -32'sd16);
    l1_put32('h32028, 32'sd20);
    l1_put32('h3202c, -32'sd128);
    l1_put32('h32030, 32'sd127);
    for (int byte_index = 'h32034; byte_index < 'h32040; byte_index++)
      l1.mem[byte_index] = 8'd0;
    setup_fp_task(
      NPU_COMPLEX_ADD_RESCALE, 32'd12,
      64'h30000, 64'h30200, 64'd0, 64'h30400, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9055);
    put32('h50, 32'd256); put32('h54, 32'd256); put32('h5c, 32'd256);
    put64('ha0, 64'h32000);
    submit_and_measure(NPU_STATUS_SUCCESS, qadd256_cycles);
    if (done_progress != 256)
      $fatal(1, "complex QADD-256 progress %0d expected 256", done_progress);
    if ($signed(l1.mem['h30400]) != 4 ||
        $signed(l1.mem['h30401]) != 6 ||
        $signed(l1.mem['h3043f]) != 127 ||
        $signed(l1.mem['h3047f]) != 127 ||
        $signed(l1.mem['h30480]) != -128 ||
        $signed(l1.mem['h304fe]) != 0 ||
        $signed(l1.mem['h304ff]) != 2)
      $fatal(1, "packed QADD-256 result mismatch");
    $display("COMPLEX_QADD_INT8_256 cycles=%0d", qadd256_cycles);

    setup_fp_task(
      NPU_COMPLEX_ADD_RESCALE, 32'd12,
      64'h30000, 64'h30200, 64'd0, 64'h30400, 32'd128,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9055);
    put32('h50, 32'd128); put32('h54, 32'd128); put32('h5c, 32'd128);
    put64('ha0, 64'h32000);
    submit_and_measure(NPU_STATUS_SUCCESS, qadd128_cycles);
    $display("COMPLEX_QADD_INT8_128 cycles=%0d", qadd128_cycles);

    // Qwen residual ADD_RESCALE uses INT16 containers.  This verifies that
    // the packed stream preserves the Q31 contract while processing four
    // output values per 64-bit L1 beat.
    for (int lane = 0; lane < 256; lane++) begin
      l1_put16('h33000 + lane * 2, 16'(lane - 128));
      l1_put16('h33200 + lane * 2, 16'd1);
      l1_put16('h33400 + lane * 2, 16'ha5a5);
    end
    l1_put32('h33600, 32'h3144_4151);
    l1_put32('h33604, 32'sd0);
    l1_put32('h33608, 32'sd0);
    l1_put32('h3360c, 32'sd0);
    l1_put32('h33610, 32'sd1073741824);
    l1_put32('h33614, 32'sd1073741824);
    l1_put32('h33618, 32'sd1073741824);
    l1_put32('h3361c, -32'sd1);
    l1_put32('h33620, 32'sd0);
    l1_put32('h33624, -32'sd11);
    l1_put32('h33628, 32'sd15);
    l1_put32('h3362c, -32'sd32768);
    l1_put32('h33630, 32'sd32767);
    for (int byte_index = 'h33634; byte_index < 'h33640; byte_index++)
      l1.mem[byte_index] = 8'd0;
    setup_fp_task(
      NPU_COMPLEX_ADD_RESCALE, 32'd12,
      64'h33000, 64'h33200, 64'd0, 64'h33400, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_90cf);
    put32('h50, 32'd512); put32('h54, 32'd512); put32('h5c, 32'd512);
    put64('ha0, 64'h33600);
    submit_and_measure(NPU_STATUS_SUCCESS, qadd_int16_256_cycles);
    if (done_progress != 256 ||
        $signed({l1.mem['h33401], l1.mem['h33400]}) != -252 ||
        $signed({l1.mem['h33403], l1.mem['h33402]}) != -250 ||
        $signed({l1.mem['h3347f], l1.mem['h3347e]}) != -126 ||
        $signed({l1.mem['h334ff], l1.mem['h334fe]}) != 2 ||
        $signed({l1.mem['h33501], l1.mem['h33500]}) != 4 ||
        $signed({l1.mem['h335fd], l1.mem['h335fc]}) != 256 ||
        $signed({l1.mem['h335ff], l1.mem['h335fe]}) != 258)
      $fatal(1, "packed QADD INT16-256 result mismatch");
    $display("COMPLEX_QADD_INT16_256 cycles=%0d", qadd_int16_256_cycles);

    setup_fp_task(
      NPU_COMPLEX_ADD_RESCALE, 32'd12,
      64'h33000, 64'h33200, 64'd0, 64'h33400, 32'd128,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_90cf);
    put32('h50, 32'd256); put32('h54, 32'd256); put32('h5c, 32'd256);
    put64('ha0, 64'h33600);
    submit_and_measure(NPU_STATUS_SUCCESS, qadd_int16_128_cycles);
    $display("COMPLEX_QADD_INT16_128 cycles=%0d", qadd_int16_128_cycles);

    l1_put32('h32100, 32'h314c_4d51);
    l1_put32('h32104, 32'sd0);
    l1_put32('h32108, 32'sd0);
    l1_put32('h3210c, 32'sd0);
    l1_put32('h32110, 32'sd1610612736);
    l1_put32('h32114, 32'sd1);
    l1_put32('h32118, -32'sd128);
    l1_put32('h3211c, 32'sd127);
    for (int byte_index = 'h32120; byte_index < 'h32140; byte_index++)
      l1.mem[byte_index] = 8'd0;
    setup_fp_task(
      NPU_COMPLEX_MUL_RESCALE, 32'd13,
      64'h30000, 64'h30200, 64'd0, 64'h30600, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9055);
    put32('h50, 32'd256); put32('h54, 32'd256); put32('h5c, 32'd256);
    put64('ha0, 64'h32100);
    submit_and_measure(NPU_STATUS_SUCCESS, qmul256_cycles);
    if (done_progress != 256)
      $fatal(1, "complex QMUL-256 progress %0d expected 256", done_progress);
    if ($signed(l1.mem['h30600]) != 0 ||
        $signed(l1.mem['h30601]) != 2 ||
        $signed(l1.mem['h3063f]) != 95 ||
        $signed(l1.mem['h30640]) != 96 ||
        $signed(l1.mem['h3067f]) != 127 ||
        $signed(l1.mem['h30680]) != -128 ||
        $signed(l1.mem['h306fe]) != -3 ||
        $signed(l1.mem['h306ff]) != -1)
      $fatal(1, "packed QMUL-256 result mismatch");
    $display("COMPLEX_QMUL_INT8_256 cycles=%0d", qmul256_cycles);

    setup_fp_task(
      NPU_COMPLEX_MUL_RESCALE, 32'd13,
      64'h30000, 64'h30200, 64'd0, 64'h30600, 32'd128,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9055);
    put32('h50, 32'd128); put32('h54, 32'd128); put32('h5c, 32'd128);
    put64('ha0, 64'h32100);
    submit_and_measure(NPU_STATUS_SUCCESS, qmul128_cycles);
    $display("COMPLEX_QMUL_INT8_128 cycles=%0d", qmul128_cycles);

    l1_put32('h33800, 32'h314c_4d51);
    l1_put32('h33804, 32'sd0);
    l1_put32('h33808, 32'sd0);
    l1_put32('h3380c, 32'sd0);
    l1_put32('h33810, 32'sd1073741824);
    l1_put32('h33814, 32'sd0);
    l1_put32('h33818, -32'sd32768);
    l1_put32('h3381c, 32'sd32767);
    for (int byte_index = 'h33820; byte_index < 'h33840; byte_index++)
      l1.mem[byte_index] = 8'd0;
    setup_fp_task(
      NPU_COMPLEX_MUL_RESCALE, 32'd13,
      64'h33000, 64'h33200, 64'd0, 64'h33400, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_90cf);
    put32('h50, 32'd512); put32('h54, 32'd512); put32('h5c, 32'd512);
    put64('ha0, 64'h33800);
    submit_and_measure(NPU_STATUS_SUCCESS, qmul_int16_256_cycles);
    if (done_progress != 256 ||
        $signed({l1.mem['h33401], l1.mem['h33400]}) != -64 ||
        $signed({l1.mem['h335ff], l1.mem['h335fe]}) != 64)
      $fatal(1, "packed QMUL INT16-256 result mismatch");
    $display("COMPLEX_QMUL_INT16_256 cycles=%0d", qmul_int16_256_cycles);

    l1_put32('h32200, 32'h3151_5251);
    l1_put32('h32204, 32'sd0);
    l1_put32('h32208, 32'sd1073741824);
    l1_put32('h3220c, 32'sd0);
    l1_put32('h32210, -32'sd128);
    l1_put32('h32214, 32'sd127);
    for (int byte_index = 'h32218; byte_index < 'h32240; byte_index++)
      l1.mem[byte_index] = 8'd0;
    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h31000, 64'd0, 64'd0, 64'h30800, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9042);
    put32('h50, 32'd1024); put32('h5c, 32'd256);
    put64('ha0, 64'h32200);
    submit_and_measure(NPU_STATUS_SUCCESS, requant256_cycles);
    if (done_progress != 256)
      $fatal(1, "complex REQUANT-256 progress %0d expected 256", done_progress);
    if ($signed(l1.mem['h30800]) != -64 ||
        $signed(l1.mem['h30801]) != -63 ||
        $signed(l1.mem['h3083f]) != -32 ||
        $signed(l1.mem['h30840]) != -32 ||
        $signed(l1.mem['h3087f]) != 0 ||
        $signed(l1.mem['h30880]) != 0 ||
        $signed(l1.mem['h308fe]) != 63 ||
        $signed(l1.mem['h308ff]) != 64)
      $fatal(1, "packed REQUANT-256 result mismatch");
    $display("COMPLEX_REQUANT_INT32_INT8_256 cycles=%0d", requant256_cycles);

    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h31000, 64'd0, 64'd0, 64'h30800, 32'd128,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9042);
    put32('h50, 32'd512); put32('h5c, 32'd128);
    put64('ha0, 64'h32200);
    submit_and_measure(NPU_STATUS_SUCCESS, requant128_cycles);
    $display("COMPLEX_REQUANT_INT32_INT8_128 cycles=%0d", requant128_cycles);

    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h30000, 64'd0, 64'd0, 64'h30800, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9041);
    put32('h50, 32'd256); put32('h5c, 32'd256);
    put64('ha0, 64'h32200);
    submit_and_measure(NPU_STATUS_SUCCESS, requant_int8_int8_256_cycles);
    if (done_progress != 256 || $signed(l1.mem['h30800]) != 0 ||
        $signed(l1.mem['h30801]) != 1 ||
        $signed(l1.mem['h30880]) != -64 ||
        $signed(l1.mem['h308ff]) != 0)
      $fatal(1, "packed REQUANT INT8-to-INT8 result mismatch");
    $display("COMPLEX_REQUANT_INT8_INT8_256 cycles=%0d",
             requant_int8_int8_256_cycles);

    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h33000, 64'd0, 64'd0, 64'h30800, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_9043);
    put32('h50, 32'd512); put32('h5c, 32'd256);
    put64('ha0, 64'h32200);
    submit_and_measure(NPU_STATUS_SUCCESS, requant_int16_int8_256_cycles);
    if (done_progress != 256 || $signed(l1.mem['h30800]) != -64 ||
        $signed(l1.mem['h30801]) != -63 ||
        $signed(l1.mem['h308fe]) != 63 ||
        $signed(l1.mem['h308ff]) != 64)
      $fatal(1, "packed REQUANT INT16-to-INT8 result mismatch");
    $display("COMPLEX_REQUANT_INT16_INT8_256 cycles=%0d",
             requant_int16_int8_256_cycles);

    l1_put32('h33700, 32'h3151_5251);
    l1_put32('h33704, 32'sd0);
    l1_put32('h33708, 32'sd1073741824);
    l1_put32('h3370c, 32'sd0);
    l1_put32('h33710, -32'sd32768);
    l1_put32('h33714, 32'sd32767);
    for (int byte_index = 'h33718; byte_index < 'h33740; byte_index++)
      l1.mem[byte_index] = 8'd0;
    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h33000, 64'd0, 64'd0, 64'h33400, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_90c3);
    put32('h50, 32'd512); put32('h5c, 32'd512);
    put64('ha0, 64'h33700);
    submit_and_measure(NPU_STATUS_SUCCESS, requant_int16_int16_256_cycles);
    if (done_progress != 256 ||
        $signed({l1.mem['h33401], l1.mem['h33400]}) != -64 ||
        $signed({l1.mem['h33403], l1.mem['h33402]}) != -63 ||
        $signed({l1.mem['h335fd], l1.mem['h335fc]}) != 63 ||
        $signed({l1.mem['h335ff], l1.mem['h335fe]}) != 64)
      $fatal(1, "packed REQUANT INT16-to-INT16 result mismatch");
    $display("COMPLEX_REQUANT_INT16_INT16_256 cycles=%0d",
             requant_int16_int16_256_cycles);

    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h33000, 64'd0, 64'd0, 64'h33000, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_90c3);
    put32('h50, 32'd512); put32('h5c, 32'd512);
    put64('ha0, 64'h33700);
    submit_and_measure(
      NPU_STATUS_SUCCESS, requant_int16_int16_inplace_256_cycles
    );
    if (done_progress != 256 ||
        $signed({l1.mem['h33001], l1.mem['h33000]}) != -64 ||
        $signed({l1.mem['h33003], l1.mem['h33002]}) != -63 ||
        $signed({l1.mem['h331fd], l1.mem['h331fc]}) != 63 ||
        $signed({l1.mem['h331ff], l1.mem['h331fe]}) != 64)
      $fatal(1, "packed in-place REQUANT INT16-to-INT16 result mismatch");
    if (!$test$plusargs("stall") && requant_int16_int16_inplace_256_cycles !=
        requant_int16_int16_256_cycles)
      $fatal(1, "in-place REQUANT did not use packed stream: %0d != %0d",
             requant_int16_int16_inplace_256_cycles,
             requant_int16_int16_256_cycles);
    $display("COMPLEX_REQUANT_INT16_INT16_INPLACE_256 cycles=%0d",
             requant_int16_int16_inplace_256_cycles);

    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h30000, 64'd0, 64'd0, 64'h33400, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_90c1);
    put32('h50, 32'd256); put32('h5c, 32'd512);
    put64('ha0, 64'h33700);
    submit_and_measure(NPU_STATUS_SUCCESS, requant_int8_int16_256_cycles);
    if (done_progress != 256 ||
        $signed({l1.mem['h33401], l1.mem['h33400]}) != 0 ||
        $signed({l1.mem['h33403], l1.mem['h33402]}) != 1 ||
        $signed({l1.mem['h3347f], l1.mem['h3347e]}) != 32 ||
        $signed({l1.mem['h334ff], l1.mem['h334fe]}) != 64 ||
        $signed({l1.mem['h33501], l1.mem['h33500]}) != -64)
      $fatal(1, "packed REQUANT INT8-to-INT16 result mismatch");
    $display("COMPLEX_REQUANT_INT8_INT16_256 cycles=%0d",
             requant_int8_int16_256_cycles);

    setup_fp_task(
      NPU_COMPLEX_REQUANTIZE, 32'd14,
      64'h31000, 64'd0, 64'd0, 64'h33400, 32'd256,
      32'd0, 32'd0, 32'd0, 32'd0, 32'd0
    );
    put32('h38, 32'h0000_90c2);
    put32('h50, 32'd1024); put32('h5c, 32'd512);
    put64('ha0, 64'h33700);
    submit_and_measure(NPU_STATUS_SUCCESS, requant_int32_int16_256_cycles);
    if (done_progress != 256 ||
        $signed({l1.mem['h33401], l1.mem['h33400]}) != -64 ||
        $signed({l1.mem['h335ff], l1.mem['h335fe]}) != 64)
      $fatal(1, "packed REQUANT INT32-to-INT16 result mismatch");
    $display("COMPLEX_REQUANT_INT32_INT16_256 cycles=%0d",
             requant_int32_int16_256_cycles);

`ifdef COMPLEX_PIPELINED_TEST
    check_long_mixed();
`endif
    `include "npu_complex_function_contract_cases.svh"
    `include "tb_npu_hardware_float_reference_cases.svh"
    $display("tb_npu_complex_engine PASS");
    $finish;
  end

  initial begin
    // The exhaustive legacy/QLT1 equivalence run contains three additional
    // 256-element SiLU launches, including one cache population pass.
    repeat (20) #1ms;
    $fatal(1, "tb_npu_complex_engine global timeout");
  end
endmodule
