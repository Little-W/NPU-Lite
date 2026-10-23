module tb_npu_dma_engine #(parameter bit ENABLE_CONVERT=1'b1, parameter bit MEMORY_STALL=1'b0);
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
  logic memory_read_ready,memory_write_ready;
  integer memory_phase_q;
  wire read_allow=!MEMORY_STALL || memory_phase_q%11>=3;
  wire write_allow=!MEMORY_STALL || memory_phase_q%97>=48;
  assign l1_req_ready=memory_read_ready && read_allow;
  assign l1_copy_write_req_ready=memory_write_ready && write_allow;
  always @(posedge clk)
    if(!reset_n || (task_valid && task_ready))memory_phase_q<=0;
    else memory_phase_q<=memory_phase_q+1;
  logic l1_copy_write_req_valid;
  logic l1_copy_write_req_ready;
  logic [20:0] l1_copy_write_req_addr;
  logic [63:0] l1_copy_write_req_data;
  logic [7:0] l1_copy_write_req_strb;
  logic l1_copy_write_rsp_valid;
  logic l1_copy_write_rsp_ready;
  logic [2:0] l1_copy_write_rsp_status;

  logic mif_req_valid;
  logic mif_req_ready;
  logic mif_req_write;
  logic [47:0] mif_req_addr;
  logic [63:0] mif_req_wdata;
  logic [7:0] mif_req_wstrb;
  logic [7:0] mif_req_burst_len;
  logic mif_rsp_valid;
  logic mif_rsp_ready;
  logic [63:0] mif_rsp_rdata;
  logic [2:0] mif_rsp_status;
  logic [63:0] s_axis_eth_rx_tdata;
  logic [7:0] s_axis_eth_rx_tkeep;
  logic s_axis_eth_rx_tlast;
  logic s_axis_eth_rx_tvalid;
  logic s_axis_eth_rx_tready;
  logic unused_external_axis_ready;
  logic unused_external_axis_active;
  logic unused_external_axis_done;
  logic unused_external_axis_protocol_error;
  logic unused_external_axis_bus_error;
  logic [2:0] unused_external_axis_bus_error_status;
  logic [47:0] unused_external_axis_fault_addr;
  longint unsigned cycle_count;
  longint unsigned transfer_start_cycle;
  longint unsigned burst16_cycles;
  longint unsigned burst64_cycles;
  longint unsigned burst256_cycles;

  localparam integer FAST_BURST_BENCH_BYTES = 8192;
  localparam integer MIF_TRACE_DEPTH = 64;
  logic mif_trace_clear;
  integer mif_read_trace_count;
  logic [47:0] mif_read_trace_addr [0:MIF_TRACE_DEPTH-1];
  logic [7:0] mif_read_trace_len [0:MIF_TRACE_DEPTH-1];
  logic l1_trace_clear;
  integer l1_read_trace_count;

  npu_dma_engine #(.ENABLE_L1_CONVERT_PIPELINE(ENABLE_CONVERT)) dut (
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
    .l1_copy_write_req_valid_o(l1_copy_write_req_valid),
    .l1_copy_write_req_ready_i(l1_copy_write_req_ready),
    .l1_copy_write_req_addr_o(l1_copy_write_req_addr),
    .l1_copy_write_req_data_o(l1_copy_write_req_data),
    .l1_copy_write_req_strb_o(l1_copy_write_req_strb),
    .l1_copy_write_rsp_valid_i(l1_copy_write_rsp_valid),
    .l1_copy_write_rsp_ready_o(l1_copy_write_rsp_ready),
    .l1_copy_write_rsp_status_i(l1_copy_write_rsp_status),
    .mif_req_valid_o(mif_req_valid),
    .mif_req_ready_i(mif_req_ready),
    .mif_req_write_o(mif_req_write),
    .mif_req_addr_o(mif_req_addr),
    .mif_req_wdata_o(mif_req_wdata),
    .mif_req_wstrb_o(mif_req_wstrb),
    .mif_req_burst_len_o(mif_req_burst_len),
    .mif_rsp_valid_i(mif_rsp_valid),
    .mif_rsp_ready_o(mif_rsp_ready),
    .mif_rsp_rdata_i(mif_rsp_rdata),
    .mif_rsp_status_i(mif_rsp_status),
    .s_axis_eth_rx_tdata_i(s_axis_eth_rx_tdata),
    .s_axis_eth_rx_tkeep_i(s_axis_eth_rx_tkeep),
    .s_axis_eth_rx_tlast_i(s_axis_eth_rx_tlast),
    .s_axis_eth_rx_tvalid_i(s_axis_eth_rx_tvalid),
    .s_axis_eth_rx_tready_o(s_axis_eth_rx_tready),
    .external_axis_start_i(1'b0),
    .external_axis_dst_addr_i(48'd0),
    .external_axis_byte_count_i(21'd0),
    .external_axis_ready_o(unused_external_axis_ready),
    .external_axis_active_o(unused_external_axis_active),
    .external_axis_done_o(unused_external_axis_done),
    .external_axis_protocol_error_o(unused_external_axis_protocol_error),
    .external_axis_bus_error_o(unused_external_axis_bus_error),
    .external_axis_bus_error_status_o(unused_external_axis_bus_error_status),
    .external_axis_fault_addr_o(unused_external_axis_fault_addr)
  );

  npu_single_beat_memory_model #(
    .ADDR_W(21),
    .MEM_BYTES(32768),
    .ENABLE_SECOND_WRITE_PORT(1'b1)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(l1_req_valid && read_allow),
    .req_ready_o(memory_read_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .req_burst_len_i(8'd0),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status),
    .write2_valid_i(l1_copy_write_req_valid && write_allow),
    .write2_ready_o(memory_write_ready),
    .write2_addr_i(l1_copy_write_req_addr),
    .write2_data_i(l1_copy_write_req_data),
    .write2_strb_i(l1_copy_write_req_strb),
    .write2_rsp_valid_o(l1_copy_write_rsp_valid),
    .write2_rsp_ready_i(l1_copy_write_rsp_ready),
    .write2_rsp_status_o(l1_copy_write_rsp_status)
  );

  npu_single_beat_memory_model #(
    .ADDR_W(48),
    .MEM_BYTES(32768),
    // Matches the closed-bank first-read (tRCD+tCL) and tCCD values used by
    // the SoC DDR simulation target.  This remains a DMA RTL unit bench:
    // the simple L1 model does not represent the full multi-bank L1 fabric.
    .READ_FIRST_RESPONSE_DELAY(12),
    .READ_INTERBEAT_DELAY(2)
  ) mif (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(mif_req_valid),
    .req_ready_o(mif_req_ready),
    .req_write_i(mif_req_write),
    .req_addr_i(mif_req_addr),
    .req_wdata_i(mif_req_wdata),
    .req_wstrb_i(mif_req_wstrb),
    .req_burst_len_i(mif_req_burst_len),
    .rsp_valid_o(mif_rsp_valid),
    .rsp_ready_i(mif_rsp_ready),
    .rsp_rdata_o(mif_rsp_rdata),
    .rsp_status_o(mif_rsp_status),
    .write2_valid_i(1'b0),
    .write2_ready_o(),
    .write2_addr_i(48'd0),
    .write2_data_i(64'd0),
    .write2_strb_i(8'd0),
    .write2_rsp_valid_o(),
    .write2_rsp_ready_i(1'b0),
    .write2_rsp_status_o()
  );

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n)
      cycle_count <= 0;
    else
      cycle_count <= cycle_count + 1;
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      mif_read_trace_count <= 0;
    end else if (mif_trace_clear) begin
      mif_read_trace_count <= 0;
    end else if (mif_req_valid && mif_req_ready && !mif_req_write) begin
      if (mif_read_trace_count < MIF_TRACE_DEPTH) begin
        mif_read_trace_addr[mif_read_trace_count] <= mif_req_addr;
        mif_read_trace_len[mif_read_trace_count] <= mif_req_burst_len;
      end
      mif_read_trace_count <= mif_read_trace_count + 1;
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n)
      l1_read_trace_count <= 0;
    else if (l1_trace_clear)
      l1_read_trace_count <= 0;
    else if (l1_req_valid && l1_req_ready && !l1_req_write)
      l1_read_trace_count <= l1_read_trace_count + 1;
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

  task automatic clear_mif_read_trace;
    begin
      @(negedge clk);
      mif_trace_clear = 1'b1;
      @(negedge clk);
      mif_trace_clear = 1'b0;
    end
  endtask

  task automatic clear_l1_read_trace;
    begin
      @(negedge clk);
      l1_trace_clear = 1'b1;
      @(negedge clk);
      l1_trace_clear = 1'b0;
    end
  endtask

  task automatic expect_uniform_mif_read_trace(
    input integer expected_count,
    input logic [7:0] expected_len,
    input logic [47:0] expected_first_addr,
    input logic [47:0] expected_step_bytes
  );
    integer index;
    logic [47:0] expected_addr;
    begin
      if (mif_read_trace_count != expected_count)
        $fatal(1, "MIF read count %0d expected %0d",
               mif_read_trace_count, expected_count);
      for (index = 0; index < expected_count; index = index + 1) begin
        expected_addr = expected_first_addr + index * expected_step_bytes;
        if (mif_read_trace_len[index] !== expected_len ||
            mif_read_trace_addr[index] !== expected_addr)
          $fatal(1,
                 "MIF read[%0d] addr=%012x len=%0d expected addr=%012x len=%0d",
                 index, mif_read_trace_addr[index], mif_read_trace_len[index],
                 expected_addr, expected_len);
      end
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
        $fatal(1, "dma task_ready timeout");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 50000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!done_valid)
        $fatal(1, "dma done timeout opcode=%02x state=%0d copy=%0d dp=%0d l1req=%0d/%0d rsp=%0d/%0d dstspace=%0d addr=%x reads=%0d/%0d writes=%0d/%0d data=%0d pending=%0d outstanding=%0d",
               opcode, dut.u_controller.state_q, dut.ctrl_l1_copy_mode,
               dut.dp_state, l1_req_valid, l1_req_ready,
               l1_rsp_valid, l1_rsp_ready, dut.dp_dst_space,
               l1_req_addr,
               dut.u_controller.u_l1_copy_pipeline.reads_issued_q,
               dut.u_controller.u_l1_copy_pipeline.total_beats_q,
               dut.u_controller.u_l1_copy_pipeline.writes_issued_q,
               dut.u_controller.u_l1_copy_pipeline.total_beats_q,
               {dut.u_controller.u_l1_copy_pipeline.fifo_s_ready,
                dut.u_controller.u_l1_copy_pipeline.fifo_m_valid},
               dut.u_controller.u_l1_copy_pipeline.reads_outstanding_q,
               dut.u_controller.u_l1_copy_pipeline.writes_outstanding_q);
      if (done_status !== expected_status)
        $fatal(1, "dma status %02x expected %02x",
               done_status, expected_status);
      if (done_fault_addr !== expected_fault_addr)
        $fatal(1, "dma fault address %012x expected %012x",
               done_fault_addr, expected_fault_addr);
    end
  endtask

  task automatic submit_and_expect(input logic [7:0] expected_status);
    submit_and_expect_fault(expected_status, 48'd0);
  endtask

  `include "tb/tb_npu_dma_l1_convert_cases.svh"

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    mif_trace_clear = 1'b0;
    l1_trace_clear = 1'b0;
    opcode = NPU_DMA_COPY_1D;
    command_id = 12'h201;
    desc = '0;
    s_axis_eth_rx_tdata = 64'd0;
    s_axis_eth_rx_tkeep = 8'd0;
    s_axis_eth_rx_tlast = 1'b0;
    s_axis_eth_rx_tvalid = 1'b0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    if (s_axis_eth_rx_tready !== 1'b0)
      $fatal(1, "DMA stream RX must remain back-pressured while idle");

    l1.mem['h100] = 8'h81;
    l1.mem['h101] = 8'h02;
    l1.mem['h102] = 8'h7f;
    l1.mem['h103] = 8'h55;

    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h100);
    put64('h20, 64'h200);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd4);
    put64('h98, 64'd4);
    put64('ha0, 64'd4);

    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "DMA progress %0d expected 4", done_progress);
    if (l1.mem['h200] != 8'h81 ||
        l1.mem['h201] != 8'h02 ||
        l1.mem['h202] != 8'h7f ||
        l1.mem['h203] != 8'h55)
      $fatal(1, "DMA COPY_1D data mismatch");

    /* Baseline for the aligned L1->L1 copy path.  The SoC profile shows
     * COPY_1D as the largest local-DMA no-request opcode, so retain a cycle
     * count here when changing its request pipeline. */
    for (int unsigned byte_index = 0; byte_index < 64; byte_index++) begin
      l1.mem['h1000 + byte_index] = 8'((byte_index * 29 + 7) & 'hff);
      l1.mem['h2000 + byte_index] = 8'hcc;
    end
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h1000);
    put64('h20, 64'h2000);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd2);
    put32('h48, 32'd64);
    put64('h98, 64'd64);
    put64('ha0, 64'd64);
    l1_trace_clear = 1'b1;
    @(negedge clk);
    l1_trace_clear = 1'b0;
    transfer_start_cycle = cycle_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    burst64_cycles = cycle_count - transfer_start_cycle;
    if (done_progress != 64 || l1_read_trace_count != 8)
      $fatal(1, "DMA aligned L1 COPY progress=%0d reads=%0d",
             done_progress, l1_read_trace_count);
    for (int unsigned byte_index = 0; byte_index < 64; byte_index++)
      if (l1.mem['h2000 + byte_index] !==
          8'((byte_index * 29 + 7) & 'hff))
        $fatal(1, "DMA aligned L1 COPY mismatch byte=%0d", byte_index);
    $display("TB_DMA_ALIGNED_L1_COPY bytes=64 cycles=%0d reads=%0d",
             burst64_cycles, l1_read_trace_count);

    /* Aligned L1 PACK segments can move eight bytes per DMA beat. */
    for (int unsigned byte_index = 0; byte_index < 96; byte_index++)
      l1.mem['h3000 + byte_index] = 8'((byte_index * 17 + 9) & 'hff);
    for (int unsigned byte_index = 0; byte_index < 64; byte_index++)
      l1.mem['h3400 + byte_index] = 8'haa;
    desc = '0;
    opcode = NPU_DMA_PACK;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h3000);
    put64('h20, 64'h3400);
    put32('h38, 32'h0000_00c3);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd4);
    put64('h98, 64'd96);
    put64('ha0, 64'd64);
    put16('ha8, 16'd4);
    put16('haa, 16'd16);
    put32('hac, 32'd24);
    transfer_start_cycle = cycle_count;
    clear_l1_read_trace();
    submit_and_expect(NPU_STATUS_SUCCESS);
    burst16_cycles = cycle_count - transfer_start_cycle;
    if (done_progress != 64 || l1_read_trace_count != 8 ||
        burst16_cycles > 120)
      $fatal(1, "DMA aligned PACK progress=%0d reads=%0d cycles=%0d",
             done_progress, l1_read_trace_count, burst16_cycles);
    $display("TB_DMA_ALIGNED_BYTE_PACK bytes=64 cycles=%0d l1_reads=%0d",
             burst16_cycles, l1_read_trace_count);
    for (int unsigned segment = 0; segment < 4; segment++) begin
      for (int unsigned byte_index = 0; byte_index < 16; byte_index++) begin
        if (l1.mem['h3400 + segment * 16 + byte_index] !==
            l1.mem['h3000 + segment * 24 + byte_index])
          $fatal(1, "DMA aligned PACK mismatch segment=%0d byte=%0d",
                 segment, byte_index);
      end
    end

    /* Misaligned addresses retain the byte-serial correctness fallback. */
    for (int unsigned byte_index = 0; byte_index < 96; byte_index++)
      l1.mem['h3901 + byte_index] = 8'((byte_index * 11 + 7) & 'hff);
    for (int unsigned byte_index = 0; byte_index < 64; byte_index++)
      l1.mem['h3a01 + byte_index] = 8'haa;
    desc = '0;
    opcode = NPU_DMA_PACK;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h3901);
    put64('h20, 64'h3a01);
    put32('h38, 32'h0000_00c3);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd4);
    put64('h98, 64'd96);
    put64('ha0, 64'd64);
    put16('ha8, 16'd4);
    put16('haa, 16'd16);
    put32('hac, 32'd24);
    transfer_start_cycle = cycle_count;
    clear_l1_read_trace();
    submit_and_expect(NPU_STATUS_SUCCESS);
    burst256_cycles = cycle_count - transfer_start_cycle;
    if (done_progress != 64 || l1_read_trace_count < 8 ||
        burst256_cycles < burst16_cycles * 2)
      $fatal(1, "DMA unaligned PACK progress=%0d reads=%0d cycles=%0d fast=%0d",
             done_progress, l1_read_trace_count, burst256_cycles,
             burst16_cycles);
    $display("TB_DMA_UNALIGNED_BYTE_PACK bytes=64 cycles=%0d l1_reads=%0d",
             burst256_cycles, l1_read_trace_count);
    for (int unsigned segment = 0; segment < 4; segment++) begin
      for (int unsigned byte_index = 0; byte_index < 16; byte_index++) begin
        if (l1.mem['h3a01 + segment * 16 + byte_index] !==
            l1.mem['h3901 + segment * 24 + byte_index])
          $fatal(1, "DMA unaligned PACK mismatch segment=%0d byte=%0d",
                 segment, byte_index);
      end
    end

    /* SPLIT uses the same fast beat in reverse while preserving row gaps. */
    for (int unsigned byte_index = 0; byte_index < 64; byte_index++)
      l1.mem['h3600 + byte_index] = 8'((byte_index * 23 + 5) & 'hff);
    for (int unsigned byte_index = 0; byte_index < 96; byte_index++)
      l1.mem['h3800 + byte_index] = 8'haa;
    desc = '0;
    opcode = NPU_DMA_SPLIT;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h3600);
    put64('h20, 64'h3800);
    put32('h38, 32'h0000_00c3);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd4);
    put64('h98, 64'd64);
    put64('ha0, 64'd96);
    put16('ha8, 16'd4);
    put16('haa, 16'd16);
    put32('hac, 32'd24);
    transfer_start_cycle = cycle_count;
    clear_l1_read_trace();
    submit_and_expect(NPU_STATUS_SUCCESS);
    burst16_cycles = cycle_count - transfer_start_cycle;
    if (done_progress != 64 || l1_read_trace_count != 8 ||
        burst16_cycles > 120)
      $fatal(1, "DMA aligned SPLIT progress=%0d reads=%0d cycles=%0d",
             done_progress, l1_read_trace_count, burst16_cycles);
    $display("TB_DMA_ALIGNED_BYTE_SPLIT bytes=64 cycles=%0d l1_reads=%0d",
             burst16_cycles, l1_read_trace_count);
    for (int unsigned segment = 0; segment < 4; segment++) begin
      for (int unsigned byte_index = 0; byte_index < 16; byte_index++) begin
        if (l1.mem['h3800 + segment * 24 + byte_index] !==
            l1.mem['h3600 + segment * 16 + byte_index])
          $fatal(1, "DMA aligned SPLIT mismatch segment=%0d byte=%0d",
                 segment, byte_index);
      end
      for (int unsigned byte_index = 16; byte_index < 24; byte_index++) begin
        if (l1.mem['h3800 + segment * 24 + byte_index] !== 8'haa)
          $fatal(1, "DMA aligned SPLIT overwrote padding segment=%0d byte=%0d",
                 segment, byte_index);
      end
    end

    // The byte-wide descriptor encodes the complete AXI4 range: LEN=255 is
    // legal and represents 256 beats without a separate sentinel encoding.
    put8('h44, 8'd255);

    l1.mem['h300] = 8'h02;
    l1.mem['h301] = 8'h00;
    l1.mem['h302] = 8'h00;
    l1.mem['h303] = 8'h00;
    l1.mem['h304] = 8'h00;
    l1.mem['h305] = 8'h00;
    l1.mem['h306] = 8'h00;
    l1.mem['h307] = 8'h00;
    for (int unsigned byte_index = 0;
         byte_index < 16; byte_index++) begin
      l1.mem['h380 + byte_index] = 8'hc0 + 8'(byte_index);
    end
    desc = '0;
    opcode = NPU_DMA_SCATTER_ND;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h380);
    put64('h10, 64'h300);
    put64('h20, 64'h100);
    put32('h38, 32'h0000_0049);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd1);
    put8('h43, 8'd0);
    put8('h44, 8'd15);
    put8('h45, 8'd1);
    put32('h48, 32'd8);
    put64('h98, 64'd16);
    put64('ha0, 64'd24);
    put16('ha8, 16'd2);
    put16('haa, 16'd8);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 16)
      $fatal(1, "DMA SCATTER_ND progress %0d expected 16", done_progress);
    for (int unsigned byte_index = 0;
         byte_index < 8; byte_index++) begin
      if (mif.mem['h110 + byte_index] !== 8'hc0 + 8'(byte_index))
        $fatal(1, "DMA SCATTER_ND indexed record mismatch byte=%0d",
               byte_index);
      if (mif.mem['h100 + byte_index] !== 8'hc8 + 8'(byte_index))
        $fatal(1, "DMA SCATTER_ND packed source mismatch byte=%0d",
               byte_index);
    end

    desc['h38 * 8 + 8 +: 2] = 2'd1;
    submit_and_expect(NPU_STATUS_BAD_DESC);

    /*
     * SPLIT source-line cache check.  A 128-byte DDR source is split into
     * 64 two-byte records at an eight-byte L1 stride.  Without a source-line
     * cache this byte-mode path would issue one 64-bit DDR read for every
     * source byte; the cache must reduce it to the 16 distinct source lines
     * while preserving the surrounding L1 bytes through RMW writes.
     */
    for (int unsigned byte_index = 0; byte_index < 128; byte_index++) begin
      mif.mem['h1000 + byte_index] = 8'((byte_index * 29 + 3) & 'hff);
    end
    for (int unsigned byte_index = 0; byte_index < 512; byte_index++) begin
      l1.mem['h1000 + byte_index] = 8'haa;
    end
    desc = '0;
    opcode = NPU_DMA_SPLIT;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h1000);
    put64('h20, 64'h1000);
    put32('h38, 32'h0000_00c3);
    put8('h40, 8'd1);
    put8('h41, 8'd1);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd64);
    put64('h98, 64'd128);
    put64('ha0, 64'd512);
    put16('ha8, 16'd64);
    put16('haa, 16'd2);
    put32('hac, 32'd8);
    clear_mif_read_trace();
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 128)
      $fatal(1, "DMA SPLIT source-cache progress %0d expected 128",
             done_progress);
    expect_uniform_mif_read_trace(16, 8'd0, 48'h1000, 48'd8);
    for (int unsigned record = 0; record < 64; record++) begin
      if (l1.mem['h1000 + record * 8] !==
          8'((record * 2 * 29 + 3) & 'hff) ||
          l1.mem['h1001 + record * 8] !==
          8'(((record * 2 + 1) * 29 + 3) & 'hff)) begin
        $fatal(1, "DMA SPLIT source-cache data mismatch record=%0d", record);
      end
      for (int unsigned lane = 2; lane < 8; lane++) begin
        if (l1.mem['h1000 + record * 8 + lane] !== 8'haa)
          $fatal(1, "DMA SPLIT RMW clobbered byte record=%0d lane=%0d",
                 record, lane);
      end
    end

    /* The Q25 SPLIT graph also uses the same byte pattern wholly in L1.
     * The cache must cover this path as well: source line reads should still
     * be 16 rather than one read per source byte. */
    for (int unsigned byte_index = 0; byte_index < 128; byte_index++) begin
      l1.mem['h1000 + byte_index] = 8'((byte_index * 31 + 5) & 'hff);
    end
    for (int unsigned byte_index = 0; byte_index < 512; byte_index++) begin
      l1.mem['h2000 + byte_index] = 8'haa;
    end
    desc = '0;
    opcode = NPU_DMA_SPLIT;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h1000);
    put64('h20, 64'h2000);
    put32('h38, 32'h0000_00c3);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd64);
    put64('h98, 64'd128);
    put64('ha0, 64'd512);
    put16('ha8, 16'd64);
    put16('haa, 16'd2);
    put32('hac, 32'd8);
    clear_l1_read_trace();
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (l1_read_trace_count != 16)
      $fatal(1, "DMA SPLIT L1 source-cache reads %0d expected 16",
             l1_read_trace_count);
    for (int unsigned record = 0; record < 64; record++) begin
      if (l1.mem['h2000 + record * 8] !==
          8'((record * 2 * 31 + 5) & 'hff) ||
          l1.mem['h2001 + record * 8] !==
          8'(((record * 2 + 1) * 31 + 5) & 'hff)) begin
        $fatal(1, "DMA SPLIT L1 source-cache data mismatch record=%0d", record);
      end
      for (int unsigned lane = 2; lane < 8; lane++) begin
        if (l1.mem['h2000 + record * 8 + lane] !== 8'haa)
          $fatal(1, "DMA SPLIT L1 RMW clobbered byte record=%0d lane=%0d",
                 record, lane);
      end
    end

    l1.mem['h300] = 8'hf8;
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h300);
    put64('h20, 64'h340);
    put32('h38, 32'h0000_0001);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd1);
    put64('h98, 64'd1);
    put64('ha0, 64'd1);
    submit_and_expect(NPU_STATUS_DTYPE_UNSUPPORTED);

    put32('h38, 32'h0000_0041);
    put8('h46, 8'd1);
    submit_and_expect(NPU_STATUS_BAD_DESC);

    l1.mem['h500] = 8'h34;
    l1.mem['h501] = 8'h12;
    l1.mem['h502] = 8'hfe;
    l1.mem['h503] = 8'hff;
    l1.mem['h504] = 8'h30;
    l1.mem['h505] = 8'h75;
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h500);
    put64('h20, 64'h520);
    put32('h38, 32'h0000_00c3);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd3);
    put64('h98, 64'd6);
    put64('ha0, 64'd6);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 6)
      $fatal(1, "DMA INT16 progress %0d expected 6",
             done_progress);
    if (l1.mem['h520] != 8'h34 || l1.mem['h521] != 8'h12 ||
        l1.mem['h522] != 8'hfe || l1.mem['h523] != 8'hff ||
        l1.mem['h524] != 8'h30 || l1.mem['h525] != 8'h75)
      $fatal(1, "DMA INT16 COPY_1D mismatch");

    /* A tiled 8x8 INT16 transpose should read/write four elements per beat. */
    for (int unsigned row = 0; row < 8; row++) begin
      for (int unsigned col = 0; col < 8; col++) begin
        logic [15:0] source_word;
        source_word = 16'(16384 + row * 16 + col);
        l1.mem['h1000 + row * 16 + col * 2] = source_word[7:0];
        l1.mem['h1001 + row * 16 + col * 2] = source_word[15:8];
        l1.mem['h1800 + row * 16 + col * 2] = 8'haa;
        l1.mem['h1801 + row * 16 + col * 2] = 8'haa;
      end
    end
    desc = '0;
    opcode = NPU_DMA_TRANSPOSE_2D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h1000);
    put64('h20, 64'h1800);
    put32('h38, 32'h0000_00c3);
    put8('h40, 8'd2);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd8);
    put32('h4c, 32'd8);
    put32('h60, 32'd16);
    put32('h64, 32'd2);
    put32('h78, 32'd16);
    put32('h7c, 32'd2);
    put64('h98, 64'd128);
    put64('ha0, 64'd128);
    clear_l1_read_trace();
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 128)
      $fatal(1, "DMA tiled transpose progress=%0d expected 128",
             done_progress);
    if (l1_read_trace_count != 16)
      $fatal(1, "DMA tiled transpose L1 reads=%0d expected 16",
             l1_read_trace_count);
    for (int unsigned row = 0; row < 8; row++) begin
      for (int unsigned col = 0; col < 8; col++) begin
        logic [15:0] expected_word;
        logic [15:0] actual_word;
        expected_word = 16'(16384 + row * 16 + col);
        actual_word = {
          l1.mem['h1801 + col * 16 + row * 2],
          l1.mem['h1800 + col * 16 + row * 2]
        };
        if (actual_word !== expected_word)
          $fatal(1,
            "DMA tiled transpose[%0d,%0d]=%04x expected %04x",
            col, row, actual_word, expected_word);
      end
    end

    /* Reproduce the Qwen inline transpose contract: 16 rows of 64 INT16
     * elements, source rows 512 bytes apart, compact 32-byte output rows.
     * This catches descriptor validation and high-stride cursor errors
     * without running the full SoC model. */
    for (int unsigned row = 0; row < 16; row++) begin
      for (int unsigned col = 0; col < 64; col++) begin
        logic [15:0] source_word;
        source_word = 16'(row * 64 + col + 1);
        l1.mem['h1000 + row * 512 + col * 2] = source_word[7:0];
        l1.mem['h1001 + row * 512 + col * 2] = source_word[15:8];
      end
    end
    desc = '0;
    opcode = NPU_DMA_TRANSPOSE_2D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h1000);
    put64('h20, 64'h4000);
    put32('h38, 32'h0000_00ff);
    put8('h40, 8'd2);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd7);
    put8('h45, 8'd1);
    put8('h46, 8'd0);
    put8('h47, 8'd0);
    put32('h48, 32'd16);
    put32('h4c, 32'd64);
    put32('h60, 32'd512);
    put32('h78, 32'd32);
    put64('h98, 64'd7808);
    put64('ha0, 64'd2048);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 2048)
      $fatal(1, "Qwen strided transpose progress=%0d expected 2048",
             done_progress);
    for (int unsigned row = 0; row < 64; row++) begin
      for (int unsigned col = 0; col < 16; col++) begin
        logic [15:0] expected_word;
        logic [15:0] actual_word;
        expected_word = 16'(col * 64 + row + 1);
        actual_word = {
          l1.mem['h4001 + row * 32 + col * 2],
          l1.mem['h4000 + row * 32 + col * 2]
        };
        if (actual_word !== expected_word)
          $fatal(1, "Qwen strided transpose[%0d,%0d]=%04x expected %04x",
                 row, col, actual_word, expected_word);
      end
    end

    /*
     * Deterministic RTL unit benchmark.  Both runs copy the same aligned
     * 8 KiB DDR range with the SoC DDR target's closed-bank first response
     * delay (12 cycles) and tCCD (2 cycles).  The simple memory model is not
     * a full SoC/L1 throughput model; its purpose is to prove descriptor
     * selection, ARLEN/addressing, and the relative request-boundary cost.
     */
    for (int unsigned byte_index = 0;
         byte_index < FAST_BURST_BENCH_BYTES; byte_index++) begin
      mif.mem['h1000 + byte_index] =
        8'((byte_index * 37 + 11) & 'hff);
    end
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h1000);
    put64('h20, 64'h4000);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd1);
    put8('h41, 8'd1);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    // Explicit pre-change baseline: 16 beats, ARLEN=15.
    put8('h44, 8'd15);
    put8('h45, 8'd1);
    put32('h48, FAST_BURST_BENCH_BYTES);
    put64('h98, 64'(FAST_BURST_BENCH_BYTES));
    put64('ha0, 64'(FAST_BURST_BENCH_BYTES));
    clear_mif_read_trace();
    transfer_start_cycle = cycle_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    burst16_cycles = cycle_count - transfer_start_cycle;
    expect_uniform_mif_read_trace(64, 8'd15, 48'h1000, 48'd128);
    for (int unsigned byte_index = 0;
         byte_index < FAST_BURST_BENCH_BYTES; byte_index++) begin
      if (l1.mem['h4000 + byte_index] !==
          8'((byte_index * 37 + 11) & 'hff)) begin
        $fatal(1, "DMA 16-beat aligned transfer mismatch byte=%0d", byte_index);
      end
    end

    // Candidate: 256 beats (2048 bytes), which must emit ARLEN=255 and reduce
    // the 8 KiB request count from 64 to 4 without changing copied bytes.
    put64('h20, 64'h6000);
    put8('h44, 8'd255);
    clear_mif_read_trace();
    transfer_start_cycle = cycle_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    burst256_cycles = cycle_count - transfer_start_cycle;
    expect_uniform_mif_read_trace(4, 8'd255, 48'h1000, 48'd2048);
    if (burst256_cycles >= burst16_cycles)
      $fatal(1, "256-beat transfer did not improve unit-bench cycles: 16=%0d 256=%0d",
             burst16_cycles, burst256_cycles);
    $display(
      "TB_DMA_FAST_BURST_BENCH bytes=%0d burst16_cycles=%0d burst256_cycles=%0d reduction_cycles=%0d",
      FAST_BURST_BENCH_BYTES, burst16_cycles, burst256_cycles,
      burst16_cycles - burst256_cycles
    );
    for (int unsigned byte_index = 0;
         byte_index < FAST_BURST_BENCH_BYTES; byte_index++) begin
      if (l1.mem['h6000 + byte_index] !==
          8'((byte_index * 37 + 11) & 'hff)) begin
        $fatal(1, "DMA 256-beat aligned transfer mismatch byte=%0d", byte_index);
      end
    end

    /*
     * A nominal 64-beat request beginning at 0x0f00 can only consume the
     * final 256 bytes of that AXI 4 KiB page.  The datapath must issue two
     * 32-beat reads instead of a single boundary-crossing ARLEN=63 request.
     */
    for (int unsigned byte_index = 0; byte_index < 512; byte_index++) begin
      mif.mem['hf00 + byte_index] = 8'((byte_index * 19 + 7) & 'hff);
    end
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h0f00);
    put64('h20, 64'h3000);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd1);
    put8('h41, 8'd1);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd63);
    put8('h45, 8'd1);
    put32('h48, 32'd512);
    put64('h98, 64'd512);
    put64('ha0, 64'd512);
    clear_mif_read_trace();
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (mif_read_trace_count != 2 ||
        mif_read_trace_addr[0] !== 48'h0f00 ||
        mif_read_trace_len[0] !== 8'd31 ||
        mif_read_trace_addr[1] !== 48'h1000 ||
        mif_read_trace_len[1] !== 8'd31)
      $fatal(1, "DMA 4KiB boundary split mismatch count=%0d first=%012x/%0d second=%012x/%0d",
             mif_read_trace_count,
             mif_read_trace_addr[0], mif_read_trace_len[0],
             mif_read_trace_addr[1], mif_read_trace_len[1]);
    for (int unsigned byte_index = 0; byte_index < 512; byte_index++) begin
      if (l1.mem['h3000 + byte_index] !==
          8'((byte_index * 19 + 7) & 'hff))
        $fatal(1, "DMA 4KiB-split transfer mismatch byte=%0d", byte_index);
    end

    /*
     * INT32 to INT8 conversion checks signed saturation at both limits and
     * verifies byte writes do not depend on an unnecessary read-modify-write.
     */
    l1.mem['h600] = 8'h38;
    l1.mem['h601] = 8'hff;
    l1.mem['h602] = 8'hff;
    l1.mem['h603] = 8'hff;
    l1.mem['h604] = 8'h80;
    l1.mem['h605] = 8'hff;
    l1.mem['h606] = 8'hff;
    l1.mem['h607] = 8'hff;
    l1.mem['h608] = 8'h7f;
    l1.mem['h609] = 8'h00;
    l1.mem['h60a] = 8'h00;
    l1.mem['h60b] = 8'h00;
    l1.mem['h60c] = 8'h2c;
    l1.mem['h60d] = 8'h01;
    l1.mem['h60e] = 8'h00;
    l1.mem['h60f] = 8'h00;
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h600);
    put64('h20, 64'h700);
    put32('h38, 32'h0000_0042);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd2);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd4);
    put64('h98, 64'd16);
    put64('ha0, 64'd4);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "DMA narrowing progress %0d expected 4",
             done_progress);
    if (l1.mem['h700] != 8'h80 ||
        l1.mem['h701] != 8'h80 ||
        l1.mem['h702] != 8'h7f ||
        l1.mem['h703] != 8'h7f)
      $fatal(1, "DMA INT32-to-INT8 saturation mismatch");

    /*
     * Rank-five traversal exercises all four stored outer indices.  Unit
     * dimensions intentionally force the cursor to carry across each level.
     */
    l1.mem['hc00] = 8'ha1;
    l1.mem['hc01] = 8'hb2;
    l1.mem['hc02] = 8'hc3;
    l1.mem['hc03] = 8'hd4;
    desc = '0;
    opcode = NPU_DMA_COPY_ND;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'hc00);
    put64('h20, 64'hc80);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd5);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd2);
    put32('h4c, 32'd1);
    put32('h50, 32'd1);
    put32('h54, 32'd2);
    put32('h58, 32'd1);
    put32('h60, 32'd2);
    put32('h64, 32'd2);
    put32('h68, 32'd2);
    put32('h6c, 32'd1);
    put32('h70, 32'd1);
    put32('h78, 32'd2);
    put32('h7c, 32'd2);
    put32('h80, 32'd2);
    put32('h84, 32'd1);
    put32('h88, 32'd1);
    put64('h98, 64'd4);
    put64('ha0, 64'd4);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "DMA rank-five progress %0d expected 4",
             done_progress);
    if (l1.mem['hc80] != 8'ha1 ||
        l1.mem['hc81] != 8'hb2 ||
        l1.mem['hc82] != 8'hc3 ||
        l1.mem['hc83] != 8'hd4)
      $fatal(1, "DMA rank-five COPY_ND mismatch");

    /*
     * The shape product exceeds 64 bits only after the third factor.  The
     * following zero-dimension case also checks that an empty tensor wins
     * over an otherwise overflowing product.
     */
    desc = '0;
    opcode = NPU_DMA_COPY_ND;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h100);
    put64('h20, 64'h200);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd3);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'hffff_ffff);
    put32('h4c, 32'hffff_ffff);
    put32('h50, 32'd2);
    put64('h98, 64'd1);
    put64('ha0, 64'd1);
    submit_and_expect(NPU_STATUS_BAD_SHAPE);

    put32('h50, 32'd0);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 0)
      $fatal(1, "DMA empty-tensor progress %0d expected 0",
             done_progress);

    test_l1_conversion_cases();
    $display("tb_npu_dma_engine PASS");
    $finish;
  end

  initial begin
    #10ms;
    $fatal(1, "tb_npu_dma_engine global timeout");
  end
endmodule
