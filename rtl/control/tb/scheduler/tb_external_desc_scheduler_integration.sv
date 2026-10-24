`timescale 1ns/1ps

/*
 * External-descriptor integration smoke.  This models the SoC DDR-facing MIF
 * at the loader boundary, then verifies that opcode 48/50 descriptors arrive
 * intact at the scheduler's Matrix/Complex dispatch ports.  The Matrix copy
 * is also checked by the real GROUP_REQUANT v2 descriptor decoder.
 */
module tb_external_desc_scheduler_integration #(
  parameter int unsigned DESC_CONTEXT_W = 2048
);
  import npu_rtl_pkg::*;

  logic clk;
  logic reset_n;
  logic raw_cmd_valid;
  logic raw_cmd_ready;
  logic [127:0] raw_cmd;
  logic loaded_cmd_valid;
  logic loaded_cmd_ready;
  logic [127:0] loaded_cmd;
  logic loaded_desc_present;
  logic loaded_desc_valid;
  logic [2047:0] loaded_desc;
  logic loader_idle;
  logic loader_abort=0;

  logic mif_req_valid;
  logic mif_req_ready;
  logic [47:0] mif_req_addr;
  logic [7:0] mif_req_burst_len;
  logic mif_rsp_valid;
  logic mif_rsp_ready;
  logic [63:0] mif_rsp_rdata;
  logic [2:0] mif_rsp_status;

  logic [2047:0] ddr_descriptor;
  logic [47:0] descriptor_base;
  logic [2:0] injected_status;
  logic rsp_active_q;
  logic [7:0] rsp_beats_q;
  logic [5:0] rsp_index_q;
  int unsigned request_count_q;
  logic [47:0] request_addr_q [0:7];
  logic [7:0] request_len_q [0:7];

  logic matrix_task_valid;
  logic [7:0] matrix_task_opcode;
  logic [11:0] matrix_task_command_id;
  logic [2047:0] matrix_task_desc;
  logic matrix_done_valid;
  logic matrix_done_ready;
  logic [11:0] matrix_done_command_id;
  logic matrix_seen_q;
  logic [2047:0] matrix_seen_desc_q;
  int unsigned matrix_seen_count_q;

  logic complex_task_valid;
  logic [7:0] complex_task_opcode;
  logic [11:0] complex_task_command_id;
  logic [2047:0] complex_task_desc;
  logic complex_done_valid;
  logic complex_done_ready;
  logic [11:0] complex_done_command_id;
  logic complex_seen_q;
  logic [2047:0] complex_seen_desc_q;
  int unsigned complex_seen_count_q;

  logic task_query_valid;
  logic [11:0] task_query_command_id;
  logic task_query_found;
  logic [7:0] task_query_status;

  logic group_requant_decode_valid;

  always #5 clk = ~clk;

  assign mif_req_ready = !rsp_active_q;
  assign mif_rsp_valid = rsp_active_q;
  assign mif_rsp_rdata = ddr_descriptor[rsp_index_q * 64 +: 64];
  assign mif_rsp_status = injected_status;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      rsp_active_q <= 1'b0;
      rsp_beats_q <= 8'd0;
      rsp_index_q <= 6'd0;
      request_count_q <= 0;
      for (int unsigned i = 0; i < 8; i++) begin
        request_addr_q[i] <= 48'd0;
        request_len_q[i] <= 8'd0;
      end
    end else begin
      if (mif_req_valid && mif_req_ready) begin
        if (mif_req_addr < descriptor_base)
          $fatal(1, "descriptor request below programmed DDR pointer");
        rsp_active_q <= 1'b1;
        rsp_beats_q <= (injected_status == NPU_MEM_ADDR)
          ? 8'd1 : mif_req_burst_len + 1'b1;
        rsp_index_q <= 6'((mif_req_addr - descriptor_base) >> 3);
        if (request_count_q < 8) begin
          request_addr_q[request_count_q] <= mif_req_addr;
          request_len_q[request_count_q] <= mif_req_burst_len;
        end
        request_count_q <= request_count_q + 1;
      end
      if (mif_rsp_valid && mif_rsp_ready) begin
        if (rsp_beats_q == 8'd1) begin
          rsp_active_q <= 1'b0;
          rsp_beats_q <= 8'd0;
        end else begin
          rsp_beats_q <= rsp_beats_q - 1'b1;
          rsp_index_q <= rsp_index_q + 1'b1;
        end
      end
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      matrix_seen_q <= 1'b0;
      matrix_seen_desc_q <= 2048'd0;
      matrix_seen_count_q <= 0;
      complex_seen_q <= 1'b0;
      complex_seen_desc_q <= 2048'd0;
      complex_seen_count_q <= 0;
    end else begin
      if (matrix_task_valid) begin
        matrix_seen_q <= 1'b1;
        matrix_seen_desc_q <= matrix_task_desc;
        matrix_seen_count_q <= matrix_seen_count_q + 1;
      end
      if (complex_task_valid) begin
        complex_seen_q <= 1'b1;
        complex_seen_desc_q <= complex_task_desc;
        complex_seen_count_q <= complex_seen_count_q + 1;
      end
    end
  end

  function automatic logic [127:0] external_command(
    input logic [5:0] opcode,
    input logic [9:0] command_id,
    input logic [39:0] descriptor_address
  );
    logic [127:0] result;
    begin
      result = 128'd0;
      result[127:122] = opcode;
      result[121:112] = command_id;
      result[111:88] = 24'hff_ffff;
      result[81:80] = NPU_DTYPE_INT32;
      result[39:0] = descriptor_address;
      return result;
    end
  endfunction

  function automatic logic [127:0] continuation_command(
    input logic [9:0] command_id,
    input logic [19:0] weights_address,
    input logic [19:0] profile_address,
    input logic [19:0] wide_address,
    input logic [19:0] output_address
  );
    logic [127:0] result;
    begin
      result = 128'd0;
      result[127:122] = NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE;
      result[121:112] = command_id;
      result[111:88] = 24'hff_ffff;
      result[81:80] = NPU_DTYPE_INT32;
      result[19:0] = weights_address;
      result[39:20] = profile_address;
      result[59:40] = wide_address;
      result[79:60] = output_address;
      return result;
    end
  endfunction

  function automatic logic [127:0] dynamic_inline_command(
    input logic [9:0] command_id,
    input logic [19:0] source_address,
    input logic [19:0] state_address,
    input logic [19:0] destination_address,
    input logic [12:0] length,
    input logic [1:0] source_dtype
  );
    logic [127:0] result;
    begin
      result = 128'd0;
      result[127:122] = NPU_CMD_FIELD_DYNAMIC_A8_INLINE;
      result[121:112] = command_id;
      result[111:88] = 24'hff_ffff;
      /* Field 56 always uses the Complex INT32 descriptor contract. */
      result[81:80] = NPU_DTYPE_INT32;
      result[19:0] = source_address;
      result[39:20] = state_address;
      result[59:40] = destination_address;
      result[72:60] = length;
      result[74:73] = source_dtype;
      return result;
    end
  endfunction

  task automatic initialize_group_requant_descriptor(input logic [7:0] version);
    begin
      ddr_descriptor = 2048'd0;
      ddr_descriptor[7:0] = version;
      ddr_descriptor[15:8] = 8'd2;
      ddr_descriptor[31:16] = 16'd256;
      ddr_descriptor[16'h08*8 +: 64] = 64'h0000;
      ddr_descriptor[16'h10*8 +: 64] = 64'h1000;
      ddr_descriptor[16'h18*8 +: 64] = 64'h2000;
      ddr_descriptor[16'h20*8 +: 64] = 64'h3000;
      ddr_descriptor[16'h28*8 +: 64] = 64'h4000;
      ddr_descriptor[16'h30*8 +: 64] = 64'h5000;
      ddr_descriptor[16'h38*8 +: 32] = 32'h0000_10c2;
      ddr_descriptor[16'h40*8 +: 32] = 32'd1;
      ddr_descriptor[16'h44*8 +: 32] = 32'd16;
      ddr_descriptor[16'h48*8 +: 32] = 32'd256;
      ddr_descriptor[16'h50*8 +: 32] = 32'd0;
      ddr_descriptor[16'h54*8 +: 32] = 32'd16;
      ddr_descriptor[16'h58*8 +: 32] = 32'd1;
      ddr_descriptor[16'h5c*8 +: 32] = 32'd3;
      ddr_descriptor[16'h60*8 +: 64] = 64'd1024;
      ddr_descriptor[16'h68*8 +: 64] = 64'd2048;
      ddr_descriptor[16'h70*8 +: 64] = 64'd320;
      ddr_descriptor[16'h78*8 +: 64] = 64'd32;
      ddr_descriptor[16'h80*8 +: 64] = 64'd256;
      ddr_descriptor[16'h88*8 +: 64] = 64'd256;
      ddr_descriptor[16'h90*8 +: 64] = 64'h5800;
      ddr_descriptor[16'h98*8 +: 64] = 64'd0;
      ddr_descriptor[16'ha0*8 +: 64] = 64'h5900;
      ddr_descriptor[16'ha8*8 +: 32] = 32'd16;
      ddr_descriptor[16'hb0*8 +: 32] = 32'd4;
      ddr_descriptor[16'hb8*8 +: 64] = 64'h6000;
      ddr_descriptor[16'hc0*8 +: 32] = 32'd64;
      ddr_descriptor[16'hc4*8 +: 32] = 32'd1;
      ddr_descriptor[16'hc8*8 +: 64] = 64'h7000;
      ddr_descriptor[16'hd0*8 +: 32] = 32'd32;
      ddr_descriptor[16'hd4*8 +: 32] = 32'd32;
    end
  endtask

  task automatic initialize_dynamic_descriptor;
    begin
      ddr_descriptor = 2048'd0;
      ddr_descriptor[7:0] = 8'd1;
      ddr_descriptor[15:8] = 8'd4;
      ddr_descriptor[31:16] = 16'd256;
      ddr_descriptor[16'h08*8 +: 64] = 64'h1000;
      ddr_descriptor[16'h10*8 +: 64] = 64'h2000;
      ddr_descriptor[16'h20*8 +: 64] = 64'h3000;
      ddr_descriptor[16'h38*8 +: 32] = 32'h0001_1046;
      ddr_descriptor[16'h40*8 +: 32] = 32'd1;
      ddr_descriptor[16'h44*8 +: 32] = 32'd128;
      ddr_descriptor[16'h48*8 +: 32] = 32'd128;
      ddr_descriptor[16'h4c*8 +: 32] = 32'd24;
      ddr_descriptor[16'h50*8 +: 32] = 32'd512;
      ddr_descriptor[16'h54*8 +: 32] = 32'd64;
      ddr_descriptor[16'h5c*8 +: 32] = 32'd128;
      /* Reserved extension bytes must survive Complex dispatch as well. */
      ddr_descriptor[16'he8*8 +: 64] = 64'h55aa_33cc_0ff0_9696;
    end
  endtask

  task automatic submit(input logic [127:0] command);
    int unsigned timeout;
    begin
      @(negedge clk);
      raw_cmd = command;
      raw_cmd_valid = 1'b1;
      #1;
      timeout = 0;
      while (!raw_cmd_ready && timeout < 1024) begin
        @(negedge clk);
        timeout++;
      end
      if (!raw_cmd_ready)
        $fatal(1, "external command did not enter scheduler opcode=%0d id=%03x",
               command[127:122], command[121:112]);
      @(posedge clk);
      @(negedge clk);
      raw_cmd_valid = 1'b0;
      raw_cmd = 128'd0;
    end
  endtask

  task automatic complete_matrix(input logic [11:0] command_id);
    begin
      @(negedge clk);
      matrix_done_command_id = command_id;
      matrix_done_valid = 1'b1;
      @(posedge clk);
      @(negedge clk);
      matrix_done_valid = 1'b0;
    end
  endtask

  task automatic complete_complex(input logic [11:0] command_id);
    begin
      @(negedge clk);
      complex_done_command_id = command_id;
      complex_done_valid = 1'b1;
      @(posedge clk);
      @(negedge clk);
      complex_done_valid = 1'b0;
    end
  endtask

  task automatic expect_bad_desc(input logic [11:0] command_id);
    int unsigned timeout;
    begin
      @(negedge clk);
      task_query_command_id = command_id;
      task_query_valid = 1'b1;
      timeout = 0;
      while ((!task_query_found || task_query_status != NPU_STATUS_BAD_DESC) &&
             timeout < 1024) begin
        @(negedge clk);
        timeout++;
      end
      if (!task_query_found || task_query_status != NPU_STATUS_BAD_DESC)
        $fatal(1, "command %03x did not fail closed as BAD_DESC", command_id);
      task_query_valid = 1'b0;
    end
  endtask

  /* Small direct-mapped cache intentionally creates address-index aliases;
   * the full descriptor tag must turn every alias into a miss. */
  npu_external_desc_loader #(
    .DESC_CACHE_ENTRIES(64), .DESC_CONTEXT_W(DESC_CONTEXT_W)
  ) loader (
    .clk_i(clk), .reset_n(reset_n), .abort_i(loader_abort),
    .cmd_valid_i(raw_cmd_valid), .cmd_ready_o(raw_cmd_ready), .cmd_i(raw_cmd),
    .cmd_valid_o(loaded_cmd_valid), .cmd_ready_i(loaded_cmd_ready),
    .cmd_o(loaded_cmd), .desc_present_o(loaded_desc_present),
    .desc_valid_o(loaded_desc_valid), .desc_flat_o(loaded_desc),
    .mif_req_valid_o(mif_req_valid), .mif_req_ready_i(mif_req_ready),
    .mif_req_write_o(), .mif_req_addr_o(mif_req_addr),
    .mif_req_wdata_o(), .mif_req_wstrb_o(),
    .mif_req_burst_len_o(mif_req_burst_len),
    .mif_rsp_valid_i(mif_rsp_valid), .mif_rsp_ready_o(mif_rsp_ready),
    .mif_rsp_rdata_i(mif_rsp_rdata), .mif_rsp_status_i(mif_rsp_status),
    .idle_o(loader_idle)
  );

  // 命中回放的首字为两拍读延迟，后续每拍一字；取消中的未完成回放不计入完成样本。
  int replay_tick=0, replay_first=0, replay_last=0, replay_words=0, replay_count=0;
  bit replay_active=0;
  always @(posedge clk) begin
    replay_tick++;
    if(!reset_n || loader_abort) replay_active=0;
    else begin
      if(loader.cache_word_read && !replay_active) begin
        replay_active=1; replay_first=replay_tick; replay_words=0;
      end
      if(replay_active && loader.descriptor_word_update && !loader.cache_word_write) begin
        if(replay_words==0 && replay_tick-replay_first!=2)
          $fatal(1,"descriptor cache first-word latency mismatch");
        if(replay_words!=0 && replay_tick-replay_last!=1)
          $fatal(1,"descriptor cache replay inserted a bubble");
        replay_last=replay_tick; replay_words++;
        if(replay_words==DESC_CONTEXT_W/64) begin replay_active=0; replay_count++; end
      end
    end
  end

  /* Check the exact scheduler output against the Matrix engine's v2 decoder. */
  npu_matrix_group_requant_desc_decode group_requant_decode (
    .desc_i(matrix_seen_desc_q), .valid_o(group_requant_decode_valid), .v2_o(),
    .compact_wide_o(),
    .phase_o(), .first_o(), .last_o(), .rows_o(), .n_o(), .k_o(),
    .tile_base_o(), .tile_cols_o(), .total_tiles_o(), .source_addr_o(),
    .weights_addr_o(), .profile_addr_o(), .output_addr_o(),
    .activation_addr_o(), .wide_addr_o(), .common_shift_addr_o(),
    .bias_addr_o(), .output_scale_addr_o(), .state_addr_o(),
    .summary_addr_o(), .source_bytes_o(), .weights_bytes_o(),
    .profile_bytes_o(), .output_bytes_o(), .activation_bytes_o(),
    .wide_bytes_o(), .state_bytes_o(), .summary_bytes_o(),
    .summary_stride_o()
  );

  /* verilator lint_off PINCONNECTEMPTY */
  npu_task_scheduler #(.TASK_SLOTS(16), .EVENT_COUNT(8)) scheduler (
    .clk_i(clk), .reset_n(reset_n), .enable_i(1'b1), .quiesce_i(1'b0),
    .abort_i(1'b0), .event_clear_i(1'b0),
    .cfe_cmd_valid_i(loaded_cmd_valid), .cfe_cmd_ready_o(loaded_cmd_ready),
    .cfe_cmd_i(loaded_cmd), .cfe_desc_present_i(loaded_desc_present),
    .cfe_desc_valid_i(loaded_desc_valid), .cfe_desc_flat_i(loaded_desc),
    .input_base_i(48'd0), .weight_base_i(48'd0), .work_base_i(48'd0),
    .output_base_i(48'd0), .kv_base_i(48'd0), .param_l1_base_i(20'd0),
    .cmd_id_lookup_valid_i(1'b0), .cmd_id_lookup_ready_o(),
    .cmd_id_lookup_id_i(10'd0), .cmd_id_lookup_rsp_valid_o(), .cmd_id_busy_o(),
    .dma_task_valid_o(), .dma_task_ready_i(1'b0), .dma_task_opcode_o(),
    .dma_task_command_id_o(), .dma_task_desc_flat_o(),
    .dma_done_valid_i(1'b0), .dma_done_ready_o(),
    .dma_done_command_id_i(12'd0), .dma_done_status_i(NPU_STATUS_SUCCESS),
    .dma_done_fault_addr_i(48'd0), .dma_done_progress_i(64'd0),
    .matrix_task_valid_o(matrix_task_valid), .matrix_task_ready_i(1'b1),
    .matrix_task_opcode_o(matrix_task_opcode),
    .matrix_task_command_id_o(matrix_task_command_id),
    .matrix_task_desc_flat_o(matrix_task_desc),
    .matrix_done_valid_i(matrix_done_valid), .matrix_done_ready_o(matrix_done_ready),
    .matrix_done_command_id_i(matrix_done_command_id),
    .matrix_done_status_i(NPU_STATUS_SUCCESS),
    .matrix_done_fault_addr_i(48'd0), .matrix_done_progress_i(64'd0),
    .vector_task_valid_o(), .vector_task_ready_i(1'b0), .vector_task_opcode_o(),
    .vector_task_command_id_o(), .vector_task_desc_flat_o(),
    .vector_done_valid_i(1'b0), .vector_done_ready_o(),
    .vector_done_command_id_i(12'd0), .vector_done_status_i(NPU_STATUS_SUCCESS),
    .vector_done_fault_addr_i(48'd0), .vector_done_progress_i(64'd0),
    .complex_task_valid_o(complex_task_valid), .complex_task_ready_i(1'b1),
    .complex_task_opcode_o(complex_task_opcode),
    .complex_task_command_id_o(complex_task_command_id),
    .complex_task_desc_flat_o(complex_task_desc),
    .complex_done_valid_i(complex_done_valid), .complex_done_ready_o(complex_done_ready),
    .complex_done_command_id_i(complex_done_command_id),
    .complex_done_status_i(NPU_STATUS_SUCCESS),
    .complex_done_fault_addr_i(48'd0), .complex_done_progress_i(64'd0),
    .completion_valid_o(), .completion_ready_i(1'b1),
    .completion_command_id_o(), .completion_engine_o(), .completion_opcode_o(),
    .completion_status_o(), .completion_fault_addr_o(), .completion_progress_o(),
    .completion_irq_success_o(), .completion_irq_error_o(),
    .axi_ctl_valid_i(1'b0), .axi_ctl_ready_o(), .axi_ctl_op_i(2'd0),
    .axi_ctl_arg0_i(64'd0), .axi_ctl_arg1_i(64'd0), .axi_ctl_cancel_i(1'b0),
    .axi_ctl_rsp_valid_o(), .axi_ctl_rsp_ready_i(1'b1), .axi_ctl_rsp_data_o(),
    .event_query_valid_i(1'b0), .event_query_ref_i(12'd0),
    .event_query_found_o(), .event_query_state_o(),
    .event_query_producer_command_id_o(),
    .task_query_valid_i(task_query_valid),
    .task_query_command_id_i(task_query_command_id),
    .task_query_found_o(task_query_found), .task_query_state_o(),
    .task_query_status_o(task_query_status), .task_query_fault_addr_o(),
    .task_query_progress_o(), .task_query_user_tag_o(),
    .task_query_signal_event_o(), .task_query_error_info_o(),
    .task_query_done_flags_o(), .task_ack_valid_i(1'b0),
    .task_ack_command_id_i(12'd0), .task_ack_ready_o(),
    .matrix_done_protocol_error_o(), .scheduler_idle_o(),
    .scheduler_quiescent_o(), .engine_quiescent_o(), .task_occupancy_o()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  initial begin
    int unsigned matrix_count_before;
    int unsigned complex_count_before;
    int unsigned request_count_before;
    logic [127:0] bad_command;
    logic [127:0] inline_command;
    logic [2047:0] expected_continue;
    logic [2047:0] expected_inline;
    logic [2047:0] expected_cached;
    clk = 1'b0;
    reset_n = 1'b0;
    raw_cmd_valid = 1'b0;
    raw_cmd = 128'd0;
    descriptor_base = 48'h0000_0000_0fc0;
    injected_status = NPU_MEM_OK;
    ddr_descriptor = 2048'd0;
    matrix_done_valid = 1'b0;
    matrix_done_command_id = 12'd0;
    complex_done_valid = 1'b0;
    complex_done_command_id = 12'd0;
    task_query_valid = 1'b0;
    task_query_command_id = 12'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    wait (scheduler.event_table_init_done);

    initialize_group_requant_descriptor(8'd2);
    $display("EXTERNAL_DESC_TEST opcode48 begin");
    submit(external_command(6'd48, 10'h048, descriptor_base[39:0]));
    $display("EXTERNAL_DESC_TEST opcode48 admitted requests=%0d", request_count_q);
    wait (matrix_seen_q);
    @(negedge clk);
    $display("opcode48 check opcode=%02x id=%03x exact=%0b decode=%0b",
             matrix_task_opcode, matrix_task_command_id,
             matrix_seen_desc_q == ddr_descriptor, group_requant_decode_valid);
    for (int unsigned beat = 0; beat < 32; beat++) begin
      if (matrix_seen_desc_q[beat*64 +: 64] !=
          ddr_descriptor[beat*64 +: 64])
        $display("descriptor mismatch beat=%0d got=%016x expected=%016x",
                 beat, matrix_seen_desc_q[beat*64 +: 64],
                 ddr_descriptor[beat*64 +: 64]);
    end
    if (matrix_task_opcode != NPU_OPCODE_GROUP_REQUANT_GEMM ||
        matrix_task_command_id != 12'h048 ||
        matrix_seen_desc_q != ddr_descriptor || !group_requant_decode_valid)
      $fatal(1, "opcode48 descriptor did not reach Matrix v2 decoder intact");
    if (request_count_q != 2 || request_addr_q[0] != 48'h0fc0 ||
        request_len_q[0] != 8'd7 || request_addr_q[1] != 48'h1000 ||
        request_len_q[1] != 8'd23)
      $fatal(1, "descriptor loader did not split 256B fetch at 4KiB boundary");
    complete_matrix(12'h048);

    /* Compact-wide v3 uses the same external opcode and dispatch path. */
    wait (loader_idle);
    /* Use a distinct immutable record: the preceding command deliberately
     * populated the cache at descriptor_base, so changing its contents at
     * the same pointer would violate the static-descriptor ABI. */
    /* Same direct-mapped cache index as 0x0fc0, with a different full tag. */
    descriptor_base = 48'h0000_0000_4fc0;
    initialize_group_requant_descriptor(8'd3);
    ddr_descriptor[16'h44*8 +: 32] = 32'd32;
    ddr_descriptor[16'h5c*8 +: 32] = 32'd1;
    ddr_descriptor[16'hc4*8 +: 32] = 32'd2;
    ddr_descriptor[16'hd0*8 +: 32] = 32'd64;
    matrix_seen_q = 1'b0;
    submit(external_command(6'd48, 10'h04a, descriptor_base[39:0]));
    wait (matrix_seen_q);
    @(negedge clk);
    if (matrix_task_opcode != NPU_OPCODE_GROUP_REQUANT_GEMM ||
        matrix_task_command_id != 12'h04a ||
        matrix_seen_desc_q != ddr_descriptor || !group_requant_decode_valid)
      $fatal(1, "opcode48 compact-wide descriptor did not reach Matrix intact");
    complete_matrix(12'h04a);

    /* The next ACCUM tile is reconstructed without any descriptor MIF read. */
    wait (loader_idle);
    expected_continue = ddr_descriptor;
    expected_continue[16'h10*8 +: 64] = 64'h0001_8000;
    expected_continue[16'h18*8 +: 64] = 64'h0001_9000;
    expected_continue[16'h20*8 +: 64] = 64'h0001_6000;
    expected_continue[16'h30*8 +: 64] = 64'h0001_7000;
    expected_continue[16'h50*8 +: 32] = 32'd16;
    expected_continue[16'h54*8 +: 32] = 32'd16;
    expected_continue[16'h5c*8 +: 32] = 32'd2;
    expected_continue[16'h70*8 +: 64] = 64'd192;
    expected_continue[16'h88*8 +: 64] = 64'd128;
    expected_continue[16'h90*8 +: 64] = 64'h5810;
    expected_continue[16'ha8*8 +: 32] = 32'd16;
    matrix_seen_q = 1'b0;
    request_count_before = request_count_q;
    submit(continuation_command(
      10'h04b, 20'h18000, 20'h19000, 20'h17000, 20'h16000
    ));
    wait (matrix_seen_q);
    @(negedge clk);
    if (matrix_task_opcode != NPU_OPCODE_GROUP_REQUANT_GEMM ||
        matrix_task_command_id != 12'h04b ||
        matrix_seen_desc_q != expected_continue || !group_requant_decode_valid)
      $fatal(1, "opcode54 continuation descriptor reconstruction failed");
    if (request_count_q != request_count_before)
      $fatal(1, "opcode54 continuation generated descriptor MIF traffic");
    complete_matrix(12'h04b);

    /* The compressed first tile uses the cached ACCUM template.  REDUCE and
     * FINAL only carry four tile-local L1 addresses plus the phase; no second
     * descriptor MIF read is allowed. */
    wait (loader_idle);
    expected_inline = ddr_descriptor;
    expected_inline[16'h10*8 +: 64] = 64'h0001_8000;
    expected_inline[16'h18*8 +: 64] = 64'h0001_9000;
    expected_inline[16'h20*8 +: 64] = 64'h0001_6000;
    expected_inline[16'h30*8 +: 64] = 64'h0001_7000;
    expected_inline[16'h50*8 +: 32] = 32'd0;
    expected_inline[16'h54*8 +: 32] = 32'd16;
    expected_inline[16'h58*8 +: 32] = 32'd2;
    expected_inline[16'h5c*8 +: 32] = 32'd3;
    expected_inline[16'h70*8 +: 64] = 64'd192;
    expected_inline[16'h78*8 +: 64] = 64'd32;
    expected_inline[16'h88*8 +: 64] = 64'd128;
    expected_inline[16'h90*8 +: 64] = 64'h5800;
    expected_inline[16'ha8*8 +: 32] = 32'd16;
    inline_command = continuation_command(
      10'h04c, 20'h18000, 20'h19000, 20'h17000, 20'h16000
    );
    inline_command[127:122] = NPU_CMD_FIELD_GROUP_REQUANT_INLINE;
    inline_command[83:82] = 2'd2; /* REDUCE */
    matrix_seen_q = 1'b0;
    request_count_before = request_count_q;
    submit(inline_command);
    wait (matrix_seen_q);
    @(negedge clk);
    if (matrix_task_opcode != NPU_OPCODE_GROUP_REQUANT_GEMM ||
        matrix_task_command_id != 12'h04c ||
        matrix_seen_desc_q != expected_inline || !group_requant_decode_valid)
      $fatal(1, "opcode55 inline REDUCE descriptor reconstruction failed");
    if (request_count_q != request_count_before)
      $fatal(1, "opcode55 inline REDUCE generated descriptor MIF traffic");
    complete_matrix(12'h04c);

    wait (loader_idle);
    expected_inline[16'h58*8 +: 32] = 32'd3;
    expected_inline[16'h5c*8 +: 32] = 32'd1;
    inline_command[121:112] = 10'h04d;
    inline_command[83:82] = 2'd3; /* FINAL */
    matrix_seen_q = 1'b0;
    request_count_before = request_count_q;
    submit(inline_command);
    wait (matrix_seen_q);
    @(negedge clk);
    if (matrix_task_opcode != NPU_OPCODE_GROUP_REQUANT_GEMM ||
        matrix_task_command_id != 12'h04d ||
        matrix_seen_desc_q != expected_inline || !group_requant_decode_valid)
      $fatal(1, "opcode55 inline FINAL descriptor reconstruction failed");
    if (request_count_q != request_count_before)
      $fatal(1, "opcode55 inline FINAL generated descriptor MIF traffic");
    complete_matrix(12'h04d);

    /* A 256-byte-aligned GROUP_REQUANT record is retained across commands.  This is
     * the same pattern used when the reusable Q25FUL2 token graph is replayed
     * for the next token. */
    wait (loader_idle);
    descriptor_base = 48'h0000_0000_3000;
    initialize_group_requant_descriptor(8'd2);
    matrix_seen_q = 1'b0;
    submit(external_command(6'd48, 10'h04e, descriptor_base[39:0]));
    wait (matrix_seen_q);
    complete_matrix(12'h04e);
    wait (loader_idle);
    request_count_before = request_count_q;
    matrix_seen_q = 1'b0;
    submit(external_command(6'd48, 10'h04f, descriptor_base[39:0]));
    wait (matrix_seen_q);
    if (request_count_q != request_count_before)
      $fatal(1, "cached GROUP_REQUANT descriptor generated MIF traffic");
    complete_matrix(12'h04f);

    wait (loader_idle);
    descriptor_base = 48'h0000_0000_2000;
    initialize_dynamic_descriptor();
    $display("EXTERNAL_DESC_TEST opcode50 begin");
    request_count_before = request_count_q;
    submit(external_command(6'd50, 10'h050, descriptor_base[39:0]));
    $display("EXTERNAL_DESC_TEST opcode50 admitted");
    wait (request_count_q == request_count_before + 1);
    if (request_addr_q[request_count_before] != 48'h2000 ||
        request_len_q[request_count_before] != 8'd31)
      $fatal(1, "aligned descriptor was not fetched as one 32-beat stream");
    wait (complex_seen_q);
    @(negedge clk);
    if (complex_task_opcode != NPU_OPCODE_DYNAMIC_A8_I ||
        complex_task_command_id != 12'h050 ||
        complex_seen_desc_q[DESC_CONTEXT_W-1:0] !=
          ddr_descriptor[DESC_CONTEXT_W-1:0] ||
        (complex_seen_desc_q >> DESC_CONTEXT_W) != 0)
      $fatal(1, "opcode50 descriptor did not reach Complex dispatch intact");
    complete_complex(12'h050);

    /* RMS-A8 descriptors are immutable in the reusable Q25FUL2 token graph.
     * The loader may replay the same record without another DDR descriptor
     * burst, but only after the first copy has passed through the normal
     * loader path.  Keep the record 64-byte aligned but deliberately leave
     * bits [7:6] set: the package ABI does not require 256-byte placement,
     * and this is the layout that previously bypassed the cache. */
    wait (loader_idle);
    /* A changed descriptor at an already cached pointer violates the static
     * descriptor ABI. Use a distinct aligned record for the RMS variant. */
    descriptor_base = 48'h0000_0000_2280;
    initialize_dynamic_descriptor();
    ddr_descriptor[16'h38*8 +: 32] = 32'h0001_105f;
    ddr_descriptor[16'h4c*8 +: 32] = 32'd25;
    complex_seen_q = 1'b0;
    submit(external_command(6'd50, 10'h055, descriptor_base[39:0]));
    wait (complex_seen_q);
    if (complex_task_opcode != NPU_OPCODE_DYNAMIC_A8_I ||
        complex_task_command_id != 12'h055 ||
        complex_seen_desc_q[1631:0] != ddr_descriptor[1631:0] ||
        (DESC_CONTEXT_W == 2048 && complex_seen_desc_q != ddr_descriptor) ||
        (DESC_CONTEXT_W < 2048 &&
         (complex_seen_desc_q >> DESC_CONTEXT_W) != 0))
      $fatal(1, "opcode50 RMS-A8 descriptor did not reach Complex intact");
    complete_complex(12'h055);
    wait (loader_idle);
    request_count_before = request_count_q;
    complex_seen_q = 1'b0;
    submit(external_command(6'd50, 10'h056, descriptor_base[39:0]));
    wait (complex_seen_q);
    if (complex_task_opcode != NPU_OPCODE_DYNAMIC_A8_I ||
        complex_task_command_id != 12'h056 ||
        complex_seen_desc_q[1631:0] != ddr_descriptor[1631:0] ||
        (DESC_CONTEXT_W == 2048 && complex_seen_desc_q != ddr_descriptor) ||
        (DESC_CONTEXT_W < 2048 &&
         (complex_seen_desc_q >> DESC_CONTEXT_W) != 0))
      $fatal(1, "cached opcode50 RMS-A8 descriptor was corrupted");
    if (request_count_q != request_count_before)
      $fatal(1, "cached opcode50 RMS-A8 descriptor generated MIF traffic");
    complete_complex(12'h056);

    /* Field 56 reconstructs the same Dynamic-A8 descriptor locally.  It
     * carries no DDR descriptor pointer, so the MIF request count must not
     * change while the Complex task is admitted. */
    wait (loader_idle);
    initialize_dynamic_descriptor();
    expected_inline = ddr_descriptor;
    expected_inline[16'he8*8 +: 64] = 64'd0;
    expected_inline[16'h3c*8 +: 32] = 32'h0000_0054;
    complex_seen_q = 1'b0;
    request_count_before = request_count_q;
    submit(dynamic_inline_command(
      10'h054, 20'h01000, 20'h02000, 20'h03000, 13'd128,
      NPU_DTYPE_INT32
    ));
    wait (complex_seen_q);
    @(negedge clk);
    if (complex_task_opcode != NPU_OPCODE_DYNAMIC_A8_I ||
        complex_task_command_id != 12'h054 ||
        complex_seen_desc_q != expected_inline)
      $fatal(1, "opcode56 inline Dynamic-A8 descriptor reconstruction failed");
    if (request_count_q != request_count_before)
      $fatal(1, "opcode56 inline generated descriptor MIF traffic");
    complete_complex(12'h054);

    /* A narrow Qwen context may discard the final five beats only because
     * the GROUP_REQUANT ABI reserves them as zero. Check the physical DDR tail even
     * though those bits are no longer stored in the 1728-bit context. */
    wait (loader_idle);
    descriptor_base = 48'h0000_0000_2380;
    initialize_group_requant_descriptor(8'd2);
    ddr_descriptor[16'hd8*8 +: 64] = 64'h1;
    matrix_count_before = matrix_seen_count_q;
    submit(external_command(6'd48, 10'h049, descriptor_base[39:0]));
    expect_bad_desc(12'h049);
    if (matrix_seen_count_q != matrix_count_before)
      $fatal(1, "nonzero GROUP_REQUANT reserved tail reached Matrix dispatch");

    /* A MIF address failure invalidates the descriptor atomically. */
    wait (loader_idle);
    injected_status = NPU_MEM_ADDR;
    initialize_dynamic_descriptor();
    complex_count_before = complex_seen_count_q;
    /* Use a fresh pointer so this injected transport failure cannot be
     * satisfied by the immutable RMS-A8 replay cache above. */
    submit(external_command(6'd50, 10'h051,
                            descriptor_base[39:0] + 40'h100));
    expect_bad_desc(12'h051);
    if (complex_seen_count_q != complex_count_before)
      $fatal(1, "MIF-failed descriptor reached Complex dispatch");

    /* cmd[39:0] is a physical 40-bit pointer; the rest of payload is zero. */
    wait (loader_idle);
    injected_status = NPU_MEM_OK;
    request_count_before = request_count_q;
    submit(external_command(6'd50, 10'h052,
                            descriptor_base[39:0] | 40'h8));
    expect_bad_desc(12'h052);
    if (request_count_q != request_count_before)
      $fatal(1, "unaligned descriptor pointer generated MIF traffic");

    wait (loader_idle);
    bad_command = external_command(6'd50, 10'h053,
                                   descriptor_base[39:0]);
    bad_command[40] = 1'b1;
    submit(bad_command);
    expect_bad_desc(12'h053);
    if (request_count_q != request_count_before)
      $fatal(1, "payload bit outside physical pointer generated MIF traffic");

    // A same-set failed miss must never publish a partially overwritten
    // cache line under the old valid tag. The first four words arrive OK,
    // so testing only an address error before the first beat is insufficient.
    wait (loader_idle);
    // Start a separate scenario so the 16-slot scheduler is not filled by
    // earlier bad commands whose status was intentionally retained for query.
    @(negedge clk);
    reset_n = 1'b0;
    repeat (4) @(negedge clk);
    reset_n = 1'b1;
    descriptor_base = 48'h8000;
    initialize_dynamic_descriptor();
    expected_cached = ddr_descriptor;
    complex_seen_q = 1'b0;
    submit(external_command(6'd50, 10'h060, descriptor_base[39:0]));
    wait (complex_seen_q);
    complete_complex(12'h060);
    wait (loader_idle);
    descriptor_base = 48'hc000; // same set in the 64-entry test cache
    initialize_dynamic_descriptor();
    ddr_descriptor[16'h08*8 +: 64] = 64'habcd;
    complex_count_before = complex_seen_count_q;
    fork
      begin
        wait (rsp_active_q && rsp_index_q == 6'd4);
        @(negedge clk);
        injected_status = NPU_MEM_SLVERR;
      end
      begin
        submit(external_command(6'd50, 10'h061, descriptor_base[39:0]));
      end
    join
    expect_bad_desc(12'h061);
    if (complex_seen_count_q != complex_count_before)
      $fatal(1, "partially failed aliased descriptor reached dispatch");
    wait (loader_idle);
    injected_status = NPU_MEM_OK;
    descriptor_base = 48'h8000;
    ddr_descriptor = expected_cached;
    complex_seen_q = 1'b0;
    submit(external_command(6'd50, 10'h062, descriptor_base[39:0]));
    wait (complex_seen_q);
    if (complex_seen_desc_q[DESC_CONTEXT_W-1:0] !=
        expected_cached[DESC_CONTEXT_W-1:0])
      $fatal(1, "failed aliased miss corrupted old descriptor cache payload");
    complete_complex(12'h062);

    // 取消首部/中部/尾部仍在 BRAM 两级流水中的回放，然后立即重取并验证再次命中。
    // abort 允许上游撤回尚未准入的命令；不得把部分 descriptor 送到 scheduler。
    for(int phase=0;phase<3;phase++) begin
      complex_count_before=complex_seen_count_q;
      @(negedge clk);
      raw_cmd=external_command(6'd50,10'(12'h070+phase*3),descriptor_base[39:0]);
      raw_cmd_valid=1;
      wait(loader.cache_word_read);
      repeat(phase==0 ? 1 : (phase==1 ? 8 : DESC_CONTEXT_W/64-1)) @(posedge clk);
      @(negedge clk);loader_abort=1;raw_cmd_valid=0;
      @(posedge clk);@(negedge clk);loader_abort=0;
      if(!loader_idle || complex_seen_count_q!=complex_count_before)
        $fatal(1,"cancelled cache replay escaped to dispatch phase=%0d",phase);
      for(int retry=0;retry<2;retry++) begin
        complex_seen_q=0;
        submit(external_command(6'd50,10'(12'h071+phase*3+retry),descriptor_base[39:0]));
        wait(complex_seen_q);
        if(complex_seen_desc_q[DESC_CONTEXT_W-1:0]!==expected_cached[DESC_CONTEXT_W-1:0])
          $fatal(1,"descriptor corrupted after cache replay abort phase=%0d retry=%0d",phase,retry);
        complete_complex(12'(12'h071+phase*3+retry));
      end
    end
    if(replay_count<3) $fatal(1,"descriptor replay coverage incomplete");
    $display("DESCRIPTOR_CACHE_PIPELINE_PASS replays=%0d first_latency=2 word_interval=1 abort_phases=3",replay_count);

    // 模块内部能解码 v4 不代表 scheduler 会准入；覆盖真实 fetch/cache/dispatch 链路。
    wait(loader_idle);
    @(negedge clk);reset_n=0;
    repeat(4) @(negedge clk);
    reset_n=1;
    wait(scheduler.event_table_init_done);
    descriptor_base=48'h12000;
    initialize_group_requant_descriptor(8'd4);
    ddr_descriptor['h40*8+:32]=4;
    ddr_descriptor['h60*8+:64]=4096;
    ddr_descriptor['h78*8+:64]=128;
    ddr_descriptor['h80*8+:64]=1024;
    ddr_descriptor['h88*8+:64]=512;
    ddr_descriptor['ha8*8+:32]=64;
    ddr_descriptor['hb0*8+:32]=16;
    ddr_descriptor['hc0*8+:32]=256;
    ddr_descriptor['hd0*8+:32]=128;
    for(int retry=0;retry<2;retry++) begin
      matrix_seen_q=0;
      submit(external_command(6'd48,10'(12'h090+retry),descriptor_base[39:0]));
      wait(matrix_seen_q);
      if(matrix_seen_desc_q!==ddr_descriptor || !group_requant_decode_valid)
        $fatal(1,"four-row v4 descriptor rejected/corrupted retry=%0d",retry);
      complete_matrix(12'(12'h090+retry));
      wait(loader_idle);
    end
    // 缺少 batch inline 合同的续指令必须继续拒绝，不得套用单行模板。
    submit(continuation_command(10'h092,20'h18000,20'h19000,20'h17000,20'h16000));
    expect_bad_desc(12'h092);
    wait(loader_idle);
    descriptor_base=48'h13000;
    initialize_group_requant_descriptor(8'd5);
    matrix_count_before=matrix_seen_count_q;
    submit(external_command(6'd48,10'h093,descriptor_base[39:0]));
    expect_bad_desc(12'h093);
    if(matrix_seen_count_q!=matrix_count_before)
      $fatal(1,"unknown descriptor version reached Matrix");
    $display("BATCH_V4_ADMISSION_PASS external=2 continue_rejected=1 unknown_rejected=1");
    $display("TB_EXTERNAL_DESC_SCHEDULER_INTEGRATION_PASS");
    $finish;
  end

  initial begin
    #200000;
    $fatal(1, "external descriptor integration timeout loader_state=%0d scheduler_count=%0d",
           loader.state_q, scheduler.task_table_count_q);
  end
endmodule
