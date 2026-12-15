`timescale 1ns/1ps

/*
 * Fetch a compile-time cmd128 program from system memory and keep the task
 * scheduler populated without per-command CPU MMIO.  A dedicated MIF reader
 * fills a two-batch ring while the independent dispatcher consumes commands,
 * so command fetch overlaps scheduler backpressure and task execution.
 */
module npu_program_sequencer #(
  parameter int unsigned MAX_OUTSTANDING = 8,
  parameter int unsigned MIF_DATA_W = 64,
  localparam int unsigned MIF_BYTES=MIF_DATA_W/8,
  localparam int unsigned MIF_SHIFT=$clog2(MIF_BYTES),
  parameter int unsigned CMD_FIFO_DEPTH = 8,
  parameter int unsigned PREFETCH_COMMANDS = 8,
  localparam int unsigned OUTSTANDING_W =
    (MAX_OUTSTANDING <= 1) ? 1 : $clog2(MAX_OUTSTANDING + 1),
  localparam int unsigned BUFFER_COMMANDS = PREFETCH_COMMANDS * 2,
  localparam int unsigned BUFFER_PTR_W =
    (BUFFER_COMMANDS <= 1) ? 1 : $clog2(BUFFER_COMMANDS),
  localparam int unsigned BUFFER_COUNT_W = $clog2(BUFFER_COMMANDS + 1),
  localparam int unsigned PREFETCH_COUNT_W = $clog2(PREFETCH_COMMANDS + 1),
  localparam int unsigned PREFETCH_BEAT_W =
    $clog2((PREFETCH_COMMANDS * 2) + 1)
) (
  input  wire         clk_i,
  input  wire         reset_n,
  input  wire         abort_i,
  input  wire         start_i,
  input  wire         clear_i,
  input  wire  [47:0] program_addr_i,
  input  wire  [31:0] command_count_i,
  input  wire  [31:0] runtime_position_i,
  input  wire  [31:0] runtime_valid_tokens_i,

  output wire         busy_o,
  output wire         done_o,
  output wire         error_o,
  output wire  [7:0]  error_status_o,
  output wire  [31:0] submitted_count_o,
  output wire  [31:0] completed_count_o,

  output wire         mif_req_valid_o,
  input  wire         mif_req_ready_i,
  output wire         mif_req_write_o,
  output wire  [47:0] mif_req_addr_o,
  output wire  [MIF_DATA_W-1:0] mif_req_wdata_o,
  output wire  [MIF_BYTES-1:0] mif_req_wstrb_o,
  output wire  [7:0]  mif_req_burst_len_o,
  input  wire         mif_rsp_valid_i,
  output wire         mif_rsp_ready_o,
  input  wire  [MIF_DATA_W-1:0] mif_rsp_rdata_i,
  input  wire  [2:0]  mif_rsp_status_i,

  output wire         cmd_valid_o,
  input  wire         cmd_ready_i,
  output wire  [63:0] cmd_data_o,
  output wire         cmd_first_o,
  output wire         cmd_last_o,
  input  wire         cmd_rsp_valid_i,
  output wire         cmd_rsp_ready_o,
  input  wire  [63:0] cmd_rsp_data_i,

  input  wire         completion_valid_i,
  output wire         completion_ready_o,
  input  wire  [11:0] completion_command_id_i,
  input  wire  [7:0]  completion_status_i,
  output wire         task_ack_valid_o,
  output wire  [11:0] task_ack_command_id_o,
  input  wire         task_ack_ready_i
);
  import npu_rtl_pkg::*;
  import npu_program_sequencer_pkg::*;

  // state_q 跟踪当前 cmd128 的执行阶段；fetch_state_q 管理独立的 MIF 预取。
  sequencer_state_e state_q;
  fetch_state_e fetch_state_q;
  logic busy_q;
  logic done_q;
  logic error_q;
  logic [7:0] error_status_q;
  // cursor_q 是下一条 cmd128 的 DDR 地址；program_base_q 用于循环跳转基址重算。
  logic [47:0] cursor_q;
  logic [47:0] program_base_q;
  logic [31:0] total_count_q;
  logic [31:0] fetched_count_q;
  logic [31:0] submitted_count_q;
  logic [31:0] completed_count_q;
  logic [31:0] processed_count_q;
  // outstanding_q 统计已提交但尚未完成的任务，阻止屏障越过未完成计算。
  logic [15:0] skip_remaining_q;
  logic [31:0] fast_skip_target_q;
  logic [OUTSTANDING_W-1:0] outstanding_q;

  logic [127:0] command_read_q;
  logic [31:0] command_index_read_q;
  logic [BUFFER_PTR_W-1:0] buffer_write_ptr_q;
  logic [BUFFER_PTR_W-1:0] buffer_read_ptr_q;
  logic [BUFFER_COUNT_W-1:0] buffer_count_q;
  logic [PREFETCH_BEAT_W-1:0] fetch_beats_remaining_q;
  logic [PREFETCH_BEAT_W-1:0] fetch_beat_index_q;
  logic [31:0] fetch_base_index_q;
  // 低/高半指令分拍发送，响应握手完成后才允许装入下一条命令。
  logic [63:0] command_low_q;
  logic [63:0] command_high_q;
  logic barrier_command_q;
  logic halted_q;
  logic ack_pending_q;
  logic [11:0] ack_command_id_q;
  logic        patch_pending_q;
  logic        patch_loop_relative_q;
  logic [1:0]  patch_target_q;
  logic [7:0]  patch_wrap_log2_q;
  logic [15:0] patch_stride_q;
  logic signed [21:0] patch_position_bias_q;
  logic        loop_active_q;
  logic [31:0] loop_body_start_q;
  logic [31:0] loop_end_index_q;
  logic [31:0] loop_iteration_q;
  logic [7:0]  loop_chunk_log2_q;
  /* Set once the next loop-body burst has been launched.  This lets command
   * fetch overlap the drain of the previous iteration without repeatedly
   * rewinding the cursor while MIF is waiting for a request. */
  logic        loop_refetch_started_q;

  logic [48:0] program_last_byte;
  logic program_range_overflow;
  logic command_response_fire;
  logic command_response_success;
  logic completion_fire;
  logic task_ack_fire;
  logic ack_pending_after_events;
  logic [OUTSTANDING_W:0] outstanding_after_events;
  logic [31:0] remaining_fetch_count;
  logic [8:0] commands_to_4k_boundary;
  logic [PREFETCH_COUNT_W-1:0] next_fetch_command_count;
  logic [PREFETCH_COUNT_W-1:0] fetch_command_count_q;
  logic [BUFFER_COUNT_W-1:0] free_buffer_slots;
  logic loaded_command_is_barrier;
  logic loaded_command_is_meta;
  logic loaded_command_is_guard;
  logic loaded_command_is_patch;
  logic loaded_command_is_loop_begin;
  logic loaded_command_is_loop_end;
  logic [31:0] loaded_command_index;
  // 以下字段是当前缓冲命令解码出的 guard/patch/loop 参数，不跨命令保留。
  logic loaded_guard_valid;
  logic loaded_guard_take;
  logic [15:0] loaded_guard_skip_count;
  logic loaded_patch_valid;
  logic [1:0] loaded_patch_target;
  logic [7:0] loaded_patch_wrap_log2;
  logic [15:0] loaded_patch_stride;
  logic signed [21:0] loaded_patch_position_bias;
  logic loaded_patch_loop_relative;
  logic [15:0] loaded_loop_body_commands;
  logic [7:0] loaded_loop_chunk_log2;
  logic loaded_loop_begin_valid;
  logic loaded_loop_end_valid;
  logic [31:0] runtime_loop_iterations;
  logic [31:0] patch_position;
  logic signed [32:0] patch_position_signed;
  logic signed [32:0] patch_position_signed_next;
  logic signed [32:0] patch_valid_length_signed_next;
  logic [47:0] patch_delta;
  // 环回窗口总字节数（stride << wrap_log2），在 SEQ_PATCH_DELTA 节拍锁存，供末端越界判定使用。
  logic [34:0] patch_ring_bytes_q;
  logic [23:0] patch_ref;
  logic [23:0] patch_offset_sum;
  logic [22:0] patch_dma_bytes;
  logic [24:0] patch_end_offset;
  logic [35:0] patch_ring_end;
  logic patch_aref_end_overflow;
  logic patch_ring_wrap_overflow;
  logic patch_ref_overflow;
  logic patch_position_invalid;
  logic [6:0] patch_valid_length;
  logic signed [32:0] patch_valid_length_signed;
  logic patch_valid_length_invalid;
  logic [7:0] next_online_length;
  logic [63:0] patched_command_low;
  logic [63:0] patched_command_high;
  logic loaded_meta_invalid;
  logic fetch_response_fire;
  logic fetch_push;
  logic [1:0] fetch_push_count;
  logic [255:0] fetch_commands;
  logic [63:0] fetch_low_half_q;
  logic fetch_leading_q;
  logic [PREFETCH_COUNT_W-1:0] fetch_stored_q;
  wire [PREFETCH_BEAT_W:0] planned_fetch_beats=
    ( ( (PREFETCH_BEAT_W+5)'(fetch_command_count_q)<<4)
      + (PREFETCH_BEAT_W+5)'(cursor_q & 48'(MIF_BYTES-1))
      + (PREFETCH_BEAT_W+5)'(MIF_BYTES-1)) >> MIF_SHIFT;
  logic dispatch_pop;
  logic sequence_pop;

  assign program_last_byte =
    {1'b0, program_addr_i}
    + ({17'd0, command_count_i} << 4) - 49'd1;
  assign program_range_overflow = program_last_byte[48]
    || (program_last_byte[47:0] < program_addr_i);

  assign busy_o = busy_q;
  assign done_o = done_q;
  assign error_o = error_q;
  assign error_status_o = error_status_q;
  assign submitted_count_o = submitted_count_q;
  assign completed_count_o = completed_count_q;

  assign remaining_fetch_count = total_count_q - fetched_count_q;
  assign free_buffer_slots = BUFFER_COUNT_W'(BUFFER_COMMANDS) - buffer_count_q;
  assign commands_to_4k_boundary =
    9'((13'd4096 - {1'b0, cursor_q[11:0]}) >> 4);
  always_comb begin
    next_fetch_command_count = PREFETCH_COUNT_W'(PREFETCH_COMMANDS);
    if (remaining_fetch_count < PREFETCH_COMMANDS)
      next_fetch_command_count = PREFETCH_COUNT_W'(remaining_fetch_count);
    if (commands_to_4k_boundary < 9'(next_fetch_command_count))
      next_fetch_command_count = PREFETCH_COUNT_W'(commands_to_4k_boundary);
  end

  // FETCH_PLAN reserves a bounded batch before exposing a request. No
  // command-count subtraction or chained min remains in the shared MIF
  // valid/ready path. With no active burst, the dispatcher only frees slots.
  assign mif_req_valid_o = busy_q && !halted_q && !abort_i &&
                          (fetch_state_q == FETCH_REQUEST);
  assign mif_req_write_o = 1'b0;
  assign mif_req_addr_o = cursor_q & ~48'(MIF_BYTES-1);
  assign mif_req_wdata_o = '0;
  assign mif_req_wstrb_o = '0;
  assign mif_req_burst_len_o =
    8'(planned_fetch_beats - 1'b1);
  assign mif_rsp_ready_o = busy_q &&
    ((fetch_state_q == FETCH_BURST) ||
     (fetch_state_q == FETCH_ABORT_DRAIN));
  assign fetch_response_fire = mif_rsp_valid_i && mif_rsp_ready_o;
  // 64 bit 两拍组一条，128 bit 一拍一条，256 bit 一拍最多两条。
  // 首地址可以只按 cmd128 对齐；256-bit 首拍中较早的一条不进入指令队列。
  always_comb begin
    fetch_push_count=0;
    fetch_commands='0;
    if(fetch_response_fire && fetch_state_q==FETCH_BURST &&
       mif_rsp_status_i==NPU_MEM_OK && !abort_i && !halted_q)begin
      if(MIF_DATA_W==64)begin
        if(fetch_beat_index_q[0])begin
          fetch_commands[127:0]={64'(mif_rsp_rdata_i),fetch_low_half_q};
          fetch_push_count=1;
        end
      end else begin
        for(integer lane=0;lane<MIF_DATA_W/128;lane++)begin
          if((integer'(fetch_beat_index_q)*(MIF_DATA_W/128)+lane)>=integer'(fetch_leading_q) &&
             (integer'(fetch_beat_index_q)*(MIF_DATA_W/128)+lane)-integer'(fetch_leading_q)<integer'(fetch_command_count_q))begin
            fetch_commands[fetch_push_count*128+:128]=128'(mif_rsp_rdata_i>>(lane*128));
            fetch_push_count=fetch_push_count+1'b1;
          end
        end
      end
    end
  end
  assign fetch_push=fetch_push_count!=0;
  always_ff @(posedge clk_i)
    if(MIF_DATA_W==64 && fetch_response_fire && fetch_state_q==FETCH_BURST &&
       !fetch_beat_index_q[0])fetch_low_half_q<=64'(mif_rsp_rdata_i);
  npu_program_command_store #(.COMMANDS(BUFFER_COMMANDS)) u_command_store(
    .clk_i,.write_count_i(fetch_push_count),.write_slot_i(buffer_write_ptr_q),
    .write_data_i(fetch_commands),.write_index_i(fetch_base_index_q+32'(fetch_stored_q)),
    .read_valid_i(state_q==SEQ_WAIT_COMMAND && !halted_q && buffer_count_q!=0),
    .read_slot_i(buffer_read_ptr_q),.read_data_o(command_read_q),.read_index_o(command_index_read_q));

  // 命令输出端口通过内部组合信号驱动后连续赋值，满足显式 wire 端口规范。
  logic        cmd_valid_comb;
  logic [63:0] cmd_data_comb;
  logic        cmd_first_comb;
  logic        cmd_last_comb;

  always_comb begin
    cmd_valid_comb = 1'b0;
    cmd_data_comb = 64'd0;
    cmd_first_comb = 1'b0;
    cmd_last_comb = 1'b0;
    if (busy_q && !halted_q && !abort_i &&
        (state_q == SEQ_SEND_LOW)) begin
      cmd_valid_comb = 1'b1;
      cmd_data_comb = command_low_q;
      cmd_first_comb = 1'b1;
    end else if (busy_q && !abort_i &&
                 (state_q == SEQ_SEND_HIGH)) begin
      cmd_valid_comb = 1'b1;
      cmd_data_comb = command_high_q;
      cmd_last_comb = 1'b1;
    end
  end

  assign cmd_valid_o = cmd_valid_comb;
  assign cmd_data_o = cmd_data_comb;
  assign cmd_first_o = cmd_first_comb;
  assign cmd_last_o = cmd_last_comb;

  // 低半指令已握手后，fetch 故障/abort 不能遗留半条 CMD_DATA 事务。
  // 完成高半与准入应答，再按正常 completion/ack 规则排空已接收任务。
  assign cmd_rsp_ready_o = busy_q && !abort_i
                         && (state_q == SEQ_WAIT_RESPONSE);
  assign command_response_fire = cmd_rsp_valid_i && cmd_rsp_ready_o;
  assign command_response_success = command_response_fire
    && (cmd_rsp_data_i[19:12] == NPU_STATUS_SUCCESS)
    && (cmd_rsp_data_i[11:0] == {2'd0, command_high_q[57:48]})
    && (cmd_rsp_data_i[27:20] <= 8'(CMD_FIFO_DEPTH))
    && (cmd_rsp_data_i[63:28] == 0);
  assign dispatch_pop = command_response_success;

  assign loaded_command_is_meta =
    command_read_q[127:122] ==
      NPU_CMD_FIELD_CONTEXT_GUARD;
  /* During task draining the acceptance counter can be ahead of the oldest
   * command still held in the prefetch ring.  Control-flow records must use
   * the ring-head absolute index, not processed_count_q, for skip targets. */
  assign loaded_command_index = command_index_read_q;
  assign loaded_command_is_guard = loaded_command_is_meta &&
    (command_read_q[87:80] ==
     NPU_CONTEXT_META_GUARD_MARKER);
  assign loaded_command_is_patch = loaded_command_is_meta &&
    (command_read_q[87:80] ==
     NPU_CONTEXT_META_PATCH_MARKER);
  assign loaded_command_is_loop_begin = loaded_command_is_meta &&
    (command_read_q[87:80] ==
     NPU_CONTEXT_META_LOOP_BEGIN_MARKER);
  assign loaded_command_is_loop_end = loaded_command_is_meta &&
    (command_read_q[87:80] ==
     NPU_CONTEXT_META_LOOP_END_MARKER);
  assign loaded_meta_invalid = loaded_command_is_meta &&
    !loaded_command_is_guard && !loaded_command_is_patch &&
    !loaded_command_is_loop_begin && !loaded_command_is_loop_end;
  assign loaded_guard_skip_count =
    command_read_q[63:48];
  assign loaded_guard_valid =
    (loaded_guard_skip_count != 0) &&
    (command_read_q[77:64] == 0) &&
    (command_read_q[47:32] == 0) &&
    (command_read_q[87:80] == 8'h01) &&
    // The legacy hand-written test streams used 24'hff_ffff as a NOP
    // sentinel in this reserved header slice.  The compiler emits a pure
    // metadata record with the reserved slice cleared, because the generic
    // cmd128 encoder has no payload field there.  Accept both encodings so
    // CONTEXT_GUARD remains ABI-compatible while compiler-generated Q25FUL2
    // graphs are consumable by the sequencer.
    ((command_read_q[111:88] == 24'hff_ffff) ||
     (command_read_q[111:88] == 24'd0));
  always_comb begin
    unique case (command_read_q[79:78])
      2'd0: loaded_guard_take = runtime_valid_tokens_i <=
                                command_read_q[31:0];
      2'd1: loaded_guard_take = runtime_position_i !=
                                command_read_q[31:0];
      2'd2: loaded_guard_take = runtime_position_i <
                                command_read_q[31:0];
      default: loaded_guard_take = runtime_position_i >=
                                   command_read_q[31:0];
    endcase
  end
  assign loaded_patch_target = command_read_q[65:64];
  assign loaded_patch_wrap_log2 = {
    1'b0, command_read_q[38:32]
  };
  assign loaded_patch_loop_relative =
    command_read_q[39];
  assign loaded_patch_stride = command_read_q[63:48];
  assign loaded_patch_position_bias = {
    command_read_q[79:66],
    command_read_q[47:40]
  };
  assign loaded_patch_valid = loaded_command_is_patch &&
    (command_read_q[23:0] == NPU_CONTEXT_PATCH_MAGIC) &&
    (loaded_patch_wrap_log2 <= 8'd18) &&
    (!loaded_patch_loop_relative || loop_active_q) &&
    (loaded_patch_target <= 2'd2) &&
    ((loaded_patch_target == 2'd2) ||
     (loaded_patch_stride != 16'd0)) &&
    (command_read_q[111:88] == 24'd0);
  assign loaded_loop_body_commands =
    command_read_q[63:48];
  assign loaded_loop_chunk_log2 =
    command_read_q[39:32];
  assign loaded_loop_begin_valid = loaded_command_is_loop_begin &&
    !loop_active_q && (loaded_loop_body_commands != 0) &&
    (loaded_loop_chunk_log2 >= 1) && (loaded_loop_chunk_log2 <= 18) &&
    (command_read_q[23:0] == NPU_CONTEXT_LOOP_MAGIC) &&
    (command_read_q[47:40] == 0) &&
    (command_read_q[111:88] == 0) &&
    ((loaded_command_index + 32'(loaded_loop_body_commands) + 1'b1) <
     total_count_q);
  assign loaded_loop_end_valid = loaded_command_is_loop_end && loop_active_q &&
    (loaded_command_index == loop_end_index_q) &&
    (command_read_q[63:24] == 0) &&
    (command_read_q[23:0] == NPU_CONTEXT_LOOP_MAGIC) &&
    (command_read_q[111:88] == 0);
  assign runtime_loop_iterations =
    (runtime_valid_tokens_i + ((32'd1 << loop_chunk_log2_q) - 1'b1)) >>
      loop_chunk_log2_q;

  /* A patch applies to the next command only.  AREFs are 28 bits with a
   * four-bit selector/mode in the top bits and a 24-bit byte offset. */
  always_comb begin
    if (patch_loop_relative_q) begin
      patch_position_signed_next =
        $signed({1'b0, runtime_position_i}) + 33'sd1 -
        $signed({1'b0, runtime_valid_tokens_i}) +
        $signed({1'b0, loop_iteration_q} << loop_chunk_log2_q) +
        $signed({{11{patch_position_bias_q[21]}}, patch_position_bias_q});
    end else begin
      patch_position_signed_next = $signed({1'b0, runtime_position_i}) +
        $signed({{11{patch_position_bias_q[21]}}, patch_position_bias_q});
    end
    patch_position_invalid = patch_position_signed < 0;
    patch_position = patch_position_signed[31:0];
    if (!patch_position_invalid && patch_wrap_log2_q != 0)
      patch_position = patch_position &
        ((32'd1 << patch_wrap_log2_q) - 1'b1);

    patch_valid_length_signed_next = $signed({1'b0, runtime_valid_tokens_i}) +
      $signed({{11{patch_position_bias_q[21]}}, patch_position_bias_q});
    if (patch_loop_relative_q)
      patch_valid_length_signed_next = patch_valid_length_signed_next -
        $signed({1'b0, loop_iteration_q} << loop_chunk_log2_q);
    patch_valid_length_invalid = patch_valid_length_signed <= 0;
    patch_valid_length = patch_valid_length_signed[6:0];
    // A patch is consumed before the command it modifies.  Once
    // patch_pending_q is set, the read pointer has advanced to that command,
    // so its static length is the reference for target-2 validation.
    next_online_length = command_read_q[26:19] + 8'd1;
    patched_command_low = command_read_q[63:0];
    patched_command_high = command_read_q[127:64];
    patch_ref = 24'd0;
    patch_offset_sum = 24'd0;
    patch_dma_bytes = 23'd0;
    patch_end_offset = 25'd0;
    patch_ring_end = 36'd0;
    patch_aref_end_overflow = 1'b0;
    patch_ring_wrap_overflow = 1'b0;
    patch_ref_overflow = 1'b0;
    if (patch_pending_q) begin
      if (patch_target_q == 2'd2) begin
        // Target 2 patches the packed INT16 ONLINE_SOFTMAX_PV
        // valid_length-1 field.  Seven bits represent 1..128 directly.
        patch_ref_overflow = patch_valid_length_invalid ||
          !(npu_cmd_opcode(command_read_q) ==
              NPU_OPCODE_ONLINE_SOFTMAX_PV_I) ||
          !(command_read_q[81:80] == NPU_DTYPE_INT16);
      end else if (patch_target_q == 2'd0) begin
        patch_ref = {
          command_read_q[75:64],
          command_read_q[63:52]
        };
      end else begin
        patch_ref = command_read_q[47:24];
      end
      // 解析被 patch DMA 命令的实际传输字节数，核查末尾地址是否跨越 16 MiB AREF 窗口或环回边界。
      patch_dma_bytes = 23'd0;
      if ((command_read_q[127:122] == 6'd5) ||
          (command_read_q[127:122] == 6'd6)) begin
        unique case ((patch_target_q == 2'd0) ? command_read_q[81:80]
                                              : command_read_q[3:2])
          NPU_DTYPE_INT8:  patch_dma_bytes = {3'd0, command_read_q[23:4]};
          NPU_DTYPE_INT16: patch_dma_bytes = {2'd0, command_read_q[23:4], 1'b0};
          NPU_DTYPE_INT32: patch_dma_bytes = {1'd0, command_read_q[23:4], 2'b00};
          default:         patch_dma_bytes = {3'd0, command_read_q[23:4]};
        endcase
      end else if ((command_read_q[127:122] == 6'd7) &&
                   (patch_target_q == 2'd0)) begin
        unique case (command_read_q[81:80])
          NPU_DTYPE_INT8:  patch_dma_bytes = {3'd0, command_read_q[51:32]};
          NPU_DTYPE_INT16: patch_dma_bytes = {2'd0, command_read_q[51:32], 1'b0};
          NPU_DTYPE_INT32: patch_dma_bytes = {1'd0, command_read_q[51:32], 2'b00};
          default:         patch_dma_bytes = {3'd0, command_read_q[51:32]};
        endcase
      end
      patch_offset_sum = patch_ref[23:0] + patch_delta[23:0];
      patch_end_offset = {1'b0, patch_offset_sum} + {2'd0, patch_dma_bytes};
      patch_aref_end_overflow = (patch_dma_bytes != 23'd0) &&
        patch_end_offset[24] && (patch_end_offset[23:0] != 24'd0);
      patch_ring_end = {12'd0, patch_delta[23:0]} + {13'd0, patch_dma_bytes};
      patch_ring_wrap_overflow = (patch_wrap_log2_q != 8'd0) &&
        (patch_dma_bytes != 23'd0) &&
        (patch_ring_end > {1'b0, patch_ring_bytes_q});
      if (patch_target_q != 2'd2) begin
        patch_ref_overflow = patch_position_invalid ||
          patch_delta[47:24] != 24'd0 ||
          (patch_ref[23:0] > (24'hff_ffff - patch_delta[23:0])) ||
          patch_aref_end_overflow ||
          patch_ring_wrap_overflow;
      end
      if (!patch_ref_overflow) begin
        if (patch_target_q == 2'd2) begin
            patched_command_low[6:0] =
            patch_valid_length_signed >= $signed({25'd0, next_online_length})
              ? (next_online_length[6:0] - 7'd1) :
                (patch_valid_length - 7'd1);
          if (patch_loop_relative_q && (loop_iteration_q != 0))
            patched_command_low[18:17] = 2'd1;
        end else if (patch_target_q == 2'd0) begin
          patched_command_low[63:52] = patch_offset_sum[11:0];
          patched_command_high[11:0] = patch_offset_sum[23:12];
        end else begin
          patched_command_low[47:24] = patch_offset_sum;
        end
      end
    end
  end
  assign sequence_pop = dispatch_pop ||
    ((state_q == SEQ_LOAD_COMMAND) &&
     (loaded_command_is_guard || loaded_command_is_patch ||
      loaded_command_is_loop_begin || loaded_command_is_loop_end ||
      loaded_meta_invalid)) ||
    ((state_q == SEQ_SKIP_COMMANDS) && (buffer_count_q != 0));

  assign loaded_command_is_barrier =
    (npu_cmd_engine(command_read_q) ==
     NPU_ENGINE_CONTROL) &&
    ((npu_cmd_opcode(command_read_q) ==
      NPU_OPCODE_EVENT_REARM) ||
     (npu_cmd_opcode(command_read_q) ==
      NPU_OPCODE_EVENT_REARM_RANGE) ||
     (npu_cmd_opcode(command_read_q) ==
      NPU_OPCODE_SET_WEIGHT_WINDOW) ||
     (npu_cmd_opcode(command_read_q) ==
      NPU_OPCODE_SET_KV_WINDOW));

  assign task_ack_valid_o = busy_q && ack_pending_q;
  assign task_ack_command_id_o = ack_command_id_q;
  assign task_ack_fire = task_ack_valid_o && task_ack_ready_i;
  assign completion_ready_o = !busy_q ||
                            ((!abort_i || halted_q) &&
                             (!ack_pending_q || task_ack_ready_i));
  assign completion_fire = completion_valid_i && completion_ready_o;

  always_comb begin
    ack_pending_after_events = ack_pending_q && !task_ack_fire;
    if (completion_fire && busy_q)
      ack_pending_after_events = 1'b1;
  end

  always_comb begin
    outstanding_after_events = {1'b0, outstanding_q};
    if (command_response_success)
      outstanding_after_events = outstanding_after_events + 1'b1;
    if (completion_fire &&
        ((outstanding_q != 0) || command_response_success))
      outstanding_after_events = outstanding_after_events - 1'b1;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= SEQ_IDLE;
      fetch_state_q <= FETCH_IDLE;
      busy_q <= 1'b0;
      done_q <= 1'b0;
      error_q <= 1'b0;
      error_status_q <= NPU_STATUS_SUCCESS;
      cursor_q <= 48'd0;
      program_base_q <= 48'd0;
      total_count_q <= 32'd0;
      fetched_count_q <= 32'd0;
      submitted_count_q <= 32'd0;
      completed_count_q <= 32'd0;
      processed_count_q <= 32'd0;
      skip_remaining_q <= 16'd0;
      fast_skip_target_q <= 32'd0;
      outstanding_q <= '0;
      buffer_write_ptr_q <= '0;
      buffer_read_ptr_q <= '0;
      buffer_count_q <= '0;
      fetch_beats_remaining_q <= '0;
      fetch_beat_index_q <= '0;
      fetch_base_index_q <= '0;
      fetch_command_count_q <= '0;
      fetch_stored_q <= '0;
      fetch_leading_q <= 0;
      command_low_q <= 64'd0;
      command_high_q <= 64'd0;
      barrier_command_q <= 1'b0;
      halted_q <= 1'b0;
      ack_pending_q <= 1'b0;
      ack_command_id_q <= 12'd0;
      patch_pending_q <= 1'b0;
      patch_loop_relative_q <= 1'b0;
      patch_target_q <= 2'd0;
      patch_wrap_log2_q <= 8'd0;
      patch_stride_q <= 16'd0;
      patch_position_bias_q <= 22'sd0;
      patch_ring_bytes_q <= 35'd0;
      loop_active_q <= 1'b0;
      loop_body_start_q <= 32'd0;
      loop_end_index_q <= 32'd0;
      loop_iteration_q <= 32'd0;
      loop_chunk_log2_q <= 8'd0;
      loop_refetch_started_q <= 1'b0;
    end else begin
      if (clear_i && !busy_q) begin
        done_q <= 1'b0;
        error_q <= 1'b0;
        error_status_q <= NPU_STATUS_SUCCESS;
      end

      if (start_i && !busy_q) begin
        done_q <= 1'b0;
        error_q <= 1'b0;
        error_status_q <= NPU_STATUS_SUCCESS;
        cursor_q <= program_addr_i;
        program_base_q <= program_addr_i;
        total_count_q <= command_count_i;
        fetched_count_q <= 32'd0;
        submitted_count_q <= 32'd0;
        completed_count_q <= 32'd0;
        processed_count_q <= 32'd0;
        skip_remaining_q <= 16'd0;
        fast_skip_target_q <= 32'd0;
        outstanding_q <= '0;
        buffer_write_ptr_q <= '0;
        buffer_read_ptr_q <= '0;
        buffer_count_q <= '0;
        fetch_beats_remaining_q <= '0;
        fetch_beat_index_q <= '0;
        fetch_base_index_q <= '0;
        halted_q <= 1'b0;
        ack_pending_q <= 1'b0;
        barrier_command_q <= 1'b0;
        patch_pending_q <= 1'b0;
        patch_loop_relative_q <= 1'b0;
        patch_target_q <= 2'd0;
        patch_wrap_log2_q <= 8'd0;
        patch_stride_q <= 16'd0;
        patch_position_bias_q <= 22'sd0;
        patch_ring_bytes_q <= 35'd0;
        loop_active_q <= 1'b0;
        loop_body_start_q <= 32'd0;
        loop_end_index_q <= 32'd0;
        loop_iteration_q <= 32'd0;
        loop_chunk_log2_q <= 8'd0;
        loop_refetch_started_q <= 1'b0;
        if (command_count_i == 0) begin
          busy_q <= 1'b0;
          done_q <= 1'b1;
          error_q <= 1'b1;
          error_status_q <= NPU_STATUS_BAD_DESC;
          state_q <= SEQ_IDLE;
          fetch_state_q <= FETCH_IDLE;
        end else if ((program_addr_i[3:0] != 0) ||
                     program_range_overflow) begin
          busy_q <= 1'b0;
          done_q <= 1'b1;
          error_q <= 1'b1;
          error_status_q <= NPU_STATUS_ADDR_FAULT;
          state_q <= SEQ_IDLE;
          fetch_state_q <= FETCH_IDLE;
        end else begin
          busy_q <= 1'b1;
          state_q <= SEQ_WAIT_COMMAND;
          fetch_state_q <= FETCH_PLAN;
        end
      end else if (abort_i && busy_q && !halted_q) begin
        outstanding_q <= outstanding_after_events[OUTSTANDING_W-1:0];
        ack_pending_q <= ack_pending_after_events;
        error_q <= 1'b1;
        if (!error_q)
          error_status_q <= NPU_STATUS_ABORTED;
        halted_q <= 1'b1;
        if(state_q!=SEQ_SEND_HIGH && state_q!=SEQ_WAIT_RESPONSE)
          state_q <= SEQ_WAIT_DRAIN;
        if (fetch_state_q == FETCH_BURST) begin
          if (fetch_response_fire && (fetch_beats_remaining_q == 1)) begin
            fetch_beats_remaining_q <= '0;
            fetch_state_q <= FETCH_IDLE;
          end else begin
            if (fetch_response_fire)
              fetch_beats_remaining_q <= fetch_beats_remaining_q - 1'b1;
            fetch_state_q <= FETCH_ABORT_DRAIN;
          end
        end else if (fetch_state_q != FETCH_ABORT_DRAIN) begin
          fetch_state_q <= FETCH_IDLE;
        end
      end else if (busy_q) begin
        outstanding_q <= outstanding_after_events[OUTSTANDING_W-1:0];
        ack_pending_q <= ack_pending_after_events;

        buffer_count_q <= buffer_count_q + BUFFER_COUNT_W'(fetch_push_count)
                         - BUFFER_COUNT_W'(sequence_pop);

        if (completion_fire)
          ack_command_id_q <= completion_command_id_i;
        if (completion_fire) begin
          if ((outstanding_q == 0) && !command_response_success) begin
            error_q <= 1'b1;
            if (!error_q)
              error_status_q <= NPU_STATUS_BAD_DESC;
          end else begin
            completed_count_q <= completed_count_q + 1'b1;
            if (completion_status_i != NPU_STATUS_SUCCESS) begin
              error_q <= 1'b1;
              if (!error_q)
                error_status_q <= completion_status_i;
            end
          end
        end

        unique case (fetch_state_q)
          FETCH_IDLE: begin
            if (!halted_q && (fetched_count_q < total_count_q) &&
                (free_buffer_slots >=
                 BUFFER_COUNT_W'(next_fetch_command_count)))
              fetch_state_q <= FETCH_PLAN;
          end
          FETCH_PLAN: begin
            if (halted_q || fetched_count_q >= total_count_q) begin
              fetch_state_q <= FETCH_IDLE;
            end else if (fetch_beats_remaining_q != 0) begin
              fetch_state_q <= FETCH_BURST;
            end else if (free_buffer_slots >=
                         BUFFER_COUNT_W'(next_fetch_command_count)) begin
              fetch_command_count_q <= next_fetch_command_count;
              fetch_state_q <= FETCH_REQUEST;
            end
          end
          FETCH_REQUEST: begin
            if (halted_q) begin
              fetch_state_q <= FETCH_IDLE;
            end else if (fetch_beats_remaining_q != 0) begin
              /* A response can already be queued when the command-side
               * state machine returns from a fast-skip/guard transition.
               * Re-enter the burst consumer before issuing another request;
               * otherwise the shared MIF owner can hold a full response FIFO
               * forever while FETCH_REQUEST advertises not-ready. */
              fetch_state_q <= FETCH_BURST;
            end else if (mif_req_valid_o && mif_req_ready_i) begin
              fetch_beats_remaining_q <=
                PREFETCH_BEAT_W'(planned_fetch_beats);
              fetch_leading_q <= MIF_DATA_W==256 && cursor_q[4];
              fetch_stored_q <= '0;
              fetch_beat_index_q <= '0;
              /* Capture the physical command index represented by this
               * burst.  fetched_count_q may include responses from a burst
               * that was aborted by a guard, while the MIF cursor remains
               * authoritative for the address actually being fetched. */
              fetch_base_index_q <=
                32'((cursor_q - program_base_q) >> 4);
              cursor_q <= cursor_q + 48'(fetch_command_count_q << 4);
              fetch_state_q <= FETCH_BURST;
            end
          end
          FETCH_BURST: begin
            if (halted_q) begin
              if (fetch_response_fire && (fetch_beats_remaining_q == 1)) begin
                fetch_beats_remaining_q <= '0;
                fetch_state_q <= FETCH_IDLE;
              end else begin
                if (fetch_response_fire)
                  fetch_beats_remaining_q <= fetch_beats_remaining_q - 1'b1;
                fetch_state_q <= FETCH_ABORT_DRAIN;
              end
            end else if (fetch_response_fire) begin
              fetch_beats_remaining_q <= fetch_beats_remaining_q - 1'b1;
              fetch_beat_index_q <= fetch_beat_index_q + 1'b1;
              if (mif_rsp_status_i != NPU_MEM_OK) begin
                error_q <= 1'b1;
                if (!error_q)
                  error_status_q <= npu_mem_to_task_status(mif_rsp_status_i);
                halted_q <= 1'b1;
                fetch_state_q <= (fetch_beats_remaining_q == 1)
                  ? FETCH_IDLE : FETCH_ABORT_DRAIN;
              end else begin
                if (fetch_push) begin
                  fetched_count_q <= fetched_count_q + 32'(fetch_push_count);
                  fetch_stored_q <= fetch_stored_q + PREFETCH_COUNT_W'(fetch_push_count);
                  if ({1'b0,buffer_write_ptr_q}+BUFFER_COUNT_W'(fetch_push_count)>=BUFFER_COUNT_W'(BUFFER_COMMANDS))
                    buffer_write_ptr_q <= BUFFER_PTR_W'({1'b0,buffer_write_ptr_q}+BUFFER_COUNT_W'(fetch_push_count)-BUFFER_COUNT_W'(BUFFER_COMMANDS));
                  else
                    buffer_write_ptr_q <= buffer_write_ptr_q + BUFFER_PTR_W'(fetch_push_count);
                end
                if (fetch_beats_remaining_q == 1)
                  fetch_state_q <= FETCH_IDLE;
              end
            end
          end
          FETCH_ABORT_DRAIN: begin
            if (fetch_response_fire) begin
              fetch_beats_remaining_q <= fetch_beats_remaining_q - 1'b1;
              if (fetch_beats_remaining_q == 1)
                fetch_state_q <= FETCH_IDLE;
            end
          end
          default: fetch_state_q <= FETCH_IDLE;
        endcase

        unique case (state_q)
          SEQ_WAIT_COMMAND: begin
            if (halted_q) begin
              state_q <= SEQ_WAIT_DRAIN;
            end else if (buffer_count_q != 0) begin
              state_q <= SEQ_LOAD_COMMAND;
            end else if (processed_count_q == total_count_q) begin
              state_q <= SEQ_WAIT_DRAIN;
            end
          end
          SEQ_LOAD_COMMAND: begin
            if (loaded_command_is_guard) begin
              processed_count_q <= loaded_command_index + 1'b1;
              if (buffer_read_ptr_q == BUFFER_PTR_W'(BUFFER_COMMANDS - 1))
                buffer_read_ptr_q <= '0;
              else
                buffer_read_ptr_q <= buffer_read_ptr_q + 1'b1;
              if (patch_pending_q || !loaded_guard_valid ||
                  (32'(loaded_guard_skip_count) >
                   (total_count_q - loaded_command_index - 1'b1))) begin
                error_q <= 1'b1;
                if (!error_q)
                  error_status_q <= NPU_STATUS_BAD_DESC;
                halted_q <= 1'b1;
                state_q <= SEQ_WAIT_DRAIN;
              end else if (loaded_guard_take) begin
                /* Large inactive chunks are common at short context lengths
                 * (for a 32K ring, position zero skips 255 chunks).  Walking
                 * every skipped command through the small prefetch FIFO
                 * makes startup proportional to the entire graph.  Once the
                 * guard itself is validated, discard the buffered body and
                 * jump the DDR cursor to the first command after it.  The
                 * in-flight burst, if any, is drained before the jump so the
                 * MIF protocol remains ordered.  Small skips keep the legacy
                 * FIFO path, preserving its fine-grained backpressure. */
                if (loaded_guard_skip_count >= 16'(BUFFER_COMMANDS)) begin
                  fast_skip_target_q <= loaded_command_index + 1'b1 +
                                        32'(loaded_guard_skip_count);
                  buffer_count_q <= '0;
                  buffer_read_ptr_q <= '0;
                  buffer_write_ptr_q <= '0;
                  skip_remaining_q <= '0;
                  if (fetch_state_q == FETCH_BURST) begin
                    if (fetch_response_fire &&
                        (fetch_beats_remaining_q == 1)) begin
                      fetch_beats_remaining_q <= '0;
                      fetch_state_q <= FETCH_IDLE;
                    end else begin
                      if (fetch_response_fire)
                        fetch_beats_remaining_q <=
                          fetch_beats_remaining_q - 1'b1;
                      fetch_state_q <= FETCH_ABORT_DRAIN;
                    end
                  end else begin
                    fetch_state_q <= FETCH_IDLE;
                  end
                  state_q <= SEQ_FAST_SKIP_WAIT;
                end else begin
                  skip_remaining_q <= loaded_guard_skip_count;
                  state_q <= SEQ_SKIP_COMMANDS;
                end
              end else if (loaded_command_index + 1'b1 == total_count_q) begin
                state_q <= SEQ_WAIT_DRAIN;
              end else begin
                state_q <= SEQ_WAIT_COMMAND;
              end
            end else if (loaded_command_is_patch) begin
              processed_count_q <= processed_count_q + 1'b1;
              if (buffer_read_ptr_q == BUFFER_PTR_W'(BUFFER_COMMANDS - 1))
                buffer_read_ptr_q <= '0;
              else
                buffer_read_ptr_q <= buffer_read_ptr_q + 1'b1;
              if (!loaded_patch_valid || patch_pending_q ||
                  (processed_count_q + 1'b1 == total_count_q)) begin
                error_q <= 1'b1;
                if (!error_q)
                  error_status_q <= NPU_STATUS_BAD_DESC;
                halted_q <= 1'b1;
                state_q <= SEQ_WAIT_DRAIN;
              end else begin
                patch_pending_q <= 1'b1;
                patch_loop_relative_q <= loaded_patch_loop_relative;
                patch_target_q <= loaded_patch_target;
                patch_wrap_log2_q <= loaded_patch_wrap_log2;
                patch_stride_q <= loaded_patch_stride;
                patch_position_bias_q <= loaded_patch_position_bias;
                state_q <= SEQ_WAIT_COMMAND;
              end
            end else if (loaded_command_is_loop_begin) begin
              processed_count_q <= loaded_command_index + 1'b1;
              if (buffer_read_ptr_q == BUFFER_PTR_W'(BUFFER_COMMANDS - 1))
                buffer_read_ptr_q <= '0;
              else
                buffer_read_ptr_q <= buffer_read_ptr_q + 1'b1;
              if (patch_pending_q || !loaded_loop_begin_valid ||
                  (runtime_valid_tokens_i == 0)) begin
                error_q <= 1'b1;
                if (!error_q)
                  error_status_q <= NPU_STATUS_BAD_DESC;
                halted_q <= 1'b1;
                state_q <= SEQ_WAIT_DRAIN;
              end else begin
                loop_active_q <= 1'b1;
                loop_body_start_q <= loaded_command_index + 1'b1;
                loop_end_index_q <= loaded_command_index + 1'b1 +
                                    32'(loaded_loop_body_commands);
                loop_iteration_q <= 32'd0;
                loop_chunk_log2_q <= loaded_loop_chunk_log2;
                state_q <= SEQ_WAIT_COMMAND;
              end
            end else if (loaded_command_is_loop_end) begin
              if (buffer_read_ptr_q == BUFFER_PTR_W'(BUFFER_COMMANDS - 1))
                buffer_read_ptr_q <= '0;
              else
                buffer_read_ptr_q <= buffer_read_ptr_q + 1'b1;
              if (patch_pending_q || !loaded_loop_end_valid ||
                  (runtime_loop_iterations == 0)) begin
                processed_count_q <= loaded_command_index + 1'b1;
                error_q <= 1'b1;
                if (!error_q)
                  error_status_q <= NPU_STATUS_BAD_DESC;
                halted_q <= 1'b1;
                state_q <= SEQ_WAIT_DRAIN;
              end else if (loop_iteration_q + 1'b1 <
                           runtime_loop_iterations) begin
                /* Drop prefetched commands after END, drain the current
                 * body, then re-fetch the single physical body. */
                buffer_count_q <= '0;
                buffer_read_ptr_q <= '0;
                buffer_write_ptr_q <= '0;
                if (fetch_state_q == FETCH_BURST) begin
                  if (fetch_response_fire &&
                      (fetch_beats_remaining_q == 1)) begin
                    fetch_beats_remaining_q <= '0;
                    fetch_state_q <= FETCH_IDLE;
                  end else begin
                    if (fetch_response_fire)
                      fetch_beats_remaining_q <=
                        fetch_beats_remaining_q - 1'b1;
                    fetch_state_q <= FETCH_ABORT_DRAIN;
                  end
                end else begin
                  fetch_state_q <= FETCH_IDLE;
                end
                loop_iteration_q <= loop_iteration_q + 1'b1;
                loop_refetch_started_q <= 1'b0;
                state_q <= SEQ_WAIT_LOOP_DRAIN;
              end else begin
                processed_count_q <= loaded_command_index + 1'b1;
                loop_active_q <= 1'b0;
                loop_iteration_q <= 32'd0;
                loop_chunk_log2_q <= 8'd0;
                loop_refetch_started_q <= 1'b0;
                if (loaded_command_index + 1'b1 == total_count_q)
                  state_q <= SEQ_WAIT_DRAIN;
                else
                  state_q <= SEQ_WAIT_COMMAND;
              end
            end else if (loaded_meta_invalid) begin
              processed_count_q <= processed_count_q + 1'b1;
              if (buffer_read_ptr_q == BUFFER_PTR_W'(BUFFER_COMMANDS - 1))
                buffer_read_ptr_q <= '0;
              else
                buffer_read_ptr_q <= buffer_read_ptr_q + 1'b1;
              error_q <= 1'b1;
              if (!error_q)
                error_status_q <= NPU_STATUS_BAD_DESC;
              halted_q <= 1'b1;
              state_q <= SEQ_WAIT_DRAIN;
            end else if (patch_pending_q) begin
              state_q <= SEQ_PATCH_POSITION;
            end else begin
              command_low_q <= command_read_q[63:0];
              command_high_q <= command_read_q[127:64];
              patch_loop_relative_q <= 1'b0;
              barrier_command_q <= loaded_command_is_barrier;
              if (loaded_command_is_barrier &&
                  ((outstanding_after_events != 0) || ack_pending_after_events))
                state_q <= SEQ_WAIT_BARRIER_BEFORE;
              else
                state_q <= SEQ_SEND_LOW;
            end
          end
          SEQ_PATCH_POSITION: begin
            patch_position_signed <= patch_position_signed_next;
            patch_valid_length_signed <= patch_valid_length_signed_next;
            state_q <= SEQ_PATCH_DELTA;
          end
          SEQ_PATCH_DELTA: begin
            patch_delta <= {16'd0, patch_position} * {32'd0, patch_stride_q};
            patch_ring_bytes_q <= (patch_wrap_log2_q != 8'd0)
              ? ({19'd0, patch_stride_q} << patch_wrap_log2_q[4:0]) : 35'd0;
            state_q <= SEQ_PATCH_APPLY;
          end
          SEQ_PATCH_APPLY: begin
            if (patch_ref_overflow) begin
              error_q <= 1'b1;
              if (!error_q)
                error_status_q <= NPU_STATUS_ADDR_FAULT;
              halted_q <= 1'b1;
              state_q <= SEQ_WAIT_DRAIN;
            end else begin
              command_low_q <= patched_command_low;
              command_high_q <= patched_command_high;
              patch_pending_q <= 1'b0;
              patch_loop_relative_q <= 1'b0;
              barrier_command_q <= loaded_command_is_barrier;
              if (loaded_command_is_barrier &&
                  ((outstanding_after_events != 0) || ack_pending_after_events))
                state_q <= SEQ_WAIT_BARRIER_BEFORE;
              else
                state_q <= SEQ_SEND_LOW;
            end
          end
          SEQ_WAIT_BARRIER_BEFORE: begin
            if (halted_q)
              state_q <= SEQ_WAIT_DRAIN;
            else if ((outstanding_after_events == 0) &&
                     !ack_pending_after_events)
              state_q <= SEQ_SEND_LOW;
          end
          SEQ_SEND_LOW: begin
            if(halted_q)
              state_q <= SEQ_WAIT_DRAIN;
            else if (cmd_valid_o && cmd_ready_i)
              state_q <= SEQ_SEND_HIGH;
          end
          SEQ_SEND_HIGH: begin
            if (cmd_valid_o && cmd_ready_i)
              state_q <= SEQ_WAIT_RESPONSE;
          end
          SEQ_WAIT_RESPONSE: begin
            if (command_response_fire) begin
              if (!command_response_success) begin
                error_q <= 1'b1;
                if (!error_q)
                  error_status_q <=
                    (cmd_rsp_data_i[19:12] == NPU_STATUS_SUCCESS)
                      ? NPU_STATUS_BAD_DESC : cmd_rsp_data_i[19:12];
                halted_q <= 1'b1;
                state_q <= SEQ_WAIT_DRAIN;
              end else begin
                submitted_count_q <= submitted_count_q + 1'b1;
                processed_count_q <= processed_count_q + 1'b1;
                if (buffer_read_ptr_q == BUFFER_PTR_W'(BUFFER_COMMANDS - 1))
                  buffer_read_ptr_q <= '0;
                else
                  buffer_read_ptr_q <= buffer_read_ptr_q + 1'b1;
                if (halted_q)
                  state_q <= SEQ_WAIT_DRAIN;
                else if (barrier_command_q)
                  state_q <= SEQ_WAIT_BARRIER_AFTER;
                else if (processed_count_q + 1'b1 == total_count_q)
                  state_q <= SEQ_WAIT_DRAIN;
                else if (outstanding_after_events >=
                         (OUTSTANDING_W + 1)'(MAX_OUTSTANDING))
                  state_q <= SEQ_WAIT_SLOT;
                else
                  state_q <= SEQ_WAIT_COMMAND;
              end
            end
          end
          SEQ_WAIT_SLOT: begin
            if (halted_q)
              state_q <= SEQ_WAIT_DRAIN;
            else if (outstanding_after_events <
                     (OUTSTANDING_W + 1)'(MAX_OUTSTANDING))
              state_q <= SEQ_WAIT_COMMAND;
          end
          SEQ_WAIT_BARRIER_AFTER: begin
            if (halted_q)
              state_q <= SEQ_WAIT_DRAIN;
            else if ((outstanding_after_events == 0) &&
                     !ack_pending_after_events) begin
              if (processed_count_q == total_count_q)
                state_q <= SEQ_WAIT_DRAIN;
              else
                state_q <= SEQ_WAIT_COMMAND;
            end
          end
          SEQ_SKIP_COMMANDS: begin
            if (halted_q) begin
              state_q <= SEQ_WAIT_DRAIN;
            end else if (buffer_count_q != 0) begin
              processed_count_q <= processed_count_q + 1'b1;
              if (buffer_read_ptr_q == BUFFER_PTR_W'(BUFFER_COMMANDS - 1))
                buffer_read_ptr_q <= '0;
              else
                buffer_read_ptr_q <= buffer_read_ptr_q + 1'b1;
              skip_remaining_q <= skip_remaining_q - 1'b1;
              if (skip_remaining_q == 1) begin
                if (processed_count_q + 1'b1 == total_count_q)
                  state_q <= SEQ_WAIT_DRAIN;
                else
                  state_q <= SEQ_WAIT_COMMAND;
              end
            end
          end
          SEQ_FAST_SKIP_WAIT: begin
            /* FETCH_ABORT_DRAIN consumes all responses belonging to the
             * pre-jump burst.  Only then is it safe to replace fetched_count
             * and cursor with the direct target. */
            if (fetch_state_q == FETCH_IDLE) begin
              processed_count_q <= fast_skip_target_q;
              fetched_count_q <= fast_skip_target_q;
              cursor_q <= program_base_q +
                ({16'd0, fast_skip_target_q} << 4);
              buffer_count_q <= '0;
              buffer_read_ptr_q <= '0;
              buffer_write_ptr_q <= '0;
              skip_remaining_q <= '0;
              if (fast_skip_target_q >= total_count_q) begin
                state_q <= SEQ_WAIT_DRAIN;
              end else begin
                fetch_state_q <= FETCH_PLAN;
                state_q <= SEQ_WAIT_COMMAND;
              end
            end
          end
          SEQ_WAIT_LOOP_DRAIN: begin
            if (halted_q) begin
              state_q <= SEQ_WAIT_DRAIN;
            end else if ((fetch_state_q == FETCH_IDLE) &&
                         !loop_refetch_started_q) begin
              /* The command ring was cleared at LOOP_END, so the next
               * physical body can be fetched while the previous body's
               * tasks and ACKs are still draining.  The body is not
               * dispatched until the drain condition below holds. */
              cursor_q <= program_base_q +
                          ({16'd0, loop_body_start_q} << 4);
              fetched_count_q <= loop_body_start_q;
              processed_count_q <= loop_body_start_q;
              fetch_state_q <= FETCH_PLAN;
              loop_refetch_started_q <= 1'b1;
            end else if ((fetch_state_q == FETCH_IDLE) &&
                         loop_refetch_started_q &&
                         (outstanding_after_events == 0) &&
                         !ack_pending_after_events) begin
              loop_refetch_started_q <= 1'b0;
              state_q <= SEQ_WAIT_COMMAND;
            end
          end
          SEQ_WAIT_DRAIN: begin
            if ((outstanding_after_events == 0) &&
                !ack_pending_after_events &&
                (fetch_state_q == FETCH_IDLE)) begin
              state_q <= SEQ_IDLE;
              busy_q <= 1'b0;
              done_q <= 1'b1;
            end
          end
          default: begin
            state_q <= SEQ_IDLE;
            fetch_state_q <= FETCH_IDLE;
            busy_q <= 1'b0;
            done_q <= 1'b1;
            error_q <= 1'b1;
            error_status_q <= NPU_STATUS_BAD_DESC;
          end
        endcase
      end
    end
  end

  initial begin
    if (!(MIF_DATA_W==64 || MIF_DATA_W==128 || MIF_DATA_W==256))
      $error("MIF_DATA_W must be 64, 128 or 256");
    if ((MAX_OUTSTANDING == 0) || (MAX_OUTSTANDING > 32))
      $error("MAX_OUTSTANDING must be in 1..32");
    if ((CMD_FIFO_DEPTH == 0) || (CMD_FIFO_DEPTH > 255))
      $error("CMD_FIFO_DEPTH must be in 1..255");
    if ((PREFETCH_COMMANDS == 0) || (PREFETCH_COMMANDS > 8))
      $error("PREFETCH_COMMANDS must be in 1..8");
  end
endmodule
