`timescale 1ns/1ps

/*
 * Materialize descriptor-only cmd128 operations before TaskScheduler
 * admission.  The source command remains held by CFE while this unit reads
 * the 256-byte descriptor, so a successful command response means both the
 * command and its complete descriptor have entered the scheduler together.
 */
module npu_external_desc_loader #(
  /* Descriptor index aliases are checked against the full address/opcode
   * tag, so reducing this power-of-two capacity can lower BRAM use without
   * changing correctness; it may only lower the cache hit rate. */
  parameter int unsigned DESC_CACHE_ENTRIES = 512,
  /*
   * Internal task contexts only carry defined descriptor bytes.  The
   * software-visible external record remains 256 bytes; bytes above this
   * width are streamed and checked where the opcode ABI reserves them.
   * 1728 bits covers the current GROUP_REQUANT summary fields through byte 0xd7.
   */
  parameter int unsigned DESC_CONTEXT_W = 2048
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          abort_i,

  input  logic          cmd_valid_i,
  output logic          cmd_ready_o,
  input  logic [127:0]  cmd_i,
  output logic          cmd_valid_o,
  input  logic          cmd_ready_i,
  output logic [127:0]  cmd_o,
  output logic          desc_present_o,
  output logic          desc_valid_o,
  output logic [2047:0] desc_flat_o,

  output logic          mif_req_valid_o,
  input  logic          mif_req_ready_i,
  output logic          mif_req_write_o,
  output logic [47:0]   mif_req_addr_o,
  output logic [63:0]   mif_req_wdata_o,
  output logic [7:0]    mif_req_wstrb_o,
  output logic [7:0]    mif_req_burst_len_o,
  input  logic          mif_rsp_valid_i,
  output logic          mif_rsp_ready_o,
  input  logic [63:0]   mif_rsp_rdata_i,
  input  logic [2:0]    mif_rsp_status_i,

  output logic          idle_o
);
  import npu_rtl_pkg::*;

  typedef enum logic [3:0] {
    LOAD_IDLE,
    LOAD_CACHE_LOOKUP,
    LOAD_CACHE_READ,
    LOAD_MQR_BASE,
    LOAD_MQR_COLUMNS,
    LOAD_MQR_PRODUCT,
    LOAD_MQR_OUTPUT,
    LOAD_REQUEST,
    LOAD_RESPONSE,
    LOAD_OUTPUT,
    LOAD_ABORT_DRAIN
  } load_state_e;

  load_state_e state_q;
  // 只保留 admission 之后继续使用的命令字段；其余 cmd128 位在此模块不再读取。
  logic [39:0] command_address_q;
  logic [5:0] command_opcode_q;
  logic [1:0] command_phase_q;
  logic [47:0] descriptor_base_q;
  logic [5:0] beat_index_q;
  logic [5:0] response_beats_q;
  logic [5:0] request_beats;
  logic [9:0] beats_to_4k;
  logic [47:0] request_addr;
  logic failed_q;
  localparam int unsigned DESC_CONTEXT_BEATS = DESC_CONTEXT_W / 64;
  localparam int unsigned GROUP_REQUANT_DEFINED_BEATS = 27;
  logic [DESC_CONTEXT_W-1:0] descriptor_q;
  localparam int unsigned DESC_CACHE_INDEX_W = $clog2(DESC_CACHE_ENTRIES);
  logic [DESC_CACHE_ENTRIES-1:0] descriptor_cache_valid_q;
  (* ram_style = "block" *) logic [39:0] descriptor_cache_tag_q
      [0:DESC_CACHE_ENTRIES-1];
  (* ram_style = "block" *) logic [5:0] descriptor_cache_opcode_q
      [0:DESC_CACHE_ENTRIES-1];
  logic [DESC_CACHE_INDEX_W-1:0] descriptor_cache_index;
  logic descriptor_cache_lookup_valid_q;
  logic [39:0] descriptor_cache_tag_read_q;
  logic [5:0] descriptor_cache_opcode_read_q;
  logic [63:0] descriptor_cache_word;
  logic [5:0] cache_word_issue_q, cache_word_response_q;
  // 与 BRAM 同步读及输出寄存两级逐拍对齐；回放吞吐保持一字/拍。
  logic [1:0] cache_word_pending_q;
  wire cache_word_read = state_q == LOAD_CACHE_READ &&
                         cache_word_issue_q < 6'(DESC_CONTEXT_BEATS);
  wire cache_word_write = state_q == LOAD_RESPONSE && response_fire &&
      mif_rsp_status_i == NPU_MEM_OK && beat_index_q < 6'(DESC_CONTEXT_BEATS);
  // Both paths transfer one native MIF word per cycle. No 2048-bit cache
  // read register or whole-descriptor write mux is required. A failed miss
  // invalidates its set before any partial payload can overwrite an old tag.
  npu_sync_sdp_ram #(.WIDTH(64), .DEPTH(DESC_CACHE_ENTRIES*32),
                    .BLOCK_RAM(1'b1), .OUTPUT_REGISTER(1'b1)) u_descriptor_payload_ram (
    .clk_i(clk_i), .write_valid_i(cache_word_write),
    .write_addr_i({command_address_q[8 +: DESC_CACHE_INDEX_W], beat_index_q[4:0]}),
    .write_data_i(mif_rsp_rdata_i), .read_valid_i(cache_word_read),
    .read_addr_i({command_address_q[8 +: DESC_CACHE_INDEX_W], cache_word_issue_q[4:0]}),
    .read_data_o(descriptor_cache_word)
  );
  wire descriptor_word_update = cache_word_write ||
      (state_q == LOAD_CACHE_READ && cache_word_pending_q[1]);
  wire [4:0] descriptor_word_index = state_q == LOAD_CACHE_READ
      ? cache_word_response_q[4:0] : beat_index_q[4:0];
  wire [63:0] descriptor_word_data = state_q == LOAD_CACHE_READ
      ? descriptor_cache_word : mif_rsp_rdata_i;
  logic          group_requant_cache_valid_q;
  logic [DESC_CONTEXT_W-1:0] group_requant_template_descriptor_q;
  logic          group_requant_template_valid_q;
  logic [DESC_CONTEXT_W-1:0] continuation_descriptor;
  logic command_is_external;
  logic command_is_continue;
  logic command_is_inline;
  logic command_is_dynamic_inline;
  logic command_needs_materialize;
  logic command_address_valid;
  logic continuation_valid;
  logic [DESC_CONTEXT_W-1:0] inline_descriptor;
  logic [1:0] inline_phase;
  logic [31:0] inline_columns;
  logic inline_valid;
  logic [DESC_CONTEXT_W-1:0] dynamic_a8_inline_descriptor;
  logic dynamic_a8_inline_valid;
  logic [12:0] dynamic_a8_inline_length;
  logic [1:0] dynamic_a8_inline_dtype;
  logic [7:0] continuation_version;
  logic [31:0] continuation_phase;
  logic [31:0] continuation_n;
  logic [31:0] continuation_base;
  logic [31:0] continuation_columns;
  logic [28:0] continuation_profile_word_product;
  logic [31:0] continuation_profile_bytes;
  logic [31:0] continuation_wide_bytes;
  logic [31:0] continuation_output_bytes;
  logic [31:0] continuation_shift_addr;
  logic [31:0] inline_shift_addr;
  logic [31:0] continuation_weight_addr;
  logic [31:0] continuation_profile_addr;
  logic [31:0] continuation_wide_addr;
  logic [31:0] continuation_output_addr;
  logic [28:0] inline_profile_word_product;
  logic [31:0] inline_profile_bytes;
  logic mqr_inline_q;
  logic [31:0] mqr_base_q, mqr_columns_q;
  logic [28:0] mqr_profile_product_q;
  logic [24:0] mqr_group_count;
  logic [4:0] mqr_group_words;
  wire [7:0] mqr_version = mqr_inline_q
    ? group_requant_template_descriptor_q[7:0] : descriptor_q[7:0];
  wire [31:0] mqr_n = mqr_inline_q
    ? group_requant_template_descriptor_q[16'h44*8 +: 32]
    : descriptor_q[16'h44*8 +: 32];
  wire [31:0] mqr_remaining = mqr_n - mqr_base_q;
  assign mqr_group_count = mqr_inline_q
    ? group_requant_template_descriptor_q[16'h48*8+7 +: 25]
    : descriptor_q[16'h48*8+7 +: 25];
  assign mqr_group_words = mqr_version == 8'd3
    ? (mqr_columns_q[4:0] + 1'b1) >> 1 : mqr_columns_q[4:0];
  logic request_fire;
  logic response_fire;
  logic response_last;
  logic output_fire;

  /* Opcode 49 is the compact inline ONLINE_SOFTMAX_PV command.  Only
   * descriptor-only GROUP_REQUANT/DYNAMIC commands enter this loader; treating 49 as
   * external would reject its score/value AREFs before the shared decoder. */
  assign command_is_external = cmd_i[127:122] == 6'd48 ||
                               cmd_i[127:122] == 6'd50;
  assign command_is_continue =
    cmd_i[127:122] == NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE;
  assign command_is_inline =
    cmd_i[127:122] == NPU_CMD_FIELD_GROUP_REQUANT_INLINE;
  assign command_is_dynamic_inline =
    cmd_i[127:122] == NPU_CMD_FIELD_DYNAMIC_A8_INLINE;
  assign command_needs_materialize =
    command_is_external || command_is_continue || command_is_inline ||
    command_is_dynamic_inline;
  assign command_address_valid = cmd_i[79:64] == 16'd0 &&
                                 cmd_i[63:40] == 24'd0 &&
                                 cmd_i[5:0] == 6'd0;

  /* Generated descriptors are 256-byte records, but the descriptor suffix
   * itself is only required to be 64-byte aligned by the command ABI.  Q25
   * packages can therefore place the first record at an address whose bits
   * [7:6] are non-zero.  Bits [8 +: INDEX_W] still provide an inexpensive
   * set index; the full pointer and opcode remain tags, so collisions only
   * cause a miss and can never create an alias hit. */
  /* Use the low index bits as a direct-mapped set.  With a 256-entry cache,
   * the Qwen package's 265 records alias six pairs; full tags turn those
   * collisions into misses rather than false hits. */
  assign descriptor_cache_index = cmd_i[8 +: DESC_CACHE_INDEX_W];

  /*
   * GROUP_REQUANT tiled descriptors differ only in tile-local L1 addresses, tile
   * index and tail widths.  Keep the last materialized descriptor in the
   * frontend and rebuild the next tile without another 256-byte DDR read.
   * Payload layout is four byte addresses:
   *   [19:0] weights, [39:20] profile,
   *   [59:40] wide accumulator, [79:60] output.
   */
  always_comb begin
    continuation_descriptor = descriptor_q;
    continuation_version = descriptor_q[7:0];
    continuation_n = descriptor_q[16'h44 * 8 +: 32];
    continuation_phase = descriptor_q[16'h58 * 8 +: 32];
    continuation_base = mqr_base_q;
    continuation_columns = mqr_columns_q;
    /* Only 25 x 5 useful operand bits participate.  The legacy expression
     * widened both operands to 32 bits before multiplication, obscuring this
     * bound from synthesis.  The 29-bit result preserves the low 32 bits
     * after the final <<3, including the descriptor ABI's wrap behavior. */
    continuation_profile_word_product = mqr_profile_product_q;
    continuation_profile_bytes =
      32'd64 + {continuation_profile_word_product, 3'b000};
    continuation_wide_bytes = continuation_columns *
      (continuation_version == 8'd3 ? 32'd8 : 32'd16);
    continuation_output_bytes =
      continuation_phase == 32'd3
        ? continuation_columns << 1
        : descriptor_q[16'h78 * 8 +: 32];
    continuation_shift_addr =
      descriptor_q[16'h90 * 8 +: 32] +
      descriptor_q[16'h54 * 8 +: 32];
    inline_shift_addr = group_requant_template_descriptor_q[16'h90 * 8 +: 32];
    continuation_weight_addr = {12'd0, cmd_i[19:0]};
    continuation_profile_addr = {12'd0, cmd_i[39:20]};
    continuation_wide_addr = {12'd0, cmd_i[59:40]};
    continuation_output_addr = {12'd0, cmd_i[79:60]};

    continuation_descriptor[16'h10 * 8 +: 64] =
      {44'd0, cmd_i[19:0]};
    continuation_descriptor[16'h18 * 8 +: 64] =
      {44'd0, cmd_i[39:20]};
    continuation_descriptor[16'h20 * 8 +: 64] =
      {44'd0, cmd_i[79:60]};
    continuation_descriptor[16'h30 * 8 +: 64] =
      {44'd0, cmd_i[59:40]};
    continuation_descriptor[16'h50 * 8 +: 32] = continuation_base;
    continuation_descriptor[16'h54 * 8 +: 32] = continuation_columns;
    continuation_descriptor[16'h5c * 8 +: 32] = {
      30'd0,
      continuation_base + continuation_columns == continuation_n,
      1'b0
    };
    continuation_descriptor[16'h70 * 8 +: 64] =
      {32'd0, continuation_profile_bytes};
    continuation_descriptor[16'h78 * 8 +: 64] =
      {32'd0, continuation_output_bytes};
    continuation_descriptor[16'h88 * 8 +: 64] =
      {32'd0, continuation_wide_bytes};
    continuation_descriptor[16'h90 * 8 +: 64] =
      {32'd0, continuation_shift_addr};
    continuation_descriptor[16'ha8 * 8 +: 32] = continuation_columns;

    continuation_valid = group_requant_cache_valid_q &&
      (continuation_version == 8'd2 || continuation_version == 8'd3) &&
      (continuation_phase == 32'd1 || continuation_phase == 32'd3) &&
      !descriptor_q[16'h5c * 8 + 1] &&
      continuation_columns != 0 &&
      continuation_base + continuation_columns <= continuation_n &&
      continuation_weight_addr != 0 &&
      continuation_profile_addr != 0 &&
      continuation_wide_addr != 0 &&
      continuation_output_addr != 0 &&
      continuation_weight_addr +
        descriptor_q[16'h68 * 8 +: 32] <= 32'h0010_0000 &&
      continuation_profile_addr + continuation_profile_bytes <=
        32'h0010_0000 &&
      continuation_wide_addr + continuation_wide_bytes <= 32'h0010_0000 &&
      continuation_output_addr + continuation_output_bytes <=
        32'h0010_0000 &&
      continuation_shift_addr + continuation_columns <= 32'h0010_0000;

    /* GROUP_REQUANT_INLINE is the compressed first-tile/phase form.  It reuses the
     * cached ACCUM template, keeps all invariant fields, and supplies only
     * the four tile-local addresses in the cmd128 payload.  timeout_class
     * (cmd[83:82]) is interpreted as the requested GROUP_REQUANT phase only for this
     * opcode; scheduler timeout handling does not consume that field. */
    inline_phase = command_phase_q;
    inline_descriptor = group_requant_template_descriptor_q;
    inline_columns = mqr_columns_q;
    inline_descriptor[16'h10 * 8 +: 64] = {44'd0, cmd_i[19:0]};
    inline_descriptor[16'h18 * 8 +: 64] = {44'd0, cmd_i[39:20]};
    inline_descriptor[16'h20 * 8 +: 64] = {44'd0, cmd_i[79:60]};
    inline_descriptor[16'h30 * 8 +: 64] = {44'd0, cmd_i[59:40]};
    inline_descriptor[16'h50 * 8 +: 32] = 32'd0;
    inline_descriptor[16'h54 * 8 +: 32] = inline_columns;
    inline_descriptor[16'h58 * 8 +: 32] = {30'd0, inline_phase};
    /* REDUCE consumes the complete ACCUM tile set in one command.  It is
     * therefore both the first and final phase of its reduction stream even
     * when one command still carries only the first tile's local columns.
     * FINAL, in contrast, remains a normal tiled stream and marks last only
     * when its tile covers the complete N dimension. */
    inline_descriptor[16'h5c * 8 +: 32] = inline_phase == 2'd2
      ? 32'd3
      : {
          30'd0,
          inline_columns == group_requant_template_descriptor_q[16'h44 * 8 +: 32],
          1'b1
        };
    inline_profile_word_product = mqr_profile_product_q;
    inline_profile_bytes =
      32'd64 + {inline_profile_word_product, 3'b000};
    inline_descriptor[16'h70 * 8 +: 64] = {32'd0, inline_profile_bytes};
    inline_descriptor[16'h78 * 8 +: 64] =
      {32'd0, inline_columns << 1};
    inline_descriptor[16'h88 * 8 +: 64] =
      {32'd0, inline_columns *
        (group_requant_template_descriptor_q[7:0] == 8'd3 ? 32'd8 : 32'd16)};
    inline_valid = group_requant_template_valid_q &&
        (group_requant_template_descriptor_q[7:0] == 8'd2 ||
         group_requant_template_descriptor_q[7:0] == 8'd3) &&
      group_requant_template_descriptor_q[16'h50 * 8 +: 32] == 32'd0 &&
      inline_columns != 0 && inline_columns <= 32'd16 &&
      inline_columns <= group_requant_template_descriptor_q[16'h44 * 8 +: 32] &&
      (inline_phase == 2'd1 || inline_phase == 2'd2 || inline_phase == 2'd3) &&
      continuation_weight_addr != 0 &&
      continuation_profile_addr != 0 &&
      continuation_wide_addr != 0 &&
      continuation_output_addr != 0 &&
      continuation_weight_addr +
        group_requant_template_descriptor_q[16'h68 * 8 +: 32] <= 32'h0010_0000 &&
      continuation_profile_addr +
        inline_descriptor[16'h70 * 8 +: 32] <= 32'h0010_0000 &&
      continuation_wide_addr +
        inline_descriptor[16'h88 * 8 +: 32] <= 32'h0010_0000 &&
      continuation_output_addr +
        inline_descriptor[16'h78 * 8 +: 32] <= 32'h0010_0000 &&
      inline_shift_addr + inline_columns <= 32'h0010_0000;

    /* DYNAMIC_A8_INLINE uses the same 80-bit payload convention as the
     * cached GROUP_REQUANT tile form:
     *   [19:0] source, [39:20] M4TS state, [59:40] packed A8 destination,
     *   [72:60] element count, [74:73] source dtype (INT8 or INT32),
     *   [79:75] reserved.  The scale is deliberately absent; Complex
     * computes it from this row and publishes M_A/N_A in M4TS. */
    dynamic_a8_inline_descriptor = '0;
    dynamic_a8_inline_length = cmd_i[72:60];
    dynamic_a8_inline_dtype = cmd_i[74:73];
    dynamic_a8_inline_descriptor[7:0] = 8'd1;
    dynamic_a8_inline_descriptor[15:8] = 8'd4;
    dynamic_a8_inline_descriptor[23:16] = 8'd0;
    dynamic_a8_inline_descriptor[31:24] = 8'd1;
    dynamic_a8_inline_descriptor[16'h08 * 8 +: 64] =
      {44'd0, cmd_i[19:0]};
    dynamic_a8_inline_descriptor[16'h10 * 8 +: 64] =
      {44'd0, cmd_i[39:20]};
    dynamic_a8_inline_descriptor[16'h20 * 8 +: 64] =
      {44'd0, cmd_i[59:40]};
    dynamic_a8_inline_descriptor[16'h38 * 8 +: 32] =
      32'h0001_1044 | {30'd0, dynamic_a8_inline_dtype};
    dynamic_a8_inline_descriptor[16'h3c * 8 +: 32] =
      {22'd0, cmd_i[121:112]};
    dynamic_a8_inline_descriptor[16'h40 * 8 +: 32] = 32'd1;
    dynamic_a8_inline_descriptor[16'h44 * 8 +: 32] =
      {19'd0, dynamic_a8_inline_length};
    dynamic_a8_inline_descriptor[16'h48 * 8 +: 32] =
      {19'd0, dynamic_a8_inline_length};
    dynamic_a8_inline_descriptor[16'h4c * 8 +: 32] = 32'd24;
    dynamic_a8_inline_descriptor[16'h50 * 8 +: 32] =
      (dynamic_a8_inline_dtype == 2'd1)
        ? ((({19'd0, dynamic_a8_inline_length} + 32'd7) >> 3) << 3)
        : ((({19'd0, dynamic_a8_inline_length} + 32'd1) >> 1) << 3);
    dynamic_a8_inline_descriptor[16'h54 * 8 +: 32] = 32'd64;
    dynamic_a8_inline_descriptor[16'h5c * 8 +: 32] =
      ((({19'd0, dynamic_a8_inline_length} + 32'd7) >> 3) << 3);
    dynamic_a8_inline_valid = command_is_dynamic_inline &&
      cmd_i[79:75] == 5'd0 &&
      dynamic_a8_inline_length != 0 &&
      dynamic_a8_inline_length <= 13'd4864 &&
      (dynamic_a8_inline_dtype == 2'd1 ||
       dynamic_a8_inline_dtype == 2'd2) &&
      cmd_i[39:20] != 0 && cmd_i[25:20] == 0 &&
      cmd_i[19:0] != 0 && cmd_i[59:40] != 0 &&
      {12'd0, cmd_i[19:0]} +
        dynamic_a8_inline_descriptor[16'h50 * 8 +: 32] <=
        32'h0010_0000 &&
      {12'd0, cmd_i[39:20]} + 32'd64 <= 32'h0010_0000 &&
      {12'd0, cmd_i[59:40]} +
        {19'd0, dynamic_a8_inline_length} <= 32'h0010_0000;
  end

  /* Stream the complete 256-byte descriptor unless a 4 KiB boundary splits it. */
  assign request_addr = descriptor_base_q +
                        ({42'd0, beat_index_q} << 3);
  assign beats_to_4k = 10'((13'd4096 - {1'b0,
                                        request_addr[11:0]}) >> 3);
  always_comb begin
    request_beats = 6'd32;
    if ((6'd32 - beat_index_q) < request_beats)
      request_beats = 6'd32 - beat_index_q;
    if (beats_to_4k < 10'(request_beats))
      request_beats = 6'(beats_to_4k);
  end

  always_comb begin
    cmd_ready_o = 1'b0;
    cmd_valid_o = 1'b0;
    cmd_o = cmd_i;
    desc_present_o = 1'b0;
    desc_valid_o = 1'b0;
    // Payload is meaningful only with desc_present_o. Keep it independent
    // of the loader phase so the downstream builder sees registered fields.
    desc_flat_o = {{(2048-DESC_CONTEXT_W){1'b0}}, descriptor_q};

    if (state_q == LOAD_IDLE && !command_needs_materialize) begin
      cmd_ready_o = cmd_ready_i;
      cmd_valid_o = cmd_valid_i;
    end else if (state_q == LOAD_OUTPUT) begin
      cmd_ready_o = cmd_ready_i;
      cmd_valid_o = cmd_valid_i;
      // CFE holds the source command until cmd_ready_o handshakes. It is
      // identical to the captured command phase; avoiding this phase mux
      // keeps state_q out of the Scheduler inline-address arithmetic cone.
      desc_present_o = 1'b1;
      desc_valid_o = !failed_q;

    end
  end

  assign mif_req_valid_o = state_q == LOAD_REQUEST && !abort_i;
  assign mif_req_write_o = 1'b0;
  assign mif_req_addr_o = request_addr;
  assign mif_req_wdata_o = 64'd0;
  assign mif_req_wstrb_o = 8'd0;
  assign mif_req_burst_len_o = {2'd0, request_beats} - 1'b1;
  assign mif_rsp_ready_o = state_q == LOAD_RESPONSE ||
                           state_q == LOAD_ABORT_DRAIN;
  assign request_fire = mif_req_valid_o && mif_req_ready_i;
  assign response_fire = mif_rsp_valid_i && mif_rsp_ready_o;
  assign response_last = response_beats_q == 6'd1 ||
                         mif_rsp_status_i == NPU_MEM_ADDR;
  assign output_fire = cmd_valid_o && cmd_ready_i;
  assign idle_o = state_q == LOAD_IDLE;

  // Synchronous reads and writes let Vivado map the descriptor cache into
  // BRAM instead of expanding the lookup into LUTs.
  // Cache hits therefore take one extra internal cycle before LOAD_OUTPUT.
  always_ff @(posedge clk_i) begin
    if (state_q == LOAD_IDLE && cmd_valid_i && command_is_external &&
        command_address_valid) begin
      descriptor_cache_lookup_valid_q <=
          descriptor_cache_valid_q[descriptor_cache_index];
      descriptor_cache_tag_read_q <=
          descriptor_cache_tag_q[descriptor_cache_index];
      descriptor_cache_opcode_read_q <=
          descriptor_cache_opcode_q[descriptor_cache_index];
    end
    if (state_q == LOAD_OUTPUT && output_fire &&
        (command_opcode_q == 6'd48 || command_opcode_q == 6'd50) &&
        !failed_q && command_address_q[5:0] == 6'd0) begin
      descriptor_cache_tag_q[
          command_address_q[8 +: DESC_CACHE_INDEX_W]] <= command_address_q;
      descriptor_cache_opcode_q[
          command_address_q[8 +: DESC_CACHE_INDEX_W]] <= command_opcode_q;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= LOAD_IDLE;
      command_address_q <= 40'd0;
      command_opcode_q <= 6'd0;
      command_phase_q <= 2'd0;
      descriptor_base_q <= 48'd0;
      beat_index_q <= 6'd0;
      response_beats_q <= 6'd0;
      failed_q <= 1'b0;
      descriptor_q <= '0;
      mqr_inline_q <= 1'b0;
      mqr_base_q <= 32'd0;
      mqr_columns_q <= 32'd0;
      mqr_profile_product_q <= 29'd0;
      group_requant_cache_valid_q <= 1'b0;
      group_requant_template_descriptor_q <= '0;
      group_requant_template_valid_q <= 1'b0;
      /* The valid vector is the only reset state required for the static
       * descriptor store.  Tags/opcodes/payloads are don't-care while their
       * entry is invalid; leaving those RAM words unreset avoids a reset
       * tree across roughly 1 Mbit of storage and keeps RAM inference
       * possible in FPGA builds. */
      descriptor_cache_valid_q <= '0;
      cache_word_issue_q <= 6'd0;
      cache_word_response_q <= 6'd0;
      cache_word_pending_q <= '0;
    end else begin
      if (abort_i) begin
        failed_q <= 1'b1;
        group_requant_cache_valid_q <= 1'b0;
        group_requant_template_valid_q <= 1'b0;
        descriptor_cache_valid_q <= '0;
        if (state_q == LOAD_RESPONSE ||
            state_q == LOAD_ABORT_DRAIN) begin
          /*
           * An accepted MIF read owns its complete response burst.  Keep
           * consuming it while abort is asserted; otherwise the arbiter
           * would observe ready, lose beats here, and never release owner.
           */
          state_q <= LOAD_ABORT_DRAIN;
          if (response_fire) begin
            response_beats_q <= response_beats_q - 1'b1;
            if (response_last)
              state_q <= LOAD_IDLE;
          end
        end else begin
          state_q <= LOAD_IDLE;
        end
      end else begin
        // One shared native-word insert port for DDR misses and RAM replays.
        // Constant part-selects avoid two independent variable write networks.
        if (descriptor_word_update) begin
          for (integer word_index = 0; word_index < DESC_CONTEXT_BEATS; word_index++)
            if (descriptor_word_index == 5'(word_index))
              descriptor_q[word_index*64 +: 64] <= descriptor_word_data;
        end
        unique case (state_q)
          LOAD_IDLE: begin
            if (cmd_valid_i && command_is_dynamic_inline) begin
              command_address_q <= cmd_i[39:0];
              command_opcode_q <= cmd_i[127:122];
              command_phase_q <= cmd_i[83:82];
              descriptor_q <= dynamic_a8_inline_descriptor;
              failed_q <= !dynamic_a8_inline_valid;
              state_q <= LOAD_OUTPUT;
            end else if (cmd_valid_i && command_is_inline) begin
              command_address_q <= cmd_i[39:0];
              command_opcode_q <= cmd_i[127:122];
              command_phase_q <= cmd_i[83:82];
              mqr_inline_q <= 1'b1;
              state_q <= LOAD_MQR_BASE;
            end else if (cmd_valid_i && command_is_continue) begin
              command_address_q <= cmd_i[39:0];
              command_opcode_q <= cmd_i[127:122];
              command_phase_q <= cmd_i[83:82];
              mqr_inline_q <= 1'b0;
              state_q <= LOAD_MQR_BASE;
            end else if (cmd_valid_i && command_is_external) begin
              command_address_q <= cmd_i[39:0];
              command_opcode_q <= cmd_i[127:122];
              command_phase_q <= cmd_i[83:82];
              descriptor_base_q <= {8'd0, cmd_i[39:0]};
              beat_index_q <= 6'd0;
              response_beats_q <= 6'd0;
              descriptor_q <= '0;
              failed_q <= !command_address_valid;
              group_requant_cache_valid_q <= 1'b0;
              group_requant_template_valid_q <= 1'b0;
              state_q <= command_address_valid
                ? LOAD_CACHE_LOOKUP : LOAD_OUTPUT;
            end
          end
          // Split cached-tile materialization into bounded arithmetic
          // stages. CFE holds cmd_i until LOAD_OUTPUT admission; payload
          // addresses remain stable and no descriptor DDR read is added.
          LOAD_MQR_BASE: begin
            mqr_base_q <= mqr_inline_q ? 32'd0 :
              descriptor_q[16'h50*8 +: 32] + descriptor_q[16'h54*8 +: 32];
            state_q <= LOAD_MQR_COLUMNS;
          end
          LOAD_MQR_COLUMNS: begin
            mqr_columns_q <= mqr_inline_q
              ? group_requant_template_descriptor_q[16'h54*8 +: 32]
              : (mqr_n > mqr_base_q
                  ? (mqr_remaining > 32'd16 ? 32'd16 : mqr_remaining)
                  : 32'd0);
            state_q <= LOAD_MQR_PRODUCT;
          end
          LOAD_MQR_PRODUCT: begin
            mqr_profile_product_q <= {4'd0, mqr_group_count} *
                                     {24'd0, mqr_group_words};
            state_q <= LOAD_MQR_OUTPUT;
          end
          LOAD_MQR_OUTPUT: begin
            descriptor_q <= mqr_inline_q ? inline_descriptor : continuation_descriptor;
            failed_q <= mqr_inline_q ? !inline_valid : !continuation_valid;
            state_q <= LOAD_OUTPUT;
          end
          LOAD_CACHE_LOOKUP: begin
            if (descriptor_cache_lookup_valid_q &&
                descriptor_cache_tag_read_q == command_address_q &&
                descriptor_cache_opcode_read_q == command_opcode_q) begin
              cache_word_issue_q <= 6'd0;
              cache_word_response_q <= 6'd0;
              cache_word_pending_q <= '0;
              failed_q <= 1'b0;
              state_q <= LOAD_CACHE_READ;
            end else begin
              descriptor_cache_valid_q[
                  command_address_q[8 +: DESC_CACHE_INDEX_W]] <= 1'b0;
              state_q <= LOAD_REQUEST;
            end
          end
          LOAD_CACHE_READ: begin
            cache_word_pending_q <= {cache_word_pending_q[0], cache_word_read};
            if (cache_word_read)
              cache_word_issue_q <= cache_word_issue_q + 1'b1;
            if (cache_word_pending_q[1]) begin
              cache_word_response_q <= cache_word_response_q + 1'b1;
              if (cache_word_response_q == 6'(DESC_CONTEXT_BEATS-1))
                state_q <= LOAD_OUTPUT;
            end
          end
          LOAD_REQUEST: begin
            if (request_fire) begin
              response_beats_q <= request_beats;
              state_q <= LOAD_RESPONSE;
            end
          end
          LOAD_RESPONSE: begin
            if (response_fire) begin
              if (mif_rsp_status_i == NPU_MEM_OK) begin
                if (command_opcode_q == 6'd48 &&
                    beat_index_q >= 6'(GROUP_REQUANT_DEFINED_BEATS) &&
                    mif_rsp_rdata_i != 64'd0) begin
                  /* GROUP_REQUANT ABI requires all bytes above the defined 216-byte
                   * context to be zero, whether those beats are stored or
                   * streamed only for validation. */
                  failed_q <= 1'b1;
                end
              end else begin
                failed_q <= 1'b1;
              end
              beat_index_q <= beat_index_q + 1'b1;
              response_beats_q <= response_beats_q - 1'b1;
              if (response_last) begin
                if ((beat_index_q == 6'd31) ||
                    (mif_rsp_status_i == NPU_MEM_ADDR))
                  state_q <= LOAD_OUTPUT;
                else
                  state_q <= LOAD_REQUEST;
              end
            end
          end
          LOAD_OUTPUT: begin
            if (output_fire) begin
              if ((command_opcode_q == 6'd48 ||
                   command_opcode_q == 6'd50) && !failed_q &&
                  command_address_q[5:0] == 6'd0) begin
                descriptor_cache_valid_q[
                  command_address_q[8 +: DESC_CACHE_INDEX_W]] <= 1'b1;
              end
              if ((command_opcode_q == 6'd48 ||
                   command_opcode_q == NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE ||
                   command_opcode_q == NPU_CMD_FIELD_GROUP_REQUANT_INLINE) &&
                  !failed_q &&
                  (descriptor_q[7:0] == 8'd2 ||
                   descriptor_q[7:0] == 8'd3)) begin
                group_requant_cache_valid_q <= 1'b1;
              end else if (command_opcode_q == 6'd48 ||
                           command_opcode_q ==
                             NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE ||
                           command_opcode_q == NPU_CMD_FIELD_GROUP_REQUANT_INLINE) begin
                group_requant_cache_valid_q <= 1'b0;
              end
              if (command_opcode_q == 6'd48 && !failed_q &&
                  (descriptor_q[7:0] == 8'd2 ||
                   descriptor_q[7:0] == 8'd3) &&
                  descriptor_q[16'h58 * 8 +: 32] == 32'd1 &&
                  descriptor_q[16'h50 * 8 +: 32] == 32'd0 &&
                  descriptor_q[16'h5c * 8 + 1] == 1'b0) begin
                group_requant_template_descriptor_q <= descriptor_q;
                group_requant_template_valid_q <= 1'b1;
              end
              state_q <= LOAD_IDLE;
            end
          end
          LOAD_ABORT_DRAIN: begin
            if (response_fire) begin
              response_beats_q <= response_beats_q - 1'b1;
              if (response_last)
                state_q <= LOAD_IDLE;
            end
          end
          default: state_q <= LOAD_IDLE;
        endcase
      end
    end
  end

  initial begin
    if (DESC_CONTEXT_W < 1728 || DESC_CONTEXT_W > 2048 ||
        (DESC_CONTEXT_W % 64) != 0)
      $error("DESC_CONTEXT_W must be 64-bit aligned and in [1728,2048]");
  end
endmodule
