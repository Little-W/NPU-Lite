/* Stream frontend for the public mixed-precision fused FMA instruction.
 *
 * C is the in-place destination: D = A*B+C.  FP32 blocks contain two lanes
 * in one 64-bit beat.  FP16 blocks contain eight lanes in two consecutive
 * beats and drive both four-lane mixed FMA units together.
 */
module npu_complex_mixed_fma_stream (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic          fp16_i,
  input  logic          add_i,
  input  logic          convert_only_i,
  input  logic          f2i_only_i,
  input  logic          input_fixed_i,
  input  logic          output_fixed_i,
  input  logic [4:0]    input_fraction_bits_i,
  input  logic [4:0]    output_fraction_bits_i,
  input  logic [19:0]   src0_base_i,
  input  logic [19:0]   src1_base_i,
  input  logic [19:0]   dst_base_i,
  input  logic [19:0]   row_stride_i,
  input  logic [8:0]    length_i,
  input  logic [5:0]    rows_i,
  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,
  output logic          write_intent_o,
  output logic [19:0]   write_intent_addr_o,
  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [19:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i,
  output logic          fma0_req_valid_o,
  input  logic          fma0_req_ready_i,
  output logic [63:0]   fma0_req_a_o,
  output logic [63:0]   fma0_req_b_o,
  output logic [63:0]   fma0_req_c_o,
  output logic          fma0_req_a_i32_o,
  output logic [4:0]    fma0_req_fraction_bits_o,
  output logic [22:0]   fma0_req_tag_o,
  input  logic          fma0_rsp_valid_i,
  output logic          fma0_rsp_ready_o,
  input  logic [63:0]   fma0_rsp_result_i,
  input  logic [22:0]   fma0_rsp_tag_i,
  output logic          fma1_req_valid_o,
  input  logic          fma1_req_ready_i,
  output logic [63:0]   fma1_req_a_o,
  output logic [63:0]   fma1_req_b_o,
  output logic [63:0]   fma1_req_c_o,
  output logic          fma1_req_a_i32_o,
  output logic [4:0]    fma1_req_fraction_bits_o,
  output logic [22:0]   fma1_req_tag_o,
  input  logic          fma1_rsp_valid_i,
  output logic          fma1_rsp_ready_o,
  input  logic [63:0]   fma1_rsp_result_i,
  input  logic [22:0]   fma1_rsp_tag_i
);
  import npu_engine_pkg::*;

  localparam logic [3:0] SLOT_FREE      = 4'd0;
  localparam logic [3:0] SLOT_FILL      = 4'd1;
  localparam logic [3:0] SLOT_CONVERT_A = 4'd2;
  localparam logic [3:0] SLOT_CONVERT_B = 4'd3;
  localparam logic [3:0] SLOT_CONVERT_C = 4'd4;
  localparam logic [3:0] SLOT_READY     = 4'd5;
  localparam logic [3:0] SLOT_COMPUTE   = 4'd6;
  localparam logic [3:0] SLOT_QUANT_PREP  = 4'd7;
  localparam logic [3:0] SLOT_QUANT_SHIFT = 4'd8;
  localparam logic [3:0] SLOT_QUANT_ROUND = 4'd9;
  localparam logic [3:0] SLOT_QUANT_PACK  = 4'd10;
  localparam logic [3:0] SLOT_WRITE0      = 4'd11;
  localparam logic [3:0] SLOT_WRITE1      = 4'd12;
  typedef enum logic [1:0] {ST_IDLE, ST_RUN, ST_DONE} state_t;

  state_t state_q;
  logic fp16_q, add_q, convert_only_q, f2i_only_q;
  logic input_fixed_q, output_fixed_q;
  logic [4:0] input_fraction_bits_q, output_fraction_bits_q;
  logic alloc_done_q, error_q, prefer_write_q;
  logic [19:0] src0_row_q, src1_row_q, dst_row_q, row_stride_q;
  logic [5:0] rows_q, alloc_row_q;
  logic [8:0] length_q;
  logic [2:0] reads_per_block_q;
  logic [7:0] blocks_per_row_q, alloc_block_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  // At most 63 rows of 511 elements (packed tails round up to 512).
  logic [14:0] progress_q;

  logic [3:0] slot_state_q [0:3];
  logic slot_quant_prep_pending_q [0:3];
  logic [2:0] slot_issue_q [0:3], slot_received_q [0:3];
  wire [63:0] operand_read_data [0:5];
  logic [63:0] slot_result_q [0:3][0:1];
  // Fixed-point output conversion is one four-stage lane pipeline shared by
  // every FP16/FP32 lane and every resident slot.  Raw floating-point FMA
  // traffic bypasses it, while conversion traffic trades a few cycles for a
  // single shifter, rounding adder and saturator instead of eight copies.
  logic quant_source_active_q;
  logic [1:0] quant_source_slot_q;
  logic [2:0] quant_source_lane_q;
  logic quant_shift_valid_q, quant_round_valid_q, quant_pack_valid_q;
  logic [1:0] quant_shift_slot_q, quant_round_slot_q, quant_pack_slot_q;
  logic [2:0] quant_shift_lane_q, quant_round_lane_q, quant_pack_lane_q;
  logic [23:0] quant_sig_q;
  logic signed [8:0] quant_shift_q;
  logic quant_shift_sign_q;
  logic [1:0] quant_shift_special_q;
  logic [32:0] quant_mag_q;
  logic quant_overflow_q, quant_increment_q;
  logic quant_round_sign_q;
  logic [1:0] quant_round_special_q;
  logic [33:0] quant_rounded_q;
  logic quant_pack_sign_q;
  logic [1:0] quant_pack_special_q;
  logic [19:0] slot_read_addr_q [0:3], slot_src1_q [0:3], slot_dst_q [0:3];
  logic [3:0] slot_count_q [0:3];

  wire task_start = task_valid_i && task_ready_o;
  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = {{49{1'b0}}, progress_q};

  logic free_valid;
  logic [1:0] free_slot;
  always_comb begin
    free_valid = 1'b0;
    free_slot = 2'd0;
    for (int unsigned slot = 0; slot < 4; slot++)
      if (!free_valid && slot_state_q[slot] == SLOT_FREE) begin
        free_valid = 1'b1;
        free_slot = 2'(slot);
      end
  end
  wire allocate_slot = state_q == ST_RUN && !error_q &&
      !alloc_done_q && free_valid;

  logic read_valid;
  logic [1:0] read_slot;
  logic [2:0] read_stream;
  logic [19:0] read_addr;
  always_comb begin
    read_valid = 1'b0; read_slot = 2'd0; read_stream = 3'd0;
    read_addr = 20'd0;
    for (int unsigned slot = 0; slot < 4; slot++) begin
      if (!read_valid && slot_state_q[slot] == SLOT_FILL &&
          slot_issue_q[slot] < reads_per_block_q) begin
        read_valid = 1'b1;
        read_slot = 2'(slot);
        read_stream = slot_issue_q[slot];
        read_addr = slot_read_addr_q[slot];
      end
    end
  end

  logic write_valid;
  logic [1:0] write_slot;
  always_comb begin
    write_valid = 1'b0; write_slot = 2'd0;
    for (int unsigned slot = 0; slot < 4; slot++)
      if (!write_valid && (slot_state_q[slot] == SLOT_WRITE0 ||
                           slot_state_q[slot] == SLOT_WRITE1)) begin
        write_valid = 1'b1;
        write_slot = 2'(slot);
      end
  end
  wire write_second = slot_state_q[write_slot] == SLOT_WRITE1;
  logic [3:0] write_lane_count;
  always_comb begin
    if (!fp16_q)
      write_lane_count = slot_count_q[write_slot];
    else if (write_second)
      write_lane_count = slot_count_q[write_slot] - 4'd4;
    else
      write_lane_count = slot_count_q[write_slot] > 4
          ? 4'd4 : slot_count_q[write_slot];
  end
  logic [7:0] write_strb;
  always_comb begin
    if (!fp16_q)
      write_strb = write_lane_count == 1 ? 8'h0f : 8'hff;
    else case (write_lane_count)
      1: write_strb = 8'h03;
      2: write_strb = 8'h0f;
      3: write_strb = 8'h3f;
      default: write_strb = 8'hff;
    endcase
  end

  // The three auxiliary bits are a read stream index for loads and a lane
  // count for stores; request direction makes the fields mutually exclusive.
  logic tag_s_valid, tag_s_ready, tag_m_valid, tag_m_ready;
  logic [25:0] tag_s_data, tag_m_data;
  wire [19:0] tag_addr = tag_m_data[25:6];
  wire tag_write = tag_m_data[5];
  wire [1:0] tag_slot = tag_m_data[4:3];
  wire [2:0] tag_aux = tag_m_data[2:0];
  logic tag_empty_after;
  npu_sync_fifo #(.WIDTH(26), .DEPTH(16), .REGISTER_STORAGE(1'b1)) u_tag_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(tag_s_valid), .s_ready_o(tag_s_ready),
    .s_data_i(tag_s_data), .m_valid_o(tag_m_valid),
    .m_ready_i(tag_m_ready), .m_data_o(tag_m_data),
    .empty_after_o(tag_empty_after)
  );

  wire choose_write = write_valid && (!read_valid || prefer_write_q);
  wire selected_valid = state_q == ST_RUN && !error_q && (read_valid || write_valid);
  wire [19:0] selected_addr = choose_write
      ? slot_dst_q[write_slot] : read_addr;
  wire [63:0] selected_data = choose_write
      ? slot_result_q[write_slot][write_second] : 64'd0;
  wire [7:0] selected_strb = choose_write ? write_strb : 8'd0;
  wire [1:0] selected_slot = choose_write ? write_slot : read_slot;
  wire [2:0] selected_aux = choose_write ? write_lane_count[2:0] : read_stream;
  logic request_queue_ready, request_queue_valid;
  logic [97:0] request_queue_data;
  wire [1:0] queued_slot;
  wire [2:0] queued_aux;
  // Slot progress follows queue admission; the captured payload and owner
  // travel together until L1 accepts them. This is also a timing boundary.
  npu_sync_fifo #(.WIDTH(98), .DEPTH(1)) u_request_fifo (
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(task_start),
    .s_valid_i(selected_valid),.s_ready_o(request_queue_ready),
    .s_data_i({choose_write,selected_addr,selected_data,selected_strb,selected_slot,selected_aux}),
    .m_valid_o(request_queue_valid),.m_ready_i(l1_req_ready_i && tag_s_ready),
    .m_data_o(request_queue_data),.empty_after_o()
  );
  assign {l1_req_write_o,l1_req_addr_o,l1_req_wdata_o,l1_req_wstrb_o,
          queued_slot,queued_aux}=request_queue_data;
  assign l1_req_valid_o=request_queue_valid && tag_s_ready;
  wire request_admit = selected_valid && request_queue_ready;
  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  assign tag_s_valid=request_fire;
  assign tag_s_data={l1_req_addr_o,l1_req_write_o,queued_slot,queued_aux};
  assign write_intent_o=l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o=l1_req_addr_o;
  assign l1_rsp_ready_o=tag_m_valid && (tag_write || !convert_operand);
  assign tag_m_ready=l1_rsp_valid_i && l1_rsp_ready_o;
  wire response_fire=tag_m_ready;

  logic compute_valid;
  logic [1:0] compute_slot;
  always_comb begin
    compute_valid = 1'b0; compute_slot = 2'd0;
    for (int unsigned slot = 0; slot < 4; slot++)
      if (!compute_valid && !(compute_request_q && request_tag_q[1:0] == 2'(slot)) && (slot_state_q[slot] == SLOT_CONVERT_A ||
          slot_state_q[slot] == SLOT_CONVERT_B ||
          slot_state_q[slot] == SLOT_CONVERT_C ||
          slot_state_q[slot] == SLOT_READY)) begin
        compute_valid = 1'b1;
        compute_slot = 2'(slot);
      end
  end
  wire [3:0] compute_phase = request_tag_q[5:2];
  wire conversion_phase = compute_phase == SLOT_CONVERT_A ||
      compute_phase == SLOT_CONVERT_B || compute_phase == SLOT_CONVERT_C;
  logic [2:0] conversion_data_base;
  always_comb begin
    case (compute_phase)
      SLOT_CONVERT_B: conversion_data_base = fp16_q ? 3'd2 : 3'd1;
      SLOT_CONVERT_C: conversion_data_base = fp16_q ? 3'd4 : 3'd2;
      default: conversion_data_base = 3'd0;
    endcase
  end
  wire request_converts_a = convert_only_q || conversion_phase;
  wire [63:0] convert_a0 = fp16_q
      ? operand_read_data[conversion_data_base]
      : {32'd0, operand_read_data[conversion_data_base][31:0]};
  wire [63:0] convert_a1 = fp16_q
      ? operand_read_data[conversion_data_base + 1'b1]
      : {32'd0, operand_read_data[conversion_data_base][63:32]};
  wire [63:0] fma_one = fp16_q ? 64'h3c00_3c00_3c00_3c00 :
                                64'h0000_0000_3f80_0000;
  wire fma_pair_ready = fma0_req_ready_i && fma1_req_ready_i;
  logic compute_request_q;
  wire [63:0] request_a0, request_a1;
  wire [63:0] request_b0, request_b1;
  wire [63:0] request_c0, request_c1;
  wire request_a_i32_q;
  wire [4:0] request_fraction_bits_q;
  logic [22:0] request_tag_q;
  assign request_a0 = request_converts_a ? convert_a0 :
              (fp16_q ? operand_read_data[0] :
              {32'd0, operand_read_data[0][31:0]});
  assign request_a1 = request_converts_a ? convert_a1 :
              (fp16_q ? operand_read_data[1] :
              {32'd0, operand_read_data[0][63:32]});
  assign request_b0 = request_converts_a ? fma_one :
              (add_q || f2i_only_q) ? fma_one :
              (fp16_q ? operand_read_data[2] :
              {32'd0, operand_read_data[1][31:0]});
  assign request_b1 = request_converts_a ? fma_one :
              (add_q || f2i_only_q) ? fma_one :
              (fp16_q ? operand_read_data[3] :
              {32'd0, operand_read_data[1][63:32]});
  assign request_c0 = (request_converts_a || f2i_only_q) ? 64'd0 : add_q ?
              (fp16_q ? operand_read_data[2] :
              {32'd0, operand_read_data[1][31:0]}) :
              (fp16_q ? operand_read_data[4] :
              {32'd0, operand_read_data[2][31:0]});
  assign request_c1 = (request_converts_a || f2i_only_q) ? 64'd0 : add_q ?
              (fp16_q ? operand_read_data[3] :
              {32'd0, operand_read_data[1][63:32]}) :
              (fp16_q ? operand_read_data[5] :
              {32'd0, operand_read_data[2][63:32]});
  assign request_a_i32_q = request_converts_a;
  assign request_fraction_bits_q = input_fraction_bits_q;
  wire compute_capture = state_q == ST_RUN && !error_q &&
      compute_valid && (!compute_request_q || fma_pair_ready);
  // Both physical units carry one logical SIMD block, so commit them atomically.
  assign fma0_req_valid_o = compute_request_q && state_q == ST_RUN &&
      !error_q && fma_pair_ready;
  assign fma1_req_valid_o = fma0_req_valid_o;
  assign fma0_req_a_o = request_a0;
  assign fma1_req_a_o = request_a1;
  assign fma0_req_b_o = request_b0;
  assign fma1_req_b_o = request_b1;
  assign fma0_req_c_o = request_c0;
  assign fma1_req_c_o = request_c1;
  assign fma0_req_a_i32_o = request_a_i32_q;
  assign fma1_req_a_i32_o = request_a_i32_q;
  assign fma0_req_fraction_bits_o = request_fraction_bits_q;
  assign fma1_req_fraction_bits_o = request_fraction_bits_q;
  assign fma0_req_tag_o = request_tag_q;
  assign fma1_req_tag_o = request_tag_q;
  wire fma_input_fire = fma0_req_valid_o;
  wire fma_output_valid = fma0_rsp_valid_i && fma1_rsp_valid_i;
  wire fma_tags_match = fma0_rsp_tag_i == fma1_rsp_tag_i;
  wire [1:0] fma_rsp_slot = fma0_rsp_tag_i[1:0];
  wire [3:0] fma_rsp_phase = fma0_rsp_tag_i[5:2];
  wire fma_rsp_accept = fma_output_valid &&
      (error_q || !fma_tags_match || slot_state_q[fma_rsp_slot] == SLOT_COMPUTE);
  assign fma0_rsp_ready_o = fma_rsp_accept;
  assign fma1_rsp_ready_o = fma_rsp_accept;

  logic quant_prep_valid;
  logic [1:0] quant_prep_slot;
  always_comb begin
    quant_prep_valid = 1'b0;
    quant_prep_slot = 2'd0;
    for (int unsigned slot = 0; slot < 4; slot++) begin
      if (!quant_prep_valid && slot_quant_prep_pending_q[slot]) begin
        quant_prep_valid = 1'b1;
        quant_prep_slot = 2'(slot);
      end
    end
  end
  wire quant_issue_valid = state_q == ST_RUN && !error_q &&
      (quant_source_active_q || quant_prep_valid);
  wire [1:0] quant_issue_slot = quant_source_active_q
      ? quant_source_slot_q : quant_prep_slot;
  wire [2:0] quant_issue_lane = quant_source_active_q
      ? quant_source_lane_q : 3'd0;
  wire quant_issue_last = fp16_q
      ? quant_issue_lane == 3'd7 : quant_issue_lane == 3'd1;

  wire all_slots_free = slot_state_q[0] == SLOT_FREE &&
      slot_state_q[1] == SLOT_FREE && slot_state_q[2] == SLOT_FREE &&
      slot_state_q[3] == SLOT_FREE;
  // A write releases its slot after the request FIFO captures the complete
  // payload. The request and response-tag FIFOs retain ownership until L1
  // completes it; completion requires both queues empty and every slot free.
  // A separate rows*length counter would duplicate progress_q and its multiplier.
  wire success_complete = alloc_done_q && all_slots_free &&
      !tag_m_valid && !request_queue_valid;
  wire unused_fifo_lookahead = tag_empty_after;

  // Arithmetic data is shared across slots; fixed lane enables avoid
  // read/modify/write muxes for the packed quantization output.
  logic [31:0] quant_fixed_value;
  logic quant_out_of_range;
  always_comb begin
    quant_fixed_value = 32'd0;
    quant_out_of_range = fp16_q ? |quant_rounded_q[33:15] : |quant_rounded_q[33:31];
    if (quant_pack_special_q == 2'd2 || quant_out_of_range)
      quant_fixed_value = fp16_q ? (quant_pack_sign_q ? 32'h0000_8000 : 32'h0000_7fff)
                                : (quant_pack_sign_q ? 32'h8000_0000 : 32'h7fff_ffff);
    else if (quant_pack_special_q == 2'd0)
      quant_fixed_value = quant_pack_sign_q ? (~quant_rounded_q[31:0])+1'b1 : quant_rounded_q[31:0];
  end
  wire capture_result = fma_output_valid && fma_rsp_accept && fma_tags_match && !error_q &&
      fma_rsp_phase != SLOT_CONVERT_A && fma_rsp_phase != SLOT_CONVERT_B && fma_rsp_phase != SLOT_CONVERT_C;
  wire [63:0] capture_result0 = fp16_q ? fma0_rsp_result_i :
      {fma1_rsp_result_i[31:0],fma0_rsp_result_i[31:0]};
  for (genvar slot=0;slot<4;slot++) begin : g_result_slot
    for (genvar word=0;word<2;word++) begin : g_word
      for (genvar lane=0;lane<4;lane++) begin : g_lane
        wire quant_lane_match = fp16_q ? quant_pack_lane_q == 3'(word*4+lane) :
            ((word == 0) && quant_pack_lane_q == 3'(lane/2));
        always_ff @(posedge clk_i) if (reset_n && !task_start) begin
          if (capture_result && fma_rsp_slot == 2'(slot))
            slot_result_q[slot][word][lane*16 +: 16] <= word == 0 ?
                capture_result0[lane*16 +: 16] : fma1_rsp_result_i[lane*16 +: 16];
          if (quant_pack_valid_q && quant_pack_slot_q == 2'(slot) && quant_lane_match)
            slot_result_q[slot][word][lane*16 +: 16] <= fp16_q ?
                quant_fixed_value[15:0] : quant_fixed_value[(lane%2)*16 +: 16];
        end
      end
    end
  end
  // Six word banks preserve all resident slots. Conversion and L1 returns
  // share each 1R1W bank; a conversion return briefly holds an ordinary read
  // response so no bank requires two physical writes in the same cycle.
  wire capture_operand = response_fire &&
      !(l1_rsp_status_i != 0 && !error_q) && !tag_write;
  wire convert_operand = fma_output_valid && fma_rsp_accept &&
      fma_tags_match && !error_q &&
      (fma_rsp_phase == SLOT_CONVERT_A || fma_rsp_phase == SLOT_CONVERT_B ||
       fma_rsp_phase == SLOT_CONVERT_C);
  wire [2:0] converted_base = fma_rsp_phase == SLOT_CONVERT_A ? 3'd0 :
      fma_rsp_phase == SLOT_CONVERT_B ? (fp16_q ? 3'd2 : 3'd1) :
      (fp16_q ? 3'd4 : 3'd2);
  wire [63:0] converted_first = fp16_q ? fma0_rsp_result_i :
      {fma1_rsp_result_i[31:0],fma0_rsp_result_i[31:0]};
  for (genvar word=0;word<6;word++) begin : g_operand_word
    wire converted_word = convert_operand &&
        (converted_base == 3'(word) || (fp16_q && converted_base + 3'd1 == 3'(word)));
    wire input_word = capture_operand && tag_aux == 3'(word);
    wire [63:0] converted_data = converted_base == 3'(word) ?
        converted_first : fma1_rsp_result_i;
    npu_sync_sdp_ram #(.WIDTH(64), .DEPTH(4), .BLOCK_RAM(1'b1)) u_payload (
      .clk_i(clk_i), .write_valid_i(reset_n && !task_start && (converted_word || input_word)),
      .write_addr_i(converted_word ? fma_rsp_slot : tag_slot),
      .write_data_i(converted_word ? converted_data : l1_rsp_rdata_i),
      .read_valid_i(compute_capture), .read_addr_i(compute_slot),
      .read_data_o(operand_read_data[word])
    );
  end

  integer slot_index;
  always_ff @(posedge clk_i) begin
    if (!reset_n) begin
      state_q <= ST_IDLE; fp16_q <= 1'b0; add_q <= 1'b0;
      convert_only_q <= 1'b0; f2i_only_q <= 1'b0;
      input_fixed_q <= 1'b0; output_fixed_q <= 1'b0;
      input_fraction_bits_q <= 5'd0; output_fraction_bits_q <= 5'd0;
      alloc_done_q <= 1'b0;
      error_q <= 1'b0; prefer_write_q <= 1'b0;
      src0_row_q <= 0; src1_row_q <= 0; dst_row_q <= 0; row_stride_q <= 0;
      rows_q <= 0; alloc_row_q <= 0; length_q <= 0; reads_per_block_q <= 0;
      blocks_per_row_q <= 0; alloc_block_q <= 0;
      compute_request_q <= 1'b0;
      quant_source_active_q <= 1'b0;
      quant_source_slot_q <= 2'd0;
      quant_source_lane_q <= 3'd0;
      quant_shift_valid_q <= 1'b0;
      quant_round_valid_q <= 1'b0;
      quant_pack_valid_q <= 1'b0;
      request_tag_q <= 23'd0;
      status_q <= NPU_STATUS_SUCCESS; fault_addr_q <= 0; progress_q <= 0;
      for (slot_index = 0; slot_index < 4; slot_index++) begin
        slot_state_q[slot_index] <= SLOT_FREE;
        slot_quant_prep_pending_q[slot_index] <= 1'b0;
        slot_issue_q[slot_index] <= 0;
        slot_received_q[slot_index] <= 0;
      end
    end else begin
      if (task_start) begin
        state_q <= desc_valid_i ? ST_RUN : ST_DONE;
        fp16_q <= fp16_i; add_q <= add_i;
        convert_only_q <= convert_only_i; f2i_only_q <= f2i_only_i;
        input_fixed_q <= input_fixed_i;
        output_fixed_q <= output_fixed_i;
        input_fraction_bits_q <= input_fraction_bits_i;
        output_fraction_bits_q <= output_fraction_bits_i;
        alloc_done_q <= 1'b0; error_q <= 1'b0;
        prefer_write_q <= 1'b0;
        src0_row_q <= src0_base_i; src1_row_q <= src1_base_i;
        dst_row_q <= dst_base_i; row_stride_q <= row_stride_i;
        rows_q <= rows_i; alloc_row_q <= 0; alloc_block_q <= 0;
        length_q <= length_i;
        reads_per_block_q <= (convert_only_i || f2i_only_i)
            ? (fp16_i ? 3'd2 : 3'd1) :
            add_i ? (fp16_i ? 3'd4 : 3'd2) :
                    (fp16_i ? 3'd6 : 3'd3);
        blocks_per_row_q <= fp16_i
            ? 8'((length_i + 9'd7) >> 3)
            : 8'((length_i + 9'd1) >> 1);
        progress_q <= 0;
        compute_request_q <= 1'b0;
        quant_source_active_q <= 1'b0;
        quant_shift_valid_q <= 1'b0;
        quant_round_valid_q <= 1'b0;
        quant_pack_valid_q <= 1'b0;
        status_q <= desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 0;
        for (slot_index = 0; slot_index < 4; slot_index++) begin
          slot_state_q[slot_index] <= SLOT_FREE;
          slot_quant_prep_pending_q[slot_index] <= 1'b0;
          slot_issue_q[slot_index] <= 0;
          slot_received_q[slot_index] <= 0;
        end
      end else begin
        if (state_q == ST_DONE && done_ready_i) state_q <= ST_IDLE;
        if (allocate_slot) begin
          logic [10:0] consumed, remaining;
          consumed = fp16_q ? {alloc_block_q, 3'b000} :
                              {2'b00, alloc_block_q, 1'b0};
          remaining = {2'b00, length_q} - consumed;
          slot_state_q[free_slot] <= SLOT_FILL;
          slot_quant_prep_pending_q[free_slot] <= 1'b0;
          slot_issue_q[free_slot] <= 0; slot_received_q[free_slot] <= 0;
          slot_read_addr_q[free_slot] <= src0_row_q +
              (fp16_q ? {8'd0, alloc_block_q, 4'b0000} :
                          {9'd0, alloc_block_q, 3'b000});
          slot_src1_q[free_slot] <= src1_row_q +
              (fp16_q ? {8'd0, alloc_block_q, 4'b0000} :
                          {9'd0, alloc_block_q, 3'b000});
          slot_dst_q[free_slot] <= dst_row_q +
              (fp16_q ? {8'd0, alloc_block_q, 4'b0000} :
                          {9'd0, alloc_block_q, 3'b000});
          slot_count_q[free_slot] <= fp16_q
              ? (remaining > 8 ? 4'd8 : remaining[3:0])
              : (remaining > 2 ? 4'd2 : remaining[3:0]);
          if (alloc_block_q + 1'b1 == blocks_per_row_q) begin
            alloc_block_q <= 0;
            if (alloc_row_q + 1'b1 == rows_q) alloc_done_q <= 1'b1;
            else begin
              alloc_row_q <= alloc_row_q + 1'b1;
              src0_row_q <= src0_row_q + row_stride_q;
              src1_row_q <= src1_row_q + row_stride_q;
              dst_row_q <= dst_row_q + row_stride_q;
            end
          end else alloc_block_q <= alloc_block_q + 1'b1;
        end
        if (request_admit) begin
          if (read_valid && write_valid) prefer_write_q <= !choose_write;
          if (choose_write) begin
            if (fp16_q && !write_second && slot_count_q[write_slot] > 4) begin
              slot_state_q[write_slot] <= SLOT_WRITE1;
              slot_dst_q[write_slot] <= slot_dst_q[write_slot] + 20'd8;
            end else slot_state_q[write_slot] <= SLOT_FREE;
          end else begin
            // Per-slot address progression is captured on queue admission.
            // The L1 arbitration path selects registered pointers only.
            for (slot_index = 0; slot_index < 4; slot_index++) begin
              if (read_slot == 2'(slot_index)) begin
                slot_issue_q[slot_index] <= slot_issue_q[slot_index] + 1'b1;
                if (slot_issue_q[slot_index] + 1'b1 < reads_per_block_q) begin
                  if (fp16_q && !slot_issue_q[slot_index][0])
                    slot_read_addr_q[slot_index] <= slot_read_addr_q[slot_index] + 20'd8;
                  else if ((fp16_q && slot_issue_q[slot_index] == 3'd1) ||
                           (!fp16_q && slot_issue_q[slot_index] == 3'd0))
                    slot_read_addr_q[slot_index] <= slot_src1_q[slot_index];
                  else slot_read_addr_q[slot_index] <= slot_dst_q[slot_index];
                end
              end
            end
          end
        end
        if (response_fire) begin
          if (l1_rsp_status_i != 0 && !error_q) begin
            error_q <= 1'b1; status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, tag_addr};
          end else if (tag_write) begin
            progress_q <= progress_q + {12'd0, tag_aux};
          end else begin
            slot_received_q[tag_slot] <= slot_received_q[tag_slot] + 1'b1;
            if (slot_received_q[tag_slot] + 1'b1 == reads_per_block_q)
              slot_state_q[tag_slot] <= input_fixed_q && !convert_only_q
                  ? SLOT_CONVERT_A : SLOT_READY;
          end
        end
        if (fma_input_fire) begin
          slot_state_q[request_tag_q[1:0]] <= SLOT_COMPUTE;
          compute_request_q <= 1'b0;
        end
        // The synchronous RAM outputs are the payload register. Keep them
        // stable until both FMA requests are accepted, then replace in place.
        if (compute_capture) begin
          request_tag_q <= {17'd0, slot_state_q[compute_slot], compute_slot};
          compute_request_q <= 1'b1;
        end
        if (fma_output_valid && fma_rsp_accept) begin
          if (!fma_tags_match && !error_q) begin
            error_q <= 1'b1; status_q <= NPU_STATUS_BAD_DESC;
            fault_addr_q <= 0;
          end else if (!error_q) begin
            if (fma_rsp_phase == SLOT_CONVERT_A ||
                fma_rsp_phase == SLOT_CONVERT_B ||
                fma_rsp_phase == SLOT_CONVERT_C) begin
              slot_state_q[fma_rsp_slot] <=
                  fma_rsp_phase == SLOT_CONVERT_A ? SLOT_CONVERT_B :
                  (fma_rsp_phase == SLOT_CONVERT_B
                      ? (add_q ? SLOT_READY : SLOT_CONVERT_C)
                      : SLOT_READY);
            end else begin
              slot_state_q[fma_rsp_slot] <= output_fixed_q
                  ? SLOT_QUANT_PREP : SLOT_WRITE0;
              slot_quant_prep_pending_q[fma_rsp_slot] <= output_fixed_q;
            end
          end
        end
        quant_shift_valid_q <= quant_issue_valid;
        quant_round_valid_q <= quant_shift_valid_q;
        quant_pack_valid_q <= quant_round_valid_q;

        if (quant_issue_valid) begin : quant_decode_stage
          logic [31:0] raw32;
          logic [15:0] raw16;
          logic [1:0] beat_lane;
          raw32 = 32'd0;
          raw16 = 16'd0;
          beat_lane = quant_issue_lane[1:0];
          quant_shift_slot_q <= quant_issue_slot;
          quant_shift_lane_q <= quant_issue_lane;
          if (fp16_q) begin
            raw16 = quant_issue_lane < 4
                ? slot_result_q[quant_issue_slot][0]
                    [beat_lane*16 +: 16]
                : slot_result_q[quant_issue_slot][1]
                    [beat_lane*16 +: 16];
            quant_shift_sign_q <= raw16[15];
            quant_sig_q <= {13'd0, raw16[14:10] == 0
                ? {1'b0, raw16[9:0]} : {1'b1, raw16[9:0]}};
            quant_shift_q <=
                (raw16[14:10] == 0 ? -9'sd14 :
                  $signed({3'd0, raw16[14:10]}) - 9'sd15) -
                9'sd10 + $signed({4'd0, output_fraction_bits_q});
            quant_shift_special_q <= raw16[14:10] == 5'h1f
                ? (raw16[9:0] == 0 ? 2'd2 : 2'd1)
                : ({raw16[14:10], raw16[9:0]} == 0 ? 2'd1 : 2'd0);
          end else begin
            raw32 = quant_issue_lane == 0
                ? slot_result_q[quant_issue_slot][0][31:0]
                : slot_result_q[quant_issue_slot][0][63:32];
            quant_shift_sign_q <= raw32[31];
            quant_sig_q <= raw32[30:23] == 0
                ? {1'b0, raw32[22:0]} : {1'b1, raw32[22:0]};
            quant_shift_q <=
                (raw32[30:23] == 0 ? -9'sd126 :
                  $signed({1'b0, raw32[30:23]}) - 9'sd127) -
                9'sd23 + $signed({4'd0, output_fraction_bits_q});
            quant_shift_special_q <= raw32[30:23] == 8'hff
                ? (raw32[22:0] == 0 ? 2'd2 : 2'd1)
                : ({raw32[30:23], raw32[22:0]} == 0 ? 2'd1 : 2'd0);
          end
          if (!quant_source_active_q) begin
            slot_quant_prep_pending_q[quant_prep_slot] <= 1'b0;
            slot_state_q[quant_prep_slot] <= SLOT_QUANT_SHIFT;
          end
          if (quant_issue_last) begin
            quant_source_active_q <= 1'b0;
            quant_source_lane_q <= 3'd0;
          end else begin
            quant_source_active_q <= 1'b1;
            quant_source_slot_q <= quant_issue_slot;
            quant_source_lane_q <= quant_issue_lane + 1'b1;
          end
        end

        if (quant_shift_valid_q) begin : quant_shift_stage
          logic [32:0] shifted;
          logic [24:0] quotient_guard;
          logic [23:0] sticky_mask;
          logic [5:0] right_shift;
          logic sticky;
          shifted = 33'd0;
          quotient_guard = 25'd0;
          sticky_mask = 24'd0;
          right_shift = 6'd0;
          sticky = 1'b0;
          quant_round_slot_q <= quant_shift_slot_q;
          quant_round_lane_q <= quant_shift_lane_q;
          quant_round_sign_q <= quant_shift_sign_q;
          quant_round_special_q <= quant_shift_special_q;
          quant_mag_q <= 33'd0;
          quant_overflow_q <= 1'b0;
          quant_increment_q <= 1'b0;
          if (quant_shift_special_q == 0) begin
            if (!quant_shift_q[8]) begin
              // Values beyond these shifts already exceed the signed output
              // range: binary16 has an explicit bit at position 10 and
              // binary32 at position 23.  Detect saturation before the
              // shifter so only the 33 result bits used below are built.
              if ((fp16_q && quant_shift_q > 9'sd5) ||
                  (!fp16_q && quant_shift_q > 9'sd8)) begin
                quant_overflow_q <= 1'b1;
              end else begin
                shifted = {9'd0, quant_sig_q} << quant_shift_q[3:0];
                quant_mag_q <= shifted;
              end
            end else begin
              right_shift = 6'(-quant_shift_q);
              if (right_shift <= (fp16_q ? 6'd11 : 6'd24)) begin
                // One shift returns both quotient and guard.  A second mask
                // collects only the lower sticky bits; this avoids separate
                // halfway generation and a 24-bit remainder comparison.
                quotient_guard = {quant_sig_q, 1'b0} >> right_shift;
                sticky_mask = ~(24'hff_ffff << (right_shift - 1'b1));
                sticky = |(quant_sig_q & sticky_mask);
                quant_mag_q <= {9'd0, quotient_guard[24:1]};
                quant_increment_q <= quotient_guard[0] &&
                    (sticky || quotient_guard[1]);
              end
            end
          end
        end

        if (quant_round_valid_q) begin
          quant_pack_slot_q <= quant_round_slot_q;
          quant_pack_lane_q <= quant_round_lane_q;
          quant_pack_sign_q <= quant_round_sign_q;
          quant_pack_special_q <= quant_round_special_q;
          quant_rounded_q <= {quant_overflow_q, quant_mag_q} +
              {33'd0, quant_increment_q};
        end

        if (quant_pack_valid_q) begin
          if ((fp16_q && quant_pack_lane_q == 3'd7) ||
              (!fp16_q && quant_pack_lane_q == 3'd1))
            slot_state_q[quant_pack_slot_q] <= SLOT_WRITE0;
        end
        if (state_q == ST_RUN && error_q && !tag_m_valid && !request_queue_valid && !l1_rsp_valid_i)
          state_q <= ST_DONE;
        else if (state_q == ST_RUN && success_complete) begin
          status_q <= NPU_STATUS_SUCCESS; state_q <= ST_DONE;
        end
      end
    end
  end
endmodule
