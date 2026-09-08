/*
 * Aligned FP32 multiply-accumulate stream.
 *
 * Each block reads two operands and the in-place destination accumulator, then
 * computes dst = FP32(src0) * src1 + dst in two arithmetic lanes.  src0 may
 * optionally be interpreted as a signed INT32 Matrix accumulator. Four input
 * slots and an output FIFO keep the arithmetic pipelines independent of the
 * shared L1 request port.
 */
module npu_complex_fp32_mac_stream (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [19:0]   src0_base_i,
  input  logic [19:0]   src1_base_i,
  input  logic [19:0]   row_scale_base_i,
  input  logic [19:0]   dst_base_i,
  input  logic [19:0]   row_stride_i,
  input  logic [19:0]   src1_row_stride_i,
  input  logic [8:0]    length_i,
  input  logic [5:0]    rows_i,
  input  logic          src0_i32_i,
  input  logic          row_scale_enable_i,
  input  logic          reduce_rows_i,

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

  output logic          mul0_req_valid_o,
  input  logic          mul0_req_ready_i,
  output logic [31:0]   mul0_req_lhs_o,
  output logic [31:0]   mul0_req_rhs_o,
  output logic          mul0_req_lhs_i32_o,
  output logic [53:0]   mul0_req_tag_o,
  input  logic          mul0_rsp_valid_i,
  output logic          mul0_rsp_ready_o,
  input  logic [31:0]   mul0_rsp_result_i,
  input  logic [53:0]   mul0_rsp_tag_i,

  output logic          mul1_req_valid_o,
  input  logic          mul1_req_ready_i,
  output logic [31:0]   mul1_req_lhs_o,
  output logic [31:0]   mul1_req_rhs_o,
  output logic          mul1_req_lhs_i32_o,
  output logic [53:0]   mul1_req_tag_o,
  input  logic          mul1_rsp_valid_i,
  output logic          mul1_rsp_ready_o,
  input  logic [31:0]   mul1_rsp_result_i,
  input  logic [53:0]   mul1_rsp_tag_i,

  output logic          add0_req_valid_o,
  input  logic          add0_req_ready_i,
  output logic [31:0]   add0_req_lhs_o,
  output logic [31:0]   add0_req_rhs_o,
  output logic [21:0]   add0_req_tag_o,
  input  logic          add0_rsp_valid_i,
  output logic          add0_rsp_ready_o,
  input  logic [31:0]   add0_rsp_result_i,
  input  logic [21:0]   add0_rsp_tag_i,

  output logic          add1_req_valid_o,
  input  logic          add1_req_ready_i,
  output logic [31:0]   add1_req_lhs_o,
  output logic [31:0]   add1_req_rhs_o,
  output logic [21:0]   add1_req_tag_o,
  input  logic          add1_rsp_valid_i,
  output logic          add1_rsp_ready_o,
  input  logic [31:0]   add1_rsp_result_i,
  input  logic [21:0]   add1_rsp_tag_i
);
  import npu_engine_pkg::*;

  localparam logic [2:0] SLOT_FREE       = 3'd0;
  localparam logic [2:0] SLOT_FILL       = 3'd1;
  localparam logic [2:0] SLOT_READY      = 3'd2;
  localparam logic [2:0] SLOT_MUL1_WAIT  = 3'd3;
  localparam logic [2:0] SLOT_MUL2_READY = 3'd4;

  typedef enum logic [1:0] {
    ST_IDLE,
    ST_RUN,
    ST_DONE
  } state_t;

  state_t state_q;
  logic [19:0] src0_row_base_q, src1_row_base_q;
  logic [19:0] row_scale_row_base_q, dst_row_base_q;
  logic [19:0] row_stride_q, src1_row_stride_q;
  logic length_odd_q;
  logic [5:0] rows_q;
  logic [7:0] blocks_per_row_q;
  logic [5:0] alloc_row_q;
  logic [7:0] alloc_block_q;
  logic alloc_done_q;
  logic [12:0] total_blocks_q, write_responses_q;
  logic [63:0] progress_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic error_q;
  logic src0_i32_q;
  logic row_scale_enable_q;
  logic reduce_rows_q;
  logic row_wait_q;

  logic [2:0] slot_state_q [0:3];
  logic [2:0] slot_issue_q [0:3];
  logic [3:0] slot_received_q [0:3];
  logic [63:0] slot_data_q [0:3][0:3];
  logic [19:0] slot_addr_q [0:3][0:3];
  logic [63:0] slot_product_q [0:3];
  logic [19:0] slot_dst_q [0:3];
  logic [1:0] slot_count_q [0:3];

  wire task_start = task_valid_i && task_ready_o;
  wire [7:0] input_blocks_per_row =
      length_i[8:1] + {7'd0, length_i[0]};
  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  logic free_slot_valid;
  logic [1:0] free_slot;
  always_comb begin
    free_slot_valid = 1'b0;
    free_slot = 2'd0;
    for (int unsigned slot = 0; slot < 4; slot++) begin
      if (!free_slot_valid && slot_state_q[slot] == SLOT_FREE) begin
        free_slot_valid = 1'b1;
        free_slot = 2'(slot);
      end
    end
  end
  wire allocate_slot = state_q == ST_RUN && !error_q &&
                       !alloc_done_q && !row_wait_q && free_slot_valid;

  logic read_valid;
  logic [1:0] read_slot;
  logic [1:0] read_stream;
  logic [19:0] read_addr;
  always_comb begin
    read_valid = 1'b0;
    read_slot = 2'd0;
    read_stream = 2'd0;
    read_addr = 20'd0;
    for (int unsigned slot = 0; slot < 4; slot++) begin
      if (!read_valid && slot_state_q[slot] == SLOT_FILL &&
          slot_issue_q[slot] < (row_scale_enable_q ? 4 : 3)) begin
        read_valid = 1'b1;
        read_slot = 2'(slot);
        read_stream = slot_issue_q[slot][1:0];
        read_addr = slot_addr_q[slot][slot_issue_q[slot][1:0]];
      end
    end
  end

  logic out_s_valid, out_s_ready, out_m_valid, out_m_ready;
  logic [93:0] out_s_data, out_m_data;
  logic out_empty_after;
  wire [63:0] out_data = out_m_data[63:0];
  wire [7:0] out_strb = out_m_data[71:64];
  wire [19:0] out_addr = out_m_data[91:72];
  wire [1:0] out_count = out_m_data[93:92];

  npu_sync_fifo #(.WIDTH(94), .DEPTH(4)) u_output_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(task_start),
    .s_valid_i(out_s_valid),
    .s_ready_o(out_s_ready),
    .s_data_i(out_s_data),
    .m_valid_o(out_m_valid),
    .m_ready_i(out_m_ready),
    .m_data_o(out_m_data),
    .empty_after_o(out_empty_after)
  );

  logic tag_s_valid, tag_s_ready, tag_m_valid, tag_m_ready;
  logic [26:0] tag_s_data, tag_m_data;
  logic tag_empty_after;
  wire [19:0] tag_addr = tag_m_data[26:7];
  wire tag_is_write = tag_m_data[6];
  wire [1:0] tag_count = tag_m_data[5:4];
  wire [1:0] tag_slot = tag_m_data[3:2];
  wire [1:0] tag_stream = tag_m_data[1:0];

  npu_sync_fifo #(.WIDTH(27), .DEPTH(8)) u_request_tag_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(task_start),
    .s_valid_i(tag_s_valid),
    .s_ready_o(tag_s_ready),
    .s_data_i(tag_s_data),
    .m_valid_o(tag_m_valid),
    .m_ready_i(tag_m_ready),
    .m_data_o(tag_m_data),
    .empty_after_o(tag_empty_after)
  );

  logic prefer_write_q;
  wire write_valid = out_m_valid;
  wire choose_write = write_valid && (!read_valid || prefer_write_q);
  wire request_candidate = state_q == ST_RUN && !error_q &&
                           (read_valid || write_valid);
  always_comb begin
    l1_req_valid_o = request_candidate && tag_s_ready;
    l1_req_write_o = choose_write;
    l1_req_addr_o = choose_write ? out_addr : read_addr;
    l1_req_wdata_o = choose_write ? out_data : 64'd0;
    l1_req_wstrb_o = choose_write ? out_strb : 8'd0;
  end
  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  assign tag_s_valid = request_fire;
  assign tag_s_data = {
    l1_req_addr_o,
    l1_req_write_o,
    l1_req_write_o ? out_count : 2'd0,
    l1_req_write_o ? 4'd0 : {read_slot, read_stream}
  };
  assign out_m_ready = request_fire && choose_write;
  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;

  assign l1_rsp_ready_o = tag_m_valid;
  assign tag_m_ready = l1_rsp_valid_i && l1_rsp_ready_o;
  wire response_fire = tag_m_ready;

  logic ready_slot_valid;
  logic [1:0] ready_slot;
  logic ready_slot_is_second;
  always_comb begin
    ready_slot_valid = 1'b0;
    ready_slot = 2'd0;
    ready_slot_is_second = 1'b0;
    for (int unsigned slot = 0; slot < 4; slot++) begin
      if (!ready_slot_valid &&
          slot_state_q[slot] == SLOT_MUL2_READY) begin
        ready_slot_valid = 1'b1;
        ready_slot = 2'(slot);
        ready_slot_is_second = 1'b1;
      end
    end
    for (int unsigned slot = 0; slot < 4; slot++) begin
      if (!ready_slot_valid && slot_state_q[slot] == SLOT_READY) begin
        ready_slot_valid = 1'b1;
        ready_slot = 2'(slot);
      end
    end
  end
  wire mul_pair_ready = mul0_req_ready_i && mul1_req_ready_i;
  wire mul_source_valid = state_q == ST_RUN && !error_q && ready_slot_valid;
  assign mul0_req_valid_o = mul_source_valid && mul_pair_ready;
  assign mul1_req_valid_o = mul_source_valid && mul_pair_ready;
  wire [21:0] common_s_tag = {
    slot_count_q[ready_slot], slot_dst_q[ready_slot]
  };
  wire [53:0] second0_tag = {
    2'd0, slot_data_q[ready_slot][2][31:0],
    slot_count_q[ready_slot], slot_dst_q[ready_slot][19:3], 1'b1
  };
  wire [53:0] second1_tag = {
    2'd0, slot_data_q[ready_slot][2][63:32],
    slot_count_q[ready_slot], slot_dst_q[ready_slot][19:3], 1'b1
  };
  assign mul0_req_lhs_o = ready_slot_is_second
      ? slot_product_q[ready_slot][31:0]
      : slot_data_q[ready_slot][0][31:0];
  assign mul0_req_rhs_o = ready_slot_is_second
      ? slot_data_q[ready_slot][3][31:0]
      : slot_data_q[ready_slot][1][31:0];
  assign mul0_req_lhs_i32_o = ready_slot_is_second ? 1'b0 : src0_i32_q;
  assign mul0_req_tag_o = row_scale_enable_q
      ? (ready_slot_is_second ? second0_tag : {51'd0, ready_slot, 1'b0})
      : {slot_data_q[ready_slot][2][31:0], common_s_tag};
  assign mul1_req_lhs_o = ready_slot_is_second
      ? slot_product_q[ready_slot][63:32]
      : slot_data_q[ready_slot][0][63:32];
  assign mul1_req_rhs_o = ready_slot_is_second
      ? slot_data_q[ready_slot][3][63:32]
      : slot_data_q[ready_slot][1][63:32];
  assign mul1_req_lhs_i32_o = ready_slot_is_second ? 1'b0 : src0_i32_q;
  assign mul1_req_tag_o = row_scale_enable_q
      ? (ready_slot_is_second ? second1_tag : {51'd0, ready_slot, 1'b0})
      : {slot_data_q[ready_slot][2][63:32], common_s_tag};

  wire mul_input_fire = mul0_req_valid_o;
  wire mul_first_input_fire = mul_input_fire && !ready_slot_is_second;
  wire mul_second_input_fire = mul_input_fire && ready_slot_is_second;
  wire mul_output_valid = mul0_rsp_valid_i && mul1_rsp_valid_i;
  wire mul_tags_match = row_scale_enable_q
      ? mul0_rsp_tag_i[19:0] == mul1_rsp_tag_i[19:0]
      : mul0_rsp_tag_i[21:0] == mul1_rsp_tag_i[21:0];
  wire mul_output_is_second = row_scale_enable_q && mul0_rsp_tag_i[0];
  wire add_pair_ready = add0_req_ready_i && add1_req_ready_i;
  assign add0_req_valid_o = mul_output_valid && mul_tags_match && !error_q &&
                            (!row_scale_enable_q || mul_output_is_second) &&
                            add_pair_ready;
  assign add1_req_valid_o = add0_req_valid_o;
  assign add0_req_lhs_o = mul0_rsp_result_i;
  assign add0_req_rhs_o = row_scale_enable_q
      ? mul0_rsp_tag_i[51:20] : mul0_rsp_tag_i[53:22];
  assign add0_req_tag_o = row_scale_enable_q
      ? {mul0_rsp_tag_i[19:18], mul0_rsp_tag_i[17:1], 3'b000}
      : mul0_rsp_tag_i[21:0];
  assign add1_req_lhs_o = mul1_rsp_result_i;
  assign add1_req_rhs_o = row_scale_enable_q
      ? mul1_rsp_tag_i[51:20] : mul1_rsp_tag_i[53:22];
  assign add1_req_tag_o = row_scale_enable_q
      ? {mul1_rsp_tag_i[19:18], mul1_rsp_tag_i[17:1], 3'b000}
      : mul1_rsp_tag_i[21:0];
  wire mul_rsp_pair_ready = error_q ||
      (mul_output_valid && (!mul_tags_match ||
       (row_scale_enable_q && !mul_output_is_second) || add_pair_ready));
  assign mul0_rsp_ready_o = mul_rsp_pair_ready;
  assign mul1_rsp_ready_o = mul_rsp_pair_ready;

  wire add_output_valid = add0_rsp_valid_i && add1_rsp_valid_i;
  wire add_tags_match = add0_rsp_tag_i == add1_rsp_tag_i;
  assign out_s_valid = add_output_valid && add_tags_match && !error_q;
  assign out_s_data = {
    add0_rsp_tag_i[21:20],
    add0_rsp_tag_i[19:0],
    add0_rsp_tag_i[21:20] == 2'd2 ? 8'hff : 8'h0f,
    add1_rsp_result_i,
    add0_rsp_result_i
  };
  wire add_rsp_pair_ready = error_q ||
      (add_output_valid && (!add_tags_match || out_s_ready));
  assign add0_rsp_ready_o = add_rsp_pair_ready;
  assign add1_rsp_ready_o = add_rsp_pair_ready;
  wire add_output_fire = add_output_valid && add_rsp_pair_ready;

  logic [3:0] compute_inflight_q;
  wire all_slots_idle =
      slot_state_q[0] == SLOT_FREE && slot_state_q[1] == SLOT_FREE &&
      slot_state_q[2] == SLOT_FREE && slot_state_q[3] == SLOT_FREE;
  wire success_complete = alloc_done_q && all_slots_idle &&
      compute_inflight_q == 0 && !out_m_valid && !tag_m_valid &&
      write_responses_q == total_blocks_q;
  wire [12:0] completed_row_target =
      (13'(alloc_row_q) + 13'd1) * 13'(blocks_per_row_q);
  wire reduce_row_complete = reduce_rows_q && row_wait_q &&
      all_slots_idle && compute_inflight_q == 0 && !out_m_valid &&
      !tag_m_valid && write_responses_q == completed_row_target;
  wire unused_fifo_lookahead = out_empty_after ^ tag_empty_after;

  integer slot_index;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      src0_row_base_q <= '0;
      src1_row_base_q <= '0;
      row_scale_row_base_q <= '0;
      dst_row_base_q <= '0;
      row_stride_q <= '0;
      src1_row_stride_q <= '0;
      length_odd_q <= 1'b0;
      rows_q <= '0;
      blocks_per_row_q <= '0;
      alloc_row_q <= '0;
      alloc_block_q <= '0;
      alloc_done_q <= 1'b0;
      total_blocks_q <= '0;
      write_responses_q <= '0;
      progress_q <= '0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= '0;
      error_q <= 1'b0;
      src0_i32_q <= 1'b0;
      row_scale_enable_q <= 1'b0;
      reduce_rows_q <= 1'b0;
      row_wait_q <= 1'b0;
      prefer_write_q <= 1'b0;
      compute_inflight_q <= '0;
      for (slot_index = 0; slot_index < 4; slot_index++) begin
        slot_state_q[slot_index] <= SLOT_FREE;
        slot_issue_q[slot_index] <= 3'd0;
        slot_received_q[slot_index] <= 4'd0;
        slot_product_q[slot_index] <= 64'd0;
      end
    end else begin
      if (task_start) begin
        state_q <= desc_valid_i ? ST_RUN : ST_DONE;
        src0_row_base_q <= src0_base_i;
        src1_row_base_q <= src1_base_i;
        row_scale_row_base_q <= row_scale_base_i;
        dst_row_base_q <= dst_base_i;
        row_stride_q <= row_stride_i;
        src1_row_stride_q <= src1_row_stride_i;
        length_odd_q <= length_i[0];
        rows_q <= rows_i;
        blocks_per_row_q <= input_blocks_per_row;
        alloc_row_q <= 6'd0;
        alloc_block_q <= 8'd0;
        alloc_done_q <= 1'b0;
        total_blocks_q <= 13'(rows_i) * 13'(input_blocks_per_row);
        write_responses_q <= 13'd0;
        progress_q <= 64'd0;
        status_q <= desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 48'd0;
        error_q <= 1'b0;
        src0_i32_q <= src0_i32_i;
        row_scale_enable_q <= row_scale_enable_i;
        reduce_rows_q <= reduce_rows_i;
        row_wait_q <= 1'b0;
        prefer_write_q <= 1'b0;
        compute_inflight_q <= 4'd0;
        for (slot_index = 0; slot_index < 4; slot_index++) begin
          slot_state_q[slot_index] <= SLOT_FREE;
          slot_issue_q[slot_index] <= 3'd0;
          slot_received_q[slot_index] <= 4'd0;
          slot_product_q[slot_index] <= 64'd0;
        end
      end else begin
        if (state_q == ST_DONE && done_ready_i)
          state_q <= ST_IDLE;

        if (allocate_slot) begin
          slot_state_q[free_slot] <= SLOT_FILL;
          slot_issue_q[free_slot] <= 3'd0;
          slot_received_q[free_slot] <= 4'd0;
          slot_addr_q[free_slot][0] <= src0_row_base_q +
              {9'd0, alloc_block_q, 3'b000};
          slot_addr_q[free_slot][1] <= src1_row_base_q +
              {9'd0, alloc_block_q, 3'b000};
          slot_addr_q[free_slot][2] <= dst_row_base_q +
              {9'd0, alloc_block_q, 3'b000};
          slot_addr_q[free_slot][3] <= row_scale_row_base_q;
          slot_dst_q[free_slot] <= dst_row_base_q +
              {9'd0, alloc_block_q, 3'b000};
          slot_count_q[free_slot] <=
              alloc_block_q + 1'b1 == blocks_per_row_q && length_odd_q
              ? 2'd1 : 2'd2;
          if (alloc_block_q + 1'b1 == blocks_per_row_q) begin
            alloc_block_q <= 8'd0;
            if (reduce_rows_q) begin
              // The next source row reuses the same destination row.  Wait
              // until every write from this row has returned before reading
              // that destination again, preserving the FP32 accumulation
              // dependency without a second accumulator array.
              row_wait_q <= 1'b1;
            end else begin
              if (alloc_row_q + 1'b1 == rows_q)
                alloc_done_q <= 1'b1;
              else begin
                alloc_row_q <= alloc_row_q + 1'b1;
                src0_row_base_q <= src0_row_base_q + row_stride_q;
                src1_row_base_q <= src1_row_base_q + src1_row_stride_q;
                row_scale_row_base_q <= row_scale_row_base_q + 20'd16;
                dst_row_base_q <= dst_row_base_q + row_stride_q;
              end
            end
          end else
            alloc_block_q <= alloc_block_q + 1'b1;
        end

        if (reduce_row_complete) begin
          row_wait_q <= 1'b0;
          if (alloc_row_q + 1'b1 == rows_q)
            alloc_done_q <= 1'b1;
          else begin
            alloc_row_q <= alloc_row_q + 1'b1;
            src0_row_base_q <= src0_row_base_q + row_stride_q;
            src1_row_base_q <= src1_row_base_q + src1_row_stride_q;
          end
        end

        if (request_fire) begin
          if (read_valid && write_valid)
            prefer_write_q <= !choose_write;
          if (!choose_write)
            slot_issue_q[read_slot] <= slot_issue_q[read_slot] + 1'b1;
        end

        if (response_fire) begin
          if (l1_rsp_status_i != 0 && !error_q) begin
            error_q <= 1'b1;
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, tag_addr};
          end else if (l1_rsp_status_i == 0) begin
            if (tag_is_write) begin
              write_responses_q <= write_responses_q + 1'b1;
              progress_q <= progress_q + {62'd0, tag_count};
            end else begin
              slot_data_q[tag_slot][tag_stream] <=
                  tag_stream == 2'd3
                    ? {2{l1_rsp_rdata_i[31:0]}} : l1_rsp_rdata_i;
              slot_received_q[tag_slot][tag_stream] <= 1'b1;
              if ((slot_received_q[tag_slot] |
                   (4'b0001 << tag_stream)) ==
                  (row_scale_enable_q ? 4'b1111 : 4'b0111))
                slot_state_q[tag_slot] <= SLOT_READY;
            end
          end
        end

        if (mul_first_input_fire)
          slot_state_q[ready_slot] <= row_scale_enable_q
              ? SLOT_MUL1_WAIT : SLOT_FREE;
        if (mul_second_input_fire)
          slot_state_q[ready_slot] <= SLOT_FREE;

        if (mul_output_valid && mul_rsp_pair_ready && mul_tags_match &&
            row_scale_enable_q && !mul_output_is_second) begin
          slot_product_q[mul0_rsp_tag_i[2:1]] <= {
            mul1_rsp_result_i, mul0_rsp_result_i
          };
          slot_state_q[mul0_rsp_tag_i[2:1]] <= SLOT_MUL2_READY;
        end

        unique case ({mul_first_input_fire, add_output_fire})
          2'b10: compute_inflight_q <= compute_inflight_q + 1'b1;
          2'b01: compute_inflight_q <= compute_inflight_q - 1'b1;
          default: begin end
        endcase

        if (add_output_fire && !add_tags_match && !error_q) begin
          error_q <= 1'b1;
          status_q <= NPU_STATUS_BAD_DESC;
          fault_addr_q <= {28'd0, add0_rsp_tag_i[19:0]};
        end

        if (mul_output_valid && mul_rsp_pair_ready &&
            !mul_tags_match && !error_q) begin
          error_q <= 1'b1;
          status_q <= NPU_STATUS_BAD_DESC;
          fault_addr_q <= {28'd0, mul0_rsp_tag_i[19:0]};
        end

        // Once every accepted L1 request has returned, an error may complete
        // without waiting for arithmetic results that will be discarded.  A
        // following task_start clears both arithmetic pipelines and FIFOs.
        if (state_q == ST_RUN && error_q && !tag_m_valid &&
            !l1_rsp_valid_i)
          state_q <= ST_DONE;
        else if (state_q == ST_RUN && success_complete) begin
          status_q <= NPU_STATUS_SUCCESS;
          state_q <= ST_DONE;
        end
      end
    end
  end
endmodule
