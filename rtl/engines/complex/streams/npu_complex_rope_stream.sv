/*
 * Aligned Qwen RoPE streaming engine.
 *
 * A block contains four split-half pairs.  Four 64-bit reads fill one input
 * slot, the arithmetic pipeline consumes the slot in four consecutive cycles,
 * and two full-width writes retire the block.  Two input slots let L1 refill
 * one block while the other is being calculated.  Accepted L1 requests carry
 * an in-order tag so the engine can keep requests in flight instead of waiting
 * for every response before issuing the next request.
 */
module npu_complex_rope_stream (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [20:0]   src0_base_i,
  input  logic [20:0]   src1_base_i,
  input  logic [20:0]   dst_base_i,
  input  logic [20:0]   row_stride_i,
  input  logic [8:0]    length_i,
  input  logic [5:0]    rows_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,
  output logic [1:0]    numeric_saturations_o,

  output logic          write_intent_o,
  output logic [20:0]   write_intent_addr_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i
);
  import npu_engine_pkg::*;

  localparam logic [1:0] SLOT_FREE    = 2'd0;
  localparam logic [1:0] SLOT_FILL    = 2'd1;
  localparam logic [1:0] SLOT_READY   = 2'd2;
  localparam logic [1:0] SLOT_COMPUTE = 2'd3;

  typedef enum logic [1:0] {
    ST_IDLE,
    ST_RUN,
    ST_DONE
  } state_t;

  state_t state_q;
  logic [20:0] src0_row_base_q, src1_row_base_q, dst_row_base_q;
  logic [20:0] row_stride_q;
  logic [8:0]  length_q;
  logic [5:0]  rows_q;
  logic [5:0]  blocks_per_row_q;
  logic [5:0]  alloc_row_q;
  logic [5:0]  alloc_block_q;
  logic        alloc_done_q;
  logic [12:0] total_blocks_q;
  logic [13:0] write_responses_q;
  // At most 63 rows of 511 elements (packed tails round up to 512).
  logic [14:0] progress_q;
  logic [7:0]  status_q;
  logic [47:0] fault_addr_q;
  logic        error_q;

  logic [1:0] slot_state_q [0:1];
  logic [2:0] slot_issue_q [0:1];
  logic [3:0] slot_received_q [0:1];
  logic [63:0] slot_data_q [0:1][0:3];
  logic [20:0] slot_addr_q [0:1][0:3];
  logic [20:0] slot_dst0_q [0:1];
  logic [20:0] slot_dst1_q [0:1];

  logic compute_active_q;
  logic compute_slot_q;
  logic [1:0] compute_lane_q;

  wire task_start = task_valid_i && task_ready_o;
  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = {{49{1'b0}}, progress_q};

  /* Allocate at most one ping-pong slot per cycle. */
  wire free_slot_valid = slot_state_q[0] == SLOT_FREE ||
                         slot_state_q[1] == SLOT_FREE;
  wire free_slot = slot_state_q[0] != SLOT_FREE;
  wire allocate_slot = state_q == ST_RUN && !error_q &&
                       !alloc_done_q && free_slot_valid;

  /* Select the oldest fill slot and issue its four source-beat reads. */
  logic read_valid;
  logic read_slot;
  logic [1:0] read_stream;
  logic [20:0] read_addr;
  always_comb begin
    read_valid = 1'b0;
    read_slot = 1'b0;
    read_stream = 2'd0;
    read_addr = 20'd0;
    if (slot_state_q[0] == SLOT_FILL && slot_issue_q[0] < 3'd4) begin
      read_valid = 1'b1;
      read_slot = 1'b0;
      read_stream = slot_issue_q[0][1:0];
      read_addr = slot_addr_q[0][slot_issue_q[0][1:0]];
    end else if (slot_state_q[1] == SLOT_FILL &&
                 slot_issue_q[1] < 3'd4) begin
      read_valid = 1'b1;
      read_slot = 1'b1;
      read_stream = slot_issue_q[1][1:0];
      read_addr = slot_addr_q[1][slot_issue_q[1][1:0]];
    end
  end

  /* Completed four-pair blocks wait here as two packed writes. */
  logic out_s_valid, out_s_ready, out_m_valid, out_m_ready;
  logic [169:0] out_s_data, out_m_data;
  logic out_empty_after;
  wire [63:0] out_data0 = out_m_data[63:0];
  wire [63:0] out_data1 = out_m_data[127:64];
  wire [20:0] out_addr0 = out_m_data[148:128];
  wire [20:0] out_addr1 = out_m_data[169:149];
  logic out_write_second_q;

  // 明确同步BRAM，避免LUTRAM到同slice读寄存器的过短保持路径；读延迟不变。
  npu_sync_fifo #(.WIDTH(170), .DEPTH(4), .REGISTER_STORAGE(1'b1))
  u_output_fifo (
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

  /* One tag follows every accepted L1 request until its ordered response. */
  logic tag_s_valid, tag_s_ready, tag_m_valid, tag_m_ready;
  logic [24:0] tag_s_data, tag_m_data;
  logic tag_empty_after;
  wire tag_is_write = tag_m_data[3];
  wire tag_slot = tag_m_data[2];
  wire [1:0] tag_stream = tag_m_data[1:0];
  wire [20:0] tag_addr = tag_m_data[24:4];

  npu_sync_fifo #(.WIDTH(25), .DEPTH(4), .BLOCK_RAM(1'b1)) u_request_tag_fifo (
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
  wire choose_write = write_valid &&
      (!read_valid || prefer_write_q);
  wire request_candidate = state_q == ST_RUN && !error_q &&
      (read_valid || write_valid);

  always_comb begin
    l1_req_valid_o = request_candidate && tag_s_ready;
    l1_req_write_o = choose_write;
    l1_req_addr_o = choose_write
        ? (out_write_second_q ? out_addr1 : out_addr0)
        : read_addr;
    l1_req_wdata_o = choose_write
        ? (out_write_second_q ? out_data1 : out_data0)
        : 64'd0;
    l1_req_wstrb_o = choose_write ? 8'hff : 8'd0;
  end

  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  assign tag_s_valid = request_fire;
  assign tag_s_data = {
    l1_req_addr_o,
    l1_req_write_o,
    l1_req_write_o ? 3'd0 : {read_slot, read_stream}
  };
  assign out_m_ready = request_fire && choose_write && out_write_second_q;
  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;

  assign l1_rsp_ready_o = tag_m_valid;
  assign tag_m_ready = l1_rsp_valid_i && l1_rsp_ready_o;
  wire response_fire = tag_m_ready;

  /* Arithmetic stream and four-lane result packer. */
  logic rope_s_valid, rope_s_ready;
  logic rope_m_valid, rope_m_ready;
  logic [1:0] rope_saturated;
  logic signed [15:0] rope_y0, rope_y1;
  logic [20:0] rope_m_dst0, rope_m_dst1;
  wire [1:0] result_lane = rope_m_dst0[2:1];
  wire rope_result_tag_valid = !rope_m_dst0[0] &&
      rope_m_dst1[2:0] == rope_m_dst0[2:0];
  logic [63:0] pack0_q, pack1_q;
  logic [63:0] pack0_next, pack1_next;

  assign rope_s_valid = compute_active_q && !error_q;
  wire [63:0] compute_x0 = slot_data_q[compute_slot_q][0];
  wire [63:0] compute_x1 = slot_data_q[compute_slot_q][1];
  wire [63:0] compute_cos = slot_data_q[compute_slot_q][2];
  wire [63:0] compute_sin = slot_data_q[compute_slot_q][3];
  wire [20:0] compute_dst0 = slot_dst0_q[compute_slot_q] +
                             {17'd0, compute_lane_q, 1'b0};
  wire [20:0] compute_dst1 = slot_dst1_q[compute_slot_q] +
                             {17'd0, compute_lane_q, 1'b0};

  always_comb begin
    pack0_next = pack0_q;
    pack1_next = pack1_q;
    pack0_next[result_lane * 16 +: 16] = rope_y0;
    pack1_next[result_lane * 16 +: 16] = rope_y1;
  end
  assign out_s_valid = rope_m_valid && !error_q &&
      rope_result_tag_valid && result_lane == 2'd3;
  assign out_s_data = {
    {rope_m_dst1[20:3], 3'b000},
    {rope_m_dst0[20:3], 3'b000},
    pack1_next,
    pack0_next
  };
  assign rope_m_ready = error_q || !rope_result_tag_valid ||
      result_lane != 2'd3 || out_s_ready;

  npu_complex_rope_pipeline u_rope_pipeline (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(task_start),
    .s_valid_i(rope_s_valid),
    .s_ready_o(rope_s_ready),
    .s_x0_i(compute_x0[compute_lane_q * 16 +: 16]),
    .s_x1_i(compute_x1[compute_lane_q * 16 +: 16]),
    .s_cos_i(compute_cos[compute_lane_q * 16 +: 16]),
    .s_sin_i(compute_sin[compute_lane_q * 16 +: 16]),
    .s_dst0_addr_i(compute_dst0),
    .s_dst1_addr_i(compute_dst1),
    .m_valid_o(rope_m_valid),
    .m_ready_i(rope_m_ready),
    .m_y0_o(rope_y0),
    .m_y1_o(rope_y1),
    .m_saturated_o(rope_saturated),
    .m_dst0_addr_o(rope_m_dst0),
    .m_dst1_addr_o(rope_m_dst1)
  );

  wire rope_input_fire = rope_s_valid && rope_s_ready;
  wire rope_output_fire = rope_m_valid && rope_m_ready;
  // 包含打包缓冲中的有效 pair；被错误排空丢弃的结果不计数，反压不重计。
  assign numeric_saturations_o = rope_output_fire && !error_q && rope_result_tag_valid
      ? {1'b0,rope_saturated[0]} + {1'b0,rope_saturated[1]} : 2'd0;
  wire all_slots_idle = slot_state_q[0] == SLOT_FREE &&
                        slot_state_q[1] == SLOT_FREE;
  wire success_complete = alloc_done_q && all_slots_idle &&
      !compute_active_q && !out_m_valid && !tag_m_valid &&
      !rope_m_valid &&
      write_responses_q == {total_blocks_q, 1'b0};
  wire unused_fifo_lookahead = out_empty_after ^ tag_empty_after;

  integer slot_index;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      src0_row_base_q <= '0;
      src1_row_base_q <= '0;
      dst_row_base_q <= '0;
      row_stride_q <= '0;
      length_q <= '0;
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
      compute_active_q <= 1'b0;
      compute_slot_q <= 1'b0;
      compute_lane_q <= 2'd0;
      prefer_write_q <= 1'b0;
      out_write_second_q <= 1'b0;
      pack0_q <= '0;
      pack1_q <= '0;
      for (slot_index = 0; slot_index < 2; slot_index++) begin
        slot_state_q[slot_index] <= SLOT_FREE;
        slot_issue_q[slot_index] <= 3'd0;
        slot_received_q[slot_index] <= 4'd0;
      end
    end else begin
      if (task_start) begin
        state_q <= ST_RUN;
        src0_row_base_q <= src0_base_i;
        src1_row_base_q <= src1_base_i;
        dst_row_base_q <= dst_base_i;
        row_stride_q <= row_stride_i;
        length_q <= length_i;
        rows_q <= rows_i;
        blocks_per_row_q <= length_i[8:3];
        alloc_row_q <= 6'd0;
        alloc_block_q <= 6'd0;
        alloc_done_q <= 1'b0;
        total_blocks_q <=
          13'(rows_i) * 13'(length_i[8:3]);
        write_responses_q <= 14'd0;
        progress_q <= '0;
        status_q <= NPU_STATUS_SUCCESS;
        fault_addr_q <= 48'd0;
        error_q <= 1'b0;
        compute_active_q <= 1'b0;
        compute_slot_q <= 1'b0;
        compute_lane_q <= 2'd0;
        prefer_write_q <= 1'b0;
        out_write_second_q <= 1'b0;
        pack0_q <= 64'd0;
        pack1_q <= 64'd0;
        for (slot_index = 0; slot_index < 2; slot_index++) begin
          slot_state_q[slot_index] <= SLOT_FREE;
          slot_issue_q[slot_index] <= 3'd0;
          slot_received_q[slot_index] <= 4'd0;
        end
      end else begin
        if (state_q == ST_DONE && done_ready_i)
          state_q <= ST_IDLE;

        if (allocate_slot) begin
          slot_state_q[free_slot] <= SLOT_FILL;
          slot_issue_q[free_slot] <= 3'd0;
          slot_received_q[free_slot] <= 4'd0;
          slot_addr_q[free_slot][0] <= src0_row_base_q +
              {11'd0, alloc_block_q, 3'b000};
          slot_addr_q[free_slot][1] <= src0_row_base_q +
              {11'd0, length_q} + {11'd0, alloc_block_q, 3'b000};
          slot_addr_q[free_slot][2] <= src1_row_base_q +
              {11'd0, alloc_block_q, 3'b000};
          slot_addr_q[free_slot][3] <= src1_row_base_q +
              {11'd0, length_q} + {11'd0, alloc_block_q, 3'b000};
          slot_dst0_q[free_slot] <= dst_row_base_q +
              {11'd0, alloc_block_q, 3'b000};
          slot_dst1_q[free_slot] <= dst_row_base_q +
              {11'd0, length_q} + {11'd0, alloc_block_q, 3'b000};
          if (alloc_block_q + 1'b1 == blocks_per_row_q) begin
            alloc_block_q <= 6'd0;
            if (alloc_row_q + 1'b1 == rows_q)
              alloc_done_q <= 1'b1;
            else begin
              alloc_row_q <= alloc_row_q + 1'b1;
              src0_row_base_q <= src0_row_base_q + row_stride_q;
              src1_row_base_q <= src1_row_base_q + row_stride_q;
              dst_row_base_q <= dst_row_base_q + row_stride_q;
            end
          end else
            alloc_block_q <= alloc_block_q + 1'b1;
        end

        if (request_fire) begin
          if (read_valid && write_valid)
            prefer_write_q <= !choose_write;
          if (choose_write) begin
            out_write_second_q <= !out_write_second_q;
          end else begin
            slot_issue_q[read_slot] <= slot_issue_q[read_slot] + 1'b1;
          end
        end

        if (response_fire) begin
          if (l1_rsp_status_i != 0 && !error_q) begin
            error_q <= 1'b1;
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, tag_addr};
          end else if (l1_rsp_status_i == 0) begin
            if (tag_is_write) begin
              write_responses_q <= write_responses_q + 1'b1;
              progress_q <= progress_q + 15'd4;
            end else begin
              slot_data_q[tag_slot][tag_stream] <= l1_rsp_rdata_i;
              slot_received_q[tag_slot][tag_stream] <= 1'b1;
              if ((slot_received_q[tag_slot] |
                   (4'b0001 << tag_stream)) == 4'hf)
                slot_state_q[tag_slot] <= SLOT_READY;
            end
          end
        end

        if (!compute_active_q && !error_q) begin
          if (slot_state_q[0] == SLOT_READY) begin
            compute_active_q <= 1'b1;
            compute_slot_q <= 1'b0;
            compute_lane_q <= 2'd0;
            slot_state_q[0] <= SLOT_COMPUTE;
          end else if (slot_state_q[1] == SLOT_READY) begin
            compute_active_q <= 1'b1;
            compute_slot_q <= 1'b1;
            compute_lane_q <= 2'd0;
            slot_state_q[1] <= SLOT_COMPUTE;
          end
        end
        if (rope_input_fire) begin
          if (compute_lane_q == 2'd3) begin
            slot_state_q[compute_slot_q] <= SLOT_FREE;
            compute_active_q <= 1'b0;
            compute_lane_q <= 2'd0;
          end else
            compute_lane_q <= compute_lane_q + 1'b1;
        end

        if (rope_output_fire) begin
          if (!rope_result_tag_valid && !error_q) begin
            error_q <= 1'b1;
            status_q <= NPU_STATUS_BAD_DESC;
            fault_addr_q <= {28'd0, rope_m_dst0};
          end
          pack0_q <= pack0_next;
          pack1_q <= pack1_next;
          if (result_lane == 2'd3) begin
            pack0_q <= 64'd0;
            pack1_q <= 64'd0;
          end
        end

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
