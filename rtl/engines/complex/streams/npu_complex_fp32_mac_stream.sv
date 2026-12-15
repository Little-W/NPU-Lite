/*
 * Aligned FP32 multiply-accumulate stream.
 *
 * 每个 64-bit 块读取两个操作数与原地累加器，并在两条算术通道上计算
 * dst = FP32(src0) * src1 + dst（或叠加每行缩放因子 row_scale）。
 * 通过行级 row_scale 缓存消除同行的重复 L1 读取，并以 8 槽位乱序流水与
 * 输出 FIFO 掩盖两拍 FMA 乘法延迟，保持算术单元与 L1 端口高利用率。
 */
module npu_complex_fp32_mac_stream (
  input  wire logic          clk_i,
  input  wire logic          reset_n,

  input  wire logic          task_valid_i,
  output wire logic          task_ready_o,
  input  wire logic          desc_valid_i,
  input  wire logic [20:0]   src0_base_i,
  input  wire logic [20:0]   src1_base_i,
  input  wire logic [20:0]   row_scale_base_i,
  input  wire logic [20:0]   dst_base_i,
  input  wire logic [20:0]   row_stride_i,
  input  wire logic [20:0]   src1_row_stride_i,
  input  wire logic [8:0]    length_i,
  input  wire logic [5:0]    rows_i,
  input  wire logic          src0_i32_i,
  input  wire logic          row_scale_enable_i,
  input  wire logic          reduce_rows_i,
  input  wire logic          dst_zero_i,

  output wire logic          done_valid_o,
  input  wire logic          done_ready_i,
  output wire logic [7:0]    done_status_o,
  output wire logic [47:0]   done_fault_addr_o,
  output wire logic [63:0]   done_progress_o,

  output wire logic          write_intent_o,
  output wire logic [20:0]   write_intent_addr_o,

  output wire logic          l1_req_valid_o,
  input  wire logic          l1_req_ready_i,
  output wire logic          l1_req_write_o,
  output wire logic [20:0]   l1_req_addr_o,
  output wire logic [63:0]   l1_req_wdata_o,
  output wire logic [7:0]    l1_req_wstrb_o,
  input  wire logic          l1_rsp_valid_i,
  output wire logic          l1_rsp_ready_o,
  input  wire logic [63:0]   l1_rsp_rdata_i,
  input  wire logic [2:0]    l1_rsp_status_i,

  output wire logic          fma0_req_valid_o,
  input  wire logic          fma0_req_ready_i,
  output wire logic [31:0]   fma0_req_a_o,
  output wire logic [31:0]   fma0_req_b_o,
  output wire logic [31:0]   fma0_req_c_o,
  output wire logic          fma0_req_a_i32_o,
  output wire logic [22:0]   fma0_req_tag_o,
  input  wire logic          fma0_rsp_valid_i,
  output wire logic          fma0_rsp_ready_o,
  input  wire logic [31:0]   fma0_rsp_result_i,
  input  wire logic [22:0]   fma0_rsp_tag_i,

  output wire logic          fma1_req_valid_o,
  input  wire logic          fma1_req_ready_i,
  output wire logic [31:0]   fma1_req_a_o,
  output wire logic [31:0]   fma1_req_b_o,
  output wire logic [31:0]   fma1_req_c_o,
  output wire logic          fma1_req_a_i32_o,
  output wire logic [22:0]   fma1_req_tag_o,
  input  wire logic          fma1_rsp_valid_i,
  output wire logic          fma1_rsp_ready_o,
  input  wire logic [31:0]   fma1_rsp_result_i,
  input  wire logic [22:0]   fma1_rsp_tag_i
);
  import npu_engine_pkg::*;

  localparam int unsigned NUM_SLOTS = 8;

  localparam logic [2:0] SLOT_FREE       = 3'd0;
  localparam logic [2:0] SLOT_FILL       = 3'd1;
  localparam logic [2:0] SLOT_READY      = 3'd2;
  localparam logic [2:0] SLOT_MUL1_WAIT  = 3'd3;
  localparam logic [2:0] SLOT_MUL2_READY = 3'd4;

  // 行缩放因子预取状态：每行仅发一次 L1 读请求，供该行全部块共享。
  localparam logic [1:0] RS_IDLE     = 2'd0;
  localparam logic [1:0] RS_FETCHING = 2'd1;
  localparam logic [1:0] RS_VALID    = 2'd2;

  typedef enum logic [1:0] {
    ST_IDLE,
    ST_RUN,
    ST_DONE
  } state_t;

  state_t state_q;
  logic [20:0] src0_row_base_q, src1_row_base_q;
  logic [20:0] row_scale_row_base_q, dst_row_base_q;
  logic [20:0] row_stride_q, src1_row_stride_q;
  logic length_odd_q;
  logic [5:0] rows_q;
  logic [7:0] blocks_per_row_q;
  logic [5:0] alloc_row_q;
  logic [7:0] alloc_block_q;
  logic alloc_done_q;
  logic [12:0] total_blocks_q, write_responses_q;
  // 最多 63 行、每行 511 元素（按对打包最多 512 元素）。
  logic [14:0] progress_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic error_q;
  logic src0_i32_q;
  logic row_scale_enable_q;
  logic reduce_rows_q;
  logic dst_zero_q;
  logic row_wait_q;

  // 行级 row_scale 缓存与同步状态。
  logic [1:0]  row_scale_state_q;
  logic [5:0]  row_scale_row_q;
  logic [31:0] row_scale_value_q;
  logic        row_scale_advance_wait_q;

  // 8 槽位流水线状态：复用 slot_data_q[s][0] 保存第一拍 FMA 乘积结果，
  // 省去独立 64-bit slot_product_q 与地址冗余寄存器。
  logic [2:0]  slot_state_q [0:NUM_SLOTS-1];
  logic [1:0]  slot_issue_q [0:NUM_SLOTS-1];
  logic [2:0]  slot_received_q [0:NUM_SLOTS-1];
  logic        slot_wait_scale_q [0:NUM_SLOTS-1];
  logic [63:0] slot_data_q [0:NUM_SLOTS-1][0:2];
  logic [31:0] slot_scale_q [0:NUM_SLOTS-1];
  logic [20:0] slot_addr_q [0:NUM_SLOTS-1][0:1];
  logic [20:0] slot_dst_q [0:NUM_SLOTS-1];
  logic [1:0]  slot_count_q [0:NUM_SLOTS-1];

  wire task_start = task_valid_i && task_ready_o;
  wire [7:0] input_blocks_per_row =
      length_i[8:1] + {7'd0, length_i[0]};
  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = {{49{1'b0}}, progress_q};

  logic free_slot_valid;
  logic [2:0] free_slot;
  always_comb begin
    free_slot_valid = 1'b0;
    free_slot = 3'd0;
    for (int unsigned slot = 0; slot < NUM_SLOTS; slot++) begin
      if (!free_slot_valid && slot_state_q[slot] == SLOT_FREE) begin
        free_slot_valid = 1'b1;
        free_slot = 3'(slot);
      end
    end
  end
  wire allocate_slot = state_q == ST_RUN && !error_q &&
                       !alloc_done_q && !row_wait_q &&
                       !row_scale_advance_wait_q && free_slot_valid;

  // 行缩放因子读请求优先于普通槽位读，确保行首块尽早集齐缩放系数。
  wire row_scale_req_valid = state_q == ST_RUN && !error_q &&
                             row_scale_enable_q && !row_wait_q &&
                             row_scale_state_q == RS_IDLE &&
                             row_scale_row_q < rows_q;

  logic [NUM_SLOTS-1:0] slot_can_read;
  always_comb begin
    for (int unsigned slot = 0; slot < NUM_SLOTS; slot++) begin
      slot_can_read[slot] = (slot_state_q[slot] == SLOT_FILL) &&
                            (slot_issue_q[slot] != 2'd3);
    end
  end
  wire slot_read_valid = |slot_can_read;
  logic [2:0] slot_read_slot;
  logic [1:0] slot_read_stream;
  logic [20:0] slot_read_addr;
  always_comb begin
    slot_read_slot = 3'd0;
    slot_read_stream = 2'd0;
    slot_read_addr = 21'd0;
    for (int unsigned slot = NUM_SLOTS; slot > 0; slot--) begin
      if (slot_can_read[slot-1]) begin
        slot_read_slot = 3'(slot-1);
        slot_read_stream = slot_issue_q[slot-1];
        if (slot_issue_q[slot-1] == 2'd0)
          slot_read_addr = slot_addr_q[slot-1][0];
        else if (slot_issue_q[slot-1] == 2'd1)
          slot_read_addr = slot_addr_q[slot-1][1];
        else
          slot_read_addr = slot_dst_q[slot-1];
      end
    end
  end

  wire read_is_row_scale = row_scale_req_valid;
  wire read_valid = row_scale_req_valid || slot_read_valid;
  wire [2:0] read_slot = read_is_row_scale ? 3'd0 : slot_read_slot;
  wire [1:0] read_stream = read_is_row_scale ? 2'd3 : slot_read_stream;
  wire [20:0] read_addr = read_is_row_scale ? row_scale_row_base_q : slot_read_addr;

  logic out_s_valid, out_s_ready, out_m_valid, out_m_ready;
  logic [94:0] out_s_data, out_m_data;
  logic out_empty_after;
  wire [63:0] out_data = out_m_data[63:0];
  wire [7:0] out_strb = out_m_data[71:64];
  wire [20:0] out_addr = out_m_data[92:72];
  wire [1:0] out_count = out_m_data[94:93];

  // 明确同步BRAM，避免LUTRAM到同slice读寄存器的过短保持路径；深度增至8以匹配8槽位。
  npu_sync_fifo #(.WIDTH(95), .DEPTH(8), .BLOCK_RAM(1'b1)) u_output_fifo (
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
  logic [28:0] tag_s_data, tag_m_data;
  logic tag_empty_after;
  wire [20:0] tag_addr = tag_m_data[28:8];
  wire tag_is_write = tag_m_data[7];
  wire [1:0] tag_count = tag_m_data[6:5];
  wire [2:0] tag_slot = tag_m_data[4:2];
  wire [1:0] tag_stream = tag_m_data[1:0];

  npu_sync_fifo #(.WIDTH(29), .DEPTH(16), .BLOCK_RAM(1'b1)) u_request_tag_fifo (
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
  assign l1_req_valid_o = request_candidate && tag_s_ready;
  assign l1_req_write_o = choose_write;
  assign l1_req_addr_o = choose_write ? out_addr : read_addr;
  assign l1_req_wdata_o = choose_write ? out_data : 64'd0;
  assign l1_req_wstrb_o = choose_write ? out_strb : 8'd0;

  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  assign tag_s_valid = request_fire;
  assign tag_s_data = {
    l1_req_addr_o,
    l1_req_write_o,
    l1_req_write_o ? out_count : 2'd0,
    l1_req_write_o ? 5'd0 : {read_slot, read_stream}
  };
  assign out_m_ready = request_fire && choose_write;
  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;

  assign l1_rsp_ready_o = tag_m_valid;
  assign tag_m_ready = l1_rsp_valid_i && l1_rsp_ready_o;
  wire response_fire = tag_m_ready;
  wire row_scale_rsp_fire = response_fire && l1_rsp_status_i == 3'd0 &&
                            !tag_is_write && tag_stream == 2'd3;

  logic ready_slot_valid;
  logic [2:0] ready_slot;
  logic ready_slot_is_second;
  always_comb begin
    ready_slot_valid = 1'b0;
    ready_slot = 3'd0;
    ready_slot_is_second = 1'b0;
    for (int unsigned slot = 0; slot < NUM_SLOTS; slot++) begin
      if (!ready_slot_valid &&
          slot_state_q[slot] == SLOT_MUL2_READY) begin
        ready_slot_valid = 1'b1;
        ready_slot = 3'(slot);
        ready_slot_is_second = 1'b1;
      end
    end
    for (int unsigned slot = 0; slot < NUM_SLOTS; slot++) begin
      if (!ready_slot_valid && slot_state_q[slot] == SLOT_READY) begin
        ready_slot_valid = 1'b1;
        ready_slot = 3'(slot);
      end
    end
  end
  wire fma_pair_ready = fma0_req_ready_i && fma1_req_ready_i;
  wire fma_source_valid = state_q == ST_RUN && !error_q && ready_slot_valid;
  assign fma0_req_valid_o = fma_source_valid && fma_pair_ready;
  assign fma1_req_valid_o = fma_source_valid && fma_pair_ready;
  wire [21:0] common_s_tag = {
    (slot_count_q[ready_slot] == 2'd2), slot_dst_q[ready_slot]
  };
  wire [22:0] final_tag = {1'b1, common_s_tag};
  // 第一拍与第二拍均从 slot_data_q[ready_slot][0] 取操作数 A，免除 64-bit 选择器。
  assign fma0_req_a_o = slot_data_q[ready_slot][0][31:0];
  assign fma0_req_b_o = ready_slot_is_second
      ? slot_scale_q[ready_slot]
      : slot_data_q[ready_slot][1][31:0];
  assign fma0_req_c_o = (row_scale_enable_q && !ready_slot_is_second) ||
      dst_zero_q ? 32'd0 : slot_data_q[ready_slot][2][31:0];
  assign fma0_req_a_i32_o = ready_slot_is_second ? 1'b0 : src0_i32_q;
  assign fma0_req_tag_o = row_scale_enable_q && !ready_slot_is_second
      ? {19'd0, ready_slot, 1'b0} : final_tag;
  assign fma1_req_a_o = slot_data_q[ready_slot][0][63:32];
  assign fma1_req_b_o = ready_slot_is_second
      ? slot_scale_q[ready_slot]
      : slot_data_q[ready_slot][1][63:32];
  assign fma1_req_c_o = (row_scale_enable_q && !ready_slot_is_second) ||
      dst_zero_q ? 32'd0 : slot_data_q[ready_slot][2][63:32];
  assign fma1_req_a_i32_o = ready_slot_is_second ? 1'b0 : src0_i32_q;
  assign fma1_req_tag_o = fma0_req_tag_o;

  wire fma_input_fire = fma0_req_valid_o;
  wire fma_first_input_fire = fma_input_fire && !ready_slot_is_second;
  wire fma_second_input_fire = fma_input_fire && ready_slot_is_second;
  wire fma_output_valid = fma0_rsp_valid_i && fma1_rsp_valid_i;
  wire fma_tags_match = fma0_rsp_tag_i == fma1_rsp_tag_i;
  wire fma_output_final = fma0_rsp_tag_i[22];
  assign out_s_valid = fma_output_valid && fma_output_final &&
                       fma_tags_match && !error_q;
  assign out_s_data = {
    fma0_rsp_tag_i[21] ? 2'd2 : 2'd1,
    fma0_rsp_tag_i[20:0],
    fma0_rsp_tag_i[21] ? 8'hff : 8'h0f,
    fma1_rsp_result_i,
    fma0_rsp_result_i
  };
  wire fma_rsp_pair_ready = error_q ||
      (fma_output_valid &&
       (!fma_tags_match || !fma_output_final || out_s_ready));
  assign fma0_rsp_ready_o = fma_rsp_pair_ready;
  assign fma1_rsp_ready_o = fma_rsp_pair_ready;
  wire fma_output_fire = fma_output_valid && fma_rsp_pair_ready;
  wire fma_final_output_fire = fma_output_fire && fma_output_final;

  logic [4:0] compute_inflight_q;
  logic all_slots_idle;
  always_comb begin
    all_slots_idle = 1'b1;
    for (int unsigned slot = 0; slot < NUM_SLOTS; slot++) begin
      if (slot_state_q[slot] != SLOT_FREE)
        all_slots_idle = 1'b0;
    end
  end
  wire success_complete = alloc_done_q && all_slots_idle &&
      compute_inflight_q == 5'd0 && !out_m_valid && !tag_m_valid &&
      write_responses_q == total_blocks_q;
  wire [12:0] completed_row_target =
      (13'(alloc_row_q) + 13'd1) * 13'(blocks_per_row_q);
  wire reduce_row_complete = reduce_rows_q && row_wait_q &&
      all_slots_idle && compute_inflight_q == 5'd0 && !out_m_valid &&
      !tag_m_valid && write_responses_q == completed_row_target;
  wire unused_fifo_lookahead = out_empty_after ^ tag_empty_after;

  wire alloc_is_last_block = alloc_block_q + 8'd1 == blocks_per_row_q;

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
      dst_zero_q <= 1'b0;
      row_wait_q <= 1'b0;
      prefer_write_q <= 1'b0;
      compute_inflight_q <= '0;
      row_scale_state_q <= RS_IDLE;
      row_scale_row_q <= '0;
      row_scale_value_q <= 32'd0;
      row_scale_advance_wait_q <= 1'b0;
      for (slot_index = 0; slot_index < NUM_SLOTS; slot_index++) begin
        slot_state_q[slot_index] <= SLOT_FREE;
        slot_issue_q[slot_index] <= 2'd0;
        slot_received_q[slot_index] <= 3'd0;
        slot_wait_scale_q[slot_index] <= 1'b0;
        slot_scale_q[slot_index] <= 32'd0;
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
        progress_q <= '0;
        status_q <= desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 48'd0;
        error_q <= 1'b0;
        src0_i32_q <= src0_i32_i;
        row_scale_enable_q <= row_scale_enable_i;
        reduce_rows_q <= reduce_rows_i;
        dst_zero_q <= dst_zero_i;
        row_wait_q <= 1'b0;
        prefer_write_q <= 1'b0;
        compute_inflight_q <= 5'd0;
        row_scale_state_q <= RS_IDLE;
        row_scale_row_q <= 6'd0;
        row_scale_value_q <= 32'd0;
        row_scale_advance_wait_q <= 1'b0;
        for (slot_index = 0; slot_index < NUM_SLOTS; slot_index++) begin
          slot_state_q[slot_index] <= SLOT_FREE;
          slot_issue_q[slot_index] <= 2'd0;
          slot_received_q[slot_index] <= 3'd0;
          slot_wait_scale_q[slot_index] <= 1'b0;
          slot_scale_q[slot_index] <= 32'd0;
        end
      end else begin
        if (state_q == ST_DONE && done_ready_i)
          state_q <= ST_IDLE;

        // 槽位分配：若当前行 row_scale 已缓存或同拍返回，直接写入 slot_scale_q。
        if (allocate_slot) begin
          slot_state_q[free_slot] <= SLOT_FILL;
          slot_issue_q[free_slot] <= 2'd0;
          slot_received_q[free_slot] <= dst_zero_q ? 3'b100 : 3'd0;
          if (dst_zero_q)
            slot_data_q[free_slot][2] <= 64'd0;
          if (!row_scale_enable_q) begin
            slot_wait_scale_q[free_slot] <= 1'b0;
          end else if (row_scale_state_q == RS_VALID) begin
            slot_wait_scale_q[free_slot] <= 1'b0;
            slot_scale_q[free_slot] <= row_scale_value_q;
          end else if (row_scale_rsp_fire) begin
            slot_wait_scale_q[free_slot] <= 1'b0;
            slot_scale_q[free_slot] <= l1_rsp_rdata_i[31:0];
          end else begin
            slot_wait_scale_q[free_slot] <= 1'b1;
          end
          slot_addr_q[free_slot][0] <= src0_row_base_q +
              {10'd0, alloc_block_q, 3'b000};
          slot_addr_q[free_slot][1] <= src1_row_base_q +
              {10'd0, alloc_block_q, 3'b000};
          slot_dst_q[free_slot] <= dst_row_base_q +
              {10'd0, alloc_block_q, 3'b000};
          slot_count_q[free_slot] <=
              alloc_is_last_block && length_odd_q
              ? 2'd1 : 2'd2;
          if (alloc_is_last_block) begin
            alloc_block_q <= 8'd0;
            if (reduce_rows_q) begin
              // 下一输入行复用同一输出行，必须等待本行所有写回完成。
              row_wait_q <= 1'b1;
            end else begin
              if (alloc_row_q + 6'd1 == rows_q) begin
                alloc_done_q <= 1'b1;
              end else begin
                alloc_row_q <= alloc_row_q + 6'd1;
                src0_row_base_q <= src0_row_base_q + row_stride_q;
                src1_row_base_q <= src1_row_base_q + src1_row_stride_q;
                dst_row_base_q <= dst_row_base_q + row_stride_q;
                if (row_scale_enable_q) begin
                  if (row_scale_state_q == RS_VALID || row_scale_rsp_fire)
                    row_scale_state_q <= RS_IDLE;
                  else
                    row_scale_advance_wait_q <= 1'b1;
                end
              end
            end
          end else
            alloc_block_q <= alloc_block_q + 8'd1;
        end

        if (reduce_row_complete) begin
          row_wait_q <= 1'b0;
          if (alloc_row_q + 6'd1 == rows_q)
            alloc_done_q <= 1'b1;
          else begin
            alloc_row_q <= alloc_row_q + 6'd1;
            src0_row_base_q <= src0_row_base_q + row_stride_q;
            src1_row_base_q <= src1_row_base_q + src1_row_stride_q;
          end
        end

        if (request_fire) begin
          if (read_valid && write_valid)
            prefer_write_q <= !choose_write;
          if (!choose_write) begin
            if (read_is_row_scale) begin
              row_scale_state_q <= RS_FETCHING;
              row_scale_row_base_q <= row_scale_row_base_q + 21'd16;
              row_scale_row_q <= row_scale_row_q + 6'd1;
            end else begin
              if (dst_zero_q && slot_issue_q[read_slot] == 2'd1)
                slot_issue_q[read_slot] <= 2'd3;
              else
                slot_issue_q[read_slot] <= slot_issue_q[read_slot] + 2'd1;
            end
          end
        end

        if (response_fire) begin
          if (l1_rsp_status_i != 3'd0 && !error_q) begin
            error_q <= 1'b1;
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {27'd0, tag_addr};
          end else if (l1_rsp_status_i == 3'd0) begin
            if (tag_is_write) begin
              write_responses_q <= write_responses_q + 13'd1;
              progress_q <= progress_q + {13'd0, tag_count};
            end else if (tag_stream == 2'd3) begin
              // 行缩放因子返回：广播至所有等待该系数的槽位。
              row_scale_value_q <= l1_rsp_rdata_i[31:0];
              if (row_scale_advance_wait_q) begin
                row_scale_advance_wait_q <= 1'b0;
                row_scale_state_q <= RS_IDLE;
              end else if (!(allocate_slot && alloc_is_last_block &&
                             !reduce_rows_q && alloc_row_q + 6'd1 != rows_q)) begin
                row_scale_state_q <= RS_VALID;
              end
              for (slot_index = 0; slot_index < NUM_SLOTS; slot_index++) begin
                if (slot_wait_scale_q[slot_index]) begin
                  slot_scale_q[slot_index] <= l1_rsp_rdata_i[31:0];
                  slot_wait_scale_q[slot_index] <= 1'b0;
                  if (slot_state_q[slot_index] == SLOT_FILL &&
                      slot_received_q[slot_index] == 3'b111)
                    slot_state_q[slot_index] <= SLOT_READY;
                end
              end
            end else begin
              for (slot_index = 0; slot_index < NUM_SLOTS; slot_index++) begin
                if (tag_slot == 3'(slot_index)) begin
                  slot_data_q[slot_index][tag_stream] <= l1_rsp_rdata_i;
                  slot_received_q[slot_index][tag_stream] <= 1'b1;
                  if ((slot_received_q[slot_index] | (3'b001 << tag_stream)) == 3'b111 &&
                      !slot_wait_scale_q[slot_index])
                    slot_state_q[slot_index] <= SLOT_READY;
                end
              end
            end
          end
        end

        if (fma_first_input_fire)
          slot_state_q[ready_slot] <= row_scale_enable_q
              ? SLOT_MUL1_WAIT : SLOT_FREE;
        if (fma_second_input_fire)
          slot_state_q[ready_slot] <= SLOT_FREE;

        if (fma_output_fire && fma_tags_match && !fma_output_final) begin
          slot_data_q[fma0_rsp_tag_i[3:1]][0] <= {
            fma1_rsp_result_i, fma0_rsp_result_i
          };
          slot_state_q[fma0_rsp_tag_i[3:1]] <= SLOT_MUL2_READY;
        end

        unique case ({fma_first_input_fire, fma_final_output_fire})
          2'b10: compute_inflight_q <= compute_inflight_q + 5'd1;
          2'b01: compute_inflight_q <= compute_inflight_q - 5'd1;
          default: begin end
        endcase

        if (fma_output_valid && fma_rsp_pair_ready &&
            !fma_tags_match && !error_q) begin
          error_q <= 1'b1;
          status_q <= NPU_STATUS_BAD_DESC;
          fault_addr_q <= {27'd0, fma0_rsp_tag_i[20:0]};
        end

        // 所有已受理 L1 请求返回后，异常即可结束而无需等待被丢弃的算术结果。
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
