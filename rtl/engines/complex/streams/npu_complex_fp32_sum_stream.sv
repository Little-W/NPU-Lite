/*
 * Raw-binary32 row reduction with a full-rate L1 read stream.
 *
 * One 64-bit beat (two FP32 values) is accepted each cycle.  The first FP
 * adder reduces the two lanes, and a second adder updates one of eight
 * interleaved partial sums.  Eight lanes hide the five-stage feedback
 * latency without duplicating the accumulator datapath.  A short balanced
 * tree, run through the same lane adder after the scan drains, produces the
 * row result.
 */
module npu_complex_fp32_sum_stream (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          clear_i,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [20:0]   src_base_i,
  input  logic [20:0]   dst_base_i,
  input  logic [20:0]   src_row_stride_i,
  input  logic [20:0]   dst_row_stride_i,
  input  logic [8:0]    length_i,
  input  logic [5:0]    rows_i,
  input  logic [2:0]    slice_role_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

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
  input  logic [2:0]    l1_rsp_status_i,

  output logic          pair_add_req_valid_o,
  input  logic          pair_add_req_ready_i,
  output logic [31:0]   pair_add_req_lhs_o,
  output logic [31:0]   pair_add_req_rhs_o,
  output logic [4:0]    pair_add_req_tag_o,
  input  logic          pair_add_rsp_valid_i,
  output logic          pair_add_rsp_ready_o,
  input  logic [31:0]   pair_add_rsp_result_i,
  input  logic [4:0]    pair_add_rsp_tag_i,

  output logic          accum_add_req_valid_o,
  input  logic          accum_add_req_ready_i,
  output logic [31:0]   accum_add_req_lhs_o,
  output logic [31:0]   accum_add_req_rhs_o,
  output logic [2:0]    accum_add_req_tag_o,
  input  logic          accum_add_rsp_valid_i,
  output logic          accum_add_rsp_ready_o,
  input  logic [31:0]   accum_add_rsp_result_i,
  input  logic [2:0]    accum_add_rsp_tag_i
);
  import npu_engine_pkg::*;

  localparam logic [2:0] SLICE_SINGLE          = 3'd0;
  localparam logic [2:0] SLICE_REDUCE0_PARTIAL = 3'd1;
  localparam logic [2:0] SLICE_REDUCE0_FINAL   = 3'd2;

  localparam logic [1:0] PAIR_SCAN   = 2'd0;
  localparam logic [1:0] PAIR_REDUCE = 2'd1;
  localparam logic [1:0] PAIR_MERGE  = 2'd2;

  typedef enum logic [3:0] {
    ST_IDLE,
    ST_SCAN,
    ST_DRAIN,
    ST_REDUCE_SETUP,
    ST_REDUCE,
    ST_MERGE,
    ST_MERGE_WAIT,
    ST_WRITE_REQ,
    ST_WRITE_WAIT,
    ST_ERROR_DRAIN,
    ST_DONE
  } state_t;

  state_t state_q;
  logic [20:0] src_row_base_q, dst_row_base_q;
  logic [20:0] src_row_stride_q, dst_row_stride_q;
  logic [7:0] beats_per_row_q, issue_beat_q, response_beat_q;
  logic [8:0] length_q;
  logic [7:0] accum_results_q;
  logic [5:0] row_q, rows_q;
  logic [2:0] slice_role_q;
  logic [31:0] accum_q [0:7];
  logic [31:0] work_q [0:7];
  logic [3:0] reduce_count_q, reduce_issue_q, reduce_receive_q;
  logic [31:0] row_sum_q, write_sum_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  // At most 63 rows of 511 elements (packed tails round up to 512).
  logic [14:0] progress_q;
  logic [8:0] pair_inflight_q, accum_inflight_q;

  logic slice_active_q;
  logic [31:0] slice_sum_q;
  logic [12:0] slice_elements_q;

  wire task_start = task_valid_i && task_ready_o;
  wire [7:0] input_beats = length_i[8:1] + {7'd0, length_i[0]};
  wire slice_is_partial = slice_role_i == SLICE_REDUCE0_PARTIAL;
  wire slice_is_final = slice_role_i == SLICE_REDUCE0_FINAL;
  wire [13:0] requested_slice_elements =
      {1'b0, slice_elements_q} + {5'd0, length_i};
  wire slice_sequence_valid =
      (slice_role_i == SLICE_SINGLE && !slice_active_q) ||
      (slice_is_partial && rows_i == 1 &&
       requested_slice_elements <= 14'd4096) ||
      (slice_is_final && rows_i == 1 && slice_active_q &&
       requested_slice_elements <= 14'd4096);

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = {{49{1'b0}}, progress_q};

  logic tag_s_valid, tag_s_ready, tag_m_valid, tag_m_ready;
  logic [21:0] tag_s_data, tag_m_data;
  logic tag_empty_after;
  wire tag_is_write = tag_m_data[21];
  wire [20:0] tag_addr = tag_m_data[20:0];

  // 明确同步BRAM，避免LUTRAM到同slice读寄存器的过短保持路径；读延迟不变。
  npu_sync_fifo #(.WIDTH(22), .DEPTH(8), .BLOCK_RAM(1'b1)) u_request_tag_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(clear_i || task_start),
    .s_valid_i(tag_s_valid),
    .s_ready_o(tag_s_ready),
    .s_data_i(tag_s_data),
    .m_valid_o(tag_m_valid),
    .m_ready_i(tag_m_ready),
    .m_data_o(tag_m_data),
    .empty_after_o(tag_empty_after)
  );

  wire read_request = state_q == ST_SCAN && issue_beat_q < beats_per_row_q;
  wire write_request = state_q == ST_WRITE_REQ;
  assign l1_req_valid_o = (read_request || write_request) && tag_s_ready;
  assign l1_req_write_o = write_request;
  assign l1_req_addr_o = write_request
      ? dst_row_base_q
      : src_row_base_q + {9'd0, issue_beat_q, 3'b000};
  assign l1_req_wdata_o = write_request ? {32'd0, write_sum_q} : 64'd0;
  assign l1_req_wstrb_o = write_request ? 8'h0f : 8'd0;
  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  assign tag_s_valid = request_fire;
  assign tag_s_data = {l1_req_write_o, l1_req_addr_o};
  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;

  wire pair_output_scan = pair_add_rsp_tag_i[4:3] == PAIR_SCAN;
  wire pair_output_reduce = pair_add_rsp_tag_i[4:3] == PAIR_REDUCE;
  wire pair_output_merge = pair_add_rsp_tag_i[4:3] == PAIR_MERGE;

  wire successful_read_response = l1_rsp_valid_i && tag_m_valid &&
      !tag_is_write && l1_rsp_status_i == 0 &&
      state_q != ST_ERROR_DRAIN;
  wire scan_pair_valid = successful_read_response;
  wire reduce_pair_valid = state_q == ST_REDUCE &&
      reduce_issue_q < {1'b0, reduce_count_q[3:1]};
  wire merge_pair_valid = state_q == ST_MERGE;

  always_comb begin
    pair_add_req_valid_o = 1'b0;
    pair_add_req_lhs_o = 32'd0;
    pair_add_req_rhs_o = 32'd0;
    pair_add_req_tag_o = 5'd0;
    if (scan_pair_valid) begin
      pair_add_req_valid_o = 1'b1;
      pair_add_req_lhs_o = l1_rsp_rdata_i[31:0];
      pair_add_req_rhs_o = length_q[0] && response_beat_q + 1'b1 == beats_per_row_q
          ? 32'd0 : l1_rsp_rdata_i[63:32];
      pair_add_req_tag_o = {PAIR_SCAN, response_beat_q[2:0]};
    end else if (reduce_pair_valid) begin
      pair_add_req_valid_o = 1'b1;
      pair_add_req_lhs_o = work_q[{reduce_issue_q[1:0], 1'b0}];
      pair_add_req_rhs_o = work_q[{reduce_issue_q[1:0], 1'b0} + 3'd1];
      pair_add_req_tag_o = {PAIR_REDUCE, reduce_issue_q[2:0]};
    end else if (merge_pair_valid) begin
      pair_add_req_valid_o = 1'b1;
      pair_add_req_lhs_o = slice_sum_q;
      pair_add_req_rhs_o = row_sum_q;
      pair_add_req_tag_o = {PAIR_MERGE, 3'd0};
    end
  end

  assign accum_add_req_valid_o = pair_add_rsp_valid_i && pair_output_scan &&
      state_q != ST_ERROR_DRAIN;
  assign accum_add_req_lhs_o = accum_q[pair_add_rsp_tag_i[2:0]];
  assign accum_add_req_rhs_o = pair_add_rsp_result_i;
  assign accum_add_req_tag_o = pair_add_rsp_tag_i[2:0];
  assign pair_add_rsp_ready_o = state_q == ST_ERROR_DRAIN ||
      !pair_output_scan || accum_add_req_ready_i;
  assign accum_add_rsp_ready_o = 1'b1;

  assign l1_rsp_ready_o = tag_m_valid &&
      (tag_is_write || state_q == ST_ERROR_DRAIN ||
       l1_rsp_status_i != 0 || pair_add_req_ready_i);
  assign tag_m_ready = l1_rsp_valid_i && l1_rsp_ready_o;
  wire response_fire = tag_m_ready;
  wire pair_input_fire = pair_add_req_valid_o && pair_add_req_ready_i;
  wire pair_output_fire = pair_add_rsp_valid_i && pair_add_rsp_ready_o;
  wire accum_input_fire = accum_add_req_valid_o && accum_add_req_ready_i;
  wire accum_output_fire = accum_add_rsp_valid_i;
  wire scan_drained = response_beat_q == beats_per_row_q &&
      accum_results_q == beats_per_row_q &&
      pair_inflight_q == 0 && accum_inflight_q == 0;
  wire unused_fifo_lookahead = tag_empty_after;

  integer lane;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      src_row_base_q <= '0;
      dst_row_base_q <= '0;
      src_row_stride_q <= '0;
      dst_row_stride_q <= '0;
      beats_per_row_q <= '0;
      length_q <= '0;
      issue_beat_q <= '0;
      response_beat_q <= '0;
      accum_results_q <= '0;
      row_q <= '0;
      rows_q <= '0;
      slice_role_q <= SLICE_SINGLE;
      reduce_count_q <= '0;
      reduce_issue_q <= '0;
      reduce_receive_q <= '0;
      row_sum_q <= '0;
      write_sum_q <= '0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= '0;
      progress_q <= '0;
      pair_inflight_q <= '0;
      accum_inflight_q <= '0;
      slice_active_q <= 1'b0;
      slice_sum_q <= '0;
      slice_elements_q <= '0;
      for (lane = 0; lane < 8; lane++) begin
        accum_q[lane] <= 32'd0;
        work_q[lane] <= 32'd0;
      end
    end else if (clear_i) begin
      // 仅在已完成 PARTIAL 后清除跨格式旧事务，此时无在途 L1/FMA 请求。
      state_q <= ST_IDLE;
      slice_active_q <= 1'b0;
      slice_sum_q <= '0;
      slice_elements_q <= '0;
      pair_inflight_q <= '0;
      accum_inflight_q <= '0;
    end else begin
      if (task_start) begin
        state_q <= desc_valid_i && slice_sequence_valid ? ST_SCAN : ST_DONE;
        src_row_base_q <= src_base_i;
        dst_row_base_q <= dst_base_i;
        src_row_stride_q <= src_row_stride_i;
        dst_row_stride_q <= dst_row_stride_i;
        beats_per_row_q <= input_beats;
        length_q <= length_i;
        issue_beat_q <= 8'd0;
        response_beat_q <= 8'd0;
        accum_results_q <= 8'd0;
        row_q <= 6'd0;
        rows_q <= rows_i;
        slice_role_q <= slice_role_i;
        status_q <= desc_valid_i && slice_sequence_valid
            ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 48'd0;
        progress_q <= '0;
        pair_inflight_q <= 9'd0;
        accum_inflight_q <= 9'd0;
        for (lane = 0; lane < 8; lane++)
          accum_q[lane] <= 32'd0;
        if (!desc_valid_i || !slice_sequence_valid) begin
          slice_active_q <= 1'b0;
          slice_sum_q <= 32'd0;
          slice_elements_q <= 13'd0;
        end
      end else begin
        if (state_q == ST_DONE && done_ready_i)
          state_q <= ST_IDLE;

        if (request_fire) begin
          if (state_q == ST_SCAN) begin
            issue_beat_q <= issue_beat_q + 1'b1;
            if (issue_beat_q + 1'b1 == beats_per_row_q)
              state_q <= ST_DRAIN;
          end else if (state_q == ST_WRITE_REQ)
            state_q <= ST_WRITE_WAIT;
        end

        if (response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, tag_addr};
            state_q <= ST_ERROR_DRAIN;
            slice_active_q <= 1'b0;
            slice_sum_q <= 32'd0;
            slice_elements_q <= 13'd0;
          end else if (tag_is_write) begin
            progress_q <= progress_q + 1'b1;
            if (slice_role_q == SLICE_REDUCE0_FINAL) begin
              slice_active_q <= 1'b0;
              slice_sum_q <= 32'd0;
              slice_elements_q <= 13'd0;
              state_q <= ST_DONE;
            end else if (row_q + 1'b1 == rows_q) begin
              state_q <= ST_DONE;
            end else begin
              row_q <= row_q + 1'b1;
              src_row_base_q <= src_row_base_q + src_row_stride_q;
              dst_row_base_q <= dst_row_base_q + dst_row_stride_q;
              issue_beat_q <= 8'd0;
              response_beat_q <= 8'd0;
              accum_results_q <= 8'd0;
              for (lane = 0; lane < 8; lane++)
                accum_q[lane] <= 32'd0;
              state_q <= ST_SCAN;
            end
          end else begin
            response_beat_q <= response_beat_q + 1'b1;
          end
        end

        if (accum_output_fire) begin
          accum_q[accum_add_rsp_tag_i] <= accum_add_rsp_result_i;
          accum_results_q <= accum_results_q + 1'b1;
        end

        unique case ({pair_input_fire, pair_output_fire})
          2'b10: pair_inflight_q <= pair_inflight_q + 1'b1;
          2'b01: pair_inflight_q <= pair_inflight_q - 1'b1;
          default: begin end
        endcase
        unique case ({accum_input_fire, accum_output_fire})
          2'b10: accum_inflight_q <= accum_inflight_q + 1'b1;
          2'b01: accum_inflight_q <= accum_inflight_q - 1'b1;
          default: begin end
        endcase

        if (state_q == ST_DRAIN && scan_drained)
          state_q <= ST_REDUCE_SETUP;

        if (state_q == ST_REDUCE_SETUP) begin
          for (lane = 0; lane < 8; lane++)
            work_q[lane] <= accum_q[lane];
          reduce_count_q <= 4'd8;
          reduce_issue_q <= 4'd0;
          reduce_receive_q <= 4'd0;
          state_q <= ST_REDUCE;
        end

        if (state_q == ST_REDUCE && pair_input_fire)
          reduce_issue_q <= reduce_issue_q + 1'b1;

        if (pair_output_fire && pair_output_reduce) begin
          work_q[pair_add_rsp_tag_i[2:0]] <= pair_add_rsp_result_i;
          if (reduce_receive_q + 1'b1 ==
              {1'b0, reduce_count_q[3:1]}) begin
            reduce_issue_q <= 4'd0;
            reduce_receive_q <= 4'd0;
            if (reduce_count_q == 4'd2) begin
              row_sum_q <= pair_add_rsp_result_i;
              if (slice_role_q == SLICE_SINGLE) begin
                write_sum_q <= pair_add_rsp_result_i;
                state_q <= ST_WRITE_REQ;
              end else if (slice_role_q == SLICE_REDUCE0_PARTIAL &&
                           !slice_active_q) begin
                slice_active_q <= 1'b1;
                slice_sum_q <= pair_add_rsp_result_i;
                slice_elements_q <= {4'd0, length_q};
                state_q <= ST_DONE;
              end else begin
                state_q <= ST_MERGE;
              end
            end else begin
              reduce_count_q <= {1'b0, reduce_count_q[3:1]};
            end
          end else
            reduce_receive_q <= reduce_receive_q + 1'b1;
        end

        if (state_q == ST_MERGE && pair_input_fire)
          state_q <= ST_MERGE_WAIT;

        if (pair_output_fire && pair_output_merge) begin
          if (slice_role_q == SLICE_REDUCE0_PARTIAL) begin
            slice_active_q <= 1'b1;
            slice_sum_q <= pair_add_rsp_result_i;
            slice_elements_q <= slice_elements_q + {4'd0, length_q};
            state_q <= ST_DONE;
          end else begin
            write_sum_q <= pair_add_rsp_result_i;
            state_q <= ST_WRITE_REQ;
          end
        end

        if (state_q == ST_ERROR_DRAIN && !tag_m_valid &&
            !l1_rsp_valid_i && pair_inflight_q == 0 &&
            accum_inflight_q == 0)
          state_q <= ST_DONE;
      end
    end
  end

endmodule
