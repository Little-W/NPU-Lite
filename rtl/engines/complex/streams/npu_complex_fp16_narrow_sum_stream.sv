/*
 * Packed-binary16 row reduction using the two shared mixed-FMA units.
 *
 * Eight input lanes are read per block.  The first registered reduction
 * level uses both four-lane FMA units, and the following registered levels
 * reduce the four pair sums to one binary16 value.  Only one feedback update
 * is live at a time, so the long arithmetic pipeline never forms a same-cycle
 * combinational loop.
 */
module npu_complex_fp16_narrow_sum_stream (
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
  output logic          fma0_req_valid_o,
  input  logic          fma0_req_ready_i,
  output logic [63:0]   fma0_req_a_o,
  output logic [63:0]   fma0_req_b_o,
  output logic [63:0]   fma0_req_c_o,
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
  output logic [22:0]   fma1_req_tag_o,
  input  logic          fma1_rsp_valid_i,
  output logic          fma1_rsp_ready_o,
  input  logic [63:0]   fma1_rsp_result_i,
  input  logic [22:0]   fma1_rsp_tag_i
);
  import npu_engine_pkg::*;

  localparam logic [2:0] SLICE_SINGLE  = 3'd0;
  localparam logic [2:0] SLICE_PARTIAL = 3'd1;
  localparam logic [2:0] SLICE_FINAL   = 3'd2;
  localparam logic [2:0] TAG_PAIR      = 3'd1;
  localparam logic [2:0] TAG_HALF      = 3'd2;
  localparam logic [2:0] TAG_BLOCK     = 3'd3;
  localparam logic [2:0] TAG_ACCUM     = 3'd4;
  localparam logic [2:0] TAG_MERGE     = 3'd5;

  typedef enum logic [4:0] {
    ST_IDLE, ST_READ0_REQ, ST_READ0_WAIT, ST_READ1_REQ, ST_READ1_WAIT,
    ST_PAIR_REQ, ST_PAIR_WAIT, ST_HALF_REQ, ST_HALF_WAIT,
    ST_BLOCK_REQ, ST_BLOCK_WAIT, ST_ACCUM_REQ, ST_ACCUM_WAIT,
    ST_MERGE_REQ, ST_MERGE_WAIT, ST_WRITE_REQ, ST_WRITE_WAIT, ST_DONE
  } state_t;

  state_t state_q;
  // 行地址与接口同为 21 位，避免访问 1 MiB 以上时折回下半区。
  logic [20:0] src_row_q, dst_row_q, src_stride_q, dst_stride_q;
  logic [8:0] length_q;
  logic [5:0] rows_q, row_q;
  logic [5:0] blocks_q, block_q;
  logic [2:0] slice_role_q;
  logic [63:0] beat0_q, beat1_q;
  logic [15:0] pair_q [0:3];
  logic [15:0] half0_q, half1_q, block_sum_q, row_sum_q;
  logic slice_active_q;
  logic [15:0] slice_sum_q;
  logic [12:0] slice_elements_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  // At most 63 rows of 511 elements (packed tails round up to 512).
  logic [14:0] progress_q;

  wire task_start = task_valid_i && task_ready_o;
  wire slice_sequence_valid =
      (slice_role_i == SLICE_SINGLE && !slice_active_q) ||
      (slice_role_i == SLICE_PARTIAL && rows_i == 1 &&
       {1'b0, slice_elements_q} + {5'd0, length_i} <= 14'd4096) ||
      (slice_role_i == SLICE_FINAL && rows_i == 1 && slice_active_q &&
       {1'b0, slice_elements_q} + {5'd0, length_i} <= 14'd4096);
  wire [8:0] block_base_element = {block_q, 3'b000};
  wire last_block = block_q + 1'b1 == blocks_q;
  wire fma_pair_ready = fma0_req_ready_i && fma1_req_ready_i;
  wire fma_pair_valid = fma0_rsp_valid_i && fma1_rsp_valid_i;
  wire fma_tags_match = fma0_rsp_tag_i == fma1_rsp_tag_i;
  wire unused_fma0_rsp_high = ^fma0_rsp_result_i[63:32];
  wire unused_fma1_rsp_high = ^fma1_rsp_result_i[63:32];

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = {{49{1'b0}}, progress_q};

  assign l1_req_valid_o = state_q == ST_READ0_REQ ||
      state_q == ST_READ1_REQ || state_q == ST_WRITE_REQ;
  assign l1_req_write_o = state_q == ST_WRITE_REQ;
  assign l1_req_addr_o = state_q == ST_WRITE_REQ ? dst_row_q :
      src_row_q + {10'd0, block_q, 4'b0000} +
      ((state_q == ST_READ1_REQ || state_q == ST_READ1_WAIT)
          ? 21'd8 : 21'd0);
  assign l1_req_wdata_o = {48'd0, row_sum_q};
  assign l1_req_wstrb_o = state_q == ST_WRITE_REQ ? 8'h03 : 8'd0;
  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;
  assign l1_rsp_ready_o = state_q == ST_READ0_WAIT ||
      state_q == ST_READ1_WAIT || state_q == ST_WRITE_WAIT;

  always_comb begin
    fma0_req_valid_o = 1'b0;
    fma1_req_valid_o = 1'b0;
    fma0_req_a_o = 64'd0;
    fma1_req_a_o = 64'd0;
    fma0_req_b_o = 64'h3c00_3c00_3c00_3c00;
    fma1_req_b_o = 64'h3c00_3c00_3c00_3c00;
    fma0_req_c_o = 64'd0;
    fma1_req_c_o = 64'd0;
    fma0_req_tag_o = 23'd0;
    fma1_req_tag_o = 23'd0;
    case (state_q)
      ST_PAIR_REQ: begin
        fma0_req_valid_o = fma_pair_ready;
        fma1_req_valid_o = fma_pair_ready;
        if (block_base_element < length_q)
          fma0_req_a_o[15:0] = beat0_q[15:0];
        if (block_base_element + 9'd1 < length_q)
          fma0_req_c_o[15:0] = beat0_q[31:16];
        if (block_base_element + 9'd2 < length_q)
          fma0_req_a_o[31:16] = beat0_q[47:32];
        if (block_base_element + 9'd3 < length_q)
          fma0_req_c_o[31:16] = beat0_q[63:48];
        if (block_base_element + 9'd4 < length_q)
          fma1_req_a_o[15:0] = beat1_q[15:0];
        if (block_base_element + 9'd5 < length_q)
          fma1_req_c_o[15:0] = beat1_q[31:16];
        if (block_base_element + 9'd6 < length_q)
          fma1_req_a_o[31:16] = beat1_q[47:32];
        if (block_base_element + 9'd7 < length_q)
          fma1_req_c_o[31:16] = beat1_q[63:48];
        fma0_req_tag_o = {20'd0, TAG_PAIR};
        fma1_req_tag_o = {20'd0, TAG_PAIR};
      end
      ST_HALF_REQ: begin
        fma0_req_valid_o = fma_pair_ready;
        fma1_req_valid_o = fma_pair_ready;
        fma0_req_a_o[15:0] = pair_q[0];
        fma0_req_c_o[15:0] = pair_q[1];
        fma1_req_a_o[15:0] = pair_q[2];
        fma1_req_c_o[15:0] = pair_q[3];
        fma0_req_tag_o = {20'd0, TAG_HALF};
        fma1_req_tag_o = {20'd0, TAG_HALF};
      end
      ST_BLOCK_REQ: begin
        fma0_req_valid_o = fma0_req_ready_i;
        fma0_req_a_o[15:0] = half0_q;
        fma0_req_c_o[15:0] = half1_q;
        fma0_req_tag_o = {20'd0, TAG_BLOCK};
      end
      ST_ACCUM_REQ: begin
        fma0_req_valid_o = fma0_req_ready_i;
        fma0_req_a_o[15:0] = block_sum_q;
        fma0_req_c_o[15:0] = row_sum_q;
        fma0_req_tag_o = {20'd0, TAG_ACCUM};
      end
      ST_MERGE_REQ: begin
        fma0_req_valid_o = fma0_req_ready_i;
        fma0_req_a_o[15:0] = row_sum_q;
        fma0_req_c_o[15:0] = slice_sum_q;
        fma0_req_tag_o = {20'd0, TAG_MERGE};
      end
      default: begin end
    endcase
  end

  assign fma0_rsp_ready_o = state_q == ST_PAIR_WAIT ? fma_pair_valid :
      state_q == ST_HALF_WAIT ? fma_pair_valid :
      state_q == ST_BLOCK_WAIT || state_q == ST_ACCUM_WAIT ||
      state_q == ST_MERGE_WAIT;
  assign fma1_rsp_ready_o = (state_q == ST_PAIR_WAIT ||
      state_q == ST_HALF_WAIT) && fma_pair_valid;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      src_row_q <= 0; dst_row_q <= 0; src_stride_q <= 0; dst_stride_q <= 0;
      length_q <= 0; rows_q <= 0; row_q <= 0; blocks_q <= 0; block_q <= 0;
      slice_role_q <= SLICE_SINGLE;
      beat0_q <= 0; beat1_q <= 0;
      for (int lane = 0; lane < 4; lane++) pair_q[lane] <= 0;
      half0_q <= 0; half1_q <= 0; block_sum_q <= 0; row_sum_q <= 0;
      slice_active_q <= 1'b0; slice_sum_q <= 0; slice_elements_q <= 0;
      status_q <= NPU_STATUS_SUCCESS; fault_addr_q <= 0; progress_q <= 0;
    end else if (clear_i) begin
      state_q <= ST_IDLE; slice_active_q <= 0; slice_sum_q <= 0; slice_elements_q <= 0;
    end else begin
      if (task_start) begin
        state_q <= desc_valid_i && slice_sequence_valid
            ? ST_READ0_REQ : ST_DONE;
        src_row_q <= src_base_i; dst_row_q <= dst_base_i;
        src_stride_q <= src_row_stride_i; dst_stride_q <= dst_row_stride_i;
        length_q <= length_i; rows_q <= rows_i; row_q <= 0;
        blocks_q <= 6'((length_i + 9'd7) >> 3); block_q <= 0;
        slice_role_q <= slice_role_i; row_sum_q <= 0;
        status_q <= desc_valid_i && slice_sequence_valid
            ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 0; progress_q <= 0;
        if (!desc_valid_i || !slice_sequence_valid) begin
          slice_active_q <= 1'b0;
          slice_sum_q <= 0;
          slice_elements_q <= 0;
        end
      end else begin
        case (state_q)
          ST_IDLE: begin end
          ST_READ0_REQ:
            if (l1_req_valid_o && l1_req_ready_i) state_q <= ST_READ0_WAIT;
          ST_READ0_WAIT:
            if (l1_rsp_valid_i && l1_rsp_ready_o) begin
              if (l1_rsp_status_i != 0) begin
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_addr_q <= {27'd0, l1_req_addr_o}; state_q <= ST_DONE;
              end else begin beat0_q <= l1_rsp_rdata_i; state_q <= ST_READ1_REQ; end
            end
          ST_READ1_REQ:
            if (l1_req_valid_o && l1_req_ready_i) state_q <= ST_READ1_WAIT;
          ST_READ1_WAIT:
            if (l1_rsp_valid_i && l1_rsp_ready_o) begin
              if (l1_rsp_status_i != 0) begin
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_addr_q <= {27'd0, l1_req_addr_o}; state_q <= ST_DONE;
              end else begin beat1_q <= l1_rsp_rdata_i; state_q <= ST_PAIR_REQ; end
            end
          ST_PAIR_REQ:
            if (fma0_req_valid_o) state_q <= ST_PAIR_WAIT;
          ST_PAIR_WAIT:
            if (fma_pair_valid && fma0_rsp_ready_o) begin
              if (!fma_tags_match) begin
                status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
              end else begin
                pair_q[0] <= fma0_rsp_result_i[15:0];
                pair_q[1] <= fma0_rsp_result_i[31:16];
                pair_q[2] <= fma1_rsp_result_i[15:0];
                pair_q[3] <= fma1_rsp_result_i[31:16];
                state_q <= ST_HALF_REQ;
              end
            end
          ST_HALF_REQ:
            if (fma0_req_valid_o) state_q <= ST_HALF_WAIT;
          ST_HALF_WAIT:
            if (fma_pair_valid && fma0_rsp_ready_o) begin
              if (!fma_tags_match) begin
                status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE;
              end else begin
                half0_q <= fma0_rsp_result_i[15:0];
                half1_q <= fma1_rsp_result_i[15:0];
                state_q <= ST_BLOCK_REQ;
              end
            end
          ST_BLOCK_REQ:
            if (fma0_req_valid_o) state_q <= ST_BLOCK_WAIT;
          ST_BLOCK_WAIT:
            if (fma0_rsp_valid_i && fma0_rsp_ready_o) begin
              block_sum_q <= fma0_rsp_result_i[15:0];
              state_q <= ST_ACCUM_REQ;
            end
          ST_ACCUM_REQ:
            if (fma0_req_valid_o) state_q <= ST_ACCUM_WAIT;
          ST_ACCUM_WAIT:
            if (fma0_rsp_valid_i && fma0_rsp_ready_o) begin
              row_sum_q <= fma0_rsp_result_i[15:0];
              if (!last_block) begin
                block_q <= block_q + 1'b1;
                state_q <= ST_READ0_REQ;
              end else if (slice_role_q != SLICE_SINGLE && slice_active_q)
                state_q <= ST_MERGE_REQ;
              else if (slice_role_q == SLICE_PARTIAL) begin
                slice_active_q <= 1'b1;
                slice_sum_q <= fma0_rsp_result_i[15:0];
                slice_elements_q <= slice_elements_q + {4'd0, length_q};
                state_q <= ST_DONE;
              end else state_q <= ST_WRITE_REQ;
            end
          ST_MERGE_REQ:
            if (fma0_req_valid_o) state_q <= ST_MERGE_WAIT;
          ST_MERGE_WAIT:
            if (fma0_rsp_valid_i && fma0_rsp_ready_o) begin
              row_sum_q <= fma0_rsp_result_i[15:0];
              if (slice_role_q == SLICE_PARTIAL) begin
                slice_sum_q <= fma0_rsp_result_i[15:0];
                slice_elements_q <= slice_elements_q + {4'd0, length_q};
                state_q <= ST_DONE;
              end else state_q <= ST_WRITE_REQ;
            end
          ST_WRITE_REQ:
            if (l1_req_valid_o && l1_req_ready_i) state_q <= ST_WRITE_WAIT;
          ST_WRITE_WAIT:
            if (l1_rsp_valid_i && l1_rsp_ready_o) begin
              if (l1_rsp_status_i != 0) begin
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_addr_q <= {27'd0, dst_row_q}; state_q <= ST_DONE;
              end else begin
                progress_q <= progress_q + 1'b1;
                if (slice_role_q == SLICE_FINAL) begin
                  slice_active_q <= 1'b0; slice_sum_q <= 0;
                  slice_elements_q <= 0; state_q <= ST_DONE;
                end else if (row_q + 1'b1 == rows_q) state_q <= ST_DONE;
                else begin
                  row_q <= row_q + 1'b1; block_q <= 0; row_sum_q <= 0;
                  src_row_q <= src_row_q + src_stride_q;
                  dst_row_q <= dst_row_q + dst_stride_q;
                  state_q <= ST_READ0_REQ;
                end
              end
            end
          ST_DONE: if (done_ready_i) state_q <= ST_IDLE;
          default: state_q <= ST_DONE;
        endcase
      end
    end
  end
endmodule
