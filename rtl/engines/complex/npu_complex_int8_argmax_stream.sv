/*
 * Matrix tiled-C INT8 ARGMAX stream.
 *
 * Direct Matrix stores sixteen INT8 columns in the first sixteen bytes of
 * every 64-byte C tile.  The compatibility controller reads those bytes one
 * at a time.  This stream reads two 64-bit beats per tile and reduces eight
 * candidates per response.  PARTIAL/FINAL commands retain the maximum and
 * its concatenated-slice index between tasks; only FINAL writes an INT32
 * result.  The task controller has no per-element state.
 */
module npu_complex_int8_argmax_stream (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [19:0]   src_base_i,
  input  logic [19:0]   dst_base_i,
  input  logic [8:0]    length_i,
  input  logic [2:0]    slice_role_i,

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
  input  logic [2:0]    l1_rsp_status_i
);
  import npu_engine_pkg::*;

  localparam logic [2:0] SLICE_SINGLE          = 3'd0;
  localparam logic [2:0] SLICE_REDUCE0_PARTIAL = 3'd1;
  localparam logic [2:0] SLICE_REDUCE0_FINAL   = 3'd2;

  typedef enum logic [1:0] {ST_IDLE, ST_READ, ST_WRITE, ST_DONE} state_t;
  state_t state_q;

  logic [19:0] src_base_q, dst_base_q;
  logic [8:0] length_q;
  logic [2:0] slice_role_q;
  logic [5:0] total_beats_q, read_issue_q, read_rsp_q;
  logic write_issued_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;
  logic error_q;

  logic slice_active_q;
  logic [31:0] slice_total_count_q;
  logic max_valid_q;
  logic signed [7:0] max_value_q;
  logic [31:0] max_index_q;

  wire task_start = task_valid_i && task_ready_o;
  wire read_request = state_q == ST_READ && !error_q &&
      read_issue_q < total_beats_q;
  wire write_request = state_q == ST_WRITE && !write_issued_q;
  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  wire response_fire = l1_rsp_valid_i && l1_rsp_ready_o;
  wire response_error = response_fire && l1_rsp_status_i != 0;
  wire [8:0] response_element_base = {read_rsp_q, 3'b000};
  wire [31:0] response_global_base = slice_total_count_q +
      {23'd0, response_element_base};

  /*
   * A candidate is {valid, signed_value, global_index}.  max_candidate keeps
   * its left operand on equal values, which implements architectural
   * first-maximum tie breaking across lanes, beats and slices.
   */
  function automatic logic [40:0] max_candidate(
    input logic [40:0] left,
    input logic [40:0] right
  );
    begin
      if (!left[40])
        max_candidate = right;
      else if (!right[40])
        max_candidate = left;
      else if ($signed(right[39:32]) > $signed(left[39:32]))
        max_candidate = right;
      else
        max_candidate = left;
    end
  endfunction

  wire [40:0] lane0 = {
    response_element_base < length_q,
    l1_rsp_rdata_i[7:0], response_global_base
  };
  wire [40:0] lane1 = {
    response_element_base + 9'd1 < length_q,
    l1_rsp_rdata_i[15:8], response_global_base + 32'd1
  };
  wire [40:0] lane2 = {
    response_element_base + 9'd2 < length_q,
    l1_rsp_rdata_i[23:16], response_global_base + 32'd2
  };
  wire [40:0] lane3 = {
    response_element_base + 9'd3 < length_q,
    l1_rsp_rdata_i[31:24], response_global_base + 32'd3
  };
  wire [40:0] lane4 = {
    response_element_base + 9'd4 < length_q,
    l1_rsp_rdata_i[39:32], response_global_base + 32'd4
  };
  wire [40:0] lane5 = {
    response_element_base + 9'd5 < length_q,
    l1_rsp_rdata_i[47:40], response_global_base + 32'd5
  };
  wire [40:0] lane6 = {
    response_element_base + 9'd6 < length_q,
    l1_rsp_rdata_i[55:48], response_global_base + 32'd6
  };
  wire [40:0] lane7 = {
    response_element_base + 9'd7 < length_q,
    l1_rsp_rdata_i[63:56], response_global_base + 32'd7
  };
  wire [40:0] pair01 = max_candidate(lane0, lane1);
  wire [40:0] pair23 = max_candidate(lane2, lane3);
  wire [40:0] pair45 = max_candidate(lane4, lane5);
  wire [40:0] pair67 = max_candidate(lane6, lane7);
  wire [40:0] half0 = max_candidate(pair01, pair23);
  wire [40:0] half1 = max_candidate(pair45, pair67);
  wire [40:0] beat_max = max_candidate(half0, half1);
  wire [40:0] accumulated_max = max_candidate(
      {max_valid_q, max_value_q, max_index_q}, beat_max);

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  assign l1_req_valid_o = read_request || write_request;
  assign l1_req_write_o = write_request;
  assign l1_req_addr_o = write_request
      ? dst_base_q
      : src_base_q + {9'd0, read_issue_q[5:1], 6'd0} +
        {16'd0, read_issue_q[0], 3'd0};
  assign l1_req_wdata_o = write_request ? {32'd0, max_index_q} : 64'd0;
  assign l1_req_wstrb_o = write_request ? 8'h0f : 8'd0;
  assign l1_rsp_ready_o = state_q == ST_READ || state_q == ST_WRITE;
  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      src_base_q <= 20'd0;
      dst_base_q <= 20'd0;
      length_q <= 9'd0;
      slice_role_q <= SLICE_SINGLE;
      total_beats_q <= 6'd0;
      read_issue_q <= 6'd0;
      read_rsp_q <= 6'd0;
      write_issued_q <= 1'b0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= 64'd0;
      error_q <= 1'b0;
      slice_active_q <= 1'b0;
      slice_total_count_q <= 32'd0;
      max_valid_q <= 1'b0;
      max_value_q <= -8'sd128;
      max_index_q <= 32'd0;
    end else begin
      if (task_start) begin
        src_base_q <= src_base_i;
        dst_base_q <= dst_base_i;
        length_q <= length_i;
        slice_role_q <= slice_role_i;
        total_beats_q <= length_i[8:3] +
                         {5'd0, |length_i[2:0]};
        read_issue_q <= 6'd0;
        read_rsp_q <= 6'd0;
        write_issued_q <= 1'b0;
        status_q <= NPU_STATUS_SUCCESS;
        fault_addr_q <= 48'd0;
        progress_q <= 64'd0;
        error_q <= 1'b0;
        if (slice_role_i == SLICE_SINGLE || !slice_active_q) begin
          slice_total_count_q <= 32'd0;
          max_valid_q <= 1'b0;
          max_value_q <= -8'sd128;
          max_index_q <= 32'd0;
        end
        if (!desc_valid_i ||
            slice_role_i > SLICE_REDUCE0_FINAL ||
            (slice_role_i == SLICE_SINGLE && slice_active_q)) begin
          status_q <= NPU_STATUS_BAD_DESC;
          fault_addr_q <= 48'd0;
          error_q <= 1'b1;
          slice_active_q <= 1'b0;
          state_q <= ST_DONE;
        end else begin
          state_q <= ST_READ;
        end
      end else if (state_q == ST_READ) begin
        if (request_fire)
          read_issue_q <= read_issue_q + 1'b1;
        if (response_fire) begin
          read_rsp_q <= read_rsp_q + 1'b1;
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, src_base_q +
                {9'd0, read_rsp_q[5:1], 6'd0} +
                {16'd0, read_rsp_q[0], 3'd0}};
            error_q <= 1'b1;
            slice_active_q <= 1'b0;
          end else begin
            max_valid_q <= accumulated_max[40];
            max_value_q <= $signed(accumulated_max[39:32]);
            max_index_q <= accumulated_max[31:0];
          end
        end

        if ((error_q || response_error) &&
            read_rsp_q + {5'd0, response_fire} ==
            read_issue_q + {5'd0, request_fire}) begin
          state_q <= ST_DONE;
        end else if (!error_q && response_fire &&
                     l1_rsp_status_i == 0 &&
                     read_rsp_q + 1'b1 == total_beats_q) begin
          if (slice_role_q == SLICE_REDUCE0_PARTIAL) begin
            slice_total_count_q <= slice_total_count_q +
                                   {23'd0, length_q};
            slice_active_q <= 1'b1;
            state_q <= ST_DONE;
          end else begin
            slice_active_q <= 1'b0;
            state_q <= ST_WRITE;
          end
        end
      end else if (state_q == ST_WRITE) begin
        if (request_fire)
          write_issued_q <= 1'b1;
        if (response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0, dst_base_q};
          end else begin
            status_q <= NPU_STATUS_SUCCESS;
            progress_q <= 64'd1;
          end
          state_q <= ST_DONE;
        end
      end else if (state_q == ST_DONE && done_ready_i) begin
        state_q <= ST_IDLE;
      end
    end
  end

endmodule
