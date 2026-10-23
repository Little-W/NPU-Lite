/*
 * Cached INT8 activation lookup stream.
 *
 * The first tile for a parameter record is evaluated by the compatible
 * Complex controller and fills its 256-entry table.  Later tiles use this
 * beat path: one L1 read response indexes all eight table lanes, the packed
 * result enters an output FIFO, and reads/writes remain independently in
 * flight.  Only task-level IDLE/RUN/DONE phases are state controlled.
 */
module npu_complex_int8_lut_stream (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [20:0]   src_base_i,
  input  logic [20:0]   dst_base_i,
  input  logic [8:0]    length_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          write_intent_o,
  output logic [20:0]   write_intent_addr_o,

  output logic          lut_read_valid_o,
  output logic [7:0]    lut_index0_o,
  output logic [7:0]    lut_index1_o,
  output logic [7:0]    lut_index2_o,
  output logic [7:0]    lut_index3_o,
  output logic [7:0]    lut_index4_o,
  output logic [7:0]    lut_index5_o,
  output logic [7:0]    lut_index6_o,
  output logic [7:0]    lut_index7_o,
  input  logic [7:0]    lut_value0_i,
  input  logic [7:0]    lut_value1_i,
  input  logic [7:0]    lut_value2_i,
  input  logic [7:0]    lut_value3_i,
  input  logic [7:0]    lut_value4_i,
  input  logic [7:0]    lut_value5_i,
  input  logic [7:0]    lut_value6_i,
  input  logic [7:0]    lut_value7_i,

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

  typedef enum logic [1:0] {ST_IDLE, ST_RUN, ST_DONE} state_t;
  state_t state_q;

  logic [20:0] src_base_q, dst_base_q;
  // A 9-bit element count can require 64 beats.  Beat addresses need six
  // bits, while the issued/retired counts need seven bits to represent the
  // terminal value 64 without wrapping to zero.
  logic [6:0] total_beats_q;
  logic [6:0] read_issue_q, read_rsp_q;
  logic [6:0] write_issue_q, write_rsp_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic error_q;
  logic prefer_write_q;

  logic tag_s_valid, tag_s_ready, tag_m_valid, tag_m_ready;
  logic [6:0] tag_s_data, tag_m_data;
  logic unused_tag_empty_after;
  wire tag_is_write = tag_m_data[6];
  wire [5:0] tag_index = tag_m_data[5:0];

  logic out_s_valid, out_s_ready, out_m_valid, out_m_ready;
  logic [69:0] out_s_data, out_m_data;
  logic unused_out_empty_after;
  logic lookup_valid_q;
  logic [5:0] lookup_index_q;
  wire lookup_ready = !lookup_valid_q || out_s_ready;
  wire [5:0] out_index = out_m_data[69:64];
  wire [63:0] out_data = out_m_data[63:0];

  wire task_start = task_valid_i && task_ready_o;
  wire read_candidate = state_q == ST_RUN && !error_q &&
      read_issue_q < total_beats_q;
  wire write_candidate = state_q == ST_RUN && !error_q && out_m_valid;
  wire choose_write = write_candidate &&
      (prefer_write_q || !read_candidate);
  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  wire response_fire = l1_rsp_valid_i && l1_rsp_ready_o && tag_m_valid;

  assign lut_index0_o = l1_rsp_rdata_i[7:0] ^ 8'h80;
  assign lut_index1_o = l1_rsp_rdata_i[15:8] ^ 8'h80;
  assign lut_index2_o = l1_rsp_rdata_i[23:16] ^ 8'h80;
  assign lut_index3_o = l1_rsp_rdata_i[31:24] ^ 8'h80;
  assign lut_index4_o = l1_rsp_rdata_i[39:32] ^ 8'h80;
  assign lut_index5_o = l1_rsp_rdata_i[47:40] ^ 8'h80;
  assign lut_index6_o = l1_rsp_rdata_i[55:48] ^ 8'h80;
  assign lut_index7_o = l1_rsp_rdata_i[63:56] ^ 8'h80;

  // Once the first fault is observed, keep draining already issued tags but
  // discard later successful read returns.  This prevents an output FIFO
  // that will no longer be written back from blocking error completion.
  assign lut_read_valid_o = response_fire && !tag_is_write &&
      !error_q && l1_rsp_status_i == 0;
  assign out_s_valid = lookup_valid_q && !error_q;
  assign out_s_data = {
    lookup_index_q,
    lut_value7_i, lut_value6_i, lut_value5_i, lut_value4_i,
    lut_value3_i, lut_value2_i, lut_value1_i, lut_value0_i
  };

  // 明确同步BRAM，避免LUTRAM到同slice读寄存器的过短保持路径；读延迟不变。
  npu_sync_fifo #(.WIDTH(7), .DEPTH(16), .BLOCK_RAM(1'b1), .CUT_READY(1'b1)) u_tag_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(tag_s_valid), .s_ready_o(tag_s_ready), .s_data_i(tag_s_data),
    .m_valid_o(tag_m_valid), .m_ready_i(tag_m_ready), .m_data_o(tag_m_data),
    .empty_after_o(unused_tag_empty_after)
  );

  // 小深度响应队列使用寄存器存储，避免 LUTRAM 数据口的短保持路径。
  npu_sync_fifo #(.WIDTH(70), .DEPTH(8), .CUT_READY(1'b1),
                  .REGISTER_STORAGE(1'b1)) u_output_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(task_start),
    .s_valid_i(out_s_valid), .s_ready_o(out_s_ready), .s_data_i(out_s_data),
    .m_valid_o(out_m_valid), .m_ready_i(out_m_ready), .m_data_o(out_m_data),
    .empty_after_o(unused_out_empty_after)
  );

  always_comb begin
    l1_req_valid_o = state_q == ST_RUN && !error_q &&
        (read_candidate || write_candidate) && tag_s_ready;
    l1_req_write_o = choose_write;
    l1_req_addr_o = choose_write
        ? dst_base_q + {11'd0, out_index, 3'b000}
        : src_base_q + {11'd0, read_issue_q[5:0], 3'b000};
    l1_req_wdata_o = choose_write ? out_data : 64'd0;
    l1_req_wstrb_o = choose_write ? 8'hff : 8'd0;
    tag_s_valid = request_fire;
    tag_s_data = {
      choose_write,
      choose_write ? out_index : read_issue_q[5:0]
    };
    out_m_ready = request_fire && choose_write;

    // An unsuccessful read does not require output-FIFO space.  Successful
    // data is retired only when its transformed beat can be retained.
    l1_rsp_ready_o = state_q == ST_RUN && tag_m_valid &&
        (error_q || tag_is_write || l1_rsp_status_i != 0 || lookup_ready);
    tag_m_ready = response_fire;
  end

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = {54'd0, write_rsp_q, 3'b000};
  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      lookup_valid_q <= 1'b0;
      lookup_index_q <= '0;
      state_q <= ST_IDLE;
      src_base_q <= 20'd0;
      dst_base_q <= 20'd0;
      total_beats_q <= 7'd0;
      read_issue_q <= 7'd0;
      read_rsp_q <= 7'd0;
      write_issue_q <= 7'd0;
      write_rsp_q <= 7'd0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      error_q <= 1'b0;
      prefer_write_q <= 1'b0;
    end else begin
      if (task_start || error_q) lookup_valid_q <= 1'b0;
      else if (lookup_ready) lookup_valid_q <= lut_read_valid_o;
      if (lut_read_valid_o) lookup_index_q <= tag_index;
      if (task_start) begin
        src_base_q <= src_base_i;
        dst_base_q <= dst_base_i;
        total_beats_q <= {1'b0, length_i[8:3]} +
                         {6'd0, |length_i[2:0]};
        read_issue_q <= 7'd0;
        read_rsp_q <= 7'd0;
        write_issue_q <= 7'd0;
        write_rsp_q <= 7'd0;
        status_q <= desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 48'd0;
        error_q <= !desc_valid_i;
        prefer_write_q <= 1'b0;
        state_q <= desc_valid_i ? ST_RUN : ST_DONE;
      end else if (state_q == ST_RUN) begin
        if (request_fire) begin
          prefer_write_q <= !choose_write;
          if (choose_write)
            write_issue_q <= write_issue_q + 1'b1;
          else
            read_issue_q <= read_issue_q + 1'b1;
        end
        if (response_fire) begin
          if (l1_rsp_status_i != 0) begin
            status_q <= memory_status_to_task(l1_rsp_status_i);
            fault_addr_q <= {28'd0,
              (tag_is_write ? dst_base_q : src_base_q) +
              {11'd0, tag_index, 3'b000}};
            error_q <= 1'b1;
          end
          if (tag_is_write)
            write_rsp_q <= write_rsp_q + 1'b1;
          else
            read_rsp_q <= read_rsp_q + 1'b1;
        end
        if (error_q && !tag_m_valid && !lookup_valid_q) begin
          state_q <= ST_DONE;
        end else if (!error_q && read_issue_q == total_beats_q &&
                     read_rsp_q == total_beats_q &&
                     write_issue_q == total_beats_q &&
                     write_rsp_q == total_beats_q &&
                     !tag_m_valid && !out_m_valid && !lookup_valid_q) begin
          status_q <= NPU_STATUS_SUCCESS;
          state_q <= ST_DONE;
        end
      end else if (state_q == ST_DONE && done_ready_i) begin
        state_q <= ST_IDLE;
      end
    end
  end

endmodule
