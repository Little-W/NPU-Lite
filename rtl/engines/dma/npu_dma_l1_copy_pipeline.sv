module npu_dma_l1_copy_pipeline (
  input  logic clk_i,
  input  logic reset_n,
  input  logic start_i,
  input  npu_engine_pkg::npu_dma_l1_copy_cmd_t cmd_i,
  output logic done_o,
  output logic [7:0] status_o,
  output logic [47:0] fault_addr_o,
  output logic [63:0] progress_o,

  output npu_engine_pkg::npu_dma_l1_read_req_t read_req_o,
  input  logic read_req_ready_i,
  input  npu_engine_pkg::npu_dma_l1_read_rsp_t read_rsp_i,
  output logic read_rsp_ready_o,

  output npu_engine_pkg::npu_dma_l1_write_req_t write_req_o,
  input  logic write_req_ready_i,
  input  npu_engine_pkg::npu_dma_l1_write_rsp_t write_rsp_i,
  output logic write_rsp_ready_o
);
  import npu_engine_pkg::*;

  typedef enum logic [1:0] {IDLE, RUN, DRAIN} state_t;
  state_t state_q;
  logic [20:0] src_base_q, dst_base_q;
  logic [17:0] total_beats_q, reads_issued_q, writes_issued_q;
  logic [1:0] reads_outstanding_q;
  logic [2:0] writes_outstanding_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;

  wire read_rsp_fire = read_rsp_i.valid && read_rsp_ready_o;
  wire write_rsp_fire = write_rsp_i.valid && write_rsp_ready_o;
  wire write_req_fire = write_req_o.valid && write_req_ready_i;
  wire read_req_fire = read_req_o.valid && read_req_ready_i;
  wire write_room = writes_outstanding_q < 3'd2 || write_rsp_fire;
  wire read_error = read_rsp_fire && read_rsp_i.status != 3'd0;
  wire write_error = write_rsp_fire && write_rsp_i.status != 3'd0;
  wire fifo_clear = start_i || read_error || write_error;
  wire fifo_push = read_rsp_fire && read_rsp_i.status == 3'd0 &&
                   status_q == NPU_STATUS_SUCCESS && !write_error;
  wire fifo_s_ready, fifo_m_valid, fifo_empty_after;
  wire [63:0] fifo_m_data;
  wire fifo_pop = fifo_m_valid && write_req_ready_i && write_req_o.valid;

  npu_sync_fifo #(
    .WIDTH(64),
    .DEPTH(2),
    .CIRCULAR_DEPTH2(1'b1)
  ) u_copy_payload_fifo (
    .clk_i,
    .reset_n,
    .clear_i(fifo_clear),
    .s_valid_i(fifo_push),
    .s_ready_o(fifo_s_ready),
    .s_data_i(read_rsp_i.data),
    .m_valid_o(fifo_m_valid),
    .m_ready_i(fifo_pop),
    .m_data_o(fifo_m_data),
    .empty_after_o(fifo_empty_after)
  );

  assign status_o = status_q;
  assign fault_addr_o = fault_addr_q;
  assign progress_o = {43'd0,
    (writes_issued_q - 18'(writes_outstanding_q)), 3'b000};
  assign done_o = state_q == DRAIN && reads_outstanding_q == 0 &&
                  writes_outstanding_q == 0 && fifo_empty_after;

  always_comb begin
    read_req_o.valid = state_q == RUN && status_q == NPU_STATUS_SUCCESS &&
      reads_issued_q < total_beats_q &&
      (reads_outstanding_q < 2'd2 || read_rsp_fire) &&
      (fifo_s_ready || fifo_pop);
    read_req_o.addr = src_base_q + (21'(reads_issued_q) << 3);
    read_rsp_ready_o = fifo_s_ready ||
      (read_rsp_i.valid && read_rsp_i.status != 3'd0) ||
      status_q != NPU_STATUS_SUCCESS;

    write_req_o.valid = state_q == RUN && status_q == NPU_STATUS_SUCCESS &&
      fifo_m_valid && writes_issued_q < total_beats_q && write_room;
    write_req_o.addr = dst_base_q + (21'(writes_issued_q) << 3);
    write_req_o.data = fifo_m_data;
    write_req_o.strb = 8'hff;
    write_rsp_ready_o = state_q != IDLE;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= IDLE;
      src_base_q <= '0;
      dst_base_q <= '0;
      total_beats_q <= '0;
      reads_issued_q <= '0;
      writes_issued_q <= '0;
      reads_outstanding_q <= '0;
      writes_outstanding_q <= '0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= '0;
    end else begin
      if (start_i && state_q == IDLE) begin
        src_base_q <= cmd_i.src_base;
        dst_base_q <= cmd_i.dst_base;
        total_beats_q <= cmd_i.beat_count;
        reads_issued_q <= '0;
        writes_issued_q <= '0;
        reads_outstanding_q <= '0;
        writes_outstanding_q <= '0;
        status_q <= NPU_STATUS_SUCCESS;
        fault_addr_q <= '0;
        state_q <= RUN;
      end else if (state_q == RUN || state_q == DRAIN) begin
        if (read_req_fire) reads_issued_q <= reads_issued_q + 18'd1;
        if (write_req_fire) writes_issued_q <= writes_issued_q + 18'd1;

        case ({read_req_fire, read_rsp_fire})
          2'b10: reads_outstanding_q <= reads_outstanding_q + 2'd1;
          2'b01: reads_outstanding_q <= reads_outstanding_q - 2'd1;
          default: begin end
        endcase
        case ({write_req_fire, write_rsp_fire})
          2'b10: writes_outstanding_q <= writes_outstanding_q + 3'd1;
          2'b01: writes_outstanding_q <= writes_outstanding_q - 3'd1;
          default: begin end
        endcase

        if (read_error) begin
          status_q <= memory_status_to_task(read_rsp_i.status);
          fault_addr_q <= {27'd0, src_base_q} +
            {27'd0, (reads_issued_q - 18'(reads_outstanding_q)), 3'b000};
          state_q <= DRAIN;
        end
        if (write_error) begin
          status_q <= memory_status_to_task(write_rsp_i.status);
          fault_addr_q <= {27'd0, dst_base_q} +
            {27'd0, (writes_issued_q - 18'(writes_outstanding_q)), 3'b000};
          state_q <= DRAIN;
        end

        if (state_q == RUN && status_q == NPU_STATUS_SUCCESS &&
            reads_issued_q == total_beats_q &&
            writes_issued_q == total_beats_q &&
            reads_outstanding_q == 0 && writes_outstanding_q == 0 &&
            fifo_empty_after)
          state_q <= DRAIN;
        if (done_o) state_q <= IDLE;
      end
    end
  end
endmodule
