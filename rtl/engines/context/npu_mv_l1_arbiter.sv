module npu_mv_l1_arbiter #(
  parameter int unsigned TAG_DEPTH = 8,
  localparam int unsigned TAG_PTR_W =
    (TAG_DEPTH <= 1) ? 1 : $clog2(TAG_DEPTH),
  localparam int unsigned TAG_COUNT_W =
    (TAG_DEPTH <= 1) ? 1 : $clog2(TAG_DEPTH + 1)
) (
  input  logic                    clk_i,
  input  logic                    reset_n,
  input  logic                    protocol_error_clear_i,

  input  logic                    matrix_req_valid_i,
  output logic                    matrix_req_ready_o,
  input  logic                    matrix_req_write_i,
  input  logic [19:0]             matrix_req_addr_i,
  input  logic [63:0]             matrix_req_wdata_i,
  input  logic [7:0]              matrix_req_wstrb_i,
  output logic                    matrix_rsp_valid_o,
  input  logic                    matrix_rsp_ready_i,
  output logic [63:0]             matrix_rsp_rdata_o,
  output logic [2:0]              matrix_rsp_status_o,

  input  logic                    vector_req_valid_i,
  output logic                    vector_req_ready_o,
  input  logic                    vector_req_write_i,
  input  logic [19:0]             vector_req_addr_i,
  input  logic [63:0]             vector_req_wdata_i,
  input  logic [7:0]              vector_req_wstrb_i,
  output logic                    vector_rsp_valid_o,
  input  logic                    vector_rsp_ready_i,
  output logic [63:0]             vector_rsp_rdata_o,
  output logic [2:0]              vector_rsp_status_o,

  output logic                    l1_req_valid_o,
  input  logic                    l1_req_ready_i,
  output logic                    l1_req_write_o,
  output logic [19:0]             l1_req_addr_o,
  output logic [63:0]             l1_req_wdata_o,
  output logic [7:0]              l1_req_wstrb_o,
  input  logic                    l1_rsp_valid_i,
  output logic                    l1_rsp_ready_o,
  input  logic [63:0]             l1_rsp_rdata_i,
  input  logic [2:0]              l1_rsp_status_i,

  output logic [TAG_COUNT_W-1:0]  outstanding_o,
  output logic                    protocol_error_o
);

  localparam logic OWNER_MATRIX = 1'b0;
  localparam logic OWNER_VECTOR = 1'b1;

  logic tag_owner_q [0:TAG_DEPTH-1];
  logic [TAG_PTR_W-1:0] tag_head_q;
  logic [TAG_PTR_W-1:0] tag_tail_q;
  logic [TAG_COUNT_W-1:0] tag_count_q;
  logic next_owner_q;

  logic grant_valid;
  logic grant_owner;
  logic tag_available;
  logic request_push;
  logic response_pop;
  logic response_owner;
  logic response_tag_valid;

  function automatic logic [TAG_PTR_W-1:0] next_tag_ptr(
    input logic [TAG_PTR_W-1:0] current
  );
    if (current == TAG_PTR_W'(TAG_DEPTH - 1))
      return '0;
    return current + 1'b1;
  endfunction

  /*
   * A response removes its source tag only when the selected internal
   * consumer accepts it.  A full FIFO can accept a new request in the same
   * cycle in which the oldest response is consumed.
   */
  assign response_tag_valid = tag_count_q != 0;
  assign response_owner =
    response_tag_valid ? tag_owner_q[tag_head_q] : OWNER_MATRIX;

  assign matrix_rsp_valid_o =
    l1_rsp_valid_i && response_tag_valid &&
    response_owner == OWNER_MATRIX;
  assign vector_rsp_valid_o =
    l1_rsp_valid_i && response_tag_valid &&
    response_owner == OWNER_VECTOR;

  assign matrix_rsp_rdata_o = l1_rsp_rdata_i;
  assign matrix_rsp_status_o = l1_rsp_status_i;
  assign vector_rsp_rdata_o = l1_rsp_rdata_i;
  assign vector_rsp_status_o = l1_rsp_status_i;

  /*
   * An unsolicited L1 response is drained and reported as a sticky protocol
   * error.  Draining it prevents a faulty producer from permanently holding
   * the shared response channel.
   */
  always_comb begin
    if (!response_tag_valid)
      l1_rsp_ready_o = 1'b1;
    else if (response_owner == OWNER_MATRIX)
      l1_rsp_ready_o = matrix_rsp_ready_i;
    else
      l1_rsp_ready_o = vector_rsp_ready_i;
  end

  assign response_pop =
    l1_rsp_valid_i && l1_rsp_ready_o && response_tag_valid;
  assign tag_available =
    tag_count_q < TAG_COUNT_W'(TAG_DEPTH) || response_pop;

  /*
   * next_owner_q is the winner when both requesters are valid.  A successful
   * Matrix request gives Vector first choice next time and vice versa.
   */
  always_comb begin
    grant_valid = 1'b0;
    grant_owner = next_owner_q;
    if (tag_available) begin
      if (matrix_req_valid_i && vector_req_valid_i) begin
        grant_valid = 1'b1;
        grant_owner = next_owner_q;
      end else if (matrix_req_valid_i) begin
        grant_valid = 1'b1;
        grant_owner = OWNER_MATRIX;
      end else if (vector_req_valid_i) begin
        grant_valid = 1'b1;
        grant_owner = OWNER_VECTOR;
      end
    end
  end

  always_comb begin
    l1_req_valid_o = grant_valid;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    matrix_req_ready_o = 1'b0;
    vector_req_ready_o = 1'b0;

    if (grant_valid && grant_owner == OWNER_MATRIX) begin
      l1_req_write_o = matrix_req_write_i;
      l1_req_addr_o = matrix_req_addr_i;
      l1_req_wdata_o = matrix_req_wdata_i;
      l1_req_wstrb_o = matrix_req_wstrb_i;
      matrix_req_ready_o = l1_req_ready_i;
    end else if (grant_valid) begin
      l1_req_write_o = vector_req_write_i;
      l1_req_addr_o = vector_req_addr_i;
      l1_req_wdata_o = vector_req_wdata_i;
      l1_req_wstrb_o = vector_req_wstrb_i;
      vector_req_ready_o = l1_req_ready_i;
    end
  end

  assign request_push = l1_req_valid_o && l1_req_ready_i;
  assign outstanding_o = tag_count_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      tag_head_q <= '0;
      tag_tail_q <= '0;
      tag_count_q <= '0;
      next_owner_q <= OWNER_MATRIX;
      protocol_error_o <= 1'b0;
    end else begin
      if (request_push) begin
        tag_owner_q[tag_tail_q] <= grant_owner;
        tag_tail_q <= next_tag_ptr(tag_tail_q);
        next_owner_q <= ~grant_owner;
      end

      if (response_pop)
        tag_head_q <= next_tag_ptr(tag_head_q);

      case ({request_push, response_pop})
        2'b10: tag_count_q <= tag_count_q + 1'b1;
        2'b01: tag_count_q <= tag_count_q - 1'b1;
        default: begin end
      endcase

      if (protocol_error_clear_i)
        protocol_error_o <= 1'b0;
      if (l1_rsp_valid_i && !response_tag_valid)
        protocol_error_o <= 1'b1;
    end
  end

  initial begin
    if (TAG_DEPTH < 2)
      $error("TAG_DEPTH must be at least two");
  end

endmodule
