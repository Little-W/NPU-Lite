module npu_matrix_context_l1_router #(
  parameter int unsigned OWNER_DEPTH = 8,
  localparam int unsigned OWNER_PTR_W =
    (OWNER_DEPTH <= 1) ? 1 : $clog2(OWNER_DEPTH),
  localparam int unsigned OWNER_COUNT_W =
    (OWNER_DEPTH <= 1) ? 1 : $clog2(OWNER_DEPTH + 1)
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          protocol_error_clear_i,

  input  logic          context0_req_valid_i,
  output logic          context0_req_ready_o,
  input  logic          context0_req_write_i,
  input  logic [19:0]   context0_req_addr_i,
  input  logic [63:0]   context0_req_wdata_i,
  input  logic [7:0]    context0_req_wstrb_i,
  output logic          context0_rsp_valid_o,
  input  logic          context0_rsp_ready_i,
  output logic [63:0]   context0_rsp_rdata_o,
  output logic [2:0]    context0_rsp_status_o,

  input  logic          context1_req_valid_i,
  output logic          context1_req_ready_o,
  input  logic          context1_req_write_i,
  input  logic [19:0]   context1_req_addr_i,
  input  logic [63:0]   context1_req_wdata_i,
  input  logic [7:0]    context1_req_wstrb_i,
  output logic          context1_rsp_valid_o,
  input  logic          context1_rsp_ready_i,
  output logic [63:0]   context1_rsp_rdata_o,
  output logic [2:0]    context1_rsp_status_o,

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

  output logic [OWNER_COUNT_W-1:0] outstanding_o,
  output logic          protocol_error_o
);

  localparam logic CONTEXT0 = 1'b0;
  localparam logic CONTEXT1 = 1'b1;

  logic owner_q [0:OWNER_DEPTH-1];
  logic [OWNER_PTR_W-1:0] owner_head_q;
  logic [OWNER_PTR_W-1:0] owner_tail_q;
  logic [OWNER_COUNT_W-1:0] owner_count_q;
  logic next_owner_q;
  logic grant_valid;
  logic grant_owner;
  logic owner_available;
  logic request_push;
  logic response_pop;
  logic response_owner;
  logic response_owner_valid;
  logic grant_hold_valid_q;
  logic grant_hold_owner_q;

  function automatic logic [OWNER_PTR_W-1:0] next_ptr(
    input logic [OWNER_PTR_W-1:0] current
  );
    if (current == OWNER_PTR_W'(OWNER_DEPTH - 1))
      return '0;
    return current + 1'b1;
  endfunction

  assign response_owner_valid = owner_count_q != 0;
  assign response_owner =
    response_owner_valid ? owner_q[owner_head_q] : CONTEXT0;
  assign response_pop =
    l1_rsp_valid_i && l1_rsp_ready_o && response_owner_valid;
  assign owner_available =
    owner_count_q < OWNER_COUNT_W'(OWNER_DEPTH) || response_pop;

  always_comb begin
    grant_valid = 1'b0;
    grant_owner = next_owner_q;
    if (grant_hold_valid_q) begin
      grant_valid = 1'b1;
      grant_owner = grant_hold_owner_q;
    end else if (owner_available) begin
      if (context0_req_valid_i && context1_req_valid_i) begin
        grant_valid = 1'b1;
        grant_owner = next_owner_q;
      end else if (context0_req_valid_i) begin
        grant_valid = 1'b1;
        grant_owner = CONTEXT0;
      end else if (context1_req_valid_i) begin
        grant_valid = 1'b1;
        grant_owner = CONTEXT1;
      end
    end
  end

  always_comb begin
    l1_req_valid_o = grant_valid;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    context0_req_ready_o = 1'b0;
    context1_req_ready_o = 1'b0;

    if (grant_valid && grant_owner == CONTEXT0) begin
      l1_req_write_o = context0_req_write_i;
      l1_req_addr_o = context0_req_addr_i;
      l1_req_wdata_o = context0_req_wdata_i;
      l1_req_wstrb_o = context0_req_wstrb_i;
      context0_req_ready_o = l1_req_ready_i;
    end else if (grant_valid) begin
      l1_req_write_o = context1_req_write_i;
      l1_req_addr_o = context1_req_addr_i;
      l1_req_wdata_o = context1_req_wdata_i;
      l1_req_wstrb_o = context1_req_wstrb_i;
      context1_req_ready_o = l1_req_ready_i;
    end
  end

  assign request_push = l1_req_valid_o && l1_req_ready_i;
  assign context0_rsp_valid_o =
    l1_rsp_valid_i && response_owner_valid &&
    response_owner == CONTEXT0;
  assign context1_rsp_valid_o =
    l1_rsp_valid_i && response_owner_valid &&
    response_owner == CONTEXT1;
  assign context0_rsp_rdata_o = l1_rsp_rdata_i;
  assign context1_rsp_rdata_o = l1_rsp_rdata_i;
  assign context0_rsp_status_o = l1_rsp_status_i;
  assign context1_rsp_status_o = l1_rsp_status_i;

  always_comb begin
    if (!response_owner_valid)
      l1_rsp_ready_o = 1'b1;
    else if (response_owner == CONTEXT0)
      l1_rsp_ready_o = context0_rsp_ready_i;
    else
      l1_rsp_ready_o = context1_rsp_ready_i;
  end

  assign outstanding_o = owner_count_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      owner_head_q <= '0;
      owner_tail_q <= '0;
      owner_count_q <= '0;
      next_owner_q <= CONTEXT0;
      grant_hold_valid_q <= 1'b0;
      grant_hold_owner_q <= CONTEXT0;
      protocol_error_o <= 1'b0;
    end else begin
      if (request_push) begin
        grant_hold_valid_q <= 1'b0;
      end else if (grant_valid && !l1_req_ready_i) begin
        grant_hold_valid_q <= 1'b1;
        grant_hold_owner_q <= grant_owner;
      end

      if (request_push) begin
        owner_q[owner_tail_q] <= grant_owner;
        owner_tail_q <= next_ptr(owner_tail_q);
        next_owner_q <= ~grant_owner;
      end
      if (response_pop)
        owner_head_q <= next_ptr(owner_head_q);

      case ({request_push, response_pop})
        2'b10: owner_count_q <= owner_count_q + 1'b1;
        2'b01: owner_count_q <= owner_count_q - 1'b1;
        default: begin end
      endcase

      if (protocol_error_clear_i)
        protocol_error_o <= 1'b0;
      if (l1_rsp_valid_i && !response_owner_valid)
        protocol_error_o <= 1'b1;
    end
  end

  initial begin
    if (OWNER_DEPTH < 2)
      $error("OWNER_DEPTH must be at least two");
  end

endmodule
