module npu_matrix_context_pe_router #(
  parameter int unsigned OWNER_DEPTH = 8,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64,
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
  input  logic [10:0]   context0_req_tag_i,
  input  logic          context0_req_elementwise_i,
  input  logic [1:0]    context0_req_dtype_a_i,
  input  logic [1:0]    context0_req_dtype_b_i,
  input  logic [GROUP_COUNT-1:0]
                       context0_req_group_enable_i,
  input  logic [GROUP_OPERAND_W-1:0] context0_req_operand_a_i,
  input  logic [GROUP_OPERAND_W-1:0] context0_req_operand_b_i,
  output logic          context0_rsp_valid_o,
  output logic [10:0]   context0_rsp_tag_o,
  output logic          context0_rsp_elementwise_o,
  output logic [1:0]    context0_rsp_dtype_a_o,
  output logic [1:0]    context0_rsp_dtype_b_o,
  output logic [GROUP_COUNT-1:0]
                       context0_rsp_group_enable_o,
  output logic          context0_rsp_pair_valid_o,
  output logic          context0_rsp_error_o,
  output logic [GROUP_OPERAND_W-1:0]
                       context0_rsp_dot_contributions_o,
  output logic [4:0]    context0_rsp_element_count_o,
  output logic [511:0]  context0_rsp_elements_o,

  input  logic          context1_req_valid_i,
  output logic          context1_req_ready_o,
  input  logic [10:0]   context1_req_tag_i,
  input  logic          context1_req_elementwise_i,
  input  logic [1:0]    context1_req_dtype_a_i,
  input  logic [1:0]    context1_req_dtype_b_i,
  input  logic [GROUP_COUNT-1:0]
                       context1_req_group_enable_i,
  input  logic [GROUP_OPERAND_W-1:0] context1_req_operand_a_i,
  input  logic [GROUP_OPERAND_W-1:0] context1_req_operand_b_i,
  output logic          context1_rsp_valid_o,
  output logic [10:0]   context1_rsp_tag_o,
  output logic          context1_rsp_elementwise_o,
  output logic [1:0]    context1_rsp_dtype_a_o,
  output logic [1:0]    context1_rsp_dtype_b_o,
  output logic [GROUP_COUNT-1:0]
                       context1_rsp_group_enable_o,
  output logic          context1_rsp_pair_valid_o,
  output logic          context1_rsp_error_o,
  output logic [GROUP_OPERAND_W-1:0]
                       context1_rsp_dot_contributions_o,
  output logic [4:0]    context1_rsp_element_count_o,
  output logic [511:0]  context1_rsp_elements_o,

  output logic          pe_req_valid_o,
  input  logic          pe_req_ready_i,
  output logic [10:0]   pe_req_tag_o,
  output logic          pe_req_elementwise_o,
  output logic [1:0]    pe_req_dtype_a_o,
  output logic [1:0]    pe_req_dtype_b_o,
  output logic [GROUP_COUNT-1:0] pe_req_group_enable_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_a_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_b_o,
  input  logic          pe_rsp_valid_i,
  input  logic [10:0]   pe_rsp_tag_i,
  input  logic          pe_rsp_elementwise_i,
  input  logic [1:0]    pe_rsp_dtype_a_i,
  input  logic [1:0]    pe_rsp_dtype_b_i,
  input  logic [GROUP_COUNT-1:0] pe_rsp_group_enable_i,
  input  logic          pe_rsp_pair_valid_i,
  input  logic          pe_rsp_error_i,
  input  logic [GROUP_OPERAND_W-1:0]
                       pe_rsp_dot_contributions_i,
  input  logic [4:0]    pe_rsp_element_count_i,
  input  logic [511:0]  pe_rsp_elements_i,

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
  assign response_pop = pe_rsp_valid_i && response_owner_valid;
  assign owner_available =
    owner_count_q < OWNER_COUNT_W'(OWNER_DEPTH) || response_pop;

  always_comb begin
    grant_valid = 1'b0;
    grant_owner = next_owner_q;
    if (owner_available) begin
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
    pe_req_valid_o = grant_valid;
    pe_req_tag_o = 11'd0;
    pe_req_elementwise_o = 1'b0;
    pe_req_dtype_a_o = 2'd0;
    pe_req_dtype_b_o = 2'd0;
    pe_req_group_enable_o = '0;
    pe_req_operand_a_o = '0;
    pe_req_operand_b_o = '0;
    context0_req_ready_o = 1'b0;
    context1_req_ready_o = 1'b0;

    if (grant_valid && grant_owner == CONTEXT0) begin
      pe_req_tag_o = context0_req_tag_i;
      pe_req_elementwise_o = context0_req_elementwise_i;
      pe_req_dtype_a_o = context0_req_dtype_a_i;
      pe_req_dtype_b_o = context0_req_dtype_b_i;
      pe_req_group_enable_o = context0_req_group_enable_i;
      pe_req_operand_a_o = context0_req_operand_a_i;
      pe_req_operand_b_o = context0_req_operand_b_i;
      context0_req_ready_o = pe_req_ready_i;
    end else if (grant_valid) begin
      pe_req_tag_o = context1_req_tag_i;
      pe_req_elementwise_o = context1_req_elementwise_i;
      pe_req_dtype_a_o = context1_req_dtype_a_i;
      pe_req_dtype_b_o = context1_req_dtype_b_i;
      pe_req_group_enable_o = context1_req_group_enable_i;
      pe_req_operand_a_o = context1_req_operand_a_i;
      pe_req_operand_b_o = context1_req_operand_b_i;
      context1_req_ready_o = pe_req_ready_i;
    end
  end

  assign request_push = pe_req_valid_o && pe_req_ready_i;
  assign context0_rsp_valid_o =
    pe_rsp_valid_i && response_owner_valid &&
    response_owner == CONTEXT0;
  assign context1_rsp_valid_o =
    pe_rsp_valid_i && response_owner_valid &&
    response_owner == CONTEXT1;

  assign context0_rsp_tag_o = pe_rsp_tag_i;
  assign context1_rsp_tag_o = pe_rsp_tag_i;
  assign context0_rsp_elementwise_o = pe_rsp_elementwise_i;
  assign context1_rsp_elementwise_o = pe_rsp_elementwise_i;
  assign context0_rsp_dtype_a_o = pe_rsp_dtype_a_i;
  assign context1_rsp_dtype_a_o = pe_rsp_dtype_a_i;
  assign context0_rsp_dtype_b_o = pe_rsp_dtype_b_i;
  assign context1_rsp_dtype_b_o = pe_rsp_dtype_b_i;
  assign context0_rsp_group_enable_o = pe_rsp_group_enable_i;
  assign context1_rsp_group_enable_o = pe_rsp_group_enable_i;
  assign context0_rsp_pair_valid_o = pe_rsp_pair_valid_i;
  assign context1_rsp_pair_valid_o = pe_rsp_pair_valid_i;
  assign context0_rsp_error_o = pe_rsp_error_i;
  assign context1_rsp_error_o = pe_rsp_error_i;
  assign context0_rsp_dot_contributions_o =
    pe_rsp_dot_contributions_i;
  assign context1_rsp_dot_contributions_o =
    pe_rsp_dot_contributions_i;
  assign context0_rsp_element_count_o = pe_rsp_element_count_i;
  assign context1_rsp_element_count_o = pe_rsp_element_count_i;
  assign context0_rsp_elements_o = pe_rsp_elements_i;
  assign context1_rsp_elements_o = pe_rsp_elements_i;
  assign outstanding_o = owner_count_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      owner_head_q <= '0;
      owner_tail_q <= '0;
      owner_count_q <= '0;
      next_owner_q <= CONTEXT0;
      protocol_error_o <= 1'b0;
    end else begin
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
      if (pe_rsp_valid_i && !response_owner_valid)
        protocol_error_o <= 1'b1;
    end
  end

  initial begin
    if (OWNER_DEPTH < 2)
      $error("OWNER_DEPTH must be at least two");
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $error("Matrix PE router supports 4 to 16 groups");
  end

endmodule
