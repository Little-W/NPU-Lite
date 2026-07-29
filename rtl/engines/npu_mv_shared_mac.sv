module npu_mv_shared_mac #(
  parameter int unsigned ISSUE_INTERVAL = 1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64,
  localparam int unsigned ISSUE_INTERVAL_W =
    (ISSUE_INTERVAL <= 1) ? 1 : $clog2(ISSUE_INTERVAL)
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          matrix_req_valid_i,
  output logic          matrix_req_ready_o,
  input  logic [10:0]   matrix_req_tag_i,
  input  logic          matrix_req_elementwise_i,
  input  logic [1:0]    matrix_req_dtype_a_i,
  input  logic [1:0]    matrix_req_dtype_b_i,
  input  logic [GROUP_COUNT-1:0]
                       matrix_req_group_enable_i,
  input  logic [GROUP_OPERAND_W-1:0]
                       matrix_req_operand_a_i,
  input  logic [GROUP_OPERAND_W-1:0]
                       matrix_req_operand_b_i,

  output logic          matrix_rsp_valid_o,
  output logic [10:0]   matrix_rsp_tag_o,
  output logic          matrix_rsp_elementwise_o,
  output logic [1:0]    matrix_rsp_dtype_a_o,
  output logic [1:0]    matrix_rsp_dtype_b_o,
  output logic [GROUP_COUNT-1:0]
                       matrix_rsp_group_enable_o,
  output logic          matrix_rsp_pair_valid_o,
  output logic          matrix_rsp_error_o,
  output logic [GROUP_OPERAND_W-1:0]
                       matrix_rsp_dot_contributions_o,
  output logic [4:0]    matrix_rsp_element_count_o,
  output logic [511:0]  matrix_rsp_elements_o,

  input  logic          vector_req_valid_i,
  output logic          vector_req_ready_o,
  input  logic [10:0]   vector_req_tag_i,
  input  logic          vector_req_elementwise_i,
  input  logic [1:0]    vector_req_dtype_a_i,
  input  logic [1:0]    vector_req_dtype_b_i,
  input  logic [GROUP_COUNT-1:0]
                       vector_req_group_enable_i,
  input  logic [GROUP_OPERAND_W-1:0]
                       vector_req_operand_a_i,
  input  logic [GROUP_OPERAND_W-1:0]
                       vector_req_operand_b_i,

  output logic          vector_rsp_valid_o,
  output logic [10:0]   vector_rsp_tag_o,
  output logic          vector_rsp_elementwise_o,
  output logic [1:0]    vector_rsp_dtype_a_o,
  output logic [1:0]    vector_rsp_dtype_b_o,
  output logic [GROUP_COUNT-1:0]
                       vector_rsp_group_enable_o,
  output logic          vector_rsp_pair_valid_o,
  output logic          vector_rsp_error_o,
  output logic [255:0]  vector_rsp_dot_contributions_o,
  output logic [4:0]    vector_rsp_element_count_o,
  output logic [511:0]  vector_rsp_elements_o,

  output logic [31:0]   matrix_grant_count_o,
  output logic [31:0]   vector_grant_count_o,
  output logic [31:0]   matrix_wait_cycle_count_o,
  output logic [31:0]   vector_wait_cycle_count_o,
  output logic [31:0]   request_conflict_cycle_count_o,
  output logic [31:0]   pe_idle_cycle_count_o
);

  localparam logic OWNER_MATRIX = 1'b0;
  localparam logic OWNER_VECTOR = 1'b1;

  logic next_owner_q;
  logic grant_valid;
  logic grant_owner;
  logic array_req_valid;
  logic array_req_ready;
  logic [11:0] array_req_tag;
  logic array_req_elementwise;
  logic [1:0] array_req_dtype_a;
  logic [1:0] array_req_dtype_b;
  logic [GROUP_COUNT-1:0] array_req_group_enable;
  logic [GROUP_OPERAND_W-1:0] array_req_operand_a;
  logic [GROUP_OPERAND_W-1:0] array_req_operand_b;
  logic request_accept;

  logic array_rsp_valid;
  logic [11:0] array_rsp_tag;
  logic array_rsp_elementwise;
  logic [1:0] array_rsp_dtype_a;
  logic [1:0] array_rsp_dtype_b;
  logic [GROUP_COUNT-1:0] array_rsp_group_enable;
  logic array_rsp_pair_valid;
  logic array_rsp_error;
  logic [GROUP_OPERAND_W-1:0] array_rsp_dot_contributions;
  logic [4:0] array_rsp_element_count;
  logic [511:0] array_rsp_elements;
  logic [ISSUE_INTERVAL_W-1:0] issue_cooldown_q;

  initial begin : check_shared_mac_parameters
    if (BASE_MUL_ROWS == 0 || BASE_MUL_COLS == 0)
      $fatal(1, "Base multiplier dimensions must be positive");
    if ((BASE_MUL_ROWS % 4) != 0 ||
        (BASE_MUL_COLS % 4) != 0)
      $fatal(1, "Base multiplier dimensions must be multiples of 4");
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Shared MAC supports 4 to 16 groups");
    if ((GROUP_COUNT & (GROUP_COUNT - 1)) != 0)
      $fatal(1, "Shared MAC group count must be a power of 2");
  end
  logic issue_enable;

  assign issue_enable = issue_cooldown_q == 0;

  always_comb begin
    grant_valid = 1'b0;
    grant_owner = next_owner_q;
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

  always_comb begin
    array_req_valid = grant_valid && issue_enable;
    array_req_tag = 12'd0;
    array_req_elementwise = 1'b0;
    array_req_dtype_a = 2'd0;
    array_req_dtype_b = 2'd0;
    array_req_group_enable = '0;
    array_req_operand_a = '0;
    array_req_operand_b = '0;
    matrix_req_ready_o = 1'b0;
    vector_req_ready_o = 1'b0;

    if (grant_valid && grant_owner == OWNER_MATRIX) begin
      array_req_tag = {OWNER_MATRIX, matrix_req_tag_i};
      array_req_elementwise = matrix_req_elementwise_i;
      array_req_dtype_a = matrix_req_dtype_a_i;
      array_req_dtype_b = matrix_req_dtype_b_i;
      array_req_group_enable = matrix_req_group_enable_i;
      array_req_operand_a = matrix_req_operand_a_i;
      array_req_operand_b = matrix_req_operand_b_i;
      matrix_req_ready_o = array_req_ready && issue_enable;
    end else if (grant_valid) begin
      array_req_tag = {OWNER_VECTOR, vector_req_tag_i};
      array_req_elementwise = vector_req_elementwise_i;
      array_req_dtype_a = vector_req_dtype_a_i;
      array_req_dtype_b = vector_req_dtype_b_i;
      array_req_group_enable = vector_req_group_enable_i;
      array_req_operand_a = vector_req_operand_a_i;
      array_req_operand_b = vector_req_operand_b_i;
      vector_req_ready_o = array_req_ready && issue_enable;
    end
  end

  assign request_accept = array_req_valid && array_req_ready;

  npu_shared_mac_pe_array #(
    .CLIENT_TAG_W(12),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_shared_pe_array (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .req_valid_i(array_req_valid),
    .req_ready_o(array_req_ready),
    .req_client_tag_i(array_req_tag),
    .req_elementwise_i(array_req_elementwise),
    .req_dtype_a_i(array_req_dtype_a),
    .req_dtype_b_i(array_req_dtype_b),
    .req_group_enable_i(array_req_group_enable),
    .req_operand_a_i(array_req_operand_a),
    .req_operand_b_i(array_req_operand_b),
    .rsp_valid_o(array_rsp_valid),
    .rsp_client_tag_o(array_rsp_tag),
    .rsp_elementwise_o(array_rsp_elementwise),
    .rsp_dtype_a_o(array_rsp_dtype_a),
    .rsp_dtype_b_o(array_rsp_dtype_b),
    .rsp_group_enable_o(array_rsp_group_enable),
    .rsp_pair_valid_o(array_rsp_pair_valid),
    .rsp_error_o(array_rsp_error),
    .rsp_dot_contributions_o(array_rsp_dot_contributions),
    .rsp_element_count_o(array_rsp_element_count),
    .rsp_elements_o(array_rsp_elements)
  );

  assign matrix_rsp_valid_o =
    array_rsp_valid && array_rsp_tag[11] == OWNER_MATRIX;
  assign vector_rsp_valid_o =
    array_rsp_valid && array_rsp_tag[11] == OWNER_VECTOR;

  assign matrix_rsp_tag_o = array_rsp_tag[10:0];
  assign vector_rsp_tag_o = array_rsp_tag[10:0];
  assign matrix_rsp_elementwise_o = array_rsp_elementwise;
  assign vector_rsp_elementwise_o = array_rsp_elementwise;
  assign matrix_rsp_dtype_a_o = array_rsp_dtype_a;
  assign vector_rsp_dtype_a_o = array_rsp_dtype_a;
  assign matrix_rsp_dtype_b_o = array_rsp_dtype_b;
  assign vector_rsp_dtype_b_o = array_rsp_dtype_b;
  assign matrix_rsp_group_enable_o = array_rsp_group_enable;
  assign vector_rsp_group_enable_o = array_rsp_group_enable;
  assign matrix_rsp_pair_valid_o = array_rsp_pair_valid;
  assign vector_rsp_pair_valid_o = array_rsp_pair_valid;
  assign matrix_rsp_error_o = array_rsp_error;
  assign vector_rsp_error_o = array_rsp_error;
  assign matrix_rsp_dot_contributions_o =
    array_rsp_dot_contributions;
  assign vector_rsp_dot_contributions_o =
    array_rsp_dot_contributions[255:0];
  assign matrix_rsp_element_count_o = array_rsp_element_count;
  assign vector_rsp_element_count_o = array_rsp_element_count;
  assign matrix_rsp_elements_o = array_rsp_elements;
  assign vector_rsp_elements_o = array_rsp_elements;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      next_owner_q <= OWNER_MATRIX;
      issue_cooldown_q <= '0;
      matrix_grant_count_o <= 32'd0;
      vector_grant_count_o <= 32'd0;
      matrix_wait_cycle_count_o <= 32'd0;
      vector_wait_cycle_count_o <= 32'd0;
      request_conflict_cycle_count_o <= 32'd0;
      pe_idle_cycle_count_o <= 32'd0;
    end else begin
      if (issue_cooldown_q != 0)
        issue_cooldown_q <= issue_cooldown_q - 1'b1;
      if (request_accept) begin
        next_owner_q <= ~grant_owner;
        if (ISSUE_INTERVAL > 1)
          issue_cooldown_q <=
            ISSUE_INTERVAL_W'(ISSUE_INTERVAL - 1);
        if (grant_owner == OWNER_MATRIX)
          matrix_grant_count_o <= matrix_grant_count_o + 1'b1;
        else
          vector_grant_count_o <= vector_grant_count_o + 1'b1;
      end

      if (matrix_req_valid_i && !matrix_req_ready_o)
        matrix_wait_cycle_count_o <=
          matrix_wait_cycle_count_o + 1'b1;
      if (vector_req_valid_i && !vector_req_ready_o)
        vector_wait_cycle_count_o <=
          vector_wait_cycle_count_o + 1'b1;
      if (matrix_req_valid_i && vector_req_valid_i)
        request_conflict_cycle_count_o <=
          request_conflict_cycle_count_o + 1'b1;
      if (!request_accept)
        pe_idle_cycle_count_o <= pe_idle_cycle_count_o + 1'b1;
    end
  end

endmodule
