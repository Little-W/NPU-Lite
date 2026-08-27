module npu_mv_shared_mac_datapath #(
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64
) (
  input  logic clk_i,
  input  logic reset_n,

  input  logic issue_valid_i,
  input  logic grant_owner_i,
  output logic req_ready_o,

  input  logic [10:0] matrix_req_tag_i,
  input  logic        matrix_req_elementwise_i,
  input  logic [1:0]  matrix_req_dtype_a_i,
  input  logic [1:0]  matrix_req_dtype_b_i,
  input  logic [GROUP_COUNT-1:0] matrix_req_group_enable_i,
  input  logic [GROUP_OPERAND_W-1:0] matrix_req_operand_a_i,
  input  logic [GROUP_OPERAND_W-1:0] matrix_req_operand_b_i,

  output logic        matrix_rsp_valid_o,
  output logic [10:0] matrix_rsp_tag_o,
  output logic        matrix_rsp_elementwise_o,
  output logic [1:0]  matrix_rsp_dtype_a_o,
  output logic [1:0]  matrix_rsp_dtype_b_o,
  output logic [GROUP_COUNT-1:0] matrix_rsp_group_enable_o,
  output logic        matrix_rsp_pair_valid_o,
  output logic        matrix_rsp_error_o,
  output logic [GROUP_OPERAND_W-1:0]
                       matrix_rsp_dot_contributions_o,
  output logic [4:0]  matrix_rsp_element_count_o,
  output logic [511:0] matrix_rsp_elements_o,

  input  logic [10:0] vector_req_tag_i,
  input  logic        vector_req_elementwise_i,
  input  logic [1:0]  vector_req_dtype_a_i,
  input  logic [1:0]  vector_req_dtype_b_i,
  input  logic [GROUP_COUNT-1:0] vector_req_group_enable_i,
  input  logic [GROUP_OPERAND_W-1:0] vector_req_operand_a_i,
  input  logic [GROUP_OPERAND_W-1:0] vector_req_operand_b_i,

  output logic        vector_rsp_valid_o,
  output logic [10:0] vector_rsp_tag_o,
  output logic        vector_rsp_elementwise_o,
  output logic [1:0]  vector_rsp_dtype_a_o,
  output logic [1:0]  vector_rsp_dtype_b_o,
  output logic [GROUP_COUNT-1:0] vector_rsp_group_enable_o,
  output logic        vector_rsp_pair_valid_o,
  output logic        vector_rsp_error_o,
  output logic [255:0] vector_rsp_dot_contributions_o,
  output logic [4:0]  vector_rsp_element_count_o,
  output logic [511:0] vector_rsp_elements_o
);

  localparam logic OWNER_MATRIX = 1'b0;
  localparam logic OWNER_VECTOR = 1'b1;

  logic array_req_valid;
  logic array_req_ready;
  logic [11:0] array_req_tag;
  logic array_req_elementwise;
  logic [1:0] array_req_dtype_a;
  logic [1:0] array_req_dtype_b;
  logic [GROUP_COUNT-1:0] array_req_group_enable;
  logic [GROUP_OPERAND_W-1:0] array_req_operand_a;
  logic [GROUP_OPERAND_W-1:0] array_req_operand_b;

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

  always_comb begin
    array_req_valid = issue_valid_i;
    array_req_tag = 12'd0;
    array_req_elementwise = 1'b0;
    array_req_dtype_a = 2'd0;
    array_req_dtype_b = 2'd0;
    array_req_group_enable = '0;
    array_req_operand_a = '0;
    array_req_operand_b = '0;

    if (grant_owner_i == OWNER_MATRIX) begin
      array_req_tag = {OWNER_MATRIX, matrix_req_tag_i};
      array_req_elementwise = matrix_req_elementwise_i;
      array_req_dtype_a = matrix_req_dtype_a_i;
      array_req_dtype_b = matrix_req_dtype_b_i;
      array_req_group_enable = matrix_req_group_enable_i;
      array_req_operand_a = matrix_req_operand_a_i;
      array_req_operand_b = matrix_req_operand_b_i;
    end else begin
      array_req_tag = {OWNER_VECTOR, vector_req_tag_i};
      array_req_elementwise = vector_req_elementwise_i;
      array_req_dtype_a = vector_req_dtype_a_i;
      array_req_dtype_b = vector_req_dtype_b_i;
      array_req_group_enable = vector_req_group_enable_i;
      array_req_operand_a = vector_req_operand_a_i;
      array_req_operand_b = vector_req_operand_b_i;
    end
  end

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

  assign req_ready_o = array_req_ready;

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

endmodule
