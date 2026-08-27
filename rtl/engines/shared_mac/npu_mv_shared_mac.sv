module npu_mv_shared_mac #(
  parameter int unsigned ISSUE_INTERVAL = 1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64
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

  logic issue_valid;
  logic grant_owner;
  logic datapath_req_ready;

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

  npu_mv_shared_mac_controller #(
    .ISSUE_INTERVAL(ISSUE_INTERVAL)
  ) u_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .matrix_req_valid_i(matrix_req_valid_i),
    .vector_req_valid_i(vector_req_valid_i),
    .datapath_req_ready_i(datapath_req_ready),
    .issue_valid_o(issue_valid),
    .grant_owner_o(grant_owner),
    .matrix_req_ready_o(matrix_req_ready_o),
    .vector_req_ready_o(vector_req_ready_o),
    .matrix_grant_count_o(matrix_grant_count_o),
    .vector_grant_count_o(vector_grant_count_o),
    .matrix_wait_cycle_count_o(matrix_wait_cycle_count_o),
    .vector_wait_cycle_count_o(vector_wait_cycle_count_o),
    .request_conflict_cycle_count_o(
      request_conflict_cycle_count_o
    ),
    .pe_idle_cycle_count_o(pe_idle_cycle_count_o)
  );

  npu_mv_shared_mac_datapath #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_datapath (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .issue_valid_i(issue_valid),
    .grant_owner_i(grant_owner),
    .req_ready_o(datapath_req_ready),
    .matrix_req_tag_i(matrix_req_tag_i),
    .matrix_req_elementwise_i(matrix_req_elementwise_i),
    .matrix_req_dtype_a_i(matrix_req_dtype_a_i),
    .matrix_req_dtype_b_i(matrix_req_dtype_b_i),
    .matrix_req_group_enable_i(matrix_req_group_enable_i),
    .matrix_req_operand_a_i(matrix_req_operand_a_i),
    .matrix_req_operand_b_i(matrix_req_operand_b_i),
    .matrix_rsp_valid_o(matrix_rsp_valid_o),
    .matrix_rsp_tag_o(matrix_rsp_tag_o),
    .matrix_rsp_elementwise_o(matrix_rsp_elementwise_o),
    .matrix_rsp_dtype_a_o(matrix_rsp_dtype_a_o),
    .matrix_rsp_dtype_b_o(matrix_rsp_dtype_b_o),
    .matrix_rsp_group_enable_o(matrix_rsp_group_enable_o),
    .matrix_rsp_pair_valid_o(matrix_rsp_pair_valid_o),
    .matrix_rsp_error_o(matrix_rsp_error_o),
    .matrix_rsp_dot_contributions_o(
      matrix_rsp_dot_contributions_o
    ),
    .matrix_rsp_element_count_o(matrix_rsp_element_count_o),
    .matrix_rsp_elements_o(matrix_rsp_elements_o),
    .vector_req_tag_i(vector_req_tag_i),
    .vector_req_elementwise_i(vector_req_elementwise_i),
    .vector_req_dtype_a_i(vector_req_dtype_a_i),
    .vector_req_dtype_b_i(vector_req_dtype_b_i),
    .vector_req_group_enable_i(vector_req_group_enable_i),
    .vector_req_operand_a_i(vector_req_operand_a_i),
    .vector_req_operand_b_i(vector_req_operand_b_i),
    .vector_rsp_valid_o(vector_rsp_valid_o),
    .vector_rsp_tag_o(vector_rsp_tag_o),
    .vector_rsp_elementwise_o(vector_rsp_elementwise_o),
    .vector_rsp_dtype_a_o(vector_rsp_dtype_a_o),
    .vector_rsp_dtype_b_o(vector_rsp_dtype_b_o),
    .vector_rsp_group_enable_o(vector_rsp_group_enable_o),
    .vector_rsp_pair_valid_o(vector_rsp_pair_valid_o),
    .vector_rsp_error_o(vector_rsp_error_o),
    .vector_rsp_dot_contributions_o(
      vector_rsp_dot_contributions_o
    ),
    .vector_rsp_element_count_o(vector_rsp_element_count_o),
    .vector_rsp_elements_o(vector_rsp_elements_o)
  );

endmodule
