module npu_matrix_local_mul #(
  parameter int unsigned ISSUE_INTERVAL = 1,
  localparam int unsigned ISSUE_INTERVAL_W =
    (ISSUE_INTERVAL <= 1) ? 1 : $clog2(ISSUE_INTERVAL)
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          req_valid_i,
  output logic          req_ready_o,
  input  logic [10:0]   req_local_tag_i,
  input  logic          req_elementwise_i,
  input  logic [1:0]    req_dtype_a_i,
  input  logic [1:0]    req_dtype_b_i,
  input  logic [3:0]    req_group_enable_i,
  input  logic [255:0]  req_operand_a_i,
  input  logic [255:0]  req_operand_b_i,

  output logic          rsp_valid_o,
  output logic [10:0]   rsp_local_tag_o,
  output logic          rsp_elementwise_o,
  output logic [1:0]    rsp_dtype_a_o,
  output logic [1:0]    rsp_dtype_b_o,
  output logic [3:0]    rsp_group_enable_o,
  output logic          rsp_pair_valid_o,
  output logic          rsp_error_o,
  output logic [255:0]  rsp_dot_contributions_o,
  output logic [4:0]    rsp_element_count_o,
  output logic [511:0]  rsp_elements_o
);

  import npu_engine_pkg::*;

  logic pending_q;
  logic [ISSUE_INTERVAL_W-1:0] issue_cooldown_q;
  logic [10:0] local_tag_q;
  logic elementwise_q;
  logic [1:0] dtype_a_q;
  logic [1:0] dtype_b_q;
  logic [3:0] group_enable_q;
  logic rsp_valid_q;
  logic rsp_pair_valid_q;
  logic rsp_error_q;
  logic [4:0] rsp_element_count_q;
  logic [127:0] rsp_elements_q;

  logic packed_rsp_valid;
  logic [1:0] packed_rsp_dtype;
  logic [1:0] packed_rsp_group;
  logic [4:0] packed_rsp_count;
  logic [511:0] packed_rsp_products;

  wire request_supported =
    req_elementwise_i &&
    req_dtype_a_i == req_dtype_b_i &&
    req_group_enable_i == 4'b0001 &&
    (
      req_dtype_a_i == NPU_DTYPE_INT8 ||
      req_dtype_a_i == NPU_DTYPE_INT16
    );
  wire request_accept = req_valid_i && req_ready_o;
  wire packed_response_ok =
    packed_rsp_dtype == dtype_a_q &&
    packed_rsp_group == 2'd0 &&
    (
      (dtype_a_q == NPU_DTYPE_INT8 &&
       packed_rsp_count == 5'd4) ||
      (dtype_a_q == NPU_DTYPE_INT16 &&
       packed_rsp_count == 5'd1)
    );
  wire unused_request_operand_bits = ^{
    req_operand_a_i[255:16],
    req_operand_b_i[255:16]
  };
  wire unused_packed_product_bits =
    ^packed_rsp_products[511:128];

  assign req_ready_o = !pending_q && issue_cooldown_q == 0;
  assign rsp_valid_o = rsp_valid_q;
  assign rsp_local_tag_o = local_tag_q;
  assign rsp_elementwise_o = elementwise_q;
  assign rsp_dtype_a_o = dtype_a_q;
  assign rsp_dtype_b_o = dtype_b_q;
  assign rsp_group_enable_o = group_enable_q;
  assign rsp_pair_valid_o = rsp_pair_valid_q;
  assign rsp_error_o = rsp_error_q;
  assign rsp_dot_contributions_o = 256'd0;
  assign rsp_element_count_o = rsp_element_count_q;
  assign rsp_elements_o = {384'd0, rsp_elements_q};

  npu_vector_packed_mul u_packed_mul (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .req_valid_i(request_accept && request_supported),
    .dtype_i(req_dtype_a_i),
    .group_i(2'd0),
    .src0_beat_i({48'd0, req_operand_a_i[15:0]}),
    .src1_beat_i({48'd0, req_operand_b_i[15:0]}),
    .rsp_valid_o(packed_rsp_valid),
    .rsp_dtype_o(packed_rsp_dtype),
    .rsp_group_o(packed_rsp_group),
    .rsp_count_o(packed_rsp_count),
    .rsp_products_o(packed_rsp_products)
  );

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      pending_q <= 1'b0;
      issue_cooldown_q <= '0;
      rsp_valid_q <= 1'b0;
      rsp_pair_valid_q <= 1'b0;
      rsp_error_q <= 1'b0;
      rsp_element_count_q <= 5'd0;
      rsp_elements_q <= 128'd0;
    end else begin
      rsp_valid_q <= 1'b0;
      if (issue_cooldown_q != 0)
        issue_cooldown_q <= issue_cooldown_q - 1'b1;

      if (request_accept) begin
        local_tag_q <= req_local_tag_i;
        elementwise_q <= req_elementwise_i;
        dtype_a_q <= req_dtype_a_i;
        dtype_b_q <= req_dtype_b_i;
        group_enable_q <= req_group_enable_i;
        if (ISSUE_INTERVAL > 1)
          issue_cooldown_q <=
            ISSUE_INTERVAL_W'(ISSUE_INTERVAL - 1);
        if (request_supported) begin
          pending_q <= 1'b1;
        end else begin
          pending_q <= 1'b0;
          rsp_valid_q <= 1'b1;
          rsp_pair_valid_q <= 1'b0;
          rsp_error_q <= 1'b1;
          rsp_element_count_q <= 5'd0;
          rsp_elements_q <= 128'd0;
        end
      end

      if (packed_rsp_valid && pending_q) begin
        pending_q <= 1'b0;
        rsp_valid_q <= 1'b1;
        rsp_pair_valid_q <= packed_response_ok;
        rsp_error_q <= !packed_response_ok;
        rsp_element_count_q <=
          packed_response_ok ? packed_rsp_count : 5'd0;
        rsp_elements_q <=
          packed_response_ok ? packed_rsp_products[127:0] : 128'd0;
      end
    end
  end

endmodule
