module npu_shared_mac_pe_array #(
  parameter int unsigned CLIENT_TAG_W = 12
) (
  input  logic                    clk_i,
  input  logic                    reset_n,

  input  logic                    req_valid_i,
  output logic                    req_ready_o,
  input  logic [CLIENT_TAG_W-1:0] req_client_tag_i,
  input  logic                    req_elementwise_i,
  input  logic [1:0]              req_dtype_a_i,
  input  logic [1:0]              req_dtype_b_i,
  input  logic [3:0]              req_group_enable_i,
  input  logic [255:0]            req_operand_a_i,
  input  logic [255:0]            req_operand_b_i,

  output logic                    rsp_valid_o,
  output logic [CLIENT_TAG_W-1:0] rsp_client_tag_o,
  output logic                    rsp_elementwise_o,
  output logic [1:0]              rsp_dtype_a_o,
  output logic [1:0]              rsp_dtype_b_o,
  output logic [3:0]              rsp_group_enable_o,
  output logic                    rsp_pair_valid_o,
  output logic                    rsp_error_o,
  output logic [255:0]            rsp_dot_contributions_o,
  output logic [4:0]              rsp_element_count_o,
  output logic [511:0]            rsp_elements_o
);

  import npu_engine_pkg::*;

  logic group_rsp_valid [0:3];
  logic [1:0] group_rsp_dtype_a [0:3];
  logic [1:0] group_rsp_dtype_b [0:3];
  logic group_rsp_pair_valid [0:3];
  logic [4:0] group_rsp_product_count [0:3];
  logic [2:0] group_rsp_dot_lane_count [0:3];
  logic [63:0] group_rsp_dot_contribution [0:3];
  logic [511:0] group_rsp_products [0:3];

  logic [CLIENT_TAG_W-1:0] client_tag_q [0:2];
  logic elementwise_q [0:2];
  logic [1:0] dtype_a_q [0:2];
  logic [1:0] dtype_b_q [0:2];
  logic [3:0] group_enable_q [0:2];
  logic       valid_q [0:2];

  assign req_ready_o = 1'b1;
  assign rsp_valid_o = valid_q[2];
  assign rsp_client_tag_o = client_tag_q[2];
  assign rsp_elementwise_o = elementwise_q[2];
  assign rsp_dtype_a_o = dtype_a_q[2];
  assign rsp_dtype_b_o = dtype_b_q[2];
  assign rsp_group_enable_o = group_enable_q[2];

  function automatic logic [4:0] expected_product_count(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    case ({dtype_a, dtype_b})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
        return 5'd1;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:
        return 5'd4;
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}:
        return 5'd16;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}:
        return 5'd8;
      default:
        return 5'd0;
    endcase
  endfunction

  function automatic logic [2:0] expected_dot_lane_count(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    case ({dtype_a, dtype_b})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
        return 3'd1;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:
        return 3'd2;
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4},
      {NPU_DTYPE_INT8, NPU_DTYPE_INT4}:
        return 3'd4;
      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}:
        return 3'd2;
      default:
        return 3'd0;
    endcase
  endfunction

  function automatic logic elementwise_group_enable_valid(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input logic [3:0] group_enable
  );
    case ({dtype_a, dtype_b})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
        return |group_enable;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:
        return (|group_enable[1:0]) && !(|group_enable[3:2]);
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4},
      {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}:
        return group_enable == 4'b0001;
      default:
        return 1'b0;
    endcase
  endfunction

  generate
    for (genvar group = 0; group < 4; group++) begin : g_shared_group
      npu_shared_mac_group u_group (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .req_valid_i(req_valid_i && req_group_enable_i[group]),
        .dtype_a_i(req_dtype_a_i),
        .dtype_b_i(req_dtype_b_i),
        .operand_a_i(
          req_group_enable_i[group]
            ? req_operand_a_i[group * 64 +: 64] : 64'd0
        ),
        .operand_b_i(
          req_group_enable_i[group]
            ? req_operand_b_i[group * 64 +: 64] : 64'd0
        ),
        .rsp_valid_o(group_rsp_valid[group]),
        .rsp_dtype_a_o(group_rsp_dtype_a[group]),
        .rsp_dtype_b_o(group_rsp_dtype_b[group]),
        .rsp_pair_valid_o(group_rsp_pair_valid[group]),
        .rsp_product_count_o(group_rsp_product_count[group]),
        .rsp_dot_lane_count_o(group_rsp_dot_lane_count[group]),
        .rsp_dot_contribution_o(
          group_rsp_dot_contribution[group]
        ),
        .rsp_products_o(group_rsp_products[group])
      );
    end
  endgenerate

  always_comb begin : assemble_outputs
    logic group_metadata_error;
    logic group_pair_valid;
    logic request_shape_valid;

    group_metadata_error = 1'b0;
    group_pair_valid = |group_enable_q[2];
    request_shape_valid = |group_enable_q[2];
    rsp_pair_valid_o = 1'b0;
    rsp_error_o = 1'b0;
    rsp_dot_contributions_o = 256'd0;
    rsp_element_count_o = 5'd0;
    rsp_elements_o = 512'd0;

    for (integer group = 0; group < 4; group++) begin
      if (group_enable_q[2][group]) begin
        if (!group_rsp_valid[group] ||
            group_rsp_dtype_a[group] != dtype_a_q[2] ||
            group_rsp_dtype_b[group] != dtype_b_q[2] ||
            group_rsp_product_count[group] !=
              expected_product_count(dtype_a_q[2], dtype_b_q[2]) ||
            group_rsp_dot_lane_count[group] !=
              expected_dot_lane_count(dtype_a_q[2], dtype_b_q[2]))
          group_metadata_error = 1'b1;
        if (!group_rsp_pair_valid[group])
          group_pair_valid = 1'b0;
        if (group_rsp_valid[group] &&
            group_rsp_pair_valid[group])
          rsp_dot_contributions_o[group * 64 +: 64] =
            group_rsp_dot_contribution[group];
      end
    end

    if (elementwise_q[2])
      request_shape_valid = elementwise_group_enable_valid(
        dtype_a_q[2], dtype_b_q[2], group_enable_q[2]
      );

    rsp_pair_valid_o = rsp_valid_o && group_pair_valid;
    rsp_error_o =
      rsp_valid_o &&
      (!request_shape_valid ||
       !group_pair_valid ||
       group_metadata_error);

    if (elementwise_q[2] &&
        rsp_pair_valid_o &&
        !rsp_error_o) begin
      case ({dtype_a_q[2], dtype_b_q[2]})
        {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
          for (integer group = 0; group < 4; group++) begin
            if (group_enable_q[2][group]) begin
              rsp_elements_o[group * 32 +: 32] =
                group_rsp_products[group][31:0];
              rsp_element_count_o = rsp_element_count_o + 5'd1;
            end
          end
        end

        {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
          for (integer group = 0; group < 2; group++) begin
            for (integer lane = 0; lane < 4; lane++) begin
              if (group_enable_q[2][group]) begin
                rsp_elements_o[
                  (group * 4 + lane) * 32 +: 32
                ] = group_rsp_products[group][lane * 32 +: 32];
                rsp_element_count_o =
                  rsp_element_count_o + 5'd1;
              end
            end
          end
        end

        {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
          for (integer lane = 0; lane < 16; lane++) begin
            rsp_elements_o[lane * 32 +: 32] =
              group_rsp_products[0][lane * 32 +: 32];
          end
          rsp_element_count_o = 5'd16;
        end

        {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
        {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
          for (integer lane = 0; lane < 8; lane++) begin
            rsp_elements_o[lane * 32 +: 32] =
              group_rsp_products[0][lane * 32 +: 32];
          end
          rsp_element_count_o = 5'd8;
        end

        default: begin end
      endcase
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      for (integer stage = 0; stage < 3; stage++) begin
        client_tag_q[stage] <= '0;
        elementwise_q[stage] <= 1'b0;
        dtype_a_q[stage] <= NPU_DTYPE_INT16;
        dtype_b_q[stage] <= NPU_DTYPE_INT16;
        group_enable_q[stage] <= 4'd0;
        valid_q[stage] <= 1'b0;
      end
    end else begin
      valid_q[0] <= req_valid_i;
      valid_q[1] <= valid_q[0];
      valid_q[2] <= valid_q[1];

      if (req_valid_i) begin
        client_tag_q[0] <= req_client_tag_i;
        elementwise_q[0] <= req_elementwise_i;
        dtype_a_q[0] <= req_dtype_a_i;
        dtype_b_q[0] <= req_dtype_b_i;
        group_enable_q[0] <= req_group_enable_i;
      end
      if (valid_q[0]) begin
        client_tag_q[1] <= client_tag_q[0];
        elementwise_q[1] <= elementwise_q[0];
        dtype_a_q[1] <= dtype_a_q[0];
        dtype_b_q[1] <= dtype_b_q[0];
        group_enable_q[1] <= group_enable_q[0];
      end
      if (valid_q[1]) begin
        client_tag_q[2] <= client_tag_q[1];
        elementwise_q[2] <= elementwise_q[1];
        dtype_a_q[2] <= dtype_a_q[1];
        dtype_b_q[2] <= dtype_b_q[1];
        group_enable_q[2] <= group_enable_q[1];
      end
    end
  end

endmodule
