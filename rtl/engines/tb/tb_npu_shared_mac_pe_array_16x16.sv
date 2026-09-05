`timescale 1ns/1ps

module tb_npu_shared_mac_pe_array_16x16 #(
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16
);

  import npu_engine_pkg::*;

  localparam int unsigned CLIENT_TAG_W = 12;
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4);
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64;
  localparam int unsigned MAX_REQUESTS = 16;
  localparam logic [GROUP_COUNT-1:0] ALL_GROUPS = '1;
  localparam logic [GROUP_COUNT-1:0] LOW_FOUR_GROUPS =
    GROUP_COUNT'(4'hf);
  localparam logic [GROUP_COUNT-1:0] LOW_TWO_GROUPS =
    GROUP_COUNT'(2'h3);
  localparam logic [GROUP_COUNT-1:0] LOW_ONE_GROUP =
    GROUP_COUNT'(1'h1);
  localparam logic [GROUP_COUNT-1:0] GROUP_FOUR =
    GROUP_COUNT'(1 << 4);

  logic clk;
  logic reset_n;

  logic req_valid;
  logic req_ready;
  logic [CLIENT_TAG_W-1:0] req_client_tag;
  logic req_elementwise;
  logic [1:0] req_dtype_a;
  logic [1:0] req_dtype_b;
  logic [GROUP_COUNT-1:0] req_group_enable;
  logic [GROUP_OPERAND_W-1:0] req_operand_a;
  logic [GROUP_OPERAND_W-1:0] req_operand_b;

  logic rsp_valid;
  logic [CLIENT_TAG_W-1:0] rsp_client_tag;
  logic rsp_elementwise;
  logic [1:0] rsp_dtype_a;
  logic [1:0] rsp_dtype_b;
  logic [GROUP_COUNT-1:0] rsp_group_enable;
  logic rsp_pair_valid;
  logic rsp_error;
  logic [GROUP_OPERAND_W-1:0] rsp_dot_contributions;
  logic [4:0] rsp_element_count;
  logic [511:0] rsp_elements;

  logic [CLIENT_TAG_W-1:0] expected_tag [0:MAX_REQUESTS-1];
  logic expected_elementwise [0:MAX_REQUESTS-1];
  logic [1:0] expected_dtype_a [0:MAX_REQUESTS-1];
  logic [1:0] expected_dtype_b [0:MAX_REQUESTS-1];
  logic [GROUP_COUNT-1:0]
    expected_group_enable [0:MAX_REQUESTS-1];
  logic expected_pair_valid [0:MAX_REQUESTS-1];
  logic expected_error [0:MAX_REQUESTS-1];
  logic [GROUP_OPERAND_W-1:0]
    expected_dot [0:MAX_REQUESTS-1];
  logic [4:0] expected_element_count [0:MAX_REQUESTS-1];
  logic [511:0] expected_elements [0:MAX_REQUESTS-1];
  integer expected_response_cycle [0:MAX_REQUESTS-1];

  integer request_count;
  integer response_count;
  integer cycle_count;
  logic scoreboard_enable;

  npu_shared_mac_pe_array #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(req_valid),
    .req_ready_o(req_ready),
    .req_client_tag_i(req_client_tag),
    .req_elementwise_i(req_elementwise),
    .req_dtype_a_i(req_dtype_a),
    .req_dtype_b_i(req_dtype_b),
    .req_group_enable_i(req_group_enable),
    .req_operand_a_i(req_operand_a),
    .req_operand_b_i(req_operand_b),
    .rsp_valid_o(rsp_valid),
    .rsp_client_tag_o(rsp_client_tag),
    .rsp_elementwise_o(rsp_elementwise),
    .rsp_dtype_a_o(rsp_dtype_a),
    .rsp_dtype_b_o(rsp_dtype_b),
    .rsp_group_enable_o(rsp_group_enable),
    .rsp_pair_valid_o(rsp_pair_valid),
    .rsp_error_o(rsp_error),
    .rsp_dot_contributions_o(rsp_dot_contributions),
    .rsp_element_count_o(rsp_element_count),
    .rsp_elements_o(rsp_elements)
  );

  always #5 clk = ~clk;

  function automatic logic pair_supported(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    return
      (dtype_a == NPU_DTYPE_INT4 && dtype_b == NPU_DTYPE_INT4) ||
      (dtype_a == NPU_DTYPE_INT16 && dtype_b == NPU_DTYPE_INT16) ||
      (dtype_a == NPU_DTYPE_INT8 && dtype_b == NPU_DTYPE_INT8);
  endfunction

  function automatic integer lane_count(input logic [1:0] dtype);
    case (dtype)
      NPU_DTYPE_INT4:  return 4;
      NPU_DTYPE_INT16: return 1;
      NPU_DTYPE_INT8:  return 2;
      default:         return 0;
    endcase
  endfunction

  function automatic integer vector_group_limit(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    case ({dtype_a, dtype_b})
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}:   return 1;
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: return 4;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:   return 2;
      default:                            return 0;
    endcase
  endfunction

  function automatic logic request_shape_valid(
    input logic elementwise,
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input logic [GROUP_COUNT-1:0] group_enable
  );
    integer group_limit;
    begin
      if (!elementwise)
        return |group_enable;
      if (!pair_supported(dtype_a, dtype_b))
        return 1'b0;

      group_limit = vector_group_limit(dtype_a, dtype_b);
      request_shape_valid = |group_enable;
      for (integer group = 0;
           group < GROUP_COUNT;
           group++) begin
        if (group >= group_limit && group_enable[group])
          request_shape_valid = 1'b0;
      end
    end
  endfunction

  function automatic logic [63:0] build_operand_word(
    input logic [1:0] dtype,
    input integer seed
  );
    logic [63:0] packed_word;
    begin
      packed_word = 64'd0;
      case (dtype)
        NPU_DTYPE_INT4: begin
          for (integer lane = 0; lane < 16; lane++)
            packed_word[lane * 4 +: 4] =
              4'(seed + lane * 3 - 7);
        end
        NPU_DTYPE_INT16: begin
          for (integer lane = 0; lane < 4; lane++)
            packed_word[lane * 16 +: 16] =
              16'(seed + lane * 7 - 13);
        end
        NPU_DTYPE_INT8: begin
          for (integer lane = 0; lane < 8; lane++)
            packed_word[lane * 8 +: 8] =
              8'(seed + lane * 5 - 19);
        end
        default: packed_word = 64'd0;
      endcase
      return packed_word;
    end
  endfunction

  function automatic integer signed packed_element(
    input logic [63:0] packed_word,
    input logic [1:0] dtype,
    input integer lane
  );
    case (dtype)
      NPU_DTYPE_INT4:
        return $signed({
          {28{packed_word[lane * 4 + 3]}},
          packed_word[lane * 4 +: 4]
        });
      NPU_DTYPE_INT16:
        return $signed({
          {16{packed_word[lane * 16 + 15]}},
          packed_word[lane * 16 +: 16]
        });
      NPU_DTYPE_INT8:
        return $signed({
          {24{packed_word[lane * 8 + 7]}},
          packed_word[lane * 8 +: 8]
        });
      default: return 0;
    endcase
  endfunction

  task automatic make_operands(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input integer seed,
    output logic [GROUP_OPERAND_W-1:0] operand_a,
    output logic [GROUP_OPERAND_W-1:0] operand_b
  );
    begin
      operand_a = '0;
      operand_b = '0;
      for (integer group = 0;
           group < GROUP_COUNT;
           group++) begin
        operand_a[group * 64 +: 64] =
          build_operand_word(dtype_a, seed + group * 11);
        operand_b[group * 64 +: 64] =
          build_operand_word(dtype_b, seed + group * 13 + 1);
      end
    end
  endtask

  task automatic record_expected(
    input logic [CLIENT_TAG_W-1:0] client_tag,
    input logic elementwise,
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input logic [GROUP_COUNT-1:0] group_enable,
    input logic [GROUP_OPERAND_W-1:0] operand_a,
    input logic [GROUP_OPERAND_W-1:0] operand_b
  );
    integer k_lanes;
    integer n_lanes;
    integer product_count;
    integer signed product [0:15];
    integer signed dot_sum;
    logic [63:0] word_a;
    logic [63:0] word_b;
    begin
      expected_tag[request_count] = client_tag;
      expected_elementwise[request_count] = elementwise;
      expected_dtype_a[request_count] = dtype_a;
      expected_dtype_b[request_count] = dtype_b;
      expected_group_enable[request_count] = group_enable;
      expected_pair_valid[request_count] =
        (|group_enable) && pair_supported(dtype_a, dtype_b);
      expected_error[request_count] =
        !expected_pair_valid[request_count] ||
        !request_shape_valid(
          elementwise, dtype_a, dtype_b, group_enable
        );
      expected_dot[request_count] = '0;
      expected_element_count[request_count] = 5'd0;
      expected_elements[request_count] = 512'd0;
      expected_response_cycle[request_count] = cycle_count + 3;

      k_lanes = lane_count(dtype_a);
      n_lanes = lane_count(dtype_b);
      product_count = k_lanes * n_lanes;

      if (pair_supported(dtype_a, dtype_b)) begin
        for (integer group = 0;
             group < GROUP_COUNT;
             group++) begin
          word_a = operand_a[group * 64 +: 64];
          word_b = operand_b[group * 64 +: 64];
          for (integer lane = 0; lane < 16; lane++)
            product[lane] = 0;
          for (integer lane = 0;
               lane < product_count;
               lane++) begin
            product[lane] =
              packed_element(word_a, dtype_a, lane) *
              packed_element(word_b, dtype_b, lane);
          end

          if (group_enable[group]) begin
            for (integer column = 0;
                 column < n_lanes;
                 column++) begin
              dot_sum = 0;
              for (integer k = 0; k < k_lanes; k++)
                dot_sum += product[column * k_lanes + k];
              case (dtype_b)
                NPU_DTYPE_INT4:
                  expected_dot[request_count][
                    group * 64 + column * 16 +: 16
                  ] = dot_sum[15:0];
                NPU_DTYPE_INT16:
                  expected_dot[request_count][
                    group * 64 +: 64
                  ] = {{32{dot_sum[31]}}, dot_sum[31:0]};
                NPU_DTYPE_INT8:
                  expected_dot[request_count][
                    group * 64 + column * 32 +: 32
                  ] = dot_sum[31:0];
                default: begin end
              endcase
            end
          end
        end
      end

      if (elementwise &&
          expected_pair_valid[request_count] &&
          !expected_error[request_count]) begin
        case ({dtype_a, dtype_b})
          {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
            if (group_enable[0]) begin
              word_a = operand_a[0 * 64 +: 64];
              word_b = operand_b[0 * 64 +: 64];
              for (integer lane = 0; lane < 16; lane++) begin
                dot_sum =
                  packed_element(word_a, dtype_a, lane) *
                  packed_element(word_b, dtype_b, lane);
                expected_elements[request_count][
                  lane * 32 +: 32
                ] = dot_sum[31:0];
              end
              expected_element_count[request_count] = 5'd16;
            end
          end

          {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
            for (integer group = 0; group < 4; group++) begin
              if (group_enable[group]) begin
                word_a = operand_a[group * 64 +: 64];
                word_b = operand_b[group * 64 +: 64];
                dot_sum =
                  packed_element(word_a, dtype_a, 0) *
                  packed_element(word_b, dtype_b, 0);
                expected_elements[request_count][
                  group * 32 +: 32
                ] = dot_sum[31:0];
                expected_element_count[request_count] =
                  expected_element_count[request_count] + 5'd1;
              end
            end
          end

          {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
            for (integer group = 0; group < 2; group++) begin
              word_a = operand_a[group * 64 +: 64];
              word_b = operand_b[group * 64 +: 64];
              for (integer lane = 0; lane < 4; lane++) begin
                if (group_enable[group]) begin
                  dot_sum =
                    packed_element(word_a, dtype_a, lane) *
                    packed_element(word_b, dtype_b, lane);
                  expected_elements[request_count][
                    (group * 4 + lane) * 32 +: 32
                  ] = dot_sum[31:0];
                  expected_element_count[request_count] =
                    expected_element_count[request_count] + 5'd1;
                end
              end
            end
          end

          default: begin end
        endcase
      end

      request_count++;
    end
  endtask

  task automatic issue_request(
    input logic [CLIENT_TAG_W-1:0] client_tag,
    input logic elementwise,
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input logic [GROUP_COUNT-1:0] group_enable,
    input integer seed
  );
    logic [GROUP_OPERAND_W-1:0] operand_a;
    logic [GROUP_OPERAND_W-1:0] operand_b;
    begin
      make_operands(dtype_a, dtype_b, seed, operand_a, operand_b);
      @(negedge clk);
      if (!req_ready)
        $fatal(1, "shared array was not ready");
      req_valid = 1'b1;
      req_client_tag = client_tag;
      req_elementwise = elementwise;
      req_dtype_a = dtype_a;
      req_dtype_b = dtype_b;
      req_group_enable = group_enable;
      req_operand_a = operand_a;
      req_operand_b = operand_b;
      record_expected(
        client_tag,
        elementwise,
        dtype_a,
        dtype_b,
        group_enable,
        operand_a,
        operand_b
      );
    end
  endtask

  always @(posedge clk)
    cycle_count <= cycle_count + 1;

  always @(negedge clk) begin
    if (scoreboard_enable &&
        !rsp_valid &&
        (rsp_pair_valid ||
         rsp_error ||
         rsp_element_count != 5'd0 ||
         rsp_dot_contributions != '0 ||
         rsp_elements != 512'd0))
      $fatal(1, "response payload was active during a bubble");

    if (scoreboard_enable &&
        response_count < request_count &&
        expected_response_cycle[response_count] == cycle_count &&
        !rsp_valid)
      $fatal(1, "missing response index=%0d", response_count);

    if (scoreboard_enable && rsp_valid) begin
      if (response_count >= request_count)
        $fatal(1, "response arrived without a request");
      if (cycle_count != expected_response_cycle[response_count])
        $fatal(
          1, "latency index=%0d got=%0d expected=%0d",
          response_count,
          cycle_count,
          expected_response_cycle[response_count]
        );
      if (rsp_client_tag !== expected_tag[response_count] ||
          rsp_elementwise !==
            expected_elementwise[response_count] ||
          rsp_dtype_a !== expected_dtype_a[response_count] ||
          rsp_dtype_b !== expected_dtype_b[response_count] ||
          rsp_group_enable !==
            expected_group_enable[response_count])
        $fatal(1, "response metadata index=%0d differs", response_count);
      if (rsp_pair_valid !== expected_pair_valid[response_count])
        $fatal(1, "pair-valid index=%0d differs", response_count);
      if (rsp_error !== expected_error[response_count])
        $fatal(1, "error index=%0d differs", response_count);
      if (rsp_dot_contributions !== expected_dot[response_count])
        $fatal(
          1, "Matrix contribution index=%0d differs",
          response_count
        );
      if (rsp_element_count !==
          expected_element_count[response_count])
        $fatal(1, "element count index=%0d differs", response_count);
      if (rsp_elements !== expected_elements[response_count])
        $fatal(1, "element result index=%0d differs", response_count);
      response_count <= response_count + 1;
    end
  end

  initial begin
    integer timeout;

    clk = 1'b0;
    reset_n = 1'b0;
    req_valid = 1'b0;
    req_client_tag = '0;
    req_elementwise = 1'b0;
    req_dtype_a = NPU_DTYPE_INT16;
    req_dtype_b = NPU_DTYPE_INT16;
    req_group_enable = '0;
    req_operand_a = '0;
    req_operand_b = '0;
    request_count = 0;
    response_count = 0;
    cycle_count = 0;
    scoreboard_enable = 1'b0;

    if ($bits(req_group_enable) != GROUP_COUNT ||
        $bits(req_operand_a) != GROUP_OPERAND_W ||
        $bits(rsp_dot_contributions) != GROUP_OPERAND_W)
      $fatal(1, "configured array dimensions differ");

    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    scoreboard_enable = 1'b1;

    issue_request(
      12'h101, 1'b0,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16, ALL_GROUPS, 3
    );
    issue_request(
      12'h102, 1'b0,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8, ALL_GROUPS, 17
    );
    issue_request(
      12'h103, 1'b0,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4, ALL_GROUPS, 31
    );
    issue_request(
      12'h104, 1'b0,
      NPU_DTYPE_INT8, NPU_DTYPE_INT32, ALL_GROUPS, 47
    );
    issue_request(
      12'h201, 1'b1,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16, LOW_FOUR_GROUPS, 59
    );
    issue_request(
      12'h202, 1'b1,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8, LOW_TWO_GROUPS, 71
    );
    issue_request(
      12'h203, 1'b1,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4, LOW_ONE_GROUP, 83
    );
    issue_request(
      12'h204, 1'b1,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16, GROUP_FOUR, 97
    );

    @(negedge clk);
    req_valid = 1'b0;

    timeout = 0;
    while (response_count != request_count && timeout < 40) begin
      @(negedge clk);
      timeout++;
    end
    if (response_count != request_count)
      $fatal(
        1, "response timeout got=%0d expected=%0d",
        response_count, request_count
      );

    $display(
      "tb_npu_shared_mac_pe_array_param PASS requests=%0d groups=%0d base_mul=%0d",
      request_count,
      GROUP_COUNT,
      BASE_MUL_ROWS * BASE_MUL_COLS
    );
    $finish;
  end

endmodule
