`timescale 1ns/1ps

module tb_npu_shared_mac_pe_array;

  import npu_engine_pkg::*;

  localparam int unsigned CLIENT_TAG_W = 12;
  localparam int unsigned MAX_REQUESTS = 512;

  logic clk;
  logic reset_n;

  logic req_valid;
  logic req_ready;
  logic [CLIENT_TAG_W-1:0] req_client_tag;
  logic req_elementwise;
  logic [1:0] req_dtype_a;
  logic [1:0] req_dtype_b;
  logic [3:0] req_group_enable;
  logic [255:0] req_operand_a;
  logic [255:0] req_operand_b;

  logic rsp_valid;
  logic [CLIENT_TAG_W-1:0] rsp_client_tag;
  logic rsp_elementwise;
  logic [1:0] rsp_dtype_a;
  logic [1:0] rsp_dtype_b;
  logic [3:0] rsp_group_enable;
  logic rsp_pair_valid;
  logic rsp_error;
  logic [255:0] rsp_dot_contributions;
  logic [4:0] rsp_element_count;
  logic [511:0] rsp_elements;

  logic [CLIENT_TAG_W-1:0] expected_tag [0:MAX_REQUESTS-1];
  logic expected_elementwise [0:MAX_REQUESTS-1];
  logic [1:0] expected_dtype_a [0:MAX_REQUESTS-1];
  logic [1:0] expected_dtype_b [0:MAX_REQUESTS-1];
  logic [3:0] expected_group_enable [0:MAX_REQUESTS-1];
  logic expected_pair_valid [0:MAX_REQUESTS-1];
  logic expected_error [0:MAX_REQUESTS-1];
  logic [255:0] expected_dot [0:MAX_REQUESTS-1];
  logic [4:0] expected_element_count [0:MAX_REQUESTS-1];
  logic [511:0] expected_elements [0:MAX_REQUESTS-1];
  integer expected_response_cycle [0:MAX_REQUESTS-1];

  integer request_count;
  integer response_count;
  integer cycle_count;
  logic scoreboard_enable;

  npu_shared_mac_pe_array #(
    .CLIENT_TAG_W(CLIENT_TAG_W),
    .BASE_MUL_ROWS(8),
    .BASE_MUL_COLS(8)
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
      (dtype_a == NPU_DTYPE_INT16 && dtype_b == NPU_DTYPE_INT16) ||
      (dtype_a == NPU_DTYPE_INT8 && dtype_b == NPU_DTYPE_INT8) ||
      (dtype_a == NPU_DTYPE_INT4 && dtype_b == NPU_DTYPE_INT4) ||
      (dtype_a == NPU_DTYPE_INT8 && dtype_b == NPU_DTYPE_INT4) ||
      (dtype_a == NPU_DTYPE_INT4 && dtype_b == NPU_DTYPE_INT8);
  endfunction

  function automatic integer lane_count(
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT16: return 1;
      NPU_DTYPE_INT8:  return 2;
      NPU_DTYPE_INT4:  return 4;
      default:         return 0;
    endcase
  endfunction

  function automatic logic request_shape_valid(
    input logic elementwise,
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input logic [3:0] group_enable
  );
    if (!elementwise)
      return |group_enable;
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

  function automatic logic [63:0] build_operand_word(
    input logic [1:0] dtype,
    input integer seed
  );
    logic [63:0] packed_word;
    logic [31:0] random_state;
    begin
      packed_word = 64'd0;
      random_state = 32'(seed) ^ 32'h6d2b_79f5;
      case (dtype)
        NPU_DTYPE_INT16: begin
          for (integer lane = 0; lane < 4; lane++) begin
            random_state =
              random_state * 32'd1_664_525 +
              32'd1_013_904_223;
            packed_word[lane * 16 +: 16] =
              random_state[15:0];
          end
          packed_word[15:0] =
            seed[0] ? 16'h8000 : 16'h7fff;
        end
        NPU_DTYPE_INT8: begin
          for (integer lane = 0; lane < 8; lane++) begin
            random_state =
              random_state * 32'd1_664_525 +
              32'd1_013_904_223;
            packed_word[lane * 8 +: 8] =
              random_state[7:0];
          end
          packed_word[7:0] =
            seed[0] ? 8'h80 : 8'h7f;
        end
        default: begin
          for (integer lane = 0; lane < 16; lane++) begin
            random_state =
              random_state * 32'd1_664_525 +
              32'd1_013_904_223;
            packed_word[lane * 4 +: 4] =
              random_state[3:0];
          end
          packed_word[3:0] =
            seed[0] ? 4'h8 : 4'h7;
        end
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
      default:
        return $signed({
          {28{packed_word[lane * 4 + 3]}},
          packed_word[lane * 4 +: 4]
        });
    endcase
  endfunction

  task automatic make_operands(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input integer seed,
    output logic [255:0] operand_a,
    output logic [255:0] operand_b
  );
    begin
      operand_a = 256'd0;
      operand_b = 256'd0;
      for (integer group = 0; group < 4; group++) begin
        operand_a[group * 64 +: 64] =
          build_operand_word(dtype_a, seed + group * 3);
        operand_b[group * 64 +: 64] =
          build_operand_word(dtype_b, seed + group * 5 + 1);
      end
    end
  endtask

  task automatic record_expected(
    input logic [CLIENT_TAG_W-1:0] client_tag,
    input logic elementwise,
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input logic [3:0] group_enable,
    input logic [255:0] operand_a,
    input logic [255:0] operand_b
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
      expected_dot[request_count] = 256'd0;
      expected_element_count[request_count] = 5'd0;
      expected_elements[request_count] = 512'd0;
      expected_response_cycle[request_count] = cycle_count + 3;

      k_lanes = lane_count(dtype_a);
      n_lanes = lane_count(dtype_b);
      product_count = k_lanes * n_lanes;

      if (pair_supported(dtype_a, dtype_b)) begin
        for (integer group = 0; group < 4; group++) begin
          word_a = operand_a[group * 64 +: 64];
          word_b = operand_b[group * 64 +: 64];
          for (integer lane = 0; lane < 16; lane++)
            product[lane] = 0;
          for (integer lane = 0; lane < product_count; lane++)
            product[lane] =
              packed_element(word_a, dtype_a, lane) *
              packed_element(word_b, dtype_b, lane);

          if (group_enable[group]) begin
            for (integer column = 0;
                 column < n_lanes;
                 column++) begin
              dot_sum = 0;
              for (integer k = 0; k < k_lanes; k++)
                dot_sum += product[column * k_lanes + k];
              case (dtype_b)
                NPU_DTYPE_INT16:
                  expected_dot[request_count][
                    group * 64 +: 64
                  ] = {{32{dot_sum[31]}}, dot_sum[31:0]};
                NPU_DTYPE_INT8:
                  expected_dot[request_count][
                    group * 64 + column * 32 +: 32
                  ] = dot_sum[31:0];
                default:
                  expected_dot[request_count][
                    group * 64 + column * 16 +: 16
                  ] = dot_sum[15:0];
              endcase
            end
          end
        end
      end

      if (elementwise &&
          expected_pair_valid[request_count] &&
          !expected_error[request_count]) begin
        case ({dtype_a, dtype_b})
          {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
            for (integer group = 0; group < 4; group++) begin
              word_a = operand_a[group * 64 +: 64];
              word_b = operand_b[group * 64 +: 64];
              if (group_enable[group]) begin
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

          {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
            expected_element_count[request_count] = 5'd16;
            word_a = operand_a[63:0];
            word_b = operand_b[63:0];
            for (integer lane = 0; lane < 16; lane++) begin
              if (group_enable[0]) begin
                dot_sum =
                  packed_element(word_a, dtype_a, lane) *
                  packed_element(word_b, dtype_b, lane);
                expected_elements[request_count][
                  lane * 32 +: 32
                ] = dot_sum[31:0];
              end
            end
          end

          {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
          {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
            expected_element_count[request_count] = 5'd8;
            word_a = operand_a[63:0];
            word_b = operand_b[63:0];
            for (integer lane = 0; lane < 8; lane++) begin
              if (group_enable[0]) begin
                dot_sum =
                  packed_element(word_a, dtype_a, lane) *
                  packed_element(word_b, dtype_b, lane);
                expected_elements[request_count][
                  lane * 32 +: 32
                ] = dot_sum[31:0];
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
    input logic [3:0] group_enable,
    input integer seed
  );
    logic [255:0] operand_a;
    logic [255:0] operand_b;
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

  task automatic issue_request_with_operands(
    input logic [CLIENT_TAG_W-1:0] client_tag,
    input logic elementwise,
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b,
    input logic [3:0] group_enable,
    input logic [255:0] operand_a,
    input logic [255:0] operand_b
  );
    begin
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

  task automatic insert_bubbles(input integer bubble_count);
    begin
      @(negedge clk);
      req_valid = 1'b0;
      for (integer bubble = 1;
           bubble < bubble_count;
           bubble++)
        @(negedge clk);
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
         rsp_dot_contributions != 256'd0 ||
         rsp_elements != 512'd0))
      $fatal(1, "response payload was active during a bubble");

    if (scoreboard_enable &&
        response_count < request_count &&
        expected_response_cycle[response_count] == cycle_count &&
        !rsp_valid)
      $fatal(
        1, "response bubble index=%0d cycle=%0d",
        response_count, cycle_count
      );

    if (scoreboard_enable && rsp_valid) begin
      if (response_count >= request_count)
        $fatal(1, "response arrived without a request");
      if (cycle_count != expected_response_cycle[response_count])
        $fatal(
          1, "latency index=%0d got_cycle=%0d expected_cycle=%0d",
          response_count,
          cycle_count,
          expected_response_cycle[response_count]
        );
      if (rsp_client_tag !== expected_tag[response_count])
        $fatal(
          1, "tag order index=%0d got=%h expected=%h",
          response_count,
          rsp_client_tag,
          expected_tag[response_count]
        );
      if (rsp_elementwise !== expected_elementwise[response_count] ||
          rsp_dtype_a !== expected_dtype_a[response_count] ||
          rsp_dtype_b !== expected_dtype_b[response_count] ||
          rsp_group_enable !== expected_group_enable[response_count])
        $fatal(1, "response metadata index=%0d differs", response_count);
      if (rsp_pair_valid !== expected_pair_valid[response_count])
        $fatal(1, "pair-valid index=%0d differs", response_count);
      if (rsp_error !== expected_error[response_count])
        $fatal(
          1, "error index=%0d got=%b expected=%b",
          response_count,
          rsp_error,
          expected_error[response_count]
        );
      if (rsp_dot_contributions !== expected_dot[response_count])
        $fatal(
          1, "dot contribution index=%0d differs got=%h expected=%h",
          response_count,
          rsp_dot_contributions,
          expected_dot[response_count]
        );
      if (rsp_element_count !==
          expected_element_count[response_count])
        $fatal(1, "element count index=%0d differs", response_count);
      if (rsp_elements !== expected_elements[response_count])
        $fatal(
          1, "element result index=%0d differs got=%h expected=%h",
          response_count,
          rsp_elements,
          expected_elements[response_count]
        );
      response_count <= response_count + 1;
    end
  end

  initial begin
    integer timeout;
    integer random_index;
    logic [31:0] random_state;
    logic random_elementwise;
    logic [1:0] random_dtype_a;
    logic [1:0] random_dtype_b;
    logic [3:0] random_group_enable;
    logic [255:0] directed_operand_a;
    logic [255:0] directed_operand_b;

    clk = 1'b0;
    reset_n = 1'b0;
    req_valid = 1'b0;
    req_client_tag = '0;
    req_elementwise = 1'b0;
    req_dtype_a = NPU_DTYPE_INT16;
    req_dtype_b = NPU_DTYPE_INT16;
    req_group_enable = 4'd0;
    req_operand_a = 256'd0;
    req_operand_b = 256'd0;
    request_count = 0;
    response_count = 0;
    cycle_count = 0;
    scoreboard_enable = 1'b0;
    random_state = 32'h1bad_f00d;

    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    scoreboard_enable = 1'b1;

    /*
     * Exercise the signed INT16 reconstruction extrema and every retained
     * Vector group in consecutive Matrix/Vector requests.
     */
    directed_operand_a = 256'd0;
    directed_operand_b = 256'd0;
    directed_operand_a[0 * 64 +: 16] = 16'h8000;
    directed_operand_b[0 * 64 +: 16] = 16'h8000;
    directed_operand_a[1 * 64 +: 16] = 16'h8000;
    directed_operand_b[1 * 64 +: 16] = 16'h7fff;
    directed_operand_a[2 * 64 +: 16] = 16'h7fff;
    directed_operand_b[2 * 64 +: 16] = 16'h7fff;
    directed_operand_a[3 * 64 +: 16] = 16'h7fff;
    directed_operand_b[3 * 64 +: 16] = 16'h8000;
    issue_request_with_operands(
      12'h010, 1'b0,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16, 4'b1111,
      directed_operand_a, directed_operand_b
    );
    issue_request_with_operands(
      12'h810, 1'b1,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16, 4'b1111,
      directed_operand_a, directed_operand_b
    );

    directed_operand_a = 256'd0;
    directed_operand_b = 256'd0;
    directed_operand_a[0 * 64 +: 64] =
      {8'h80, 8'h7f, 8'hff, 8'h01, 8'hc0, 8'h40, 8'h81, 8'h7e};
    directed_operand_b[0 * 64 +: 64] =
      {8'h7f, 8'h80, 8'h01, 8'hff, 8'h40, 8'hc0, 8'h7e, 8'h81};
    directed_operand_a[1 * 64 +: 64] =
      {8'hff, 8'h01, 8'h80, 8'h7f, 8'h81, 8'h7e, 8'hc0, 8'h40};
    directed_operand_b[1 * 64 +: 64] =
      {8'h01, 8'hff, 8'h7f, 8'h80, 8'h7e, 8'h81, 8'h40, 8'hc0};
    issue_request_with_operands(
      12'h811, 1'b1,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8, 4'b0011,
      directed_operand_a, directed_operand_b
    );

    directed_operand_a = 256'd0;
    directed_operand_b = 256'd0;
    directed_operand_a[63:0] = 64'h87f1_e2d3_c4b5_a690;
    directed_operand_b[63:0] = 64'h78f1_2e3d_4c5b_6a09;
    issue_request_with_operands(
      12'h812, 1'b1,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4, 4'b0001,
      directed_operand_a, directed_operand_b
    );

    /*
     * These requests stay valid on adjacent rising edges.  Tags with bit 11
     * clear model Matrix clients; tags with bit 11 set model Vector clients.
     */
    issue_request(
      12'h101, 1'b0,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16, 4'b1111, 0
    );
    issue_request(
      12'h801, 1'b1,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8, 4'b0011, 8
    );
    issue_request(
      12'h102, 1'b0,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4, 4'b1011, 16
    );
    issue_request(
      12'h802, 1'b1,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16, 4'b1111, 24
    );
    issue_request(
      12'h103, 1'b0,
      NPU_DTYPE_INT8, NPU_DTYPE_INT4, 4'b1111, 32
    );
    issue_request(
      12'h803, 1'b1,
      NPU_DTYPE_INT4, NPU_DTYPE_INT8, 4'b0001, 40
    );
    issue_request(
      12'h804, 1'b1,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4, 4'b0001, 48
    );
    issue_request(
      12'h104, 1'b0,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8, 4'b0111, 56
    );
    issue_request(
      12'h805, 1'b1,
      NPU_DTYPE_INT8, NPU_DTYPE_INT4, 4'b0001, 64
    );
    issue_request(
      12'h105, 1'b0,
      NPU_DTYPE_INT4, NPU_DTYPE_INT8, 4'b1110, 72
    );
    issue_request(
      12'h806, 1'b1,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8, 4'b0011, 80
    );
    issue_request(
      12'h106, 1'b0,
      NPU_DTYPE_INT16, NPU_DTYPE_INT8, 4'b1010, 88
    );
    issue_request(
      12'h807, 1'b1,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4, 4'b0000, 96
    );
    issue_request(
      12'h808, 1'b1,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16, 4'b0101, 104
    );
    issue_request(
      12'h809, 1'b1,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8, 4'b0001, 112
    );
    issue_request(
      12'h80a, 1'b1,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8, 4'b0100, 120
    );
    issue_request(
      12'h80b, 1'b1,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4, 4'b0010, 128
    );
    insert_bubbles(3);

    for (random_index = 0;
         random_index < 320;
         random_index++) begin
      random_state =
        random_state * 32'd1_664_525 +
        32'd1_013_904_223;
      random_elementwise = random_state[3];
      case (random_state[2:0])
        3'd0: begin
          random_dtype_a = NPU_DTYPE_INT16;
          random_dtype_b = NPU_DTYPE_INT16;
        end
        3'd1: begin
          random_dtype_a = NPU_DTYPE_INT8;
          random_dtype_b = NPU_DTYPE_INT8;
        end
        3'd2: begin
          random_dtype_a = NPU_DTYPE_INT4;
          random_dtype_b = NPU_DTYPE_INT4;
        end
        3'd3: begin
          random_dtype_a = NPU_DTYPE_INT8;
          random_dtype_b = NPU_DTYPE_INT4;
        end
        3'd4: begin
          random_dtype_a = NPU_DTYPE_INT4;
          random_dtype_b = NPU_DTYPE_INT8;
        end
        3'd5: begin
          random_dtype_a = NPU_DTYPE_INT32;
          random_dtype_b = NPU_DTYPE_INT8;
        end
        3'd6: begin
          random_dtype_a = NPU_DTYPE_INT16;
          random_dtype_b = NPU_DTYPE_INT4;
        end
        default: begin
          random_dtype_a = NPU_DTYPE_INT8;
          random_dtype_b = NPU_DTYPE_INT16;
        end
      endcase

      random_group_enable = random_state[7:4];
      if (random_elementwise) begin
        case ({random_dtype_a, random_dtype_b})
          {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
            random_group_enable =
              random_state[7:4] == 4'd0
                ? 4'b0001 : random_state[7:4];
          {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:
            random_group_enable =
              random_state[9]
                ? 4'b0100
                : {2'b00,
                   random_state[5:4] == 2'd0
                     ? 2'b01 : random_state[5:4]};
          {NPU_DTYPE_INT4, NPU_DTYPE_INT4},
          {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
          {NPU_DTYPE_INT4, NPU_DTYPE_INT8}:
            random_group_enable =
              random_state[9] ? 4'b0010 : 4'b0001;
          default:
            random_group_enable = 4'b0001;
        endcase
      end

      issue_request(
        CLIENT_TAG_W'(12'h200 + random_index),
        random_elementwise,
        random_dtype_a,
        random_dtype_b,
        random_group_enable,
        integer'(random_state)
      );

      random_state =
        random_state * 32'd1_664_525 +
        32'd1_013_904_223;
      case (random_state[5:4])
        2'd0: insert_bubbles(1);
        2'd1: insert_bubbles(2);
        default: begin end
      endcase
    end

    @(negedge clk);
    req_valid = 1'b0;

    timeout = 0;
    while (response_count != request_count && timeout < 80) begin
      @(negedge clk);
      timeout++;
    end
    if (response_count != request_count)
      $fatal(
        1, "response timeout got=%0d expected=%0d",
        response_count, request_count
      );

    $display(
      "tb_npu_shared_mac_pe_array PASS requests=%0d",
      request_count
    );
    $finish;
  end

endmodule
