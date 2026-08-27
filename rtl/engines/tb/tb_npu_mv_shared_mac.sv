`timescale 1ns/1ps

module tb_npu_mv_shared_mac;

  import npu_engine_pkg::*;

  localparam int unsigned EXPECTED_DEPTH = 64;
  localparam int unsigned BASE_MUL_ROWS = 8;
  localparam int unsigned BASE_MUL_COLS = 8;

  logic clk_i;
  logic reset_n;

  logic matrix_req_valid_i;
  logic matrix_req_ready_o;
  logic [10:0] matrix_req_tag_i;
  logic matrix_req_elementwise_i;
  logic [1:0] matrix_req_dtype_a_i;
  logic [1:0] matrix_req_dtype_b_i;
  logic [3:0] matrix_req_group_enable_i;
  logic [255:0] matrix_req_operand_a_i;
  logic [255:0] matrix_req_operand_b_i;
  logic matrix_rsp_valid_o;
  logic [10:0] matrix_rsp_tag_o;
  logic matrix_rsp_elementwise_o;
  logic [1:0] matrix_rsp_dtype_a_o;
  logic [1:0] matrix_rsp_dtype_b_o;
  logic [3:0] matrix_rsp_group_enable_o;
  logic matrix_rsp_pair_valid_o;
  logic matrix_rsp_error_o;
  logic [255:0] matrix_rsp_dot_contributions_o;
  logic [4:0] matrix_rsp_element_count_o;
  logic [511:0] matrix_rsp_elements_o;

  logic vector_req_valid_i;
  logic vector_req_ready_o;
  logic [10:0] vector_req_tag_i;
  logic vector_req_elementwise_i;
  logic [1:0] vector_req_dtype_a_i;
  logic [1:0] vector_req_dtype_b_i;
  logic [3:0] vector_req_group_enable_i;
  logic [255:0] vector_req_operand_a_i;
  logic [255:0] vector_req_operand_b_i;
  logic vector_rsp_valid_o;
  logic [10:0] vector_rsp_tag_o;
  logic vector_rsp_elementwise_o;
  logic [1:0] vector_rsp_dtype_a_o;
  logic [1:0] vector_rsp_dtype_b_o;
  logic [3:0] vector_rsp_group_enable_o;
  logic vector_rsp_pair_valid_o;
  logic vector_rsp_error_o;
  logic [255:0] vector_rsp_dot_contributions_o;
  logic [4:0] vector_rsp_element_count_o;
  logic [511:0] vector_rsp_elements_o;

  logic [31:0] matrix_grant_count_o;
  logic [31:0] vector_grant_count_o;
  logic [31:0] matrix_wait_cycle_count_o;
  logic [31:0] vector_wait_cycle_count_o;
  logic [31:0] request_conflict_cycle_count_o;
  logic [31:0] pe_idle_cycle_count_o;

  logic expected_owner [0:EXPECTED_DEPTH-1];
  logic [10:0] expected_tag [0:EXPECTED_DEPTH-1];
  integer expected_head;
  integer expected_tail;
  integer response_count;
  logic scoreboard_enable;

  npu_mv_shared_mac #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) dut (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .matrix_req_valid_i(matrix_req_valid_i),
    .matrix_req_ready_o(matrix_req_ready_o),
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
    .vector_req_valid_i(vector_req_valid_i),
    .vector_req_ready_o(vector_req_ready_o),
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
    .vector_rsp_elements_o(vector_rsp_elements_o),
    .matrix_grant_count_o(matrix_grant_count_o),
    .vector_grant_count_o(vector_grant_count_o),
    .matrix_wait_cycle_count_o(matrix_wait_cycle_count_o),
    .vector_wait_cycle_count_o(vector_wait_cycle_count_o),
    .request_conflict_cycle_count_o(
      request_conflict_cycle_count_o
    ),
    .pe_idle_cycle_count_o(pe_idle_cycle_count_o)
  );

  initial clk_i = 1'b0;
  always #5 clk_i = ~clk_i;

  initial begin : check_array_parameter_forwarding
    if (dut.GROUP_COUNT != 4 || dut.GROUP_OPERAND_W != 256)
      $fatal(1, "8x8 shared MAC integration dimensions are incorrect");
    if (dut.u_datapath.u_shared_pe_array.GROUP_COUNT !=
        dut.GROUP_COUNT)
      $fatal(1, "Group count did not reach the PE array");
    if (dut.u_datapath.u_shared_pe_array.GROUP_OPERAND_W !=
        dut.GROUP_OPERAND_W)
      $fatal(1, "Operand width did not reach the PE array");
  end

  task automatic record_accept(
    input logic owner,
    input logic [10:0] tag
  );
    begin
      if (expected_tail >= EXPECTED_DEPTH)
        $fatal(1, "Expected response storage overflow");
      expected_owner[expected_tail] <= owner;
      expected_tag[expected_tail] <= tag;
      expected_tail <= expected_tail + 1;
    end
  endtask

  always @(posedge clk_i) begin
    if (scoreboard_enable) begin
      if (matrix_req_valid_i && matrix_req_ready_o)
        record_accept(1'b0, matrix_req_tag_i);
      if (vector_req_valid_i && vector_req_ready_o)
        record_accept(1'b1, vector_req_tag_i);
    end
  end

  task automatic check_element_results(
    input logic [511:0] elements,
    input logic [4:0] element_count
  );
    begin
      if (element_count != 5'd4)
        $fatal(1, "Element count mismatch: %0d", element_count);
      for (integer lane = 0; lane < 4; lane++)
        if ($signed(elements[lane * 32 +: 32]) != 32'sd2)
          $fatal(
            1,
            "Element %0d mismatch: %0d",
            lane,
            $signed(elements[lane * 32 +: 32])
          );
    end
  endtask

  always @(negedge clk_i) begin
    logic response_owner;
    logic [10:0] response_tag;
    if (
      scoreboard_enable &&
      (matrix_rsp_valid_o || vector_rsp_valid_o)
    ) begin
      if (matrix_rsp_valid_o && vector_rsp_valid_o)
        $fatal(1, "One PE response reached both clients");
      if (expected_head >= expected_tail)
        $fatal(1, "Unexpected PE response");
      response_owner = vector_rsp_valid_o;
      response_tag =
        vector_rsp_valid_o ? vector_rsp_tag_o : matrix_rsp_tag_o;
      if (
        response_owner !== expected_owner[expected_head] ||
        response_tag !== expected_tag[expected_head]
      )
        $fatal(
          1,
          "Response order mismatch owner/tag=%0d/%0d expected=%0d/%0d",
          response_owner,
          response_tag,
          expected_owner[expected_head],
          expected_tag[expected_head]
        );

      if (vector_rsp_valid_o) begin
        if (
          !vector_rsp_elementwise_o ||
          vector_rsp_dtype_a_o != NPU_DTYPE_INT8 ||
          vector_rsp_dtype_b_o != NPU_DTYPE_INT8 ||
          vector_rsp_group_enable_o != 4'b0001 ||
          !vector_rsp_pair_valid_o ||
          vector_rsp_error_o
        )
          $fatal(1, "Vector response metadata mismatch");
        check_element_results(
          vector_rsp_elements_o,
          vector_rsp_element_count_o
        );
      end else begin
        if (
          !matrix_rsp_elementwise_o ||
          matrix_rsp_dtype_a_o != NPU_DTYPE_INT8 ||
          matrix_rsp_dtype_b_o != NPU_DTYPE_INT8 ||
          matrix_rsp_group_enable_o != 4'b0001 ||
          !matrix_rsp_pair_valid_o ||
          matrix_rsp_error_o
        )
          $fatal(1, "Matrix response metadata mismatch");
        check_element_results(
          matrix_rsp_elements_o,
          matrix_rsp_element_count_o
        );
      end

      expected_head <= expected_head + 1;
      response_count <= response_count + 1;
    end
  end

  task automatic drive_conflicts(input integer cycles);
    logic matrix_accepted;
    logic vector_accepted;
    begin
      @(negedge clk_i);
      matrix_req_valid_i = 1'b1;
      vector_req_valid_i = 1'b1;
      for (integer cycle = 0; cycle < cycles; cycle++) begin
        @(posedge clk_i);
        matrix_accepted = matrix_req_ready_o;
        vector_accepted = vector_req_ready_o;
        @(negedge clk_i);
        if (matrix_accepted)
          matrix_req_tag_i = matrix_req_tag_i + 1'b1;
        if (vector_accepted)
          vector_req_tag_i = vector_req_tag_i + 1'b1;
      end
      matrix_req_valid_i = 1'b0;
      vector_req_valid_i = 1'b0;
    end
  endtask

  task automatic drive_one_owner(
    input logic owner,
    input integer cycles
  );
    logic matrix_accepted;
    logic vector_accepted;
    begin
      @(negedge clk_i);
      matrix_req_valid_i = !owner;
      vector_req_valid_i = owner;
      for (integer cycle = 0; cycle < cycles; cycle++) begin
        @(posedge clk_i);
        matrix_accepted = matrix_req_ready_o;
        vector_accepted = vector_req_ready_o;
        @(negedge clk_i);
        if (matrix_accepted)
          matrix_req_tag_i = matrix_req_tag_i + 1'b1;
        if (vector_accepted)
          vector_req_tag_i = vector_req_tag_i + 1'b1;
      end
      matrix_req_valid_i = 1'b0;
      vector_req_valid_i = 1'b0;
    end
  endtask

  initial begin
    reset_n = 1'b0;
    matrix_req_valid_i = 1'b0;
    matrix_req_tag_i = 11'd0;
    matrix_req_elementwise_i = 1'b1;
    matrix_req_dtype_a_i = NPU_DTYPE_INT8;
    matrix_req_dtype_b_i = NPU_DTYPE_INT8;
    matrix_req_group_enable_i = 4'b0001;
    matrix_req_operand_a_i = {32{8'h01}};
    matrix_req_operand_b_i = {32{8'h02}};
    vector_req_valid_i = 1'b0;
    vector_req_tag_i = 11'd100;
    vector_req_elementwise_i = 1'b1;
    vector_req_dtype_a_i = NPU_DTYPE_INT8;
    vector_req_dtype_b_i = NPU_DTYPE_INT8;
    vector_req_group_enable_i = 4'b0001;
    vector_req_operand_a_i = {32{8'h01}};
    vector_req_operand_b_i = {32{8'h02}};
    expected_head = 0;
    expected_tail = 0;
    response_count = 0;
    scoreboard_enable = 1'b0;

    repeat (4) @(posedge clk_i);
    @(negedge clk_i);
    reset_n = 1'b1;
    scoreboard_enable = 1'b1;

    drive_conflicts(8);
    drive_one_owner(1'b0, 4);
    repeat (2) @(negedge clk_i);
    drive_one_owner(1'b1, 4);

    while (response_count != 16)
      @(negedge clk_i);

    if (matrix_grant_count_o != 32'd8)
      $fatal(
        1,
        "Matrix grant count mismatch: %0d",
        matrix_grant_count_o
      );
    if (vector_grant_count_o != 32'd8)
      $fatal(
        1,
        "Vector grant count mismatch: %0d",
        vector_grant_count_o
      );
    if (request_conflict_cycle_count_o != 32'd8)
      $fatal(
        1,
        "Conflict count mismatch: %0d",
        request_conflict_cycle_count_o
      );
    if (
      matrix_wait_cycle_count_o != 32'd4 ||
      vector_wait_cycle_count_o != 32'd4
    )
      $fatal(
        1,
        "Wait counts mismatch Matrix=%0d Vector=%0d",
        matrix_wait_cycle_count_o,
        vector_wait_cycle_count_o
      );
    if (pe_idle_cycle_count_o == 0)
      $fatal(1, "PE idle counter did not observe inserted bubbles");

    $display(
      "MV shared MAC PASS Matrix=%0d Vector=%0d conflicts=%0d idle=%0d",
      matrix_grant_count_o,
      vector_grant_count_o,
      request_conflict_cycle_count_o,
      pe_idle_cycle_count_o
    );
    $finish;
  end

  wire unused_dot_outputs = ^{
    matrix_rsp_dot_contributions_o,
    vector_rsp_dot_contributions_o
  };

  initial begin
    #10000;
    $fatal(1, "Timeout");
  end

endmodule
