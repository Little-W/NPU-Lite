`timescale 1ns/1ps

module tb_npu_matrix_psum_pipeline;

  import npu_engine_pkg::*;

  logic clk;
  logic reset_n;
  logic clear;
  logic block_start;
  logic [1:0] block_dtype;
  logic request_slot_ready;
  logic request_accept;
  logic [10:0] request_tag;
  logic request_last_step;
  logic response_valid;
  logic [10:0] response_tag;
  logic response_elementwise;
  logic [1:0] response_dtype_a;
  logic [1:0] response_dtype_b;
  logic [3:0] response_group_enable;
  logic response_pair_valid;
  logic response_error;
  logic [255:0] response_contributions;
  logic response_update;
  logic pipeline_error;
  logic block_done;
  logic [255:0] block_sum;
  logic request_outstanding;

  npu_matrix_psum_pipeline #(
    .BASE_MUL_ROWS(8),
    .BASE_MUL_COLS(8)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .clear_i(clear),
    .block_start_i(block_start),
    .block_dtype_i(block_dtype),
    .request_slot_ready_o(request_slot_ready),
    .request_accept_i(request_accept),
    .request_tag_i(request_tag),
    .request_last_step_i(request_last_step),
    .response_valid_i(response_valid),
    .response_tag_i(response_tag),
    .response_elementwise_i(response_elementwise),
    .response_dtype_a_i(response_dtype_a),
    .response_dtype_b_i(response_dtype_b),
    .response_group_enable_i(response_group_enable),
    .response_pair_valid_i(response_pair_valid),
    .response_error_i(response_error),
    .response_contributions_i(response_contributions),
    .response_update_o(response_update),
    .response_error_o(pipeline_error),
    .block_done_o(block_done),
    .block_sum_o(block_sum),
    .request_outstanding_o(request_outstanding)
  );

  always #5 clk = ~clk;

  task automatic start_new_block(input logic [1:0] dtype);
    begin
      @(negedge clk);
      block_dtype = dtype;
      block_start = 1'b1;
      @(negedge clk);
      block_start = 1'b0;
      if (!request_slot_ready)
        $fatal(1, "new partial-sum block did not accept a request");
    end
  endtask

  task automatic issue_request(
    input logic [10:0] tag,
    input logic last_step
  );
    begin
      if (!request_slot_ready)
        $fatal(1, "request slot was not ready");
      @(negedge clk);
      request_tag = tag;
      request_last_step = last_step;
      request_accept = 1'b1;
      @(negedge clk);
      request_accept = 1'b0;
      if (!request_outstanding || request_slot_ready)
        $fatal(1, "outstanding request was not recorded");
    end
  endtask

  task automatic drive_response(
    input logic [10:0] tag,
    input logic [1:0] dtype,
    input logic [255:0] contributions,
    input logic expect_update,
    input logic expect_error,
    input logic expect_done
  );
    begin
      @(negedge clk);
      response_tag = tag;
      response_dtype_a = dtype;
      response_dtype_b = dtype;
      response_contributions = contributions;
      response_valid = 1'b1;
      #1;
      if (
        response_update != expect_update ||
        pipeline_error != expect_error ||
        block_done != expect_done
      )
        $fatal(
          1,
          "response flags update=%0b error=%0b done=%0b",
          response_update,
          pipeline_error,
          block_done
        );
      @(negedge clk);
      response_valid = 1'b0;
    end
  endtask

  function automatic logic [63:0] pack_int8_segments(
    input logic signed [31:0] lane0,
    input logic signed [31:0] lane1
  );
    return {lane1, lane0};
  endfunction

  initial begin
    logic [255:0] contribution_a;
    logic [255:0] contribution_b;

    clk = 1'b0;
    reset_n = 1'b0;
    clear = 1'b0;
    block_start = 1'b0;
    block_dtype = NPU_DTYPE_INT8;
    request_accept = 1'b0;
    request_tag = 11'd0;
    request_last_step = 1'b0;
    response_valid = 1'b0;
    response_tag = 11'd0;
    response_elementwise = 1'b0;
    response_dtype_a = NPU_DTYPE_INT8;
    response_dtype_b = NPU_DTYPE_INT8;
    response_group_enable = 4'b1111;
    response_pair_valid = 1'b1;
    response_error = 1'b0;
    response_contributions = 256'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    contribution_a = 256'd0;
    contribution_b = 256'd0;
    for (integer group = 0; group < 4; group++) begin
      contribution_a[group * 64 +: 64] =
        pack_int8_segments(32'sd10 + group, 32'sd20 + group);
      contribution_b[group * 64 +: 64] =
        pack_int8_segments(-32'sd3, 32'sd5);
    end

    start_new_block(NPU_DTYPE_INT8);
    issue_request(11'h401, 1'b0);
    drive_response(
      11'h401,
      NPU_DTYPE_INT8,
      contribution_a,
      1'b1,
      1'b0,
      1'b0
    );
    if (!request_slot_ready)
      $fatal(1, "request slot did not reopen after a response");

    issue_request(11'h402, 1'b1);
    @(negedge clk);
    response_tag = 11'h402;
    response_dtype_a = NPU_DTYPE_INT8;
    response_dtype_b = NPU_DTYPE_INT8;
    response_contributions = contribution_b;
    response_valid = 1'b1;
    #1;
    if (!response_update || pipeline_error || block_done)
      $fatal(1, "last response was not accepted");
    @(posedge clk);
    #1;
    if (!block_done)
      $fatal(1, "last response was not drained");
    for (integer group = 0; group < 4; group++) begin
      if (
        $signed(block_sum[group * 64 +: 32]) !=
          32'sd7 + group ||
        $signed(block_sum[group * 64 + 32 +: 32]) !=
          32'sd25 + group
      )
        $fatal(
          1,
          "segmented result mismatch group=%0d value=%h",
          group,
          block_sum[group * 64 +: 64]
        );
    end
    @(negedge clk);
    response_valid = 1'b0;
    if (request_outstanding || request_slot_ready)
      $fatal(1, "last response did not close the block");

    start_new_block(NPU_DTYPE_INT16);
    issue_request(11'h410, 1'b1);
    drive_response(
      11'h411,
      NPU_DTYPE_INT16,
      256'd1,
      1'b0,
      1'b1,
      1'b0
    );
    if (request_outstanding || request_slot_ready)
      $fatal(1, "tag error did not cancel the block");

    @(negedge clk);
    block_dtype = NPU_DTYPE_RESERVED;
    block_start = 1'b1;
    @(negedge clk);
    block_start = 1'b0;
    if (request_slot_ready || request_outstanding)
      $fatal(1, "reserved dtype opened a partial-sum block");

    $display("tb_npu_matrix_psum_pipeline PASS");
    $finish;
  end

endmodule
