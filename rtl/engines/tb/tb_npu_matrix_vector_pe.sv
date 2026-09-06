`timescale 1ns/1ps
module tb_npu_matrix_vector_pe;
  import npu_engine_pkg::*;

  localparam integer TASK_COUNT = 20000;
  logic clk;
  logic reset_n;
  logic clear;
  logic load;
  logic signed [47:0] load_value;
  logic step_valid;
  logic [1:0] dtype;
  logic [3:0] lane_mask;
  logic [15:0] operand_a;
  logic [15:0] operand_b;
  logic signed [47:0] accum;
  logic products_valid;
  logic [127:0] products;
  logic [127:0] expected_products;
  logic pending;
  logic signed [47:0] expected;
  integer unsigned random_state;
  logic [31:0] random_word;
  integer signed lhs;
  integer signed rhs;

  npu_matrix_vector_pe dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .clear_i(clear),
    .load_i(load),
    .load_value_i(load_value),
    .step_valid_i(step_valid),
    .dtype_i(dtype),
    .lane_mask_i(lane_mask),
    .operand_a_i(operand_a),
    .operand_b_i(operand_b),
    .accum_o(accum),
    .products_valid_o(products_valid),
    .products_o(products),
    .pending_o(pending)
  );

  always #5 clk = ~clk;

  task automatic issue_and_account;
    integer lane_count;
    begin
      lane_count = dtype == NPU_DTYPE_INT4 ? 4 :
                   dtype == NPU_DTYPE_INT8 ? 2 : 1;
      expected_products = 128'd0;
      for (integer lane = 0; lane < lane_count; lane = lane + 1) begin
        if (lane_mask[lane]) begin
          if (dtype == NPU_DTYPE_INT4) begin
            lhs = $signed({
              {28{operand_a[lane * 4 + 3]}},
              operand_a[lane * 4 +: 4]
            });
            rhs = $signed({
              {28{operand_b[lane * 4 + 3]}},
              operand_b[lane * 4 +: 4]
            });
          end else if (dtype == NPU_DTYPE_INT8) begin
            lhs = $signed({
              {24{operand_a[lane * 8 + 7]}},
              operand_a[lane * 8 +: 8]
            });
            rhs = $signed({
              {24{operand_b[lane * 8 + 7]}},
              operand_b[lane * 8 +: 8]
            });
          end else begin
            lhs = $signed({{16{operand_a[15]}}, operand_a});
            rhs = $signed({{16{operand_b[15]}}, operand_b});
          end
          expected = expected + lhs * rhs;
          expected_products[lane * 32 +: 32] = 32'(lhs * rhs);
        end
      end
      step_valid = 1'b1;
      @(posedge clk);
      #1;
      if (!products_valid || products !== expected_products) begin
        $fatal(1, "matrix_vector_pe product mismatch dtype=%0d got=%h expected=%h",
          dtype, products, expected_products);
      end
      @(negedge clk);
      step_valid = 1'b0;
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    clear = 1'b0;
    load = 1'b0;
    load_value = 48'sd0;
    step_valid = 1'b0;
    dtype = NPU_DTYPE_INT4;
    lane_mask = 4'd0;
    operand_a = 16'd0;
    operand_b = 16'd0;
    random_state = 32'h72e1_09a5;
    repeat (4) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;

    for (integer task_index = 0; task_index < TASK_COUNT;
         task_index = task_index + 1) begin
      dtype = task_index % 3 == 0 ? NPU_DTYPE_INT4 :
              task_index % 3 == 1 ? NPU_DTYPE_INT8 : NPU_DTYPE_INT16;
      random_word = $urandom(random_state);
      load_value = $signed({{16{random_word[31]}}, random_word});
      expected = load_value;
      clear = 1'b1;
      @(posedge clk);
      #1;
      @(negedge clk);
      clear = 1'b0;
      load = 1'b1;
      @(posedge clk);
      #1;
      @(negedge clk);
      load = 1'b0;

      for (integer step = 0; step < 1 + (task_index % 7);
           step = step + 1) begin
        random_word = $urandom(random_state);
        operand_a = random_word[15:0];
        random_word = $urandom(random_state);
        operand_b = random_word[15:0];
        random_word = $urandom(random_state);
        lane_mask = random_word[3:0];
        if (dtype == NPU_DTYPE_INT16) begin
          lane_mask[3:1] = 3'd0;
        end else if (dtype == NPU_DTYPE_INT8) begin
          lane_mask[3:2] = 2'd0;
        end
        if (task_index % 127 == 0) begin
          operand_a = dtype == NPU_DTYPE_INT4 ? 16'h8888 :
                      dtype == NPU_DTYPE_INT8 ? 16'h8080 : 16'h8000;
          operand_b = dtype == NPU_DTYPE_INT4 ? 16'h7777 :
                      dtype == NPU_DTYPE_INT8 ? 16'h7f7f : 16'h7fff;
          lane_mask = dtype == NPU_DTYPE_INT4 ? 4'hf :
                      dtype == NPU_DTYPE_INT8 ? 4'h3 : 4'h1;
        end
        issue_and_account();
        if ((step + task_index) % 5 == 0) begin
          @(posedge clk);
          #1;
          @(negedge clk);
        end
      end

      while (pending) begin
        @(posedge clk);
        #1;
        @(negedge clk);
      end
      if (accum !== expected) begin
        $fatal(1, "matrix_vector_pe mismatch task=%0d dtype=%0d got=%0d expected=%0d",
          task_index, dtype, accum, expected);
      end
    end
    $display("NPU_MATRIX_VECTOR_PE_PASS tasks=%0d", TASK_COUNT);
    $finish;
  end
endmodule
