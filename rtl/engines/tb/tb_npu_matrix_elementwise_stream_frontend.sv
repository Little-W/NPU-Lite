module tb_npu_matrix_elementwise_stream_frontend #(
  parameter int unsigned MATRIX_ROWS = 16
);
  import npu_engine_pkg::*;

  localparam int unsigned TOKEN_W = MATRIX_ROWS * 64;
  localparam int unsigned TOKEN_BYTES = TOKEN_W / 8;

  localparam logic [2:0] SOURCE_SRC0 = 3'd0;
  localparam logic [2:0] SOURCE_SRC1 = 3'd1;
  localparam logic [2:0] SOURCE_PRED = 3'd3;

  logic clk, reset_n, clear;
  logic cfg_valid, cfg_ready, cfg_matrix;
  logic [7:0] cfg_opcode;
  logic [1:0] cfg_src_dtype, cfg_dst_dtype;
  logic [2:0] cfg_compare_mode;
  logic [1:0] cfg_overflow_mode;
  logic signed [31:0] cfg_scalar0, cfg_scalar1;

  logic read_valid, read_ready;
  logic [2:0] read_source_id;
  logic [2:0] read_phase;
  logic [TOKEN_W-1:0] read_data;
  logic [TOKEN_BYTES-1:0] read_byte_mask;
  logic [8:0] read_element_count;
  logic read_last;

  logic matrix_req_valid, matrix_req_ready;
  logic [7:0] matrix_req_opcode;
  logic [1:0] matrix_req_src_dtype, matrix_req_dst_dtype;
  logic [2:0] matrix_req_source_id;
  logic [2:0] matrix_req_phase;
  logic [TOKEN_W-1:0] matrix_req_data;
  logic [TOKEN_BYTES-1:0] matrix_req_byte_mask;
  logic [8:0] matrix_req_element_count;
  logic matrix_req_last;
  logic matrix_rsp_valid, matrix_rsp_ready;
  logic [TOKEN_W-1:0] matrix_rsp_data;
  logic [TOKEN_BYTES-1:0] matrix_rsp_byte_mask;
  logic [8:0] matrix_rsp_element_count;
  logic matrix_rsp_last, matrix_rsp_fault;

  logic write_valid, write_ready;
  logic [TOKEN_W-1:0] write_data;
  logic [TOKEN_BYTES-1:0] write_byte_mask;
  logic [8:0] write_element_count;
  logic write_last, write_fault, busy;

  logic matrix_pipe_valid_q;
  logic [TOKEN_W-1:0] matrix_pipe_data_q;
  logic [TOKEN_BYTES-1:0] matrix_pipe_mask_q;
  logic [8:0] matrix_pipe_count_q;
  logic matrix_pipe_last_q;
  integer cycle_q;
  integer matrix_request_count_q;

  always #5 clk = ~clk;

  npu_matrix_elementwise_stream_frontend #(
    .MATRIX_ROWS(MATRIX_ROWS), .READ_TOKEN_W(TOKEN_W)
  ) dut (
    .clk_i(clk), .reset_n(reset_n), .clear_i(clear),
    .cfg_valid_i(cfg_valid), .cfg_ready_o(cfg_ready),
    .cfg_matrix_i(cfg_matrix), .cfg_opcode_i(cfg_opcode),
    .cfg_src_dtype_i(cfg_src_dtype), .cfg_dst_dtype_i(cfg_dst_dtype),
    .cfg_compare_mode_i(cfg_compare_mode),
    .cfg_overflow_mode_i(cfg_overflow_mode),
    .cfg_scalar0_i(cfg_scalar0), .cfg_scalar1_i(cfg_scalar1),
    .wide_read_valid_i(read_valid), .wide_read_ready_o(read_ready),
    .wide_read_source_id_i(read_source_id),
    .wide_read_phase_i(read_phase),
    .wide_read_data_i(read_data),
    .wide_read_byte_mask_i(read_byte_mask),
    .wide_read_element_count_i(read_element_count),
    .wide_read_last_i(read_last),
    .matrix_req_valid_o(matrix_req_valid),
    .matrix_req_ready_i(matrix_req_ready),
    .matrix_req_opcode_o(matrix_req_opcode),
    .matrix_req_src_dtype_o(matrix_req_src_dtype),
    .matrix_req_dst_dtype_o(matrix_req_dst_dtype),
    .matrix_req_source_id_o(matrix_req_source_id),
    .matrix_req_phase_o(matrix_req_phase),
    .matrix_req_data_o(matrix_req_data),
    .matrix_req_byte_mask_o(matrix_req_byte_mask),
    .matrix_req_element_count_o(matrix_req_element_count),
    .matrix_req_last_o(matrix_req_last),
    .matrix_rsp_valid_i(matrix_rsp_valid),
    .matrix_rsp_ready_o(matrix_rsp_ready),
    .matrix_rsp_data_i(matrix_rsp_data),
    .matrix_rsp_byte_mask_i(matrix_rsp_byte_mask),
    .matrix_rsp_element_count_i(matrix_rsp_element_count),
    .matrix_rsp_last_i(matrix_rsp_last),
    .matrix_rsp_fault_i(matrix_rsp_fault),
    .wide_write_valid_o(write_valid), .wide_write_ready_i(write_ready),
    .wide_write_data_o(write_data),
    .wide_write_byte_mask_o(write_byte_mask),
    .wide_write_element_count_o(write_element_count),
    .wide_write_last_o(write_last), .wide_write_fault_o(write_fault),
    .busy_o(busy)
  );

  assign matrix_req_ready = !matrix_pipe_valid_q || matrix_rsp_ready;
  assign matrix_rsp_valid = matrix_pipe_valid_q;
  assign matrix_rsp_data = matrix_pipe_data_q;
  assign matrix_rsp_byte_mask = matrix_pipe_mask_q;
  assign matrix_rsp_element_count = matrix_pipe_count_q;
  assign matrix_rsp_last = matrix_pipe_last_q;
  assign matrix_rsp_fault = 1'b0;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_q <= 0;
      matrix_pipe_valid_q <= 1'b0;
      matrix_request_count_q <= 0;
    end else begin
      cycle_q <= cycle_q + 1;
      if (matrix_req_ready) begin
        matrix_pipe_valid_q <= matrix_req_valid;
        if (matrix_req_valid) begin
          if (matrix_req_opcode != NPU_VECTOR_MUL ||
              matrix_req_src_dtype != NPU_DTYPE_INT4 ||
              matrix_req_dst_dtype != NPU_DTYPE_INT32 ||
              matrix_req_source_id != SOURCE_SRC1 ||
              matrix_req_phase != 3'd1)
            $fatal(1, "matrix request metadata mismatch");
          matrix_pipe_data_q <= matrix_req_data ^ {TOKEN_W{1'b1}};
          matrix_pipe_mask_q <= matrix_req_byte_mask;
          matrix_pipe_count_q <= matrix_req_element_count;
          matrix_pipe_last_q <= matrix_req_last;
          matrix_request_count_q <= matrix_request_count_q + 1;
        end
      end
    end
  end

  task automatic configure(
    input logic matrix_mode,
    input logic [7:0] opcode_value,
    input logic [1:0] src_dtype_value,
    input logic [1:0] dst_dtype_value
  );
    begin
      while (!cfg_ready) @(negedge clk);
      cfg_matrix = matrix_mode;
      cfg_opcode = opcode_value;
      cfg_src_dtype = src_dtype_value;
      cfg_dst_dtype = dst_dtype_value;
      cfg_compare_mode = 3'd2;
      cfg_overflow_mode = 2'd0;
      cfg_scalar0 = -32'sd5;
      cfg_scalar1 = 32'sd5;
      cfg_valid = 1'b1;
      @(negedge clk);
      cfg_valid = 1'b0;
    end
  endtask

  task automatic send_token(
    input logic [2:0] source_value,
    input logic [2:0] phase_value,
    input logic [TOKEN_W-1:0] data_value,
    input logic [TOKEN_BYTES-1:0] mask_value,
    input logic [8:0] count_value,
    input logic last_value,
    output integer accept_cycle
  );
    begin
      @(negedge clk);
      read_source_id = source_value;
      read_phase = phase_value;
      read_data = data_value;
      read_byte_mask = mask_value;
      read_element_count = count_value;
      read_last = last_value;
      read_valid = 1'b1;
      @(posedge clk);
      while (!read_ready) @(posedge clk);
      accept_cycle = cycle_q + 1;
      @(negedge clk);
      read_valid = 1'b0;
    end
  endtask

  task automatic build_add_vectors(
    input logic [1:0] dtype_value,
    input integer count_value,
    output logic [TOKEN_W-1:0] a_value,
    output logic [TOKEN_W-1:0] b_value,
    output logic [TOKEN_W-1:0] expected_value
  );
    integer av, bv, rv;
    begin
      a_value = '0;
      b_value = '0;
      expected_value = '0;
      for (integer elem = 0; elem < count_value; elem = elem + 1) begin
        case (dtype_value)
          NPU_DTYPE_INT4: begin
            av = elem % 5 - 2;
            bv = elem % 3 - 1;
            rv = av + bv;
            a_value[elem * 4 +: 4] = 4'(av);
            b_value[elem * 4 +: 4] = 4'(bv);
            expected_value[elem * 4 +: 4] = 4'(rv);
          end
          NPU_DTYPE_INT8: begin
            av = elem % 31 - 15;
            bv = elem % 7 - 3;
            rv = av + bv;
            a_value[elem * 8 +: 8] = 8'(av);
            b_value[elem * 8 +: 8] = 8'(bv);
            expected_value[elem * 8 +: 8] = 8'(rv);
          end
          NPU_DTYPE_INT16: begin
            av = elem * 17 - 500;
            bv = elem * 3 - 40;
            rv = av + bv;
            a_value[elem * 16 +: 16] = 16'(av);
            b_value[elem * 16 +: 16] = 16'(bv);
            expected_value[elem * 16 +: 16] = 16'(rv);
          end
          default: begin
            av = elem * 10003 - 80000;
            bv = elem * 31 - 300;
            rv = av + bv;
            a_value[elem * 32 +: 32] = 32'(av);
            b_value[elem * 32 +: 32] = 32'(bv);
            expected_value[elem * 32 +: 32] = 32'(rv);
          end
        endcase
      end
    end
  endtask

  task automatic run_full_add(
    input logic [1:0] dtype_value,
    input integer count_value,
    input integer compute_cycles
  );
    logic [TOKEN_W-1:0] a_value, b_value, expected_value;
    integer a_cycle, b_cycle, output_cycle;
    begin
      build_add_vectors(dtype_value, count_value, a_value, b_value,
                        expected_value);
      configure(1'b0, NPU_VECTOR_ADD, dtype_value, dtype_value);
      send_token(SOURCE_SRC0, 3'd0, a_value, {TOKEN_BYTES{1'b1}},
                 9'(count_value),
                 1'b1, a_cycle);
      send_token(SOURCE_SRC1, 3'd0, b_value, {TOKEN_BYTES{1'b1}},
                 9'(count_value),
                 1'b1, b_cycle);
      while (!write_valid) @(negedge clk);
      output_cycle = cycle_q;
      if (output_cycle - b_cycle != compute_cycles + 2)
        $fatal(1, "dtype %0d latency %0d expected %0d",
               dtype_value, output_cycle - b_cycle, compute_cycles + 2);
      if (write_fault || !write_last ||
          write_element_count != 9'(count_value) ||
          write_byte_mask != {TOKEN_BYTES{1'b1}} ||
          write_data != expected_value)
        $fatal(1, "dtype %0d full-token result mismatch", dtype_value);
      write_ready = 1'b1;
      @(negedge clk);
      write_ready = 1'b0;
      while (!cfg_ready) @(negedge clk);
      $display("ADD dtype=%0d elements=%0d compute=%0d A-to-valid=%0d B-to-valid=%0d",
               dtype_value, count_value, compute_cycles,
               output_cycle - a_cycle, output_cycle - b_cycle);
    end
  endtask

  task automatic run_int4_odd_tail;
    localparam integer ODD_TAIL_COUNT = TOKEN_W / 8 + 1;
    localparam integer ODD_TAIL_BYTES = (ODD_TAIL_COUNT + 1) / 2;
    logic [TOKEN_W-1:0] a_value, b_value, expected_value;
    logic [TOKEN_W-1:0] held_data;
    logic [TOKEN_BYTES-1:0] tail_mask;
    integer a_cycle, b_cycle;
    begin
      tail_mask = '0;
      for (integer byte_index = 0; byte_index < ODD_TAIL_BYTES;
           byte_index = byte_index + 1)
        tail_mask[byte_index] = 1'b1;
      build_add_vectors(NPU_DTYPE_INT4, ODD_TAIL_COUNT,
                        a_value, b_value,
                        expected_value);
      configure(1'b0, NPU_VECTOR_ADD, NPU_DTYPE_INT4,
                NPU_DTYPE_INT4);
      send_token(SOURCE_SRC0, 3'd0, a_value, tail_mask,
                 9'(ODD_TAIL_COUNT), 1'b1, a_cycle);
      send_token(SOURCE_SRC1, 3'd0, b_value, tail_mask,
                 9'(ODD_TAIL_COUNT), 1'b1, b_cycle);
      while (!write_valid) @(negedge clk);
      held_data = write_data;
      repeat (3) begin
        @(posedge clk);
        if (!write_valid || write_data != held_data)
          $fatal(1, "wide write changed under backpressure");
      end
      if (write_fault || write_element_count != 9'(ODD_TAIL_COUNT) ||
          write_byte_mask != tail_mask || write_data != expected_value ||
          write_data[ODD_TAIL_COUNT * 4 +: 4] != 4'd0)
        $fatal(1, "INT4 odd-tail packing/mask mismatch");
      @(negedge clk);
      write_ready = 1'b1;
      @(negedge clk);
      write_ready = 1'b0;
      while (!cfg_ready) @(negedge clk);
      if (b_cycle <= a_cycle)
        $fatal(1, "INT4 odd-tail source ordering mismatch");
    end
  endtask

  task automatic run_matrix_route;
    localparam integer MATRIX_RESULTS_PER_TOKEN = TOKEN_W / 32;
    logic [TOKEN_W-1:0] value;
    integer accept_cycle;
    begin
      value = '0;
      value[31:0] = 32'h1234_5678;
      configure(1'b1, NPU_VECTOR_MUL, NPU_DTYPE_INT4,
                NPU_DTYPE_INT32);
      send_token(SOURCE_SRC1, 3'd1, value, {TOKEN_BYTES{1'b1}},
                 9'(MATRIX_RESULTS_PER_TOKEN), 1'b1, accept_cycle);
      while (!write_valid) @(negedge clk);
      if (write_fault || !write_last ||
          write_element_count != 9'(MATRIX_RESULTS_PER_TOKEN) ||
          write_byte_mask != {TOKEN_BYTES{1'b1}} ||
          write_data != (value ^ {TOKEN_W{1'b1}}))
        $fatal(1, "matrix route response mismatch");
      write_ready = 1'b1;
      @(negedge clk);
      write_ready = 1'b0;
      while (!cfg_ready) @(negedge clk);
      if (cycle_q <= accept_cycle)
        $fatal(1, "matrix response completed before request acceptance");
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    clear = 1'b0;
    cfg_valid = 1'b0;
    cfg_matrix = 1'b0;
    cfg_opcode = NPU_VECTOR_ADD;
    cfg_src_dtype = NPU_DTYPE_INT8;
    cfg_dst_dtype = NPU_DTYPE_INT8;
    cfg_compare_mode = 3'd0;
    cfg_overflow_mode = 2'd0;
    cfg_scalar0 = 32'sd0;
    cfg_scalar1 = 32'sd0;
    read_valid = 1'b0;
    read_source_id = SOURCE_SRC0;
    read_phase = 3'd0;
    read_data = '0;
    read_byte_mask = '0;
    read_element_count = 9'd0;
    read_last = 1'b0;
    write_ready = 1'b0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    run_full_add(NPU_DTYPE_INT4, TOKEN_W / 4, 8);
    run_full_add(NPU_DTYPE_INT8, TOKEN_W / 8, 4);
    run_full_add(NPU_DTYPE_INT16, TOKEN_W / 16, 2);
    run_full_add(NPU_DTYPE_INT32, TOKEN_W / 32, 1);
    run_int4_odd_tail();
    run_matrix_route();

    if (matrix_request_count_q != 1 || busy)
      $fatal(1, "final status mismatch matrix_requests=%0d busy=%0b",
             matrix_request_count_q, busy);
    $display("tb_npu_matrix_elementwise_stream_frontend PASS rows=%0d token_bits=%0d lanes=%0d",
             MATRIX_ROWS, TOKEN_W, MATRIX_ROWS * 2);
    $finish;
  end

  initial begin
    #100us;
    $fatal(1, "global timeout");
  end
endmodule
