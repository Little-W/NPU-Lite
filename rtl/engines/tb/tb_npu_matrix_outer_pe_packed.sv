`timescale 1ns/1ps

module tb_npu_matrix_outer_pe_packed;
  import npu_engine_pkg::*;

  localparam integer TEST_CYCLES = 400000;

  logic clk;
  logic reset_n;
  logic accum_clear;
  logic accum_load;
  logic signed [47:0] accum_load_value;
  logic output_shift;
  logic signed [47:0] output_shift_value;
  logic step_valid;
  logic [1:0] dtype;
  logic w4a8;
  logic w6a8;
  logic [63:0] operand_a;
  logic [63:0] operand_b;
  logic signed [47:0] accum;
  logic signed [47:0] unused_alt_accum;
  logic signed [23:0] int8_accum;
  logic signed [47:0] int16_accum;
  logic pipeline_pending;

  longint signed expected_accum;
  longint signed queued_step;
  logic model_pending;
  integer unsigned random_state;

  npu_matrix_outer_pe #(
    .PIPELINED_PRODUCT(1'b1)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .accum_clear_i(accum_clear),
    .accum_load_i(accum_load),
    .accum_control_context_i(1'b0),
    .accum_read_context_i(1'b0),
    .accum_read_alt_context_i(1'b0),
    .accum_read_third_context_i(1'b0),
    .accum_read_fourth_context_i(1'b0),
    .accum_load_value_i(accum_load_value),
    .output_shift_i(output_shift),
    .output_shift_value_i(output_shift_value),
    .step_valid_i(step_valid),
    .dtype_i(dtype),
    .w4a8_i(w4a8),
    .w6a8_i(w6a8),
    .operand_a_i(operand_a),
    .operand_b_i(operand_b),
    .accum_o(accum),
    .accum_alt_o(unused_alt_accum),
    .accum_third_o(),
    .accum_fourth_o(),
    .int8_accum_o(int8_accum),
    .int16_accum_o(int16_accum),
    .pipeline_pending_o(pipeline_pending)
  );

  always #5 clk = ~clk;

  function automatic longint signed dot_value(
    input logic [1:0] mode,
    input logic mixed_w4a8,
    input logic mixed_w6a8,
    input logic [63:0] a,
    input logic [63:0] b
  );
    integer signed av;
    integer signed bv;
    longint signed total;
    begin
      total = 0;
      case (mode)
        NPU_DTYPE_INT4: begin
          for (integer lane = 0; lane < 16; lane++) begin
            av = $signed({{28{a[lane*4+3]}}, a[lane*4 +: 4]});
            bv = $signed({{28{b[lane*4+3]}}, b[lane*4 +: 4]});
            total = total + av * bv;
          end
        end
        NPU_DTYPE_INT8: begin
          for (integer lane = 0; lane < (mixed_w4a8 ? 8 : 4); lane++) begin
            av = $signed({{24{a[lane*8+7]}}, a[lane*8 +: 8]});
            if (mixed_w4a8)
              bv = $signed({{28{b[lane*4+3]}}, b[lane*4 +: 4]});
            else if (mixed_w6a8)
              bv = $signed({{26{b[lane*8+5]}}, b[lane*8 +: 6]});
            else
              bv = $signed({{24{b[lane*8+7]}}, b[lane*8 +: 8]});
            total = total + av * bv;
          end
        end
        default: begin
          av = $signed({{16{a[15]}}, a[15:0]});
          bv = $signed({{16{b[15]}}, b[15:0]});
          total = av * bv;
        end
      endcase
      dot_value = total;
    end
  endfunction

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    accum_clear = 1'b0;
    accum_load = 1'b0;
    accum_load_value = 48'sd0;
    output_shift = 1'b0;
    output_shift_value = 48'sd0;
    step_valid = 1'b0;
    dtype = NPU_DTYPE_INT8;
    w4a8 = 1'b0;
    w6a8 = 1'b0;
    operand_a = 64'd0;
    operand_b = 64'd0;
    expected_accum = 0;
    queued_step = 0;
    model_pending = 1'b0;
    random_state = 32'h7319_a5c3;

    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    for (integer cycle = 0; cycle < TEST_CYCLES; cycle++) begin
      @(negedge clk);
      accum_clear = 1'b0;
      accum_load = 1'b0;
      output_shift = 1'b0;
      step_valid = 1'b0;
      operand_a = {$urandom(random_state), $urandom(random_state)};
      operand_b = {$urandom(random_state), $urandom(random_state)};

      if ((cycle % 127) == 0) begin
        accum_clear = 1'b1;
        w4a8 = 1'b0;
        w6a8 = 1'b0;
        case ((cycle / 127) % 5)
          0: begin
            dtype = NPU_DTYPE_INT8;
            w4a8 = 1'b1;
          end
          1: begin
            dtype = NPU_DTYPE_INT8;
            w4a8 = 1'b1;
          end
          2: dtype = NPU_DTYPE_INT8;
          3: begin
            dtype = NPU_DTYPE_INT8;
            w6a8 = 1'b1;
          end
          default: dtype = NPU_DTYPE_INT16;
        endcase
      end else if ((cycle % 127) == 1) begin
        accum_load = 1'b1;
        accum_load_value = 48'($signed($urandom(random_state)));
      end else if ((cycle % 127) == 63) begin
        output_shift = 1'b1;
        output_shift_value = 48'($signed($urandom(random_state)));
      end else begin
        step_valid = (cycle % 7) != 0;
      end

      @(posedge clk);
      if (accum_clear) begin
        expected_accum = 0;
        model_pending = 1'b0;
      end else if (accum_load) begin
        expected_accum = $signed({{16{accum_load_value[47]}},
                                  accum_load_value});
        model_pending = 1'b0;
      end else if (output_shift) begin
        expected_accum = $signed({{16{output_shift_value[47]}},
                                  output_shift_value});
        model_pending = 1'b0;
      end else begin
        if (model_pending)
          expected_accum = expected_accum + queued_step;
        model_pending = step_valid;
        if (step_valid)
          queued_step = dot_value(dtype, w4a8, w6a8, operand_a, operand_b);
      end
      #1;
      if (pipeline_pending !== model_pending)
        $fatal(1, "pending mismatch cycle=%0d got=%0b expected=%0b",
               cycle, pipeline_pending, model_pending);
      if ($signed({{16{accum[47]}}, accum}) !== expected_accum)
        $fatal(1, "accum mismatch cycle=%0d dtype=%0d w4a8=%0b w6a8=%0b got=%0d expected=%0d",
               cycle, dtype, w4a8, w6a8, $signed(accum), expected_accum);
      if (int8_accum !== accum[23:0] || int16_accum !== accum)
        $fatal(1, "compatibility result ports mismatch cycle=%0d", cycle);
    end

    @(negedge clk);
    step_valid = 1'b0;
    @(posedge clk);
    if (model_pending)
      expected_accum = expected_accum + queued_step;
    model_pending = 1'b0;
    #1;
    if (pipeline_pending ||
        $signed({{16{accum[47]}}, accum}) !== expected_accum)
      $fatal(1, "final drain mismatch got=%0d expected=%0d",
             $signed(accum), expected_accum);

    $display("TB_NPU_MATRIX_OUTER_PE_PACKED_PASS cycles=%0d", TEST_CYCLES);
    $finish;
  end

endmodule
