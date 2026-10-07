`timescale 1ns/1ps
// Independent dot-product oracle for full-width seeds in all four context banks.
module tb_npu_matrix_pe_seed_accum;
  import npu_engine_pkg::*;
  logic clk=0, reset_n=0, clear=0, load=0, shift=0, step=0;
  logic [5:0] control_context=0, read_context=0;
  logic [1:0] dtype=NPU_DTYPE_INT8;
  logic w4=0, w6=0;
  logic signed [47:0] seed=0, shift_value=0;
  logic [63:0] a=0, b=0;
  wire [191:0] results;
  wire pending;
  logic signed [63:0] expected [0:63];
  integer checks=0;
  always #5 clk=~clk;
  npu_matrix_outer_pe #(
    .PIPELINED_PRODUCT(1), .W4A8_ONLY(0), .ACCUM_CONTEXTS(64)
  ) dut (
    .clk_i(clk), .reset_n(reset_n), .accum_clear_i(clear), .accum_load_i(load),
    .accum_control_context_i(control_context), .accum_read_context_i(read_context),
    .accum_read_alt_context_i({2'd1,read_context[3:0]}),
    .accum_read_third_context_i({2'd2,read_context[3:0]}),
    .accum_read_fourth_context_i({2'd3,read_context[3:0]}),
    .accum_load_value_i(seed), .output_shift_i(shift), .output_shift_value_i(shift_value),
    .step_valid_i(step), .dtype_i(dtype), .w4a8_i(w4), .w6a8_i(w6),
    .operand_a_i(a), .operand_b_i(b), .accum_o(results[47:0]),
    .accum_alt_o(results[95:48]), .accum_third_o(results[143:96]),
    .accum_fourth_o(results[191:144]), .int8_accum_o(), .int16_accum_o(),
    .pipeline_pending_o(pending)
  );
  task automatic check_all;
    for (integer slot=0; slot<16; slot++) begin
      @(negedge clk); read_context=6'(slot);
      // BRAM read and registered last-write forwarding are synchronous.
      repeat(2) @(negedge clk);
      for (integer bank=0; bank<4; bank++) begin
        if (results[bank*48 +: 48] !== expected[bank*16+slot][47:0])
          $fatal(1,"seed oracle context=%0d expected=%h actual=%h",
            bank*16+slot,expected[bank*16+slot][47:0],results[bank*48 +: 48]);
        checks++;
      end
    end
  endtask
  initial begin
    repeat(4) @(negedge clk); reset_n=1;
    @(negedge clk); clear=1;
    @(negedge clk); clear=0;
    for (integer ctx=0; ctx<64; ctx++) begin
      @(negedge clk); control_context=6'(ctx); load=1;
      case (ctx%4)
        0: seed=48'sh7fffffffffff;
        1: seed=48'sh800000000000;
        2: seed=48'sh010000000001;
        3: seed=-48'sh010000000001;
      endcase
      expected[ctx]=$signed(seed);
    end
    @(negedge clk); load=0;
    check_all();
    for (integer round_index=0; round_index<4; round_index++) begin
      for (integer ctx=0; ctx<64; ctx++) begin
        @(negedge clk); control_context=6'(ctx);
        dtype=(round_index==3) ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;
        w4=round_index==0; w6=round_index==2;
        a={32'($random),32'($random)}; b={32'($random),32'($random)};
        if (dtype==NPU_DTYPE_INT16)
          expected[ctx]+=$signed(a[15:0])*$signed(b[15:0]);
        else if (w4)
          for (integer lane=0; lane<8; lane++)
            expected[ctx]+=$signed(a[lane*8 +: 8])*$signed(b[lane*4 +: 4]);
        else
          for (integer lane=0; lane<4; lane++)
            if (w6)
              expected[ctx]+=$signed(a[lane*8 +: 8])*$signed(b[lane*8 +: 6]);
            else
              expected[ctx]+=$signed(a[lane*8 +: 8])*$signed(b[lane*8 +: 8]);
        step=1;
        @(negedge clk); step=0;
        repeat(3) @(negedge clk);
        if (pending) $fatal(1,"product did not drain");
      end
      check_all();
    end
    // A full-width shift replaces the accumulated state, not just its low word.
    for (integer ctx=0; ctx<64; ctx++) begin
      @(negedge clk); control_context=6'(ctx); shift=1;
      shift_value={16'($random),32'($random)};
      expected[ctx]=$signed(shift_value);
    end
    @(negedge clk); shift=0;
    check_all();
    $display("PE_SEED_ACCUM_PASS checks=%0d full48 seed/overflow/W4A8/W8A8/W6A8/W16A16/shift",checks);
    $finish;
  end
endmodule
