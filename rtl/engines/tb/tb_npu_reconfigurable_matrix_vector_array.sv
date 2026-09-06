`timescale 1ns/1ps

module tb_npu_reconfigurable_matrix_vector_array;
  import npu_engine_pkg::*;

  localparam logic [1:0] TOPOLOGY_4X4  = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8  = 2'd1;
  localparam logic [1:0] TOPOLOGY_1X16 = 2'd2;

  logic clk;
  logic reset_n;
  logic config_valid;
  logic [1:0] topology;
  logic [1:0] dtype;
  logic operand_clear;
  logic a_valid;
  logic a_ready;
  logic a_empty_after;
  logic b_valid;
  logic b_ready;
  logic b_empty_after;
  logic [4*64-1:0] a_roots;
  logic [16*64-1:0] b_roots;
  logic accum_clear;
  logic accum_load_valid;
  logic [15:0] accum_load_mask;
  logic [16*48-1:0] accum_load_data;
  logic step_valid;
  logic step_ready;
  logic a_advance;
  logic [15:0] pe_enable;
  logic [16*48-1:0] accums;
  logic pipeline_pending;

  longint signed expected [0:15];

  npu_reconfigurable_matrix_vector_array dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .config_valid_i(config_valid),
    .topology_i(topology),
    .dtype_i(dtype),
    .operand_clear_i(operand_clear),
    .a_valid_i(a_valid),
    .a_ready_o(a_ready),
    .a_empty_after_o(a_empty_after),
    .b_valid_i(b_valid),
    .b_ready_o(b_ready),
    .b_empty_after_o(b_empty_after),
    .a_root_operands_i(a_roots),
    .b_root_operands_i(b_roots),
    .accum_clear_i(accum_clear),
    .accum_load_valid_i(accum_load_valid),
    .accum_load_mask_i(accum_load_mask),
    .accum_load_data_i(accum_load_data),
    .step_valid_i(step_valid),
    .step_ready_o(step_ready),
    .a_advance_i(a_advance),
    .pe_enable_i(pe_enable),
    .accums_o(accums),
    .pipeline_pending_o(pipeline_pending)
  );

  always #5 clk = ~clk;

  function automatic longint signed dot_value(
    input logic [1:0] mode,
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
            total += av * bv;
          end
        end
        NPU_DTYPE_INT8: begin
          for (integer lane = 0; lane < 4; lane++) begin
            av = $signed({{24{a[lane*8+7]}}, a[lane*8 +: 8]});
            bv = $signed({{24{b[lane*8+7]}}, b[lane*8 +: 8]});
            total += av * bv;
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

  task automatic fill_a_roots(input integer seed);
    begin
      for (integer row = 0; row < 4; row++)
        a_roots[row*64 +: 64] = {
          16'(seed + row*11 + 3),
          16'(seed - row*7 - 9),
          16'(seed + row*5 + 13),
          16'(seed - row*3 - 17)
        };
    end
  endtask

  task automatic fill_b_roots(input integer seed);
    begin
      for (integer col = 0; col < 16; col++)
        b_roots[col*64 +: 64] = {
          16'(seed - col*5 - 7),
          16'(seed + col*9 + 19),
          16'(seed - col*13 - 23),
          16'(seed + col*3 + 29)
        };
    end
  endtask

  task automatic fill_roots(input integer seed);
    begin
      fill_a_roots(seed);
      fill_b_roots(seed);
    end
  endtask

  task automatic add_expected;
    integer a_index;
    integer b_index;
    begin
      for (integer pe = 0; pe < 16; pe++) begin
        case (topology)
          TOPOLOGY_4X4: begin
            a_index = pe / 4;
            b_index = pe % 4;
          end
          TOPOLOGY_2X8: begin
            a_index = pe / 8;
            b_index = pe % 8;
          end
          default: begin
            a_index = 0;
            b_index = pe;
          end
        endcase
        if (pe_enable[pe])
          expected[pe] += dot_value(
            dtype,
            a_roots[a_index*64 +: 64],
            b_roots[b_index*64 +: 64]
          );
      end
    end
  endtask

  task automatic check_accums(input string label_text);
    longint signed observed;
    begin
      for (integer pe = 0; pe < 16; pe++) begin
        observed = $signed({{16{accums[pe*48+47]}},
                            accums[pe*48 +: 48]});
        if (observed !== expected[pe])
          $fatal(1, "%s pe=%0d got=%0d expected=%0d",
                 label_text, pe, observed, expected[pe]);
      end
    end
  endtask

  task automatic run_mode(
    input logic [1:0] selected_topology,
    input logic [1:0] selected_dtype
  );
    begin
      @(negedge clk);
      topology = selected_topology;
      dtype = selected_dtype;
      config_valid = 1'b1;
      accum_clear = 1'b1;
      operand_clear = 1'b1;
      a_valid = 1'b0;
      b_valid = 1'b0;
      step_valid = 1'b0;
      @(posedge clk);
      #1;
      accum_clear = 1'b0;
      operand_clear = 1'b0;

      @(negedge clk);
      fill_roots(31 + selected_topology*17 + selected_dtype*23);
      a_valid = 1'b1;
      b_valid = 1'b1;
      for (integer pe = 0; pe < 16; pe++) expected[pe] = 0;
      @(posedge clk);
      #1;
      config_valid = 1'b0;
      a_valid = 1'b0;
      b_valid = 1'b0;

      for (integer step = 0; step < 12; step++) begin
        @(negedge clk);
        if (!step_ready)
          $fatal(1, "operand double buffer underrun topology=%0d step=%0d",
                 selected_topology, step);
        step_valid = 1'b1;
        a_advance = selected_topology != TOPOLOGY_1X16 || step == 11;
        add_expected();
        if (step != 11) begin
          if (selected_topology == TOPOLOGY_1X16) begin
            fill_b_roots(79 + step*37 + selected_topology*11);
            a_valid = 1'b0;
          end else begin
            fill_roots(79 + step*37 + selected_topology*11);
            a_valid = 1'b1;
          end
          b_valid = 1'b1;
        end
        @(posedge clk);
        #1;
        if (a_valid && !a_ready)
          $fatal(1, "A double buffer rejected replacement");
        if (b_valid && !b_ready)
          $fatal(1, "B double buffer rejected replacement");
        a_valid = 1'b0;
        b_valid = 1'b0;
      end
      @(negedge clk);
      step_valid = 1'b0;
      @(posedge clk);
      #1;
      if (pipeline_pending)
        $fatal(1, "pipeline did not drain topology=%0d dtype=%0d",
               selected_topology, selected_dtype);
      check_accums("continuous stream");
    end
  endtask

  task automatic run_arbitrated_prefill;
    logic [4*64-1:0] first_a;
    logic [4*64-1:0] second_a;
    logic [16*64-1:0] first_b;
    logic [16*64-1:0] second_b;
    begin
      @(negedge clk);
      topology = TOPOLOGY_4X4;
      dtype = NPU_DTYPE_INT4;
      config_valid = 1'b1;
      accum_clear = 1'b1;
      operand_clear = 1'b1;
      step_valid = 1'b0;
      a_valid = 1'b0;
      b_valid = 1'b0;
      pe_enable = 16'hffff;
      for (integer pe = 0; pe < 16; pe++) expected[pe] = 0;
      @(posedge clk);
      #1;
      config_valid = 1'b0;
      accum_clear = 1'b0;
      operand_clear = 1'b0;

      fill_roots(211);
      first_a = a_roots;
      first_b = b_roots;
      fill_roots(397);
      second_a = a_roots;
      second_b = b_roots;

      /* A wins the first bank-conflicted cycle. */
      @(negedge clk);
      a_roots = first_a;
      a_valid = 1'b1;
      @(posedge clk);
      #1;
      a_valid = 1'b0;
      if (step_ready)
        $fatal(1, "step became ready without a B panel");

      /* The first B arrives alone on the next same-bank service cycle. */
      @(negedge clk);
      b_roots = first_b;
      b_valid = 1'b1;
      @(posedge clk);
      #1;
      b_valid = 1'b0;
      if (!step_ready)
        $fatal(1, "first complete A/B pair was not exposed");

      /* The second pair is likewise serialized A then B. */
      @(negedge clk);
      a_roots = second_a;
      a_valid = 1'b1;
      @(posedge clk);
      #1;
      a_valid = 1'b0;

      @(negedge clk);
      b_roots = second_b;
      b_valid = 1'b1;
      @(posedge clk);
      #1;
      b_valid = 1'b0;

      @(negedge clk);
      a_roots = first_a;
      b_roots = first_b;
      a_advance = 1'b1;
      step_valid = 1'b1;
      add_expected();
      @(posedge clk);
      #1;

      @(negedge clk);
      if (!step_ready)
        $fatal(1, "prefilled second pair did not sustain the compute window");
      a_roots = second_a;
      b_roots = second_b;
      add_expected();
      @(posedge clk);
      #1;

      @(negedge clk);
      step_valid = 1'b0;
      @(posedge clk);
      #1;
      check_accums("arbitrated double-buffer prefill");
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    config_valid = 1'b0;
    topology = TOPOLOGY_4X4;
    dtype = NPU_DTYPE_INT4;
    operand_clear = 1'b0;
    a_valid = 1'b0;
    b_valid = 1'b0;
    a_roots = '0;
    b_roots = '0;
    accum_clear = 1'b0;
    accum_load_valid = 1'b0;
    accum_load_mask = '0;
    accum_load_data = '0;
    step_valid = 1'b0;
    a_advance = 1'b1;
    pe_enable = 16'hffff;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    run_mode(TOPOLOGY_4X4, NPU_DTYPE_INT4);
    run_mode(TOPOLOGY_4X4, NPU_DTYPE_INT8);
    run_mode(TOPOLOGY_4X4, NPU_DTYPE_INT16);
    run_mode(TOPOLOGY_2X8, NPU_DTYPE_INT4);
    run_mode(TOPOLOGY_2X8, NPU_DTYPE_INT8);
    run_mode(TOPOLOGY_2X8, NPU_DTYPE_INT16);
    run_mode(TOPOLOGY_1X16, NPU_DTYPE_INT4);
    run_mode(TOPOLOGY_1X16, NPU_DTYPE_INT8);
    run_mode(TOPOLOGY_1X16, NPU_DTYPE_INT16);

    pe_enable = 16'h7bde;
    run_mode(TOPOLOGY_2X8, NPU_DTYPE_INT4);
    run_arbitrated_prefill();
    $display("TB_NPU_RECONFIGURABLE_MATRIX_VECTOR_ARRAY_PASS");
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "reconfigurable matrix/vector array timeout");
  end

endmodule
