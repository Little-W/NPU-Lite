`timescale 1ns/1ps

module tb_npu_reconfigurable_matrix_vector_array #(parameter int PHYSICAL_PE_COUNT = 16);
  import npu_engine_pkg::*;

  localparam logic [1:0] TOPOLOGY_4X4  = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8  = 2'd1;
  localparam logic [1:0] TOPOLOGY_1X16 = 2'd2;
  localparam logic [1:0] TOPOLOGY_ELEMENTWISE = 2'd3;

  logic clk;
  logic reset_n;
  logic config_valid;
  logic [1:0] topology;
  logic [1:0] dtype;
  logic w4a8, w6a8;
  logic operand_clear;
  logic a_valid;
  logic a_ready;
  logic a_empty_after;
  logic b_valid;
  logic b_ready;
  logic b_empty_after;
  logic [16*64-1:0] a_roots;
  logic [16*64-1:0] b_roots;
  logic accum_clear;
  logic accum_load_valid;
  logic accum_load_ready;
  logic [3:0] accum_control_context;
  logic [3:0] accum_read_context;
  logic [15:0] accum_load_mask;
  logic [16*48-1:0] accum_load_data;
  logic step_valid;
  logic step_ready;
  logic [3:0] step_context;
  logic [3:0] a_group;
  logic [1:0] b_group;
  logic a_advance;
  logic b_advance;
  logic [15:0] pe_enable;
  logic [16*48-1:0] accums;
  logic physical_step_active;
  logic [7:0] physical_active_pe_count;
  logic pipeline_pending;

  longint signed expected [0:15];
  longint signed expected_context [0:15][0:15];

  npu_reconfigurable_matrix_vector_array #(.PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT)) dut (
    .parallel_mode_i(1'b0),.parallel_i('0),.parallel_ready_o(),.parallel_o(),.parallel_result_ready_i(1'b1),
    .clk_i(clk),
    .reset_n(reset_n),
    .config_valid_i(config_valid),
    .topology_i(topology),
    .dtype_i(dtype),
    .w4a8_i(w4a8),
    .w6a8_i(w6a8),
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
    .accum_load_ready_o(accum_load_ready),
    .accum_control_context_i(accum_control_context),
    .accum_read_context_i(accum_read_context),
    .accum_load_mask_i(accum_load_mask),
    .accum_load_data_i(accum_load_data),
    .step_valid_i(step_valid),
    .step_ready_o(step_ready),
    .step_context_i(step_context),
    .a_group_i(a_group),
    .b_group_i(b_group),
    .a_advance_i(a_advance),
    .b_advance_i(b_advance),
    .pe_enable_i(pe_enable),
    .accums_o(accums),
    .physical_step_active_o(physical_step_active),
    .physical_active_pe_count_o(physical_active_pe_count),
    .pipeline_pending_o(pipeline_pending)
  );

  generate if(PHYSICAL_PE_COUNT<=16)begin:g_check_small
    initial begin
    if ($bits(dut.g_time_multiplexed.u_array.g_pe[0].u_pe.operand_a_i) != 64 ||
        $bits(dut.g_time_multiplexed.u_array.g_pe[0].u_pe.operand_b_i) != 32 ||
        $bits(dut.g_time_multiplexed.u_array.g_pe[0].u_pe.group_pair01_q) != 68 ||
        $bits(dut.g_time_multiplexed.u_array.g_pe[0].u_pe.contribution_comb) != (PHYSICAL_PE_COUNT == 16 ? 64 : 48) ||
        $bits(dut.g_time_multiplexed.u_array.g_pe[0].u_pe.active_contribution) != (PHYSICAL_PE_COUNT == 16 ? 64 : 48) ||
        $bits(dut.g_time_multiplexed.u_array.g_pe[0].u_pe.lane_accum_sum) != (PHYSICAL_PE_COUNT == 16 ? 64 : 48) ||
        $bits(dut.g_time_multiplexed.u_array.g_pe[0].u_pe.accum_o) != 48 ||
        $bits(dut.accums_o) != 768)
      $fatal(1, "Integrated Matrix shared-width contract changed");
    end
  end else begin:g_check_large
    initial begin
    if ($bits(dut.g_parallel.u_bank.g_plane[0].g_column[0].u_pe.operand_a_i) != 64 ||
        $bits(dut.g_parallel.u_bank.g_plane[0].g_column[0].u_pe.operand_b_i) != 32 ||
        $bits(dut.g_parallel.u_bank.g_plane[0].g_column[0].u_pe.group_pair01_q) != 68 ||
        $bits(dut.g_parallel.u_bank.g_plane[0].g_column[0].u_pe.contribution_comb) != (PHYSICAL_PE_COUNT >= 16 ? 64 : 48) ||
        $bits(dut.g_parallel.u_bank.g_plane[0].g_column[0].u_pe.active_contribution) != (PHYSICAL_PE_COUNT >= 16 ? 64 : 48) ||
        $bits(dut.g_parallel.u_bank.g_plane[0].g_column[0].u_pe.lane_accum_sum) != (PHYSICAL_PE_COUNT >= 16 ? 64 : 48) ||
        $bits(dut.g_parallel.u_bank.g_plane[0].g_column[0].u_pe.accum_o) != 48 ||
        $bits(dut.accums_o) != 768)
      $fatal(1, "Integrated Matrix shared-width contract changed");
    end
  end endgenerate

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
        // W4A4 was removed from the execution contract. These test cases
        // verify that an unsupported dtype cannot accumulate a product.
        NPU_DTYPE_INT4: total = 0;
        NPU_DTYPE_INT8: begin
          for (integer lane = 0; lane < (w4a8 ? 8 : 4); lane++) begin
            av = $signed({{24{a[lane*8+7]}}, a[lane*8 +: 8]});
            if (w4a8)
              bv = int'($signed(b[lane*4 +: 4]));
            else if (w6a8)
              bv = int'($signed(b[lane*8 +: 6]));
            else
              bv = int'($signed(b[lane*8 +: 8]));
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
      for (integer row = 0; row < 16; row++)
        a_roots[row*64 +: 64] = {
          16'(seed + row*11 + 3),
          16'(seed - row*7 - 9),
          16'(seed + row*5 + 13),
          16'(seed - row*3 - 17)
        };
    end
  endtask

  task automatic run_full_tile_contexts(input logic [1:0] selected_dtype);
    logic [16*64-1:0] active_a;
    logic [16*64-1:0] active_b;
    longint signed observed;
    integer a_index;
    integer b_index;
    begin
      @(negedge clk);
      topology = TOPOLOGY_4X4;
      dtype = selected_dtype;
      w4a8 = 1'b0;
      w6a8 = 1'b0;
      config_valid = 1'b1;
      accum_clear = 1'b1;
      operand_clear = 1'b1;
      accum_load_valid = 1'b0;
      a_valid = 1'b0;
      b_valid = 1'b0;
      step_valid = 1'b0;
      pe_enable = 16'hffff;
      for (integer context_index = 0; context_index < 16; context_index++)
        for (integer pe = 0; pe < 16; pe++)
          expected_context[context_index][pe] = 0;
      @(posedge clk);
      #1;
      config_valid = 1'b0;
      accum_clear = 1'b0;
      operand_clear = 1'b0;

      @(negedge clk);
      fill_roots(701 + selected_dtype * 43);
      active_a = a_roots;
      active_b = b_roots;
      a_valid = 1'b1;
      b_valid = 1'b1;
      @(posedge clk);
      #1;
      a_valid = 1'b0;
      b_valid = 1'b0;

      /* Two K panels, sixteen spatial contexts each.  Four physical PEs
       * accept one logical sixteen-lane step every four cycles. */
      for (integer panel = 0; panel < 2; panel++) begin
        for (integer context_index = 0;
             context_index < 16; context_index++) begin
          @(negedge clk);
          while (!step_ready) begin
            step_valid = 1'b0;
            @(posedge clk);
            #1;
            @(negedge clk);
          end
          step_valid = 1'b1;
          step_context = context_index[3:0];
          a_group = context_index / 4;
          b_group = context_index % 4;
          a_advance = context_index == 15;
          b_advance = context_index == 15;
          for (integer pe = 0; pe < 16; pe++) begin
            a_index = (context_index / 4) * 4 + pe / 4;
            b_index = (context_index % 4) * 4 + pe % 4;
            expected_context[context_index][pe] += dot_value(
              selected_dtype,
              active_a[a_index*64 +: 64],
              active_b[b_index*64 +: 64]
            );
          end
          if (panel == 0 && context_index == 15) begin
            fill_roots(991 + selected_dtype * 61);
            a_valid = 1'b1;
            b_valid = 1'b1;
            #1;
            if (!a_ready || !b_ready)
              $fatal(1, "full tile replacement was not accepted");
          end
          @(posedge clk);
          #1;
          if (a_valid) begin
            active_a = a_roots;
            active_b = b_roots;
            a_valid = 1'b0;
            b_valid = 1'b0;
          end
        end
      end

      @(negedge clk);
      step_valid = 1'b0;
      while (pipeline_pending) begin
        @(posedge clk);
        #1;
      end

      for (integer context_index = 0;
           context_index < 16; context_index++) begin
        @(negedge clk);
        accum_read_context = context_index[3:0];
        // Context payloads reside in synchronous BRAM. Check after the
        // selected address has been sampled, including the first context.
        @(posedge clk);
        #1;
        for (integer pe = 0; pe < 16; pe++) begin
          observed = $signed({{16{accums[pe*48+47]}},
                              accums[pe*48 +: 48]});
          if (observed !== expected_context[context_index][pe])
            $fatal(1,
              "context mismatch dtype=%0d context=%0d pe=%0d got=%0d expected=%0d",
              selected_dtype, context_index, pe, observed,
              expected_context[context_index][pe]);
        end
      end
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
            a_index = a_group[1:0] * 4 + pe / 4;
            b_index = b_group * 4 + pe % 4;
          end
          TOPOLOGY_2X8: begin
            a_index = a_group[2:0] * 2 + pe / 8;
            b_index = b_group[0] * 8 + pe % 8;
          end
          TOPOLOGY_ELEMENTWISE: begin
            a_index = pe;
            b_index = pe;
          end
          default: begin
            a_index = a_group;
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
    input logic [1:0] selected_dtype,
    input logic selected_w4a8 = 1'b0,
    input logic selected_w6a8 = 1'b0
  );
    begin
      @(negedge clk);
      topology = selected_topology;
      dtype = selected_dtype;
      w4a8 = selected_w4a8;
      w6a8 = selected_w6a8;
      config_valid = 1'b1;
      accum_control_context = 4'd0;
      accum_read_context = 4'd0;
      step_context = 4'd0;
      a_group = 4'd0;
      b_group = 2'd0;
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
        while (!step_ready) begin
          step_valid = 1'b0;
          @(posedge clk);
          #1;
          @(negedge clk);
        end
        step_valid = 1'b1;
        a_advance = selected_topology != TOPOLOGY_1X16 || step == 11;
        b_advance = 1'b1;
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
          #1;
          if (a_valid && !a_ready)
            $fatal(1, "A double buffer rejected replacement");
          if (b_valid && !b_ready)
            $fatal(1, "B double buffer rejected replacement");
        end
        @(posedge clk);
        #1;
        a_valid = 1'b0;
        b_valid = 1'b0;
      end
      @(negedge clk);
      step_valid = 1'b0;
      while (pipeline_pending) begin
        @(posedge clk);
        #1;
      end
      check_accums("continuous stream");
    end
  endtask

  task automatic run_arbitrated_prefill;
    logic [16*64-1:0] first_a;
    logic [16*64-1:0] second_a;
    logic [16*64-1:0] first_b;
    logic [16*64-1:0] second_b;
    begin
      @(negedge clk);
      topology = TOPOLOGY_4X4;
      dtype = NPU_DTYPE_INT8;
      w4a8 = 1'b0;
      w6a8 = 1'b0;
      config_valid = 1'b1;
      accum_clear = 1'b1;
      operand_clear = 1'b1;
      step_valid = 1'b0;
      a_valid = 1'b0;
      b_valid = 1'b0;
      pe_enable = 16'hffff;
      accum_control_context = 4'd0;
      accum_read_context = 4'd0;
      step_context = 4'd0;
      a_group = 4'd0;
      b_group = 2'd0;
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
      b_advance = 1'b1;
      step_valid = 1'b1;
      add_expected();
      @(posedge clk);
      #1;

      @(negedge clk);
      while (!step_ready) begin
        step_valid = 1'b0;
        @(posedge clk);
        #1;
        @(negedge clk);
      end
      step_valid = 1'b1;
      a_roots = second_a;
      b_roots = second_b;
      add_expected();
      @(posedge clk);
      #1;

      @(negedge clk);
      step_valid = 1'b0;
      while (pipeline_pending) begin
        @(posedge clk);
        #1;
      end
      check_accums("arbitrated double-buffer prefill");
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    config_valid = 1'b0;
    topology = TOPOLOGY_4X4;
    dtype = NPU_DTYPE_INT4;
    w4a8 = 1'b0;
    w6a8 = 1'b0;
    operand_clear = 1'b0;
    a_valid = 1'b0;
    b_valid = 1'b0;
    a_roots = '0;
    b_roots = '0;
    accum_clear = 1'b0;
    accum_load_valid = 1'b0;
    accum_control_context = 4'd0;
    accum_read_context = 4'd0;
    accum_load_mask = '0;
    accum_load_data = '0;
    step_valid = 1'b0;
    step_context = 4'd0;
    a_group = 4'd0;
    b_group = 2'd0;
    a_advance = 1'b1;
    b_advance = 1'b1;
    pe_enable = 16'hffff;
    // 检查真实集成实例，不用 standalone PE 的 64-bit 默认加法器
    // 代替 Direct 阵列已折叠的 48-bit 累加状态和读出端口。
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

    // 不同精度复用固定 A/B 端口，尤其检查各 B 槽高 32 bit
    // 已填非零数据时，八 nibble 与四 byte 的数学结果仍正确。
    for (integer topo = 0; topo < 4; topo++) begin
      run_mode(2'(topo), NPU_DTYPE_INT8, 1'b1, 1'b0);
      run_mode(2'(topo), NPU_DTYPE_INT8, 1'b0, 1'b1);
    end
    run_mode(TOPOLOGY_ELEMENTWISE, NPU_DTYPE_INT8);
    run_mode(TOPOLOGY_ELEMENTWISE, NPU_DTYPE_INT16);

    run_full_tile_contexts(NPU_DTYPE_INT4);
    run_full_tile_contexts(NPU_DTYPE_INT8);
    run_full_tile_contexts(NPU_DTYPE_INT16);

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
