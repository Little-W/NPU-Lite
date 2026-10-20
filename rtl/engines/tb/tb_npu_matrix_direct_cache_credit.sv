`timescale 1ns/1ps

/*
 * Focused regression for cached-A ingress credit.
 *
 * A cached-A B-only request causes a synchronous RAM read, whose root enters
 * the array A FIFO on the following edge.  This test fills all FIFO and staging slots, blocks an extra request,
 * then checks ordered recovery under independent A/B/compute stalls.
 */
module tb_npu_matrix_direct_cache_credit #(
  parameter int unsigned PHYSICAL_PE_COUNT=4,
  parameter int unsigned OPERAND_FIFO_DEPTH=2
);
  localparam int ROOTS=OPERAND_FIFO_DEPTH+8;
  localparam int CREDITS=OPERAND_FIFO_DEPTH+1;
  import npu_engine_pkg::*;

  logic clk;
  logic reset_n;
  logic accum_clear;
  logic accum_restart;
  logic accum_load_valid;
  logic accum_load_ready;
  logic [2:0] accum_load_pair;
  logic [16*64-1:0] accum_load_data;
  logic output_shift;
  logic [2:0] output_pair_select;
  logic output_prepare;
  logic output_prepare_done;
  logic compute_step;
  logic compute_step_ready;
  logic [3:0] compute_context;
  logic [3:0] compute_a_group;
  logic [1:0] compute_b_group;
  logic compute_last_context;
  logic compute_capture_result;
  logic [1:0] dtype;
  logic w4a8;
  logic w6a8;
  logic [1:0] topology;
  logic [4:0] logical_m;
  logic [4:0] logical_n;
  logic compact_a;
  logic a_cache_write_valid;
  logic [8:0] a_cache_write_index;
  logic [63:0] a_cache_write_data;
  logic a_cache_read_valid;
  logic [8:0] a_cache_read_index;
  logic a_cache_read_ready;
  logic use_a_cache;
  logic operand_load_valid;
  logic operand_load_ready;
  logic [32*64-1:0] operand_panel_data;
  logic array_uop_valid;
  logic array_uop_ready;
  logic [1:0] array_uop_mode;
  logic array_uop_start;
  logic array_uop_last;
  logic [1:0] array_uop_dtype;
  logic [15:0] array_uop_row_mask;
  logic [15:0] array_uop_col_mask;
  logic [16*32-1:0] array_uop_row_operands;
  logic [16*32-1:0] array_uop_col_operands;
  logic [2:0] array_uop_result_pair;
  logic array_uop_rsp_valid;
  logic [16*48-1:0] array_uop_rsp_low;
  logic [16*48-1:0] array_uop_rsp_high;
  logic [16*32-1:0] output_low;
  logic [16*32-1:0] output_high;
  logic compute_pipeline_pending;
  logic [63:0] compute_window_cycles;
  logic [63:0] active_step_cycles;
  logic [63:0] active_pe_slots;
  logic [63:0] available_pe_slots;

  integer cache_read_accept_count;
  integer cache_pop_count;
  logic saw_full_stall;
  logic saw_full_pop_replace;

  npu_matrix_direct_array_datapath #(
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT), .OPERAND_FIFO_DEPTH(OPERAND_FIFO_DEPTH)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .perf_clear_i(accum_clear),
    .accum_clear_i(accum_clear),
    .accum_restart_i(accum_restart),
    .accum_load_valid_i(accum_load_valid),
    .accum_load_ready_o(accum_load_ready),
    .accum_load_pair_i(accum_load_pair),
    .accum_load_data_i(accum_load_data),
    .output_shift_i(output_shift),
    .output_pair_select_i(output_pair_select),
    .output_compact_row_i(1'b0),
    .output_prepare_i(output_prepare),
    .output_prepare_done_o(output_prepare_done),
    .compute_step_i(compute_step),
    .compute_step_ready_o(compute_step_ready),
    .compute_context_i(compute_context),
    .compute_a_group_i(compute_a_group),
    .compute_b_group_i(compute_b_group),
    .compute_last_context_i(compute_last_context),
    .compute_capture_result_i(compute_capture_result),
    .dtype_i(dtype),
    .w4a8_i(w4a8),
    .w6a8_i(w6a8),
    .topology_i(topology),
    .logical_m_i(logical_m),
    .logical_n_i(logical_n),
    .compact_a_i(compact_a),
    .a_cache_write_valid_i(a_cache_write_valid),
    .a_cache_write_index_i(a_cache_write_index),
    .a_cache_write_data_i(a_cache_write_data),
    .a_cache_read_valid_i(a_cache_read_valid),
    .a_cache_read_index_i(a_cache_read_index),
    .a_cache_read_ready_o(a_cache_read_ready),
    .use_a_cache_i(use_a_cache),
    .operand_load_valid_i(operand_load_valid),
    .operand_load_ready_o(operand_load_ready),
    .operand_panel_data_i(operand_panel_data),
    .array_uop_valid_i(array_uop_valid),
    .array_uop_ready_o(array_uop_ready),
    .array_uop_mode_i(array_uop_mode),
    .array_uop_start_i(array_uop_start),
    .array_uop_last_i(array_uop_last),
    .array_uop_dtype_i(array_uop_dtype),
    .array_uop_row_mask_i(array_uop_row_mask),
    .array_uop_col_mask_i(array_uop_col_mask),
    .array_uop_row_operands_i(array_uop_row_operands),
    .array_uop_col_operands_i(array_uop_col_operands),
    .array_uop_result_pair_i(array_uop_result_pair),
    .array_uop_rsp_valid_o(array_uop_rsp_valid),
    .array_uop_rsp_low_o(array_uop_rsp_low),
    .array_uop_rsp_high_o(array_uop_rsp_high),
    .output_low_o(output_low),
    .output_high_o(output_high),
    .group_requant_partial_o(),
    .compute_pipeline_pending_o(compute_pipeline_pending),
    .compute_window_cycles_o(compute_window_cycles),
    .active_step_cycles_o(active_step_cycles),
    .active_pe_slots_o(active_pe_slots),
    .available_pe_slots_o(available_pe_slots)
  );

  always #5 clk = ~clk;

  task automatic set_b_panel(input logic signed [7:0] scalar);
    begin
      operand_panel_data = '0;
      /* INT8 normal-mode B packing: k=0 is in the first sixteen bytes of
       * panel lanes 16 and 17.  All other K bytes are zero. */
      for (integer col = 0; col < 16; col++)
        operand_panel_data[(16 + col / 8) * 64 + (col % 8) * 8 +: 8] =
          scalar;
    end
  endtask

  task automatic write_cached_a(
    input logic [8:0] index,
    input logic signed [7:0] scalar
  );
    begin
      @(negedge clk);
      a_cache_write_valid = 1'b1;
      a_cache_write_index = index;
      a_cache_write_data = {{56{scalar[7]}}, scalar};
      @(posedge clk);
    end
  endtask

  task automatic drive_cycle(
    input logic read_valid,
    input logic [8:0] read_index,
    input logic load_b,
    input logic signed [7:0] b_scalar,
    input logic issue_step
  );
    begin
      @(negedge clk);
      a_cache_write_valid = 1'b0;
      a_cache_read_valid = read_valid;
      a_cache_read_index = read_index;
      operand_load_valid = load_b;
      if (load_b)
        set_b_panel(b_scalar);
      else
        operand_panel_data = '0;
      compute_step = issue_step;
      #1;
      if (read_valid && !a_cache_read_ready)
        $fatal(1,
          "test attempted a cache read without a reservation phase=%0d count=%0d pop=%0b",
          dut.u_array.step_phase_q, dut.a_cache_reservation_count_q,
          dut.a_cache_array_pop);
      if (load_b && !operand_load_ready)
        $fatal(1, "test B root was not accepted");
      if (issue_step && !compute_step_ready)
        $fatal(1, "test expected a ready A/B pair for a PE step");
      @(posedge clk);
    end
  endtask

  always @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cache_read_accept_count <= 0;
      cache_pop_count <= 0;
      saw_full_stall <= 1'b0;
      saw_full_pop_replace <= 1'b0;
    end else begin
      if (a_cache_read_valid && a_cache_read_ready)
        cache_read_accept_count <= cache_read_accept_count + 1;
      if (dut.a_cache_array_pop)
        cache_pop_count <= cache_pop_count + 1;
      if (dut.a_cache_reservation_count_q == CREDITS &&
          !dut.a_cache_array_pop && !a_cache_read_ready)
        saw_full_stall <= 1'b1;
      if (dut.a_cache_reservation_count_q == CREDITS-1 &&
          a_cache_read_valid && a_cache_read_ready)
        saw_full_pop_replace <= 1'b1;
    end
  end

  function automatic integer a_scalar(input integer index);
    return (index*5)%13-6;
  endfunction
  function automatic integer b_scalar_value(input integer index);
    return (index*3)%11-5;
  endfunction
  integer next_a,next_b,steps,timeout_cycles,expected;
  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    accum_clear = 1'b0;
    accum_restart = 1'b0;
    accum_load_valid = 1'b0;
    accum_load_pair = '0;
    accum_load_data = '0;
    output_shift = 1'b0;
    output_pair_select = '0;
    output_prepare = 1'b0;
    compute_step = 1'b0;
    compute_context = 4'd0;
    compute_a_group = 4'd0;
    compute_b_group = 2'd0;
    compute_last_context = 1'b1;
    compute_capture_result = 1'b0;
    dtype = NPU_DTYPE_INT8;
    w4a8 = 1'b0;
    w6a8 = 1'b0;
    topology = 2'd2; /* 1x16 */
    logical_m = 5'd1;
    logical_n = 5'd16;
    compact_a = 1'b1;
    a_cache_write_valid = 1'b0;
    a_cache_write_index = '0;
    a_cache_write_data = '0;
    a_cache_read_valid = 1'b0;
    a_cache_read_index = '0;
    use_a_cache = 1'b1;
    operand_load_valid = 1'b0;
    operand_panel_data = '0;
    array_uop_valid = 1'b0;
    array_uop_mode = '0;
    array_uop_start = 1'b0;
    array_uop_last = 1'b0;
    array_uop_dtype = NPU_DTYPE_INT8;
    array_uop_row_mask = '0;
    array_uop_col_mask = '0;
    array_uop_row_operands = '0;
    array_uop_col_operands = '0;
    array_uop_result_pair = '0;

    repeat (3) @(posedge clk);
    reset_n = 1'b1;

    /* Configure and synchronously clear the two operand FIFOs. */
    @(negedge clk);
    accum_clear = 1'b1;
    @(posedge clk);
    @(negedge clk);
    accum_clear = 1'b0;


    expected=0;
    for(integer index=0;index<ROOTS;index++)begin
      write_cached_a(9'(index),8'(a_scalar(index)));
      expected+=a_scalar(index)*b_scalar_value(index);
    end
    // 先耗尽真实容量，最后一个 A 保存在同步返回暂存槽。
    for(integer index=0;index<CREDITS;index++)
      drive_cycle(1'b1,9'(index),index<OPERAND_FIFO_DEPTH,
                  8'(b_scalar_value(index)),1'b0);
    drive_cycle(1'b0,9'd0,1'b0,8'd0,1'b0);
    @(negedge clk);
    if(dut.a_cache_reservation_count_q!=CREDITS || a_cache_read_ready)
      $fatal(1,"full cache credits did not block issue count=%0d",dut.a_cache_reservation_count_q);
    next_a=CREDITS;next_b=OPERAND_FIFO_DEPTH;steps=0;
    // 分别停顿缓存读取、B 返回与计算，核对恢复后每项仍按顺序配对。
    for(timeout_cycles=0;timeout_cycles<5000 && cache_pop_count<ROOTS;timeout_cycles++)begin
      @(negedge clk);
      a_cache_read_valid=next_a<ROOTS && a_cache_read_ready && timeout_cycles%5!=1;
      a_cache_read_index=9'(next_a);
      operand_load_valid=next_b<ROOTS && operand_load_ready && timeout_cycles%7!=2;
      set_b_panel(8'(b_scalar_value(next_b)));
      compute_step=steps<ROOTS && timeout_cycles%11!=3;
      @(posedge clk);
      if(a_cache_read_valid && a_cache_read_ready)next_a++;
      if(operand_load_valid && operand_load_ready)next_b++;
      if(compute_step && compute_step_ready)steps++;
    end
    @(negedge clk);a_cache_read_valid=0;operand_load_valid=0;compute_step=0;
    repeat(8)@(negedge clk);
    if(!saw_full_stall || !saw_full_pop_replace)
      $fatal(1,"full/stalled credit coverage missing");
    if(cache_read_accept_count!=ROOTS || cache_pop_count!=ROOTS || steps!=ROOTS ||
       dut.a_cache_reservation_count_q!=0)
      $fatal(1,"cached-A counts reads=%0d pops=%0d steps=%0d expected=%0d",cache_read_accept_count,cache_pop_count,steps,ROOTS);
    for(integer pe=0;pe<16;pe++)
      if($signed(dut.u_array.accums_o[pe*48+:48])!=48'(expected))
        $fatal(1,"cache/B ordering pe=%0d got=%0d expected=%0d",pe,$signed(dut.u_array.accums_o[pe*48+:48]),expected);
    if(active_step_cycles!=ROOTS || active_pe_slots!=ROOTS*16 ||
       available_pe_slots!=compute_window_cycles*PHYSICAL_PE_COUNT)
      $fatal(1,"cache PE accounting mismatch");
    $display("DIRECT_ARRAY_CACHE_CREDIT_PASS pe=%0d depth=%0d reads=%0d pops=%0d result=%0d",PHYSICAL_PE_COUNT,OPERAND_FIFO_DEPTH,cache_read_accept_count,cache_pop_count,expected);
    $finish;
  end
endmodule
