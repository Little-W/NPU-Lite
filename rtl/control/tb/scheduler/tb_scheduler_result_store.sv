`timescale 1ns/1ps

module tb_scheduler_result_store;
  import npu_rtl_pkg::*;

  localparam int unsigned TASK_SLOTS = 16;
  localparam int unsigned TASK_IDX_W = $clog2(TASK_SLOTS);
  localparam int unsigned DATA_W = 116;

  logic clk;
  logic dma_write_valid;
  logic [TASK_IDX_W-1:0] dma_write_addr;
  logic [DATA_W-1:0] dma_write_data;
  logic matrix_write_valid;
  logic [TASK_IDX_W-1:0] matrix_write_addr;
  logic [DATA_W-1:0] matrix_write_data;
  logic vector_write_valid;
  logic [TASK_IDX_W-1:0] vector_write_addr;
  logic [DATA_W-1:0] vector_write_data;
  logic complex_write_valid;
  logic [TASK_IDX_W-1:0] complex_write_addr;
  logic [DATA_W-1:0] complex_write_data;
  logic [TASK_IDX_W-1:0] read0_addr;
  logic [3:0] read0_engine;
  logic [DATA_W-1:0] read0_data;
  logic [TASK_IDX_W-1:0] read1_addr;
  logic [3:0] read1_engine;
  logic [DATA_W-1:0] read1_data;
  logic [TASK_IDX_W-1:0] read2_addr;
  logic [3:0] read2_engine;
  logic [DATA_W-1:0] read2_data;
  logic [TASK_IDX_W-1:0] fence_status_addr;
  logic [3:0] fence_status_engine;
  logic [3:0] fence_status;

  always #5 clk = ~clk;

  npu_scheduler_result_store #(
    .TASK_SLOTS(TASK_SLOTS),
    .DATA_W(DATA_W)
  ) dut (
    .clk_i(clk),
    .dma_write_valid_i(dma_write_valid),
    .dma_write_addr_i(dma_write_addr),
    .dma_write_data_i(dma_write_data),
    .matrix_write_valid_i(matrix_write_valid),
    .matrix_write_addr_i(matrix_write_addr),
    .matrix_write_data_i(matrix_write_data),
    .vector_write_valid_i(vector_write_valid),
    .vector_write_addr_i(vector_write_addr),
    .vector_write_data_i(vector_write_data),
    .complex_write_valid_i(complex_write_valid),
    .complex_write_addr_i(complex_write_addr),
    .complex_write_data_i(complex_write_data),
    .read0_addr_i(read0_addr),
    .read0_engine_i(read0_engine),
    .read0_data_o(read0_data),
    .read1_addr_i(read1_addr),
    .read1_engine_i(read1_engine),
    .read1_data_o(read1_data),
    .read2_addr_i(read2_addr),
    .read2_engine_i(read2_engine),
    .read2_data_o(read2_data),
    .fence_status_addr_i(fence_status_addr),
    .fence_status_engine_i(fence_status_engine),
    .fence_status_o(fence_status)
  );

  task automatic clear_writes;
    begin
      dma_write_valid = 1'b0;
      matrix_write_valid = 1'b0;
      vector_write_valid = 1'b0;
      complex_write_valid = 1'b0;
    end
  endtask

  initial begin
    clk = 1'b0;
    clear_writes();
    dma_write_addr = '0;
    matrix_write_addr = '0;
    vector_write_addr = '0;
    complex_write_addr = '0;
    dma_write_data = '0;
    matrix_write_data = '0;
    vector_write_data = '0;
    complex_write_data = '0;
    read0_addr = '0;
    read1_addr = '0;
    read2_addr = '0;
    fence_status_addr = '0;
    read0_engine = NPU_ENGINE_CONTROL;
    read1_engine = NPU_ENGINE_CONTROL;
    read2_engine = NPU_ENGINE_CONTROL;
    fence_status_engine = NPU_ENGINE_CONTROL;

    /* Four engines may retire on one edge without sharing a write port. */
    @(negedge clk);
    dma_write_valid = 1'b1;
    dma_write_addr = 4'd5;
    dma_write_data = 116'h1_111111111111_1111111111111111;
    matrix_write_valid = 1'b1;
    matrix_write_addr = 4'd5;
    matrix_write_data = 116'h2_222222222222_2222222222222222;
    vector_write_valid = 1'b1;
    vector_write_addr = 4'd5;
    vector_write_data = 116'h3_333333333333_3333333333333333;
    complex_write_valid = 1'b1;
    complex_write_addr = 4'd5;
    complex_write_data = 116'h4_444444444444_4444444444444444;
    @(posedge clk);
    #1;
    clear_writes();

    read0_addr = 4'd5;
    read1_addr = 4'd5;
    read2_addr = 4'd5;
    read0_engine = NPU_ENGINE_DMA;
    read1_engine = NPU_ENGINE_MATRIX;
    read2_engine = NPU_ENGINE_VECTOR;
    fence_status_addr = 4'd5;
    fence_status_engine = NPU_ENGINE_COMPLEX;
    #1;
    if (read0_data != 116'h1_111111111111_1111111111111111 ||
        read1_data != 116'h2_222222222222_2222222222222222 ||
        read2_data != 116'h3_333333333333_3333333333333333)
      $fatal(1, "four-bank simultaneous completion write lost data");
    if (fence_status != 4'h4)
      $fatal(1, "compact FENCE status shadow lost concurrent Complex write");

    fence_status_engine = NPU_ENGINE_DMA;
    #1;
    if (fence_status != 4'h1)
      $fatal(1, "compact FENCE status shadow selected the wrong engine");

    read0_engine = NPU_ENGINE_COMPLEX;
    #1;
    if (read0_data != 116'h4_444444444444_4444444444444444)
      $fatal(1, "Complex completion bank lost data");

    /* All three observation paths remain independently addressable. */
    @(negedge clk);
    dma_write_valid = 1'b1;
    dma_write_addr = 4'd6;
    dma_write_data = 116'h6_666666666666_6666666666666666;
    @(posedge clk);
    #1;
    @(negedge clk);
    dma_write_addr = 4'd7;
    dma_write_data = 116'h7_777777777777_7777777777777777;
    @(posedge clk);
    #1;
    clear_writes();

    read0_addr = 4'd5;
    read1_addr = 4'd6;
    read2_addr = 4'd7;
    read0_engine = NPU_ENGINE_DMA;
    read1_engine = NPU_ENGINE_DMA;
    read2_engine = NPU_ENGINE_DMA;
    #1;
    if (read0_data != 116'h1_111111111111_1111111111111111 ||
        read1_data != 116'h6_666666666666_6666666666666666 ||
        read2_data != 116'h7_777777777777_7777777777777777)
      $fatal(1, "three independent result reads were not coherent");

    read0_engine = NPU_ENGINE_CONTROL;
    fence_status_engine = NPU_ENGINE_CONTROL;
    #1;
    if (read0_data != '0)
      $fatal(1, "non-engine result read did not return zero");
    if (fence_status != NPU_STATUS_SUCCESS[3:0])
      $fatal(1, "non-engine FENCE status did not return success");

    $display(
      "PASS: result store kept four concurrent payload/status writes, three payload reads, and an independent FENCE status read"
    );
    $finish;
  end
endmodule
