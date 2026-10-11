/*
 * Four-bank terminal result store. Engine-local write banks accept DMA,
 * Matrix, Vector, and Complex completions concurrently. Read-side engine
 * selection preserves the scheduler's three independent observation paths.
 */
module npu_scheduler_result_store #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned DATA_W = 112,
  localparam int unsigned TASK_IDX_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS)
) (
  input  logic                  clk_i,

  input  logic                  dma_write_valid_i,
  input  logic [TASK_IDX_W-1:0] dma_write_addr_i,
  input  logic [DATA_W-1:0]     dma_write_data_i,
  input  logic                  matrix_write_valid_i,
  input  logic [TASK_IDX_W-1:0] matrix_write_addr_i,
  input  logic [DATA_W-1:0]     matrix_write_data_i,
  input  logic                  vector_write_valid_i,
  input  logic [TASK_IDX_W-1:0] vector_write_addr_i,
  input  logic [DATA_W-1:0]     vector_write_data_i,
  input  logic                  complex_write_valid_i,
  input  logic [TASK_IDX_W-1:0] complex_write_addr_i,
  input  logic [DATA_W-1:0]     complex_write_data_i,

  input  logic [TASK_IDX_W-1:0] read0_addr_i,
  input  logic [3:0]            read0_engine_i,
  output logic [DATA_W-1:0]     read0_data_o,
  input  logic [TASK_IDX_W-1:0] read1_addr_i,
  input  logic [3:0]            read1_engine_i,
  output logic [DATA_W-1:0]     read1_data_o,
  input  logic [TASK_IDX_W-1:0] read2_addr_i,
  input  logic [3:0]            read2_engine_i,
  output logic [DATA_W-1:0]     read2_data_o,

  input  logic [TASK_IDX_W-1:0] fence_status_addr_i,
  input  logic [3:0]            fence_status_engine_i,
  output logic [3:0]            fence_status_o
);
  import npu_rtl_pkg::*;

  logic [DATA_W-1:0] dma_read0_data;
  logic [DATA_W-1:0] dma_read1_data;
  logic [DATA_W-1:0] dma_read2_data;
  logic [DATA_W-1:0] matrix_read0_data;
  logic [DATA_W-1:0] matrix_read1_data;
  logic [DATA_W-1:0] matrix_read2_data;
  logic [DATA_W-1:0] vector_read0_data;
  logic [DATA_W-1:0] vector_read1_data;
  logic [DATA_W-1:0] vector_read2_data;
  logic [DATA_W-1:0] complex_read0_data;
  logic [DATA_W-1:0] complex_read1_data;
  logic [DATA_W-1:0] complex_read2_data;
  logic [3:0] dma_fence_status;
  logic [3:0] matrix_fence_status;
  logic [3:0] vector_fence_status;
  logic [3:0] complex_fence_status;

  npu_scheduler_result_ram #(
    .TASK_SLOTS(TASK_SLOTS), .DATA_W(DATA_W)
  ) u_dma_result_ram (
    .clk_i(clk_i),
    .write_valid_i(dma_write_valid_i),
    .write_addr_i(dma_write_addr_i),
    .write_data_i(dma_write_data_i),
    .read0_addr_i(read0_addr_i), .read0_data_o(dma_read0_data),
    .read1_addr_i(read1_addr_i), .read1_data_o(dma_read1_data),
    .read2_addr_i(read2_addr_i), .read2_data_o(dma_read2_data)
  );

  npu_scheduler_result_ram #(
    .TASK_SLOTS(TASK_SLOTS), .DATA_W(DATA_W)
  ) u_matrix_result_ram (
    .clk_i(clk_i),
    .write_valid_i(matrix_write_valid_i),
    .write_addr_i(matrix_write_addr_i),
    .write_data_i(matrix_write_data_i),
    .read0_addr_i(read0_addr_i), .read0_data_o(matrix_read0_data),
    .read1_addr_i(read1_addr_i), .read1_data_o(matrix_read1_data),
    .read2_addr_i(read2_addr_i), .read2_data_o(matrix_read2_data)
  );

  npu_scheduler_result_ram #(
    .TASK_SLOTS(TASK_SLOTS), .DATA_W(DATA_W)
  ) u_vector_result_ram (
    .clk_i(clk_i),
    .write_valid_i(vector_write_valid_i),
    .write_addr_i(vector_write_addr_i),
    .write_data_i(vector_write_data_i),
    .read0_addr_i(read0_addr_i), .read0_data_o(vector_read0_data),
    .read1_addr_i(read1_addr_i), .read1_data_o(vector_read1_data),
    .read2_addr_i(read2_addr_i), .read2_data_o(vector_read2_data)
  );

  npu_scheduler_result_ram #(
    .TASK_SLOTS(TASK_SLOTS), .DATA_W(DATA_W)
  ) u_complex_result_ram (
    .clk_i(clk_i),
    .write_valid_i(complex_write_valid_i),
    .write_addr_i(complex_write_addr_i),
    .write_data_i(complex_write_data_i),
    .read0_addr_i(read0_addr_i), .read0_data_o(complex_read0_data),
    .read1_addr_i(read1_addr_i), .read1_data_o(complex_read1_data),
    .read2_addr_i(read2_addr_i), .read2_data_o(complex_read2_data)
  );

  npu_scheduler_status_ram #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_dma_status_ram (
    .clk_i(clk_i),
    .write_valid_i(dma_write_valid_i),
    .write_addr_i(dma_write_addr_i),
    .write_data_i(dma_write_data_i[DATA_W-1 -: 4]),
    .read_addr_i(fence_status_addr_i),
    .read_data_o(dma_fence_status)
  );

  npu_scheduler_status_ram #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_matrix_status_ram (
    .clk_i(clk_i),
    .write_valid_i(matrix_write_valid_i),
    .write_addr_i(matrix_write_addr_i),
    .write_data_i(matrix_write_data_i[DATA_W-1 -: 4]),
    .read_addr_i(fence_status_addr_i),
    .read_data_o(matrix_fence_status)
  );

  npu_scheduler_status_ram #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_vector_status_ram (
    .clk_i(clk_i),
    .write_valid_i(vector_write_valid_i),
    .write_addr_i(vector_write_addr_i),
    .write_data_i(vector_write_data_i[DATA_W-1 -: 4]),
    .read_addr_i(fence_status_addr_i),
    .read_data_o(vector_fence_status)
  );

  npu_scheduler_status_ram #(
    .TASK_SLOTS(TASK_SLOTS)
  ) u_complex_status_ram (
    .clk_i(clk_i),
    .write_valid_i(complex_write_valid_i),
    .write_addr_i(complex_write_addr_i),
    .write_data_i(complex_write_data_i[DATA_W-1 -: 4]),
    .read_addr_i(fence_status_addr_i),
    .read_data_o(complex_fence_status)
  );

  always_comb begin
    unique case (read0_engine_i)
      NPU_ENGINE_DMA:     read0_data_o = dma_read0_data;
      NPU_ENGINE_MATRIX:  read0_data_o = matrix_read0_data;
      NPU_ENGINE_VECTOR:  read0_data_o = vector_read0_data;
      NPU_ENGINE_COMPLEX: read0_data_o = complex_read0_data;
      default:            read0_data_o = '0;
    endcase
    unique case (read1_engine_i)
      NPU_ENGINE_DMA:     read1_data_o = dma_read1_data;
      NPU_ENGINE_MATRIX:  read1_data_o = matrix_read1_data;
      NPU_ENGINE_VECTOR:  read1_data_o = vector_read1_data;
      NPU_ENGINE_COMPLEX: read1_data_o = complex_read1_data;
      default:            read1_data_o = '0;
    endcase
    unique case (read2_engine_i)
      NPU_ENGINE_DMA:     read2_data_o = dma_read2_data;
      NPU_ENGINE_MATRIX:  read2_data_o = matrix_read2_data;
      NPU_ENGINE_VECTOR:  read2_data_o = vector_read2_data;
      NPU_ENGINE_COMPLEX: read2_data_o = complex_read2_data;
      default:            read2_data_o = '0;
    endcase
    unique case (fence_status_engine_i)
      NPU_ENGINE_DMA:     fence_status_o = dma_fence_status;
      NPU_ENGINE_MATRIX:  fence_status_o = matrix_fence_status;
      NPU_ENGINE_VECTOR:  fence_status_o = vector_fence_status;
      NPU_ENGINE_COMPLEX: fence_status_o = complex_fence_status;
      default:            fence_status_o = NPU_STATUS_SUCCESS[3:0];
    endcase
  end
endmodule
