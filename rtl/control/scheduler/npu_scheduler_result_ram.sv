/*
 * One engine's terminal result payload store.
 *
 * Each engine has at most one completion interface write per cycle. Three
 * identical shallow memories provide independent asynchronous reads for the
 * completion channel, task-query channel, and AXI control-query channel.
 * The memories are payload only and require no reset; scheduler state and
 * error-stage bits decide whether a stored engine result is visible.
 */
module npu_scheduler_result_ram #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned DATA_W = 112,
  localparam int unsigned TASK_IDX_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS)
) (
  input  logic                  clk_i,
  input  logic                  write_valid_i,
  input  logic [TASK_IDX_W-1:0] write_addr_i,
  input  logic [DATA_W-1:0]     write_data_i,
  input  logic [TASK_IDX_W-1:0] read0_addr_i,
  output logic [DATA_W-1:0]     read0_data_o,
  input  logic [TASK_IDX_W-1:0] read1_addr_i,
  output logic [DATA_W-1:0]     read1_data_o,
  input  logic [TASK_IDX_W-1:0] read2_addr_i,
  output logic [DATA_W-1:0]     read2_data_o
);
  logic [DATA_W-1:0] read0_memory_q [0:TASK_SLOTS-1];
  logic [DATA_W-1:0] read1_memory_q [0:TASK_SLOTS-1];
  logic [DATA_W-1:0] read2_memory_q [0:TASK_SLOTS-1];

  always_ff @(posedge clk_i) begin
    if (write_valid_i) begin
      read0_memory_q[write_addr_i] <= write_data_i;
      read1_memory_q[write_addr_i] <= write_data_i;
      read2_memory_q[write_addr_i] <= write_data_i;
    end
  end

  assign read0_data_o = read0_memory_q[read0_addr_i];
  assign read1_data_o = read1_memory_q[read1_addr_i];
  assign read2_data_o = read2_memory_q[read2_addr_i];
endmodule
