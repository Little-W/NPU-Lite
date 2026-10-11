/*
 * The task table uses the task state as its validity bit, so instruction
 * payload storage does not need reset initialization.  Keep the payload in a
 * synchronous one-read/one-write memory and register its read data.  This
 * avoids coupling 128 payload bits per slot to the scheduler's asynchronous
 * reset and removes the many asynchronous read ports that would otherwise
 * force the array into flip-flops.
 */
module npu_task_cmd_sync_mem #(
  parameter int unsigned TASK_SLOTS = 16,
  localparam int unsigned TASK_IDX_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS)
) (
  input  logic                  clk_i,
  input  logic                  write_valid_i,
  input  logic [TASK_IDX_W-1:0] write_addr_i,
  input  logic [127:0]          write_data_i,
  input  logic                  read_valid_i,
  input  logic [TASK_IDX_W-1:0] read_addr_i,
  output logic [127:0]          read_data_o
);
  logic [127:0] memory_q [0:TASK_SLOTS-1];

  always_ff @(posedge clk_i) begin
    if (write_valid_i)
      memory_q[write_addr_i] <= write_data_i;
    if (read_valid_i)
      read_data_o <= memory_q[read_addr_i];
  end
endmodule
