/*
 * One engine bank's compact terminal-status shadow.
 *
 * The payload is intentionally not reset. Scheduler task state decides when
 * a slot contains a visible engine result, and the corresponding engine
 * completion writes the status before that state becomes terminal.
 */
module npu_scheduler_status_ram #(
  parameter int unsigned TASK_SLOTS = 16,
  parameter int unsigned STATUS_W = 4,
  localparam int unsigned TASK_IDX_W =
    (TASK_SLOTS <= 1) ? 1 : $clog2(TASK_SLOTS)
) (
  input  logic                     clk_i,
  input  logic                     write_valid_i,
  input  logic [TASK_IDX_W-1:0]    write_addr_i,
  input  logic [STATUS_W-1:0]      write_data_i,
  input  logic [TASK_IDX_W-1:0]    read_addr_i,
  output logic [STATUS_W-1:0]      read_data_o
);
  logic [STATUS_W-1:0] memory_q [0:TASK_SLOTS-1];

  always_ff @(posedge clk_i) begin
    if (write_valid_i) begin
      memory_q[write_addr_i] <= write_data_i;
    end
  end

  assign read_data_o = memory_q[read_addr_i];
endmodule
