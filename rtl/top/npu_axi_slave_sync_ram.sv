/*
 * Registered one-read/one-write FIFO storage used by the AXI slave front
 * end.  The data array has no reset; FIFO pointers and occupancy bits define
 * which entries may be read after reset.
 */
module npu_axi_slave_sync_ram #(
  parameter int unsigned DATA_W = 64,
  parameter int unsigned DEPTH = 16,
  localparam int unsigned ADDR_W =
    (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
  input  logic              clk_i,
  input  logic              write_en_i,
  input  logic [ADDR_W-1:0] write_addr_i,
  input  logic [DATA_W-1:0] write_data_i,
  input  logic              read_en_i,
  input  logic [ADDR_W-1:0] read_addr_i,
  output logic [DATA_W-1:0] read_data_o
);

  logic [DATA_W-1:0] memory_q [0:DEPTH-1];

  always_ff @(posedge clk_i) begin
    if (write_en_i)
      memory_q[write_addr_i] <= write_data_i;
    if (read_en_i)
      read_data_o <= memory_q[read_addr_i];
  end

endmodule
