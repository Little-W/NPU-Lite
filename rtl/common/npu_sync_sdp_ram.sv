/* Synchronous simple-dual-port payload RAM: one read and one write per
 * cycle, no content reset, held registered read output. A simultaneous
 * read/write to the same address returns the old contents (read-first).
 */
module npu_sync_sdp_ram #(
  parameter int unsigned WIDTH = 64,
  parameter int unsigned DEPTH = 16,
  parameter bit BLOCK_RAM = 1'b0,
  localparam int unsigned ADDR_WIDTH = DEPTH <= 1 ? 1 : $clog2(DEPTH)
) (
  input  logic                  clk_i,
  input  logic                  write_valid_i,
  input  logic [ADDR_WIDTH-1:0] write_addr_i,
  input  logic [WIDTH-1:0]      write_data_i,
  input  logic                  read_valid_i,
  input  logic [ADDR_WIDTH-1:0] read_addr_i,
  output logic [WIDTH-1:0]      read_data_o
);
  generate
    if (BLOCK_RAM) begin : g_block_ram
      (* ram_style = "block" *) logic [WIDTH-1:0] memory_q [0:DEPTH-1];
      always_ff @(posedge clk_i) begin
        if (write_valid_i) memory_q[write_addr_i] <= write_data_i;
        if (read_valid_i) read_data_o <= memory_q[read_addr_i];
      end
    end else begin : g_auto_ram
      logic [WIDTH-1:0] memory_q [0:DEPTH-1];
      always_ff @(posedge clk_i) begin
        if (write_valid_i) memory_q[write_addr_i] <= write_data_i;
        if (read_valid_i) read_data_o <= memory_q[read_addr_i];
      end
    end
  endgenerate

  initial begin
    if (DEPTH < 1 || WIDTH < 1)
      $fatal(1, "npu_sync_sdp_ram requires positive DEPTH and WIDTH");
  end
endmodule
