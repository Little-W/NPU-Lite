/* Synthesis-only 1R1W SRAM boundary. Keep the functional controller verbatim.
 * Each bank is one 8192 x 64 macro with a dedicated synchronous read port
 * and a byte-enabled write port. Macro area/timing require characterized .db
 * views and are not included in standard-cell-only reports.
 */
module npu_l1buf_bank #(
  parameter int unsigned ROWS = 8192,
  localparam int unsigned ROW_W = (ROWS <= 1) ? 1 : $clog2(ROWS)
) (
  input logic clk_i,
  input logic read_enable_i,
  input logic [ROW_W-1:0] read_row_i,
  output logic [63:0] rdata_o,
  input logic write_enable_i,
  input logic [ROW_W-1:0] write_row_i,
  input logic [63:0] wdata_i,
  input logic [7:0] wstrb_i
);
endmodule

`define NPU_L1_EXTERNAL_BANK
`include "rtl_snapshot/memory/npu_l1buf.sv"
`undef NPU_L1_EXTERNAL_BANK
