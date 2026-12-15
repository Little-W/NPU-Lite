`default_nettype none
// 用于 Yosys 综合基准测试的 L1BUF SRAM Bank 黑盒封装。
// 配合 -DNPU_L1_EXTERNAL_BANK 宏使用，防止大容量 SRAM 被展开为触发器或 LUT RAM。
(* blackbox *)
module npu_l1buf_bank #(
  parameter int unsigned ROWS = 8192,
  localparam int unsigned ROW_W = (ROWS <= 1) ? 1 : $clog2(ROWS)
) (
  input  wire logic              clk_i,
  input  wire logic              read_enable_i,
  input  wire logic [ROW_W-1:0]  read_row_i,
  output wire logic [63:0]       rdata_o,
  input  wire logic              write_enable_i,
  input  wire logic [ROW_W-1:0]  write_row_i,
  input  wire logic [63:0]       wdata_i,
  input  wire logic [7:0]        wstrb_i
);
endmodule
`default_nettype wire
