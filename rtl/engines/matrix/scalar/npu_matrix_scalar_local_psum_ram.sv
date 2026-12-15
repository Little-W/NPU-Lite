// 标量 Matrix 引擎本地部分和同步 RAM；读出寄存一拍，无内容复位。
module npu_matrix_scalar_local_psum_ram #(
  parameter int unsigned ADDR_W = 12
) (
  input  wire               clk_i,        // 时钟
  input  wire               read_en_i,    // 读使能
  input  wire               write_en_i,   // 写使能
  input  wire [ADDR_W-1:0]  addr_i,       // 读写地址
  input  wire signed [31:0] write_data_i, // 写入部分和
  output wire signed [31:0] read_data_o   // 读出部分和
);
  localparam int unsigned WORDS = 1 << ADDR_W;

  logic signed [31:0] memory_q [0:WORDS-1];
  logic signed [31:0] read_data_q;

  assign read_data_o = read_data_q;

  always_ff @(posedge clk_i) begin
    if (read_en_i)
      read_data_q <= memory_q[addr_i];
    if (write_en_i)
      memory_q[addr_i] <= write_data_i;
  end
endmodule
