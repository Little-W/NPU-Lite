module npu_matrix_dip_accum_bank #(
  parameter int unsigned DEPTH = 256,
  localparam int unsigned ADDR_W =
    (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
  input  logic              clk_i,
  input  logic              write_enable_i,
  input  logic [ADDR_W-1:0] write_addr_i,
  input  logic [63:0]       write_data_i,
  input  logic              read_enable_i,
  input  logic [ADDR_W-1:0] read_addr_i,
  output logic [63:0]       read_data_o
);

  logic [63:0] memory_q [0:DEPTH-1];

  always_ff @(posedge clk_i) begin
    if (write_enable_i)
      memory_q[write_addr_i] <= write_data_i;
    if (read_enable_i)
      read_data_o <= memory_q[read_addr_i];
  end

  initial begin
    if (DEPTH < 1)
      $fatal(1, "npu_matrix_dip_accum_bank DEPTH must be positive");
  end

endmodule
