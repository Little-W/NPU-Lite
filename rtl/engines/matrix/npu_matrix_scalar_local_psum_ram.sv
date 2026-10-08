/*
 * Local partial-sum storage for the scalar matrix engine.
 *
 * The registered read port keeps the RAM timing explicit: read_data_o is
 * available in the cycle after read_en_i and read_addr_i are accepted.
 * Memory contents deliberately have no reset because the engine tracks
 * validity separately.
 */
module npu_matrix_scalar_local_psum_ram #(
  parameter int unsigned ADDR_W = 12
) (
  input  logic                     clk_i,
  input  logic                     read_en_i,
  input  logic                     write_en_i,
  input  logic [ADDR_W-1:0]        addr_i,
  input  logic signed [31:0]       write_data_i,
  output logic signed [31:0]       read_data_o
);

  localparam int unsigned WORDS = 1 << ADDR_W;

  (* ram_style = "block" *) logic signed [31:0] memory_q [0:WORDS-1];

  always_ff @(posedge clk_i) begin
    if (read_en_i)
      read_data_o <= memory_q[addr_i];
    if (write_en_i)
      memory_q[addr_i] <= write_data_i;
  end

endmodule
