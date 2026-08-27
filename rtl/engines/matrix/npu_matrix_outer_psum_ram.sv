/*
 * Local partial-sum storage for the outer-product matrix engine.
 *
 * Both accesses are sampled by clk_i.  Keeping the array in this small
 * module gives synthesis a conventional one-read/one-write synchronous RAM
 * template without relying on implementation directives.
 */
module npu_matrix_outer_psum_ram #(
  parameter int unsigned ADDR_W = 11,
  parameter int unsigned DATA_W = 64
) (
  input  logic              clk_i,
  input  logic              read_en_i,
  input  logic [ADDR_W-1:0] read_addr_i,
  output logic [DATA_W-1:0] read_data_o,
  input  logic              write_en_i,
  input  logic [ADDR_W-1:0] write_addr_i,
  input  logic [DATA_W-1:0] write_data_i
);

  localparam int unsigned WORDS = 1 << ADDR_W;

  logic [DATA_W-1:0] memory_q [0:WORDS-1];

  always_ff @(posedge clk_i) begin
    if (read_en_i)
      read_data_o <= memory_q[read_addr_i];
    if (write_en_i)
      memory_q[write_addr_i] <= write_data_i;
  end

endmodule
