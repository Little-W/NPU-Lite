module npu_matrix_outer_local_psum_ram #(
  parameter bit ENABLE = 1'b1,
  parameter int unsigned ADDR_W = 12
) (
  input  logic              clk_i,
  input  logic              read_en_i,
  input  logic              write_en_i,
  input  logic [ADDR_W-1:0] addr_i,
  input  logic [31:0]       write_data_i,
  output logic [31:0]       read_data_o
);

  localparam int unsigned WORDS = 1 << ADDR_W;

  generate
    if (ENABLE) begin : g_ram
      (* ram_style = "block" *)
      logic [31:0] ram_q [0:WORDS-1];

      always_ff @(posedge clk_i) begin
        if (read_en_i)
          read_data_o <= ram_q[addr_i];
        if (write_en_i)
          ram_q[addr_i] <= write_data_i;
      end
    end else begin : g_no_ram
      wire unused_controls = ^{
        read_en_i,
        write_en_i,
        addr_i,
        write_data_i
      };

      always_ff @(posedge clk_i)
        read_data_o <= 32'd0;
    end
  endgenerate

endmodule
