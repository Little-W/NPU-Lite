module npu_cmd_fifo_payload_ram #(
  parameter int unsigned DATA_W = 128,
  parameter int unsigned RAM_DEPTH = 8,
  localparam int unsigned BANK_W = DATA_W / 2,
  localparam int unsigned ADDR_W =
    (RAM_DEPTH <= 1) ? 1 : $clog2(RAM_DEPTH)
) (
  input  logic              clk_i,
  input  logic              wr_en_i,
  input  logic [ADDR_W-1:0] wr_addr_i,
  input  logic [DATA_W-1:0] wr_data_i,
  input  logic [ADDR_W-1:0] rd_addr_i,
  output logic [DATA_W-1:0] rd_data_o
);
  logic [BANK_W-1:0] ram_low_q [0:RAM_DEPTH-1];
  logic [BANK_W-1:0] ram_high_q [0:RAM_DEPTH-1];

  always_ff @(posedge clk_i) begin
    if (wr_en_i) begin
      ram_low_q[wr_addr_i] <= wr_data_i[BANK_W-1:0];
      ram_high_q[wr_addr_i] <= wr_data_i[DATA_W-1:BANK_W];
    end
    rd_data_o[BANK_W-1:0] <= ram_low_q[rd_addr_i];
    rd_data_o[DATA_W-1:BANK_W] <= ram_high_q[rd_addr_i];
  end

  initial begin
    if ((DATA_W == 0) || ((DATA_W % 2) != 0)) begin
      $error("DATA_W must be a positive even number");
    end
    if (RAM_DEPTH == 0) begin
      $error("RAM_DEPTH must be greater than zero");
    end
  end
endmodule
