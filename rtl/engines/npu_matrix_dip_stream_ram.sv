module npu_matrix_dip_stream_ram #(
  parameter int unsigned DEPTH = 256,
  localparam int unsigned ADDR_W =
    (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
  input  logic                  clk_i,
  input  logic                  reset_n,
  input  logic                  write_enable_i,
  input  logic [ADDR_W-1:0]     write_addr_i,
  input  logic [255:0]          write_data_i,

  input  logic                  read_req_valid_i,
  output logic                  read_req_ready_o,
  input  logic [ADDR_W-1:0]     read_addr_i,
  output logic                  read_rsp_valid_o,
  input  logic                  read_rsp_ready_i,
  output logic [255:0]          read_data_o
);

  logic [63:0] bank0_q [0:DEPTH-1];
  logic [63:0] bank1_q [0:DEPTH-1];
  logic [63:0] bank2_q [0:DEPTH-1];
  logic [63:0] bank3_q [0:DEPTH-1];

  assign read_req_ready_o =
    !read_rsp_valid_o || read_rsp_ready_i;

  // Keep the storage arrays in a clock-only process.  FPGA BRAM does not
  // provide asynchronous reset for stored data; putting reset in this
  // process prevents inference and turns this 64 KiB buffer into LUT logic.
  always_ff @(posedge clk_i) begin
    if (write_enable_i) begin
      bank0_q[write_addr_i] <= write_data_i[63:0];
      bank1_q[write_addr_i] <= write_data_i[127:64];
      bank2_q[write_addr_i] <= write_data_i[191:128];
      bank3_q[write_addr_i] <= write_data_i[255:192];
    end

    if (read_req_valid_i && read_req_ready_o) begin
      read_data_o[63:0] <= bank0_q[read_addr_i];
      read_data_o[127:64] <= bank1_q[read_addr_i];
      read_data_o[191:128] <= bank2_q[read_addr_i];
      read_data_o[255:192] <= bank3_q[read_addr_i];
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      read_rsp_valid_o <= 1'b0;
    else if (read_req_valid_i && read_req_ready_o)
      read_rsp_valid_o <= 1'b1;
    else if (read_rsp_valid_o && read_rsp_ready_i)
      read_rsp_valid_o <= 1'b0;
  end

  initial begin
    if (DEPTH < 1)
      $fatal(1, "npu_matrix_dip_stream_ram DEPTH must be positive");
  end

endmodule
