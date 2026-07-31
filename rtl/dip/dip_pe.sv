module dip_pe (
  input  logic               clk_i,
  input  logic               reset_n,
  input  logic [1:0]         mode_i,

  input  logic               wshift_i,
  input  logic               pe_en_i,
  input  logic               mul_en_i,
  input  logic               reassemble_en_i,
  input  logic               reduce_en_i,
  input  logic               adder_en_i,

  input  logic signed [15:0] data_i,
  input  logic signed [15:0] data_neighbor_i,
  input  logic signed [15:0] weight_i,
  input  logic signed [63:0] psum_i,

  output logic signed [15:0] data_o,
  output logic signed [15:0] weight_o,
  output logic signed [63:0] psum_o,
  output logic               contribution_valid_o,
  output logic               ready_o
);

  localparam logic [1:0] MODE_INT16 = 2'b00;
  localparam logic [1:0] MODE_INT8 = 2'b01;

  logic signed [15:0] data_q;
  logic signed [15:0] weight_q;
  logic signed [47:0] mac_q;

  // This PE has one registered DSP multiply-accumulate stage.  Data,
  // weights, and partial sums move one array row per cycle, so there is no
  // per-PE arithmetic state machine in the INT16 DiP data path.
  always_ff @(posedge clk_i) begin
    if (wshift_i &&
        (mode_i == MODE_INT16 || mode_i == MODE_INT8))
      weight_q <= weight_i;

    if (pe_en_i &&
        (mode_i == MODE_INT16 || mode_i == MODE_INT8))
      data_q <= data_i;

    if (mul_en_i)
      mac_q <= $signed(data_q) * $signed(weight_q) +
               $signed(psum_i[47:0]);
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      contribution_valid_o <= 1'b0;
    else
      contribution_valid_o <= mul_en_i;
  end

  assign data_o = data_q;
  assign weight_o =
    (mode_i == MODE_INT16 || mode_i == MODE_INT8) ? weight_q : 16'sd0;
  assign psum_o = {{16{mac_q[47]}}, mac_q};
  assign ready_o = 1'b1;

  wire unused_inputs = ^data_neighbor_i ^ reassemble_en_i ^ reduce_en_i ^
                       adder_en_i ^ ^psum_i[63:48];

endmodule
