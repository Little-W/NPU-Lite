module dip_systolic_array #(
  parameter int unsigned ARRAY_N = 16
) (
  input  logic                          clk_i,
  input  logic                          reset_n,
  input  logic [1:0]                    mode_i,

  input  logic                          weight_valid_i,
  input  logic [ARRAY_N * 16 - 1:0]     weight_row_i,

  input  logic                          data_valid_i,
  input  logic [ARRAY_N * 16 - 1:0]     data_row_i,

  output logic                          data_ready_o,

  output logic                          result_valid_o,
  output logic [ARRAY_N * 32 - 1:0]     result_row_o,
  output logic [ARRAY_N * 2 * 64 - 1:0] result_accum_row_o
);

  localparam logic [1:0] MODE_INT16 = 2'd0;
  localparam logic [1:0] MODE_INT8 = 2'd1;

  logic signed [15:0] data_to_pe [0:ARRAY_N-1][0:ARRAY_N-1];
  logic signed [15:0] data_from_pe [0:ARRAY_N-1][0:ARRAY_N-1];
  logic signed [15:0] weight_to_pe [0:ARRAY_N-1][0:ARRAY_N-1];
  logic signed [15:0] weight_from_pe [0:ARRAY_N-1][0:ARRAY_N-1];
  logic signed [63:0] psum_to_pe [0:ARRAY_N-1][0:ARRAY_N-1];
  logic signed [63:0] psum_from_pe [0:ARRAY_N-1][0:ARRAY_N-1];

  logic [ARRAY_N-1:0] data_valid_q;
  logic [ARRAY_N-1:0] psum_valid_q;
  logic result_valid_q;
  logic signed [63:0] result_psum_q [0:ARRAY_N-1];
  // INT8 uses one input row per output row.  A one-entry holding register
  // prevents the command interface from presenting the next row while the
  // array is still draining the current row.
  logic [ARRAY_N * 16 - 1:0] int8_pending_row_q;
  logic int8_pending_valid_q;
  logic [ARRAY_N-1:0] pe_en;
  logic [ARRAY_N-1:0] mul_en;
  logic [ARRAY_N-1:0] adder_en;
  logic contribution_valid [0:ARRAY_N-1][0:ARRAY_N-1];
  logic pe_ready [0:ARRAY_N-1][0:ARRAY_N-1];
  logic pe_array_ready;
  logic unused_bottom_forwarding;

  wire mode_supported = mode_i == MODE_INT16 || mode_i == MODE_INT8;
  wire int8_mode = mode_i == MODE_INT8;
  always_comb begin
    pe_array_ready = 1'b1;
    for (int ready_row = 0; ready_row < ARRAY_N; ready_row++) begin
      for (int ready_col = 0; ready_col < ARRAY_N; ready_col++) begin
        if (!pe_ready[ready_row][ready_col])
          pe_array_ready = 1'b0;
      end
    end
  end

  wire array_idle = !(|data_valid_q) && !(|psum_valid_q) &&
                     !result_valid_q && pe_array_ready;
  wire [ARRAY_N * 16 - 1:0] data_row_for_pe =
    int8_mode ? int8_pending_row_q : data_row_i;

  wire int8_token_start = int8_pending_valid_q && array_idle;
  assign pe_en[0] = mode_supported &&
                    (int8_mode ? int8_token_start : data_valid_i);
  assign adder_en[0] = contribution_valid[0][0];
  assign data_ready_o = int8_mode ?
                        (!int8_pending_valid_q && array_idle) :
                        pe_ready[0][0];

  generate
    for (genvar mul_row = 0; mul_row < ARRAY_N; mul_row++) begin : gen_mul_control
      assign mul_en[mul_row] = int8_mode ?
                               (data_valid_q[mul_row] &&
                                pe_ready[mul_row][0]) :
                               data_valid_q[mul_row];
    end
    for (genvar row = 1; row < ARRAY_N; row++) begin : gen_row_control
      assign pe_en[row] = data_valid_q[row-1];
      assign adder_en[row] =
        contribution_valid[row][0] && psum_valid_q[row-1];
    end
  endgenerate

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      data_valid_q <= '0;
      psum_valid_q <= '0;
      result_valid_q <= 1'b0;
      int8_pending_row_q <= '0;
      int8_pending_valid_q <= 1'b0;
      for (int col = 0; col < ARRAY_N; col++)
        result_psum_q[col] <= 64'sd0;
    end else begin
      if (int8_mode)
        data_valid_q[0] <= pe_en[0] && !mul_en[0];
      else
        data_valid_q[0] <= data_valid_i && mode_supported;
      psum_valid_q[0] <= adder_en[0];

      for (int row = 1; row < ARRAY_N; row++) begin
        if (int8_mode)
          data_valid_q[row] <= pe_en[row] && !mul_en[row];
        else
          data_valid_q[row] <= data_valid_q[row-1];
        psum_valid_q[row] <= adder_en[row];
      end
      result_valid_q <= psum_valid_q[ARRAY_N-1];
      if (psum_valid_q[ARRAY_N-1]) begin
        for (int col = 0; col < ARRAY_N; col++)
          result_psum_q[col] <= psum_from_pe[ARRAY_N-1][col];
      end

      if (int8_mode) begin
        if (data_valid_i && data_ready_o) begin
          int8_pending_row_q <= data_row_i;
          int8_pending_valid_q <= 1'b1;
        end else if (int8_token_start) begin
          int8_pending_valid_q <= 1'b0;
        end
      end else begin
        int8_pending_valid_q <= 1'b0;
      end
    end
  end

  generate
    for (genvar row = 0; row < ARRAY_N; row++) begin : gen_pe_row
      for (genvar col = 0; col < ARRAY_N; col++) begin : gen_pe_col
        localparam int unsigned RIGHT_NEIGHBOR_COL =
          (col + 1) % ARRAY_N;

        if (row == 0) begin : gen_top_inputs
          assign data_to_pe[row][col] =
            $signed(data_row_for_pe[col * 16 +: 16]);
          assign weight_to_pe[row][col] =
            $signed(weight_row_i[col * 16 +: 16]);
          assign psum_to_pe[row][col] = '0;
        end else begin : gen_internal_inputs
          localparam int unsigned DIAGONAL_SOURCE_COL =
            (col + 1) % ARRAY_N;

          assign data_to_pe[row][col] =
            data_from_pe[row-1][DIAGONAL_SOURCE_COL];
          assign weight_to_pe[row][col] =
            weight_from_pe[row-1][col];
          assign psum_to_pe[row][col] =
            psum_from_pe[row-1][col];
        end

        dip_pe u_pe (
          .clk_i(clk_i),
          .reset_n(reset_n),
          .mode_i(mode_i),
          .wshift_i(weight_valid_i && mode_supported),
          .pe_en_i(pe_en[row]),
          .mul_en_i(mul_en[row]),
          .reassemble_en_i(1'b0),
          .reduce_en_i(1'b0),
          .adder_en_i(adder_en[row]),
          .data_i(data_to_pe[row][col]),
          .data_neighbor_i(
            data_from_pe[row][RIGHT_NEIGHBOR_COL]
          ),
          .weight_i(weight_to_pe[row][col]),
          .psum_i(psum_to_pe[row][col]),
          .data_o(data_from_pe[row][col]),
          .weight_o(weight_from_pe[row][col]),
          .psum_o(psum_from_pe[row][col]),
          .contribution_valid_o(contribution_valid[row][col]),
          .ready_o(pe_ready[row][col])
        );
      end
    end

    for (genvar col = 0; col < ARRAY_N; col++) begin : gen_result_bus
      always_comb begin
        result_row_o[col * 32 +: 32] = '0;
        result_accum_row_o[col * 2 * 64 +: 2 * 64] = '0;
        case (mode_i)
          MODE_INT16: begin
            result_row_o[col * 32 +: 32] =
              result_psum_q[col][31:0];
            result_accum_row_o[col * 2 * 64 +: 64] =
              result_psum_q[col];
          end

          MODE_INT8: begin
            result_row_o[col * 32 +: 16] =
              result_psum_q[col][15:0];
            result_row_o[col * 32 + 16 +: 16] =
              result_psum_q[col][32 +: 16];
            result_accum_row_o[col * 2 * 64 +: 64] =
              {{32{result_psum_q[col][31]}},
               result_psum_q[col][31:0]};
            result_accum_row_o[col * 2 * 64 + 64 +: 64] =
              {{32{result_psum_q[col][63]}},
               result_psum_q[col][63:32]};
          end

          default: begin
            result_row_o[col * 32 +: 32] = '0;
          end
        endcase
      end
    end
  endgenerate

  assign result_valid_o = result_valid_q;
  assign unused_bottom_forwarding =
    ^data_from_pe[ARRAY_N-1][0] ^
    ^weight_from_pe[ARRAY_N-1][0];

  initial begin
    if (ARRAY_N < 1)
      $fatal(1, "dip_systolic_array ARRAY_N must be at least one");
  end

endmodule
