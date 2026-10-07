/* Column-stream group merge using the shared MQR4 multiplier and shifter.
 * One column is prepared/issued every two cycles. The two-entry metadata
 * FIFO covers the fixed four-cycle multiplier latency; results retire through
 * registered shift/add/commit boundaries. Once all inputs and tags have been
 * captured, released_o permits the next profile to reuse the parent table.
 */
module npu_matrix_mqr4_accum_pipeline (
  input logic clk_i, reset_n, start_i,
  input logic [4:0] columns_i,
  input logic first_group_i,
  output logic [3:0] select_column_o,
  input logic signed [31:0] partial_i, activation_sum_i,
  input logic signed [7:0] weight_zero_i,
  input logic [30:0] weight_multiplier_i,
  input logic [7:0] weight_shift_i, common_shift_i,
  input logic signed [63:0] wide_i,
  output logic mul_start_o,
  input logic mul_ready_i, mul_valid_i, mul_overflow_i,
  output logic signed [63:0] mul_value_o,
  output logic [30:0] mul_multiplier_o,
  input logic signed [94:0] mul_result_i,
  output logic signed [79:0] shift_operand_o,
  output logic [3:0] shift_amount_o,
  input logic signed [79:0] shift_result_i,
  output logic commit_valid_o,
  output logic [3:0] commit_column_o,
  output logic signed [63:0] commit_value_o,
  output logic [7:0] commit_shift_o,
  output logic released_o, done_o, error_o
);
  logic running_q, issued_all_q, failed_q;
  logic phase_q;
  logic [3:0] issue_column_q;
  logic [4:0] outstanding_q;
  logic prep_valid_q;
  logic signed [32:0] prep_partial_q;
  logic [30:0] prep_multiplier_q;
  logic signed [63:0] prep_existing_q;
  logic [3:0] prep_product_shift_q;
  logic [7:0] prep_shift_q;
  logic prep_error_q;
  logic meta_ready, meta_valid, unused_meta_empty;
  logic [81:0] meta_data;
  wire [3:0] return_column = meta_data[81:78];
  wire signed [63:0] return_existing = $signed(meta_data[77:14]);
  wire [3:0] return_product_shift = meta_data[13:10];
  wire [7:0] return_shift = meta_data[9:2];
  wire return_error = |meta_data[1:0];
  wire issue_fire = running_q && !failed_q && !issued_all_q &&
      phase_q == 1'b1 && prep_valid_q && meta_ready && mul_ready_i;
  wire response_fire = running_q && mul_valid_i && meta_valid;
  wire prepare_fire = running_q && !failed_q && !issued_all_q &&
      phase_q == 1'b0 && !response_fire;
  wire start_fire = start_i && !running_q;
  wire existing_shift_needed = !first_group_i && weight_shift_i > common_shift_i;
  wire product_shift_needed = !first_group_i && common_shift_i > weight_shift_i;
  wire [7:0] existing_shift = weight_shift_i-common_shift_i;
  wire [7:0] product_shift = common_shift_i-weight_shift_i;
  wire range_error = (existing_shift_needed && existing_shift > 8'd15) ||
                     (product_shift_needed && product_shift > 8'd15);
  logic add_valid_q, add_error_q;
  logic [3:0] add_column_q;
  logic [7:0] add_shift_q;
  logic signed [63:0] add_product_q, add_existing_q;
  logic signed [64:0] add_sum;
  logic commit_valid_q, commit_error_q;

  assign select_column_o = issue_column_q;
  assign mul_start_o = issue_fire;
  assign mul_value_o = {{31{prep_partial_q[32]}},prep_partial_q};
  assign mul_multiplier_o = prep_multiplier_q;
  assign commit_valid_o = commit_valid_q && !commit_error_q && !failed_q;
  assign error_o = failed_q;
  assign released_o = running_q && issued_all_q;
  assign add_sum = $signed({add_product_q[63],add_product_q}) +
                   $signed({add_existing_q[63],add_existing_q});

  npu_sync_fifo #(.WIDTH(82), .DEPTH(2), .CUT_READY(1'b0)) u_metadata_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(start_fire),
    .s_valid_i(issue_fire), .s_ready_o(meta_ready),
    .s_data_i({issue_column_q,prep_existing_q,prep_product_shift_q,
               prep_shift_q,1'b0,prep_error_q}),
    .m_valid_o(meta_valid), .m_ready_i(response_fire),
    .m_data_o(meta_data), .empty_after_o(unused_meta_empty)
  );

  /* One barrel shifter is time-shared with the parent FINAL/summary path.
   * At II=2, an ordinary multiply return lands in the issue phase. Giving returns
   * priority also preserves correctness if issue stalls at the FIFO boundary.
   */
  always @* begin
    shift_operand_o = {{16{wide_i[63]}},wide_i};
    shift_amount_o = existing_shift_needed && existing_shift <= 8'd15
        ? existing_shift[3:0] : 4'd0;
    if (response_fire) begin
      shift_operand_o = {{16{mul_result_i[63]}},mul_result_i[63:0]};
      shift_amount_o = return_product_shift;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      running_q <= 1'b0; issued_all_q <= 1'b0; failed_q <= 1'b0;
      phase_q <= 0; issue_column_q <= 0; outstanding_q <= 0;
      prep_valid_q <= 0; prep_partial_q <= 0; prep_multiplier_q <= 0;
      prep_existing_q <= 0; prep_product_shift_q <= 0;
      prep_shift_q <= 0; prep_error_q <= 0;
      add_valid_q <= 0; add_error_q <= 0; add_column_q <= 0;
      add_shift_q <= 0; add_product_q <= 0; add_existing_q <= 0;
      commit_valid_q <= 0; commit_error_q <= 0;
      commit_column_o <= 0; commit_value_o <= 0; commit_shift_o <= 0;
      done_o <= 0;
    end else begin
      done_o <= 1'b0;
      add_valid_q <= response_fire;
      commit_valid_q <= add_valid_q;
      if (start_fire) begin
        running_q <= 1'b1; issued_all_q <= 1'b0; failed_q <= 1'b0;
        phase_q <= 0; issue_column_q <= 0; outstanding_q <= 0;
        prep_valid_q <= 0; add_valid_q <= 0; commit_valid_q <= 0;
      end else if (running_q) begin
        if (prepare_fire) begin
          prep_partial_q <= $signed(partial_i) -
              ($signed(weight_zero_i)*$signed(activation_sum_i));
          prep_multiplier_q <= weight_multiplier_i;
          prep_existing_q <= first_group_i ? 64'sd0 : shift_result_i[63:0];
          prep_product_shift_q <= product_shift_needed && product_shift <= 8'd15
              ? product_shift[3:0] : 4'd0;
          prep_shift_q <= first_group_i || weight_shift_i > common_shift_i
              ? weight_shift_i : common_shift_i;
          prep_error_q <= range_error || (!first_group_i &&
              shift_result_i[79:64] != {16{shift_result_i[63]}});
          prep_valid_q <= 1'b1;
          phase_q <= 1'b1;
        end else if (issue_fire) begin
          prep_valid_q <= 1'b0;
          if ({1'b0,issue_column_q}+5'd1 >= columns_i)
            issued_all_q <= 1'b1;
          else issue_column_q <= issue_column_q+1'b1;
          phase_q <= 1'b0;
        end

        case ({issue_fire,commit_valid_q})
          2'b10: outstanding_q <= outstanding_q+1'b1;
          2'b01: outstanding_q <= outstanding_q-1'b1;
          default: begin end
        endcase
        if (commit_valid_q && commit_error_q) failed_q <= 1'b1;
        if (commit_valid_q && outstanding_q == 5'd1 && !issue_fire &&
            (issued_all_q || failed_q || commit_error_q)) begin
          running_q <= 1'b0;
          prep_valid_q <= 1'b0;
          done_o <= 1'b1;
        end
      end
      if (response_fire) begin
        add_product_q <= shift_result_i[63:0];
        add_existing_q <= return_existing;
        add_column_q <= return_column;
        add_shift_q <= return_shift;
        add_error_q <= return_error || mul_overflow_i ||
            mul_result_i[94:64] != {31{mul_result_i[63]}} ||
            shift_result_i[79:64] != {16{shift_result_i[63]}};
      end
      if (add_valid_q) begin
        commit_column_o <= add_column_q;
        commit_value_o <= add_sum[63:0];
        commit_shift_o <= add_shift_q;
        commit_error_q <= add_error_q || add_sum[64] != add_sum[63];
      end
    end
  end
endmodule
