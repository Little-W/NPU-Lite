/* Column-stream group merge using the shared GROUP_REQUANT multiplier and shifter.
 * One column is captured/prepared/issued every three cycles.
 * A 16-column group takes 48 issue cycles, below its 64 W4A8 compute cycles.
 * The two-entry metadata
 * FIFO covers the fixed four-cycle multiplier latency; results retire through
 * registered shift/add/commit boundaries. Once all inputs and tags have been
 * captured, released_o permits the next profile to reuse the parent table.
 */
module npu_matrix_group_requant_accum_pipeline (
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
  localparam logic [1:0] PH_CAPTURE = 2'd0, PH_PREPARE = 2'd1, PH_ISSUE = 2'd2;
  logic [1:0] phase_q;
  logic signed [31:0] input_partial_q, input_activation_sum_q;
  logic signed [7:0] input_zero_q;
  logic [30:0] input_multiplier_q;
  logic [7:0] input_weight_shift_q, input_common_shift_q;
  logic signed [63:0] input_wide_q;
  logic input_first_q;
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
      phase_q == PH_ISSUE && prep_valid_q && meta_ready && mul_ready_i;
  wire response_fire = running_q && mul_valid_i && meta_valid;
  wire prepare_fire = running_q && !failed_q && !issued_all_q &&
      phase_q == PH_PREPARE && !response_fire;
  wire capture_fire = running_q && !failed_q && !issued_all_q &&
      phase_q == PH_CAPTURE;
  wire start_fire = start_i && !running_q;
  wire existing_shift_needed = !input_first_q && input_weight_shift_q > input_common_shift_q;
  wire product_shift_needed = !input_first_q && input_common_shift_q > input_weight_shift_q;
  wire [7:0] existing_shift = input_weight_shift_q-input_common_shift_q;
  wire [7:0] product_shift = input_common_shift_q-input_weight_shift_q;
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
   * A multiply return can coincide with preparation after issue stalls. Returns
   * take priority; the captured column waits until the shifter becomes free.
   */
  always @* begin
    shift_operand_o = {{16{input_wide_q[63]}},input_wide_q};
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
      phase_q <= PH_CAPTURE; issue_column_q <= 0; outstanding_q <= 0;
      input_partial_q <= 0; input_activation_sum_q <= 0; input_zero_q <= 0;
      input_multiplier_q <= 0; input_weight_shift_q <= 0;
      input_common_shift_q <= 0; input_wide_q <= 0; input_first_q <= 0;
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
        phase_q <= PH_CAPTURE; issue_column_q <= 0; outstanding_q <= 0;
        input_partial_q <= 0; input_activation_sum_q <= 0; input_zero_q <= 0;
        input_multiplier_q <= 0; input_weight_shift_q <= 0;
        input_common_shift_q <= 0; input_wide_q <= 0; input_first_q <= 0;
        prep_valid_q <= 0; add_valid_q <= 0; commit_valid_q <= 0;
      end else if (running_q) begin
        if (capture_fire) begin
          input_partial_q <= partial_i;
          input_activation_sum_q <= activation_sum_i;
          input_zero_q <= weight_zero_i;
          input_multiplier_q <= weight_multiplier_i;
          input_weight_shift_q <= weight_shift_i;
          input_common_shift_q <= common_shift_i;
          input_wide_q <= wide_i;
          input_first_q <= first_group_i;
          phase_q <= PH_PREPARE;
        end else if (prepare_fire) begin
          prep_partial_q <= $signed(input_partial_q) -
              ($signed(input_zero_q)*$signed(input_activation_sum_q));
          prep_multiplier_q <= input_multiplier_q;
          prep_existing_q <= input_first_q ? 64'sd0 : shift_result_i[63:0];
          prep_product_shift_q <= product_shift_needed && product_shift <= 8'd15
              ? product_shift[3:0] : 4'd0;
          prep_shift_q <= input_first_q || input_weight_shift_q > input_common_shift_q
              ? input_weight_shift_q : input_common_shift_q;
          prep_error_q <= range_error || (!input_first_q &&
              shift_result_i[79:64] != {16{shift_result_i[63]}});
          prep_valid_q <= 1'b1;
          phase_q <= PH_ISSUE;
        end else if (issue_fire) begin
          prep_valid_q <= 1'b0;
          if ({1'b0,issue_column_q}+5'd1 >= columns_i)
            issued_all_q <= 1'b1;
          else issue_column_q <= issue_column_q+1'b1;
          phase_q <= PH_CAPTURE;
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
