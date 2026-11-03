/* 分组缩放按列流水：输入、校正/旧值对齐、乘法发射可同时工作，II=1。
 * 旧值左移与乘法返回左移使用独立组合通路，避免二者争用导致气泡。
 * 八项标签 FIFO 覆盖四级乘法及弹性入口；列号随数据前进，不随请求选择变化。
 * 全部列发射后才允许父模块复用 profile，全部结果提交后才发出 done。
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
  logic input_valid_q, captured_all_q;
  logic [3:0] input_column_q, prep_column_q;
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
  logic signed [79:0] aligned_existing;
  logic meta_ready, meta_valid, unused_meta_empty;
  logic [81:0] meta_data;
  wire [3:0] return_column = meta_data[81:78];
  wire signed [63:0] return_existing = $signed(meta_data[77:14]);
  wire [3:0] return_product_shift = meta_data[13:10];
  wire [7:0] return_shift = meta_data[9:2];
  wire return_error = |meta_data[1:0];
  wire issue_fire = running_q && !failed_q && prep_valid_q &&
      meta_ready && mul_ready_i;
  wire response_fire = running_q && mul_valid_i && meta_valid;
  wire prep_ready = !prep_valid_q || issue_fire;
  wire input_ready = !input_valid_q || prep_ready;
  wire prepare_fire = running_q && !failed_q && input_valid_q && prep_ready;
  wire capture_fire = running_q && !failed_q && !captured_all_q && input_ready;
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
  // 最后一列进入 input_* 寄存器后，所有旧 group 源操作数已归本流水所有。
  // 不必等其通过 prepare/乘法发射，父控制器即可重填 profile；乘法反压不延迟释放。
  assign released_o = running_q && captured_all_q;
  assign add_sum = $signed({add_product_q[63],add_product_q}) +
                   $signed({add_existing_q[63],add_existing_q});
  assign aligned_existing = $signed({{16{input_wide_q[63]}},input_wide_q}) <<<
      ((existing_shift_needed && existing_shift <= 8'd15) ? existing_shift[3:0] : 4'd0);

  npu_sync_fifo #(.WIDTH(82), .DEPTH(8), .CUT_READY(1'b0)) u_metadata_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(start_fire),
    .s_valid_i(issue_fire), .s_ready_o(meta_ready),
    .s_data_i({prep_column_q,prep_existing_q,prep_product_shift_q,
               prep_shift_q,1'b0,prep_error_q}),
    .m_valid_o(meta_valid), .m_ready_i(response_fire),
    .m_data_o(meta_data), .empty_after_o(unused_meta_empty)
  );

  // 父模块的移位器在 ACCUM 期间只处理乘法返回，不再与入口准备争用。
  assign shift_operand_o = {{16{mul_result_i[63]}},mul_result_i[63:0]};
  assign shift_amount_o = return_product_shift;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      running_q <= 1'b0; issued_all_q <= 1'b0; failed_q <= 1'b0;
      input_valid_q <= 0; captured_all_q <= 0;
      input_column_q <= 0; prep_column_q <= 0;
      issue_column_q <= 0; outstanding_q <= 0;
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
        input_valid_q <= 0; captured_all_q <= 0;
        input_column_q <= 0; prep_column_q <= 0;
        issue_column_q <= 0; outstanding_q <= 0;
        input_partial_q <= 0; input_activation_sum_q <= 0; input_zero_q <= 0;
        input_multiplier_q <= 0; input_weight_shift_q <= 0;
        input_common_shift_q <= 0; input_wide_q <= 0; input_first_q <= 0;
        prep_valid_q <= 0; add_valid_q <= 0; commit_valid_q <= 0;
      end else if (running_q) begin
        if (input_ready) input_valid_q <= capture_fire;
        if (prep_ready) prep_valid_q <= prepare_fire;
        if (capture_fire) begin
          input_column_q <= issue_column_q;
          input_partial_q <= partial_i;
          input_activation_sum_q <= activation_sum_i;
          input_zero_q <= weight_zero_i;
          input_multiplier_q <= weight_multiplier_i;
          input_weight_shift_q <= weight_shift_i;
          input_common_shift_q <= common_shift_i;
          input_wide_q <= wide_i;
          input_first_q <= first_group_i;
          if ({1'b0,issue_column_q}+5'd1 >= columns_i)
            captured_all_q <= 1'b1;
          else issue_column_q <= issue_column_q+1'b1;
        end
        if (prepare_fire) begin
          prep_column_q <= input_column_q;
          prep_partial_q <= $signed(input_partial_q) -
              ($signed(input_zero_q)*$signed(input_activation_sum_q));
          prep_multiplier_q <= input_multiplier_q;
          prep_existing_q <= input_first_q ? 64'sd0 : aligned_existing[63:0];
          prep_product_shift_q <= product_shift_needed && product_shift <= 8'd15
              ? product_shift[3:0] : 4'd0;
          prep_shift_q <= input_first_q || input_weight_shift_q > input_common_shift_q
              ? input_weight_shift_q : input_common_shift_q;
          prep_error_q <= range_error || (!input_first_q &&
              aligned_existing[79:64] != {16{aligned_existing[63]}});
        end
        if (issue_fire) begin
          if ({1'b0,prep_column_q}+5'd1 >= columns_i)
            issued_all_q <= 1'b1;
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
