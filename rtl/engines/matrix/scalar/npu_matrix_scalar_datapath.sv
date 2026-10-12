/*
 * Arithmetic, operand storage, partial-sum storage, and output formatting for
 * the scalar Matrix path.  The companion npu_matrix_scalar_engine module
 * owns task acceptance, descriptor checks, transfer handshakes, addresses,
 * and state transitions.  Control inputs below are one-cycle operations
 * issued by that controller.
 */
module npu_matrix_scalar_datapath (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          start_output_i,
  input  logic          capture_a_i,
  input  logic          capture_b_i,
  input  logic          pe_issue_i,
  input  logic          mac_accumulate_i,
  input  logic          local_psum_read_i,
  input  logic          local_psum_use_i,
  input  logic          local_psum_write_i,
  input  logic          add_src2_i,
  input  logic          add_bias_i,
  input  logic          capture_requant_i,
  input  logic [39:0]   requant_entry_i,
  input  logic          epilogue_start_i,
  input  logic          requant_mul_i,
  input  logic          requant_abs_i,
  input  logic          requant_shift_i,
  input  logic          requant_round_i,
  input  logic          requant_increment_i,
  input  logic          requant_sign_i,
  input  logic          requant_narrow_i,
  input  logic          requant_zero_point_i,
  input  logic          epilogue_clip_i,

  input  logic [7:0]    opcode_i,
  input  logic [1:0]    a_dtype_i,
  input  logic [1:0]    b_dtype_i,
  input  logic [1:0]    c_dtype_i,
  input  logic [7:0]    overflow_mode_i,
  input  logic          relu_enable_i,
  input  logic          requant_enable_i,
  input  logic [1:0]    round_mode_i,
  input  logic signed [31:0] output_zero_point_i,
  input  logic [2:0]    a_byte_offset_i,
  input  logic [2:0]    b_byte_offset_i,
  input  logic [2:0]    c_byte_offset_i,
  input  logic [2:0]    src2_byte_offset_i,
  input  logic [2:0]    bias_byte_offset_i,
  input  logic [11:0]   local_psum_index_i,
  input  logic [63:0]   l1_rdata_i,
  input  logic [511:0]  pe_rsp_elements_i,

  output logic          pe_req_valid_o,
  output logic [10:0]   pe_req_local_tag_o,
  output logic          pe_req_elementwise_o,
  output logic [1:0]    pe_req_dtype_a_o,
  output logic [1:0]    pe_req_dtype_b_o,
  output logic [3:0]    pe_req_group_enable_o,
  output logic [255:0]  pe_req_operand_a_o,
  output logic [255:0]  pe_req_operand_b_o,

  output logic [63:0]   write_wdata_o,
  output logic [7:0]    write_wstrb_o,
  output logic          local_psum_overflow_o,
  output logic          requant_mul_phase_o,
  output logic          requant_shift_positive_o,
  output logic          epilogue_clip_overflow_o,
  output logic signed [127:0] requant_product_o,
  output logic signed [63:0] epilogue_value_o
);

  import npu_engine_pkg::*;

  localparam logic [10:0] SCALAR_PE_TAG = 11'h001;

  logic signed [15:0] a_value_q;
  logic signed [15:0] b_value_q;
  // 内部用 carry-save 保存同一个 64 位部分和；只在输出/溢出判定时传播进位。
  logic [63:0] accum_sum_q,accum_carry_q;
  wire signed [63:0] accum_q=accum_sum_q+accum_carry_q;
  logic signed [31:0] pe_mac_result_q;
  logic pe_mac_commit_q;
  logic signed [31:0] result_q;
  logic signed [63:0] epilogue_input_q;
  logic signed [63:0] epilogue_value_q;
  logic signed [64:0] requant_high_product_q;
  logic [63:0] requant_low_product_q;
  logic requant_mul_phase_q;
  // INT64 × UINT32 的完整有符号乘积位于 [-2^95, 2^95)，96 位足够。
  // 右移前绝对值、右移商和舍入后绝对值同样不超过该范围；
  // 左移与最终溢出判断仍保留 128 位，保持 signed shift=-128..127 的截断语义。
  logic signed [95:0] requant_product_q;
  logic requant_negative_q;
  logic signed [7:0] requant_shift_q;
  logic [1:0] requant_round_q;
  logic [95:0] requant_magnitude_q;
  logic [95:0] requant_quotient_q;
  logic requant_guard_q;
  logic requant_sticky_q;
  logic requant_increment_q;
  logic [95:0] requant_rounded_magnitude_q;
  logic signed [127:0] requant_shifted_q;
  logic signed [63:0] requant_narrow_q;
  logic [39:0] requant_entry_q;
  logic [63:0] rmw_beat_q;
  logic signed [31:0] local_psum_read_q;

  wire unused_pe_rsp_elements_upper = ^pe_rsp_elements_i[511:32];

  wire signed [64:0] requant_product_high =
    requant_high_product_q +
    $signed({33'd0, requant_low_product_q[63:32]});
  wire local_psum_overflow =
    accum_q < dtype_min(NPU_DTYPE_INT32) ||
    accum_q > dtype_max(NPU_DTYPE_INT32);
  wire epilogue_clip_overflow =
    epilogue_value_q < dtype_min(c_dtype_i) ||
    epilogue_value_q > dtype_max(c_dtype_i);

  // A single bidirectional shifter retains quotient, guard and sticky bits.
  // Positive shifts use magnitude for rounding; negative shifts reverse the
  // signed product before and after the same right-shift network. Shift 128
  // has the original 128-bit wrap-to-zero behavior.
  function automatic logic [127:0] reverse_bits(input logic [127:0] value);
    for (integer bit_index = 0; bit_index < 128; bit_index = bit_index + 1)
      reverse_bits[bit_index] = value[127-bit_index];
  endfunction

  function automatic logic [129:0] shift_right_jam(
    input logic [127:0] value,
    input logic [6:0] amount
  );
    logic [128:0] shifted;
    logic sticky;
    begin
      shifted = {value, 1'b0};
      sticky = 1'b0;
      for (integer stage = 0; stage < 7; stage = stage + 1) begin
        if (amount[stage]) begin
          // Constant stage masks infer only the bits discarded at this stage.
          sticky = sticky || (|(shifted & ((129'd1 << (1 << stage))-129'd1)));
          shifted = shifted >> (1 << stage);
        end
      end
      return {shifted, sticky};
    end
  endfunction

  wire [7:0] requant_shift_amount = requant_shift_q[7] ?
    (~$unsigned(requant_shift_q) + 8'd1) : $unsigned(requant_shift_q);
  wire [127:0] requant_shift_operand = requant_shift_q <= 0 ?
    reverse_bits({{32{requant_product_q[95]}}, requant_product_q}) :
    {32'd0, requant_magnitude_q};
  wire [129:0] requant_shift_jam =
    shift_right_jam(requant_shift_operand, requant_shift_amount[6:0]);
  wire [127:0] requant_shift_left_result = requant_shift_amount[7] ?
    128'd0 : reverse_bits(requant_shift_jam[129:2]);

  function automatic logic signed [31:0] local_psum_result(
    input logic signed [63:0] value,
    input logic [7:0] overflow
  );
    begin
      if (overflow == 8'd2)
        return 32'(wrap_to_dtype(value[31:0], NPU_DTYPE_INT32));
      return 32'(clip_to_dtype(value, NPU_DTYPE_INT32));
    end
  endfunction

  npu_matrix_scalar_local_psum_ram #(
    .ADDR_W(12)
  ) u_local_psum_ram (
    .clk_i(clk_i),
    .read_en_i(local_psum_read_i),
    .write_en_i(local_psum_write_i),
    .addr_i(local_psum_index_i),
    .write_data_i(local_psum_result(accum_q, overflow_mode_i)),
    .read_data_o(local_psum_read_q)
  );

  always_comb begin
    pe_req_valid_o = 1'b0;
    pe_req_local_tag_o = SCALAR_PE_TAG;
    pe_req_elementwise_o = 1'b1;
    pe_req_dtype_a_o = a_dtype_i;
    pe_req_dtype_b_o = b_dtype_i;
    pe_req_group_enable_o = 4'b0001;
    pe_req_operand_a_o = 256'd0;
    pe_req_operand_b_o = 256'd0;
    pe_req_operand_a_o[15:0] = a_value_q;
    pe_req_operand_b_o[15:0] = b_value_q;
    pe_req_valid_o = pe_issue_i;

    write_wdata_o = store_element_data(
      rmw_beat_q, result_q[31:0], c_byte_offset_i, c_dtype_i
    );
    write_wstrb_o = store_element_strb(c_byte_offset_i, c_dtype_i);
  end

  assign local_psum_overflow_o = local_psum_overflow;
  assign requant_mul_phase_o = requant_mul_phase_q;
  assign requant_shift_positive_o = requant_shift_q > 0;
  assign epilogue_clip_overflow_o = epilogue_clip_overflow;
  assign requant_product_o = {{32{requant_product_q[95]}}, requant_product_q};
  assign epilogue_value_o = epilogue_value_q;

  logic signed [$bits(requant_high_product_q)-1:0] requant_high_product_d;
  logic [$bits(requant_low_product_q)-1:0] requant_low_product_d;
  logic [$bits(requant_mul_phase_q)-1:0] requant_mul_phase_d;
  // 四类累加互斥复用同一加法器；按原覆盖顺序，bias > src2 > local > PE。
  logic signed [31:0] shared_addend;
  wire accumulate = pe_mac_commit_q || local_psum_use_i || add_src2_i || add_bias_i;
  always_comb begin
    shared_addend = pe_mac_result_q;
    if(local_psum_use_i) shared_addend = local_psum_read_q;
    if(add_src2_i) shared_addend = 32'(load_element(l1_rdata_i,src2_byte_offset_i,NPU_DTYPE_INT32));
    if(add_bias_i) shared_addend = 32'(load_element(l1_rdata_i,bias_byte_offset_i,NPU_DTYPE_INT32));
  end
  wire [63:0] next_sum,next_carry;
  npu_carry_save_adder #(.WIDTH(64)) u_accumulator_compressor(
    .a_i(accum_sum_q),.b_i(accum_carry_q),
    .c_i({{32{shared_addend[31]}},shared_addend}),
    .sum_o(next_sum),.carry_o(next_carry));

  logic [$bits(rmw_beat_q)-1:0] rmw_beat_d;
  logic signed [$bits(a_value_q)-1:0] a_value_d;
  logic signed [$bits(b_value_q)-1:0] b_value_d;
  logic [$bits(requant_entry_q)-1:0] requant_entry_d;
  logic signed [$bits(epilogue_input_q)-1:0] epilogue_input_d;
  logic signed [$bits(epilogue_value_q)-1:0] epilogue_value_d;
  logic signed [$bits(requant_product_q)-1:0] requant_product_d;
  logic [$bits(requant_negative_q)-1:0] requant_negative_d;
  logic signed [$bits(requant_shift_q)-1:0] requant_shift_d;
  logic [$bits(requant_round_q)-1:0] requant_round_d;
  logic [$bits(requant_magnitude_q)-1:0] requant_magnitude_d;
  logic signed [$bits(requant_shifted_q)-1:0] requant_shifted_d;
  logic [$bits(requant_quotient_q)-1:0] requant_quotient_d;
  logic requant_guard_d;
  logic requant_sticky_d;
  logic [$bits(requant_increment_q)-1:0] requant_increment_d;
  logic [$bits(requant_rounded_magnitude_q)-1:0] requant_rounded_magnitude_d;
  logic signed [$bits(requant_narrow_q)-1:0] requant_narrow_d;
  logic signed [$bits(result_q)-1:0] result_d;

  // A single combinational owner preserves state transitions and priority.
  // Valid/state registers reset asynchronously; their payload remains local
  // and reset-free, with no additional execution cycle.
  always_comb begin
    logic signed [63:0] epilogue_value;
    requant_high_product_d = requant_high_product_q;
    requant_low_product_d = requant_low_product_q;
    requant_mul_phase_d = requant_mul_phase_q;
    rmw_beat_d = rmw_beat_q;
    a_value_d = a_value_q;
    b_value_d = b_value_q;
    requant_entry_d = requant_entry_q;
    epilogue_input_d = epilogue_input_q;
    epilogue_value_d = epilogue_value_q;
    requant_product_d = requant_product_q;
    requant_negative_d = requant_negative_q;
    requant_shift_d = requant_shift_q;
    requant_round_d = requant_round_q;
    requant_magnitude_d = requant_magnitude_q;
    requant_shifted_d = requant_shifted_q;
    requant_quotient_d = requant_quotient_q;
    requant_guard_d = requant_guard_q;
    requant_sticky_d = requant_sticky_q;
    requant_increment_d = requant_increment_q;
    requant_rounded_magnitude_d = requant_rounded_magnitude_q;
    requant_narrow_d = requant_narrow_q;
    result_d = result_q;
    epilogue_value = '0;
      if (start_output_i) begin
        rmw_beat_d = 64'd0;
      end


      if (capture_a_i)
        a_value_d = 16'(load_element(
          l1_rdata_i, a_byte_offset_i, a_dtype_i
        ));

      if (capture_b_i)
        b_value_d = 16'(load_element(
          l1_rdata_i, b_byte_offset_i, b_dtype_i
        ));

      if (capture_requant_i)
        requant_entry_d = requant_entry_i;

      if (epilogue_start_i) begin
        epilogue_value = opcode_i == NPU_MATRIX_GEMM_ZERO ?
          64'sd0 : accum_q;
        if (relu_enable_i && epilogue_value < 0)
          epilogue_value = 64'sd0;
        epilogue_input_d = epilogue_value;
        if (requant_enable_i)
          requant_mul_phase_d = 1'b0;
        else
          epilogue_value_d = epilogue_value;
      end

      if (requant_mul_i) begin
        if (!requant_mul_phase_q) begin
          requant_high_product_d =
            $signed(epilogue_input_q[63:32]) *
            $signed({1'b0, requant_entry_q[31:0]});
          requant_low_product_d =
            $unsigned(epilogue_input_q[31:0]) *
            $unsigned(requant_entry_q[31:0]);
          requant_mul_phase_d = 1'b1;
        end else begin
          // 高 limb 的额外符号位冗余；显式拼接完整 96 位，避免隐式截断报警。
          requant_product_d = {
            requant_product_high[63:0],
            requant_low_product_q[31:0]
          };
          requant_mul_phase_d = 1'b0;
        end
      end

      if (requant_abs_i) begin
        requant_negative_d = requant_product_q < 0;
        requant_shift_d = $signed(requant_entry_q[39:32]);
        requant_round_d = round_mode_i;
        requant_magnitude_d = requant_product_q < 0 ?
          $unsigned(-requant_product_q) : $unsigned(requant_product_q);
      end

      if (requant_shift_i) begin
        if (requant_shift_q <= 0)
          requant_shifted_d = $signed(requant_shift_left_result);
        else begin
          requant_quotient_d = requant_shift_jam[97:2];
          requant_guard_d = requant_shift_jam[1];
          requant_sticky_d = requant_shift_jam[0];
        end
      end

      if (requant_round_i) begin
        case (requant_round_q)
          2'd0:
            requant_increment_d =
              requant_guard_q && (requant_sticky_q || requant_quotient_q[0]);
          2'd2:
            requant_increment_d =
              !requant_negative_q && (requant_guard_q || requant_sticky_q);
          2'd3:
            requant_increment_d =
              requant_negative_q && (requant_guard_q || requant_sticky_q);
          default: requant_increment_d = 1'b0;
        endcase
      end

      if (requant_increment_i)
        requant_rounded_magnitude_d =
          requant_quotient_q + {{95{1'b0}}, requant_increment_q};

      if (requant_sign_i)
        requant_shifted_d = requant_negative_q ?
          -$signed({32'd0, requant_rounded_magnitude_q}) :
          $signed({32'd0, requant_rounded_magnitude_q});

      if (requant_narrow_i) begin
        if (requant_shifted_q[127:64] !=
            {64{requant_shifted_q[63]}})
          requant_narrow_d = requant_shifted_q[127] ?
            64'sh8000_0000_0000_0000 :
            64'sh7fff_ffff_ffff_ffff;
        else
          requant_narrow_d = requant_shifted_q[63:0];
      end

      if (requant_zero_point_i)
        epilogue_value_d = requant_narrow_q +
          {{32{output_zero_point_i[31]}}, output_zero_point_i};

      if (epilogue_clip_i) begin
        if (overflow_mode_i == 8'd2)
          result_d = 32'(
            wrap_to_dtype(epilogue_value_q[31:0], c_dtype_i)
          );
        else
          result_d = 32'(clip_to_dtype(epilogue_value_q, c_dtype_i));
        rmw_beat_d = 64'd0;
      end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      requant_high_product_q <= 65'sd0;
      requant_low_product_q <= 64'd0;
      requant_mul_phase_q <= 1'b0;
      pe_mac_result_q <= 32'sd0;
      pe_mac_commit_q <= 1'b0;
    end else begin
      requant_high_product_q <= requant_high_product_d;
      requant_low_product_q <= requant_low_product_d;
      requant_mul_phase_q <= requant_mul_phase_d;
      pe_mac_commit_q <= mac_accumulate_i;
      if (mac_accumulate_i)
        pe_mac_result_q <= pe_rsp_elements_i[31:0];
    end
  end

  always_ff @(posedge clk_i) begin
      // 保持原同时请求优先级：实际累加覆盖 start_output 的清零。
      if(accumulate)begin accum_sum_q<=next_sum;accum_carry_q<=next_carry;end
      else if(start_output_i)begin accum_sum_q<='0;accum_carry_q<='0;end
      rmw_beat_q <= rmw_beat_d;
      a_value_q <= a_value_d;
      b_value_q <= b_value_d;
      requant_entry_q <= requant_entry_d;
      epilogue_input_q <= epilogue_input_d;
      epilogue_value_q <= epilogue_value_d;
      requant_product_q <= requant_product_d;
      requant_negative_q <= requant_negative_d;
      requant_shift_q <= requant_shift_d;
      requant_round_q <= requant_round_d;
      requant_magnitude_q <= requant_magnitude_d;
      requant_shifted_q <= requant_shifted_d;
      requant_quotient_q <= requant_quotient_d;
      requant_guard_q <= requant_guard_d;
      requant_sticky_q <= requant_sticky_d;
      requant_increment_q <= requant_increment_d;
      requant_rounded_magnitude_q <= requant_rounded_magnitude_d;
      requant_narrow_q <= requant_narrow_d;
      result_q <= result_d;
  end

endmodule
