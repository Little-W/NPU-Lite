module npu_vector_datapath (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic [3:0]    l1_capture_select_i,
  input  logic          l1_capture_valid_i,
  input  logic [63:0]   l1_rdata_i,
  input  logic          mask_default_i,
  input  logic          result_zero_i,
  input  logic          exec_issue_i,
  input  logic          mul_start_i,
  input  logic          mul_rsp_active_i,
  input  logic          fast_rsp_active_i,
  input  logic [1:0]    pe_issue_mode_i,
  input  logic [1:0]    fast_mul_group_i,
  input  logic [3:0]    fast_write_index_i,
  input  logic [4:0]    fast_beat_element_count_i,

  input  logic [7:0]    opcode_i,
  input  logic [1:0]    src0_dtype_i,
  input  logic [1:0]    src1_dtype_i,
  input  logic [1:0]    src2_dtype_i,
  input  logic [1:0]    dst_dtype_i,
  input  logic [2:0]    compare_mode_i,
  input  logic [1:0]    overflow_mode_i,
  input  logic signed [31:0] scalar0_i,
  input  logic signed [31:0] scalar1_i,
  input  logic          src1_from_scalar_i,
  input  logic          src2_from_scalar_i,
  input  logic [2:0]    src0_byte_offset_i,
  input  logic [2:0]    src1_byte_offset_i,
  input  logic [2:0]    src2_byte_offset_i,
  input  logic [2:0]    dst_byte_offset_i,
  input  logic [2:0]    mask_byte_offset_i,
  input  logic          src0_nibble_high_i,
  input  logic          src1_nibble_high_i,
  input  logic          src2_nibble_high_i,
  input  logic          dst_nibble_high_i,
  input  logic          int4_capture_low_i,

  output logic [7:0]    mask_rsp_byte_o,
  output logic          exec_valid_o,
  output logic          exec_fault_o,
  output logic          mul_protocol_error_o,
  output logic          mul_numeric_fault_o,
  output logic          mul_continue_o,
  output logic          fast_protocol_error_o,
  output logic [63:0]   write_wdata_o,
  output logic [7:0]    write_wstrb_o,
  output logic [63:0]   fast_write_wdata_o,
  output logic [7:0]    fast_write_wstrb_o,

  output logic          pe_req_valid_o,
  output logic [10:0]   pe_req_local_tag_o,
  output logic          pe_req_elementwise_o,
  output logic [1:0]    pe_req_dtype_a_o,
  output logic [1:0]    pe_req_dtype_b_o,
  output logic [3:0]    pe_req_group_enable_o,
  output logic [255:0]  pe_req_operand_a_o,
  output logic [255:0]  pe_req_operand_b_o,

  input  logic          pe_rsp_valid_i,
  input  logic [10:0]   pe_rsp_local_tag_i,
  input  logic          pe_rsp_elementwise_i,
  input  logic [1:0]    pe_rsp_dtype_a_i,
  input  logic [1:0]    pe_rsp_dtype_b_i,
  input  logic [3:0]    pe_rsp_group_enable_i,
  input  logic          pe_rsp_pair_valid_i,
  input  logic          pe_rsp_error_i,
  input  logic [4:0]    pe_rsp_element_count_i,
  input  logic [511:0]  pe_rsp_elements_i
);

  import npu_engine_pkg::*;

  localparam logic [3:0] CAPTURE_MASK      = 4'd1;
  localparam logic [3:0] CAPTURE_SRC0      = 4'd2;
  localparam logic [3:0] CAPTURE_SRC1      = 4'd3;
  localparam logic [3:0] CAPTURE_SRC2      = 4'd4;
  localparam logic [3:0] CAPTURE_KEEP      = 4'd5;
  localparam logic [3:0] CAPTURE_FAST_SRC0 = 4'd6;
  localparam logic [3:0] CAPTURE_FAST_SRC1 = 4'd7;

  localparam logic [1:0] PE_ISSUE_SCALAR = 2'd1;
  localparam logic [1:0] PE_ISSUE_FAST   = 2'd2;

  logic signed [31:0] src0_value_q;
  logic signed [31:0] src1_value_q;
  logic signed [31:0] src2_value_q;
  logic signed [31:0] result_q;
  logic                mask_value_q;
  logic [63:0] fast_src0_beat_q;
  logic [63:0] fast_src1_beat_q;
  logic signed [31:0] fast_products_q [0:15];
  logic [3:0]          int4_low_result_q;

  logic signed [47:0] mul_accum_q;
  logic signed [31:0] mul_addend_q;
  logic                mul_is_fma_q;
  logic                mul_scalar_mode_q;
  logic [1:0]          mul_scalar_step_q;
  logic [1:0]          mul_dst_dtype_q;
  logic [1:0]          mul_overflow_mode_q;

  logic                 exec_pipe_valid;
  logic signed [31:0]   exec_pipe_result;
  logic                 exec_pipe_fault;
  logic signed [31:0]   src1_value;
  logic signed [31:0]   src2_value;
  logic signed [15:0]   mul_scalar_digit;
  logic signed [47:0]   mul_dst_min_value;
  logic signed [47:0]   mul_dst_max_value;
  logic signed [47:0]   mul_pe_product;
  logic signed [47:0]   mul_pe_term;
  logic signed [47:0]   mul_arithmetic_result;
  logic                 mul_overflow;
  logic signed [31:0]   mul_result_next;
  logic [63:0]          fast_product_pair;
  logic [4:0]           fast_write_index_plus_one;
  logic                 fast_write_has_second;
  logic [7:0]           int4_write_byte;
  logic [7:0]           serial_write_byte;
  logic [15:0]          serial_write_half;
  logic [31:0]          serial_write_word;

  function automatic logic signed [31:0] load_vector_element(
    input logic [63:0] beat,
    input logic [2:0]  byte_lane,
    input logic [1:0]  dtype,
    input logic        nibble_high
  );
    logic [3:0] nibble;
    begin
      nibble = nibble_high ?
        beat[byte_lane * 8 + 4 +: 4] :
        beat[byte_lane * 8 +: 4];
      if (dtype == NPU_DTYPE_INT4)
        return {{28{nibble[3]}}, nibble};
      return 32'(load_element(beat, byte_lane, dtype));
    end
  endfunction

  function automatic logic [255:0] pack_single_pe_operand(
    input logic [15:0] value,
    input logic [1:0] dtype
  );
    logic [255:0] packed_operand;
    begin
      packed_operand = 256'd0;
      case (dtype)
        NPU_DTYPE_INT16: packed_operand[15:0] = value[15:0];
        NPU_DTYPE_INT4:  packed_operand[3:0] = value[3:0];
        NPU_DTYPE_INT8: packed_operand[7:0] = value[7:0];
        default: begin end
      endcase
      return packed_operand;
    end
  endfunction

  function automatic logic [255:0] pack_fast_pe_operand(
    input logic [63:0] beat,
    input logic [1:0] dtype,
    input logic [1:0] group
  );
    logic [255:0] packed_operand;
    begin
      packed_operand = 256'd0;
      case (dtype)
        NPU_DTYPE_INT4: begin
          if (group == 2'd0)
            packed_operand[63:0] = beat;
        end
        NPU_DTYPE_INT16: begin
          case (group)
            2'd0: packed_operand[15:0] = beat[15:0];
            2'd1: packed_operand[15:0] = beat[31:16];
            2'd2: packed_operand[15:0] = beat[47:32];
            default: packed_operand[15:0] = beat[63:48];
          endcase
        end
        NPU_DTYPE_INT8: packed_operand[31:0] =
          group == 2'd0 ? beat[31:0] : beat[63:32];
        default: begin end
      endcase
      return packed_operand;
    end
  endfunction

  function automatic logic signed [15:0] scalar_digit15(
    input logic signed [31:0] value,
    input logic [1:0] digit
  );
    case (digit)
      2'd0: return $signed({1'b0, value[14:0]});
      2'd1: return $signed({1'b0, value[29:15]});
      default: return $signed({{14{value[31]}}, value[31:30]});
    endcase
  endfunction

  always_comb begin
    src1_value = src1_from_scalar_i ? scalar0_i : src1_value_q;
    src2_value = src2_from_scalar_i ? scalar1_i : src2_value_q;
    mul_scalar_digit = scalar_digit15(scalar0_i, mul_scalar_step_q);

    case (mul_dst_dtype_q)
      NPU_DTYPE_INT4: begin
        mul_dst_min_value = -48'sd8;
        mul_dst_max_value = 48'sd7;
      end
      NPU_DTYPE_INT8: begin
        mul_dst_min_value = -48'sd128;
        mul_dst_max_value = 48'sd127;
      end
      NPU_DTYPE_INT16: begin
        mul_dst_min_value = -48'sd32768;
        mul_dst_max_value = 48'sd32767;
      end
      default: begin
        mul_dst_min_value = -48'sd2147483648;
        mul_dst_max_value = 48'sd2147483647;
      end
    endcase

    mul_pe_product = $signed({
      {16{pe_rsp_elements_i[31]}}, pe_rsp_elements_i[31:0]
    });
    mul_pe_term = mul_pe_product;
    if (mul_scalar_mode_q) begin
      case (mul_scalar_step_q)
        2'd1: mul_pe_term = mul_pe_product <<< 15;
        2'd2: mul_pe_term = mul_pe_product <<< 30;
        default: begin end
      endcase
    end
    if (mul_scalar_mode_q)
      mul_arithmetic_result = mul_accum_q + mul_pe_term;
    else
      mul_arithmetic_result = mul_pe_product;
    if (mul_is_fma_q) begin
      mul_arithmetic_result = mul_arithmetic_result + $signed({
        {16{mul_addend_q[31]}}, mul_addend_q
      });
    end
    mul_overflow = mul_arithmetic_result < mul_dst_min_value ||
      mul_arithmetic_result > mul_dst_max_value;
    if (mul_overflow_mode_q == 2'd2)
      mul_result_next = 32'(wrap_to_dtype(
        mul_arithmetic_result[31:0], mul_dst_dtype_q
      ));
    else if (mul_arithmetic_result < mul_dst_min_value)
      mul_result_next = mul_dst_min_value[31:0];
    else if (mul_arithmetic_result > mul_dst_max_value)
      mul_result_next = mul_dst_max_value[31:0];
    else
      mul_result_next = mul_arithmetic_result[31:0];

    case (mask_byte_offset_i)
      3'd0: mask_rsp_byte_o = l1_rdata_i[7:0];
      3'd1: mask_rsp_byte_o = l1_rdata_i[15:8];
      3'd2: mask_rsp_byte_o = l1_rdata_i[23:16];
      3'd3: mask_rsp_byte_o = l1_rdata_i[31:24];
      3'd4: mask_rsp_byte_o = l1_rdata_i[39:32];
      3'd5: mask_rsp_byte_o = l1_rdata_i[47:40];
      3'd6: mask_rsp_byte_o = l1_rdata_i[55:48];
      default: mask_rsp_byte_o = l1_rdata_i[63:56];
    endcase

    case (fast_write_index_i[3:1])
      3'd0: fast_product_pair = {fast_products_q[1], fast_products_q[0]};
      3'd1: fast_product_pair = {fast_products_q[3], fast_products_q[2]};
      3'd2: fast_product_pair = {fast_products_q[5], fast_products_q[4]};
      3'd3: fast_product_pair = {fast_products_q[7], fast_products_q[6]};
      3'd4: fast_product_pair = {fast_products_q[9], fast_products_q[8]};
      3'd5: fast_product_pair = {fast_products_q[11], fast_products_q[10]};
      3'd6: fast_product_pair = {fast_products_q[13], fast_products_q[12]};
      default: fast_product_pair = {fast_products_q[15], fast_products_q[14]};
    endcase
    fast_write_index_plus_one = {1'b0, fast_write_index_i} + 5'd1;
    fast_write_has_second =
      fast_write_index_plus_one < fast_beat_element_count_i;
    int4_write_byte = dst_nibble_high_i ?
      {result_q[3:0], int4_low_result_q} :
      {4'd0, result_q[3:0]};

    serial_write_byte = result_q[7:0];
    if (dst_dtype_i == NPU_DTYPE_INT4)
      serial_write_byte = int4_write_byte;

    if (dst_byte_offset_i[0])
      serial_write_half = {result_q[7:0], result_q[15:8]};
    else
      serial_write_half = result_q[15:0];

    case (dst_byte_offset_i[1:0])
      2'd0: serial_write_word = result_q;
      2'd1: serial_write_word = {result_q[23:0], result_q[31:24]};
      2'd2: serial_write_word = {result_q[15:0], result_q[31:16]};
      default: serial_write_word = {result_q[7:0], result_q[31:8]};
    endcase
  end

  npu_vector_exec_pipeline u_exec_pipeline (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .issue_valid_i(exec_issue_i),
    .opcode_i(opcode_i),
    .dst_dtype_i(dst_dtype_i),
    .compare_mode_i(compare_mode_i),
    .overflow_mode_i(overflow_mode_i),
    .mask_value_i(mask_value_q),
    .scalar0_i(scalar0_i),
    .scalar1_i(scalar1_i),
    .src0_i(src0_value_q),
    .src1_i(src1_value),
    .result_valid_o(exec_pipe_valid),
    .result_o(exec_pipe_result),
    .fault_o(exec_pipe_fault)
  );

  always_comb begin
    pe_req_valid_o = 1'b0;
    pe_req_local_tag_o = 11'd0;
    pe_req_elementwise_o = 1'b1;
    pe_req_dtype_a_o = NPU_DTYPE_INT16;
    pe_req_dtype_b_o = NPU_DTYPE_INT16;
    pe_req_group_enable_o = 4'b0001;
    pe_req_operand_a_o = 256'd0;
    pe_req_operand_b_o = 256'd0;

    case (pe_issue_mode_i)
      PE_ISSUE_SCALAR: begin
        pe_req_valid_o = 1'b1;
        if (mul_scalar_mode_q) begin
          pe_req_operand_a_o = pack_single_pe_operand(
            src0_value_q[15:0], NPU_DTYPE_INT16
          );
          pe_req_operand_b_o = pack_single_pe_operand(
            mul_scalar_digit, NPU_DTYPE_INT16
          );
        end else begin
          pe_req_dtype_a_o = src0_dtype_i;
          pe_req_dtype_b_o = src1_dtype_i;
          pe_req_operand_a_o = pack_single_pe_operand(
            src0_value_q[15:0], src0_dtype_i
          );
          pe_req_operand_b_o = pack_single_pe_operand(
            src1_value[15:0], src1_dtype_i
          );
        end
      end
      PE_ISSUE_FAST: begin
        pe_req_valid_o = 1'b1;
        pe_req_dtype_a_o = src0_dtype_i;
        pe_req_dtype_b_o = src1_dtype_i;
        pe_req_operand_a_o = pack_fast_pe_operand(
          fast_src0_beat_q, src0_dtype_i, fast_mul_group_i
        );
        pe_req_operand_b_o = pack_fast_pe_operand(
          fast_src1_beat_q, src1_dtype_i, fast_mul_group_i
        );
      end
      default: begin end
    endcase
  end

  always_comb begin
    mul_protocol_error_o =
      pe_rsp_local_tag_i != 11'd0 ||
      !pe_rsp_elementwise_i ||
      pe_rsp_dtype_a_i !=
        (mul_scalar_mode_q ? NPU_DTYPE_INT16 : src0_dtype_i) ||
      pe_rsp_dtype_b_i !=
        (mul_scalar_mode_q ? NPU_DTYPE_INT16 : src1_dtype_i) ||
      pe_rsp_group_enable_i != 4'b0001 ||
      !pe_rsp_pair_valid_i || pe_rsp_error_i ||
      pe_rsp_element_count_i !=
        (mul_scalar_mode_q ? 5'd1 :
         (src0_dtype_i == NPU_DTYPE_INT4 ? 5'd16 :
          (src0_dtype_i == NPU_DTYPE_INT8 ? 5'd4 : 5'd1)));
    mul_continue_o = mul_scalar_mode_q && mul_scalar_step_q != 2'd2;
    mul_numeric_fault_o = mul_overflow && mul_overflow_mode_q == 2'd1;
    fast_protocol_error_o =
      pe_rsp_local_tag_i != 11'd0 ||
      !pe_rsp_elementwise_i ||
      pe_rsp_dtype_a_i != src0_dtype_i ||
      pe_rsp_dtype_b_i != src1_dtype_i ||
      pe_rsp_group_enable_i != 4'b0001 ||
      !pe_rsp_pair_valid_i || pe_rsp_error_i ||
      pe_rsp_element_count_i !=
        (src0_dtype_i == NPU_DTYPE_INT4 ? 5'd16 :
         (src0_dtype_i == NPU_DTYPE_INT8 ? 5'd4 : 5'd1));

    case (dst_dtype_i)
      NPU_DTYPE_INT4,
      NPU_DTYPE_INT8: write_wdata_o = {8{serial_write_byte}};
      NPU_DTYPE_INT16: write_wdata_o = {4{serial_write_half}};
      NPU_DTYPE_INT32: write_wdata_o = {2{serial_write_word}};
      default: write_wdata_o = 64'd0;
    endcase
    if (dst_dtype_i == NPU_DTYPE_INT4)
      write_wstrb_o = store_element_strb(
        dst_byte_offset_i, NPU_DTYPE_INT8
      );
    else begin
      write_wstrb_o = store_element_strb(dst_byte_offset_i, dst_dtype_i);
    end
    fast_write_wdata_o = fast_write_has_second ?
      fast_product_pair : {32'd0, fast_product_pair[31:0]};
    fast_write_wstrb_o = fast_write_has_second ? 8'hff : 8'h0f;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      mask_value_q <= 1'b1;
      src0_value_q <= 32'sd0;
      src1_value_q <= 32'sd0;
      src2_value_q <= 32'sd0;
      result_q <= 32'sd0;
      fast_src0_beat_q <= 64'd0;
      fast_src1_beat_q <= 64'd0;
      int4_low_result_q <= 4'd0;
      mul_accum_q <= 48'sd0;
      mul_addend_q <= 32'sd0;
      mul_is_fma_q <= 1'b0;
      mul_scalar_mode_q <= 1'b0;
      mul_scalar_step_q <= 2'd0;
      mul_dst_dtype_q <= NPU_DTYPE_INT32;
      mul_overflow_mode_q <= 2'd0;
    end else begin
      if (mask_default_i)
        mask_value_q <= 1'b1;
      if (result_zero_i)
        result_q <= 32'sd0;
      if (l1_capture_valid_i) begin
        case (l1_capture_select_i)
          CAPTURE_MASK: mask_value_q <= mask_rsp_byte_o != 8'd0;
          CAPTURE_SRC0: src0_value_q <= load_vector_element(
            l1_rdata_i, src0_byte_offset_i, src0_dtype_i,
            src0_nibble_high_i
          );
          CAPTURE_SRC1: src1_value_q <= load_vector_element(
            l1_rdata_i, src1_byte_offset_i, src1_dtype_i,
            src1_nibble_high_i
          );
          CAPTURE_SRC2: src2_value_q <= load_vector_element(
            l1_rdata_i, src2_byte_offset_i, src2_dtype_i,
            src2_nibble_high_i
          );
          CAPTURE_KEEP: result_q <= load_vector_element(
            l1_rdata_i, dst_byte_offset_i, dst_dtype_i,
            dst_nibble_high_i
          );
          CAPTURE_FAST_SRC0: fast_src0_beat_q <= l1_rdata_i;
          CAPTURE_FAST_SRC1: fast_src1_beat_q <= l1_rdata_i;
          default: begin end
        endcase
      end
      if (exec_pipe_valid)
        result_q <= exec_pipe_result;
      if (int4_capture_low_i)
        int4_low_result_q <= result_q[3:0];
      if (mul_start_i) begin
        mul_accum_q <= 48'sd0;
        mul_addend_q <= src2_value;
        mul_is_fma_q <= opcode_i == NPU_VECTOR_FMA;
        mul_scalar_mode_q <= src1_from_scalar_i;
        mul_scalar_step_q <= 2'd0;
        mul_dst_dtype_q <= dst_dtype_i;
        mul_overflow_mode_q <= overflow_mode_i;
      end
      if (mul_rsp_active_i && pe_rsp_valid_i &&
          !mul_protocol_error_o) begin
        if (mul_continue_o) begin
          mul_accum_q <= mul_accum_q + mul_pe_term;
          mul_scalar_step_q <= mul_scalar_step_q + 2'd1;
        end else if (!mul_numeric_fault_o) begin
          result_q <= mul_result_next;
        end
      end
      if (fast_rsp_active_i && pe_rsp_valid_i &&
          !fast_protocol_error_o) begin
        if (src0_dtype_i == NPU_DTYPE_INT4) begin
          for (integer lane = 0; lane < 16; lane = lane + 1)
            fast_products_q[lane] <= pe_rsp_elements_i[lane * 32 +: 32];
        end else if (src0_dtype_i == NPU_DTYPE_INT8) begin
          if (fast_mul_group_i == 2'd0) begin
            for (integer lane = 0; lane < 4; lane = lane + 1)
              fast_products_q[lane] <= pe_rsp_elements_i[lane * 32 +: 32];
          end else begin
            for (integer lane = 0; lane < 4; lane = lane + 1)
              fast_products_q[lane + 4] <=
                pe_rsp_elements_i[lane * 32 +: 32];
          end
        end else begin
          case (fast_mul_group_i)
            2'd0: fast_products_q[0] <= pe_rsp_elements_i[31:0];
            2'd1: fast_products_q[1] <= pe_rsp_elements_i[31:0];
            2'd2: fast_products_q[2] <= pe_rsp_elements_i[31:0];
            default: fast_products_q[3] <= pe_rsp_elements_i[31:0];
          endcase
        end
      end
    end
  end

  assign exec_valid_o = exec_pipe_valid;
  assign exec_fault_o = exec_pipe_fault;

endmodule
