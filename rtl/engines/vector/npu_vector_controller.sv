module npu_vector_controller #(
  parameter bit FAST_MUL_ENABLE = 1'b1
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [19:0]   l1_req_addr_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [2:0]    l1_rsp_status_i,

  input  logic          pe_req_ready_i,
  input  logic          pe_rsp_valid_i,
  input  logic [7:0]    dp_mask_rsp_byte_i,
  input  logic          dp_exec_valid_i,
  input  logic          dp_exec_fault_i,
  input  logic          dp_mul_protocol_error_i,
  input  logic          dp_mul_numeric_fault_i,
  input  logic          dp_mul_continue_i,
  input  logic          dp_fast_protocol_error_i,

  output logic [3:0]    dp_l1_capture_select_o,
  output logic          dp_l1_capture_valid_o,
  output logic          dp_mask_default_o,
  output logic          dp_result_zero_o,
  output logic          dp_exec_issue_o,
  output logic          dp_mul_start_o,
  output logic          dp_mul_rsp_active_o,
  output logic          dp_fast_rsp_active_o,
  output logic          dp_fast_write_o,
  output logic [1:0]    dp_pe_issue_mode_o,
  output logic [1:0]    dp_fast_mul_group_o,
  output logic [3:0]    dp_fast_write_index_o,
  output logic [4:0]    dp_fast_beat_element_count_o,
  output logic [7:0]    dp_opcode_o,
  output logic [1:0]    dp_src0_dtype_o,
  output logic [1:0]    dp_src1_dtype_o,
  output logic [1:0]    dp_src2_dtype_o,
  output logic [1:0]    dp_dst_dtype_o,
  output logic [2:0]    dp_compare_mode_o,
  output logic [1:0]    dp_overflow_mode_o,
  output logic signed [31:0] dp_scalar0_o,
  output logic signed [31:0] dp_scalar1_o,
  output logic          dp_src1_from_scalar_o,
  output logic          dp_src2_from_scalar_o,
  output logic [2:0]    dp_src0_byte_offset_o,
  output logic [2:0]    dp_src1_byte_offset_o,
  output logic [2:0]    dp_src2_byte_offset_o,
  output logic [2:0]    dp_dst_byte_offset_o,
  output logic [2:0]    dp_mask_byte_offset_o,
  output logic          dp_src0_nibble_high_o,
  output logic          dp_src1_nibble_high_o,
  output logic          dp_src2_nibble_high_o,
  output logic          dp_dst_nibble_high_o,
  output logic          dp_int4_capture_low_o
);

  import npu_engine_pkg::*;

  typedef enum logic [4:0] {
    ST_IDLE,
    ST_CHECK,
    ST_MASK_REQ,
    ST_MASK_RSP,
    ST_SRC0_REQ,
    ST_SRC0_RSP,
    ST_SRC1_REQ,
    ST_SRC1_RSP,
    ST_SRC2_REQ,
    ST_SRC2_RSP,
    ST_KEEP_REQ,
    ST_KEEP_RSP,
    ST_EXEC,
    ST_MUL,
    ST_MUL_POST,
    ST_FAST_SRC0_REQ,
    ST_FAST_SRC0_RSP,
    ST_FAST_SRC1_REQ,
    ST_FAST_SRC1_RSP,
    ST_FAST_MUL_REQ,
    ST_FAST_MUL_WAIT,
    ST_FAST_WRITE_PREP,
    ST_FAST_WRITE_REQ,
    ST_FAST_WRITE_RSP,
    ST_WRITE_REQ,
    ST_WRITE_RSP,
    ST_DONE,
    ST_ADDR_CHECK,
    ST_FAST_ADDR_CHECK,
    ST_FAST_WRITE_CHECK,
    ST_MUL_PREP,
    ST_EXEC_PIPE_WAIT
  } state_t;

  state_t state_q;
  logic [7:0] opcode_q;
  logic [31:0] desc_header_q;
  logic [19:0] src0_base_q;
  logic [19:0] src1_base_q;
  logic [19:0] src2_base_q;
  logic [19:0] dst_base_q;
  logic [19:0] mask_base_q;
  logic src0_base_high_q;
  logic src1_base_high_q;
  logic src2_base_high_q;
  logic dst_base_high_q;
  logic mask_base_high_q;
  logic [9:0] numeric_cfg_q;
  logic numeric_cfg_high_q;
  logic [31:0] rows_q;
  logic [31:0] length_q;
  logic [31:0] valid_length_q;
  logic [3:0] vector_flags_q;
  logic vector_flags_high_q;
  logic [31:0] src0_elem_stride_q;
  logic [31:0] src0_row_stride_q;
  logic [31:0] src1_elem_stride_q;
  logic [31:0] src1_row_stride_q;
  logic [31:0] src2_elem_stride_q;
  logic [31:0] src2_row_stride_q;
  logic [31:0] dst_elem_stride_q;
  logic [31:0] dst_row_stride_q;
  logic signed [31:0] scalar0_q;
  logic signed [31:0] scalar1_q;
  logic [5:0] broadcast_mode_q;
  logic broadcast_mode_high_q;
  logic [2:0] compare_mode_q;
  logic compare_mode_high_q;
  logic [1:0] overflow_mode_q;
  logic overflow_mode_high_q;
  logic mask_mode_q;
  logic mask_mode_high_q;
  logic reserved_bytes_nonzero_q;
  logic [31:0] mask_elem_stride_q;
  logic [31:0] mask_row_stride_q;
  logic [31:0] row_q;
  logic [31:0] col_q;
  logic [32:0] element_src0_addr_q;
  logic [32:0] element_src1_addr_q;
  logic [32:0] element_src2_addr_q;
  logic [32:0] element_dst_addr_q;
  logic [32:0] element_mask_addr_q;
  logic [32:0] element_src0_row_base_q;
  logic [32:0] element_src1_row_base_q;
  logic [32:0] element_src2_row_base_q;
  logic [32:0] element_dst_row_base_q;
  logic [32:0] element_mask_row_base_q;
  logic element_src0_addr_valid_q;
  logic element_src1_addr_valid_q;
  logic element_src2_addr_valid_q;
  logic element_dst_addr_valid_q;
  logic element_mask_addr_valid_q;
  logic write_last_col_q;
  logic write_last_row_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;
  logic fast_path_active_q;
  logic [32:0] fast_src0_row_base_q;
  logic [32:0] fast_src1_row_base_q;
  logic [32:0] fast_dst_row_base_q;
  logic [32:0] fast_src0_addr_q;
  logic [32:0] fast_src1_addr_q;
  logic [32:0] fast_dst_addr_q;
  logic fast_src0_addr_valid_q;
  logic fast_src1_addr_valid_q;
  logic [3:0] fast_write_index_q;
  logic [1:0] fast_mul_group_q;
  logic [31:0] fast_row_element_count_q;
  logic fast_current_row_last_q;
  logic [1:0] fast_write_action_q;
  logic [1:0] fast_write_progress_q;
  logic fast_write_addr_valid_q;

  localparam logic [1:0] FAST_WRITE_NEXT_PAIR = 2'd0;
  localparam logic [1:0] FAST_WRITE_NEXT_BEAT = 2'd1;
  localparam logic [1:0] FAST_WRITE_NEXT_ROW = 2'd2;
  localparam logic [1:0] FAST_WRITE_DONE = 2'd3;
  localparam logic [3:0] CAPTURE_NONE      = 4'd0;
  localparam logic [3:0] CAPTURE_MASK      = 4'd1;
  localparam logic [3:0] CAPTURE_SRC0      = 4'd2;
  localparam logic [3:0] CAPTURE_SRC1      = 4'd3;
  localparam logic [3:0] CAPTURE_SRC2      = 4'd4;
  localparam logic [3:0] CAPTURE_KEEP      = 4'd5;
  localparam logic [3:0] CAPTURE_FAST_SRC0 = 4'd6;
  localparam logic [3:0] CAPTURE_FAST_SRC1 = 4'd7;
  localparam logic [1:0] PE_ISSUE_NONE     = 2'd0;
  localparam logic [1:0] PE_ISSUE_SCALAR   = 2'd1;
  localparam logic [1:0] PE_ISSUE_FAST     = 2'd2;

  wire [7:0] desc_version = desc_header_q[7:0];
  wire [7:0] desc_type = desc_header_q[15:8];
  wire [15:0] desc_bytes = desc_header_q[31:16];
  wire [9:0] numeric_cfg = numeric_cfg_q;
  wire [1:0] src0_dtype = numeric_cfg[1:0];
  wire [1:0] src1_dtype = numeric_cfg[3:2];
  wire [1:0] src2_dtype = numeric_cfg[5:4];
  wire [1:0] dst_dtype = numeric_cfg[7:6];
  wire unused_command_id = ^command_id_i;
  wire unused_desc_fields = ^{
    desc_i[2047:1216],
    desc_i[1151:1024],
    desc_i[511:480],
    desc_i[447:384],
    desc_i[63:32],
    desc_i[464:458]
  };

  wire [31:0] rows = rows_q;
  wire [31:0] length = length_q;
  wire [31:0] valid_length = valid_length_q;
  wire [31:0] vector_flags = {28'd0, vector_flags_q};
  wire [31:0] src0_elem_stride = src0_elem_stride_q;
  wire [31:0] src0_row_stride = src0_row_stride_q;
  wire [31:0] src1_elem_stride = src1_elem_stride_q;
  wire [31:0] src1_row_stride = src1_row_stride_q;
  wire [31:0] src2_elem_stride = src2_elem_stride_q;
  wire [31:0] src2_row_stride = src2_row_stride_q;
  wire [31:0] dst_elem_stride = dst_elem_stride_q;
  wire [31:0] dst_row_stride = dst_row_stride_q;
  wire signed [31:0] scalar0 = scalar0_q;
  wire signed [31:0] scalar1 = scalar1_q;
  wire [7:0] broadcast_mode = {2'd0, broadcast_mode_q};
  wire [7:0] mask_mode = {7'd0, mask_mode_q};
  wire [31:0] mask_elem_stride = mask_elem_stride_q;
  wire [31:0] mask_row_stride = mask_row_stride_q;

  wire mask_enable = vector_flags[0];
  wire mask_false_keep_dst = vector_flags[1];
  wire src1_from_scalar0 = vector_flags[2];
  wire src2_from_scalar1 = vector_flags[3];

  always_ff @(posedge clk_i) begin
    if (state_q == ST_IDLE && task_valid_i) begin
      opcode_q <= opcode_i;
      desc_header_q <= desc_i[31:0];
      src0_base_q <= desc_i[64 +: 20];
      src1_base_q <= desc_i[128 +: 20];
      src2_base_q <= desc_i[192 +: 20];
      dst_base_q <= desc_i[256 +: 20];
      mask_base_q <= desc_i[320 +: 20];
      src0_base_high_q <= |desc_i[127:84];
      src1_base_high_q <= |desc_i[191:148];
      src2_base_high_q <= |desc_i[255:212];
      dst_base_high_q <= |desc_i[319:276];
      mask_base_high_q <= |desc_i[383:340];
      numeric_cfg_q <= desc_i[448 +: 10];
      numeric_cfg_high_q <= |desc_i[479:465];
      rows_q <= desc_i[16'h40 * 8 +: 32];
      length_q <= desc_i[16'h44 * 8 +: 32];
      valid_length_q <= desc_i[16'h48 * 8 +: 32];
      vector_flags_q <= desc_i[16'h4c * 8 +: 4];
      vector_flags_high_q <=
        |desc_i[16'h4c * 8 + 31 -: 28];
      src0_elem_stride_q <= desc_i[16'h50 * 8 +: 32];
      src0_row_stride_q <= desc_i[16'h54 * 8 +: 32];
      src1_elem_stride_q <= desc_i[16'h58 * 8 +: 32];
      src1_row_stride_q <= desc_i[16'h5c * 8 +: 32];
      src2_elem_stride_q <= desc_i[16'h60 * 8 +: 32];
      src2_row_stride_q <= desc_i[16'h64 * 8 +: 32];
      dst_elem_stride_q <= desc_i[16'h68 * 8 +: 32];
      dst_row_stride_q <= desc_i[16'h6c * 8 +: 32];
      scalar0_q <= desc_i[16'h70 * 8 +: 32];
      scalar1_q <= desc_i[16'h74 * 8 +: 32];
      broadcast_mode_q <= desc_i[16'h78 * 8 +: 6];
      broadcast_mode_high_q <=
        |desc_i[16'h78 * 8 + 7 -: 2];
      compare_mode_q <= desc_i[16'h79 * 8 +: 3];
      compare_mode_high_q <=
        |desc_i[16'h79 * 8 + 7 -: 5] ||
        desc_i[16'h79 * 8 +: 3] > 3'd5;
      overflow_mode_q <= desc_i[16'h7a * 8 +: 2];
      overflow_mode_high_q <=
        |desc_i[16'h7a * 8 + 7 -: 6] ||
        desc_i[16'h7a * 8 +: 2] > 2'd2;
      mask_mode_q <= desc_i[16'h7b * 8];
      mask_mode_high_q <=
        |desc_i[16'h7b * 8 + 7 -: 7];
      reserved_bytes_nonzero_q <=
        |desc_i[16'h7c * 8 +: 32];
      mask_elem_stride_q <= desc_i[16'h90 * 8 +: 32];
      mask_row_stride_q <= desc_i[16'h94 * 8 +: 32];
    end
  end

  function automatic logic mul_dtype_pair_supported(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    return
      (dtype_a == NPU_DTYPE_INT4 &&
       dtype_b == NPU_DTYPE_INT4) ||
      (dtype_a == NPU_DTYPE_INT16 &&
       dtype_b == NPU_DTYPE_INT16) ||
      (dtype_a == NPU_DTYPE_INT8 &&
       dtype_b == NPU_DTYPE_INT8);
  endfunction

  logic [4:0] fast_elements_per_beat;
  logic [31:0] fast_expected_elem_stride;
  logic [63:0] fast_src_row_bytes;

  always_comb begin
    case (src0_dtype)
      NPU_DTYPE_INT4: begin
        fast_elements_per_beat = 5'd16;
        fast_expected_elem_stride = 32'd1;
        fast_src_row_bytes = ({32'd0, length} + 64'd1) >> 1;
      end
      NPU_DTYPE_INT8: begin
        fast_elements_per_beat = 5'd8;
        fast_expected_elem_stride = 32'd1;
        fast_src_row_bytes = {32'd0, length};
      end
      NPU_DTYPE_INT16: begin
        fast_elements_per_beat = 5'd4;
        fast_expected_elem_stride = 32'd2;
        fast_src_row_bytes = {31'd0, length, 1'b0};
      end
      default: begin
        fast_elements_per_beat = 5'd0;
        fast_expected_elem_stride = 32'd0;
        fast_src_row_bytes = 64'd0;
      end
    endcase
  end

  wire [63:0] fast_dst_row_bytes =
    {30'd0, length, 2'b00};
  wire fast_multirow_layout_ok =
    (rows <= 1) ||
    (({32'd0, src0_row_stride} == fast_src_row_bytes) &&
     ({32'd0, src1_row_stride} == fast_src_row_bytes) &&
     ({32'd0, dst_row_stride} == fast_dst_row_bytes) &&
     (src0_row_stride[2:0] == 3'd0) &&
     (src1_row_stride[2:0] == 3'd0) &&
     (dst_row_stride[2:0] == 3'd0));
  wire fast_path_eligible =
    FAST_MUL_ENABLE &&
    (opcode_q == NPU_VECTOR_MUL) &&
    (vector_flags == 32'd0) &&
    (broadcast_mode == 8'd0) &&
    (mask_mode == 8'd0) &&
    (src0_dtype == src1_dtype) &&
    ((src0_dtype == NPU_DTYPE_INT4) ||
     (src0_dtype == NPU_DTYPE_INT8) ||
     (src0_dtype == NPU_DTYPE_INT16)) &&
    (dst_dtype == NPU_DTYPE_INT32) &&
    (src0_elem_stride == fast_expected_elem_stride) &&
    (src1_elem_stride == src0_elem_stride) &&
    (dst_elem_stride == 32'd4) &&
    (src0_base_q[2:0] == 3'd0) &&
    (src1_base_q[2:0] == 3'd0) &&
    (dst_base_q[2:0] == 3'd0) &&
    fast_multirow_layout_ok;

  wire [31:0] fast_remaining_elements =
    (col_q < fast_row_element_count_q) ?
    (fast_row_element_count_q - col_q) : 32'd0;
  wire [4:0] fast_beat_element_count =
    (fast_remaining_elements < {27'd0, fast_elements_per_beat}) ?
    fast_remaining_elements[4:0] : fast_elements_per_beat;
  wire [32:0] fast_next_src0_row_addr =
    fast_src0_row_base_q + {1'b0, src0_row_stride};
  wire [32:0] fast_next_src1_row_addr =
    fast_src1_row_base_q + {1'b0, src1_row_stride};
  wire [32:0] fast_next_dst_row_addr =
    fast_dst_row_base_q + {1'b0, dst_row_stride};
  wire [32:0] fast_next_src0_beat_addr =
    fast_src0_addr_q + 33'd8;
  wire [32:0] fast_next_src1_beat_addr =
    fast_src1_addr_q + 33'd8;
  wire [32:0] fast_next_dst_beat_addr =
    fast_dst_addr_q +
    {26'd0, fast_elements_per_beat, 2'b00};
  wire [32:0] fast_dst_write_addr =
    fast_dst_addr_q + {27'd0, fast_write_index_q, 2'b00};
  wire [4:0] fast_write_index_plus_one =
    {1'b0, fast_write_index_q} + 5'd1;
  wire [4:0] fast_write_index_plus_two =
    {1'b0, fast_write_index_q} + 5'd2;
  wire fast_write_has_second =
    fast_write_index_plus_one < fast_beat_element_count;
  wire fast_write_has_next_pair =
    fast_write_index_plus_two < fast_beat_element_count;
  wire fast_mul_last_group =
    (src0_dtype == NPU_DTYPE_INT4) ?
    fast_mul_group_q == 2'd0 :
    ((src0_dtype == NPU_DTYPE_INT8) ?
     fast_mul_group_q == 2'd1 : fast_mul_group_q == 2'd3);

  wire src0_row_advance = !broadcast_mode[0];
  wire src1_row_advance = !broadcast_mode[2];
  wire src2_row_advance = !broadcast_mode[4];
  wire src0_col_advance =
    !(broadcast_mode[1] ^ broadcast_mode[0]);
  wire src1_col_advance =
    !(broadcast_mode[3] ^ broadcast_mode[2]);
  wire src2_col_advance =
    !(broadcast_mode[5] ^ broadcast_mode[4]);

  wire [31:0] src0_row_delta =
    src0_row_advance ? src0_row_stride : 32'd0;
  wire [31:0] src1_row_delta =
    src1_row_advance ? src1_row_stride : 32'd0;
  wire [31:0] src2_row_delta =
    src2_row_advance ? src2_row_stride : 32'd0;

  logic [32:0] src0_col_delta;
  logic [32:0] src1_col_delta;
  logic [32:0] src2_col_delta;
  logic [32:0] dst_col_delta;

  always_comb begin
    src0_col_delta =
      (src0_col_advance &&
       (src0_dtype != NPU_DTYPE_INT4 || col_q[0])) ?
      {1'b0, src0_elem_stride} : 33'd0;
    src1_col_delta =
      (src1_col_advance &&
       (src1_dtype != NPU_DTYPE_INT4 || col_q[0])) ?
      {1'b0, src1_elem_stride} : 33'd0;
    src2_col_delta =
      (src2_col_advance &&
       (src2_dtype != NPU_DTYPE_INT4 || col_q[0])) ?
      {1'b0, src2_elem_stride} : 33'd0;
    dst_col_delta =
      (dst_dtype != NPU_DTYPE_INT4 || col_q[0]) ?
      {1'b0, dst_elem_stride} : 33'd0;
  end

  wire [32:0] next_src0_row_base =
    element_src0_row_base_q + {1'b0, src0_row_delta};
  wire [32:0] next_src1_row_base =
    element_src1_row_base_q + {1'b0, src1_row_delta};
  wire [32:0] next_src2_row_base =
    element_src2_row_base_q + {1'b0, src2_row_delta};
  wire [32:0] next_dst_row_base =
    element_dst_row_base_q + {1'b0, dst_row_stride};
  wire [32:0] next_mask_row_base =
    element_mask_row_base_q + {1'b0, mask_row_stride};

  wire [32:0] next_src0_col_addr =
    element_src0_addr_q + src0_col_delta;
  wire [32:0] next_src1_col_addr =
    element_src1_addr_q + src1_col_delta;
  wire [32:0] next_src2_col_addr =
    element_src2_addr_q + src2_col_delta;
  wire [32:0] next_dst_col_addr =
    element_dst_addr_q + dst_col_delta;
  wire [32:0] next_mask_col_addr =
    element_mask_addr_q + {1'b0, mask_elem_stride};
  wire [47:0] src0_fault_addr =
    {15'd0, element_src0_addr_q};
  wire [47:0] src1_fault_addr =
    {15'd0, element_src1_addr_q};
  wire [47:0] src2_fault_addr =
    {15'd0, element_src2_addr_q};
  wire [47:0] dst_fault_addr =
    {15'd0, element_dst_addr_q};
  wire [47:0] mask_fault_addr =
    {15'd0, element_mask_addr_q};
  wire [47:0] fast_src0_fault_addr =
    {15'd0, fast_src0_addr_q};
  wire [47:0] fast_src1_fault_addr =
    {15'd0, fast_src1_addr_q};
  wire [47:0] fast_write_fault_addr =
    {15'd0, fast_dst_write_addr};
  wire vector_mul_opcode =
    opcode_q == NPU_VECTOR_MUL || opcode_q == NPU_VECTOR_FMA;
  wire [31:0] current_row_length =
    (row_q + 1 == rows) ? valid_length : length;
  wire current_write_last_col = col_q + 1 >= current_row_length;
  wire current_write_last_row = row_q + 1 >= rows;
  wire int4_defer_low_write =
    dst_dtype == NPU_DTYPE_INT4 && !col_q[0] &&
    !current_write_last_col;
  wire int4_stride_invalid =
    (src0_dtype == NPU_DTYPE_INT4 && src0_col_advance &&
     src0_elem_stride == 0) ||
    (opcode_uses_src1(opcode_q) && !src1_from_scalar0 &&
     src1_dtype == NPU_DTYPE_INT4 && src1_col_advance &&
     src1_elem_stride == 0) ||
    (opcode_uses_src2(opcode_q) && !src2_from_scalar1 &&
     src2_dtype == NPU_DTYPE_INT4 && src2_col_advance &&
     src2_elem_stride == 0) ||
    (dst_dtype == NPU_DTYPE_INT4 && dst_elem_stride == 0);

  function automatic logic opcode_uses_src1(input logic [7:0] opcode);
    case (opcode)
      NPU_VECTOR_ADD,
      NPU_VECTOR_SUB,
      NPU_VECTOR_MUL,
      NPU_VECTOR_MAX,
      NPU_VECTOR_MIN,
      NPU_VECTOR_CMP,
      NPU_VECTOR_SELECT,
      NPU_VECTOR_FMA: return 1'b1;
      default: return 1'b0;
    endcase
  endfunction

  function automatic logic opcode_uses_src2(input logic [7:0] opcode);
    return opcode == NPU_VECTOR_FMA;
  endfunction

  function automatic logic opcode_known(input logic [7:0] opcode);
    return opcode >= NPU_VECTOR_ADD && opcode <= NPU_VECTOR_RELU;
  endfunction

  function automatic logic element_crosses_beat(
    input logic [2:0] byte_lane,
    input logic [1:0] dtype
  );
    return ((dtype == NPU_DTYPE_INT32) && (byte_lane > 3'd4)) ||
           ((dtype == NPU_DTYPE_INT16) && (byte_lane > 3'd6));
  endfunction

  task automatic fail_task(
    input logic [7:0] fail_status,
    input logic [47:0] fail_addr
  );
    begin
      status_q <= fail_status;
      fault_addr_q <= fail_addr;
      state_q <= ST_DONE;
    end
  endtask

  always_comb begin
    task_ready_o = (state_q == ST_IDLE);
    done_valid_o = (state_q == ST_DONE);
    done_status_o = status_q;
    done_fault_addr_o = fault_addr_q;
    done_progress_o = progress_q;

    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_rsp_ready_o = 1'b0;

    dp_l1_capture_select_o = CAPTURE_NONE;
    dp_l1_capture_valid_o = 1'b0;
    dp_mask_default_o = state_q == ST_ADDR_CHECK;
    dp_result_zero_o = 1'b0;
    dp_exec_issue_o = state_q == ST_EXEC;
    dp_mul_start_o = state_q == ST_MUL_PREP;
    dp_mul_rsp_active_o = state_q == ST_MUL_POST;
    dp_fast_rsp_active_o = state_q == ST_FAST_MUL_WAIT;
    dp_fast_write_o = state_q == ST_FAST_WRITE_REQ;
    dp_pe_issue_mode_o = PE_ISSUE_NONE;
    dp_fast_mul_group_o = fast_mul_group_q;
    dp_fast_write_index_o = fast_write_index_q;
    dp_fast_beat_element_count_o = fast_beat_element_count;
    dp_opcode_o = opcode_q;
    dp_src0_dtype_o = src0_dtype;
    dp_src1_dtype_o = src1_dtype;
    dp_src2_dtype_o = src2_dtype;
    dp_dst_dtype_o = dst_dtype;
    dp_compare_mode_o = compare_mode_q;
    dp_overflow_mode_o = overflow_mode_q;
    dp_scalar0_o = scalar0_q;
    dp_scalar1_o = scalar1_q;
    dp_src1_from_scalar_o = src1_from_scalar0;
    dp_src2_from_scalar_o = src2_from_scalar1;
    dp_src0_byte_offset_o = element_src0_addr_q[2:0];
    dp_src1_byte_offset_o = element_src1_addr_q[2:0];
    dp_src2_byte_offset_o = element_src2_addr_q[2:0];
    dp_dst_byte_offset_o = element_dst_addr_q[2:0];
    dp_mask_byte_offset_o = element_mask_addr_q[2:0];
    dp_src0_nibble_high_o =
      src0_dtype == NPU_DTYPE_INT4 && src0_col_advance && col_q[0];
    dp_src1_nibble_high_o =
      src1_dtype == NPU_DTYPE_INT4 && src1_col_advance && col_q[0];
    dp_src2_nibble_high_o =
      src2_dtype == NPU_DTYPE_INT4 && src2_col_advance && col_q[0];
    dp_dst_nibble_high_o =
      dst_dtype == NPU_DTYPE_INT4 && col_q[0];
    dp_int4_capture_low_o = 1'b0;

    case (state_q)
      ST_MASK_REQ: begin
        l1_req_valid_o = element_mask_addr_valid_q;
        l1_req_addr_o = {element_mask_addr_q[19:3], 3'b000};
      end
      ST_SRC0_REQ: begin
        l1_req_valid_o = element_src0_addr_valid_q;
        l1_req_addr_o = {element_src0_addr_q[19:3], 3'b000};
      end
      ST_SRC1_REQ: begin
        l1_req_valid_o = element_src1_addr_valid_q;
        l1_req_addr_o = {element_src1_addr_q[19:3], 3'b000};
      end
      ST_SRC2_REQ: begin
        l1_req_valid_o = element_src2_addr_valid_q;
        l1_req_addr_o = {element_src2_addr_q[19:3], 3'b000};
      end
      ST_FAST_SRC0_REQ: begin
        l1_req_valid_o =
          fast_path_active_q && fast_src0_addr_valid_q;
        l1_req_addr_o = fast_src0_addr_q[19:0];
      end
      ST_FAST_SRC1_REQ: begin
        l1_req_valid_o =
          fast_path_active_q && fast_src1_addr_valid_q;
        l1_req_addr_o = fast_src1_addr_q[19:0];
      end
      ST_FAST_WRITE_REQ: begin
        l1_req_valid_o =
          fast_path_active_q && fast_write_addr_valid_q;
        l1_req_write_o = 1'b1;
        l1_req_addr_o = fast_dst_write_addr[19:0];
      end
      ST_KEEP_REQ: begin
        l1_req_valid_o = element_dst_addr_valid_q;
        l1_req_addr_o = {element_dst_addr_q[19:3], 3'b000};
      end
      ST_WRITE_REQ: begin
        if (int4_defer_low_write) begin
          dp_int4_capture_low_o = 1'b1;
        end else begin
          l1_req_valid_o = element_dst_addr_valid_q;
          l1_req_write_o = 1'b1;
          l1_req_addr_o = {element_dst_addr_q[19:3], 3'b000};
        end
      end
      ST_MASK_RSP,
      ST_SRC0_RSP,
      ST_SRC1_RSP,
      ST_SRC2_RSP,
      ST_FAST_SRC0_RSP,
      ST_FAST_SRC1_RSP,
      ST_FAST_WRITE_RSP,
      ST_KEEP_RSP,
      ST_WRITE_RSP: l1_rsp_ready_o = 1'b1;
      default: begin end
    endcase

    case (state_q)
      ST_MUL: begin
        dp_pe_issue_mode_o = PE_ISSUE_SCALAR;
      end

      ST_FAST_MUL_REQ: begin
        dp_pe_issue_mode_o = fast_path_active_q ?
          PE_ISSUE_FAST : PE_ISSUE_NONE;
      end

      default: begin end
    endcase

    if (l1_rsp_valid_i && l1_rsp_status_i == 3'd0) begin
      case (state_q)
        ST_MASK_RSP: begin
          dp_l1_capture_select_o = CAPTURE_MASK;
          dp_l1_capture_valid_o = 1'b1;
          if (opcode_q != NPU_VECTOR_SELECT &&
              dp_mask_rsp_byte_i == 8'd0 && !mask_false_keep_dst)
            dp_result_zero_o = 1'b1;
        end
        ST_SRC0_RSP: begin
          dp_l1_capture_select_o = CAPTURE_SRC0;
          dp_l1_capture_valid_o = 1'b1;
        end
        ST_SRC1_RSP: begin
          dp_l1_capture_select_o = CAPTURE_SRC1;
          dp_l1_capture_valid_o = 1'b1;
        end
        ST_SRC2_RSP: begin
          dp_l1_capture_select_o = CAPTURE_SRC2;
          dp_l1_capture_valid_o = 1'b1;
        end
        ST_KEEP_RSP: begin
          dp_l1_capture_select_o = CAPTURE_KEEP;
          dp_l1_capture_valid_o = 1'b1;
        end
        ST_FAST_SRC0_RSP: begin
          dp_l1_capture_select_o = CAPTURE_FAST_SRC0;
          dp_l1_capture_valid_o = 1'b1;
        end
        ST_FAST_SRC1_RSP: begin
          dp_l1_capture_select_o = CAPTURE_FAST_SRC1;
          dp_l1_capture_valid_o = 1'b1;
        end
        default: begin end
      endcase
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= '0;
      progress_q <= 64'd0;
      fast_path_active_q <= 1'b0;
      element_src0_row_base_q <= 33'd0;
      element_src1_row_base_q <= 33'd0;
      element_src2_row_base_q <= 33'd0;
      element_dst_row_base_q <= 33'd0;
      element_mask_row_base_q <= 33'd0;
      element_src0_addr_q <= 33'd0;
      element_src1_addr_q <= 33'd0;
      element_src2_addr_q <= 33'd0;
      element_dst_addr_q <= 33'd0;
      element_mask_addr_q <= 33'd0;
      element_src0_addr_valid_q <= 1'b0;
      element_src1_addr_valid_q <= 1'b0;
      element_src2_addr_valid_q <= 1'b0;
      element_dst_addr_valid_q <= 1'b0;
      element_mask_addr_valid_q <= 1'b0;
    end else begin
      case (state_q)
        ST_IDLE: begin
          status_q <= NPU_STATUS_SUCCESS;
          fault_addr_q <= 48'd0;
          progress_q <= 64'd0;
          fast_path_active_q <= 1'b0;
          if (task_valid_i) begin
            state_q <= ST_CHECK;
          end
        end

        ST_CHECK: begin
          if (!opcode_known(opcode_q))
            fail_task(NPU_STATUS_ILLEGAL_OPCODE, 48'd0);
          else if (desc_version != 8'h01 || desc_type != 8'h03 ||
                   desc_bytes != 16'd192)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (!dtype_valid(src0_dtype) ||
                   (opcode_uses_src1(opcode_q) &&
                    !dtype_valid(src1_dtype)) ||
                   !dtype_valid(dst_dtype) ||
                   (opcode_uses_src2(opcode_q) &&
                    !dtype_valid(src2_dtype)) ||
                   numeric_cfg[9:8] != 2'd0 ||
                   numeric_cfg_high_q)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (vector_flags_high_q ||
                   broadcast_mode_high_q ||
                   compare_mode_high_q ||
                   overflow_mode_high_q ||
                   mask_mode_high_q)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if ((rows == 0 || length == 0) &&
                   valid_length != 0)
            fail_task(NPU_STATUS_BAD_SHAPE, 48'd0);
          else if (rows != 0 && length != 0 &&
                   (valid_length == 0 || valid_length > length))
            fail_task(NPU_STATUS_BAD_SHAPE, 48'd0);
          else if (reserved_bytes_nonzero_q)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (int4_stride_invalid)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (src0_base_high_q || dst_base_high_q ||
                   (opcode_uses_src1(opcode_q) && !src1_from_scalar0 &&
                    src1_base_high_q) ||
                   (opcode_uses_src2(opcode_q) && !src2_from_scalar1 &&
                    src2_base_high_q) ||
                   (mask_enable && mask_base_high_q))
            fail_task(NPU_STATUS_ADDR_FAULT, 48'd0);
          else if ((mask_enable && mask_mode != 8'd1) ||
                   (!mask_enable && mask_mode != 8'd0) ||
                   (mask_enable &&
                    (mask_elem_stride != 32'd1 ||
                     (rows > 1 && mask_row_stride == 0))))
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if ((opcode_q == NPU_VECTOR_ADD ||
                    opcode_q == NPU_VECTOR_SUB ||
                    opcode_q == NPU_VECTOR_MAX ||
                    opcode_q == NPU_VECTOR_MIN ||
                    opcode_q == NPU_VECTOR_SELECT) &&
                   (src0_dtype != src1_dtype || dst_dtype != src0_dtype))
            fail_task(NPU_STATUS_DTYPE_UNSUPPORTED, 48'd0);
          else if (opcode_q == NPU_VECTOR_CMP &&
                   (src0_dtype != src1_dtype ||
                    dst_dtype != NPU_DTYPE_INT8))
            fail_task(NPU_STATUS_DTYPE_UNSUPPORTED, 48'd0);
          else if ((opcode_q == NPU_VECTOR_MUL ||
                    opcode_q == NPU_VECTOR_FMA) &&
                   ((src0_dtype == NPU_DTYPE_INT32) ||
                    (src1_dtype == NPU_DTYPE_INT32) ||
                    (!src1_from_scalar0 &&
                     !mul_dtype_pair_supported(
                       src0_dtype, src1_dtype
                     )) ||
                    dst_dtype != NPU_DTYPE_INT32 ||
                    (opcode_q == NPU_VECTOR_FMA &&
                     src2_dtype != NPU_DTYPE_INT32)))
            fail_task(NPU_STATUS_DTYPE_UNSUPPORTED, 48'd0);
          else if ((opcode_q == NPU_VECTOR_CLAMP ||
                    opcode_q == NPU_VECTOR_RELU) &&
                   dst_dtype != src0_dtype)
            fail_task(NPU_STATUS_DTYPE_UNSUPPORTED, 48'd0);
          else if (opcode_q == NPU_VECTOR_CLAMP && scalar0 > scalar1)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (rows == 0 || length == 0) begin
            status_q <= NPU_STATUS_SUCCESS;
            state_q <= ST_DONE;
          end else begin
            row_q <= 32'd0;
            col_q <= 32'd0;
            element_src0_row_base_q <= {13'd0, src0_base_q};
            element_src1_row_base_q <= {13'd0, src1_base_q};
            element_src2_row_base_q <= {13'd0, src2_base_q};
            element_dst_row_base_q <= {13'd0, dst_base_q};
            element_mask_row_base_q <= {13'd0, mask_base_q};
            element_src0_addr_q <= {13'd0, src0_base_q};
            element_src1_addr_q <= {13'd0, src1_base_q};
            element_src2_addr_q <= {13'd0, src2_base_q};
            element_dst_addr_q <= {13'd0, dst_base_q};
            element_mask_addr_q <= {13'd0, mask_base_q};
            fast_path_active_q <= fast_path_eligible;
            fast_src0_row_base_q <= {13'd0, src0_base_q};
            fast_src1_row_base_q <= {13'd0, src1_base_q};
            fast_dst_row_base_q <= {13'd0, dst_base_q};
            fast_src0_addr_q <= {13'd0, src0_base_q};
            fast_src1_addr_q <= {13'd0, src1_base_q};
            fast_dst_addr_q <= {13'd0, dst_base_q};
            fast_src0_addr_valid_q <= 1'b0;
            fast_src1_addr_valid_q <= 1'b0;
            fast_write_index_q <= 4'd0;
            fast_row_element_count_q <=
              (rows == 32'd1) ? valid_length : length;
            fast_current_row_last_q <= rows == 32'd1;
            state_q <= fast_path_eligible ? ST_FAST_ADDR_CHECK :
              ST_ADDR_CHECK;
          end
        end

        ST_ADDR_CHECK: begin
          element_src0_addr_valid_q <=
            (element_src0_addr_q[32:20] == 13'd0) &&
            !element_crosses_beat(
              element_src0_addr_q[2:0], src0_dtype
            );
          element_src1_addr_valid_q <=
            (element_src1_addr_q[32:20] == 13'd0) &&
            !element_crosses_beat(
              element_src1_addr_q[2:0], src1_dtype
            );
          element_src2_addr_valid_q <=
            (element_src2_addr_q[32:20] == 13'd0) &&
            !element_crosses_beat(
              element_src2_addr_q[2:0], src2_dtype
            );
          element_dst_addr_valid_q <=
            (element_dst_addr_q[32:20] == 13'd0) &&
            !element_crosses_beat(
              element_dst_addr_q[2:0], dst_dtype
            );
          element_mask_addr_valid_q <=
            element_mask_addr_q[32:20] == 13'd0;
          state_q <= mask_enable ? ST_MASK_REQ : ST_SRC0_REQ;
        end

        ST_FAST_ADDR_CHECK: begin
          fast_src0_addr_valid_q <=
            (fast_src0_addr_q[32:20] == 13'd0) &&
            (fast_src0_addr_q[2:0] == 3'd0);
          fast_src1_addr_valid_q <=
            (fast_src1_addr_q[32:20] == 13'd0) &&
            (fast_src1_addr_q[2:0] == 3'd0);
          state_q <= ST_FAST_SRC0_REQ;
        end

        ST_MASK_REQ:
          if (!element_mask_addr_valid_q)
            fail_task(
              NPU_STATUS_ADDR_FAULT, mask_fault_addr
            );
          else if (l1_req_ready_i)
            state_q <= ST_MASK_RSP;

        ST_MASK_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        mask_fault_addr);
            else begin
              if (opcode_q == NPU_VECTOR_SELECT)
                state_q <= ST_SRC0_REQ;
              else if (dp_mask_rsp_byte_i == 8'd0) begin
                if (mask_false_keep_dst)
                  state_q <= ST_KEEP_REQ;
                else
                  state_q <= ST_WRITE_REQ;
              end else
                state_q <= ST_SRC0_REQ;
            end
          end

        ST_SRC0_REQ:
          if (!element_src0_addr_valid_q)
            fail_task(
              NPU_STATUS_ADDR_FAULT, src0_fault_addr
            );
          else if (l1_req_ready_i)
            state_q <= ST_SRC0_RSP;

        ST_SRC0_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        src0_fault_addr);
            else begin
              if (opcode_uses_src1(opcode_q)) begin
                if (src1_from_scalar0) begin
                  if (opcode_uses_src2(opcode_q)) begin
                    if (src2_from_scalar1) begin
                      state_q <=
                        vector_mul_opcode ? ST_MUL_PREP : ST_EXEC;
                    end else
                      state_q <= ST_SRC2_REQ;
                  end else
                    state_q <=
                      vector_mul_opcode ? ST_MUL_PREP : ST_EXEC;
                end else
                  state_q <= ST_SRC1_REQ;
              end else
                state_q <=
                  vector_mul_opcode ? ST_MUL_PREP : ST_EXEC;
            end
          end

        ST_SRC1_REQ:
          if (!element_src1_addr_valid_q)
            fail_task(
              NPU_STATUS_ADDR_FAULT, src1_fault_addr
            );
          else if (l1_req_ready_i)
            state_q <= ST_SRC1_RSP;

        ST_SRC1_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        src1_fault_addr);
            else begin
              if (opcode_uses_src2(opcode_q)) begin
                if (src2_from_scalar1) begin
                  state_q <=
                    vector_mul_opcode ? ST_MUL_PREP : ST_EXEC;
                end else
                  state_q <= ST_SRC2_REQ;
              end else
                state_q <=
                  vector_mul_opcode ? ST_MUL_PREP : ST_EXEC;
            end
          end

        ST_FAST_SRC0_REQ:
          if (!fast_src0_addr_valid_q)
            fail_task(NPU_STATUS_ADDR_FAULT, fast_src0_fault_addr);
          else if (l1_req_ready_i)
            state_q <= ST_FAST_SRC0_RSP;

        ST_FAST_SRC0_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        fast_src0_fault_addr);
            else
              state_q <= ST_FAST_SRC1_REQ;
          end

        ST_FAST_SRC1_REQ:
          if (!fast_src1_addr_valid_q)
            fail_task(NPU_STATUS_ADDR_FAULT, fast_src1_fault_addr);
          else if (l1_req_ready_i)
            state_q <= ST_FAST_SRC1_RSP;

        ST_FAST_SRC1_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        fast_src1_fault_addr);
            else begin
              fast_mul_group_q <= 2'd0;
              state_q <= ST_FAST_MUL_REQ;
            end
          end

        ST_FAST_MUL_REQ:
          if (pe_req_ready_i) begin
            state_q <= ST_FAST_MUL_WAIT;
          end

        ST_FAST_MUL_WAIT:
          if (pe_rsp_valid_i) begin
            if (dp_fast_protocol_error_i) begin
              fail_task(NPU_STATUS_BAD_DESC, 48'd0);
            end else begin
              if (fast_mul_last_group) begin
                fast_write_index_q <= 4'd0;
                state_q <= ST_FAST_WRITE_PREP;
              end else begin
                fast_mul_group_q <= fast_mul_group_q + 2'd1;
                state_q <= ST_FAST_MUL_REQ;
              end
            end
          end

        ST_FAST_WRITE_PREP:
          state_q <= ST_FAST_WRITE_CHECK;

        ST_FAST_WRITE_CHECK: begin
          fast_write_addr_valid_q <=
            (fast_dst_write_addr[32:20] == 13'd0) &&
            (fast_dst_write_addr[2:0] == 3'd0);
          state_q <= ST_FAST_WRITE_REQ;
        end

        ST_FAST_WRITE_REQ:
          if (!fast_write_addr_valid_q)
            fail_task(NPU_STATUS_ADDR_FAULT, fast_write_fault_addr);
          else if (l1_req_ready_i) begin
            fast_write_progress_q <=
              fast_write_has_second ? 2'd2 : 2'd1;
            if (fast_write_has_next_pair)
              fast_write_action_q <= FAST_WRITE_NEXT_PAIR;
            else if (col_q +
                     {27'd0, fast_beat_element_count} <
                     fast_row_element_count_q)
              fast_write_action_q <= FAST_WRITE_NEXT_BEAT;
            else if (fast_current_row_last_q)
              fast_write_action_q <= FAST_WRITE_DONE;
            else
              fast_write_action_q <= FAST_WRITE_NEXT_ROW;
            state_q <= ST_FAST_WRITE_RSP;
          end

        ST_FAST_WRITE_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        fast_write_fault_addr);
            else begin
              progress_q <= progress_q +
                {62'd0, fast_write_progress_q};
              case (fast_write_action_q)
                FAST_WRITE_DONE: begin
                  status_q <= NPU_STATUS_SUCCESS;
                  state_q <= ST_DONE;
                end

                FAST_WRITE_NEXT_ROW: begin
                  row_q <= row_q + 1;
                  col_q <= 32'd0;
                  fast_src0_row_base_q <= fast_next_src0_row_addr;
                  fast_src1_row_base_q <= fast_next_src1_row_addr;
                  fast_dst_row_base_q <= fast_next_dst_row_addr;
                  fast_src0_addr_q <= fast_next_src0_row_addr;
                  fast_src1_addr_q <= fast_next_src1_row_addr;
                  fast_dst_addr_q <= fast_next_dst_row_addr;
                  fast_write_index_q <= 4'd0;
                  fast_row_element_count_q <=
                    (row_q + 32'd2 >= rows) ?
                    valid_length : length;
                  fast_current_row_last_q <=
                    row_q + 32'd2 >= rows;
                  state_q <= ST_FAST_ADDR_CHECK;
                end

                FAST_WRITE_NEXT_BEAT: begin
                  col_q <= col_q + {27'd0, fast_elements_per_beat};
                  fast_src0_addr_q <= fast_next_src0_beat_addr;
                  fast_src1_addr_q <= fast_next_src1_beat_addr;
                  fast_dst_addr_q <= fast_next_dst_beat_addr;
                  fast_write_index_q <= 4'd0;
                  state_q <= ST_FAST_ADDR_CHECK;
                end

                default: begin
                  fast_write_index_q <= fast_write_index_q + 4'd2;
                  state_q <= ST_FAST_WRITE_PREP;
                end
              endcase
            end
          end

        ST_SRC2_REQ:
          if (!element_src2_addr_valid_q)
            fail_task(
              NPU_STATUS_ADDR_FAULT, src2_fault_addr
            );
          else if (l1_req_ready_i)
            state_q <= ST_SRC2_RSP;

        ST_SRC2_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        src2_fault_addr);
            else
              state_q <=
                vector_mul_opcode ? ST_MUL_PREP : ST_EXEC;
          end

        ST_KEEP_REQ:
          if (!element_dst_addr_valid_q)
            fail_task(
              NPU_STATUS_ADDR_FAULT, dst_fault_addr
            );
          else if (l1_req_ready_i)
            state_q <= ST_KEEP_RSP;

        ST_KEEP_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        dst_fault_addr);
            else
              state_q <= ST_WRITE_REQ;
          end

        ST_EXEC: begin
          state_q <= ST_EXEC_PIPE_WAIT;
        end

        ST_EXEC_PIPE_WAIT: begin
          if (dp_exec_valid_i) begin
            if (dp_exec_fault_i)
              fail_task(
                NPU_STATUS_NUMERIC_EXCEPTION, dst_fault_addr
              );
            else begin
              if (!element_dst_addr_valid_q)
                fail_task(
                  NPU_STATUS_ADDR_FAULT, dst_fault_addr
                );
              else
                state_q <= ST_WRITE_REQ;
            end
          end
        end

        ST_MUL_PREP: begin
          state_q <= ST_MUL;
        end

        ST_MUL:
          if (pe_req_ready_i) begin
            state_q <= ST_MUL_POST;
          end

        ST_MUL_POST: begin
          if (pe_rsp_valid_i) begin
            if (dp_mul_protocol_error_i)
              fail_task(NPU_STATUS_BAD_DESC, dst_fault_addr);
            else if (dp_mul_continue_i)
              state_q <= ST_MUL;
            else if (dp_mul_numeric_fault_i)
              fail_task(NPU_STATUS_NUMERIC_EXCEPTION, dst_fault_addr);
            else if (!element_dst_addr_valid_q)
              fail_task(NPU_STATUS_ADDR_FAULT, dst_fault_addr);
            else
              state_q <= ST_WRITE_REQ;
          end
        end

        ST_WRITE_REQ:
          if (!element_dst_addr_valid_q)
            fail_task(
              NPU_STATUS_ADDR_FAULT, dst_fault_addr
            );
          else if (int4_defer_low_write) begin
            col_q <= col_q + 1;
            element_src0_addr_q <= next_src0_col_addr;
            element_src1_addr_q <= next_src1_col_addr;
            element_src2_addr_q <= next_src2_col_addr;
            element_dst_addr_q <= next_dst_col_addr;
            element_mask_addr_q <= next_mask_col_addr;
            state_q <= ST_ADDR_CHECK;
          end
          else if (l1_req_ready_i) begin
            write_last_col_q <= current_write_last_col;
            write_last_row_q <= current_write_last_row;
            state_q <= ST_WRITE_RSP;
          end

        ST_WRITE_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        dst_fault_addr);
            else begin
              progress_q <= progress_q +
                ((dst_dtype == NPU_DTYPE_INT4 && col_q[0]) ? 2 : 1);
              if (!write_last_col_q) begin
                col_q <= col_q + 1;
                element_src0_addr_q <= next_src0_col_addr;
                element_src1_addr_q <= next_src1_col_addr;
                element_src2_addr_q <= next_src2_col_addr;
                element_dst_addr_q <= next_dst_col_addr;
                element_mask_addr_q <= next_mask_col_addr;
                state_q <= ST_ADDR_CHECK;
              end else if (!write_last_row_q) begin
                row_q <= row_q + 1;
                col_q <= 32'd0;
                element_src0_row_base_q <= next_src0_row_base;
                element_src1_row_base_q <= next_src1_row_base;
                element_src2_row_base_q <= next_src2_row_base;
                element_dst_row_base_q <= next_dst_row_base;
                element_mask_row_base_q <= next_mask_row_base;
                element_src0_addr_q <= next_src0_row_base;
                element_src1_addr_q <= next_src1_row_base;
                element_src2_addr_q <= next_src2_row_base;
                element_dst_addr_q <= next_dst_row_base;
                element_mask_addr_q <= next_mask_row_base;
                state_q <= ST_ADDR_CHECK;
              end else begin
                status_q <= NPU_STATUS_SUCCESS;
                state_q <= ST_DONE;
              end
            end
          end

        ST_DONE:
          if (done_ready_i)
            state_q <= ST_IDLE;

        default: state_q <= ST_IDLE;
      endcase
    end
  end

endmodule
