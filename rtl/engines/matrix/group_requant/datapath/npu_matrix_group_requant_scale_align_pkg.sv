package npu_matrix_group_requant_scale_align_pkg;
  // GROUP_REQUANT 各阶段共用的宽移位请求；phase 选择由 controller 在组合边界前译码。
  typedef struct packed {
    logic acc_mode;
    logic tile_max_prep;
    logic red_alignment_pending;
    logic final_align;
    logic signed [79:0] acc_operand;
    logic [3:0] acc_amount;
    logic [63:0] tile_operand;
    logic [3:0] tile_amount;
    logic tile_range_error;
    logic [63:0] wide_data;
    logic [7:0] common_shift;
    logic [7:0] row_shift;
    logic [7:0] output_shift;
    logic [7:0] global_shift;
    logic [7:0] activation_shift;
  } npu_matrix_group_requant_scale_align_req_t;

  // 同一拍给 controller 返回宽移位值及各阶段的溢出/输出 scale 状态。
  typedef struct packed {
    logic signed [79:0] shifted;
    logic [63:0] input_magnitude;
    logic [63:0] tile_magnitude;
    logic tile_overflow;
    logic signed [63:0] final_value;
    logic final_overflow;
    logic signed [10:0] output_exponent;
    logic [31:0] output_scale;
  } npu_matrix_group_requant_scale_align_rsp_t;
endpackage
