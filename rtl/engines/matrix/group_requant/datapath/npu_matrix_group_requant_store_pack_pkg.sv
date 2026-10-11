package npu_matrix_group_requant_store_pack_pkg;
  // GROUP_REQUANT 最终量化输出与公共 shift 元数据的打包输入。
  typedef struct packed {
    logic [4:0] tile_columns;
    logic [3:0] beat;
    logic [16*16-1:0] output_codes;
    logic [16*8-1:0] common_shifts;
  } npu_matrix_group_requant_store_pack_req_t;

  // 一次组合计算生成最终输出 beat 和两段 shift 元数据写载荷。
  typedef struct packed {
    logic [63:0] output_data;
    logic [7:0] output_strobe;
    logic [63:0] shift_data0;
    logic [63:0] shift_data1;
    logic [7:0] shift_strobe0;
    logic [7:0] shift_strobe1;
  } npu_matrix_group_requant_store_pack_rsp_t;
endpackage
