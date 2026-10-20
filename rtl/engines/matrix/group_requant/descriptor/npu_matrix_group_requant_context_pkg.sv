package npu_matrix_group_requant_context_pkg;
  // GROUP_REQUANT 一条任务的静态配置与 batch 行地址游标。按结构体打包后，
  // descriptor 捕获和行间地址推进由独立寄存器模块统一管理。
  typedef struct packed {
    logic desc_first;
    logic desc_last;
    logic desc_compact_wide;
    logic [1:0] desc_phase;
    logic [2:0] desc_rows;
    logic [19:0] desc_n;
    logic [12:0] desc_k;
    logic [20:0] desc_tile_base;
    logic [4:0] desc_tile_cols;
    logic [14:0] desc_total_tiles;
    logic [20:0] weights_addr_base;
    logic [20:0] profile_addr_base;
    logic [20:0] output_addr_base;
    logic [20:0] activation_addr_base;
    logic [20:0] wide_addr_base;
    logic [20:0] shift_addr_base;
    logic [20:0] output_scale_addr_base;
    logic [20:0] state_addr_base;
    logic [20:0] summary_addr_base;
    logic [63:0] profile_bytes;
    logic [63:0] output_bytes;
  } npu_matrix_group_requant_context_t;
endpackage
