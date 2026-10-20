// GROUP_REQUANT 执行期 L1 地址与分组 beat 索引的组合接口。
package npu_matrix_group_requant_address_pkg;
  typedef struct packed {
    logic [20:0] profile_addr;
    logic [20:0] profile_group_addr;
    logic [20:0] state_addr;
    logic [20:0] output_addr;
    logic [20:0] activation_addr;
    logic [20:0] wide_addr;
    logic [20:0] shift_addr;
    logic [20:0] summary_addr;
    logic [4:0] profile_req;
    logic [3:0] profile_header_req;
    logic [2:0] state_req;
    logic [3:0] scratch_req;
    logic [4:0] activation_req;
    logic [5:0] group;
    logic [5:0] wide_req;
    logic [5:0] final_wide_req;
    logic [5:0] final_wide_rsp;
    logic [3:0] scale_read_column;
    logic [3:0] accum_meta_req;
    logic [3:0] accum_meta_rsp;
    logic [31:0] tile_index;
    logic [20:0] tile_base;
    logic [4:0] tile_columns;
    logic compact_wide;
    logic double_scratch;
    logic state_is_wide;
    logic state_is_final_wide;
    logic [63:0] shift_data0;
    logic [63:0] shift_data1;
    logic [7:0] shift_strobe0;
    logic [7:0] shift_strobe1;
    logic [7:0] tile_shift;
    logic [63:0] tile_max;
    logic [31:0] reduce_count;
  } npu_matrix_group_requant_address_req_t;

  typedef struct packed {
    logic [20:0] profile_stream_addr;
    logic [20:0] profile_header_stream_addr;
    logic [20:0] state_stream_addr;
    logic [20:0] scratch_stream_addr;
    logic [20:0] activation_stream_addr;
    logic [5:0] wide_beat_count;
    logic [20:0] wide_stream_addr;
    logic [5:0] final_wide_beat_count;
    logic [3:0] final_wide_rsp_column;
    logic [20:0] final_wide_stream_addr;
    logic [3:0] wide_read_column;
    logic [3:0] accum_meta_beat_count;
    logic [20:0] accum_meta_req_addr;
    logic [20:0] accum_meta_rsp_addr;
    logic [63:0] accum_meta_req_data;
    logic [7:0] accum_meta_req_strobe;
  } npu_matrix_group_requant_address_rsp_t;
endpackage
