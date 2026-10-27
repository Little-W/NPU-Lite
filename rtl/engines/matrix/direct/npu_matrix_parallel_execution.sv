// 统一大阵列的执行入口；私有分组任务与公开多形状tile共享外部同一批PE，禁止并发占用。
module npu_matrix_parallel_execution #(parameter int DATA_W=256) (
  input logic clk_i,reset_n,input logic task_valid_i,output logic task_ready_o,
  input logic [7:0] opcode_i,input logic [11:0] command_id_i,input logic [2047:0] desc_i,
  input logic result_only_i,w4_only_i,output logic candidate_o,active_o,array_clear_o,
  output logic sum_capable_o,sum_valid_o,output logic signed [31:0] sum_o,
  output logic [1:0] dtype_o,output logic w4_o,
  output npu_matrix_parallel_pkg::parallel_step_t array_o,input logic array_ready_i,
  input npu_matrix_parallel_pkg::parallel_result_t array_i,output logic array_result_ready_o,
  output logic done_valid_o,input logic done_ready_i,output logic [7:0] done_status_o,
  output logic [47:0] done_fault_o,output logic [63:0] done_progress_o,output logic [511:0] result_o,
  output logic mem_req_valid_o,input logic mem_req_ready_i,output logic [20:0] mem_req_addr_o,output logic [DATA_W/64-1:0] mem_req_mask_o,
  input logic mem_rsp_valid_i,output logic mem_rsp_ready_o,input logic [DATA_W-1:0] mem_rsp_data_i,
  input logic [2:0] mem_rsp_status_i,
  output logic tile_active_o,compact_c_o,write_valid_o,write_write_o,input logic write_ready_i,
  output logic [20:0] write_base_o,output logic [2:0] write_pair_o,output logic [1023:0] write_data_o,
  input logic write_rsp_valid_i,output logic write_rsp_ready_o,input logic [2:0] write_rsp_status_i,
  input logic [1023:0] write_rsp_data_i
);
  import npu_engine_pkg::*;
  logic [2047:0] expected;
  logic group_candidate,group_active,group_clear,group_ready,group_done;
  logic [7:0] group_status,tile_status;logic [47:0] group_fault,tile_fault;
  logic [63:0] group_progress,tile_progress;logic [511:0] group_raw,tile_raw;
  logic tile_candidate,tile_clear,tile_ready,tile_done;
  logic group_mem_valid,group_mem_ready,tile_mem_valid,tile_mem_ready;
  logic [20:0] group_addr,tile_addr;
  logic group_result_ready,tile_result_ready;
  logic [DATA_W/64-1:0] group_mask;
  npu_matrix_parallel_pkg::parallel_step_t group_packet,tile_packet;
  npu_matrix_group_requant_direct_desc u_shape(
    .activation_addr_i(desc_i[64+:21]),.weights_addr_i(desc_i[128+:21]),
    .output_addr_i(desc_i[256+:21]),.group_i(6'd0),.tile_columns_i(desc_i[544+:5]),
    .double_scratch_i(1'b0),.descriptor_o(expected));
  assign group_candidate=result_only_i && opcode_i==NPU_MATRIX_DIRECT_GEMM && desc_i==expected &&
      desc_i[544+:32]>=1 && desc_i[544+:32]<=16 && desc_i[64+:3]==0 && desc_i[128+:3]==0 &&
      desc_i[256+:3]==0 && {1'b0,desc_i[64+:21]}+22'd128<=22'h200000 &&
      {1'b0,desc_i[128+:21]}+22'd1024<=22'h200000 && {1'b0,desc_i[256+:21]}+22'd64<=22'h200000;
  assign result_o=tile_active_o ? tile_raw : group_raw;
  assign active_o=group_active || tile_active_o;
  assign candidate_o=group_candidate || tile_candidate;
  assign task_ready_o=group_candidate ? group_ready : tile_ready;
  assign array_clear_o=group_clear || tile_clear;
  assign sum_capable_o=group_candidate;
  assign sum_valid_o=group_active && group_done && group_status==NPU_STATUS_SUCCESS;
  assign array_o=tile_active_o ? tile_packet : group_packet;
  assign array_result_ready_o=tile_active_o ? tile_result_ready : group_result_ready;
  assign done_valid_o=tile_active_o ? tile_done : group_done;
  assign done_status_o=tile_active_o ? tile_status : group_status;
  assign done_fault_o=tile_active_o ? tile_fault : group_fault;
  assign done_progress_o=tile_active_o ? tile_progress : group_progress;
  assign mem_req_valid_o=tile_active_o ? tile_mem_valid : group_mem_valid;
  assign mem_req_addr_o=tile_active_o ? tile_addr : group_addr;
  assign mem_req_mask_o=tile_active_o ? {{(DATA_W/64-4){1'b0}},4'hf} : group_mask;
  assign mem_rsp_ready_o=tile_active_o ? tile_mem_ready : group_mem_ready;
  logic [1:0] tile_dtype;logic tile_w4;
  assign dtype_o=tile_active_o || tile_candidate ? tile_dtype : NPU_DTYPE_INT8;
  assign w4_o=tile_active_o || tile_candidate ? tile_w4 : 1'b1;
  npu_matrix_parallel_group_feeder #(.DATA_W(DATA_W)) u_group(
    .clk_i,.reset_n,.task_valid_i(task_valid_i && group_candidate && !active_o),.task_ready_o(group_ready),
    .a_base_i(desc_i[64+:21]),.b_base_i(desc_i[128+:21]),.columns_i(desc_i[544+:5]),.tag_i(command_id_i),
    .active_o(group_active),.array_clear_o(group_clear),.array_o(group_packet),.array_ready_i,
    .array_i,.array_result_ready_o(group_result_ready),.done_valid_o(group_done),.done_ready_i,
    .done_status_o(group_status),.done_fault_addr_o(group_fault),.done_progress_o(group_progress),
    .result_o(group_raw),.activation_sum_o(sum_o),.mem_req_valid_o(group_mem_valid),
    .mem_req_ready_i(mem_req_ready_i && !tile_active_o),.mem_req_addr_o(group_addr),.mem_req_mask_o(group_mask),
    .mem_rsp_valid_i(mem_rsp_valid_i && !tile_active_o),.mem_rsp_ready_o(group_mem_ready),
    .mem_rsp_data_i,.mem_rsp_status_i);
  npu_matrix_parallel_tile_engine u_tile(
    .clk_i,.reset_n,.task_valid_i(task_valid_i && tile_candidate && !active_o),.task_ready_o(tile_ready),
    .opcode_i,.desc_i,.tag_i(command_id_i),.result_only_i,.w4_only_i,.eligible_o(tile_candidate),
    .active_o(tile_active_o),.array_clear_o(tile_clear),.dtype_o(tile_dtype),.w4_o(tile_w4),.compact_c_o,
    .array_o(tile_packet),.array_ready_i,.array_i,.array_result_ready_o(tile_result_ready),
    .mem_req_valid_o(tile_mem_valid),.mem_req_ready_i(mem_req_ready_i && tile_active_o),
    .mem_req_addr_o(tile_addr),.mem_rsp_valid_i(mem_rsp_valid_i && tile_active_o),
    .mem_rsp_ready_o(tile_mem_ready),.mem_rsp_data_i(mem_rsp_data_i[255:0]),.mem_rsp_status_i,
    .write_valid_o,.write_write_o,.write_ready_i,.write_base_o,.write_pair_o,.write_data_o,
    .write_rsp_valid_i,.write_rsp_ready_o,.write_rsp_status_i,.write_rsp_data_i,
    .raw_result_o(tile_raw),.done_valid_o(tile_done),.done_ready_i,.done_status_o(tile_status),.done_fault_o(tile_fault),.done_progress_o(tile_progress));
endmodule
