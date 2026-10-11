// GROUP_REQUANT 共用 L1 端口的请求源选择器。
// 各流在控制器中互斥；这里采用掩码或合并地址和写载荷，保持固定组合路径。
module npu_matrix_group_requant_l1_port (
  input  logic        sel_state_i,
  input  logic        sel_profile_header_i,
  input  logic        sel_profile_entry_i,
  input  logic        sel_scratch_i,
  input  logic        sel_activation_sum_i,
  input  logic        sel_wide_i,
  input  logic        sel_final_wide_i,
  input  logic        sel_shift_i,
  input  logic        state_mem_write_i,
  input  logic [19:0] state_mem_addr_i,
  input  logic [63:0] state_mem_wdata_i,
  input  logic [7:0]  state_mem_wstrb_i,
  input  logic [19:0] state_addr_i,
  input  logic [19:0] profile_header_addr_i,
  input  logic [19:0] profile_entry_addr_i,
  input  logic [19:0] scratch_addr_i,
  input  logic [19:0] activation_sum_addr_i,
  input  logic [19:0] wide_addr_i,
  input  logic [19:0] final_wide_addr_i,
  input  logic [19:0] shift_addr_i,
  input  logic [63:0] wide_wdata_i,
  input  logic [63:0] shift_wdata_i,
  input  logic [7:0]  shift_wstrb_i,
  input  logic        state_rsp_ready_i,
  input  logic        profile_header_rsp_ready_i,
  input  logic        profile_entry_rsp_ready_i,
  input  logic        scratch_rsp_ready_i,
  input  logic        activation_sum_rsp_ready_i,
  input  logic        wide_rsp_ready_i,
  input  logic        final_wide_rsp_ready_i,
  input  logic        shift_rsp_ready_i,
  output logic        req_write_o,
  output logic [19:0] req_addr_o,
  output logic [63:0] req_wdata_o,
  output logic [7:0]  req_wstrb_o,
  output logic        rsp_ready_o
);
  wire sel_mem_default = !(sel_state_i || sel_profile_header_i ||
      sel_profile_entry_i || sel_scratch_i || sel_activation_sum_i ||
      sel_wide_i || sel_final_wide_i || sel_shift_i);

  // 状态译码互斥；掩码合并避免在 64 位请求载荷上形成优先级链。
  always_comb begin
    req_write_o = sel_wide_i || sel_shift_i ||
                  (sel_mem_default && state_mem_write_i);
    req_addr_o =
        ({20{sel_state_i}}           & state_addr_i) |
        ({20{sel_profile_header_i}}  & profile_header_addr_i) |
        ({20{sel_profile_entry_i}}   & profile_entry_addr_i) |
        ({20{sel_scratch_i}}         & scratch_addr_i) |
        ({20{sel_activation_sum_i}}  & activation_sum_addr_i) |
        ({20{sel_wide_i}}            & wide_addr_i) |
        ({20{sel_final_wide_i}}      & final_wide_addr_i) |
        ({20{sel_shift_i}}           & shift_addr_i) |
        ({20{sel_mem_default}}       & state_mem_addr_i);
    req_wdata_o = ({64{sel_wide_i}} & wide_wdata_i) |
                  ({64{sel_shift_i}} & shift_wdata_i) |
                  ({64{sel_mem_default}} & state_mem_wdata_i);
    req_wstrb_o = ({8{sel_wide_i}} & 8'hff) |
                  ({8{sel_shift_i}} & shift_wstrb_i) |
                  ({8{sel_mem_default}} & state_mem_wstrb_i);
    rsp_ready_o = state_rsp_ready_i || profile_header_rsp_ready_i ||
                  profile_entry_rsp_ready_i || scratch_rsp_ready_i ||
                  activation_sum_rsp_ready_i || wide_rsp_ready_i ||
                  final_wide_rsp_ready_i || shift_rsp_ready_i;
  end
endmodule
