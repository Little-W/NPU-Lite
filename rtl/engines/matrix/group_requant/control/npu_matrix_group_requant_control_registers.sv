// GROUP_REQUANT 架构状态统一提交寄存器。
// 异步复位先对整个打包结构体清零，再覆盖非零初值字段，确保综合时全部复位值为常量。
module npu_matrix_group_requant_control_registers (
  input  wire clk_i,   // 时钟
  input  wire reset_n, // 低有效异步复位
  input  wire npu_matrix_group_requant_control_pkg::group_requant_control_state_t next_i,  // 下一拍状态
  output wire npu_matrix_group_requant_control_pkg::group_requant_control_state_t state_o  // 当前状态
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;

  group_requant_control_state_t control_q;
  assign state_o = control_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      control_q                                  <= '0;
      control_q.state_q                          <= IDLE;
      control_q.mem_resume_q                     <= IDLE;
      control_q.status_q                         <= NPU_STATUS_SUCCESS;
      control_q.pipe_direct_status_q             <= NPU_STATUS_SUCCESS;
      control_q.required_profile_bytes_compact_q <= 14'd64;
      control_q.required_profile_bytes_legacy_q  <= 14'd64;
    end else begin
      control_q <= next_i;
    end
  end
endmodule
