// 通用 Complex 命令模式寄存器，配置有效位与 opcode 在同一准入拍采样。
// 不新增任务流水级：后续原有 CHECK 阶段和计算状态使用该稳定模式快照。
module npu_complex_task_mode_registers #(
  parameter bit ENABLE_GENERIC_SOFTMAX_STAT = 1'b1
)(
  input logic clk_i, input logic reset_n, input logic capture_i,
  input logic [7:0] opcode_i, input logic zero_point_enable_i,
  output npu_complex_controller_pkg::complex_task_modes_t modes_o
);
  import npu_engine_pkg::*;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) modes_o <= '0;
    else if (capture_i) begin
      modes_o.qadd <= opcode_i == NPU_COMPLEX_ADD_RESCALE && zero_point_enable_i;
      modes_o.qmul <= opcode_i == NPU_COMPLEX_MUL_RESCALE && zero_point_enable_i;
      modes_o.qrequant <= opcode_i == NPU_COMPLEX_REQUANTIZE && zero_point_enable_i;
      modes_o.qact <= opcode_i == NPU_COMPLEX_ACT && zero_point_enable_i;
      modes_o.qnorm <= opcode_i == NPU_COMPLEX_NORM && zero_point_enable_i;
      modes_o.qfp32_requant <= opcode_i == NPU_COMPLEX_FP32_REQUANTIZE && zero_point_enable_i;
      modes_o.generic_softmax <= ENABLE_GENERIC_SOFTMAX_STAT && opcode_i == NPU_COMPLEX_SOFTMAX;
      modes_o.generic_stat <= ENABLE_GENERIC_SOFTMAX_STAT && opcode_i == NPU_COMPLEX_STAT;
      modes_o.qsoftmax <= ENABLE_GENERIC_SOFTMAX_STAT && opcode_i == NPU_COMPLEX_SOFTMAX && zero_point_enable_i;
    end
  end
endmodule
