// 通用 Complex 命令模式寄存器，配置有效位与 opcode 在同一准入拍采样。
// 不新增任务流水级：后续原有 CHECK 阶段和计算状态使用该稳定模式快照。
module npu_complex_task_mode_registers #(
  parameter bit ENABLE_GENERIC_SOFTMAX_STAT = 1'b1,
  parameter bit ENABLE_RAW_FP32_NORM = 1'b1
)(
  input  wire                                                clk_i,               // 时钟
  input  wire                                                reset_n,             // 低有效异步复位
  input  wire                                                capture_i,           // 任务准入锁存使能
  input  wire [7:0]                                          opcode_i,            // Complex 命令操作码
  input  wire                                                zero_point_enable_i, // 零点量化模式使能
  input  wire [1631:0]                                       desc_i,              // 原始命令描述符
  output wire                                                raw_fp32_norm_o,     // 原始 FP32 归一化模式标志
  output wire npu_complex_controller_pkg::complex_task_modes_t modes_o            // 锁存后的任务模式快照
);
  import npu_engine_pkg::*;
  // raw FP32 识别包含多个格式/scale 比较，必须在准入时登记，不能串接
  // 在执行期 FP32 clip 比较器和数学请求 FIFO 的数据入口之前。
  wire [31:0] function_code = desc_i[16'h4c*8 +:32];
  wire [7:0]  dtype_tuple   = desc_i[448 +:8];
  wire raw_mode = ENABLE_RAW_FP32_NORM && !zero_point_enable_i &&
      (opcode_i == NPU_COMPLEX_NORM ||
       (opcode_i == NPU_COMPLEX_ACT && function_code == 3)) &&
      desc_i[16'haf*8] && dtype_tuple[1:0] == NPU_DTYPE_INT32 &&
      (opcode_i == NPU_COMPLEX_ACT || dtype_tuple[3:2] == NPU_DTYPE_INT32) &&
      dtype_tuple[7:6] == NPU_DTYPE_INT32 &&
      (function_code != 5 || dtype_tuple[5:4] == NPU_DTYPE_INT32) &&
      desc_i[16'h70*8 +:32] == 32'h3f800000 &&
      (opcode_i == NPU_COMPLEX_ACT || desc_i[16'h74*8 +:32] == 32'h3f800000) &&
      desc_i[16'h7c*8 +:32] == 32'h3f800000 &&
      (function_code != 5 || desc_i[16'h78*8 +:32] == 32'h3f800000);

  logic raw_fp32_norm_q;
  npu_complex_controller_pkg::complex_task_modes_t modes_q;

  assign raw_fp32_norm_o = raw_fp32_norm_q;
  assign modes_o         = modes_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) raw_fp32_norm_q <= 1'b0;
    else if (capture_i) raw_fp32_norm_q <= raw_mode;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) modes_q <= '0;
    else if (capture_i) begin
      modes_q.qadd <= opcode_i == NPU_COMPLEX_ADD_RESCALE && zero_point_enable_i;
      modes_q.qmul <= opcode_i == NPU_COMPLEX_MUL_RESCALE && zero_point_enable_i;
      modes_q.qrequant <= opcode_i == NPU_COMPLEX_REQUANTIZE && zero_point_enable_i;
      modes_q.qact <= opcode_i == NPU_COMPLEX_ACT && zero_point_enable_i;
      modes_q.qnorm <= opcode_i == NPU_COMPLEX_NORM && zero_point_enable_i;
      modes_q.qfp32_requant <= opcode_i == NPU_COMPLEX_FP32_REQUANTIZE && zero_point_enable_i;
      modes_q.generic_softmax <= ENABLE_GENERIC_SOFTMAX_STAT && opcode_i == NPU_COMPLEX_SOFTMAX;
      modes_q.generic_stat <= ENABLE_GENERIC_SOFTMAX_STAT && opcode_i == NPU_COMPLEX_STAT;
      modes_q.qsoftmax <= ENABLE_GENERIC_SOFTMAX_STAT && opcode_i == NPU_COMPLEX_SOFTMAX && zero_point_enable_i;
    end
  end
endmodule
