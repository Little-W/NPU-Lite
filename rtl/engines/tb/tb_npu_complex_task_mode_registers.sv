`timescale 1ns/1ps
module tb_npu_complex_task_mode_registers;
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  logic clk=0,reset_n=0,capture=0,zp=0;
  logic [7:0] opcode=0;
  complex_task_modes_t with_generic,without_generic,expected;
  npu_complex_task_mode_registers #(.ENABLE_GENERIC_SOFTMAX_STAT(1)) full(
    .clk_i(clk),.reset_n,.capture_i(capture),.opcode_i(opcode),.zero_point_enable_i(zp),.modes_o(with_generic));
  npu_complex_task_mode_registers #(.ENABLE_GENERIC_SOFTMAX_STAT(0)) minimal(
    .clk_i(clk),.reset_n,.capture_i(capture),.opcode_i(opcode),.zero_point_enable_i(zp),.modes_o(without_generic));
  always #5 clk=~clk;
  integer checks=0;
  // 黄金模型直接按指令语义生成，不复用 DUT 的比较与捕获逻辑。
  task automatic check;
    if(with_generic !== expected) $fatal(1,"Captured task mode mismatch");
    if(without_generic !== (expected & 9'b111111000)) $fatal(1,"Generic-disabled task mode mismatch");
    checks++;
  endtask
  initial begin
    expected='0;repeat(2) @(negedge clk);reset_n=1;
    for(int item=0;item<512;item++) begin
      capture=1;opcode=8'(item>>1);zp=item[0];
      expected='0;
      case(opcode)
        NPU_COMPLEX_ADD_RESCALE: expected.qadd=zp;
        NPU_COMPLEX_MUL_RESCALE: expected.qmul=zp;
        NPU_COMPLEX_REQUANTIZE: expected.qrequant=zp;
        NPU_COMPLEX_ACT: expected.qact=zp;
        NPU_COMPLEX_NORM: expected.qnorm=zp;
        NPU_COMPLEX_FP32_REQUANTIZE: expected.qfp32_requant=zp;
        NPU_COMPLEX_SOFTMAX: begin expected.generic_softmax=1;expected.qsoftmax=zp;end
        NPU_COMPLEX_STAT: expected.generic_stat=1;
        default: begin end
      endcase
      @(posedge clk);#1;check();@(negedge clk);
      // 执行期改变上游载荷但不准入，模式必须保持上一条任务快照。
      capture=0;opcode=~opcode;zp=~zp;
      @(posedge clk);#1;check();@(negedge clk);
    end
    reset_n=0;expected='0;#1;check();
    $display("COMPLEX_TASK_MODE_CAPTURE_PASS checks=%0d opcodes=256",checks);$finish;
  end
endmodule
