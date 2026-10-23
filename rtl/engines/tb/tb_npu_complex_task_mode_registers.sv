`timescale 1ns/1ps
module tb_npu_complex_task_mode_registers;
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  logic clk=0,reset_n=0,capture=0,zp=0;
  logic [7:0] opcode=0;
  logic [1631:0] desc=0;
  logic raw_full, raw_minimal;
  complex_task_modes_t with_generic,without_generic,expected;
  npu_complex_task_mode_registers #(.ENABLE_GENERIC_SOFTMAX_STAT(1)) full(
    .clk_i(clk),.reset_n,.capture_i(capture),.opcode_i(opcode),.zero_point_enable_i(zp),.desc_i(desc),.raw_fp32_norm_o(raw_full),.modes_o(with_generic));
  npu_complex_task_mode_registers #(.ENABLE_GENERIC_SOFTMAX_STAT(0),.ENABLE_RAW_FP32_NORM(0)) minimal(
    .clk_i(clk),.reset_n,.capture_i(capture),.opcode_i(opcode),.zero_point_enable_i(zp),.desc_i(desc),.raw_fp32_norm_o(raw_minimal),.modes_o(without_generic));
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
    // 合法 raw RMSNorm/LayerNorm/SiLU，以及逐字段破坏；描述符在未准入时
    // 任意改变都不得改变快照，不以执行期输入稳定来掩盖模式登记错误。
    for(int kind=0;kind<3;kind++) begin
      for(int invalid=0;invalid<12;invalid++) begin
        capture=1; zp=0; opcode=kind==2 ? NPU_COMPLEX_ACT : NPU_COMPLEX_NORM;
        desc='0; desc[16'haf*8]=1; desc[448+:8]={4{NPU_DTYPE_INT32}};
        desc[16'h4c*8+:32]=kind==2 ? 3 : (kind==1 ? 5 : 6);
        desc[16'h70*8+:32]=32'h3f800000; desc[16'h74*8+:32]=32'h3f800000;
        desc[16'h78*8+:32]=32'h3f800000; desc[16'h7c*8+:32]=32'h3f800000;
        case(invalid)
          1: zp=1;
          2: desc[16'haf*8]=0;
          3: desc[448+:2]=0;
          4: desc[448+6+:2]=0;
          5: desc[16'h70*8+:32]=32'h40000000;
          6: desc[16'h7c*8+:32]=32'h40000000;
          7: desc[448+2+:2]=0;
          8: desc[16'h74*8+:32]=32'h40000000;
          9: desc[448+4+:2]=0;
          10: desc[16'h78*8+:32]=32'h40000000;
          11: opcode=NPU_COMPLEX_STAT;
          default: begin end
        endcase
        begin
          bit want_raw;
          want_raw=invalid==0 || ((invalid==7 || invalid==8) && kind==2) ||
                  ((invalid==9 || invalid==10) && kind!=1);
          @(posedge clk);#1;
          if(raw_full!==want_raw || raw_minimal!==0)
            $fatal(1,"raw mode capture kind=%0d invalid=%0d expected=%0b got=%0b",kind,invalid,want_raw,raw_full);
          @(negedge clk);capture=0;desc=~desc;opcode=~opcode;zp=~zp;
          @(posedge clk);#1;
          if(raw_full!==want_raw || raw_minimal!==0) $fatal(1,"raw mode changed without admission");
          @(negedge clk);
        end
      end
    end
    $display("COMPLEX_RAW_MODE_CAPTURE_PASS cases=36");
    reset_n=0;expected='0;#1;check();
    if(raw_full!==0 || raw_minimal!==0) $fatal(1,"raw mode reset failed");
    $display("COMPLEX_TASK_MODE_CAPTURE_PASS checks=%0d opcodes=256",checks);$finish;
  end
endmodule
