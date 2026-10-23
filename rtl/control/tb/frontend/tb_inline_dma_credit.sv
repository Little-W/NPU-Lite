// 检查静态COPY指令的额度策略；外存/其他类型不继承本地转换的4项信用。
module tb_inline_dma_credit;
  import npu_rtl_pkg::*;
  logic [127:0] cmd;
  logic valid;
  logic [3:0] engine;
  logic [7:0] opcode;
  logic [2047:0] desc;
  integer cases_checked=0;
  npu_inline_desc_decode dut(
    .cmd_i(cmd),.input_base_i(48'h1000),.weight_base_i(48'h2000),
    .work_base_i(48'h3000),.output_base_i(48'h4000),.kv_base_i(48'h5000),
    .param_l1_base_i(21'd0),.valid_o(valid),.engine_o(engine),.opcode_o(opcode),.desc_flat_o(desc));
  initial begin
    for(integer op=5;op<=6;op++)
      for(integer src=0;src<4;src++)
        for(integer dst=0;dst<4;dst++)
          for(integer spaces=0;spaces<4;spaces++)
            for(integer tail=0;tail<2;tail++)begin
              integer expected_credit;
              logic [27:0] sref,dref;
              sref=28'h200 | (spaces[0] ? 28'h9000000 : 0);
              dref=28'h400 | (spaces[1] ? 28'h9000000 : 0);
              cmd=0;cmd[127:122]=6'(op);cmd[121:112]=10'd42;
              cmd[111:88]=24'hffffff;cmd[87]=1;
              cmd[81:80]=2'(src);cmd[79:52]=sref;cmd[51:24]=dref;
              cmd[23:4]=tail ? 20'd2 : 20'd256;cmd[3:2]=2'(dst);
              #1;
              assert(valid==(src!=NPU_DTYPE_INT4 && dst!=NPU_DTYPE_INT4))
                else $fatal(1,"inline COPY validity changed");
              expected_credit=spaces==0 &&
                ((src==NPU_DTYPE_INT16 && dst==NPU_DTYPE_INT32) ||
                 (src==NPU_DTYPE_INT32 && dst==NPU_DTYPE_INT16)) ? 4 : 1;
              if(valid)begin
                assert(engine==NPU_ENGINE_DMA && desc['h45*8+:8]==8'(expected_credit))
                  else $fatal(1,"inline COPY credit mismatch");
                assert(desc[64+:64]==64'h200+(spaces[0] ? 64'h1000 : 0) &&
                       desc[256+:64]==64'h400+(spaces[1] ? 64'h1000 : 0))
                  else $fatal(1,"inline COPY address changed");
              end
              cases_checked++;
            end
    $display("INLINE_DMA_CREDIT_ALL_PASS cases=%0d",cases_checked);$finish;
  end
endmodule
