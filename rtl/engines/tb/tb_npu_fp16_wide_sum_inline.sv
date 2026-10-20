module tb_npu_fp16_wide_sum_inline;
  import npu_rtl_pkg::*;
  logic [127:0] cmd;
  wire valid;
  wire [2047:0] desc;
  npu_inline_complex_desc_decode dut(.cmd_i(cmd),.valid_o(valid),.desc_flat_o(desc));
  initial begin
    cmd=0;cmd[127:122]=39;cmd[81:80]=NPU_DTYPE_INT16;
    cmd[47:32]=16'h80;cmd[26:19]=255;cmd[13]=1;
    #1;
    if(!valid||desc[448+:32]!=32'h1083||desc['h50*8+:32]!=512||desc['h5c*8+:32]!=8)
      $fatal(1,"wide SUM cmd128 decode");
    cmd[16:14]=2;#1;
    if(!valid||desc['hac*8+:8]!=2) $fatal(1,"wide SUM FINAL metadata");
    cmd[81:80]=NPU_DTYPE_INT32;#1;if(valid) $fatal(1,"FP32 wide flag must reject");
    cmd[81:80]=NPU_DTYPE_INT16;cmd[12]=1;#1;if(valid) $fatal(1,"reserved metadata accepted");
    cmd[12]=0;cmd[13]=0;#1;
    if(!valid||desc[448+:32]!=32'h10c3) $fatal(1,"legacy FP16 SUM changed");
    $display("FP16_WIDE_SUM_INLINE_PASS");$finish;
  end
endmodule
