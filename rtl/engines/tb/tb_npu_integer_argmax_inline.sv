module tb_npu_integer_argmax_inline;
  import npu_rtl_pkg::*;
  logic [127:0] cmd;
  wire valid;
  wire [2047:0] desc;
  npu_inline_complex_desc_decode dut(.cmd_i(cmd),.valid_o(valid),.desc_flat_o(desc));
  initial begin
    cmd=0;cmd[127:122]=42;cmd[81:80]=NPU_DTYPE_INT16;
    cmd[79:64]=16'h5400;cmd[47:32]=16'h5500;
    cmd[26:19]=255;cmd[12]=1;#1;
    if(!valid||desc[448+:32]!=32'h210bf||desc['h50*8+:32]!=512||desc['h5c*8+:32]!=4)
      $fatal(1,"INT16 tiled ARGMAX inline ABI");
    cmd[16:14]=1;#1;if(!valid||desc['hac*8+:8]!=1) $fatal(1,"ARGMAX PARTIAL");
    cmd[13]=1;#1;if(valid) $fatal(1,"INT16 cannot be binary32");
    cmd[13]=0;cmd[81:80]=NPU_DTYPE_INT32;#1;if(valid) $fatal(1,"INT32 tiled layout unsupported");
    cmd[81:80]=NPU_DTYPE_INT8;#1;
    if(!valid||desc[448+:32]!=32'h21095) $fatal(1,"legacy INT8 tiled ABI");
    $display("INTEGER_ARGMAX_INLINE_PASS int8 int16 layout format_validation");$finish;
  end
endmodule
