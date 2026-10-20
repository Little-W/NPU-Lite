// 驱动/汇编器 raw SiLU 的静态 cmd128，与外部 descriptor 使用同一 af 标志。
module tb_npu_fp32_silu_inline;
  import npu_rtl_pkg::*;
  logic [127:0] cmd;
  wire valid;
  wire [2047:0] desc;
  npu_inline_complex_desc_decode dut(.cmd_i(cmd), .valid_o(valid), .desc_flat_o(desc));
  initial begin
    cmd = '0;
    cmd[127:122] = 26; cmd[81:80] = NPU_DTYPE_INT32;
    cmd[79:64] = 16'h0100; cmd[47:32] = 16'h0120;
    cmd[26:19] = 8'd6; cmd[18:0] = 19'h60102;
    #1;
    if (!valid || desc['haf*8+:8] != 1 || desc['h4c*8+:32] != 3 ||
        desc['h70*8+:32] != 32'h3f800000 ||
        desc['h7c*8+:32] != 32'h3f800000 ||
        desc['h98*8+:32] != 32'h7f7fffff)
      $fatal(1, "raw FP32 SiLU inline ABI mismatch");
    cmd[81:80] = NPU_DTYPE_INT16; #1;
    if (valid) $fatal(1, "raw SiLU must reject INT16 containers");
    cmd[81:80] = NPU_DTYPE_INT32; cmd[18:17] = 0; #1;
    if (valid) $fatal(1, "raw ACT flag is only defined for SiLU");
    cmd[18:17] = 3; cmd[4] = 1; #1;
    if (valid) $fatal(1, "raw SiLU reserved bits accepted");
    $display("FP32_SILU_INLINE_PASS driver_assembler_rtl_abi");
    $finish;
  end
endmodule
