// 只缩窄已准入任务的功能快照；descriptor高位的非法别名必须被完整校验拒绝。
begin : check_function_width_contract
  logic [7:0] test_opcode;
  logic [31:0] test_function;
  integer checks;
  checks = 0;
  l1.mem['h100] = 8'd1;
  l1.mem['h130] = 8'd1;
  for (integer family = 0; family < 4; family++) begin
    test_opcode = family == 0 ? NPU_COMPLEX_NORM :
                  family == 3 ? NPU_COMPLEX_ARGMAX : NPU_COMPLEX_STAT;
    test_function = family == 0 ? 32'd6 : family == 1 ? 32'd7 :
                    family == 2 ? 32'd9 : 32'd20;
    for (integer high_bit = 5; high_bit < 32; high_bit++) begin
      setup_fp_task(test_opcode, test_function | (32'd1 << high_bit),
        64'h100, 64'h130, 64'd0, 64'h1c0, 32'd1,
        32'h3f800000, 32'h3f800000, 32'd0, 32'h3f800000, 32'h358637bd);
      if (family != 0) begin
        put32('h38, 32'h0000_1095);
        put32('h5c, 32'd4);
        put32('h70, 32'd0); put32('h74, 32'd0); put32('h78, 32'd0);
        put32('h7c, 32'd0); put32('h90, 32'd0);
      end
      submit_and_expect(NPU_STATUS_BAD_DESC);
      if (done_progress != 0) $fatal(1, "invalid function alias performed work");
      checks++;
    end
    // 每类非法序列之后，原功能必须仍能正确准入和返回。
    setup_fp_task(test_opcode, test_function,
      64'h100, 64'h130, 64'd0, 64'h1c0, 32'd1,
      32'h3f800000, 32'h3f800000, 32'd0, 32'h3f800000, 32'h358637bd);
    if (family != 0) begin
      put32('h38, 32'h0000_1095);
      put32('h5c, 32'd4);
      put32('h70, 32'd0); put32('h74, 32'd0); put32('h78, 32'd0);
      put32('h7c, 32'd0); put32('h90, 32'd0);
    end
    $display("FUNCTION_VALID_RECOVERY family=%0d", family);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (family == 0 && l1.mem['h1c0] !== 8'd1)
      $fatal(1, "legal RMSNorm recovery result mismatch");
    if (family != 0 && l1_get32('h1c0) !== (family == 3 ? 32'd0 : 32'd1))
      $fatal(1, "legal statistics/ARGMAX recovery result mismatch");
    checks++;
  end
  $display("COMPLEX_FUNCTION_WIDTH_CONTRACT checks=%0d", checks);
end
