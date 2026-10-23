// 2 MiB 地址回归：经正式路由访问上半区及跨 1 MiB 的后续行。
// 下半区别名填入哨兵，既检查高地址结果，也检查没有误写低地址。
task automatic check_complex_l1_upper_half;
  integer source, second, destination, stride, bytes, cycles;
  logic [31:0] expected;
  for (int mode = 0; mode < 4; mode++) begin
    source = 'h110000;
    second = 'h140000;
    destination = 'h180000;
    bytes = mode == 0 ? 4 : 2;
    stride = mode == 0 ? 72 : 48;
    for (int row = 0; row < 3; row++) begin
      for (int lane = 0; lane < 17; lane++) begin
        if (bytes == 4) begin
          l1_put32(source+row*stride+lane*bytes, 32'h3f800000);
          l1_put32(second+row*stride+lane*bytes, 32'h40000000);
          l1_put32(destination+row*stride+lane*bytes, 32'h40400000);
        end else begin
          l1_put16(source+row*stride+lane*bytes, 16'h3c00);
          l1_put16(second+row*stride+lane*bytes, 16'h4000);
          l1_put16(destination+row*stride+lane*bytes, 16'h4200);
        end
      end
      for (int offset = 0; offset < 80; offset += 4) begin
        l1_put32(source-'h100000+row*stride+offset, 32'h7fc17fc1);
        l1_put32(second-'h100000+row*stride+offset, 32'h7fc17fc1);
        l1_put32(destination-'h100000+row*stride+offset, 32'hdeadbeef);
      end
      // SUM 输出每行仅写一个标量；后一字必须完整保留。
      if (mode >= 2) begin
        l1_put32(destination+row*8, 32'hdeadbeef);
        l1_put32(destination+row*8+4, 32'hdeadbeef);
      end
    end
    setup_fp_task(mode < 2 ? NPU_COMPLEX_MIXED_FMA : NPU_COMPLEX_FP32_SUM,
        mode < 2 ? 32'd21 : 32'd17,
        64'(source), mode < 2 ? 64'(second) : 64'd0, 64'd0,
        64'(destination), 32'd17, 0, 0, 0, 0, 0);
    put32('h40, 32'd3);
    put32('h38, mode == 0 ? 32'h108a : mode == 3 ? 32'h1083 : 32'h10cf);
    if (mode == 2) put32('h38, 32'h10c3);
    put32('h50, 32'(stride));
    put32('h54, mode < 2 ? 32'(stride) : 32'd0);
    put32('h5c, mode < 2 ? 32'(stride) : 32'd8);
    submit_and_measure(NPU_STATUS_SUCCESS, cycles);
    if (done_progress != (mode < 2 ? 51 : 3))
      $fatal(1, "upper L1 progress mode=%0d actual=%0d", mode, done_progress);
    for (int row = 0; row < 3; row++) begin
      for (int lane = 0; lane < (mode < 2 ? 17 : 1); lane++) begin
        expected = mode == 0 ? 32'h40a00000 : mode == 1 ? 32'h4500 :
                   mode == 2 ? 32'h4c40 : 32'h41880000;
        if ((mode == 0 || mode == 3 ?
              l1_get32(destination+row*(mode < 2 ? stride : 8)+lane*bytes) :
              (l1_get32(destination+row*(mode < 2 ? stride : 8)+lane*bytes)&32'hffff)) !== expected)
          $fatal(1, "upper L1 result mode=%0d row=%0d lane=%0d", mode, row, lane);
      end
      if (l1_get32(destination-'h100000+row*stride) !== 32'hdeadbeef)
        $fatal(1, "upper L1 modified lower alias mode=%0d row=%0d", mode, row);
      if (mode >= 2 && l1_get32(destination+row*8+4) !== 32'hdeadbeef)
        $fatal(1, "upper L1 SUM overwrote row padding mode=%0d row=%0d", mode, row);
    end
    $display("COMPLEX_L1_UPPER_HALF_PASS mode=%0d cycles=%0d", mode, cycles);
  end
  // 多行地址递增跨越 1 MiB，不能在第二行回绕。
  source = 'hffff0; destination = 'h1ffff0;
  for (int row = 0; row < 2; row++) begin
    l1_put16(source+row*16, 16'h3c00);
    l1_put16(source+row*16+2, 16'h4000);
    l1_put16(source+row*16+4, 16'h4200);
    l1_put32('h1e0000+row*8, 32'hdeadbeef);
  end
  setup_fp_task(NPU_COMPLEX_FP32_SUM, 32'd17, 64'(source), 0, 0,
      64'h1e0000, 3, 0, 0, 0, 0, 0);
  put32('h38, 32'h1083); put32('h40, 2);
  put32('h50, 16); put32('h54, 0); put32('h5c, 8);
  submit_and_expect(NPU_STATUS_SUCCESS);
  for (int row = 0; row < 2; row++)
    if (l1_get32('h1e0000+row*8) !== 32'h40c00000)
      $fatal(1, "SUM row crossing 1 MiB failed row=%0d", row);
  $display("COMPLEX_L1_CROSS_1M_PASS");
endtask
