// 经正式 Complex 路由验证新宽归约模式；共用 enclosing bench 的 L1/描述符辅助任务。
  task automatic check_fp16_wide_sum;
    integer cycles;
    logic [31:0] expected;
    setup_fp_task(NPU_COMPLEX_FP32_SUM,32'd17,
        64'h40000,64'd0,64'd0,64'h48000,32'd256,
        32'd0,32'd0,32'd0,32'd0,32'd0);
    put32('h38,32'h00001083);put32('h50,32'd512);put32('h54,32'd0);put32('h5c,32'd8);
    for(int lane=0;lane<256;lane++) l1_put16('h40000+lane*2,16'h3c00);
    l1_put16('h40000,16'h7bff);
    l1_put32('h48004,32'hdeadbeef);
    submit_and_measure(NPU_STATUS_SUCCESS,cycles);
    expected=fp32_from_int(64'd65759);
    if(l1_get32('h48000)!==expected||l1_get32('h48004)!==32'hdeadbeef||done_progress!=1)
      $fatal(1,"wide SUM output/strobe/progress result=%h expected=%h",l1_get32('h48000),expected);
    $display("FP16_WIDE_SUM_ENGINE length=256 cycles=%0d",cycles);

    // 精确保留抵消后的 1，屏蔽尾部 NaN，不把 padding 加入归约。
    put32('h44,32'd3);put32('h48,32'd3);put32('h50,32'd16);
    l1_put16('h40000,16'h7bff);l1_put16('h40002,16'h3c00);
    l1_put16('h40004,16'hfbff);l1_put16('h40006,16'h7e00);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if(l1_get32('h48000)!==32'h3f800000) $fatal(1,"wide SUM cancellation/padding");

    put32('h40,32'd3);
    for(int row=0;row<3;row++)
      for(int lane=0;lane<3;lane++)
        l1_put16('h40000+row*16+lane*2,row==0?16'h3c00:row==1?16'h4000:16'h4200);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if(done_progress!=3) $fatal(1,"wide SUM multirow progress");
    for(int row=0;row<3;row++)
      if(l1_get32('h48000+row*8)!==fp32_from_int(64'((row+1)*3))) $fatal(1,"wide SUM multirow row=%0d",row);
    put32('h40,32'd1);

    // 65504 + 2^-24 - 65504：即使 FP32 分片累加也会丢失的小量必须保留。
    put32('h44,32'd1);put32('h48,32'd1);put32('hac,32'd1);
    l1_put16('h40000,16'h7bff);submit_and_expect(NPU_STATUS_SUCCESS);
    l1_put16('h40000,16'h0001);submit_and_expect(NPU_STATUS_SUCCESS);
    l1_put16('h40000,16'hfbff);put32('hac,32'd2);submit_and_expect(NPU_STATUS_SUCCESS);
    if(l1_get32('h48000)!==32'h33800000) $fatal(1,"cross-slice tiny residual was rounded early");
    l1_put32('h48000,32'h3f800000);

    // 15 个 PARTIAL 不发布输出；第 16 个 FINAL 恰好达到 4096 元素上限。
    put32('h44,32'd256);put32('h48,32'd256);put32('h50,32'd512);put32('hac,32'd1);
    for(int lane=0;lane<256;lane++) l1_put16('h40000+lane*2,16'h7bff);
    for(int slice=0;slice<15;slice++) begin
      submit_and_expect(NPU_STATUS_SUCCESS);
      if(done_progress!=0||l1_get32('h48000)!==32'h3f800000) $fatal(1,"PARTIAL wrote destination");
    end
    put32('hac,32'd2);submit_and_expect(NPU_STATUS_SUCCESS);
    expected=fp32_from_int(64'd65504*4096);
    if(l1_get32('h48000)!==expected||done_progress!=1) $fatal(1,"4096-element wide SUM");
    submit_and_expect(NPU_STATUS_BAD_DESC);

    put32('hac,32'd1);
    for(int slice=0;slice<16;slice++) submit_and_expect(NPU_STATUS_SUCCESS);
    put32('h44,32'd1);put32('h48,32'd1);put32('h50,32'd16);put32('hac,32'd2);
    submit_and_expect(NPU_STATUS_BAD_SHAPE);
    if(done_progress!=0) $fatal(1,"overflow slice performed work");
    put32('h44,32'd256);put32('h48,32'd256);put32('h50,32'd512);

    // 跨片切换为旧 FP16 规则必须拒绝，并清除两条路径的旧统计状态。
    put32('hac,32'd1);submit_and_expect(NPU_STATUS_SUCCESS);
    put32('hac,32'd2);put32('h38,32'h000010c3);
    submit_and_expect(NPU_STATUS_BAD_DESC);
    put32('h38,32'h00001083);submit_and_expect(NPU_STATUS_BAD_DESC);
    put32('hac,32'd0);submit_and_expect(NPU_STATUS_SUCCESS);
    // FP16 与 FP32 子流同样共享跨片事务，拒绝后不得恢复任何旧部分和。
    put32('h44,32'd1);put32('h48,32'd1);put32('h50,32'd16);
    put32('hac,32'd1);l1_put16('h40000,16'h3c00);submit_and_expect(NPU_STATUS_SUCCESS);
    put32('h38,32'h00001082);put32('h50,32'd8);put32('hac,32'd2);
    submit_and_expect(NPU_STATUS_BAD_DESC);
    put32('h38,32'h00001083);put32('h50,32'd16);
    submit_and_expect(NPU_STATUS_BAD_DESC);
    put32('hac,32'd0);submit_and_expect(NPU_STATUS_SUCCESS);
    put32('h38,32'h00001082);put32('h50,32'd8);put32('hac,32'd1);
    l1_put32('h40000,32'h3f800000);submit_and_expect(NPU_STATUS_SUCCESS);
    put32('h38,32'h00001083);put32('h50,32'd16);put32('hac,32'd2);
    submit_and_expect(NPU_STATUS_BAD_DESC);
    put32('h38,32'h00001082);put32('h50,32'd8);
    submit_and_expect(NPU_STATUS_BAD_DESC);
    put32('hac,32'd0);submit_and_expect(NPU_STATUS_SUCCESS);
    if(l1_get32('h48000)!==32'h3f800000) $fatal(1,"FP32 SUM recovery after cross-format rejection");
    $display("FP16_WIDE_SUM_ROUTER_SLICE_RECOVERY_PASS");
  endtask
