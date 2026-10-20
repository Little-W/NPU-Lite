  function automatic logic [15:0] rope_numeric_get16(input integer address);
    return {l1.mem[address+1],l1.mem[address]};
  endfunction
  task automatic check_rope_numeric_events;
    integer length_value;
    for(int shape=0;shape<3;shape++) begin
      length_value=shape==0?4:shape==1?8:128;
      @(negedge clk);numeric_clear=7;
      @(negedge clk);numeric_clear=0;
      command_id=12'h6a0+12'(shape);
      setup_fp_task(NPU_COMPLEX_ROPE,32'd15,64'h50000,64'h51000,0,64'h52000,
          32'(length_value),0,0,0,0,0);
      put32('h38,32'h10cf);put32('h50,32'(length_value*2));
      put32('h54,32'(length_value*2));put32('h5c,32'(length_value*2));
      for(int lane=0;lane<length_value/2;lane++) begin
        l1_put16('h50000+lane*2,16'h7fff);
        l1_put16('h50000+length_value+lane*2,16'h8000);
        l1_put16('h51000+lane*2,16'd23170);
        l1_put16('h51000+length_value+lane*2,16'd23170);
      end
      done_ready=0;
      fork
        submit_and_expect(NPU_STATUS_SUCCESS);
        begin
          wait(task_valid&&task_ready);
          @(negedge clk);command_id=12'hfff;
        end
      join
      if(numeric_status!=1||numeric_count[0]!=32'(length_value/2)||
          numeric_first[0]!=(16'h46a0+16'(shape)))
        $fatal(1,"RoPE diagnostic mismatch length=%0d count=%0d first=%h",
               length_value,numeric_count[0],numeric_first[0]);
      for(int lane=0;lane<length_value/2;lane++) begin
        if(rope_numeric_get16('h52000+lane*2)!==16'h7fff||
            rope_numeric_get16('h52000+length_value+lane*2)!==16'hffff)
          $fatal(1,"RoPE clipped output mismatch");
      end
      repeat(5) begin
        @(negedge clk);
        if(!done_valid||numeric_count[0]!=32'(length_value/2))
          $fatal(1,"RoPE counted held completion twice");
      end
      done_ready=1;repeat(2) @(negedge clk);
      numeric_clear=7;@(negedge clk);numeric_clear=0;
      for(int lane=0;lane<length_value/2;lane++) begin
        l1_put16('h50000+lane*2,16'd23169);
        l1_put16('h50000+length_value+lane*2,-16'sd23169);
      end
      submit_and_expect(NPU_STATUS_SUCCESS);
      if(numeric_status!=0||numeric_count!='0) $fatal(1,"RoPE headroom still saturated");
    end
    // 与导出器生成的 Q31 比例一致，先缩放码值并同步扩大物理 scale。
    // 不能简单 clip 到 23169；这里的量化记录仍允许完整 INT16 输出范围。
    for(int word_index=0;word_index<16;word_index++) l1_put32('h53000+word_index*4,0);
    l1_put32('h53000,32'h31515251);
    l1_put32('h53008,32'd23169<<16);
    l1_put32('h53010,-32'sd32768);l1_put32('h53014,32'd32767);
    for(int lane=0;lane<64;lane++) begin
      l1_put16('h50000+lane*2,16'h7fff);
      l1_put16('h50080+lane*2,16'h8000);
      l1_put16('h51000+lane*2,16'd23170);
      l1_put16('h51080+lane*2,16'd23170);
    end
    setup_fp_task(NPU_COMPLEX_REQUANTIZE,32'd14,64'h50000,0,0,64'h50000,
        32'd128,0,0,0,0,0);
    put32('h38,32'h90c3);put32('h50,32'd256);put32('h5c,32'd256);
    put64('ha0,64'h53000);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if(rope_numeric_get16('h50000)!==16'd23168||
        rope_numeric_get16('h50080)!==-16'sd23169)
      $fatal(1,"RoPE pre-requant encoded multiplier mismatch");
    setup_fp_task(NPU_COMPLEX_ROPE,32'd15,64'h50000,64'h51000,0,64'h52000,
        32'd128,0,0,0,0,0);
    put32('h38,32'h10cf);put32('h50,32'd256);
    put32('h54,32'd256);put32('h5c,32'd256);
    submit_and_expect(NPU_STATUS_SUCCESS);
    for(int lane=0;lane<64;lane++)
      if(rope_numeric_get16('h52000+lane*2)!==16'd32765||
          rope_numeric_get16('h52080+lane*2)!==16'hffff)
        $fatal(1,"RoPE protected rotation mismatch");
    if(numeric_status!=0||numeric_count!='0) $fatal(1,"protected rotation saturated");
    $display("ROPE_PRE_REQUANT_HEADROOM_PASS codes=23168,-23169 outputs=32765,-1");
    command_id=12'h401;
    $display("ROPE_NUMERIC_ENGINE_PASS scalar_and_stream sticky_count command_latch held_done");
  endtask
