  task automatic argmax16_setup(input integer count,input integer role);
    setup_fp_task(NPU_COMPLEX_ARGMAX,32'd20,64'h54000,0,0,64'h55000,
        32'(count),0,0,0,0,0);
    put32('h38,32'h210bf);put32('h50,32'(count*2));put32('h5c,32'd4);
    put8('hac,8'(role));
  endtask
  task automatic argmax16_fill(input integer count,input integer winner,input integer value);
    for(int byte_index=0;byte_index<1024;byte_index++) l1.mem['h54000+byte_index]=8'h7f;
    for(int item=0;item<count;item++)
      l1_put16('h54000+(item/16)*64+(item%16)*2,-16'sd30000+16'(item));
    l1_put16('h54000+(winner/16)*64+(winner%16)*2,16'(value));
  endtask
  task automatic check_int16_tiled_argmax;
    integer count,cycles;
    for(int shape=0;shape<9;shape++) begin
      case(shape)
        0:count=1;1:count=3;2:count=4;3:count=15;4:count=16;
        5:count=17;6:count=37;7:count=255;default:count=256;
      endcase
      argmax16_fill(count,count-1,30001);
      argmax16_setup(count,0);
      submit_and_measure(NPU_STATUS_SUCCESS,cycles);
      if(l1_get32('h55000)!==32'(count-1)||done_progress!=1)
        $fatal(1,"INT16 tiled ARGMAX length=%0d result=%0d",count,l1_get32('h55000));
      if(cycles>512) $fatal(1,"INT16 ARGMAX lost streaming throughput cycles=%0d",cycles);
      $display("ARGMAX_INT16_TILED length=%0d cycles=%0d",count,cycles);
    end
    argmax16_fill(37,36,30001);argmax16_setup(37,0);
    put32('h38,32'h21083); // 外部描述符的未使用输入 dtype 均为零。
    submit_and_measure(NPU_STATUS_SUCCESS,cycles);
    if(l1_get32('h55000)!==36||cycles>128)
      $fatal(1,"external-style INT16 ARGMAX missed streaming route");
    argmax16_fill(256,255,30000);argmax16_setup(256,1);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if(done_progress!=0) $fatal(1,"INT16 partial wrote a result");
    argmax16_fill(37,20,30001);l1_put16('h54000+2*64+4*2,16'd30001);
    argmax16_setup(37,2);submit_and_expect(NPU_STATUS_SUCCESS);
    if(l1_get32('h55000)!==32'd276) $fatal(1,"INT16 slice index/tie mismatch");

    argmax16_fill(1,0,30000);argmax16_setup(1,1);submit_and_expect(NPU_STATUS_SUCCESS);
    argmax16_setup(1,2);put32('h38,32'h21095);
    submit_and_expect(NPU_STATUS_BAD_DESC);
    // 错误中止旧片；切回 INT16 后 FINAL 必须从全新序列开始。
    argmax16_fill(1,0,-32768);argmax16_setup(1,2);submit_and_expect(NPU_STATUS_SUCCESS);
    if(l1_get32('h55000)!==0) $fatal(1,"ARGMAX resurrected rejected slice");
    for(int shape=0;shape<6;shape++) begin
      case(shape)
        0:count=1;1:count=8;2:count=16;3:count=17;4:count=37;default:count=256;
      endcase
      for(int byte_index=0;byte_index<1024;byte_index++) l1.mem['h54000+byte_index]=8'h7f;
      for(int item=0;item<count;item++) l1.mem['h54000+(item/16)*64+(item%16)]=8'((item%241)-120);
      l1.mem['h54000+((count-1)/16)*64+((count-1)%16)]=8'd126;
      argmax16_setup(count,0);put32('h38,32'h21095);put32('h50,32'(count));
      submit_and_measure(NPU_STATUS_SUCCESS,cycles);
      if(l1_get32('h55000)!==32'(count-1)||cycles>512) $fatal(1,"INT8 ARGMAX regression");
      $display("ARGMAX_INT8_REGRESSION length=%0d cycles=%0d",count,cycles);
    end
    $display("INTEGER_ARGMAX_INT16_PASS padded_tail signed_values slicing tie format_abort");
  endtask
