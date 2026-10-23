// 公共 F2I 指令边界：极小指数不能截断回绕，FP16 次正规数可形成小定点整数。
task automatic check_f2i_numeric_edges;
  logic [31:0] inputs[16],expected[16];
  integer cycles,bytes;
  for(integer mode=0;mode<3;mode++)begin
    for(integer i=0;i<16;i++)begin inputs[i]=0;expected[i]=0;end
    if(mode==0)begin
      inputs[0]=32'h007fffff; inputs[1]=32'h00800000;
      inputs[2]=32'h807fffff; inputs[3]=32'h1f800000;
      inputs[4]=32'h9f800000; inputs[5]=32'h1fffffff;
      inputs[6]=32'h40200000; expected[6]=2;
      inputs[7]=32'h40600000; expected[7]=4;
      inputs[8]=32'hc0200000; expected[8]=-32'd2;
      inputs[9]=32'hc0600000; expected[9]=-32'd4;
      inputs[10]=32'h7f800000; expected[10]=32'h7fffffff;
      inputs[11]=32'hff800000; expected[11]=32'h80000000;
      inputs[12]=32'h7fc00001;
      inputs[13]=32'h4f000000; expected[13]=32'h7fffffff;
      inputs[14]=32'hcf000000; expected[14]=32'h80000000;
    end else if(mode==1)begin
      inputs[0]=32'h30000000;expected[0]=1;
      inputs[1]=32'hb0000000;expected[1]=-32'd1;
      inputs[2]=32'h3f000000;expected[2]=32'h40000000;
      inputs[3]=32'hbf000000;expected[3]=32'hc0000000;
      inputs[4]=32'h3f800000;expected[4]=32'h7fffffff;
      inputs[5]=32'hbf800000;expected[5]=32'h80000000;
      inputs[6]=32'h007fffff;inputs[7]=32'h807fffff;
      inputs[8]=32'h30400000;expected[8]=2;
      inputs[9]=32'h30a00000;expected[9]=2;
    end else begin
      inputs[0]=1;expected[0]=128;
      inputs[1]='h8001;expected[1]='hff80;
      inputs[2]=2;expected[2]=256;
      inputs[3]='h0100;expected[3]='h7fff;
      inputs[4]='h8100;expected[4]='h8000;
      inputs[5]='h03ff;expected[5]='h7fff;
      inputs[6]='h7c00;expected[6]='h7fff;
      inputs[7]='hfc00;expected[7]='h8000;
      inputs[8]='h7e01;inputs[9]='h8000;
    end
    bytes=mode==2?2:4;
    for(integer i=0;i<16;i++)begin
      if(bytes==2)l1_put16('h110000+i*2,inputs[i][15:0]);
      else l1_put32('h110000+i*4,inputs[i]);
      l1_put32('h180000+i*4,32'hdeadbeef);
    end
    setup_fp_task(NPU_COMPLEX_F2I,32'd22,'h110000,0,0,'h180000,16,0,0,0,0,0);
    put32('h38,mode==2?32'h10c3:32'h1082);
    put32('h50,32'(16*bytes));put32('h54,0);put32('h5c,32'(16*bytes));
    put32('hac,mode==0?32'h20:32'h3f);
    submit_and_measure(NPU_STATUS_SUCCESS,cycles);
    if(done_progress!=16)$fatal(1,"F2I edge progress mismatch");
    for(integer i=0;i<16;i++)begin
      if((l1_get32('h180000+i*bytes)&(bytes==2?32'hffff:32'hffffffff))!==expected[i])
        $fatal(1,"F2I edge mode=%0d lane=%0d actual=%08x expected=%08x cycles=%0d",
          mode,i,l1_get32('h180000+i*bytes),expected[i],cycles);
    end
    if(cycles>200)$fatal(1,"F2I unexpectedly used a serial fallback");
    $display("COMPLEX_F2I_NUMERIC_EDGES_PASS mode=%0d cycles=%0d",mode,cycles);
  end
endtask
