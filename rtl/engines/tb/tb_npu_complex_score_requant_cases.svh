// 同一标量 QRQ1 参数下，验证整行/16元素切片的既有Q31舍入与饱和逐位一致。
task automatic check_score_requant_batches;
  integer length,latency,slice_latency,total_slice_latency;
  longint signed value,rounded,expected;
  for(integer word=0;word<16;word++)l1_put32('h9000+word*4,0);
  l1_put32('h9000,32'h31515251);l1_put32('h9004,-3);
  l1_put32('h9008,32'h40000000);l1_put32('h9010,-32768);l1_put32('h9014,32767);
  for(integer sample=0;sample<5;sample++)begin
    length=16<<sample;
    for(integer element=0;element<length;element++)begin
      value=element%11==0 ? 2147483647 : element%13==0 ? -2147483648 : element*21-800;
      l1_put32('h10000+element*4,32'(value));
    end
    setup_fp_task(NPU_COMPLEX_REQUANTIZE,14,'h10000,0,0,'h12000,length,0,0,0,0,0);
    put32('h38,32'h90c2);put32('h50,length*4);put32('h5c,length*2);put64('ha0,'h9000);
    submit_and_measure(NPU_STATUS_SUCCESS,latency);
    assert(done_progress==64'(length))else $fatal(1,"score requant progress");
    total_slice_latency=0;
    for(integer start=0;start<length;start+=16)begin
      setup_fp_task(NPU_COMPLEX_REQUANTIZE,14,64'('h10000+start*4),0,0,64'('h14000+start*2),16,0,0,0,0,0);
      put32('h38,32'h90c2);put32('h50,64);put32('h5c,32);put64('ha0,'h9000);
      submit_and_measure(NPU_STATUS_SUCCESS,slice_latency);
      total_slice_latency+=slice_latency;
    end
    for(integer element=0;element<length;element++)begin
      value=$signed({l1.mem['h10003+element*4],l1.mem['h10002+element*4],l1.mem['h10001+element*4],l1.mem['h10000+element*4]});
      // QRQ1 high-mul 的半整数进位朝正方向；POT shift=0，不是单次RNE。
      rounded=(value+1)>>>1;
      expected=rounded-3;
      if(expected>32767)expected=32767;
      if(expected< -32768)expected= -32768;
      assert({l1.mem['h12001+element*2],l1.mem['h12000+element*2]}==16'(expected) &&
             {l1.mem['h14001+element*2],l1.mem['h14000+element*2]}==16'(expected))
        else $fatal(1,"score requant Q31/saturation mismatch length=%d element=%d",length,element);
    end
    $display("COMPLEX_SCORE_REQUANT_PROFILE length=%0d stall=%0d cycles=%0d sliced_cycles=%0d",length,$test$plusargs("stall"),latency,total_slice_latency);
  end
  $display("COMPLEX_SCORE_REQUANT_ALL_PASS");
endtask
