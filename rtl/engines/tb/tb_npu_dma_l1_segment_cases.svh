// 由真实16-bank L1测试框架引用，检查所有有效字节以及段间空洞。
task automatic segment_copy_case(input bit split,input integer segments,bytes,stride,source_phase,destination_phase,
                                input logic [1:0] dtype=NPU_DTYPE_INT8);
  integer source,destination,source_span,destination_span,start,physical,relative,row,col,expected_byte;
  logic [63:0] data,readback;
  source='h10000+source_phase;destination='h30000+destination_phase;
  source_span=split ? segments*bytes : (segments-1)*stride+bytes;
  destination_span=split ? (segments-1)*stride+bytes : segments*bytes;
  for(integer a=(source&~7);a<((source+source_span+7)&~7);a+=8)begin
    for(integer k=0;k<8;k++)data[k*8+:8]=8'((a+k)*13+segments*7+bytes);
    bfm(1,a,data,readback);
  end
  for(integer a=(destination&~7);a<((destination+destination_span+7)&~7);a+=8)
    bfm(1,a,64'ha5a5a5a5a5a5a5a5,readback);
  dma_opcode=split ? NPU_DMA_SPLIT : NPU_DMA_PACK;
  desc=0;desc[7:0]=1;desc[15:8]=1;desc[31:16]=256;
  desc[64+:64]=64'(source);desc[256+:64]=64'(destination);
  desc['h38*8+:32]={24'd0,dtype,dtype,dtype,dtype}; // 段长始终为字节，不随dtype再次放大。
  desc['h40*8+:8]=1;desc['h44*8+:8]=7;desc['h45*8+:8]=1;
  desc['h48*8+:32]=32'(segments);desc['h98*8+:64]=64'(source_span);
  desc['ha0*8+:64]=64'(destination_span);desc['ha8*8+:16]=16'(segments);
  desc['haa*8+:16]=16'(bytes);desc['hac*8+:32]=32'(stride);
  while(!task_ready)@(negedge clk);
  @(negedge clk);start=cycles;task_valid=1;measuring=1;
  @(negedge clk);task_valid=0;
  do @(posedge clk);while(!done_valid);
  assert(status==NPU_STATUS_SUCCESS && progress==64'(segments*bytes))
    else $fatal(1,"segment copy failed status=%0d progress=%0d",status,progress);
  measuring=0;
  $display("DMA_SEGMENT_PROFILE split=%0d dtype=%0d memory_stall=%0d segments=%0d bytes=%0d stride=%0d src_phase=%0d dst_phase=%0d cycles=%0d reads=%0d writes=%0d duplex=%0d",
    split,dtype,MEMORY_STALL,segments,bytes,stride,source_phase,destination_phase,cycles-start,reads,writes,duplex);
  for(integer a=(destination&~7);a<((destination+destination_span+7)&~7);a+=8)begin
    bfm(0,a,0,readback);
    for(integer k=0;k<8;k++)begin
      physical=a+k;relative=physical-destination;expected_byte='ha5;
      if(relative>=0 && relative<destination_span)begin
        row=split ? relative/stride : relative/bytes;
        col=split ? relative%stride : relative%bytes;
        if(row<segments && col<bytes)begin
          physical=source+row*(split ? bytes : stride)+col;
          expected_byte=(physical*13+segments*7+bytes)&255;
        end
      end
      assert(readback[k*8+:8]==8'(expected_byte))
        else $fatal(1,"segment data/gap mismatch split=%0d addr=%h",split,a+k);
    end
  end
endtask

task automatic check_segment_copies;
  segment_copy_case(0,8,8,128,0,0,NPU_DTYPE_INT32); // 成对列C提取一个Q头。
  segment_copy_case(0,64,128,512,0,0);
  segment_copy_case(0,32,128,512,0,8);
  segment_copy_case(0,32,32,64,8,0);
  segment_copy_case(1,64,128,512,0,0);
  segment_copy_case(0,64,128,512,0,0,NPU_DTYPE_INT16);
  segment_copy_case(0,32,128,512,0,0,NPU_DTYPE_INT16);
  segment_copy_case(1,4,32,64,0,0,NPU_DTYPE_INT32);
  segment_copy_case(1,64,8,16,0,0);
  segment_copy_case(1,64,8,8,0,8);
  segment_copy_case(0,4,16,32,0,0);
  segment_copy_case(1,4,16,32,0,0);
  // 不满足8-byte beat条件的任务必须继续按原byte通路计算，不能被新入口截断。
  segment_copy_case(1,64,2,8,0,0);
  segment_copy_case(0,4,16,32,2,0);
  segment_copy_case(1,4,16,32,0,2);
  segment_copy_case(0,1,8,8,'h1efff8,0);
  segment_copy_case(1,1,8,8,0,'h1cfff8);
  segment_copy_case(0,256,8,16,0,0);
  segment_copy_case(0,300,8,16,0,0); // 超出新流水准入段数，验证兼容回退。
  // 声明跨度越界时先拒绝，之后同一引擎仍能处理正常任务。
  desc[64+:64]=64'h1ffff8;desc['h98*8+:64]=64'd112;
  while(!task_ready)@(negedge clk);
  @(negedge clk);task_valid=1;
  @(negedge clk);task_valid=0;
  do @(posedge clk);while(!done_valid);
  assert(status==NPU_STATUS_ADDR_FAULT)else $fatal(1,"segment bounds were not rejected");
  segment_copy_case(0,4,16,32,0,0);
  $display("DMA_SEGMENT_BANKED_ALL_PASS");
endtask
