// 独立按数学索引验证转置，逐字节覆盖全部目标及行间空洞，不复用RTL游标算法。
task automatic transpose_case(input integer rows,columns,source_stride,destination_stride,
                              source_phase=0,destination_phase=0,inject_read=-1,inject_write=-1,
                              inner_stride=2);
  integer source,destination,source_span,destination_span,start,relative,row,col,physical,expected_byte;
  logic [63:0] data,readback;
  source='h10000+source_phase;destination='h50000+destination_phase;
  source_span=(rows-1)*source_stride+columns*2;
  destination_span=(columns-1)*destination_stride+rows*2;
  for(integer a=(source&~7);a<((source+source_span+7)&~7);a+=8)begin
    for(integer k=0;k<8;k++)data[k*8+:8]=8'((a+k)*13+rows*7+columns);
    bfm(1,a,data,readback);
  end
  for(integer a=(destination&~7);a<((destination+destination_span+7)&~7);a+=8)
    bfm(1,a,64'ha5a5a5a5a5a5a5a5,readback);
  dma_opcode=NPU_DMA_TRANSPOSE_2D;
  desc=0;desc[7:0]=1;desc[15:8]=1;desc[31:16]=256;
  desc[64+:64]=64'(source);desc[256+:64]=64'(destination);
  desc['h38*8+:32]=32'hff;desc['h40*8+:8]=2;desc['h44*8+:8]=7;desc['h45*8+:8]=1;
  desc['h48*8+:32]=32'(rows);desc['h4c*8+:32]=32'(columns);
  desc['h60*8+:32]=32'(source_stride);desc['h64*8+:32]=32'(inner_stride);
  desc['h78*8+:32]=32'(destination_stride);desc['h7c*8+:32]=32'(inner_stride);
  desc['h98*8+:64]=64'(source_span);desc['ha0*8+:64]=64'(destination_span);
  while(!task_ready)@(negedge clk);
  @(negedge clk);start=cycles;task_valid=1;measuring=1;
  fault_read_index=inject_read;fault_write_index=inject_write;
  @(negedge clk);task_valid=0;
  do @(posedge clk);while(!done_valid);
  measuring=0;
  if(inject_read>=0 || inject_write>=0)begin
    integer beat,tile,tile_row,tile_column;
    beat=inject_read>=0 ? inject_read : inject_write;tile=beat/4;
    tile_row=tile/(columns/4);tile_column=tile%(columns/4);
    physical=inject_read>=0 ? source+(tile_row*4+beat%4)*source_stride+tile_column*8 :
      destination+(tile_column*4+beat%4)*destination_stride+tile_row*8;
    assert(status==memory_status_to_task(3'd2) && fault==48'(physical))
      else $fatal(1,"transpose fault mismatch status=%d fault=%h expected=%h",status,fault,physical);
    $display("DMA_TRANSPOSE_FAULT_PASS read=%0d write=%0d fault=%h",inject_read,inject_write,fault);
  end else begin
    assert(status==NPU_STATUS_SUCCESS && progress==64'(rows*columns*2))
      else $fatal(1,"transpose failed status=%0d progress=%0d",status,progress);
    $display("DMA_TRANSPOSE_PROFILE dtype=3 memory_stall=%0d rows=%0d columns=%0d src_stride=%0d dst_stride=%0d src_phase=%0d dst_phase=%0d inner_stride=%0d cycles=%0d reads=%0d writes=%0d duplex=%0d",
      MEMORY_STALL,rows,columns,source_stride,destination_stride,source_phase,destination_phase,inner_stride,cycles-start,reads,writes,duplex);
    for(integer a=(destination&~7);a<((destination+destination_span+7)&~7);a+=8)begin
      bfm(0,a,0,readback);
      for(integer k=0;k<8;k++)begin
        relative=a+k-destination;expected_byte='ha5;
        if(relative>=0 && relative<destination_span)begin
          col=relative/destination_stride;row=(relative%destination_stride)/2;
          if(col<columns && row<rows)begin
            physical=source+row*source_stride+col*2+(relative&1);
            expected_byte=(physical*13+rows*7+columns)&255;
          end
        end
        assert(readback[k*8+:8]==8'(expected_byte))
          else $fatal(1,"transpose data/gap mismatch rows=%d cols=%d addr=%h got=%h expected=%h",rows,columns,a+k,readback[k*8+:8],expected_byte);
      end
    end
  end
  fault_read_index=-1;fault_write_index=-1;
endtask

task automatic check_transposes;
  transpose_case(8,64,128,16); // GQA 按8行填充后的原生 Direct A 面板。
  transpose_case(16,64,512,32,0,0,-1,-1,0); // 导出器省略inner stride时仍是标准INT16连续内维。
  transpose_case(4,4,8,8);
  transpose_case(8,8,16,16);
  transpose_case(16,32,64,32);
  transpose_case(32,16,32,64,8,0);
  transpose_case(64,128,512,256,0,8);
  transpose_case(12,20,64,32);
  transpose_case(4,4,8,8,'h1effe0,0); // 源跨度恰好到2MiB末尾。
  transpose_case(4,4,8,8,0,'h1affe0);
  transpose_case(3,7,16,8); // 小尾块必须回退，不能丢弃元素。
  transpose_case(4,4,8,8,2,0);
  transpose_case(4,4,8,8,0,2);
  if(!$test$plusargs("no_fault"))begin
    transpose_case(16,64,512,32,0,0,0,-1);
    transpose_case(16,64,512,32,0,0,7,-1);
    transpose_case(16,64,512,32,0,0,255,-1);
    transpose_case(16,64,512,32,0,0,-1,0);
    transpose_case(16,64,512,32,0,0,-1,7);
    transpose_case(16,64,512,32,0,0,-1,255);
  end
  // 上一任务有未退休请求时不能接收新任务；逐次任务复用验证出错后的排空。
  transpose_case(16,64,512,32);
  desc[64+:64]=64'h1ffff8;
  while(!task_ready)@(negedge clk);
  @(negedge clk);task_valid=1;
  @(negedge clk);task_valid=0;
  do @(posedge clk);while(!done_valid);
  assert(status==NPU_STATUS_ADDR_FAULT)else $fatal(1,"transpose bounds were not rejected");
  transpose_case(4,4,8,8);
  $display("DMA_TRANSPOSE_BANKED_ALL_PASS");
endtask
