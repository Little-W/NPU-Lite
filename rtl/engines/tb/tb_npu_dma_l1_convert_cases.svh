// 独立有符号整数参考与原scalar DMA对照；不使用DUT的转换函数生成期望值。
  task automatic l1_convert_case(input bit widen,input integer elements,offset,credits,code_seed=0);
    integer sample,reference_value;
    integer src_bytes,dst_bytes,src_addr,dst_addr;
    longint unsigned started,digest;
    begin
      src_addr='h4000+offset;dst_addr='h6000+offset;
      src_bytes=elements*(widen ? 2 : 4);dst_bytes=elements*(widen ? 4 : 2);
      for(integer i=0;i<dst_bytes+8;i++)l1.mem[dst_addr+i]=8'ha5;
      for(integer i=0;i<elements;i++)begin
        if(widen)sample=$signed(16'((i*131+elements*997+code_seed)^16'h8000));
        else case(i%9)
          0:sample=32'sh80000000;1:sample=-65536;2:sample=-32769;
          3:sample=-32768;4:sample=-1;5:sample=0;
          6:sample=32767;7:sample=32768;8:sample=32'sh7fffffff;
        endcase
        for(integer b=0;b<(widen ? 2 : 4);b++)l1.mem[src_addr+i*(widen ? 2 : 4)+b]=8'(sample>>(8*b));
      end
      desc='0;opcode=NPU_DMA_COPY_1D;
      put8('h00,1);put8('h01,1);put16('h02,256);
      put64('h08,64'(src_addr));put64('h20,64'(dst_addr));
      put32('h38,widen ? {24'd0,NPU_DTYPE_INT32,4'd0,NPU_DTYPE_INT16} : {24'd0,NPU_DTYPE_INT16,4'd0,NPU_DTYPE_INT32});
      put8('h40,1);put8('h43,widen ? 1 : 2);put8('h45,8'(credits));
      put32('h48,32'(elements));put64('h98,64'(src_bytes));put64('ha0,64'(dst_bytes));
      clear_l1_read_trace();started=cycle_count;submit_and_expect(NPU_STATUS_SUCCESS);
      assert(done_progress==64'(dst_bytes))else $fatal(1,"L1 conversion byte progress mismatch");
      if(elements%4==0 && offset==0)
        assert(dut.u_controller.l1_convert_selected_q==ENABLE_CONVERT)
          else $fatal(1,"aligned L1 conversion did not use expected route");
      else assert(!dut.u_controller.l1_convert_selected_q)else $fatal(1,"unsafe L1 conversion admission");
      digest=64'hcbf29ce484222325;
      for(integer i=0;i<elements;i++)begin
        if(widen)reference_value=$signed(16'((i*131+elements*997+code_seed)^16'h8000));
        else case(i%9)
          0,1,2,3:reference_value=-32768;4:reference_value=-1;5:reference_value=0;
          6,7,8:reference_value=32767;
        endcase
        for(integer b=0;b<(widen ? 4 : 2);b++)begin
          assert(l1.mem[dst_addr+i*(widen ? 4 : 2)+b]==8'(reference_value>>(8*b)))
            else $fatal(1,"L1 conversion value mismatch widen=%0d n=%0d offset=%0d i=%0d",widen,elements,offset,i);
          digest=(digest^64'(l1.mem[dst_addr+i*(widen ? 4 : 2)+b]))*64'h100000001b3;
        end
      end
      for(integer b=0;b<8;b++)assert(l1.mem[dst_addr+dst_bytes+b]==8'ha5)
        else $fatal(1,"L1 conversion wrote beyond tensor tail");
      $display("DMA_CONVERT_PROFILE widen=%0d elements=%0d offset=%0d credits=%0d seed=%0d cycles=%0d reads=%0d progress=%0d digest=%h",
        widen,elements,offset,credits,code_seed,cycle_count-started,l1_read_trace_count,done_progress,digest);
    end
  endtask
  task automatic test_l1_conversion_cases;
    begin
      for(integer direction=0;direction<2;direction++)begin
        for(integer credit=1;credit<=4;credit=credit*2)begin
          l1_convert_case(1'(direction),4,0,credit);
          l1_convert_case(1'(direction),128,0,credit);
          l1_convert_case(1'(direction),256,0,credit);
        end
        l1_convert_case(1'(direction),1,0,4);
        l1_convert_case(1'(direction),3,0,4);
        l1_convert_case(1'(direction),255,0,4);
        l1_convert_case(1'(direction),128,4,4);
      end
      // 合法L1地址在本TB内存模型之外；首个错误必须正确归属且可无复位恢复。
      for(integer direction=0;direction<2;direction++)begin
        desc='0;opcode=NPU_DMA_COPY_1D;
        put8('h00,1);put8('h01,1);put16('h02,256);
        put64('h08,64'h9000);put64('h20,64'h6000);
        put32('h38,direction ? {24'd0,NPU_DTYPE_INT32,4'd0,NPU_DTYPE_INT16} : {24'd0,NPU_DTYPE_INT16,4'd0,NPU_DTYPE_INT32});
        put8('h40,1);put8('h43,direction ? 1 : 2);put8('h45,4);
        put32('h48,16);put64('h98,direction ? 32 : 64);put64('ha0,direction ? 64 : 32);
        submit_and_expect_fault(NPU_STATUS_ADDR_FAULT,48'h9000);
        assert(!l1_rsp_valid && !l1_copy_write_rsp_valid)
          else $fatal(1,"L1 conversion fault left a response undrained");
        l1_convert_case(1'(direction),128,0,4);
        // 写响应错误时，已接受读取和已呈现的写请求仍必须排空。
        desc='0;opcode=NPU_DMA_COPY_1D;
        put8('h00,1);put8('h01,1);put16('h02,256);
        put64('h08,64'h4000);put64('h20,64'h9000);
        put32('h38,direction ? {24'd0,NPU_DTYPE_INT32,4'd0,NPU_DTYPE_INT16} :
            {24'd0,NPU_DTYPE_INT16,4'd0,NPU_DTYPE_INT32});
        put8('h40,1);put8('h43,direction ? 1 : 2);put8('h45,4);
        put32('h48,16);put64('h98,direction ? 32 : 64);put64('ha0,direction ? 64 : 32);
        submit_and_expect_fault(NPU_STATUS_ADDR_FAULT,48'h9000);
        assert(!l1_rsp_valid && !l1_copy_write_rsp_valid)
          else $fatal(1,"L1 conversion write error did not drain");
        l1_convert_case(1'(direction),128,0,4);
      end
      // 131与65536互素；连续256个256元素块穷尽所有INT16码。
      for(integer block=0;block<256;block++)
        l1_convert_case(1'b1,256,0,4,block*256*131);
      $display("DMA_L1_ALL_I16_CODES_PASS values=65536");
      $display("DMA_L1_CONVERSION_REFERENCE_RECOVERY_PASS");
    end
  endtask
