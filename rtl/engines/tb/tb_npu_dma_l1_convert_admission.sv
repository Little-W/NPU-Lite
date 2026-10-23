// 独立整数范围参考：完整跨度必须落在[0,2MiB)，end==2MiB合法。
module tb_npu_dma_l1_convert_admission;
  import npu_engine_pkg::*;
  logic [7:0] op,rank,src_space,dst_space,mode;
  logic [1:0] src_dtype,dst_dtype;
  logic [31:0] count;
  logic [48:0] src_addr,dst_addr;
  logic [63:0] src_base,dst_base,src_region,dst_region;
  logic candidate,eligible;
  integer checks=0;
  npu_dma_l1_convert_admission dut(
    .opcode_i(op),.rank_i(rank),.src_space_i(src_space),.dst_space_i(dst_space),.convert_mode_i(mode),
    .src_dtype_i(src_dtype),.dst_dtype_i(dst_dtype),.elements_i(count),.src_addr_i(src_addr),.dst_addr_i(dst_addr),
    .src_base_i(src_base),.dst_base_i(dst_base),.src_region_i(src_region),.dst_region_i(dst_region),
    .candidate_o(candidate),.eligible_o(eligible));
  task automatic check_bounds(input bit widen,input longint unsigned a,b,input integer n);
    longint unsigned source_bytes,dest_bytes;
    bit expected;
    src_dtype=widen ? NPU_DTYPE_INT16 : NPU_DTYPE_INT32;
    dst_dtype=widen ? NPU_DTYPE_INT32 : NPU_DTYPE_INT16;mode=widen ? 1 : 2;
    count=32'(n);src_addr=49'(a);dst_addr=49'(b);src_base=a;dst_base=b;
    source_bytes=64'(n)*(widen ? 2 : 4);dest_bytes=64'(n)*(widen ? 4 : 2);
    src_region=source_bytes;dst_region=dest_bytes;
    expected=n>0 && n%4==0 && a%8==0 && b%8==0 &&
        a<2097152 && b<2097152 && source_bytes<2097152 && dest_bytes<2097152 &&
        a+source_bytes<=2097152 && b+dest_bytes<=2097152;
    #1;assert(eligible==expected)else $fatal(1,"admission span mismatch widen=%0d a=%h b=%h n=%0d",widen,a,b,n);checks++;
  endtask
  initial begin
    op=NPU_DMA_COPY_1D;rank=1;src_space=0;dst_space=0;
    for(integer direction=0;direction<2;direction++)begin
      for(integer n=0;n<20;n++)
        for(integer tail=0;tail<48;tail++)begin
          check_bounds(1'(direction),2097152-64'(tail),65536,n);
          check_bounds(1'(direction),65536,2097152-64'(tail),n);
        end
      check_bounds(1'(direction),65536,131072,256);
      src_region--;#1;assert(!eligible)else $fatal(1,"short source region accepted");checks++;
      check_bounds(1'(direction),65536,131072,256);
      dst_region--;#1;assert(!eligible)else $fatal(1,"short dest region accepted");checks++;
      check_bounds(1'(direction),65536,131072,256);
      src_addr+=8;#1;assert(!candidate && !eligible)else $fatal(1,"partial cursor accepted");checks++;
      check_bounds(1'(direction),65536,131072,256);
      src_space=1;#1;assert(!eligible)else $fatal(1,"external source accepted");src_space=0;checks++;
    end
    $display("DMA_CONVERT_ADMISSION_ALL_PASS checks=%0d",checks);$finish;
  end
endmodule
