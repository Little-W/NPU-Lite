// 旧块式参考与行级流水逐字节比对，覆盖参数极值、长度、同址与故障排空。
module tb_npu_complex_quant_row_stream;
  import npu_engine_pkg::*;
  logic clk=0,reset_n=0,task_valid=0,done_ready=0,stall=0,desc_valid=1;
  always #5 clk=~clk;
  logic [7:0] opcode;
  logic [1:0] src0_dtype,src1_dtype,dst_dtype;
  logic [8:0] length;
  logic [20:0] dst_base;
  wire [1:0] task_ready,done_valid,req_valid,req_ready,req_write,rsp_valid,rsp_ready,intent;
  wire [7:0] status[0:1];wire [47:0] fault[0:1];wire [63:0] progress[0:1];
  wire [20:0] req_addr[0:1],intent_addr[0:1];wire [63:0] req_data[0:1],rsp_data[0:1];
  wire [7:0] req_strobe[0:1];wire [2:0] rsp_status[0:1];
  logic inject=0;logic [20:0] fault_addr;
`define P(I) .clk_i(clk),.reset_n,.task_valid_i(task_valid),.task_ready_o(task_ready[I]), \
 .desc_valid_i(desc_valid),.opcode_i(opcode),.src0_dtype_i(src0_dtype),.src1_dtype_i(src1_dtype),.dst_dtype_i(dst_dtype), \
 .src0_base_i(21'h1000),.src1_base_i(21'h2000),.dst_base_i(dst_base),.qparams_base_i(21'h000),.length_i(length), \
 .done_valid_o(done_valid[I]),.done_ready_i(done_ready),.done_status_o(status[I]),.done_fault_addr_o(fault[I]),.done_progress_o(progress[I]), \
 .write_intent_o(intent[I]),.write_intent_addr_o(intent_addr[I]),.l1_req_valid_o(req_valid[I]),.l1_req_ready_i(req_ready[I]), \
 .l1_req_write_o(req_write[I]),.l1_req_addr_o(req_addr[I]),.l1_req_wdata_o(req_data[I]),.l1_req_wstrb_o(req_strobe[I]), \
 .l1_rsp_valid_i(rsp_valid[I]),.l1_rsp_ready_o(rsp_ready[I]),.l1_rsp_rdata_i(rsp_data[I]),.l1_rsp_status_i(rsp_status[I])
  npu_quant_block_reference old_dut(`P(0));
  npu_complex_quant_stream new_dut(`P(1));
`undef P
`define M(I) .clk_i(clk),.reset_n,.stall_mode_i(stall),.fault_enable_i(inject),.fault_address_i(fault_addr), \
 .req_valid_i(req_valid[I]),.req_ready_o(req_ready[I]),.req_write_i(req_write[I]),.req_addr_i(req_addr[I]), \
 .req_wdata_i(req_data[I]),.req_wstrb_i(req_strobe[I]),.rsp_valid_o(rsp_valid[I]),.rsp_ready_i(rsp_ready[I]), \
 .rsp_rdata_o(rsp_data[I]),.rsp_status_o(rsp_status[I])
  npu_quant_fault_memory_model #(.MEM_BYTES(16384),.RESPONSE_LATENCY(6)) m0(`M(0));
  npu_quant_fault_memory_model #(.MEM_BYTES(16384),.RESPONSE_LATENCY(6)) m1(`M(1));
`undef M
  logic held=0;logic [93:0] held_payload;
  integer accepted[0:1],retired[0:1],writes[0:1];
  always @(posedge clk)begin
    if(!reset_n || task_valid)begin
      held=0;
      for(integer i=0;i<2;i++)begin accepted[i]=0;retired[i]=0;writes[i]=0;end
    end else begin
      if(held && (!req_valid[1] || {req_write[1],req_addr[1],req_data[1],req_strobe[1]}!==held_payload))
        $fatal(1,"row stream withdrew/changed held L1 request after a fault");
      held=req_valid[1] && !req_ready[1];
      if(held)held_payload={req_write[1],req_addr[1],req_data[1],req_strobe[1]};
      for(integer i=0;i<2;i++)begin
        if(req_valid[i] && req_ready[i])begin accepted[i]++;if(req_write[i])writes[i]++;end
        if(rsp_valid[i] && rsp_ready[i])retired[i]++;
      end
    end
  end
  task automatic put32(input integer address,input logic [31:0] value);
    for(integer b=0;b<4;b++)begin m0.mem[address+b]=value[b*8+:8];m1.mem[address+b]=value[b*8+:8];end
  endtask
  task automatic put_value(input integer address,input integer bytes,input logic [31:0] value);
    for(integer b=0;b<bytes;b++)begin m0.mem[address+b]=value[b*8+:8];m1.mem[address+b]=value[b*8+:8];end
  endtask
  integer cases=0;
  task automatic run_case(input integer mode,input integer src_bytes,input integer out_bytes,
                          input integer count,input integer failure,input bit in_place);
    integer elapsed,old_done,new_done,output_bytes;
    logic [31:0] x,y;
    begin
      @(negedge clk);stall=cases[0];desc_valid=1;inject=0;fault_addr=0;
      opcode=mode==0 ? NPU_COMPLEX_REQUANTIZE : mode==1 ? NPU_COMPLEX_ADD_RESCALE : NPU_COMPLEX_MUL_RESCALE;
      src0_dtype=src_bytes==1 ? NPU_DTYPE_INT8 : src_bytes==2 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT32;
      src1_dtype=src0_dtype;dst_dtype=out_bytes==1 ? NPU_DTYPE_INT8 : NPU_DTYPE_INT16;
      length=9'(count);dst_base=in_place ? 21'h1000 : 21'h3000;output_bytes=count*out_bytes;
      for(integer i=0;i<16384;i++)begin m0.mem[i]=8'h5a;m1.mem[i]=8'h5a;end
      for(integer i=0;i<64;i++)begin m0.mem[i]=0;m1.mem[i]=0;end
      for(integer i=0;i<count;i++)begin
        x=$urandom;y=$urandom;
        if(i==0)x=src_bytes==1 ? 32'h80 : src_bytes==2 ? 32'h8000 : 32'h80000000;
        if(i==1)x=src_bytes==1 ? 32'h7f : src_bytes==2 ? 32'h7fff : 32'h7fffffff;
        put_value('h1000+i*src_bytes,src_bytes,x);put_value('h2000+i*src_bytes,src_bytes,y);
      end
      if(mode==0)begin
        put32(0,32'h31515251);put32(4,0);put32(8,32'h60000000);
        put32(12,src_bytes==1 && out_bytes==2 ? 32'd5 : -32'sd3);
        put32(16,out_bytes==1 ? -32'sd128 : -32'sd32768);
        put32(20,out_bytes==1 ? 32'd127 : 32'd32767);
      end else if(mode==1)begin
        put32(0,32'h31444151);put32(4,0);put32(8,0);put32(12,0);
        put32(16,32'h40000000);put32(20,32'h50000000);put32(24,32'h40000000);
        put32(28,-32'sd4);put32(32,-32'sd6);put32(36,-32'sd12);
        put32(40,src_bytes==1 ? 32'd20 : 32'd15);
        put32(44,out_bytes==1 ? -32'sd128 : -32'sd32768);
        put32(48,out_bytes==1 ? 32'd127 : 32'd32767);
      end else begin
        put32(0,32'h314c4d51);put32(4,0);put32(8,0);put32(12,0);put32(16,32'h45678000);
        put32(20,src_bytes==1 ? 32'd3 : -32'sd10);
        put32(24,out_bytes==1 ? -32'sd128 : -32'sd32768);
        put32(28,out_bytes==1 ? 32'd127 : 32'd32767);
      end
      if(cases>=85)begin
        if(mode==0)begin
          put32(4,out_bytes==1 ? 32'sd5 : -32'sd1234);
          put32(8,cases%4==0 ? 32'd0 : cases%4==1 ? 32'h7fffffff : ($urandom & 32'h7fffffff));
          put32(12,32'(cases% (src_bytes==1 ? 55 : src_bytes==2 ? 47 : 32))-32'd31);
        end else if(mode==1)begin
          put32(4,src_bytes==1 ? 32'sd3 : -32'sd1234);
          put32(8,src_bytes==1 ? -32'sd7 : 32'sd2048);
          put32(12,src_bytes==1 ? 32'sd5 : -32'sd321);
          put32(16,$urandom & 32'h3fffffff);put32(20,$urandom & 32'h3fffffff);
          put32(24,$urandom & 32'h7fffffff);
          put32(28,-32'(cases%32));put32(32,-32'((cases+7)%32));put32(36,-32'((cases+13)%32));
        end else begin
          put32(4,src_bytes==1 ? -32'sd5 : 32'd0);put32(8,src_bytes==1 ? 32'sd7 : 32'd0);
          put32(12,src_bytes==1 ? -32'sd3 : 32'd0);
          put32(16,$urandom & 32'h7fffffff);
          put32(20,32'(cases% (src_bytes==1 ? 47 : 32))-32'd31);
        end
      end
      if(failure==1)begin inject=1;fault_addr=21'd24;end
      if(failure==2)begin inject=1;fault_addr=21'h1000+21'(src_bytes*count/2/8*8);end
      if(failure==3)begin inject=1;fault_addr=21'h1000+21'(src_bytes*count-8);end
      if(failure==4)begin inject=1;fault_addr=dst_base;end
      if(failure==5)begin inject=1;fault_addr=dst_base+21'(output_bytes-8);end
      if(failure==6)put32(60,1);
      task_valid=1;@(negedge clk);task_valid=0;
      elapsed=0;old_done=-1;new_done=-1;
      while((!done_valid[0] || !done_valid[1]) && elapsed<20000)begin
        @(negedge clk);elapsed++;
        if(done_valid[0] && old_done<0)old_done=elapsed;
        if(done_valid[1] && new_done<0)new_done=elapsed;
      end
      if(elapsed>=20000)$fatal(1,"quant row timeout mode=%0d failure=%0d state=%0d req/rsp=%0d/%0d",mode,failure,new_dut.state_q,accepted[1],retired[1]);
      if(status[0]!==status[1] || fault[0]!==fault[1])
        $fatal(1,"quant row status/fault changed old=%0d/%h new=%0d/%h",status[0],fault[0],status[1],fault[1]);
      if(failure==0)begin
        if(status[1]!=0 || progress[0]!=count || progress[1]!=count)$fatal(1,"quant row normal progress mismatch");
        for(integer i=0;i<output_bytes;i++)if(m0.mem[dst_base+i]!==m1.mem[dst_base+i])
          $fatal(1,"quant row mismatch mode=%0d in=%0d out=%0d count=%0d byte=%0d old=%h new=%h",mode,src_bytes,out_bytes,count,i,m0.mem[dst_base+i],m1.mem[dst_base+i]);
        if(m1.mem[dst_base+output_bytes]!==8'h5a && !in_place)$fatal(1,"quant row wrote padding");
      end else if(status[1]==0)$fatal(1,"quant row ignored injected failure");
      if(accepted[1]!=retired[1] || m1.count_q!=0 || held)$fatal(1,"quant row failed to drain accepted/held requests");
      if(failure>=1 && failure<=3 && writes[1]!=0)$fatal(1,"quant row wrote after a preload fault");
      $display("QUANT_ROW_EQUIV mode=%0d in=%0d out=%0d length=%0d stall=%0d failure=%0d in_place=%0d old_cycles=%0d new_cycles=%0d",mode,src_bytes,out_bytes,count,stall,failure,in_place,old_done,new_done);
      done_ready=1;@(negedge clk);done_ready=0;cases++;
    end
  endtask
  initial begin
    opcode=0;src0_dtype=0;src1_dtype=0;dst_dtype=0;dst_base='h3000;length=0;
    repeat(3)@(negedge clk);reset_n=1;
    for(integer len_index=0;len_index<7;len_index++)begin
      automatic integer n= len_index==0 ? 16 : len_index==1 ? 24 : len_index==2 ? 64 : len_index==3 ? 128 : len_index==4 ? 256 : len_index==5 ? 20 : 252;
      for(integer mode=0;mode<3;mode++)begin
        if(n%8==0)run_case(mode,1,1,n,0,0);
        run_case(mode,2,2,n,0,0);
      end
      if(n%8==0)begin run_case(0,4,1,n,0,0);run_case(0,2,1,n,0,0);end
      run_case(0,1,2,n,0,0);run_case(0,4,2,n,0,0);run_case(0,2,2,n,0,1);
    end
    for(integer failure=1;failure<=6;failure++)begin
      run_case(0,4,1,256,failure,0);run_case(1,2,2,256,failure,0);run_case(2,1,1,256,failure,0);
    end
    for(integer i=0;i<24;i++)begin
      if(i%3==0)run_case(0,4,2,256,0,0);
      else run_case(i%3,i[0] ? 1 : 2,i[0] ? 1 : 2,256,0,0);
    end
    $display("QUANT_ROW_EQUIVALENCE_FAULT_PASS cases=%0d",cases);$finish;
  end
endmodule
