// 真正L1读写、随机停顿及故障排空；QFR2不得向浮点FMA/RECIP发出请求。
module tb_npu_complex_exact_requant_stream;
  import npu_engine_pkg::*;
  logic clk=0,reset_n=0,task_valid=0,done_ready=0,out16=0,compact=0,inject=0;
  always #2.5 clk=~clk;
  wire ready,done,req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  wire [7:0] status,strobe;
  wire [47:0] fault;
  wire [63:0] progress,wdata,rdata;
  wire [20:0] address;
  wire [2:0] memory_status;
  wire fma0,fma1,math;
  npu_complex_fp32_requant_stream dut(
    .clk_i(clk),.reset_n,.task_valid_i(task_valid),.task_ready_o(ready),.desc_valid_i(1'b1),
    .src_base_i(21'h1000),.qparams_base_i(21'h4000),.dst_base_i(21'h3000),.length_i(9'd256),
    .dst_dtype_i(out16 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8),.compact_a_i(compact),
    .done_valid_o(done),.done_ready_i(done_ready),.done_status_o(status),.done_fault_addr_o(fault),.done_progress_o(progress),
    .l1_req_valid_o(req_valid),.l1_req_ready_i(req_ready),.l1_req_write_o(req_write),.l1_req_addr_o(address),
    .l1_req_wdata_o(wdata),.l1_req_wstrb_o(strobe),.l1_rsp_valid_i(rsp_valid),.l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rdata),.l1_rsp_status_i(memory_status),
    .fma0_req_valid_o(fma0),.fma0_req_ready_i(1'b0),.fma0_rsp_valid_i(1'b0),
    .fma0_rsp_result_i(32'd0),.fma0_rsp_tag_i(23'd0),
    .fma1_req_valid_o(fma1),.fma1_req_ready_i(1'b0),.fma1_rsp_valid_i(1'b0),
    .fma1_rsp_result_i(32'd0),.fma1_rsp_tag_i(23'd0),
    .math_req_valid_o(math),.math_req_ready_i(1'b0),.math_rsp_valid_i(1'b0),.math_result_i(32'd0));
  npu_quant_fault_memory_model #(.MEM_BYTES(65536),.RESPONSE_LATENCY(6)) mem(
    .clk_i(clk),.reset_n,.stall_mode_i(1'b1),.fault_enable_i(inject),.fault_address_i(21'h13f8),
    .req_valid_i(req_valid),.req_ready_o(req_ready),.req_write_i(req_write),.req_addr_i(address),
    .req_wdata_i(wdata),.req_wstrb_i(strobe),.rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),
    .rsp_rdata_o(rdata),.rsp_status_o(memory_status));
  integer fd,fields,zero,lower,upper,bits,expected[0:255],actual,checked=0;
  logic [31:0] scale,x;
  string filename;
  always @(posedge clk)if(reset_n && (fma0 || fma1 || math))$fatal(1,"QFR2 invoked floating arithmetic");
  task automatic put32(input integer a,input logic [31:0] v);
    for(integer k=0;k<4;k++)mem.mem[a+k]=v[k*8+:8];
  endtask
  task automatic execute;
    integer cycles;
    begin
      wait(ready);@(negedge clk);task_valid=1;
      @(negedge clk);task_valid=0;cycles=0;
      while(!done)begin @(negedge clk);cycles++;if(cycles>8000)$fatal(1,"QFR2 stream timed out");end
      repeat(5)begin @(negedge clk);assert(done)else $fatal(1,"completion not held");end
    end
  endtask
  task automatic acknowledge;
    @(negedge clk);done_ready=1;@(negedge clk);done_ready=0;
  endtask
  task automatic clear_output;
    for(integer i=0;i<1024;i++)mem.mem['h3000+i]=8'ha5;
  endtask
  initial begin
    if(!$value$plusargs("rows=%s",filename))$fatal(1,"missing rows");
    fd=$fopen(filename,"r");if(fd==0)$fatal(1,"cannot open rows");
    repeat(4)@(negedge clk);reset_n=1;
    while(!$feof(fd))begin
      fields=$fscanf(fd,"%h %d %d %d %d\n",scale,zero,lower,upper,bits);
      if(fields!=5)break;
      out16=bits==16;
      for(integer i=0;i<256;i++)begin
        fields=$fscanf(fd,"%h %d\n",x,expected[i]);
        if(fields!=2)$fatal(1,"truncated row");put32('h1000+4*i,x);
      end
      put32('h4000,32'h32524651);put32('h4004,scale);put32('h4008,32'(zero));
      put32('h400c,32'(lower));put32('h4010,32'(upper));
      for(integer i=5;i<16;i++)put32('h4000+4*i,0);
      for(integer mode=0;mode<(out16 ? 1 : 2);mode++)begin
        compact=mode==1;clear_output();execute();
        if(status!=NPU_STATUS_SUCCESS || progress!=256)$fatal(1,"QFR2 status=%0d progress=%0d",status,progress);
        for(integer i=0;i<256;i++)begin
          if(out16)actual=int'($signed({mem.mem['h3001+i*2],mem.mem['h3000+i*2]}));
          else actual=int'($signed(mem.mem['h3000+(compact ? (i/4)*8+i%4 : i)]));
          if(actual!=expected[i])$fatal(1,"QFR2 stream i=%0d got=%0d expected=%0d scale=%h",i,actual,expected[i],scale);
          if(compact && mem.mem['h3000+(i/4)*8+4+i%4]!==8'ha5)$fatal(1,"compact padding overwritten");
        end
        checked++;acknowledge();
      end
    end
    // 非有限输入的精确模式整体拒绝，不允许把先算完的部分写入架构输出。
    compact=0;out16=1;put32('h4004,32'h3f800000);put32('h4008,0);
    put32('h400c,32'hffff8000);put32('h4010,32767);
    put32('h13fc,32'h7fc00000);clear_output();execute();
    if(status!=NPU_STATUS_NUMERIC_EXCEPTION || progress!=0 || fault!=48'h13fc)
      $fatal(1,"nonfinite was not rejected at its element address");
    for(integer i=0;i<512;i++)if(mem.mem['h3000+i]!==8'ha5)$fatal(1,"nonfinite partial commit");
    acknowledge();put32('h13fc,0);inject=1;clear_output();execute();
    if(status==NPU_STATUS_SUCCESS || progress!=0 || fault!=48'h13f8)
      $fatal(1,"read fault not drained at its beat address");
    acknowledge();inject=0;
    $display("PASS QFR2 L1 stream rows=%0d, no FMA/RECIP, finite/fault drain",checked);$finish;
  end
endmodule
