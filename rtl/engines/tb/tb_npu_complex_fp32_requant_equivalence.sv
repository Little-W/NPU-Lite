module tb_npu_complex_fp32_requant_equivalence #(parameter bit SCALE_REUSE=1);
  import npu_engine_pkg::*;
  logic clk=0,reset_n=0,task_valid=0,done_ready=0,stall=0,inject=0;
  always #5 clk=~clk;
  logic [2047:0] desc;
  logic [20:0] fault_address;
  wire [1:0] ready,done,req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  wire [7:0] status[0:1];wire [47:0] fault[0:1];wire [63:0] progress[0:1];
  wire [20:0] address[0:1];wire [63:0] wdata[0:1],rdata[0:1];
  wire [7:0] strobe[0:1];wire [2:0] memory_status[0:1];
  for(genvar i=0;i<2;i++)begin:g
    npu_complex_engine #(.ENABLE_FP32_REQUANT_STREAM(i==1),.REUSE_SCALE_RECIPROCAL(SCALE_REUSE),.RMS_A8_CACHE_DEPTH(256)) dut(
      .clk_i(clk),.reset_n,.task_valid_i(task_valid),.task_ready_o(ready[i]),
      .opcode_i(NPU_COMPLEX_FP32_REQUANTIZE),.command_id_i(12'd37),.desc_i(desc),
      .done_valid_o(done[i]),.done_ready_i(done_ready),.done_status_o(status[i]),
      .done_fault_addr_o(fault[i]),.done_progress_o(progress[i]),.external_write_hazard_i(1'b0),
      .l1_req_valid_o(req_valid[i]),.l1_req_ready_i(req_ready[i]),.l1_req_write_o(req_write[i]),
      .l1_req_addr_o(address[i]),.l1_req_wdata_o(wdata[i]),.l1_req_wstrb_o(strobe[i]),
      .l1_rsp_valid_i(rsp_valid[i]),.l1_rsp_ready_o(rsp_ready[i]),.l1_rsp_rdata_i(rdata[i]),.l1_rsp_status_i(memory_status[i]),
      .l1_write_req_ready_i(1'b1),.l1_write_rsp_valid_i(1'b0),.l1_write_rsp_status_i(3'd0));
    npu_quant_fault_memory_model #(.MEM_BYTES(65536),.RESPONSE_LATENCY(6)) mem(
      .clk_i(clk),.reset_n,.stall_mode_i(stall),.fault_enable_i(inject),.fault_address_i(fault_address),
      .req_valid_i(req_valid[i]),.req_ready_o(req_ready[i]),.req_write_i(req_write[i]),.req_addr_i(address[i]),
      .req_wdata_i(wdata[i]),.req_wstrb_i(strobe[i]),.rsp_valid_o(rsp_valid[i]),.rsp_ready_i(rsp_ready[i]),
      .rsp_rdata_o(rdata[i]),.rsp_status_o(memory_status[i]));
  end
  task automatic put32(input integer a,input logic [31:0] v);
    for(integer b=0;b<4;b++)begin g[0].mem.mem[a+b]=v[b*8+:8];g[1].mem.mem[a+b]=v[b*8+:8];end
  endtask
  task automatic desc32(input integer a,input logic [31:0] v);desc[a*8+:32]=v;endtask
  integer cases=0,accepted=0,retired=0,reciprocal_requests=0,cache_hits=0;
  logic expected_scale_valid=0;
  logic [31:0] expected_scale=0;
  logic held=0;logic [93:0] held_data;
  always @(posedge clk)begin
    if(!reset_n || task_valid)begin accepted=0;retired=0;held=0;reciprocal_requests=0;end
    else begin
      if(held && (!req_valid[1] || held_data!=={req_write[1],address[1],wdata[1],strobe[1]}))
        $fatal(1,"FP32 requant withdrew/changed held L1 request");
      held=req_valid[1] && !req_ready[1];
      held_data={req_write[1],address[1],wdata[1],strobe[1]};
      if(g[1].dut.u_dynamic_a8_stream.u_requant.math_req_valid_o &&
          g[1].dut.u_dynamic_a8_stream.u_requant.math_req_ready_i)reciprocal_requests++;
      if(req_valid[1] && req_ready[1])accepted++;
      if(rsp_valid[1] && rsp_ready[1])retired++;
    end
  end
  task automatic run_case(input integer n,input bit out16,input bit compact,
                          input logic [31:0] scale,input integer failure,input bit same_address);
    integer span,output_base,elapsed,old_cycles,new_cycles;
    logic selected;logic [31:0] v;
    begin
      @(negedge clk);
      desc=0;stall=cases[0];inject=0;fault_address=0;
      output_base=same_address ? 'h1000 : 'h3000;
      span=(out16 || compact) ? n*2 : n;
      for(integer j=0;j<65536;j++)begin g[0].mem.mem[j]=8'h5a;g[1].mem.mem[j]=8'h5a;end
      for(integer j=0;j<n;j++)begin
        case(j%20)
          0:v=0;1:v=32'h80000000;2:v=32'h3f000000;3:v=32'hbf000000;
          4:v=32'h3fc00000;5:v=32'hbfc00000;6:v=32'h7f800000;7:v=32'hff800000;
          8:v=32'h7fc12345;9:v=32'hffc12345;10:v=32'h00000001;11:v=32'h80000001;
          12:v=32'h7f7fffff;13:v=32'hff7fffff;14:v=32'h4f000000;15:v=32'hcf000000;
          default:v=$urandom;
        endcase
        put32('h1000+j*4,v);
      end
      for(integer j=0;j<16;j++)put32('h4000+j*4,0);
      put32('h4000,32'h31524651);put32('h4004,scale);put32('h4008,out16 ? -32'sd31 : 32'd5);
      put32('h400c,out16 ? -32'sd30000 : -32'sd100);put32('h4010,out16 ? 32'd30000 : 32'd110);
      desc32(0,32'h01000401);desc32(8,32'h1000);desc32(32,32'(output_base));
      desc32('h38,(out16 ? 32'h000190c2 : 32'h00019042)|(compact ? 32'h20000 : 32'd0));
      desc32('h40,1);desc32('h44,32'(n));desc32('h48,32'(n));desc32('h4c,19);
      desc32('h50,32'(n*4));desc32('h5c,32'(span));desc32('ha0,32'h4000);
      if(failure==1)begin inject=1;fault_address='h4008;end
      if(failure==2)begin inject=1;fault_address='h1000+21'(n*4/2/8*8);end
      if(failure==3)begin inject=1;fault_address=21'(output_base);end
      if(failure==4)begin inject=1;fault_address=21'(output_base+span-8);end
      if(failure==5)put32('h403c,1);
      if(failure==6)desc32('h10,32'h9000);
      // 核复位有独立的同步释放分区；必须等双方ready，不能用固定三拍猜测启动。
      wait(&ready);@(negedge clk);
      task_valid=1;do @(posedge clk);while(!(&ready));
      @(negedge clk);task_valid=0;
      elapsed=0;old_cycles=-1;new_cycles=-1;selected=0;
      while((!done[0] || !done[1]) && elapsed<150000)begin
        @(negedge clk);elapsed++;
        if(g[1].dut.task_router_rsp.dynamic_selected_q && g[1].dut.task_router_rsp.task_active_q)selected=1;
        if(done[0] && old_cycles<0)old_cycles=elapsed;
        if(done[1] && new_cycles<0)new_cycles=elapsed;
      end
      if(elapsed>=150000)$fatal(1,"FP32 requant timeout case=%0d state=%0d req/rsp=%0d/%0d",cases,g[1].dut.u_dynamic_a8_stream.u_requant.state_q,accepted,retired);
      if(status[0]!==status[1] || fault[0]!==fault[1])
        $fatal(1,"FP32 requant status/fault mismatch case=%0d old=%0d/%h new=%0d/%h",cases,status[0],fault[0],status[1],fault[1]);
      if(failure==0)begin
        if(status[1]!=0 || progress[0]!=64'(n) || progress[1]!=64'(n))$fatal(1,"FP32 requant progress mismatch");
        for(integer j=0;j<span;j++)if(g[0].mem.mem[output_base+j]!==g[1].mem.mem[output_base+j])
          $fatal(1,"FP32 requant code/padding mismatch case=%0d scale=%h n=%0d out16=%0d compact=%0d byte=%0d old=%h new=%h",cases,scale,n,out16,compact,j,g[0].mem.mem[output_base+j],g[1].mem.mem[output_base+j]);
        if(!same_address && (!selected || new_cycles>=old_cycles))$fatal(1,"FP32 requant did not use/improve streaming route");
        if(!same_address)begin
          if(reciprocal_requests!=(SCALE_REUSE && expected_scale_valid && expected_scale==scale ? 0 : 1))
            $fatal(1,"FP32 reciprocal reuse did not follow exact scale tag");
          if(reciprocal_requests==0)cache_hits++;
          expected_scale_valid=1;expected_scale=scale;
        end
      end else if(status[1]==0)$fatal(1,"FP32 requant lost injected error");
      if(accepted!=retired || g[1].mem.count_q!=0 || held)$fatal(1,"FP32 requant completed before L1 drain");
      $display("FP32_REQUANT_EQUIV case=%0d length=%0d out16=%0d compact=%0d failure=%0d scale=%h old_cycles=%0d new_cycles=%0d reciprocal_requests=%0d",cases,n,out16,compact,failure,scale,old_cycles,new_cycles,reciprocal_requests);
      done_ready=1;@(negedge clk);done_ready=0;cases++;
    end
  endtask
  logic [31:0] scale;
  initial begin
    desc=0;fault_address=0;repeat(3)@(negedge clk);reset_n=1;
    for(integer s=0;s<9;s++)begin
      case(s)
        0:scale=32'h3f800000;1:scale=32'h3f000000;2:scale=32'h3e99999a;
        3:scale=32'h00000001;4:scale=32'h7f7fffff;5:scale=32'h3f333333;
        6:scale=32'h00800000;7:scale=32'h4b000000;default:scale=32'h39800000;
      endcase
      run_case(s[0] ? 256 : 128,0,0,scale,0,0);
      run_case(256,1,0,scale,0,0);run_case(256,0,1,scale,0,0);
    end
    run_case(16,0,0,32'h3f800000,0,0);run_case(24,1,0,32'h3f800000,0,0);
    run_case(16,1,0,32'h3f800000,0,1);
    for(integer f=1;f<=6;f++)run_case(256,1,0,32'h3f800000,f,0);
    if(SCALE_REUSE && cache_hits<19)$fatal(1,"insufficient scale reuse coverage hits=%0d",cache_hits);
    $display("FP32_REQUANT_EQUIVALENCE_PASS cases=%0d scale_reuse_hits=%0d",cases,cache_hits);$finish;
  end
endmodule
