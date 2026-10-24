// 握手专用模型：只允许 a*1+0，浮点数值等价由独立的完整引擎A/B覆盖。
module npu_fp32_requant_identity_lane_model #(parameter int LANE=0)(
  input logic clk,reset_n,s_valid,output logic s_ready,
  input logic [31:0] a,b,c,input logic [22:0] tag,
  output logic m_valid,input logic m_ready,output logic [31:0] result,output logic [22:0] result_tag
);
  logic [31:0] data_q[0:15];logic [22:0] tag_q[0:15];
  longint unsigned due_q[0:15],cycle_q;
  logic [3:0] head_q,tail_q;logic [4:0] count_q;
  wire mask=LANE==0 ? cycle_q[2:0]!=2 :
    ((cycle_q[6:0]<40 || cycle_q[6:0]>90) && cycle_q[1:0]!=1);
  assign s_ready=count_q<16 && mask;
  assign m_valid=count_q!=0 && cycle_q>=due_q[head_q];
  assign result=data_q[head_q];assign result_tag=tag_q[head_q];
  wire push=s_valid && s_ready,pop=m_valid && m_ready;
  always_ff @(posedge clk or negedge reset_n)begin
    if(!reset_n)begin cycle_q<=0;head_q<=0;tail_q<=0;count_q<=0;end
    else begin
      cycle_q<=cycle_q+1'b1;
      if(push)begin
        assert(b==32'h3f800000 && c==0)else $fatal(1,"identity lane received non-identity operation");
        data_q[tail_q]<=a;tag_q[tail_q]<=tag;due_q[tail_q]<=cycle_q+64'(LANE==0 ? 7 : 23);
        tail_q<=tail_q+1'b1;
      end
      if(pop)head_q<=head_q+1'b1;
      case({push,pop})2'b10:count_q<=count_q+1'b1;2'b01:count_q<=count_q-1'b1;default:begin end endcase
    end
  end
endmodule

module tb_npu_complex_fp32_requant_asymmetric;
  import npu_engine_pkg::*;
  logic clk=0,reset_n=0,task_valid=0,done_ready=0,inject=0,compact=0,out16=0;
  always #5 clk=~clk;
  logic [20:0] fault_address;
  wire ready,done,req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  wire [7:0] status,strobe;wire [47:0] fault;wire [63:0] progress,wdata,rdata;
  wire [20:0] address;wire [2:0] memory_status;
  wire [1:0] fv,fr,rv,rr;wire [31:0] a[0:1],b[0:1],c[0:1],result[0:1];
  wire [22:0] tag[0:1],result_tag[0:1];
  wire math_valid,math_ready;wire [3:0] math_op;wire [31:0] math_a,math_b;
  logic math_rsp=0;integer math_wait=0;
  npu_complex_fp32_requant_stream dut(
    .clk_i(clk),.reset_n,.task_valid_i(task_valid),.task_ready_o(ready),.desc_valid_i(1'b1),
    .src_base_i(21'h1000),.qparams_base_i(21'h4000),.dst_base_i(21'h3000),.length_i(9'd256),
    .dst_dtype_i(out16 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8),.compact_a_i(compact),
    .done_valid_o(done),.done_ready_i(done_ready),.done_status_o(status),.done_fault_addr_o(fault),.done_progress_o(progress),
    .l1_req_valid_o(req_valid),.l1_req_ready_i(req_ready),.l1_req_write_o(req_write),.l1_req_addr_o(address),
    .l1_req_wdata_o(wdata),.l1_req_wstrb_o(strobe),.l1_rsp_valid_i(rsp_valid),.l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rdata),.l1_rsp_status_i(memory_status),
    .fma0_req_valid_o(fv[0]),.fma0_req_ready_i(fr[0]),.fma0_req_a_o(a[0]),.fma0_req_b_o(b[0]),.fma0_req_c_o(c[0]),.fma0_req_tag_o(tag[0]),
    .fma0_rsp_valid_i(rv[0]),.fma0_rsp_ready_o(rr[0]),.fma0_rsp_result_i(result[0]),.fma0_rsp_tag_i(result_tag[0]),
    .fma1_req_valid_o(fv[1]),.fma1_req_ready_i(fr[1]),.fma1_req_a_o(a[1]),.fma1_req_b_o(b[1]),.fma1_req_c_o(c[1]),.fma1_req_tag_o(tag[1]),
    .fma1_rsp_valid_i(rv[1]),.fma1_rsp_ready_o(rr[1]),.fma1_rsp_result_i(result[1]),.fma1_rsp_tag_i(result_tag[1]),
    .math_req_valid_o(math_valid),.math_req_ready_i(1'b1),.math_operation_o(math_op),.math_operand0_o(math_a),.math_operand1_o(math_b),
    .math_rsp_valid_i(math_rsp),.math_rsp_ready_o(math_ready),.math_result_i(32'h3f800000));
  for(genvar i=0;i<2;i++)begin:g_lane
    npu_fp32_requant_identity_lane_model #(.LANE(i)) lane(.clk,.reset_n,.s_valid(fv[i]),.s_ready(fr[i]),
      .a(a[i]),.b(b[i]),.c(c[i]),.tag(tag[i]),.m_valid(rv[i]),.m_ready(rr[i]),.result(result[i]),.result_tag(result_tag[i]));
  end
  npu_quant_fault_memory_model #(.MEM_BYTES(65536),.RESPONSE_LATENCY(6)) mem(
    .clk_i(clk),.reset_n,.stall_mode_i(1'b1),.fault_enable_i(inject),.fault_address_i(fault_address),
    .req_valid_i(req_valid),.req_ready_o(req_ready),.req_write_i(req_write),.req_addr_i(address),
    .req_wdata_i(wdata),.req_wstrb_i(strobe),.rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),
    .rsp_rdata_o(rdata),.rsp_status_o(memory_status));
  logic [1:0] held_fma=0;logic [118:0] payload_q[0:1];
  integer accepted=0,retired=0,stalled=0;
  always @(posedge clk)begin
    if(!reset_n || task_valid)begin held_fma=0;accepted=0;retired=0;stalled=0;end
    else begin
      for(integer i=0;i<2;i++)begin
        if(held_fma[i] && (!fv[i] || {a[i],b[i],c[i],tag[i]}!==payload_q[i]))
          $fatal(1,"unaccepted FMA lane changed/withdrew its payload");
        held_fma[i]=fv[i] && !fr[i];payload_q[i]={a[i],b[i],c[i],tag[i]};
        if(held_fma[i])stalled++;
      end
      if(req_valid && req_ready)accepted++;
      if(rsp_valid && rsp_ready)retired++;
    end
  end
  always_ff @(posedge clk)begin
    if(!reset_n)begin math_rsp<=0;math_wait<=0;end
    else if(math_valid)begin
      assert(math_op==10 && math_a==32'h3f800000)else $fatal(1,"bad reciprocal request");
      math_wait<=8;
    end else if(math_wait>0)begin
      math_wait<=math_wait-1;
      if(math_wait==1)math_rsp<=1;
    end else if(math_rsp && math_ready)math_rsp<=0;
  end
  function automatic logic [31:0] integer_float(input integer x);
    logic [31:0] mag,shifted;logic sign;integer highest;
    begin
      sign=x<0;mag=32'(sign ? -x : x);highest=0;
      for(integer i=0;i<31;i++)if(mag[i])highest=i;
      shifted=mag<<(23-highest);
      return x==0 ? 32'd0 : {sign,8'(127+highest),shifted[22:0]};
    end
  endfunction
  task automatic put32(input integer address,input logic [31:0] value);
    for(integer i=0;i<4;i++)mem.mem[address+i]=value[i*8+:8];
  endtask
  integer elapsed,span,value,at;
  initial begin
    fault_address=0;repeat(3)@(negedge clk);reset_n=1;
    for(integer t=0;t<6;t++)begin
      @(negedge clk);compact=t%3==1;out16=t%3==2;span=(compact || out16) ? 512 : 256;
      for(integer i=0;i<65536;i++)mem.mem[i]=8'h5a;
      for(integer i=0;i<256;i++)put32('h1000+i*4,integer_float(i%131-65));
      for(integer i=0;i<16;i++)put32('h4000+i*4,0);
      put32('h4000,32'h31524651);put32('h4004,32'h3f800000);put32('h4008,3);
      put32('h400c,-32'sd40);put32('h4010,42);
      inject=t>=3;fault_address=t==3 ? 21'h1200 : t==4 ? 21'h3000 : 21'h3000+21'(span-8);
      task_valid=1;@(negedge clk);task_valid=0;elapsed=0;
      while(!done && elapsed<20000)begin @(negedge clk);elapsed++;end
      if(elapsed>=20000)$fatal(1,"asymmetric requant timed out state=%0d",dut.state_q);
      if(accepted!=retired || mem.count_q!=0 || |held_fma || dut.source_valid_q)
        $fatal(1,"asymmetric requant retired before memory/arithmetic drain");
      if(t<3)begin
        if(status!=0 || progress!=256 || stalled<20)$fatal(1,"asymmetric normal progress/stall failure");
        for(integer i=0;i<256;i++)begin
          value=i%131-65+3;if(value< -40)value=-40;if(value>42)value=42;
          at='h3000+(out16 ? i*2 : compact ? (i/4)*8+i%4 : i);
          if(mem.mem[at]!==8'(value) || (out16 && mem.mem[at+1]!==8'(value>>>8)))
            $fatal(1,"asymmetric code mismatch t=%0d i=%0d",t,i);
        end
        if(compact)for(integer i=0;i<64;i++)for(integer b=4;b<8;b++)
          if(mem.mem['h3000+i*8+b]!==8'h5a)$fatal(1,"asymmetric compact padding changed");
      end else if(status==0)$fatal(1,"asymmetric fault not reported");
      $display("FP32_REQUANT_ASYMMETRIC case=%0d cycles=%0d lane_stall_cycles=%0d status=%0d",t,elapsed,stalled,status);
      done_ready=1;@(negedge clk);done_ready=0;
    end
    $display("FP32_REQUANT_ASYMMETRIC_PASS cases=6");$finish;
  end
endmodule
