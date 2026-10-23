module tb_npu_complex_math_dispatch;
  import npu_engine_pkg::*;
  import npu_complex_math_seq_pkg::*;
  localparam int COUNT=1101;
  logic clk_i=0,reset_n=0;
  always #5 clk_i=~clk_i;
  logic req_valid_i,req_ready_o,rsp_valid_o,rsp_ready_i;
  logic [3:0] operation_i;
  logic [31:0] operand0_i,operand1_i,result_o;
  logic alu_req_valid_o,alu_req_ready_i,alu_rsp_valid_i,alu_rsp_ready_o;
  logic [1:0] alu_operation_o;
  logic [31:0] alu_operand0_o,alu_operand1_o,alu_rsp_result_i;
  logic add_ready,add_valid,mul_ready,mul_valid;
  logic [31:0] add_result,mul_result;
  logic [3:0] operations[COUNT];
  logic [31:0] lhs[COUNT],rhs[COUNT],expected[COUNT];
  integer sent=0,received=0,cycles=0,first_stream_span=0;
  integer add_issue_cycle=0,add_count=0;
  logic run=0,stall_mode,held=0;
  logic [31:0] held_result;
  npu_complex_math_dispatch dut(.*);
  wire use_mul=alu_operation_o==ALU_MUL;
  assign alu_req_ready_i=use_mul ? mul_ready : add_ready;
  assign alu_rsp_valid_i=mul_valid || add_valid;
  assign alu_rsp_result_i=mul_valid ? mul_result : add_result;
  npu_fp32_add_pipeline #(.TAG_WIDTH(1)) u_add (
    .clk_i,.reset_n,.clear_i(1'b0),.s_valid_i(alu_req_valid_o && !use_mul),
    .s_ready_o(add_ready),.s_lhs_i(alu_operand0_o),
    .s_rhs_i(alu_operation_o==ALU_SUB ? {~alu_operand1_o[31],alu_operand1_o[30:0]} : alu_operand1_o),
    .s_tag_i(1'b0),.m_valid_o(add_valid),.m_ready_i(alu_rsp_ready_o),.m_result_o(add_result),.m_tag_o());
  npu_fp32_mul_pipeline #(.TAG_WIDTH(1)) u_mul (
    .clk_i,.reset_n,.clear_i(1'b0),.s_valid_i(alu_req_valid_o && use_mul),
    .s_ready_o(mul_ready),.s_lhs_i(alu_operand0_o),.s_rhs_i(alu_operand1_o),
    .s_lhs_i32_i(1'b0),.s_tag_i(1'b0),.m_valid_o(mul_valid),
    .m_ready_i(alu_rsp_ready_o),.m_result_o(mul_result),.m_tag_o());
  always @(posedge clk_i) begin
    if(!reset_n)held=0;
    else begin
      if(held && (!rsp_valid_o || result_o!==held_result))$fatal(1,"dispatch blocked result changed");
      held=rsp_valid_o && !rsp_ready_i;
      if(held)held_result=result_o;
    end
    if(run && reset_n)begin
      cycles++;
      if(dut.mode_q==0 && received>0)
        assert(result_o===expected[received-1])
          else $fatal(1,"dispatch lost previous result before dependent request");
      if(req_valid_i && req_ready_o)begin
        if(sent==511)first_stream_span=cycles;
        if(operation_i==MATH_ADD)add_issue_cycle=cycles;
        sent++;
      end
      if(rsp_valid_o && rsp_ready_i)begin
        if(received>=sent || result_o!==expected[received])
          $fatal(1,"dispatch result mismatch index=%0d operation=%0d actual=%h expected=%h",received,operations[received],result_o,expected[received]);
        if(operations[received]==MATH_ADD)begin
          if(!stall_mode && cycles-add_issue_cycle>6)
            $fatal(1,"direct ADD latency regressed cycles=%0d",cycles-add_issue_cycle);
          add_count++;
        end
        received++;
      end
    end
  end
  initial begin
    stall_mode=$test$plusargs("stall");
    for(integer i=0;i<COUNT;i++)begin
      operations[i]=MATH_SUB_EXP_STREAM;
      lhs[i]=fp32_mul(fp32_from_int(64'($signed((i%257)-128))),32'h3d800000);
      rhs[i]=fp32_mul(fp32_from_int(64'($signed((i%13)-6))),32'h3d800000);
      expected[i]=fp32_exp_approx(fp32_sub(lhs[i],rhs[i]));
    end
    operations[512]=MATH_MUL;lhs[512]=32'h40000000;rhs[512]=32'h3f000000;expected[512]=32'h3f800000;
    operations[513]=MATH_EXP;lhs[513]=32'hbf000000;expected[513]=fp32_exp_approx(lhs[513]);
    operations[1026]=MATH_SIGMOID;lhs[1026]=32'h3f800000;expected[1026]=fp32_sigmoid_approx(lhs[1026]);
    operations[1027]=MATH_RECIP;lhs[1027]=32'h40000000;expected[1027]=fp32_reciprocal_approx(lhs[1027]);
    operations[1028]=MATH_SUB_EXP_STREAM;lhs[1028]=32'h7fc12345;rhs[1028]=0;expected[1028]=0;
    for(integer i=1029;i<COUNT;i++)begin
      operations[i]=MATH_ADD;
      expected[i]=fp32_add(lhs[i],rhs[i]);
    end
    lhs[1029]=32'h7f800000;rhs[1029]=32'hff800000;expected[1029]=32'h7fc00000;
    lhs[1030]=32'h80000000;rhs[1030]=0;expected[1030]=0;
    lhs[1031]=1;rhs[1031]=1;expected[1031]=2;
    lhs[1032]=32'h7f7fffff;rhs[1032]=32'h7f7fffff;expected[1032]=32'h7f800000;
    lhs[1033]=32'h3f800000;rhs[1033]=32'hbf800000;expected[1033]=0;
    lhs[1034]=0;rhs[1034]=32'h80000000;expected[1034]=0;
    lhs[1035]=32'h80000000;rhs[1035]=32'h80000000;expected[1035]=32'h80000000;
    req_valid_i=0;operation_i=MATH_SUB_EXP_STREAM;operand0_i=0;operand1_i=0;rsp_ready_i=0;
    repeat(4)@(negedge clk_i);reset_n=1;
    repeat(64)begin req_valid_i=1;do @(negedge clk_i);while(!req_ready_o);end
    // 复位清除在途连续EXP，之后标量与连续操作交替，禁止旧响应穿越边界。
    reset_n=0;req_valid_i=0;repeat(3)@(negedge clk_i);reset_n=1;run=1;
    while(received<COUNT)begin
      req_valid_i=sent<COUNT;
      operation_i=sent<COUNT ? operations[sent] : MATH_MUL;
      operand0_i=sent<COUNT ? lhs[sent] : 0;operand1_i=sent<COUNT ? rhs[sent] : 0;
      rsp_ready_i=!stall_mode || (cycles>=400 && cycles%53>=17);
      @(negedge clk_i);
    end
    req_valid_i=0;rsp_ready_i=1;
    if(!stall_mode && first_stream_span!=512)$fatal(1,"dispatch failed II=1 span=%0d",first_stream_span);
    assert(add_count==72)else $fatal(1,"direct ADD coverage missing");
    $display("MATH_DISPATCH_ALL_PASS count=%0d stall=%0d cycles=%0d first_stream_span=%0d",COUNT,stall_mode,cycles,first_stream_span);
    $finish;
  end
  initial begin #10000000;$fatal(1,"dispatch timeout sent=%0d received=%0d",sent,received);end
endmodule
