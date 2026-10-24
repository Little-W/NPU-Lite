// 下一score的weight已在同步RAM读口请求；独立ADD在当前PV期间准备有序分母和。
// 不含算术器；与主recipe共享math接口。已接受请求必须返回后才允许clear。
module npu_complex_pv_sum_prepare #(
  // 调用者证明clear与有效REQUEST互斥时，移除无用的跨模块组合取消路径。
  // 通用默认仍允许clear撤回未被接受的请求；两种配置均禁止清除WAIT中的事务。
  parameter bit CLEAR_EXCLUDES_REQUEST=1'b0
)(
  input logic clk_i,reset_n,clear_i,start_i,allow_request_i,
  input logic [31:0] weight_i,sum_i,
  output logic active_o,ready_o,
  output logic [31:0] weight_o,
  output logic req_valid_o,input logic req_ready_i,
  output logic [31:0] req_sum_o,req_weight_o,
  input logic rsp_valid_i,output logic rsp_ready_o,input logic [31:0] rsp_sum_i,
  output logic sum_valid_o,output logic [31:0] sum_o
);
  typedef enum logic [2:0] {IDLE,READ,REQUEST,WAIT,READY} state_t;
  state_t state_q;
  logic [31:0] weight_q,sum_q;
  assign active_o=state_q!=IDLE;
  assign ready_o=state_q==READY;
  assign weight_o=weight_q;
  assign req_valid_o=state_q==REQUEST && allow_request_i &&
      (CLEAR_EXCLUDES_REQUEST || !clear_i);
  assign req_sum_o=sum_q;assign req_weight_o=weight_q;
  assign rsp_ready_o=state_q==WAIT;
  assign sum_valid_o=rsp_valid_i && rsp_ready_o;
  assign sum_o=rsp_sum_i;
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)state_q<=IDLE;
    else if(clear_i)state_q<=IDLE;
    else case(state_q)
      IDLE:if(start_i)state_q<=READ;
      READ:state_q<=REQUEST;
      REQUEST:if(req_valid_o && req_ready_i)state_q<=WAIT;
      WAIT:if(rsp_valid_i)state_q<=READY;
      READY:begin end
      default:state_q<=IDLE;
    endcase
  end
  always_ff @(posedge clk_i)begin
    if(start_i && state_q==IDLE)sum_q<=sum_i;
    if(state_q==READ)weight_q<=weight_i;
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && clear_i)
    begin
      assert(state_q!=WAIT)else $fatal(1,"PV sum prepare cleared an accepted request");
      if(CLEAR_EXCLUDES_REQUEST)assert(!(state_q==REQUEST && allow_request_i))
        else $fatal(1,"PV sum owner violated exclusive clear/request contract");
    end
`endif
endmodule
