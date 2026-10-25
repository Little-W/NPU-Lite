// 仿真专用任务服务时间采样，不进入硬件源表。每种形状仅输出有限条，避免逐指令巨量log。
// 统计接受到完成握手，包含引擎内部L1等待；不包含接收前的调度/descriptor等待。
module npu_task_cost_monitor #(
  parameter integer ENGINE=1,SAMPLES_PER_SHAPE=8
)(
  input logic clk_i,reset_n,
  input npu_engine_pkg::npu_engine_task_req_t task_i,
  input logic task_ready_i,
  input npu_engine_pkg::npu_engine_task_done_t done_i,
  input logic done_ready_i
);
  longint unsigned cycle_q,start_q;
  logic active_q;
  logic [2047:0] shape,shape_q;
  logic [7:0] opcode_q;
  logic [11:0] command_q;
  integer counts[string];
  string key;
  // 地址仅保留低7位，区分非对齐/bank起点；模型数值/scale不形成新的形状。
  // Python task_cost_key使用相同字段掩码；新增描述符字段时两端必须同步扩展。
  always_comb begin
    shape='0;
    shape[7:0]=task_i.descriptor[7:0];
    shape[64+:7]=task_i.descriptor[64+:7];
    shape[128+:7]=task_i.descriptor[128+:7];
    shape[192+:7]=task_i.descriptor[192+:7];
    shape[256+:7]=task_i.descriptor[256+:7];
    shape[448+:32]=task_i.descriptor[448+:32];
    shape[512+:256]=task_i.descriptor[512+:256];
    if(ENGINE==1)begin
      shape['h60*8+:160]=task_i.descriptor['h60*8+:160];
      shape['h78*8+:160]=task_i.descriptor['h78*8+:160];
      shape['ha8*8+:64]=task_i.descriptor['ha8*8+:64];
    end else if(ENGINE==2 && task_i.opcode==8'h47)begin
      shape['h50*8+:32]='0; // tile序号不改变服务形状；first/last仍保留。
      shape['hc4*8+:32]=task_i.descriptor['hc4*8+:32];
    end else if(ENGINE==2)begin
      // 现有宽入口仍严格比较header；零/非零user_tag可能选择不同执行路径。
      shape['h3c*8]=|task_i.descriptor['h3c*8+:32];
    end else if(ENGINE==4)begin
      shape['h9c*8+:32]=task_i.descriptor['h9c*8+:32];
      shape['hac*8+:16]=task_i.descriptor['hac*8+:16];
    end
  end
  always @(posedge clk_i)begin
    if(!reset_n)begin
      cycle_q=0;start_q=0;active_q=0;counts.delete();
      opcode_q=0;command_q=0;shape_q=0;
    end else begin
      cycle_q++;
      // 同拍完成旧任务和接收新任务时，先统计旧载荷，再覆盖采样寄存。
      if(done_i.valid && done_ready_i)begin
        assert(active_q)else $fatal(1,"cost monitor completion without acceptance");
        key=$sformatf("%02x:%0512x",opcode_q,shape_q);
        if(!counts.exists(key))counts[key]=0;
        if(counts[key]<SAMPLES_PER_SHAPE && done_i.status==0)
          $display("SOC_TASK_COST key_version=2 engine=%0d opcode=%0d shape=%0512x cycles=%0d start=%0d end=%0d id=%0d status=%0d",
            ENGINE,opcode_q,shape_q,cycle_q-start_q,start_q,cycle_q,command_q,done_i.status);
        if(done_i.status==0)counts[key]++;
        active_q=0;
      end
      if(task_i.valid && task_ready_i)begin
        assert(!active_q)else $fatal(1,"cost monitor engine accepted two tasks");
        active_q=1;start_q=cycle_q;opcode_q=task_i.opcode;
        command_q=task_i.command_id;shape_q=shape;
      end
    end
  end
endmodule
