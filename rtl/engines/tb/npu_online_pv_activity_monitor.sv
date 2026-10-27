// 仿真专用：以真实发射/退休测量PV反馈，不增加生产端口、寄存器或算术单元。
// 每种形状仅输出有限样本；窗口包含RAW、供给和反压空拍，不能当成FMA标称II。
module npu_online_pv_activity_monitor #(
  parameter int LANES=8,SAMPLES_PER_SHAPE=8,
  localparam int SLOT_BITS=6-$clog2(LANES),SLOTS=64/LANES
)(
  input logic clk_i,reset_n,
  input logic task_valid_i,task_ready_i,done_valid_i,done_ready_i,
  input logic [1:0] mode_i,input logic [7:0] length_i,valid_length_i,
  input logic int16_i,input logic [7:0] status_i,
  input logic issue_i,retire_i,raw_wait_i,input_stall_i,
  input logic [SLOT_BITS-1:0] issue_slot_i,retire_slot_i
);
  longint unsigned cycle_q,start_q,first_q,last_q,issues_q,retired_q;
  longint unsigned raw_wait_q,input_stall_q,latency_sum_q,min_latency_q,max_latency_q;
  longint unsigned issued_at_q[SLOTS];
  bit active_q,started_q,slot_active_q[SLOTS];
  integer samples[string];
  string key;
  longint unsigned latency;
  always @(posedge clk_i)begin
    if(!reset_n)begin
      cycle_q=0;active_q=0;started_q=0;issues_q=0;retired_q=0;
      start_q=0;first_q=0;last_q=0;raw_wait_q=0;input_stall_q=0;
      latency_sum_q=0;min_latency_q='1;max_latency_q=0;samples.delete();
      for(integer slot=0;slot<SLOTS;slot++)begin slot_active_q[slot]=0;issued_at_q[slot]=0;end
    end else begin
      cycle_q++;
      if(active_q)begin
        if(raw_wait_i)raw_wait_q++;
        if(input_stall_i)input_stall_q++;
        // 同拍退休旧值并重发同slot时，先读旧时间，再登记新的占用。
        if(retire_i)begin
          assert(slot_active_q[retire_slot_i])else $fatal(1,"PV monitor retire without issue");
          latency=cycle_q-issued_at_q[retire_slot_i];
          latency_sum_q+=latency;
          if(latency<min_latency_q)min_latency_q=latency;
          if(latency>max_latency_q)max_latency_q=latency;
          slot_active_q[retire_slot_i]=0;last_q=cycle_q;retired_q++;
        end
        if(issue_i)begin
          assert(!slot_active_q[issue_slot_i])else $fatal(1,"PV monitor overwrite pending numerator");
          if(!started_q)begin first_q=cycle_q;started_q=1;end
          slot_active_q[issue_slot_i]=1;issued_at_q[issue_slot_i]=cycle_q;issues_q++;
        end
      end
      if(done_valid_i && done_ready_i)begin
        assert(active_q && issues_q==retired_q)else $fatal(1,"PV monitor incomplete task drain");
        key=$sformatf("%0d:%0d:%0d:%0d",mode_i,length_i,valid_length_i,int16_i);
        if(!samples.exists(key))samples[key]=0;
        if(samples[key]<SAMPLES_PER_SHAPE)
          $display("ONLINE_PV_ACTIVITY lanes=%0d mode=%0d length=%0d valid=%0d int16=%0d status=%0d task_cycles=%0d issue_cycles=%0d retired=%0d vector_window=%0d raw_wait=%0d input_stall=%0d feedback_min=%0d feedback_max=%0d feedback_sum=%0d",
            LANES,mode_i,length_i,valid_length_i,int16_i,status_i,cycle_q-start_q,
            issues_q,retired_q,started_q ? last_q-first_q+1 : 0,raw_wait_q,input_stall_q,
            retired_q!=0 ? min_latency_q : 0,max_latency_q,latency_sum_q);
        samples[key]++;active_q=0;
      end
      if(task_valid_i && task_ready_i)begin
        assert(!active_q)else $fatal(1,"PV monitor accepted two tasks");
        active_q=1;started_q=0;start_q=cycle_q;first_q=0;last_q=0;issues_q=0;retired_q=0;
        raw_wait_q=0;input_stall_q=0;latency_sum_q=0;min_latency_q='1;max_latency_q=0;
        for(integer slot=0;slot<SLOTS;slot++)slot_active_q[slot]=0;
      end
    end
  end
endmodule
