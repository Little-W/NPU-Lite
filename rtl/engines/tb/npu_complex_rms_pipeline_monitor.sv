// 统计缓存到量化的有效传输与可接受周期；外部反压单独统计，不从原始跨度中隐去。
module npu_complex_rms_pipeline_monitor(
 input wire clk_i,reset_n,task_start,
 input wire [12:0] length_q,group_count_q,
 input wire p2_product_valid_q,p2_codes_ready,
 input wire [12:0] p2_product_group_q,
 input wire pass_write_candidate,pass_read_candidate,l1_response_fire,tag_m_valid,tag_is_write,
 input wire code_valid_q,code_stage_ready,
 input wire [12:0] code_group_q,
 input wire cache_read_req
);
 integer cycle=0,first_cycle=-1,last_cycle,consumed=0,stalled=0,requests=0;
 integer cache_first=-1;
 always @(posedge clk_i)begin
   cycle=cycle+1;
   if(!reset_n || task_start)begin
     first_cycle=-1;consumed=0;stalled=0;requests=0;cache_first=-1;
   end else begin
     if(pass_write_candidate && pass_read_candidate)
       $fatal(1,"RMS read/write phases must be mutually exclusive");
     // First cache request begins Pass 2; no outstanding Pass 1 read may remain.
     if((requests>0 || cache_read_req) && l1_response_fire && tag_m_valid && !tag_is_write)
       $fatal(1,"RMS unexpected L1 read response in cache-only second pass");
     if(cache_read_req)begin
       if(cache_first<0)cache_first=cycle;
       requests=requests+1;
     end
     if(code_valid_q && code_stage_ready && code_group_q+1==group_count_q)begin
       $display("RMS_QUANT_FULL_PIPELINE length=%0d cycles=%0d useful_util_percent=%0.3f",length_q,
         cycle-cache_first+1,100.0*length_q/(4*(cycle-cache_first+1)));
       // 包含 RAM 同步读及计算流水的填充/排空；外部停顿时不伪称达到任务利用率。
       if(length_q>=512 && !$test$plusargs("stall") &&
          int'(length_q)*100 < 4*(cycle-cache_first+1)*95)
         $fatal(1,"RMS complete quant pipeline utilization below 95 percent");
     end
     if(first_cycle>=0 && !p2_codes_ready)stalled=stalled+1;
     if(p2_product_valid_q && p2_codes_ready)begin
       if(first_cycle<0)first_cycle=cycle;
       consumed=consumed+1;
       if(p2_product_group_q+1==group_count_q)begin
         last_cycle=cycle;
         $display("RMS_CACHE_PIPELINE length=%0d groups=%0d requests=%0d span=%0d stalls=%0d available=%0d duty_percent=%0.3f ready_util_percent=%0.3f",length_q,consumed,requests,
           last_cycle-first_cycle+1,stalled,last_cycle-first_cycle+1-stalled,
           100.0*consumed/(last_cycle-first_cycle+1),
           100.0*consumed/(last_cycle-first_cycle+1-stalled));
         if(length_q>=128 && consumed*100<(last_cycle-first_cycle+1-stalled)*95)
           $fatal(1,"RMS internal cache supply utilization below 95 percent");
       end
     end
   end
 end
endmodule
bind npu_complex_rms_a8_stream npu_complex_rms_pipeline_monitor u_pipeline_monitor(.*);
