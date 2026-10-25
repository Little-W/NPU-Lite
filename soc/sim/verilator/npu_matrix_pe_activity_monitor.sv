// 仿真专用逐拍PE活动分类；不进入可综合RTL，不将等待周期伪装成乘加利用率。
module npu_matrix_pe_activity_monitor #(
  parameter integer PE_COUNT=128, REPORT_CYCLES=1000000
)(
  input logic clk_i,reset_n,
  input logic window_i,physical_step_i,parallel_mode_i,tile_mode_i,
  input logic [7:0] active_pe_i,
  input logic [1:0] dtype_i,
  input logic w4_i,w6_i
);
  import npu_engine_pkg::*;
  longint unsigned cycles_q,windows_q,physical_q,slots_q;
  longint unsigned steps_q[9],slots_by_mode_q[9];
  integer report_left_q,mode;
  always_comb begin
    if(parallel_mode_i) begin
      if(!tile_mode_i)mode=0;
      else if(w4_i)mode=1;
      else if(dtype_i==NPU_DTYPE_INT8)mode=2;
      else mode=3;
    end else if(w4_i)mode=4;
    else if(w6_i)mode=5;
    else if(dtype_i==NPU_DTYPE_INT8)mode=6;
    else if(dtype_i==NPU_DTYPE_INT16)mode=7;
    else mode=8;
  end
  always @(posedge clk_i) begin
    if(!reset_n)begin
      cycles_q=0;windows_q=0;physical_q=0;slots_q=0;report_left_q=REPORT_CYCLES;
      for(integer i=0;i<9;i++)begin steps_q[i]=0;slots_by_mode_q[i]=0;end
    end else begin
      cycles_q++;
      if(window_i)windows_q++;
      if(physical_step_i)begin
        physical_q++;slots_q+=64'(active_pe_i);
        steps_q[mode]++;slots_by_mode_q[mode]+=64'(active_pe_i);
      end
      report_left_q--;
      if(report_left_q==0)begin
        report_left_q=REPORT_CYCLES;
        $display("SOC_MATRIX_PE_ACTIVITY cycles=%0d pe_count=%0d window_cycles=%0d physical_cycles=%0d active_slots=%0d group_steps=%0d group_slots=%0d tile_w4_steps=%0d tile_w4_slots=%0d tile_w8_steps=%0d tile_w8_slots=%0d tile_i16_steps=%0d tile_i16_slots=%0d legacy_w4_steps=%0d legacy_w4_slots=%0d legacy_w6_steps=%0d legacy_w6_slots=%0d legacy_w8_steps=%0d legacy_w8_slots=%0d legacy_i16_steps=%0d legacy_i16_slots=%0d other_steps=%0d other_slots=%0d",
          cycles_q,PE_COUNT,windows_q,physical_q,slots_q,
          steps_q[0],slots_by_mode_q[0],steps_q[1],slots_by_mode_q[1],
          steps_q[2],slots_by_mode_q[2],steps_q[3],slots_by_mode_q[3],
          steps_q[4],slots_by_mode_q[4],steps_q[5],slots_by_mode_q[5],
          steps_q[6],slots_by_mode_q[6],steps_q[7],slots_by_mode_q[7],steps_q[8],slots_by_mode_q[8]);
      end
    end
  end
endmodule
