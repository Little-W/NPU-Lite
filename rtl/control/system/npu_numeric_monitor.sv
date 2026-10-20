// 数值诊断寄存器：三类事件分别保持标志、饱和计数和首条命令身份。
// 软件 W1C 同时清除该类别的三项状态；同拍新事件优先，清除后从新事件计数。
// 该旁带不影响任务完成状态，不因合法饱和产生 NUMERIC_EXCEPTION。
module npu_numeric_monitor (
  input logic clk_i,
  input logic reset_n,
  input npu_rtl_pkg::npu_numeric_event_t event_i,
  input logic [2:0] clear_i,
  output logic [2:0] status_o,
  output logic [2:0][31:0] count_o,
  output logic [2:0][15:0] first_command_o
);
  logic [2:0][4:0] increment;
  logic [2:0][32:0] next_count;
  // bit0=饱和输出元素数；bit1=内部范围错误次数；bit2=非法量化参数次数。
  assign increment[0] = event_i.saturations;
  assign increment[1] = {4'd0,event_i.overflow};
  assign increment[2] = {4'd0,event_i.invalid_scale};
  for (genvar category=0; category<3; category++) begin : g_category
    assign next_count[category] =
      {1'b0,(clear_i[category] ? 32'd0 : count_o[category])} +
      {28'd0,increment[category]};
    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        status_o[category] <= 1'b0;
        count_o[category] <= '0;
        first_command_o[category] <= '0;
      end else begin
        if (clear_i[category]) begin
          status_o[category] <= 1'b0;
          count_o[category] <= '0;
          first_command_o[category] <= '0;
        end
        if (increment[category] != 0) begin
          status_o[category] <= 1'b1;
          // 32-bit 饱和计数避免长测量时回绕成零。
          count_o[category] <= next_count[category][32]
            ? 32'hffff_ffff : next_count[category][31:0];
          if (!status_o[category] || clear_i[category])
            first_command_o[category] <= {event_i.engine,event_i.command_id};
        end
      end
    end
  end
endmodule
