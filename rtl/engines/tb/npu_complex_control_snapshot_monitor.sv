// 测试专用：检查缓存比较和功能预解码的寄存快照，不进入综合源清单。
module npu_complex_control_snapshot_monitor (
  input logic clk_i, reset_n, qact_i, match_i,
  input npu_complex_controller_pkg::state_t state_i,
  input logic [0:6][31:0] keys_i,
  input logic [0:15][31:0] params_i,
  input logic [3:0] flags_i,
  input logic [31:0] function_i
);
  import npu_complex_controller_pkg::*;
  logic [6:0] direct_match;
  integer cache_checks = 0, function_checks = 0;
  wire [3:0] expected_flags = {function_i == 32'd20, function_i == 32'd9,
                               function_i == 32'd7, function_i == 32'd6};
  for (genvar word = 0; word < 7; word++)
    assign direct_match[word] = keys_i[word] == params_i[word];
  always @(posedge clk_i) if (reset_n) begin
    // 装载期间快照可滞后一拍；只有实际消费匹配结果时才要求等价。
    if (qact_i && (state_i == ST_QPARAM_ACT_CACHE || state_i == ST_COMPUTE)) begin
      if (match_i !== (&direct_match))
        $fatal(1, "stale QACT cache snapshot state=%0d", state_i);
      cache_checks++;
    end
    if (state_i == ST_COMPUTE || state_i == ST_STAT_FINISH) begin
      if (flags_i !== expected_flags)
        $fatal(1, "stale function snapshot state=%0d", state_i);
      function_checks++;
    end
  end
  final $display("COMPLEX_CONTROL_SNAPSHOT cache_checks=%0d function_checks=%0d",
                 cache_checks, function_checks);
endmodule
bind npu_complex_controller npu_complex_control_snapshot_monitor snapshot_check (
  .clk_i(clk_i), .reset_n(reset_n), .qact_i(qact_mode),
  .match_i(qact_lut_cache_key_matches), .state_i(control_q.state_q),
  .keys_i(control_q.qact_lut_cache_key_q), .params_i(control_q.qparam_q),
  .flags_i({compute_function_q == 5'd20, compute_function_q == 5'd9,
 compute_function_q == 5'd7, compute_function_q == 5'd6}), .function_i(desc_fields.function_mode)
);
