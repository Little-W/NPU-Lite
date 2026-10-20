`timescale 1ns/1ps
// 对照原有有符号整数公式，检查缩窄后的指数校验，包含全部 shift 二元组合。
module tb_npu_matrix_scale_validation;
  import npu_rtl_pkg::*;
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;
  group_requant_control_state_t base;
  group_requant_final_step_req_t final_req;
  group_requant_final_step_rsp_t final_rsp;
  group_requant_reduce_step_req_t reduce_req;
  group_requant_reduce_step_rsp_t reduce_rsp;
  npu_numeric_event_t event_out;
  int unsigned checks, rng;

  npu_matrix_group_requant_final_step u_final (
    .req_i(final_req), .base_i(base), .rsp_o(final_rsp));
  npu_matrix_group_requant_reduce_step u_reduce (
    .req_i(reduce_req), .base_i(base), .rsp_o(reduce_rsp));
  npu_matrix_group_requant_numeric_events u_events (
    .status_i(8'd0), .next_status_i(8'd0), .final_valid_i(1'b0),
    .active_i(1'b0), .saturated_i(1'b0),
    .profile_invalid_i(1'b0), .dynamic_invalid_i(1'b0),
    .reduce_check_i(1'b0), .final_check_i(1'b1),
    .activation_shift_i(final_req.activation_shift_q),
    .row_shift_i(final_req.row_shift_q), .output_shift_i(final_req.output_shift_q),
    .output_scale_i(final_req.output_scale_bits_q), .event_o(event_out));

  function automatic int unsigned next_random();
    rng = rng*32'd1664525+32'd1013904223;
    return rng;
  endfunction

  task automatic check(input int unsigned a, r, o, scale_bits);
    bit range_bad, final_bad;
    // 32-bit 的旧数学合同作为独立参考，不使用 DUT 的窄加法恒等式。
    range_bad = int'(a)+int'(r) > 126;
    final_bad = o > 126 || range_bad || scale_bits[31] ||
      scale_bits[30:23] == 0 || scale_bits[30:23] == 255 ||
      scale_bits[22:0] != 0 ||
      int'(scale_bits[30:23])-127 != int'(o)-int'(r)-int'(a);
    final_req.activation_shift_q = 8'(a);
    final_req.row_shift_q = 8'(r);
    final_req.output_shift_q = 8'(o);
    final_req.output_scale_bits_q = scale_bits;
    reduce_req.activation_shift_q = 8'(a);
    reduce_req.row_shift_q = 8'(r);
    #1;
    assert (event_out.invalid_scale == final_bad)
      else $fatal(1,"diagnostic mismatch a=%0d r=%0d o=%0d scale=%h",a,r,o,scale_bits);
    assert ((final_rsp.status_q == NPU_STATUS_BAD_DESC) == final_bad)
      else $fatal(1,"FINAL mismatch a=%0d r=%0d o=%0d scale=%h",a,r,o,scale_bits);
    assert ((reduce_rsp.status_q == NPU_STATUS_BAD_DESC) == range_bad)
      else $fatal(1,"REDUCE mismatch a=%0d r=%0d",a,r);
    checks++;
  endtask

  initial begin
    base = '0; final_req = '0; reduce_req = '0;
    final_req.state_q = FIN_CHECK;
    final_req.state_flags_q = M4TS_REDUCED;
    final_req.desc_total_tiles = 1;
    final_req.reduce_count_q = 1;
    final_req.desc_first = 1;
    reduce_req.state_q = RED_CHECK;
    reduce_req.desc_total_tiles = 1;
    reduce_req.accum_count_q = 1;
    reduce_req.desc_first = 1;
    reduce_req.desc_last = 1;
    rng = 32'h4d617472;
    // 合法范围内构造完全匹配的 2 次幂；范围外不能因加法回绕而被接受。
    for (int a=0; a<256; a++)
      for (int r=0; r<256; r++)
        check(a,r,126,32'((253-a-r)&255)<<23);
    // 随机 FP32 位模式几乎都是非法 scale，不能代替合法配置的全面检查。
    // 穷举合法 a+r<=126 和全部 output shift，指数始终处于 1..253。
    for (int a=0; a<=126; a++)
      for (int r=0; r<=126-a; r++)
        for (int o=0; o<=126; o++)
          check(a,r,o,32'(127+o-a-r)<<23);
    // 符号、非 2 次幂、次正规数、无穷和 NaN 必须保持旧拒绝行为。
    for (int sample=0; sample<262144; sample++) begin
      int unsigned a,r,o,scale_bits;
      a=next_random()>>24; r=next_random()>>24; o=next_random()>>24;
      scale_bits=next_random();
      check(a,r,o,scale_bits);
    end
    for (int exp=0; exp<256; exp++) begin
      check(0,0,126,32'(exp)<<23);
      check(0,0,126,(32'(exp)<<23)|32'h80000000);
      check(0,0,126,(32'(exp)<<23)|32'd1);
    end
    $display("TB_MATRIX_SCALE_VALIDATION_PASS checks=%0d",checks);
    $finish;
  end
endmodule
