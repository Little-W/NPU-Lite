`timescale 1ns/1ps

module tb_npu_matrix_group_requant_scale_align;
  import npu_matrix_group_requant_scale_align_pkg::*;

  npu_matrix_group_requant_scale_align_req_t req;
  npu_matrix_group_requant_scale_align_rsp_t rsp;

  npu_matrix_group_requant_scale_align dut (.req_i(req), .rsp_o(rsp));

  task automatic check(input logic condition, input string message);
    if (!condition) $fatal(1, "GROUP_REQUANT scale-align: %s", message);
  endtask

  initial begin
    req = '0;
    req.acc_mode = 1'b1;
    req.acc_operand = -80'sd3;
    req.acc_amount = 4'd2;
    #1;
    check(rsp.shifted == -80'sd12, "accumulator shared shift");

    req = '0;
    req.tile_max_prep = 1'b1;
    req.tile_operand = 64'd5;
    req.tile_amount = 4'd3;
    req.wide_data = 64'hffff_ffff_ffff_fffd;
    #1;
    check(rsp.input_magnitude == 64'd3, "signed input magnitude");
    check(rsp.tile_magnitude == 64'd40 && !rsp.tile_overflow,
          "tile max alignment");

    req.tile_operand = 64'h8000_0000_0000_0000;
    req.tile_amount = 4'd1;
    #1;
    check(rsp.tile_overflow, "tile left-shift overflow");

    req = '0;
    req.final_align = 1'b1;
    req.wide_data = -64'sd3;
    req.common_shift = 8'd4;
    req.row_shift = 8'd6;
    #1;
    check(rsp.final_value == -64'sd12 && !rsp.final_overflow,
          "final signed alignment");

    req.common_shift = 8'd7;
    #1;
    check(rsp.final_overflow, "final negative shift range check");

    req = '0;
    req.output_shift = 8'd20;
    req.global_shift = 8'd4;
    req.activation_shift = 8'd3;
    #1;
    check(rsp.output_exponent == 11'sd13, "output exponent");
    check(rsp.output_scale == 32'h4600_0000, "output scale encoding");

    $display("tb_npu_matrix_group_requant_scale_align PASS");
    $finish;
  end
endmodule
