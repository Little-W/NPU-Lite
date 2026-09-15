/* Three-stage ties-to-even normalization for the exact signed95 MQR4 product.
 * The right shift is split into low-nibble and 16-bit-granularity stages so a
 * 95-bit barrel shifter and rounding compare never occupy one clock path. */
module npu_matrix_mqr4_final_rne (
  input  logic               clk_i,
  input  logic               reset_n,
  input  logic               start_i,
  input  logic signed [94:0] raw_i,
  input  logic [7:0]         output_shift_i,
  output logic               ready_o,
  output logic               result_valid_o,
  output logic signed [15:0] code_o,
  output logic               saturated_o,
  output logic               overflow_o
);
  logic [1:0] stage_q;
  logic sign_q;
  logic [3:0] high_shift_q;
  logic [94:0] stage1_q, quotient_q;
  logic low_guard_q, low_sticky_q, guard_q, sticky_q;
  logic [94:0] start_magnitude, start_stage1;
  logic start_guard, start_sticky;
  logic [94:0] stage2_quotient;
  logic stage2_guard, stage2_sticky;
  logic round_up;
  logic [95:0] rounded_magnitude;

  assign ready_o = stage_q == 0 && !result_valid_o;
  assign start_magnitude = raw_i[94] ? (~raw_i+1'b1) : raw_i;
  assign start_stage1 = start_magnitude >> output_shift_i[3:0];

  always @* begin
    start_guard = 1'b0;
    start_sticky = 1'b0;
    case (output_shift_i[3:0])
      4'd1: start_guard = start_magnitude[0];
      4'd2: begin start_guard=start_magnitude[1]; start_sticky=|start_magnitude[0:0]; end
      4'd3: begin start_guard=start_magnitude[2]; start_sticky=|start_magnitude[1:0]; end
      4'd4: begin start_guard=start_magnitude[3]; start_sticky=|start_magnitude[2:0]; end
      4'd5: begin start_guard=start_magnitude[4]; start_sticky=|start_magnitude[3:0]; end
      4'd6: begin start_guard=start_magnitude[5]; start_sticky=|start_magnitude[4:0]; end
      4'd7: begin start_guard=start_magnitude[6]; start_sticky=|start_magnitude[5:0]; end
      4'd8: begin start_guard=start_magnitude[7]; start_sticky=|start_magnitude[6:0]; end
      4'd9: begin start_guard=start_magnitude[8]; start_sticky=|start_magnitude[7:0]; end
      4'd10: begin start_guard=start_magnitude[9]; start_sticky=|start_magnitude[8:0]; end
      4'd11: begin start_guard=start_magnitude[10]; start_sticky=|start_magnitude[9:0]; end
      4'd12: begin start_guard=start_magnitude[11]; start_sticky=|start_magnitude[10:0]; end
      4'd13: begin start_guard=start_magnitude[12]; start_sticky=|start_magnitude[11:0]; end
      4'd14: begin start_guard=start_magnitude[13]; start_sticky=|start_magnitude[12:0]; end
      4'd15: begin start_guard=start_magnitude[14]; start_sticky=|start_magnitude[13:0]; end
      default: begin start_guard=1'b0; start_sticky=1'b0; end
    endcase
  end

  always @* begin
    stage2_quotient = stage1_q;
    stage2_guard = low_guard_q;
    stage2_sticky = low_sticky_q;
    case (high_shift_q)
      4'd0: begin end
      4'd1: begin
        stage2_quotient=stage1_q>>16; stage2_guard=stage1_q[15];
        stage2_sticky=|stage1_q[14:0] | low_guard_q | low_sticky_q;
      end
      4'd2: begin
        stage2_quotient=stage1_q>>32; stage2_guard=stage1_q[31];
        stage2_sticky=|stage1_q[30:0] | low_guard_q | low_sticky_q;
      end
      4'd3: begin
        stage2_quotient=stage1_q>>48; stage2_guard=stage1_q[47];
        stage2_sticky=|stage1_q[46:0] | low_guard_q | low_sticky_q;
      end
      4'd4: begin
        stage2_quotient=stage1_q>>64; stage2_guard=stage1_q[63];
        stage2_sticky=|stage1_q[62:0] | low_guard_q | low_sticky_q;
      end
      4'd5: begin
        stage2_quotient=stage1_q>>80; stage2_guard=stage1_q[79];
        stage2_sticky=|stage1_q[78:0] | low_guard_q | low_sticky_q;
      end
      default: begin
        stage2_quotient='0; stage2_guard=1'b0;
        stage2_sticky=|stage1_q | low_guard_q | low_sticky_q;
      end
    endcase
  end

  assign round_up = guard_q && (sticky_q || quotient_q[0]);
  assign rounded_magnitude = {1'b0,quotient_q}+{95'd0,round_up};

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      stage_q <= 0;
      sign_q <= 0;
      high_shift_q <= 0;
      stage1_q <= 0;
      quotient_q <= 0;
      low_guard_q <= 0;
      low_sticky_q <= 0;
      guard_q <= 0;
      sticky_q <= 0;
      result_valid_o <= 0;
      code_o <= 0;
      saturated_o <= 0;
      overflow_o <= 0;
    end else begin
      if (result_valid_o)
        result_valid_o <= 1'b0;
      if (start_i && ready_o) begin
        sign_q <= raw_i[94];
        high_shift_q <= output_shift_i[7:4];
        stage1_q <= start_stage1;
        low_guard_q <= start_guard;
        low_sticky_q <= start_sticky;
        stage_q <= 1;
      end else if (stage_q == 1) begin
        quotient_q <= stage2_quotient;
        guard_q <= stage2_guard;
        sticky_q <= stage2_sticky;
        stage_q <= 2;
      end else if (stage_q == 2) begin
        result_valid_o <= 1'b1;
        stage_q <= 0;
        overflow_o <= 1'b0;
        saturated_o <= (!sign_q && rounded_magnitude > 96'd32767) ||
                       (sign_q && rounded_magnitude > 96'd32768);
        if ((!sign_q && rounded_magnitude > 96'd32767) ||
            (sign_q && rounded_magnitude > 96'd32768))
          code_o <= sign_q ? -16'sd32768 : 16'sd32767;
        else if (sign_q)
          code_o <= -$signed(rounded_magnitude[15:0]);
        else
          code_o <= $signed(rounded_magnitude[15:0]);
      end
    end
  end
endmodule
