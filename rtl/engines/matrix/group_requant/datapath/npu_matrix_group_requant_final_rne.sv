/* Three-stage ties-to-even normalization for the exact signed95 GROUP_REQUANT product.
 * Stage 1 applies the low-nibble shift and captures guard/sticky.  Stage 2
 * selects only the 16-bit quotient at 16-bit boundaries and records upper
 * overflow separately, avoiding a second 95-bit barrel shifter.  Stage 3
 * performs the single RNE and INT16 saturation. */
module npu_matrix_group_requant_final_rne #(parameter bit PIPELINED=1'b0) (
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
  logic [94:0] stage1_q;
  logic [15:0] quotient_q;
  logic low_guard_q, low_sticky_q, guard_q, sticky_q, upper_nonzero_q;
  logic [94:0] start_magnitude, start_stage1;
  logic start_guard, start_sticky;
  logic [15:0] stage2_quotient;
  logic stage2_guard, stage2_sticky, stage2_upper_nonzero;
  logic [5:0] stage1_chunk_nonzero;
  logic [3:0] stage1_low_prefix;
  logic [5:1] stage1_high_suffix;
  logic round_up;
  logic [16:0] rounded_magnitude;

  logic round_sign_q;
  wire result_sign=PIPELINED ? round_sign_q : sign_q;
  assign ready_o = PIPELINED || (stage_q == 0 && !result_valid_o);
  assign start_magnitude = raw_i[94] ? (~raw_i+1'b1) : raw_i;
  assign start_stage1 = start_magnitude >> output_shift_i[3:0];

  assign stage1_chunk_nonzero[0] = |stage1_q[15:0];
  assign stage1_chunk_nonzero[1] = |stage1_q[31:16];
  assign stage1_chunk_nonzero[2] = |stage1_q[47:32];
  assign stage1_chunk_nonzero[3] = |stage1_q[63:48];
  assign stage1_chunk_nonzero[4] = |stage1_q[79:64];
  assign stage1_chunk_nonzero[5] = |stage1_q[94:80];
  assign stage1_low_prefix[0] = stage1_chunk_nonzero[0];
  assign stage1_low_prefix[1] = stage1_low_prefix[0] |
                                stage1_chunk_nonzero[1];
  assign stage1_low_prefix[2] = stage1_low_prefix[1] |
                                stage1_chunk_nonzero[2];
  assign stage1_low_prefix[3] = stage1_low_prefix[2] |
                                stage1_chunk_nonzero[3];
  assign stage1_high_suffix[5] = stage1_chunk_nonzero[5];
  assign stage1_high_suffix[4] = stage1_high_suffix[5] |
                                 stage1_chunk_nonzero[4];
  assign stage1_high_suffix[3] = stage1_high_suffix[4] |
                                 stage1_chunk_nonzero[3];
  assign stage1_high_suffix[2] = stage1_high_suffix[3] |
                                 stage1_chunk_nonzero[2];
  assign stage1_high_suffix[1] = stage1_high_suffix[2] |
                                 stage1_chunk_nonzero[1];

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
    stage2_quotient = 16'd0;
    stage2_guard = 1'b0;
    stage2_sticky = 1'b0;
    stage2_upper_nonzero = 1'b0;
    case (high_shift_q)
      4'd0: begin
        stage2_quotient = stage1_q[15:0];
        stage2_guard = low_guard_q;
        stage2_sticky = low_sticky_q;
        stage2_upper_nonzero = stage1_high_suffix[1];
      end
      4'd1: begin
        stage2_quotient = stage1_q[31:16];
        stage2_guard = stage1_q[15];
        stage2_sticky = (|stage1_q[14:0]) | low_guard_q | low_sticky_q;
        stage2_upper_nonzero = stage1_high_suffix[2];
      end
      4'd2: begin
        stage2_quotient = stage1_q[47:32];
        stage2_guard = stage1_q[31];
        stage2_sticky = stage1_low_prefix[0] |
          (|stage1_q[30:16]) | low_guard_q | low_sticky_q;
        stage2_upper_nonzero = stage1_high_suffix[3];
      end
      4'd3: begin
        stage2_quotient = stage1_q[63:48];
        stage2_guard = stage1_q[47];
        stage2_sticky = stage1_low_prefix[1] |
          (|stage1_q[46:32]) | low_guard_q | low_sticky_q;
        stage2_upper_nonzero = stage1_high_suffix[4];
      end
      4'd4: begin
        stage2_quotient = stage1_q[79:64];
        stage2_guard = stage1_q[63];
        stage2_sticky = stage1_low_prefix[2] |
          (|stage1_q[62:48]) | low_guard_q | low_sticky_q;
        stage2_upper_nonzero = stage1_chunk_nonzero[5];
      end
      4'd5: begin
        stage2_quotient = {1'b0,stage1_q[94:80]};
        stage2_guard = stage1_q[79];
        stage2_sticky = stage1_low_prefix[3] |
          (|stage1_q[78:64]) | low_guard_q | low_sticky_q;
      end
      default: begin
        /* Shift >= 96: a signed95 magnitude is strictly below one half. */
      end
    endcase
  end

  assign round_up = guard_q && (sticky_q || quotient_q[0]);
  assign rounded_magnitude = {1'b0,quotient_q}+{16'd0,round_up};
  wire result_saturated = upper_nonzero_q || rounded_magnitude[16] ||
    (!result_sign && rounded_magnitude[15:0] > 16'd32767) ||
    (result_sign && rounded_magnitude[15:0] > 16'd32768);

  generate if(PIPELINED)begin : g_stream
    logic valid1_q,valid2_q;
    always_ff @(posedge clk_i or negedge reset_n)begin
      if(!reset_n)begin
        valid1_q<=0;valid2_q<=0;result_valid_o<=0;
        sign_q<=0;round_sign_q<=0;high_shift_q<=0;stage1_q<=0;
        quotient_q<=0;low_guard_q<=0;low_sticky_q<=0;
        upper_nonzero_q<=0;guard_q<=0;sticky_q<=0;
        code_o<=0;saturated_o<=0;overflow_o<=0;
      end else begin
        valid1_q<=start_i;valid2_q<=valid1_q;result_valid_o<=valid2_q;
        if(start_i)begin
          sign_q<=raw_i[94];high_shift_q<=output_shift_i[7:4];
          stage1_q<=start_stage1;low_guard_q<=start_guard;low_sticky_q<=start_sticky;
        end
        if(valid1_q)begin
          round_sign_q<=sign_q;quotient_q<=stage2_quotient;
          guard_q<=stage2_guard;sticky_q<=stage2_sticky;upper_nonzero_q<=stage2_upper_nonzero;
        end
        saturated_o<=0;
        if(valid2_q)begin
          overflow_o<=0;saturated_o<=result_saturated;
          if(result_saturated)code_o<=result_sign ? -16'sd32768 : 16'sd32767;
          else if(result_sign)code_o<=-$signed(rounded_magnitude[15:0]);
          else code_o<=$signed(rounded_magnitude[15:0]);
        end
      end
    end
  end else begin : g_single
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      stage_q <= 0;
      sign_q <= 0;
      high_shift_q <= 0;
      stage1_q <= 0;
      quotient_q <= 0;
      low_guard_q <= 0;
      low_sticky_q <= 0;
      upper_nonzero_q <= 1'b0;
      guard_q <= 0;
      sticky_q <= 0;
      result_valid_o <= 0;
      code_o <= 0;
      saturated_o <= 0;
      overflow_o <= 0;
    end else begin
      if (result_valid_o)
        result_valid_o <= 1'b0;
      saturated_o <= 1'b0;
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
        upper_nonzero_q <= stage2_upper_nonzero;
        stage_q <= 2;
      end else if (stage_q == 2) begin
        result_valid_o <= 1'b1;
        stage_q <= 0;
        overflow_o <= 1'b0;
        saturated_o <= result_saturated;
        if (result_saturated)
          code_o <= sign_q ? -16'sd32768 : 16'sd32767;
        else if (sign_q)
          code_o <= -$signed(rounded_magnitude[15:0]);
        else
          code_o <= $signed(rounded_magnitude[15:0]);
      end
    end
  end
  end endgenerate
endmodule
