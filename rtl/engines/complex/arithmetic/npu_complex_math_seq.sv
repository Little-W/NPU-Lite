/*
 * Shared sequential FP32 math engine for the NPU Complex Engine.
 *
 * A request executes one elementary or composite operation.  Composite
 * functions use micro-operations issued to the Complex Engine's shared FP32
 * add and multiply pipelines.
 * The response is held until accepted.
 */
module npu_complex_math_seq #(
  // 保留原微程序作差分参考；正式EXP使用同近似、逐步RNE的有效流。
  parameter bit ENABLE_EXP_PIPELINE=1'b1,
  parameter bit EXTERNAL_EXP_PIPELINE=1'b0
) (
  input  logic        clk_i,
  input  logic        reset_n,

  input  logic        req_valid_i,
  output logic        req_ready_o,
  input  logic [3:0]  operation_i,
  input  logic [31:0] operand0_i,
  input  logic [31:0] operand1_i,

  output logic        rsp_valid_o,
  input  logic        rsp_ready_i,
  output logic [31:0] result_o,

  output logic        alu_req_valid_o,
  input  logic        alu_req_ready_i,
  output logic [1:0]  alu_operation_o,
  output logic [31:0] alu_operand0_o,
  output logic [31:0] alu_operand1_o,
  input  logic        alu_rsp_valid_i,
  output logic        alu_rsp_ready_o,
  input  logic [31:0] alu_rsp_result_i,
  // 可由上一级调度器共享同一EXP流水；普通独立实例仍使用内置流水。
  output logic exp_req_valid_o, input logic exp_req_ready_i,
  output logic [31:0] exp_operand_o,
  input logic exp_rsp_valid_i, output logic exp_rsp_ready_o,
  input logic [31:0] exp_result_i
);

  import npu_engine_pkg::*;

  import npu_complex_math_seq_pkg::*;

  state_t state_q;
  state_t alu_resume_q;
  state_t return_stack_q [0:3];
  logic [2:0] return_sp_q;

  logic [31:0] result_q;
  logic [31:0] root_x_q;
  logic [31:0] root_y_q;
  logic [31:0] x_q;
  logic [31:0] temp_q;
  logic [31:0] work0_q;
  logic [31:0] work1_q;
  logic [31:0] work2_q;
  logic [31:0] mantissa_q;
  logic [31:0] estimate_q;
  logic [31:0] recip_magnitude_q;
  logic [31:0] polynomial_q;
  logic [31:0] reduced_q;
  logic signed [10:0] exponent_q;
  logic round_sign_q;
  logic [7:0] round_biased_exponent_q;
  logic [23:0] round_significand_q;
  logic [6:0] round_quotient_q;
  logic [23:0] round_remainder_q;
  logic [23:0] round_halfway_q;
  logic [6:0] round_magnitude_q;
  logic [2:0] iteration_q;
  logic function_sign_q;
  logic recip_sign_q;

  logic [31:0] scale_value_q;
  logic signed [10:0] scale_remaining_q;
  logic scale_final_q;
  logic [1:0] scale_direction_q;

  logic [1:0] alu_operation_q;
  logic [31:0] alu_operand0_q;
  logic [31:0] alu_operand1_q;
  logic i2f_req_ready, i2f_rsp_valid;
  logic [31:0] i2f_result;
  logic exp_req_ready,exp_rsp_valid;
  logic [31:0] exp_result;
  assign exp_req_valid_o=state_q==ST_EXP_PIPE_REQ;
  assign exp_operand_o=x_q;
  assign exp_rsp_ready_o=state_q==ST_EXP_PIPE_RSP;
  generate if(EXTERNAL_EXP_PIPELINE) begin:g_external_exp
    assign exp_req_ready=exp_req_ready_i;
    assign exp_rsp_valid=exp_rsp_valid_i;
    assign exp_result=exp_result_i;
  end else if(ENABLE_EXP_PIPELINE) begin:g_exp_pipeline
    npu_complex_exp_pipeline #(.TAG_WIDTH(1)) u_exp(
      .clk_i,.reset_n,.clear_i(state_q==ST_IDLE),
      .s_valid_i(state_q==ST_EXP_PIPE_REQ),.s_ready_o(exp_req_ready),
      .s_value_i(x_q),.s_tag_i(1'b0),
      .m_valid_o(exp_rsp_valid),.m_ready_i(state_q==ST_EXP_PIPE_RSP),
      .m_result_o(exp_result),.m_tag_o());
  end else begin:g_reference_exp
    assign exp_req_ready=1'b0;
    assign exp_rsp_valid=1'b0;
    assign exp_result=32'd0;
  end endgenerate
  task automatic launch_alu(
    input logic [1:0]  operation,
    input logic [31:0] operand0,
    input logic [31:0] operand1,
    input state_t      resume_state
  );
    begin
      alu_operation_q <= operation;
      alu_operand0_q <= operand0;
      alu_operand1_q <= operand1;
      alu_resume_q <= resume_state;
      state_q <= ST_ALU_REQ;
    end
  endtask

  task automatic call_subroutine(
    input state_t      entry_state,
    input state_t      return_state,
    input logic [31:0] input_value
  );
    begin
      return_stack_q[return_sp_q[1:0]] <= return_state;
      return_sp_q <= return_sp_q + 1'b1;
      x_q <= input_value;
      state_q <= entry_state;
    end
  endtask

  task automatic return_subroutine(input logic [31:0] value);
    begin
      temp_q <= value;
      if (return_sp_q == 0) begin
        result_q <= value;
        state_q <= ST_RESPONSE;
      end else begin
        state_q <= return_stack_q[return_sp_q[1:0] - 1'b1];
        return_sp_q <= return_sp_q - 1'b1;
      end
    end
  endtask

  assign req_ready_o = state_q == ST_IDLE;
  assign rsp_valid_o = state_q == ST_RESPONSE;
  assign result_o = result_q;

  assign alu_req_valid_o = state_q == ST_ALU_REQ;
  assign alu_operation_o = alu_operation_q;
  assign alu_operand0_o = alu_operand0_q;
  assign alu_operand1_o = alu_operand1_q;
  assign alu_rsp_ready_o = state_q == ST_ALU_RSP;

  // Combinational helpers have no storage or reset semantics.
  wire signed [10:0] staged_exponent = round_sign_q ?
            -$signed({4'd0, round_magnitude_q}) :
            $signed({4'd0, round_magnitude_q});
  wire [31:0] magnitude = fp32_abs(x_q);
  // EXP, SIGMOID and SILU all test the same symmetric +/-16 boundary;
  // TANH and GELU do the same at +/-8.  Decode each absolute-magnitude
  // threshold once and apply the sign afterwards.  This preserves the
  // package comparator's NaN, infinity, signed-zero and equality behavior
  // while avoiding repeated generic FP compare cones in mutually exclusive
  // states.
  wire x_is_nan = fp32_is_nan(x_q);
  wire magnitude_above_16 = !x_is_nan &&
                            x_q[30:0] > 31'h4180_0000;
  wire magnitude_above_8 = !x_is_nan &&
                           x_q[30:0] > 31'h4100_0000;
  wire magnitude_below_quarter = !x_is_nan &&
                                 x_q[30:0] < 31'h3e80_0000;
  wire x_above_16 = !x_q[31] && magnitude_above_16;
  wire x_below_minus_16 = x_q[31] && magnitude_above_16;
  wire x_above_8 = !x_q[31] && magnitude_above_8;
  wire x_below_minus_8 = x_q[31] && magnitude_above_8;
  wire [31:0] clamped = x_above_16 ? 32'h4180_0000 : x_q;
  // 整数到 binary32 的归一化与 RNE 在独立小状态机中完成。
  npu_complex_i32_to_fp32_seq u_i32_to_fp32 (
    .clk_i(clk_i), .reset_n(reset_n),
    .req_valid_i(state_q == ST_I2F_CONVERT),
    .req_ready_o(i2f_req_ready), .value_i(root_x_q),
    .rsp_valid_o(i2f_rsp_valid), .rsp_ready_i(state_q == ST_I2F_WAIT),
    .result_o(i2f_result)
  );

  always_ff @(posedge clk_i or negedge reset_n) begin

    if (!reset_n) begin
      state_q <= ST_IDLE;
      alu_resume_q <= ST_IDLE;
      return_stack_q[0] <= ST_IDLE;
      return_stack_q[1] <= ST_IDLE;
      return_stack_q[2] <= ST_IDLE;
      return_stack_q[3] <= ST_IDLE;
      return_sp_q <= 3'd0;
      result_q <= 32'd0;
      root_x_q <= 32'd0;
      root_y_q <= 32'd0;
      x_q <= 32'd0;
      temp_q <= 32'd0;
      work0_q <= 32'd0;
      work1_q <= 32'd0;
      work2_q <= 32'd0;
      mantissa_q <= 32'd0;
      estimate_q <= 32'd0;
      recip_magnitude_q <= 32'd0;
      polynomial_q <= 32'd0;
      reduced_q <= 32'd0;
      exponent_q <= 11'sd0;
      round_sign_q <= 1'b0;
      round_biased_exponent_q <= 8'd0;
      round_significand_q <= 24'd0;
      round_quotient_q <= 7'd0;
      round_remainder_q <= 24'd0;
      round_halfway_q <= 24'd0;
      round_magnitude_q <= 7'd0;
      iteration_q <= 3'd0;
      function_sign_q <= 1'b0;
      recip_sign_q <= 1'b0;
      scale_value_q <= 32'd0;
      scale_remaining_q <= 11'sd0;
      scale_final_q <= 1'b0;
      scale_direction_q <= 2'd0;
      alu_operation_q <= ALU_ADD;
      alu_operand0_q <= 32'd0;
      alu_operand1_q <= 32'd0;
    end else begin
      case (state_q)
        ST_IDLE: begin
          if (req_valid_i) begin
            root_x_q <= operand0_i;
            root_y_q <= operand1_i;
            x_q <= operand0_i;
            return_sp_q <= 3'd0;
            case (operation_i)
              MATH_SIGMOID,
              MATH_TANH,
              MATH_GELU,
              MATH_SILU,
              MATH_EXP,
              MATH_RSQRT,
              MATH_RECIP: begin
                return_stack_q[0] <= ST_TOP_FINISH;
                return_sp_q <= 3'd1;
                case (operation_i)
                  MATH_SIGMOID: state_q <= ST_SIG_ENTRY;
                  MATH_TANH: state_q <= ST_TANH_ENTRY;
                  MATH_GELU: state_q <= ST_GELU_ENTRY;
                  MATH_SILU: state_q <= ST_SILU_ENTRY;
                  MATH_EXP: state_q <= ST_EXP_ENTRY;
                  MATH_RSQRT: state_q <= ST_RSQRT_ENTRY;
                  default: state_q <= ST_RECIP_ENTRY;
                endcase
              end
              MATH_MUL:
                launch_alu(
                  ALU_MUL, operand0_i, operand1_i, ST_BASE_DONE
                );
              MATH_ADD:
                launch_alu(
                  ALU_ADD, operand0_i, operand1_i, ST_BASE_DONE
                );
              MATH_SUB:
                launch_alu(
                  ALU_SUB, operand0_i, operand1_i, ST_BASE_DONE
                );
              MATH_DIV,
              MATH_DIV_APRX: begin
                return_stack_q[0] <= ST_DIV_AFTER_RECIP;
                return_sp_q <= 3'd1;
                x_q <= operand1_i;
                state_q <= ST_RECIP_ENTRY;
              end
              MATH_I2F_MUL:
                state_q <= ST_I2F_CONVERT;
              default: begin
                result_q <= 32'h7fc0_0000;
                state_q <= ST_RESPONSE;
              end
            endcase
          end
        end

        ST_RESPONSE:
          if (rsp_ready_i)
            state_q <= ST_IDLE;

        ST_TOP_FINISH: begin
          result_q <= temp_q;
          state_q <= ST_RESPONSE;
        end

        ST_BASE_DONE: begin
          result_q <= temp_q;
          state_q <= ST_RESPONSE;
        end

        ST_ALU_REQ:
          if (alu_req_ready_i)
            state_q <= ST_ALU_RSP;

        ST_ALU_RSP:
          if (alu_rsp_valid_i) begin
            temp_q <= alu_rsp_result_i;
            state_q <= alu_resume_q;
        end

        ST_I2F_CONVERT:
          if (i2f_req_ready) state_q <= ST_I2F_WAIT;

        ST_I2F_WAIT:
          if (i2f_rsp_valid) begin
            work0_q <= i2f_result;
            state_q <= ST_I2F_MUL_START;
          end

        ST_I2F_MUL_START:
          launch_alu(
            ALU_MUL, work0_q, root_y_q, ST_BASE_DONE
          );

        ST_DIV_AFTER_RECIP:
          state_q <= ST_DIV_MUL_START;

        ST_DIV_MUL_START:
          launch_alu(
            ALU_MUL, root_x_q, temp_q, ST_BASE_DONE
          );

        ST_EXP_ENTRY: begin
          if (ENABLE_EXP_PIPELINE) state_q<=ST_EXP_PIPE_REQ;
          else if (x_is_nan || x_below_minus_16)
            return_subroutine(32'd0);
          else begin
            work0_q <= clamped;
            state_q <= ST_EXP_RANGE_MUL_START;
          end
        end

        ST_EXP_RANGE_MUL_START:
          launch_alu(
            ALU_MUL,
            work0_q,
            32'h3fb8_aa3b,
            ST_EXP_RANGE_ROUND
          );

        ST_EXP_RANGE_ROUND: begin
          /*
           * ST_EXP_ENTRY limits x to [-16, 16].  Multiplication by
           * log2(e) therefore gives a finite magnitude below 24.  Capture
           * the FP32 fields here, then perform the shift, nearest-even
           * increment, and sign application in separate cycles.  The
           * seven-bit integer datapath covers every reachable result
           * (-23 through 23) without the former 64-bit carry chains.
           */
          round_sign_q <= temp_q[31];
          round_biased_exponent_q <= temp_q[30:23];
          round_significand_q <=
            temp_q[30:23] == 0 ?
            {1'b0, temp_q[22:0]} :
            {1'b1, temp_q[22:0]};
          state_q <= ST_EXP_RANGE_SHIFT;
        end

        ST_EXP_RANGE_SHIFT: begin
          round_quotient_q <= 7'd0;
          round_remainder_q <= 24'd0;
          round_halfway_q <= 24'd1;
          case (round_biased_exponent_q)
            8'd126: begin
              round_remainder_q <= round_significand_q;
              round_halfway_q <= 24'h80_0000;
            end
            8'd127: begin
              round_quotient_q <=
                {6'd0, round_significand_q[23]};
              round_remainder_q <=
                round_significand_q & 24'h7f_ffff;
              round_halfway_q <= 24'h40_0000;
            end
            8'd128: begin
              round_quotient_q <=
                {5'd0, round_significand_q[23:22]};
              round_remainder_q <=
                round_significand_q & 24'h3f_ffff;
              round_halfway_q <= 24'h20_0000;
            end
            8'd129: begin
              round_quotient_q <=
                {4'd0, round_significand_q[23:21]};
              round_remainder_q <=
                round_significand_q & 24'h1f_ffff;
              round_halfway_q <= 24'h10_0000;
            end
            8'd130: begin
              round_quotient_q <=
                {3'd0, round_significand_q[23:20]};
              round_remainder_q <=
                round_significand_q & 24'h0f_ffff;
              round_halfway_q <= 24'h08_0000;
            end
            8'd131: begin
              round_quotient_q <=
                {2'd0, round_significand_q[23:19]};
              round_remainder_q <=
                round_significand_q & 24'h07_ffff;
              round_halfway_q <= 24'h04_0000;
            end
            default: begin end
          endcase
          state_q <= ST_EXP_RANGE_INCREMENT;
        end

        ST_EXP_RANGE_INCREMENT: begin
          round_magnitude_q <= round_quotient_q + {
            6'd0,
            round_remainder_q > round_halfway_q ||
            (round_remainder_q == round_halfway_q &&
             round_quotient_q[0])
          };
          state_q <= ST_EXP_RANGE_COMMIT;
        end

        ST_EXP_RANGE_COMMIT: begin
          exponent_q <= staged_exponent;
          state_q <= ST_EXP_RANGE_FROM_INT;
        end

        ST_EXP_RANGE_FROM_INT: begin
          work1_q <= fp32_from_exp_integer(
            round_sign_q, round_magnitude_q
          );
          state_q <= ST_EXP_HI_MUL_START;
        end

        ST_EXP_HI_MUL_START:
          launch_alu(
            ALU_MUL,
            work1_q,
            32'h3f31_7180,
            ST_EXP_HI_SUB_START
          );

        ST_EXP_HI_SUB_START:
          launch_alu(
            ALU_SUB,
            work0_q,
            temp_q,
            ST_EXP_HI_SUB_DONE
          );

        ST_EXP_HI_SUB_DONE: begin
          reduced_q <= temp_q;
          state_q <= ST_EXP_LO_MUL_START;
        end

        ST_EXP_LO_MUL_START:
          launch_alu(
            ALU_MUL,
            work1_q,
            32'h3717_f7d1,
            ST_EXP_LO_SUB_START
          );

        ST_EXP_LO_SUB_START:
          launch_alu(
            ALU_SUB,
            reduced_q,
            temp_q,
            ST_EXP_POLY_INIT
          );

        ST_EXP_POLY_INIT: begin
          reduced_q <= temp_q;
          polynomial_q <= 32'h3ab6_0b61;
          iteration_q <= 3'd0;
          state_q <= ST_EXP_POLY_MUL_START;
        end

        ST_EXP_POLY_MUL_START:
          launch_alu(
            ALU_MUL,
            reduced_q,
            polynomial_q,
            ST_EXP_POLY_ADD_START
          );

        ST_EXP_POLY_ADD_START:
          launch_alu(
            ALU_ADD,
            exp_coefficient(iteration_q),
            temp_q,
            ST_EXP_POLY_ADD_DONE
          );

        ST_EXP_POLY_ADD_DONE: begin
          polynomial_q <= temp_q;
          if (iteration_q == 3'd5)
            state_q <= ST_EXP_FINAL_MUL_START;
          else begin
            iteration_q <= iteration_q + 1'b1;
            state_q <= ST_EXP_POLY_MUL_START;
          end
        end

        ST_EXP_FINAL_MUL_START:
          launch_alu(
            ALU_MUL,
            polynomial_q,
            fp32_pow2_integer(integer'($signed(exponent_q))),
            ST_EXP_RETURN
          );

        ST_EXP_RETURN:
          return_subroutine(temp_q);

        ST_EXP_PIPE_REQ:
          if(exp_req_ready)state_q<=ST_EXP_PIPE_RSP;
        ST_EXP_PIPE_RSP:
          if(exp_rsp_valid)return_subroutine(exp_result);

        ST_RECIP_ENTRY: begin
          recip_sign_q <= x_q[31];
          recip_magnitude_q <= magnitude;
          if (fp32_is_zero(magnitude))
            return_subroutine(fp32_maximum_finite(x_q[31]));
          else if (magnitude[30:23] == 8'hff) begin
            if (magnitude[22:0] != 0)
              return_subroutine(32'd0);
            else
              return_subroutine({x_q[31], 31'd0});
          end else if (magnitude[30:23] == 0)
            state_q <= ST_RECIP_SUBNORM_MUL_START;
          else begin
            exponent_q <=
              $signed({3'd0, magnitude[30:23]}) - 11'sd127;
            mantissa_q <= {1'b0, 8'h7f, magnitude[22:0]};
            state_q <= ST_RECIP_EST_MUL_START;
          end
        end

        ST_RECIP_SUBNORM_MUL_START:
          launch_alu(
            ALU_MUL,
            recip_magnitude_q,
            32'h4b80_0000,
            ST_RECIP_SUBNORM_DONE
          );

        ST_RECIP_SUBNORM_DONE: begin
          exponent_q <=
            $signed({3'd0, temp_q[30:23]}) -
            11'sd127 -
            11'sd24;
          mantissa_q <= {1'b0, 8'h7f, temp_q[22:0]};
          state_q <= ST_RECIP_EST_MUL_START;
        end

        ST_RECIP_EST_MUL_START:
          launch_alu(
            ALU_MUL,
            32'h3ef0_f0f1,
            mantissa_q,
            ST_RECIP_EST_SUB_START
          );

        ST_RECIP_EST_SUB_START:
          launch_alu(
            ALU_SUB,
            32'h3fb4_b4b5,
            temp_q,
            ST_RECIP_EST_SUB_DONE
          );

        ST_RECIP_EST_SUB_DONE: begin
          estimate_q <= temp_q;
          iteration_q <= 3'd0;
          state_q <= ST_RECIP_NEWTON_PRODUCT_START;
        end

        ST_RECIP_NEWTON_PRODUCT_START:
          launch_alu(
            ALU_MUL,
            mantissa_q,
            estimate_q,
            ST_RECIP_NEWTON_CORR_START
          );

        ST_RECIP_NEWTON_CORR_START:
          launch_alu(
            ALU_SUB,
            32'h4000_0000,
            temp_q,
            ST_RECIP_NEWTON_UPDATE_START
          );

        ST_RECIP_NEWTON_UPDATE_START:
          launch_alu(
            ALU_MUL,
            estimate_q,
            temp_q,
            ST_RECIP_NEWTON_UPDATE_DONE
          );

        ST_RECIP_NEWTON_UPDATE_DONE: begin
          estimate_q <= temp_q;
          if (iteration_q == 3'd2)
            state_q <= ST_RECIP_SCALE_CALL;
          else begin
            iteration_q <= iteration_q + 1'b1;
            state_q <= ST_RECIP_NEWTON_PRODUCT_START;
          end
        end

        ST_RECIP_SCALE_CALL: begin
          scale_value_q <= estimate_q;
          scale_remaining_q <= -exponent_q;
          return_stack_q[return_sp_q[1:0]] <=
            ST_RECIP_AFTER_SCALE;
          return_sp_q <= return_sp_q + 1'b1;
          state_q <= ST_SCALE_ENTRY;
        end

        ST_RECIP_AFTER_SCALE:
          return_subroutine(
            fp32_with_sign(temp_q, recip_sign_q)
          );

        ST_SCALE_ENTRY: begin
          if (scale_remaining_q > 11'sd127) begin
            scale_final_q <= 1'b0;
            scale_direction_q <= 2'd1;
            launch_alu(
              ALU_MUL,
              scale_value_q,
              fp32_pow2_integer(127),
              ST_SCALE_MUL_DONE
            );
          end else if (scale_remaining_q < -11'sd149) begin
            scale_final_q <= 1'b0;
            scale_direction_q <= 2'd2;
            launch_alu(
              ALU_MUL,
              scale_value_q,
              fp32_pow2_integer(-149),
              ST_SCALE_MUL_DONE
            );
          end else begin
            scale_final_q <= 1'b1;
            scale_direction_q <= 2'd0;
            launch_alu(
              ALU_MUL,
              scale_value_q,
              fp32_pow2_integer(
                integer'($signed(scale_remaining_q))
              ),
              ST_SCALE_MUL_DONE
            );
          end
        end

        ST_SCALE_MUL_DONE: begin
          if (scale_final_q) begin
            if (fp32_is_inf(temp_q))
              return_subroutine(
                fp32_maximum_finite(temp_q[31])
              );
            else
              return_subroutine(temp_q);
          end else if (scale_direction_q == 2'd1) begin
            if (fp32_is_inf(temp_q))
              return_subroutine(
                fp32_maximum_finite(temp_q[31])
              );
            else begin
              scale_value_q <= temp_q;
              scale_remaining_q <=
                scale_remaining_q - 11'sd127;
              state_q <= ST_SCALE_ENTRY;
            end
          end else if (fp32_is_zero(temp_q))
            return_subroutine(temp_q);
          else begin
            scale_value_q <= temp_q;
            scale_remaining_q <=
              scale_remaining_q + 11'sd149;
            state_q <= ST_SCALE_ENTRY;
          end
        end

        ST_SIG_ENTRY: begin
          if (x_is_nan)
            return_subroutine(32'd0);
          else if (x_above_16)
            return_subroutine(32'h3f80_0000);
          else if (x_below_minus_16)
            return_subroutine(32'd0);
          else begin
            function_sign_q <= x_q[31];
            call_subroutine(
              ST_EXP_ENTRY,
              ST_SIG_AFTER_EXP,
              fp32_neg(fp32_abs(x_q))
            );
          end
        end

        ST_SIG_AFTER_EXP: begin
          work0_q <= temp_q;
          state_q <= ST_SIG_DENOM_ADD_START;
        end

        ST_SIG_DENOM_ADD_START:
          launch_alu(
            ALU_ADD,
            32'h3f80_0000,
            work0_q,
            ST_SIG_DENOM_DONE
          );

        ST_SIG_DENOM_DONE:
          call_subroutine(
            ST_RECIP_ENTRY,
            ST_SIG_AFTER_RECIP,
            temp_q
          );

        ST_SIG_AFTER_RECIP: begin
          if (!function_sign_q)
            return_subroutine(temp_q);
          else
            state_q <= ST_SIG_NEG_MUL_START;
        end

        ST_SIG_NEG_MUL_START:
          launch_alu(
            ALU_MUL,
            work0_q,
            temp_q,
            ST_SIG_NEG_DONE
          );

        ST_SIG_NEG_DONE:
          return_subroutine(temp_q);

        ST_TANH_ENTRY: begin
          if (x_is_nan)
            return_subroutine(32'd0);
          else begin
            function_sign_q <= x_q[31];
            work0_q <= magnitude;
            if (magnitude_above_8)
              return_subroutine({x_q[31], 8'h7f, 23'd0});
            else if (magnitude_below_quarter)
              state_q <= ST_TANH_SMALL_SQUARE_START;
            else
              state_q <= ST_TANH_EXP_ARG_MUL_START;
          end
        end

        ST_TANH_SMALL_SQUARE_START:
          launch_alu(
            ALU_MUL,
            work0_q,
            work0_q,
            ST_TANH_SMALL_INIT
          );

        ST_TANH_SMALL_INIT: begin
          work1_q <= temp_q;
          polynomial_q <= 32'hbd5d_0dd1;
          iteration_q <= 3'd0;
          state_q <= ST_TANH_SMALL_MUL_START;
        end

        ST_TANH_SMALL_MUL_START:
          launch_alu(
            ALU_MUL,
            work1_q,
            polynomial_q,
            ST_TANH_SMALL_ADD_START
          );

        ST_TANH_SMALL_ADD_START:
          launch_alu(
            ALU_ADD,
            tanh_small_coefficient(iteration_q[1:0]),
            temp_q,
            ST_TANH_SMALL_ADD_DONE
          );

        ST_TANH_SMALL_ADD_DONE: begin
          polynomial_q <= temp_q;
          if (iteration_q == 3'd2)
            state_q <= ST_TANH_SMALL_FINAL_MUL_START;
          else begin
            iteration_q <= iteration_q + 1'b1;
            state_q <= ST_TANH_SMALL_MUL_START;
          end
        end

        ST_TANH_SMALL_FINAL_MUL_START:
          launch_alu(
            ALU_MUL,
            work0_q,
            polynomial_q,
            ST_TANH_SMALL_RETURN
          );

        ST_TANH_SMALL_RETURN:
          return_subroutine(
            fp32_with_sign(temp_q, function_sign_q)
          );

        ST_TANH_EXP_ARG_MUL_START:
          launch_alu(
            ALU_MUL,
            32'hc000_0000,
            work0_q,
            ST_TANH_EXP_CALL
          );

        ST_TANH_EXP_CALL:
          call_subroutine(
            ST_EXP_ENTRY,
            ST_TANH_AFTER_EXP,
            temp_q
          );

        ST_TANH_AFTER_EXP: begin
          work1_q <= temp_q;
          state_q <= ST_TANH_NUM_SUB_START;
        end

        ST_TANH_NUM_SUB_START:
          launch_alu(
            ALU_SUB,
            32'h3f80_0000,
            work1_q,
            ST_TANH_NUM_DONE
          );

        ST_TANH_NUM_DONE: begin
          work2_q <= temp_q;
          state_q <= ST_TANH_DEN_ADD_START;
        end

        ST_TANH_DEN_ADD_START:
          launch_alu(
            ALU_ADD,
            32'h3f80_0000,
            work1_q,
            ST_TANH_DEN_DONE
          );

        ST_TANH_DEN_DONE:
          call_subroutine(
            ST_RECIP_ENTRY,
            ST_TANH_AFTER_RECIP,
            temp_q
          );

        ST_TANH_AFTER_RECIP:
          state_q <= ST_TANH_FINAL_MUL_START;

        ST_TANH_FINAL_MUL_START:
          launch_alu(
            ALU_MUL,
            work2_q,
            temp_q,
            ST_TANH_RETURN
          );

        ST_TANH_RETURN:
          return_subroutine(
            fp32_with_sign(temp_q, function_sign_q)
          );

        ST_GELU_ENTRY: begin
          if (x_is_nan)
            return_subroutine(32'd0);
          else if (x_above_8)
            return_subroutine(x_q);
          else if (x_below_minus_8)
            return_subroutine(32'd0);
          else
            state_q <= ST_GELU_SQUARE_START;
        end

        ST_GELU_SQUARE_START:
          launch_alu(
            ALU_MUL,
            root_x_q,
            root_x_q,
            ST_GELU_SHAPE_MUL_START
          );

        ST_GELU_SHAPE_MUL_START:
          launch_alu(
            ALU_MUL,
            32'h3d37_2713,
            temp_q,
            ST_GELU_SHAPE_ADD_START
          );

        ST_GELU_SHAPE_ADD_START:
          launch_alu(
            ALU_ADD,
            32'h3f80_0000,
            temp_q,
            ST_GELU_SHAPE_DONE
          );

        ST_GELU_SHAPE_DONE: begin
          work0_q <= temp_q;
          state_q <= ST_GELU_KX_MUL_START;
        end

        ST_GELU_KX_MUL_START:
          launch_alu(
            ALU_MUL,
            32'h3f4c_422a,
            root_x_q,
            ST_GELU_INNER_MUL_START
          );

        ST_GELU_INNER_MUL_START:
          launch_alu(
            ALU_MUL,
            temp_q,
            work0_q,
            ST_GELU_TANH_CALL
          );

        ST_GELU_TANH_CALL:
          call_subroutine(
            ST_TANH_ENTRY,
            ST_GELU_AFTER_TANH,
            temp_q
          );

        ST_GELU_AFTER_TANH: begin
          work1_q <= temp_q;
          state_q <= ST_GELU_HALF_MUL_START;
        end

        ST_GELU_HALF_MUL_START:
          launch_alu(
            ALU_MUL,
            32'h3f00_0000,
            root_x_q,
            ST_GELU_HALF_DONE
          );

        ST_GELU_HALF_DONE: begin
          work2_q <= temp_q;
          state_q <= ST_GELU_SUM_ADD_START;
        end

        ST_GELU_SUM_ADD_START:
          launch_alu(
            ALU_ADD,
            32'h3f80_0000,
            work1_q,
            ST_GELU_FINAL_MUL_START
          );

        ST_GELU_FINAL_MUL_START:
          launch_alu(
            ALU_MUL,
            work2_q,
            temp_q,
            ST_GELU_RETURN
          );

        ST_GELU_RETURN:
          return_subroutine(temp_q);

        ST_SILU_ENTRY: begin
          if (x_is_nan)
            return_subroutine(32'd0);
          else if (x_above_16)
            return_subroutine(x_q);
          else if (x_below_minus_16)
            return_subroutine(32'd0);
          else
            call_subroutine(
              ST_SIG_ENTRY,
              ST_SILU_AFTER_SIGMOID,
              x_q
            );
        end

        ST_SILU_AFTER_SIGMOID:
          state_q <= ST_SILU_MUL_START;

        ST_SILU_MUL_START:
          launch_alu(
            ALU_MUL,
            root_x_q,
            temp_q,
            ST_SILU_RETURN
          );

        ST_SILU_RETURN:
          return_subroutine(temp_q);

        ST_RSQRT_ENTRY: begin
          work0_q <= magnitude;
          if (magnitude[30:23] == 8'hff) begin
            if (magnitude[22:0] != 0 || !x_q[31])
              return_subroutine(32'd0);
            else
              return_subroutine(32'h7f7f_ffff);
          end else if (x_q[31] || fp32_is_zero(magnitude))
            return_subroutine(32'h7f7f_ffff);
          else if (magnitude[30:23] == 0)
            state_q <= ST_RSQRT_SUBNORM_MUL_START;
          else begin
            exponent_q <=
              $signed({3'd0, magnitude[30:23]}) - 11'sd127;
            mantissa_q <= {1'b0, 8'h7f, magnitude[22:0]};
            state_q <= ST_RSQRT_PARITY;
          end
        end

        ST_RSQRT_SUBNORM_MUL_START:
          launch_alu(
            ALU_MUL,
            work0_q,
            32'h4b80_0000,
            ST_RSQRT_SUBNORM_DONE
          );

        ST_RSQRT_SUBNORM_DONE: begin
          exponent_q <=
            $signed({3'd0, temp_q[30:23]}) -
            11'sd127 -
            11'sd24;
          mantissa_q <= {1'b0, 8'h7f, temp_q[22:0]};
          state_q <= ST_RSQRT_PARITY;
        end

        ST_RSQRT_PARITY: begin
          if ((exponent_q % 2) != 0)
            state_q <= ST_RSQRT_ODD_MUL_START;
          else
            state_q <= ST_RSQRT_HALF_MUL_START;
        end

        ST_RSQRT_ODD_MUL_START:
          launch_alu(
            ALU_MUL,
            mantissa_q,
            32'h4000_0000,
            ST_RSQRT_ODD_DONE
          );

        ST_RSQRT_ODD_DONE: begin
          mantissa_q <= temp_q;
          exponent_q <= exponent_q - 1'b1;
          state_q <= ST_RSQRT_HALF_MUL_START;
        end

        ST_RSQRT_HALF_MUL_START:
          launch_alu(
            ALU_MUL,
            32'h3f00_0000,
            mantissa_q,
            ST_RSQRT_HALF_DONE
          );

        ST_RSQRT_HALF_DONE: begin
          work1_q <= temp_q;
          estimate_q <= 32'h5f37_5a86 - (mantissa_q >> 1);
          iteration_q <= 3'd0;
          state_q <= ST_RSQRT_NEWTON_SQUARE_START;
        end

        ST_RSQRT_NEWTON_SQUARE_START:
          launch_alu(
            ALU_MUL,
            estimate_q,
            estimate_q,
            ST_RSQRT_NEWTON_PRODUCT_START
          );

        ST_RSQRT_NEWTON_PRODUCT_START:
          launch_alu(
            ALU_MUL,
            work1_q,
            temp_q,
            ST_RSQRT_NEWTON_CORR_START
          );

        ST_RSQRT_NEWTON_CORR_START:
          launch_alu(
            ALU_SUB,
            32'h3fc0_0000,
            temp_q,
            ST_RSQRT_NEWTON_UPDATE_START
          );

        ST_RSQRT_NEWTON_UPDATE_START:
          launch_alu(
            ALU_MUL,
            estimate_q,
            temp_q,
            ST_RSQRT_NEWTON_UPDATE_DONE
          );

        ST_RSQRT_NEWTON_UPDATE_DONE: begin
          estimate_q <= temp_q;
          if (iteration_q == 3'd2)
            state_q <= ST_RSQRT_SCALE_CALL;
          else begin
            iteration_q <= iteration_q + 1'b1;
            state_q <= ST_RSQRT_NEWTON_SQUARE_START;
          end
        end

        ST_RSQRT_SCALE_CALL: begin
          scale_value_q <= estimate_q;
          scale_remaining_q <= -(exponent_q / 2);
          return_stack_q[return_sp_q[1:0]] <=
            ST_RSQRT_AFTER_SCALE;
          return_sp_q <= return_sp_q + 1'b1;
          state_q <= ST_SCALE_ENTRY;
        end

        ST_RSQRT_AFTER_SCALE:
          return_subroutine(temp_q);

        default:
          state_q <= ST_IDLE;
      endcase
    end
  end

endmodule
