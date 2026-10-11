// 将有符号整数转换为 IEEE-754 binary32；分阶段完成以控制组合路径深度。
module npu_complex_i32_to_fp32_seq (
  input  logic        clk_i,
  input  logic        reset_n,
  input  logic        req_valid_i,
  output logic        req_ready_o,
  input  logic [31:0] value_i,
  output logic        rsp_valid_o,
  input  logic        rsp_ready_i,
  output logic [31:0] result_o
);
  typedef enum logic [2:0] {IDLE, SELECT_BYTE, FIND_LEADING, ALIGN_BITS,
                            ROUND_RNE} state_t;
  state_t state_q;
  logic sign_q;
  logic [31:0] magnitude_q;
  logic [1:0] byte_group_q;
  logic [7:0] selected_byte_q;
  logic [4:0] leading_index_q;
  logic [7:0] exponent_q;
  logic [23:0] significand_q;
  logic [7:0] remainder_q, halfway_q;
  logic [31:0] rounded_result;
  wire [5:0] right_shift = {1'b0, leading_index_q} - 6'd23;
  wire [7:0] discarded_mask = (8'd1 << right_shift) - 1'b1;
  wire [24:0] rounded_significand = {1'b0, significand_q} + {
      24'd0, remainder_q > halfway_q ||
      (remainder_q == halfway_q && significand_q[0])};

  assign req_ready_o = state_q == IDLE;
  assign rsp_valid_o = state_q == ROUND_RNE;
  assign rounded_result = rounded_significand[24]
      ? {sign_q, exponent_q + 1'b1, rounded_significand[23:1]}
      : {sign_q, exponent_q, rounded_significand[22:0]};
  assign result_o = rounded_result;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= IDLE;
      sign_q <= 1'b0;
      magnitude_q <= 32'd0;
      byte_group_q <= 2'd0;
      selected_byte_q <= 8'd0;
      leading_index_q <= 5'd0;
      exponent_q <= 8'd0;
      significand_q <= 24'd0;
      remainder_q <= 8'd0;
      halfway_q <= 8'd1;
    end else begin
      case (state_q)
        IDLE: if (req_valid_i) begin
          sign_q <= value_i[31];
          magnitude_q <= value_i[31] ? (~value_i + 1'b1) : value_i;
          state_q <= SELECT_BYTE;
        end
        SELECT_BYTE: begin
          if (magnitude_q == 0) begin
            significand_q <= 24'd0;
            exponent_q <= 8'd0;
            sign_q <= 1'b0;
            remainder_q <= 8'd0;
            halfway_q <= 8'd1;
            state_q <= ROUND_RNE;
          end else begin
            if (|magnitude_q[31:24]) begin
              byte_group_q <= 2'd3;
              selected_byte_q <= magnitude_q[31:24];
            end else if (|magnitude_q[23:16]) begin
              byte_group_q <= 2'd2;
              selected_byte_q <= magnitude_q[23:16];
            end else if (|magnitude_q[15:8]) begin
              byte_group_q <= 2'd1;
              selected_byte_q <= magnitude_q[15:8];
            end else begin
              byte_group_q <= 2'd0;
              selected_byte_q <= magnitude_q[7:0];
            end
            state_q <= FIND_LEADING;
          end
        end
        FIND_LEADING: begin
          casez (selected_byte_q)
            8'b1???_????: leading_index_q <= {byte_group_q, 3'd7};
            8'b01??_????: leading_index_q <= {byte_group_q, 3'd6};
            8'b001?_????: leading_index_q <= {byte_group_q, 3'd5};
            8'b0001_????: leading_index_q <= {byte_group_q, 3'd4};
            8'b0000_1???: leading_index_q <= {byte_group_q, 3'd3};
            8'b0000_01??: leading_index_q <= {byte_group_q, 3'd2};
            8'b0000_001?: leading_index_q <= {byte_group_q, 3'd1};
            default: leading_index_q <= {byte_group_q, 3'd0};
          endcase
          state_q <= ALIGN_BITS;
        end
        ALIGN_BITS: begin
          exponent_q <= {3'd0, leading_index_q} + 8'd127;
          if (leading_index_q <= 5'd23) begin
            significand_q <= 24'(magnitude_q << (5'd23 - leading_index_q));
            remainder_q <= 8'd0;
            halfway_q <= 8'd1;
          end else begin
            significand_q <= 24'(magnitude_q >> right_shift);
            remainder_q <= magnitude_q[7:0] & discarded_mask;
            halfway_q <= 8'd1 << (right_shift - 1'b1);
          end
          state_q <= ROUND_RNE;
        end
        ROUND_RNE: begin
          if (rsp_ready_i) state_q <= IDLE;
        end
        default: state_q <= IDLE;
      endcase
    end
  end
endmodule
