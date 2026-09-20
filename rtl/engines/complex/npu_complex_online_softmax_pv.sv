/* Online softmax/PV reduction for one attention chunk.
 *
 * Scores and values are raw binary32 bit patterns in L1.  The state record is
 * compatible with cmodel: +0 magic, +8 max, +12 sum and +16 numerators[64].
 * INIT_UPDATE starts a record, UPDATE merges a chunk and FINAL normalizes the
 * 64 numerators in place.  The datapath uses the shared Complex math recipe
 * (EXP, MUL, ADD, SUB and RECIP) and a single outstanding L1 request.
 */
module npu_complex_online_softmax_pv (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [19:0]   src0_base_i,
  input  logic [19:0]   src1_base_i,
  input  logic [19:0]   dst_base_i,
  input  logic [7:0]    length_i,
  input  logic [7:0]    valid_length_i,
  input  logic [1:0]    stats_mode_i,
  input  logic          int16_mode_i,
  input  logic [3:0]    score_exponent_i,
  input  logic [5:0]    value_exponent_i,
  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,
  output logic          write_intent_o,
  output logic [19:0]   write_intent_addr_o,
  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [19:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i
);
  import npu_engine_pkg::*;

  localparam logic [31:0] STATE_MAGIC = 32'h4f53_5056;
  localparam logic [3:0] MATH_EXP = 4'd4;
  localparam logic [3:0] MATH_MUL = 4'd6;
  localparam logic [3:0] MATH_ADD = 4'd8;
  localparam logic [3:0] MATH_SUB = 4'd9;
  localparam logic [3:0] MATH_RECIP = 4'd10;
  localparam logic [1:0] ALU_SUB = 2'd1;
  localparam logic [1:0] ALU_MUL = 2'd2;

  typedef enum logic [3:0] {
    ST_IDLE, ST_READ_REQ, ST_READ_RSP, ST_MATH_REQ, ST_MATH_RSP,
    ST_WRITE_REQ, ST_WRITE_RSP, ST_DONE
  } state_t;
  typedef enum logic [3:0] {
    RD_NONE, RD_MAGIC, RD_MAX, RD_SUM, RD_NUM, RD_SCORE,
    RD_LANE_SCORE, RD_SUM_SCORE, RD_VALUE, RD_FINAL_NUM
  } read_kind_t;
  typedef enum logic [3:0] {
    MC_NONE, MC_OLD_DIFF, MC_OLD_EXP, MC_OLD_NUM_SCALE,
    MC_SCORE_DIFF, MC_SCORE_EXP, MC_WEIGHT_VALUE, MC_LANE_ADD,
    MC_SUM_SCALE, MC_SUM_DIFF, MC_SUM_EXP, MC_SUM_ADD,
    MC_RECIP, MC_FINAL_SCALE
  } math_context_t;
  typedef enum logic [2:0] { WR_MAGIC, WR_MAX, WR_SUM, WR_NUM, WR_FINAL_NUM }
      write_kind_t;

  state_t state_q;
  read_kind_t read_kind_q;
  math_context_t math_context_q;
  write_kind_t write_kind_q;
  logic [1:0] mode_q;
  logic       int16_mode_q;
  logic [3:0] score_exponent_q;
  logic [5:0] value_exponent_q;
  logic [7:0] length_q, valid_length_q, index_q;
  logic [5:0] lane_q;
  logic [19:0] src0_base_q, src1_base_q, dst_base_q;
  logic [31:0] running_max_q, running_sum_q, merged_max_q, chunk_max_q;
  logic [31:0] score_q, value_q, weight_q, lane_acc_q, old_num_q, recip_q;
  logic [31:0] old_scale_q;
  logic [31:0] math_result_q;
  logic [31:0] lane_num_q [0:63];
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;
  logic [31:0] write_value_q;
  logic [19:0] write_addr_q;

  logic math_rsp_valid, math_rsp_ready;
  logic math_seq_req_ready;
  logic [3:0] math_operation;
  logic [31:0] math_operand0, math_operand1, math_rsp_result;
  logic alu_req_valid, alu_req_ready, alu_rsp_valid, alu_rsp_ready;
  logic [1:0] alu_operation;
  logic [31:0] alu_operand0, alu_operand1, alu_rsp_result;
  logic fma_s_ready, fma_m_ready, fma_m_valid;
  logic [63:0] fma_m_result;

  function automatic [31:0] int16_to_fp32_scaled(
    input logic signed [15:0] value,
    input logic [5:0] scale_exponent,
    input logic exponent_is_six_bit
  );
    logic [15:0] magnitude;
    logic [22:0] fraction;
    logic [31:0] shifted;
    integer bit_index;
    integer highest_bit;
    integer unbiased_exponent;
    integer exponent_field;
    begin
      if (value == 0) begin
        int16_to_fp32_scaled = 32'd0;
      end else begin
        magnitude = value[15] ? (~value[15:0] + 16'd1) : value[15:0];
        highest_bit = 0;
        for (bit_index = 0; bit_index < 16; bit_index = bit_index + 1)
          if (magnitude[bit_index]) highest_bit = bit_index;
        unbiased_exponent = highest_bit +
            (exponent_is_six_bit
              ? $signed({{26{scale_exponent[5]}}, scale_exponent})
              : $signed({{28{scale_exponent[3]}}, scale_exponent[3:0]}));
        if (unbiased_exponent < -126)
          int16_to_fp32_scaled = {value[15], 31'd0};
        else if (unbiased_exponent > 127)
          int16_to_fp32_scaled = {value[15], 8'hff, 23'd0};
        else begin
          shifted = {16'd0, magnitude} << (23 - highest_bit);
          fraction = shifted[22:0];
          exponent_field = unbiased_exponent + 127;
          int16_to_fp32_scaled = {value[15], exponent_field[7:0], fraction};
        end
      end
    end
  endfunction

  function automatic signed [15:0] response_int16(
    input logic [63:0] word,
    input logic [2:0] byte_offset
  );
    case (byte_offset[2:1])
      2'd0: response_int16 = word[15:0];
      2'd1: response_int16 = word[31:16];
      2'd2: response_int16 = word[47:32];
      default: response_int16 = word[63:48];
    endcase
  endfunction

  wire task_start = task_valid_i && task_ready_o;
  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  wire response_fire = l1_rsp_valid_i && l1_rsp_ready_o;
  wire [19:0] read_addr =
      (read_kind_q == RD_SCORE || read_kind_q == RD_LANE_SCORE ||
       read_kind_q == RD_SUM_SCORE)
        ? (int16_mode_q
            ? src0_base_q + {11'd0, index_q[7:3], 4'b0000} +
              {16'd0, index_q[2:0], 1'b0}
            : src0_base_q + {10'd0, index_q[7:1], 3'b000}) :
      (read_kind_q == RD_VALUE)
        ? (int16_mode_q
            ? src1_base_q + {5'd0, index_q, 7'd0} +
              {13'd0, lane_q, 1'b0}
            : src1_base_q + {4'd0, index_q, 8'd0} +
              {12'd0, lane_q, 2'b00}) :
      (read_kind_q == RD_NUM || read_kind_q == RD_FINAL_NUM)
        ? dst_base_q + 20'd16 + {12'd0, lane_q, 2'b00} :
      (read_kind_q == RD_MAX ? dst_base_q + 20'd8 :
       read_kind_q == RD_SUM ? dst_base_q + 20'd12 : dst_base_q);
  wire [31:0] response_raw_value = read_addr[2] ? l1_rsp_rdata_i[63:32] :
                                                         l1_rsp_rdata_i[31:0];
  wire [31:0] response_value = int16_mode_q &&
      (read_kind_q == RD_SCORE || read_kind_q == RD_LANE_SCORE ||
       read_kind_q == RD_SUM_SCORE || read_kind_q == RD_VALUE)
      ? int16_to_fp32_scaled(
          response_int16(l1_rsp_rdata_i, read_addr[2:0]),
          read_kind_q == RD_VALUE ? value_exponent_q :
            {2'd0, score_exponent_q},
          read_kind_q == RD_VALUE)
      : response_raw_value;

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;
  assign l1_req_valid_o = state_q == ST_READ_REQ || state_q == ST_WRITE_REQ;
  assign l1_req_write_o = state_q == ST_WRITE_REQ;
  assign l1_req_addr_o = state_q == ST_WRITE_REQ ? {write_addr_q[19:3], 3'b000} :
                         {read_addr[19:3], 3'b000};
  assign l1_req_wdata_o = write_addr_q[2] ? {write_value_q, 32'd0} :
                                                   {32'd0, write_value_q};
  assign l1_req_wstrb_o = state_q == ST_WRITE_REQ
      ? (write_addr_q[2] ? 8'hf0 : 8'h0f) : 8'd0;
  assign l1_rsp_ready_o = state_q == ST_READ_RSP || state_q == ST_WRITE_RSP;
  assign write_intent_o = state_q == ST_WRITE_REQ;
  assign write_intent_addr_o = write_addr_q;

  always_comb begin
    math_operation = MATH_ADD;
    math_operand0 = 32'd0;
    math_operand1 = 32'd0;
    case (math_context_q)
      MC_OLD_DIFF: begin math_operation = MATH_SUB; math_operand0 = running_max_q; math_operand1 = merged_max_q; end
      MC_OLD_EXP: begin math_operation = MATH_EXP; math_operand0 = math_result_q; end
      MC_OLD_NUM_SCALE: begin math_operation = MATH_MUL; math_operand0 = old_num_q; math_operand1 = math_result_q; end
      MC_SCORE_DIFF, MC_SUM_DIFF: begin math_operation = MATH_SUB; math_operand0 = score_q; math_operand1 = merged_max_q; end
      MC_SCORE_EXP, MC_SUM_EXP: begin math_operation = MATH_EXP; math_operand0 = math_result_q; end
      MC_WEIGHT_VALUE: begin math_operation = MATH_MUL; math_operand0 = weight_q; math_operand1 = value_q; end
      MC_LANE_ADD: begin math_operation = MATH_ADD; math_operand0 = lane_acc_q; math_operand1 = math_result_q; end
      MC_SUM_SCALE: begin math_operation = MATH_MUL; math_operand0 = running_sum_q; math_operand1 = old_scale_q; end
      MC_SUM_ADD: begin math_operation = MATH_ADD; math_operand0 = running_sum_q; math_operand1 = math_result_q; end
      MC_RECIP: begin math_operation = MATH_RECIP; math_operand0 = running_sum_q; end
      MC_FINAL_SCALE: begin math_operation = MATH_MUL; math_operand0 = old_num_q; math_operand1 = recip_q; end
      default: begin end
    endcase
  end

  assign math_rsp_ready = state_q == ST_MATH_RSP;
  assign alu_req_ready = fma_s_ready;
  assign alu_rsp_valid = fma_m_valid;
  assign alu_rsp_result = fma_m_result[31:0];
  assign fma_m_ready = alu_rsp_ready;

  npu_complex_math_seq u_math (
    .clk_i(clk_i), .reset_n(reset_n), .req_valid_i(state_q == ST_MATH_REQ),
    .req_ready_o(math_seq_req_ready), .operation_i(math_operation),
    .operand0_i(math_operand0), .operand1_i(math_operand1),
    .rsp_valid_o(math_rsp_valid), .rsp_ready_i(math_rsp_ready),
    .result_o(math_rsp_result), .alu_req_valid_o(alu_req_valid),
    .alu_req_ready_i(alu_req_ready), .alu_operation_o(alu_operation),
    .alu_operand0_o(alu_operand0), .alu_operand1_o(alu_operand1),
    .alu_rsp_valid_i(alu_rsp_valid), .alu_rsp_ready_o(alu_rsp_ready),
    .alu_rsp_result_i(alu_rsp_result)
  );

  npu_mixed_fma_pipeline #(.TAG_WIDTH(1)) u_fma (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(state_q == ST_IDLE),
    .s_valid_i(alu_req_valid), .s_ready_o(fma_s_ready), .s_fp16_i(1'b0),
    .s_a_i({32'd0, alu_operand0}),
    .s_b_i({32'd0, alu_operation == ALU_MUL ? alu_operand1 : 32'h3f80_0000}),
    .s_c_i({32'd0, alu_operation == ALU_MUL ? 32'd0 :
            (alu_operation == ALU_SUB ? {~alu_operand1[31], alu_operand1[30:0]} : alu_operand1)}),
    .s_a_i32_i(1'b0), .s_a_fraction_bits_i(5'd0), .s_tag_i(1'b0),
    .m_valid_o(fma_m_valid), .m_ready_i(fma_m_ready),
    .m_result_o(fma_m_result), .m_tag_o()
  );

  integer init_lane;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE; read_kind_q <= RD_NONE; math_context_q <= MC_NONE;
      write_kind_q <= WR_MAGIC; mode_q <= 0; int16_mode_q <= 1'b0;
      score_exponent_q <= 4'd0; value_exponent_q <= 6'd0;
      length_q <= 0; valid_length_q <= 0; index_q <= 0;
      lane_q <= 0; src0_base_q <= 0; src1_base_q <= 0; dst_base_q <= 0;
      running_max_q <= 32'hff80_0000; running_sum_q <= 0; merged_max_q <= 32'hff80_0000;
      chunk_max_q <= 32'hff80_0000; score_q <= 0; value_q <= 0; weight_q <= 0;
      lane_acc_q <= 0; old_num_q <= 0; old_scale_q <= 0; recip_q <= 0;
      math_result_q <= 0;
      write_value_q <= 0; write_addr_q <= 0;
      status_q <= NPU_STATUS_SUCCESS; fault_addr_q <= 0; progress_q <= 0;
      for (init_lane = 0; init_lane < 64; init_lane = init_lane + 1)
        lane_num_q[init_lane] <= 0;
    end else begin
      if (task_start) begin
        state_q <= (desc_valid_i && length_i != 0 && length_i <= 8'd128 &&
                    valid_length_i != 0 && valid_length_i <= length_i &&
                    stats_mode_i <= 2) ? ST_READ_REQ : ST_DONE;
        status_q <= (desc_valid_i && length_i != 0 && length_i <= 8'd128 &&
                     valid_length_i != 0 && valid_length_i <= length_i &&
                     stats_mode_i <= 2) ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        mode_q <= stats_mode_i; length_q <= length_i;
        valid_length_q <= valid_length_i; src0_base_q <= src0_base_i;
        src1_base_q <= src1_base_i; dst_base_q <= dst_base_i;
        int16_mode_q <= int16_mode_i;
        score_exponent_q <= score_exponent_i;
        value_exponent_q <= value_exponent_i;
        index_q <= 0; lane_q <= 0; chunk_max_q <= 32'hff80_0000;
        running_max_q <= 32'hff80_0000; running_sum_q <= 0; old_scale_q <= 0;
        progress_q <= 0;
        read_kind_q <= stats_mode_i == 2 ? RD_MAGIC :
                       stats_mode_i == 1 ? RD_MAGIC : RD_SCORE;
        for (init_lane = 0; init_lane < 64; init_lane = init_lane + 1)
          lane_num_q[init_lane] <= 0;
      end else begin
        if (state_q == ST_DONE && done_ready_i) state_q <= ST_IDLE;
        if (state_q == ST_READ_REQ && request_fire) state_q <= ST_READ_RSP;
        if (state_q == ST_WRITE_REQ && request_fire) state_q <= ST_WRITE_RSP;

        if (response_fire && l1_rsp_status_i != 0) begin
          status_q <= l1_rsp_status_i == 3'd2 ? NPU_STATUS_BUS_DECERR :
                      l1_rsp_status_i == 3'd3 ? NPU_STATUS_BUS_SLVERR : NPU_STATUS_ADDR_FAULT;
          fault_addr_q <= {28'd0, l1_req_addr_o}; state_q <= ST_DONE;
        end else if (response_fire && state_q == ST_WRITE_RSP) begin
          progress_q <= progress_q + 1'b1;
          case (write_kind_q)
            WR_MAX: begin write_kind_q <= WR_SUM; write_addr_q <= dst_base_q + 20'd12; write_value_q <= running_sum_q; state_q <= ST_WRITE_REQ; end
            WR_SUM: begin write_kind_q <= WR_MAGIC; write_addr_q <= dst_base_q; write_value_q <= STATE_MAGIC; state_q <= ST_WRITE_REQ; end
            WR_MAGIC: begin write_kind_q <= WR_NUM; lane_q <= 0; write_addr_q <= dst_base_q + 20'd16; write_value_q <= lane_num_q[0]; state_q <= ST_WRITE_REQ; end
            WR_NUM: begin
              if (lane_q == 63) begin status_q <= NPU_STATUS_SUCCESS; state_q <= ST_DONE; end
              else begin lane_q <= lane_q + 1'b1; write_addr_q <= dst_base_q + 20'd16 + {12'd0, lane_q + 1'b1, 2'b00}; write_value_q <= lane_num_q[lane_q + 1'b1]; state_q <= ST_WRITE_REQ; end
            end
            WR_FINAL_NUM: begin
              if (lane_q == 63) begin status_q <= NPU_STATUS_SUCCESS; state_q <= ST_DONE; end
              else begin lane_q <= lane_q + 1'b1; read_kind_q <= RD_FINAL_NUM; state_q <= ST_READ_REQ; end
            end
            default: begin end
          endcase
        end else if (response_fire && state_q == ST_READ_RSP) begin
          case (read_kind_q)
            RD_MAGIC: begin
              if (response_value != STATE_MAGIC) begin status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE; end
              else if (mode_q == 2) begin read_kind_q <= RD_SUM; state_q <= ST_READ_REQ; end
              else begin read_kind_q <= RD_MAX; state_q <= ST_READ_REQ; end
            end
            RD_MAX: begin running_max_q <= response_value; read_kind_q <= RD_SUM; state_q <= ST_READ_REQ; end
            RD_SUM: begin
              running_sum_q <= response_value;
              if (mode_q == 2) begin math_context_q <= MC_RECIP; state_q <= ST_MATH_REQ; end
              else begin index_q <= 0; chunk_max_q <= 32'hff80_0000; read_kind_q <= RD_SCORE; state_q <= ST_READ_REQ; end
            end
            RD_SCORE: begin
              score_q <= response_value;
              if (fp32_less_than(chunk_max_q, response_value)) chunk_max_q <= response_value;
              if (index_q + 1'b1 < valid_length_q) begin index_q <= index_q + 1'b1; state_q <= ST_READ_REQ; end
              else begin
                merged_max_q <= fp32_less_than(running_max_q, fp32_less_than(chunk_max_q, response_value) ? response_value : chunk_max_q) ?
                    (fp32_less_than(chunk_max_q, response_value) ? response_value : chunk_max_q) : running_max_q;
                if (mode_q == 0 || running_sum_q == 0) begin lane_q <= 0; index_q <= 0; lane_acc_q <= 0; read_kind_q <= RD_LANE_SCORE; state_q <= ST_READ_REQ; end
                else begin math_context_q <= MC_OLD_DIFF; state_q <= ST_MATH_REQ; end
              end
            end
            RD_NUM: begin old_num_q <= response_value; math_context_q <= MC_OLD_NUM_SCALE; state_q <= ST_MATH_REQ; end
            RD_LANE_SCORE, RD_SUM_SCORE: begin score_q <= response_value; math_context_q <=
                read_kind_q == RD_SUM_SCORE ? MC_SUM_DIFF : MC_SCORE_DIFF; state_q <= ST_MATH_REQ; end
            RD_VALUE: begin value_q <= response_value; math_context_q <= MC_WEIGHT_VALUE; state_q <= ST_MATH_REQ; end
            RD_FINAL_NUM: begin old_num_q <= response_value; math_context_q <= MC_FINAL_SCALE; state_q <= ST_MATH_REQ; end
            default: begin status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE; end
          endcase
        end

        if (state_q == ST_MATH_REQ && math_seq_req_ready) state_q <= ST_MATH_RSP;
        if (state_q == ST_MATH_RSP && math_rsp_valid) begin
          math_result_q <= math_rsp_result;
          case (math_context_q)
            MC_RECIP: begin recip_q <= math_rsp_result; lane_q <= 0; read_kind_q <= RD_FINAL_NUM; state_q <= ST_READ_REQ; end
            MC_OLD_DIFF: begin math_context_q <= MC_OLD_EXP; state_q <= ST_MATH_REQ; end
            MC_OLD_EXP: begin
              old_scale_q <= math_rsp_result;
              lane_q <= 0; read_kind_q <= RD_NUM; state_q <= ST_READ_REQ;
            end
            MC_OLD_NUM_SCALE: begin lane_acc_q <= math_rsp_result; index_q <= 0; read_kind_q <= RD_LANE_SCORE; state_q <= ST_READ_REQ; end
            MC_SCORE_DIFF: begin math_context_q <= MC_SCORE_EXP; state_q <= ST_MATH_REQ; end
            MC_SCORE_EXP: begin weight_q <= math_rsp_result; read_kind_q <= RD_VALUE; state_q <= ST_READ_REQ; end
            MC_WEIGHT_VALUE: begin math_context_q <= MC_LANE_ADD; state_q <= ST_MATH_REQ; end
            MC_LANE_ADD: begin
              lane_acc_q <= math_rsp_result;
              if (index_q + 1'b1 < valid_length_q) begin index_q <= index_q + 1'b1; read_kind_q <= RD_LANE_SCORE; state_q <= ST_READ_REQ; end
              else begin lane_num_q[lane_q] <= math_rsp_result; if (lane_q == 63) begin math_context_q <= MC_SUM_SCALE; state_q <= ST_MATH_REQ; end else begin lane_q <= lane_q + 1'b1; index_q <= 0; if (mode_q == 0) begin lane_acc_q <= 0; read_kind_q <= RD_LANE_SCORE; state_q <= ST_READ_REQ; end else begin read_kind_q <= RD_NUM; state_q <= ST_READ_REQ; end end end
            end
            MC_SUM_SCALE: begin running_sum_q <= math_rsp_result; index_q <= 0; read_kind_q <= RD_SUM_SCORE; state_q <= ST_READ_REQ; end
            MC_SUM_DIFF: begin math_context_q <= MC_SUM_EXP; state_q <= ST_MATH_REQ; end
            MC_SUM_EXP: begin math_context_q <= MC_SUM_ADD; state_q <= ST_MATH_REQ; end
            MC_SUM_ADD: begin running_sum_q <= math_rsp_result; if (index_q + 1'b1 < valid_length_q) begin index_q <= index_q + 1'b1; read_kind_q <= RD_SUM_SCORE; state_q <= ST_READ_REQ; end else begin write_kind_q <= WR_MAX; write_addr_q <= dst_base_q + 20'd8; write_value_q <= merged_max_q; state_q <= ST_WRITE_REQ; end end
            MC_FINAL_SCALE: begin lane_num_q[lane_q] <= math_rsp_result; write_kind_q <= WR_FINAL_NUM; write_addr_q <= dst_base_q + 20'd16 + {12'd0, lane_q, 2'b00}; write_value_q <= math_rsp_result; state_q <= ST_WRITE_REQ; end
            default: begin end
          endcase
        end
      end
    end
  end
endmodule
