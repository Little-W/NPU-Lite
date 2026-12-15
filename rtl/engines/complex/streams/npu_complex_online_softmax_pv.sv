/* Online softmax/PV reduction for one attention chunk.
 *
 * Scores and values are raw binary32 bit patterns in L1.  The state record is
 * compatible with cmodel: +0 magic, +8 max, +12 sum and +16 numerators[64].
 * INIT_UPDATE starts a record, UPDATE merges a chunk and FINAL normalizes the
 * 64 numerators in place. Each score's exponential is computed once and reused
 * for all 64 value lanes; score-major traversal also reads the contiguous value
 * row instead of rescanning all scores separately for every output lane.
 * Weighted values accumulate through one FP32 FMA without an intermediate
 * rounded product or a second vector walk. The scalar datapath uses the shared
 * Complex math recipe (EXP, MUL, ADD, SUB and RECIP)
 * and an ordered, credit-bounded L1 value-read stream.
 */
module npu_complex_online_softmax_pv #(
  parameter int LANES=4,
  parameter logic [LANES-1:0] EXTERNAL_FMA_MASK = '0,
  parameter bit ENABLE_WEIGHT_STREAM = 1'b1,
  parameter bit ENABLE_VALUE_STREAM = 1'b1,
  parameter bit OVERLAP_VALUE_PREPARE = 1'b1,
  parameter bit PREFETCH_VALUE_DURING_VECTOR = 1'b1,
  parameter bit PIPELINE_SCORE_ROWS = 1'b1,
  parameter bit CONTINUOUS_SCORE_ROWS = 1'b1,
  parameter bit CONTINUOUS_VALUE_CHUNK = 1'b1
) (
  // 八lane模式使用独立128-bit V读取口；标量score/状态仍走原64-bit口。
  output wire logic wide_req_valid_o,input wire logic wide_req_ready_i,
  output wire logic [20:0] wide_req_addr_o,
  input wire logic wide_rsp_valid_i,output wire logic wide_rsp_ready_o,
  input wire logic [127:0] wide_rsp_data_i,input wire logic [2:0] wide_rsp_status_i,
  input  wire logic          clk_i,
  input  wire logic          reset_n,
  input  wire logic          task_valid_i,
  output wire logic          task_ready_o,
  input  wire logic          desc_valid_i,
  input  wire logic [20:0]   src0_base_i,
  input  wire logic [20:0]   src1_base_i,
  input  wire logic [20:0]   dst_base_i,
  input  wire logic [7:0]    length_i,
  input  wire logic [7:0]    valid_length_i,
  input  wire logic [1:0]    stats_mode_i,
  input  wire logic          int16_mode_i,
  input  wire logic [3:0]    score_exponent_i,
  input  wire logic [5:0]    value_exponent_i,
  output wire logic [LANES-1:0] fma_req_valid_o,
  input  wire logic [LANES-1:0] fma_req_ready_i,
  output wire logic [LANES*64-1:0] fma_req_a_o,
  output wire logic [LANES*64-1:0] fma_req_b_o,
  output wire logic [LANES*64-1:0] fma_req_c_o,
  output wire logic [LANES*6-1:0] fma_req_tag_o,
  input  wire logic [LANES-1:0] fma_rsp_valid_i,
  output wire logic [LANES-1:0] fma_rsp_ready_o,
  input  wire logic [LANES*64-1:0] fma_rsp_result_i,
  input  wire logic [LANES*6-1:0] fma_rsp_tag_i,
  output wire logic          math_req_valid_o,
  input  wire logic          math_req_ready_i,
  output wire logic [3:0]    math_operation_o,
  output wire logic [31:0]   math_operand0_o,
  output wire logic [31:0]   math_operand1_o,
  input  wire logic          math_rsp_valid_i,
  output wire logic          math_rsp_ready_o,
  input  wire logic [31:0]   math_result_i,
  output wire logic          done_valid_o,
  input  wire logic          done_ready_i,
  output wire logic [7:0]    done_status_o,
  output wire logic [47:0]   done_fault_addr_o,
  output wire logic [63:0]   done_progress_o,
  output wire logic          write_intent_o,
  output wire logic [20:0]   write_intent_addr_o,
  output wire logic          l1_req_valid_o,
  input  wire logic          l1_req_ready_i,
  output wire logic          l1_req_write_o,
  output wire logic [20:0]   l1_req_addr_o,
  output wire logic [63:0]   l1_req_wdata_o,
  output wire logic [7:0]    l1_req_wstrb_o,
  input  wire logic          l1_rsp_valid_i,
  output wire logic          l1_rsp_ready_o,
  input  wire logic [63:0]   l1_rsp_rdata_i,
  input  wire logic [2:0]    l1_rsp_status_i
);
  import npu_engine_pkg::*;
  localparam int BANK_BITS=$clog2(LANES);
  localparam int SLOT_BITS=6-BANK_BITS;
  localparam int GROUPS=64/LANES;
  localparam int VALUE_DATA_W=LANES==8 ? 128 : 64;
  initial if(LANES!=4 && LANES!=8)$fatal(1,"PV supports four or eight lanes");

  localparam logic [31:0] STATE_MAGIC = 32'h4f53_5056;
  localparam logic [3:0] MATH_EXP = 4'd4;
  localparam logic [3:0] MATH_MUL = 4'd6;
  localparam logic [3:0] MATH_ADD = 4'd8;
  localparam logic [3:0] MATH_SUB = 4'd9;
  localparam logic [3:0] MATH_RECIP = 4'd10;
  localparam logic [3:0] MATH_WEIGHT =
      npu_complex_math_seq_pkg::MATH_SUB_EXP_STREAM;
  localparam logic [1:0] ALU_SUB = 2'd1;
  localparam logic [1:0] ALU_MUL = 2'd2;

  typedef enum logic [4:0] {
    ST_IDLE, ST_READ_REQ, ST_READ_RSP, ST_MATH_REQ, ST_MATH_RSP,
    ST_WRITE_REQ, ST_WRITE_RSP, ST_VEC_MUL_PRIME, ST_VEC_MUL_ISSUE,
    ST_VEC_MUL_WAIT, ST_NUM_OUT_PRIME, ST_NUM_OUT_START,
    ST_MAX_DRAIN, ST_MERGE_MAX, ST_DONE, ST_VALUE_COMMIT, ST_VALUE_WAIT, ST_MATH_DRAIN,
    ST_WEIGHT_PRIME, ST_WEIGHT_STREAM, ST_WEIGHT_USE
  } state_t;
  typedef enum logic [3:0] {
    RD_NONE, RD_MAGIC, RD_MAX, RD_SUM, RD_NUM, RD_SCORE,
    RD_LANE_SCORE, RD_SUM_SCORE, RD_VALUE, RD_FINAL_NUM
  } read_kind_t;
  typedef enum logic [3:0] {
    MC_NONE, MC_OLD_DIFF, MC_OLD_EXP,
    MC_SCORE_DIFF, MC_SCORE_EXP,
    MC_SUM_SCALE, MC_SUM_DIFF, MC_SUM_EXP, MC_SUM_ADD,
    MC_RECIP
  } math_context_t;
  typedef enum logic [2:0] { WR_MAGIC, WR_MAX, WR_SUM, WR_NUM, WR_FINAL_NUM }
      write_kind_t;

  // One bounded read/commit stream runs while scalar EXP/sum math is busy.
  localparam logic [1:0] VALUE_REQ = 2'd0, VALUE_RSP = 2'd1,
                         VALUE_COMMIT = 2'd2, VALUE_DONE = 2'd3;
  logic value_prefetch_q, early_value_q;
  logic [7:0] value_index_q;
  logic math_inflight_q;
  logic [1:0] value_stage_q;
  wire scalar_l1_rsp_ready = (state_q == ST_READ_RSP) ||
                             (wr_in_write_phase && wr_addr_m_valid) ||
                             (value_prefetch_q && value_stage_q == VALUE_RSP);
  wire response_fire = l1_rsp_valid_i && !value_stream_owner && scalar_l1_rsp_ready;
  wire value_response_event = !ENABLE_VALUE_STREAM && value_prefetch_q &&
      value_stage_q == VALUE_RSP && response_fire;
  wire value_commit_event = !ENABLE_VALUE_STREAM && value_prefetch_q && value_stage_q == VALUE_COMMIT;
  wire value_frontend_busy;
  wire value_stream_owner = ENABLE_VALUE_STREAM && (value_prefetch_q || value_frontend_busy);
  wire value_stream_start = value_stream_owner && value_stage_q==VALUE_REQ;
  wire value_stream_ready, value_stream_req_valid, value_stream_rsp_ready;
  wire value_stream_beat, value_stream_done;
  wire [20:0] value_stream_addr,value_stream_fault;
  wire [2:0] value_stream_status;
  wire value_store_ready, value_store_pending;
  state_t state_q;
  read_kind_t read_kind_q;
  math_context_t math_context_q;
  write_kind_t write_kind_q;
  logic [1:0] mode_q;
  logic       int16_mode_q;
  logic [3:0] score_exponent_q;
  logic [5:0] value_exponent_q;
  // 实际参与归约的元素数，尾部 padding 不进入 Softmax/PV。
  logic [7:0] valid_length_q, index_q;
  logic [5:0] lane_q;
  logic [20:0] src0_base_q, src1_base_q, dst_base_q;
  logic [31:0] running_max_q, running_sum_q, merged_max_q, chunk_max_q;
  logic signed [15:0] chunk_max_i16_q;
  logic [31:0] chunk_max_value_q;
  logic score_max_valid_q, score_max_i16_q;
  logic [31:0] score_max_fp32_q;
  logic signed [15:0] score_max_int16_q;
  logic [31:0] score_q, weight_q, recip_q;
  // 每chunk暂存最多128项score和权重，使用标准同步BRAM，不清空数据阵列。
  logic [7:0] weight_issue_q,weight_retire_q;
  // 极短行的EXP启动无法摊薄；按数据宽度/有效长度选择执行路径，不改变数值合同。
  logic weight_stream_q;
  logic [31:0] score_buffer_rdata,weight_buffer_rdata;
  wire weight_pass=weight_stream_q && state_q==ST_WEIGHT_STREAM;
  wire weight_issue=weight_pass && math_req_valid_o && math_req_ready_i;
  wire weight_retire=weight_pass && math_rsp_valid_i && math_rsp_ready_o;
  wire weight_read=weight_stream_q && state_q==ST_READ_REQ &&
      read_kind_q==RD_LANE_SCORE;
  logic [31:0] old_scale_q;
  logic old_rescale_q;
  logic final_scale_q;
  logic [31:0] math_result_q;
  logic [31:0] magic_response_q;
  logic magic_check_pending_q;
  logic [2:0] response_byte_offset_q;
  logic [63:0] lane_num_valid_q;
  logic [31:0] lane_num_bank_rdata [0:LANES-1];
  logic [LANES-1:0] lane_num_bank_write_valid;
  logic [LANES-1:0][SLOT_BITS-1:0] lane_num_bank_write_addr;
  logic [LANES-1:0][31:0] lane_num_bank_write_data;
  logic [LANES-1:0][SLOT_BITS-1:0] lane_num_bank_read_addr;
  logic lane_num_bank_read_valid;
  logic [5:0] lane_num_read_index;
  // 四个 bank 轮转写回，只需保存 bank 编号。
  logic [BANK_BITS-1:0] lane_num_output_index_q;
  logic [LANES-1:0] lane_num_bank_valid_q;
  /* 四个单读单写 bank 保存一个 64 元素 V 行；另一组 bank 保存 FP32 分子。
   * 两组同步读取为同一拍 FMA 提供 V 和旧分子，结果直接写回分子 bank。 */
  logic [31:0] pv_bank_rdata [0:LANES-1];
  logic [LANES-1:0][SLOT_BITS-1:0] pv_bank_read_addr;
  logic pv_bank_read_valid;
  logic [5:0] vector_base_q;
  logic [4:0] vector_issue_count_q;
  // 已接受但尚未返回的四通道事务；状态前进后仍必须接收写回。
  logic [4:0] vector_pending_q;
  logic       vector_pending_nonzero_q;
  logic next_value_prepared_q;
  logic [GROUPS-1:0] numerator_pending_q;
  logic vector_operands_valid_q;
  // 同步RAM输出已经锁住的旧V槽可以复用，不必等FMA接收；反压期间读口保持。
  logic [4:0] value_read_quads_q;
  logic row_prepare_q;
  wire numerator_operand_ready,numerator_bypass_valid;
  wire [LANES-1:0][31:0] numerator_bypass_data;
  wire sum_active,sum_ready,sum_req,sum_rsp_ready,sum_update;
  wire [31:0] sum_weight,sum_operand,sum_rhs,sum_result;
  wire next_row_eligible=OVERLAP_VALUE_PREPARE && ENABLE_VALUE_STREAM && weight_stream_q &&
      !old_rescale_q && index_q+1'b1<valid_length_q;
  wire sum_start=PIPELINE_SCORE_ROWS && PREFETCH_VALUE_DURING_VECTOR && next_row_eligible &&
      (state_q==ST_VEC_MUL_PRIME || row_prepare_q);
  wire vector_launch=state_q==ST_VALUE_WAIT &&
      value_stage_q==VALUE_DONE &&
      (!sum_active || sum_ready) &&
      (PIPELINE_SCORE_ROWS || !vector_pending_nonzero_q);
  // 完整V行和sum就绪后预读下一行；旧分子未退休时由RAW旁路阻止实际发射。
  // 使用已有的行完成寄存状态，不把L1响应ready/转换提交的组合逻辑
  // 串入下一行分子BRAM地址。最多多等一个边界拍，行内FMA仍可逐拍发射。
  wire row_handoff=CONTINUOUS_SCORE_ROWS && PIPELINE_SCORE_ROWS &&
      vec_issue_fire && vector_issue_count_q==GROUPS-1 && next_row_eligible && sum_ready &&
      value_stage_q==VALUE_DONE;
  // launch/handoff要求sum为空闲或READY，task_start时主状态为IDLE且禁止请求。
  // 因而clear与REQUEST互斥，不能让V响应ready绕经clear污染math操作码/准入反馈。
  npu_complex_pv_sum_prepare #(.CLEAR_EXCLUDES_REQUEST(1'b1)) u_next_sum(
    .clk_i,.reset_n,.clear_i(task_start || vector_launch || row_handoff),.start_i(sum_start),
    .allow_request_i(state_q!=ST_IDLE && state_q!=ST_MATH_DRAIN && state_q!=ST_DONE),
    .weight_i(weight_buffer_rdata),.sum_i(running_sum_q),.active_o(sum_active),.ready_o(sum_ready),
    .weight_o(sum_weight),.req_valid_o(sum_req),.req_ready_i(math_req_ready_i),
    .req_sum_o(sum_operand),.req_weight_o(sum_rhs),.rsp_valid_i(math_rsp_valid_i),
    .rsp_ready_o(sum_rsp_ready),.rsp_sum_i(math_result_i),.sum_valid_o(sum_update),.sum_o(sum_result));
  logic score_cache_valid_q;
  logic [63:0] score_cache_word_q;
  logic [7:0] score_cache_base_q;
  logic num_cache_valid_q;
  logic [63:0] num_cache_word_q;
  logic [17:0] num_cache_beat_q;
  // A numerator walk starts at state+16 and advances four bytes per retired
  // element. Keeping its physical address registered removes two base/offset
  // adders from cache-hit -> request-valid -> L1 queue feedback.
  logic [20:0] num_read_addr_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [15:0] progress_q;
  logic [31:0] write_value_q;
  logic [31:0] write_value_hi_q;
  logic        write_wide_q;
  logic [20:0] write_addr_q;
  // 写回流水在途地址队列与首错锁存：支持 64-bit 合并写回与精确故障地址/进度记录。
  logic        wr_fault_q;
  wire         wr_addr_s_ready;
  wire         wr_addr_m_valid;
  wire [21:0]  wr_addr_m_entry;
  wire         wr_addr_m_wide = wr_addr_m_entry[21];
  wire [20:0]  wr_addr_m_data = wr_addr_m_entry[20:0];
  wire         wr_addr_empty_after;
  wire         dst_wide_aligned = !dst_base_q[2];

  logic [3:0] math_operation;
  logic [31:0] math_operand0, math_operand1;
  wire math_rsp_valid = math_rsp_valid_i;
  wire [31:0] math_rsp_result = math_result_i;
  logic [LANES-1:0] vec_fma_s_ready, vec_fma_m_valid;
  logic [63:0] vec_fma_m_result [0:LANES-1];
  logic [5:0] vec_fma_m_tag [0:LANES-1];

  wire vec_fma_all_ready = &vec_fma_s_ready;
  wire vec_fma_all_valid = &vec_fma_m_valid;
  // 操作数已齐备与RAW可读分开表意；仿真可据此前者统计真实反馈等待。
  wire vec_operands_eligible = state_q == ST_VEC_MUL_ISSUE &&
      vector_issue_count_q < 5'(GROUPS) && vector_operands_valid_q;
  wire vec_fma_issue = vec_operands_eligible && numerator_operand_ready;
  wire vec_issue_fire = vec_fma_issue && vec_fma_all_ready;
  wire vec_retire_fire = vec_fma_all_valid && vector_pending_nonzero_q;
  wire next_row_advance=vec_issue_fire && vector_issue_count_q==GROUPS-1 && next_row_eligible;
  wire [LANES-1:0][31:0] numerator_retire_data;
  for(genvar n=0;n<LANES;n++)assign numerator_retire_data[n]=vec_fma_m_result[n][31:0];
  npu_complex_pv_numerator_bypass #(.LANES(LANES)) u_numerator_bypass(
    .clk_i,.reset_n,.clear_i(task_start),.read_i(pv_bank_read_valid),
    .read_slot_i(pv_bank_read_addr[0]),.operand_valid_i(vector_operands_valid_q),
    .operand_slot_i(vector_base_q[5:BANK_BITS]),.operand_pending_i(numerator_pending_q[vector_base_q[5:BANK_BITS]]),
    .retire_i(vec_retire_fire),.retire_slot_i(vec_fma_m_tag[0][5:BANK_BITS]),
    .retire_data_i(numerator_retire_data),.operand_ready_o(numerator_operand_ready),
    .bypass_valid_o(numerator_bypass_valid),.bypass_data_o(numerator_bypass_data));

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

  function automatic logic fp32_less_than_local(
    input logic [31:0] lhs,
    input logic [31:0] rhs
  );
    logic lhs_nan, rhs_nan, magnitude_less, magnitude_greater;
    begin
      lhs_nan = (&lhs[30:23]) && (|lhs[22:0]);
      rhs_nan = (&rhs[30:23]) && (|rhs[22:0]);
      magnitude_less = (lhs[30:23] < rhs[30:23]) ||
          ((lhs[30:23] == rhs[30:23]) && (lhs[22:0] < rhs[22:0]));
      magnitude_greater = (lhs[30:23] > rhs[30:23]) ||
          ((lhs[30:23] == rhs[30:23]) && (lhs[22:0] > rhs[22:0]));
      if (lhs_nan || rhs_nan ||
          ((lhs[30:0] == 0) && (rhs[30:0] == 0)) || lhs == rhs)
        fp32_less_than_local = 1'b0;
      else if (lhs[31] != rhs[31])
        fp32_less_than_local = lhs[31];
      else if (!lhs[31])
        fp32_less_than_local = magnitude_less;
      else
        fp32_less_than_local = magnitude_greater;
    end
  endfunction

  wire task_start = task_valid_i && task_ready_o;
  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  wire score_read_kind = read_kind_q == RD_SCORE ||
                         read_kind_q == RD_LANE_SCORE ||
                         read_kind_q == RD_SUM_SCORE;
  wire num_read_kind = read_kind_q == RD_NUM || read_kind_q == RD_FINAL_NUM;
  // 分数缓存始终覆盖一个对齐64-bit beat；按行内高位tag命中即可，
  // 不再将index串入“base+元素数”及两个范围比较的控制关键路径。
  wire score_cache_hit = score_cache_valid_q && score_read_kind &&
      (int16_mode_q ? index_q[7:2]==score_cache_base_q[7:2]
                    : index_q[7:1]==score_cache_base_q[7:1]);
  wire [2:0] cache_score_byte_offset = int16_mode_q
      ? {index_q[1:0],1'b0} : {index_q[0],2'b00};
  wire [31:0] cached_score_value = int16_mode_q
      ? npu_complex_scaled_i16_pkg::scaled_i16_to_fp32(
          response_int16(score_cache_word_q,cache_score_byte_offset),
          {{2{score_exponent_q[3]}},score_exponent_q})
      : (cache_score_byte_offset[2]
          ? score_cache_word_q[63:32] : score_cache_word_q[31:0]);
  wire [20:0] read_addr =
      (read_kind_q == RD_SCORE || read_kind_q == RD_LANE_SCORE ||
       read_kind_q == RD_SUM_SCORE)
        ? (int16_mode_q
            ? src0_base_q + {11'd0, index_q[7:3], 4'b0000} +
              {16'd0, index_q[2:0], 1'b0}
            : src0_base_q + {10'd0, index_q[7:1], 3'b000} +
              {17'd0, index_q[0], 2'b00}) :
      (read_kind_q == RD_VALUE)
        ? (int16_mode_q
            ? src1_base_q + {5'd0, index_q, 7'd0} +
              {13'd0, lane_q, 1'b0}
            : src1_base_q + {4'd0, index_q, 8'd0} +
              {12'd0, lane_q, 2'b00}) :
      (read_kind_q == RD_NUM || read_kind_q == RD_FINAL_NUM)
        ? num_read_addr_q :
       (read_kind_q == RD_MAX ? dst_base_q + 20'd8 :
       read_kind_q == RD_SUM ? dst_base_q + 20'd12 : dst_base_q);
  wire [31:0] cached_num_value = read_addr[2]
      ? num_cache_word_q[63:32] : num_cache_word_q[31:0];
  wire num_cache_hit = num_cache_valid_q && num_read_kind &&
      num_cache_beat_q == read_addr[20:3];
  wire request_cache_hit = !weight_read && (score_cache_hit || num_cache_hit);
  // 命中 64-bit 行缓存时在 ST_READ_REQ 当拍直接退休，省去 ST_READ_RSP 往返气泡。
  wire cache_hit_retire = (state_q == ST_READ_REQ) && request_cache_hit;
  wire read_response_event = (state_q == ST_READ_RSP && response_fire) ||
      cache_hit_retire || value_response_event;
  wire [31:0] response_raw_value = response_byte_offset_q[2] ? l1_rsp_rdata_i[63:32] :
                                                         l1_rsp_rdata_i[31:0];
  wire [31:0] response_value = cache_hit_retire
      ? (score_cache_hit ? cached_score_value : cached_num_value) : int16_mode_q &&
      (read_kind_q == RD_SCORE || read_kind_q == RD_LANE_SCORE ||
       read_kind_q == RD_SUM_SCORE || read_kind_q == RD_VALUE)
      ? npu_complex_scaled_i16_pkg::scaled_i16_to_fp32(
          response_int16(l1_rsp_rdata_i, response_byte_offset_q),
          read_kind_q == RD_VALUE ? value_exponent_q :
            {{2{score_exponent_q[3]}}, score_exponent_q})
      : response_raw_value;
  wire signed [15:0] response_score_i16 = cache_hit_retire
      ? response_int16(score_cache_word_q, cache_score_byte_offset)
      : response_int16(l1_rsp_rdata_i, response_byte_offset_q);
  wire [31:0] chunk_max_value = int16_mode_q
      ? npu_complex_scaled_i16_pkg::scaled_i16_to_fp32(chunk_max_i16_q,
                             {{2{score_exponent_q[3]}}, score_exponent_q})
      : chunk_max_q;

  if(ENABLE_WEIGHT_STREAM) begin:g_weight_buffer
    npu_sync_sdp_ram #(.WIDTH(32),.DEPTH(128),.BLOCK_RAM(1'b1)) u_score (
      .clk_i,.write_valid_i(read_response_event && read_kind_q==RD_SCORE &&
          (cache_hit_retire || l1_rsp_status_i==0)),
      .write_addr_i(index_q[6:0]),.write_data_i(response_value),
      .read_valid_i(state_q==ST_WEIGHT_PRIME ||
          (weight_issue && weight_issue_q+1'b1<valid_length_q)),
      .read_addr_i(state_q==ST_WEIGHT_PRIME ? 7'd0 : weight_issue_q[6:0]+7'd1),
      .read_data_o(score_buffer_rdata));
    npu_sync_sdp_ram #(.WIDTH(32),.DEPTH(128),.BLOCK_RAM(1'b1)) u_weight (
      .clk_i,.write_valid_i(weight_retire),.write_addr_i(weight_retire_q[6:0]),
      .write_data_i(math_result_i),.read_valid_i(weight_read || sum_start),
      .read_addr_i(sum_start ? index_q[6:0]+7'd1 : index_q[6:0]),.read_data_o(weight_buffer_rdata));
  end else begin:g_scalar_weight
    assign score_buffer_rdata=32'd0;
    assign weight_buffer_rdata=32'd0;
  end

  // Gather all elements of a returned physical beat into the four existing
  // banks. Head/tail beats may start halfway through the 64-element row.
  wire [2:0] value_byte_offset = response_byte_offset_q;
  wire [2:0] value_count_in_beat = int16_mode_q
      ? 3'd4 - {1'b0, value_byte_offset[2:1]}
      : 3'd2 - {2'b0, value_byte_offset[2]};
  wire [6:0] value_lanes_left = 7'd64 - {1'b0, lane_q};
  wire [2:0] value_intake_count = value_lanes_left < {4'd0, value_count_in_beat}
      ? value_lanes_left[2:0] : value_count_in_beat;
  wire [6:0] value_next_lane = {1'b0, lane_q} + {4'd0, value_intake_count};
  always_comb begin
    pv_bank_read_addr = '0;
    // V可先读；分子read-first的同拍写回由专用旁路修正，实际发射仍检查RAW。
    pv_bank_read_valid=(state_q==ST_VEC_MUL_PRIME ||
        (state_q==ST_VEC_MUL_ISSUE && !vector_operands_valid_q));
    for(integer bank=0;bank<LANES;bank++)pv_bank_read_addr[bank]=vector_base_q[5:BANK_BITS];
    if(vec_issue_fire && vector_issue_count_q<GROUPS-1)begin
      pv_bank_read_valid=1;
      for(integer bank=0;bank<LANES;bank++)pv_bank_read_addr[bank]=vector_base_q[5:BANK_BITS]+4'd1;
    end

    if(row_handoff || vector_launch)begin
      pv_bank_read_valid=1;
      pv_bank_read_addr='0;
    end
  end

  always_comb begin
    lane_num_bank_write_valid = '0;
    lane_num_bank_write_addr = '0;
    lane_num_bank_write_data = '0;
    lane_num_bank_read_addr = '0;
    lane_num_bank_read_valid = 1'b0;
    lane_num_read_index = 6'd0;

    // V 与分子各自的 bank 同步预取，为融合乘加同时提供输入。
    if (!old_rescale_q && (state_q == ST_VEC_MUL_PRIME || state_q == ST_VEC_MUL_ISSUE || vector_launch)) begin
      lane_num_bank_read_valid = pv_bank_read_valid;
      lane_num_read_index = {pv_bank_read_addr[0],{BANK_BITS{1'b0}}};
    end else if (state_q == ST_NUM_OUT_PRIME) begin
      lane_num_bank_read_valid = 1'b1;
      lane_num_read_index = 6'd0;
    end else if (state_q == ST_NUM_OUT_START) begin
      // 模式 2 首拍输出 lane0(或 lane0..1) 时提前预读下一拍槽位，保证写回流水每拍连续发射。
      lane_num_bank_read_valid = 1'b1;
      lane_num_read_index = dst_wide_aligned ? 6'd2 : 6'd1;
    end else if (state_q == ST_WRITE_REQ && request_fire) begin
      if ((write_kind_q == WR_MAX && write_wide_q) || write_kind_q == WR_SUM) begin
        lane_num_bank_read_valid = 1'b1;
        lane_num_read_index = 6'd0;
      end else if (write_kind_q == WR_MAGIC) begin
        lane_num_bank_read_valid = 1'b1;
        lane_num_read_index = dst_wide_aligned ? 6'd2 : 6'd1;
      end else if (write_kind_q == WR_NUM) begin
        if (write_wide_q && lane_q < 6'd60) begin
          lane_num_bank_read_valid = 1'b1;
          lane_num_read_index = lane_q + 6'd4;
        end else if (!write_wide_q && lane_q < 6'd62) begin
          lane_num_bank_read_valid = 1'b1;
          lane_num_read_index = lane_q + 6'd2;
        end
      end
    end

    for (integer bank = 0; bank < LANES; bank++) begin
      lane_num_bank_read_addr[bank] = lane_num_read_index[5:BANK_BITS];
      if (vec_retire_fire) begin
        lane_num_bank_write_valid[bank] = 1'b1;
        lane_num_bank_write_addr[bank] = vec_fma_m_tag[bank][5:BANK_BITS];
        lane_num_bank_write_data[bank] = vec_fma_m_result[bank][31:0];
      end
    end
  end

  wire [LANES-1:0][31:0] value_store_rdata;
  npu_complex_pv_value_frontend #(.LANES(LANES),.DATA_W(VALUE_DATA_W)) u_value_frontend(
    .clk_i,.reset_n,.clear_i(task_start),.int16_i(int16_mode_q),.exponent_i(value_exponent_q),
    .stream_enable_i(ENABLE_VALUE_STREAM),
    .continuous_i(CONTINUOUS_VALUE_CHUNK && weight_stream_q && CONTINUOUS_SCORE_ROWS &&
        PIPELINE_SCORE_ROWS && PREFETCH_VALUE_DURING_VECTOR && OVERLAP_VALUE_PREPARE),
    .start_valid_i(value_stream_start),.start_ready_o(value_stream_ready),
    .source_base_i(src1_base_q),.requested_row_i(value_index_q),.consumer_row_i(index_q),
    .row_count_i(valid_length_q),.busy_o(value_frontend_busy),
    .row_done_o(value_stream_done),.status_o(value_stream_status),.fault_addr_o(value_stream_fault),
    .req_valid_o(value_stream_req_valid),.req_ready_i((LANES==8 ? wide_req_ready_i : l1_req_ready_i) && value_stream_owner),
    .req_addr_o(value_stream_addr),.rsp_valid_i((LANES==8 ? wide_rsp_valid_i : l1_rsp_valid_i) && value_stream_owner),
    .rsp_ready_o(value_stream_rsp_ready),.rsp_data_i(LANES==8 ? VALUE_DATA_W'(wide_rsp_data_i) : VALUE_DATA_W'(l1_rsp_rdata_i)),
    .rsp_status_i(LANES==8 ? wide_rsp_status_i : l1_rsp_status_i),
    .beat_valid_o(value_stream_beat),.beat_ready_o(value_store_ready),
    .legacy_data_i(l1_rsp_rdata_i),.legacy_intake_i(read_response_event && read_kind_q==RD_VALUE && l1_rsp_status_i==0),
    .legacy_offset_i(value_byte_offset),.legacy_lane_i(lane_q),
    .overwrite_guard_i(early_value_q && state_q==ST_VEC_MUL_ISSUE),
    // index在旧行最后一组发射时前进，因此覆盖保护以当前行已从BRAM读出的V组数为准（纯寄存路径）。
    .consumed_quads_i(state_q==ST_VEC_MUL_PRIME || state_q==ST_VEC_MUL_ISSUE ?
        (CONTINUOUS_SCORE_ROWS ? value_read_quads_q : vector_issue_count_q) : 5'd0),
    .scalar_write_valid_i(read_response_event && (read_kind_q==RD_NUM || read_kind_q==RD_FINAL_NUM)),
    .scalar_write_lane_i(lane_q),.scalar_write_data_i(response_value),
    .read_valid_i(pv_bank_read_valid),.read_addr_i(pv_bank_read_addr[0]),
    .read_data_o(value_store_rdata),.write_pending_o(value_store_pending));
  for(genvar bank=0;bank<LANES;bank++)assign pv_bank_rdata[bank]=value_store_rdata[bank];

  for (genvar bank = 0; bank < LANES; bank++) begin : g_lane_num_bank
    // 分子bank保持同步单拍读，使用BRAM消除LUTRAM读口短路径。
    npu_sync_sdp_ram #(.WIDTH(32), .DEPTH(GROUPS), .BLOCK_RAM(1'b1)) u_lane_num (
      .clk_i(clk_i), .write_valid_i(lane_num_bank_write_valid[bank]),
      .write_addr_i(lane_num_bank_write_addr[bank]),
      .write_data_i(lane_num_bank_write_data[bank]),
      .read_valid_i(lane_num_bank_read_valid),
      .read_addr_i(lane_num_bank_read_addr[bank]),
      .read_data_o(lane_num_bank_rdata[bank])
    );
  end

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = {48'd0, progress_q};
  assign wide_req_valid_o=LANES==8 && value_stream_owner && value_stream_req_valid;
  assign wide_req_addr_o=value_stream_addr;
  assign wide_rsp_ready_o=LANES==8 && value_stream_owner && value_stream_rsp_ready;
  wire wr_in_write_phase = (state_q == ST_WRITE_REQ) || (state_q == ST_WRITE_RSP);
  wire wr_can_issue = (state_q == ST_WRITE_REQ) && wr_addr_s_ready && !wr_fault_q;
  wire wr_issue_fire = wr_can_issue && l1_req_ready_i;
  wire wr_rsp_fire = response_fire && !value_stream_owner && wr_in_write_phase && wr_addr_m_valid;

  npu_sync_fifo #(
    .WIDTH(22),
    .DEPTH(8),
    .REGISTER_STORAGE(1'b1)
  ) u_wr_addr_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(task_start),
    .s_valid_i(wr_issue_fire),
    .s_ready_o(wr_addr_s_ready),
    .s_data_i({write_wide_q, write_addr_q[20:3], 3'b000}),
    .m_valid_o(wr_addr_m_valid),
    .m_ready_i(wr_rsp_fire),
    .m_data_o(wr_addr_m_entry),
    .empty_after_o(wr_addr_empty_after)
  );

  assign l1_req_valid_o = value_stream_owner ? (LANES==8 ? 1'b0 : value_stream_req_valid) :
                         (state_q == ST_READ_REQ && !request_cache_hit && !weight_read) ||
                          wr_can_issue ||
                          (value_prefetch_q && value_stage_q == VALUE_REQ);
  assign l1_req_write_o = wr_can_issue;
  assign l1_req_addr_o = value_stream_owner ? value_stream_addr :
                         state_q == ST_WRITE_REQ ? {write_addr_q[20:3], 3'b000} :
                         {read_addr[20:3], 3'b000};
  assign l1_req_wdata_o = write_wide_q ? {write_value_hi_q, write_value_q} :
                          (write_addr_q[2] ? {write_value_q, 32'd0} :
                                             {32'd0, write_value_q});
  assign l1_req_wstrb_o = wr_can_issue
      ? (write_wide_q ? 8'hff : (write_addr_q[2] ? 8'hf0 : 8'h0f)) : 8'd0;
  assign l1_rsp_ready_o = value_stream_owner ? (LANES==8 ? 1'b0 : value_stream_rsp_ready) :
                          scalar_l1_rsp_ready;
  assign write_intent_o = wr_can_issue;
  assign write_intent_addr_o = write_addr_q;

  always_comb begin
    math_operation = MATH_ADD;
    math_operand0 = 32'd0;
    math_operand1 = 32'd0;
    case (math_context_q)
      MC_OLD_DIFF: begin math_operation = MATH_SUB; math_operand0 = running_max_q; math_operand1 = merged_max_q; end
      MC_OLD_EXP: begin math_operation = MATH_EXP; math_operand0 = math_result_q; end
      MC_SCORE_DIFF, MC_SUM_DIFF: begin math_operation = MATH_SUB; math_operand0 = score_q; math_operand1 = merged_max_q; end
      MC_SCORE_EXP, MC_SUM_EXP: begin math_operation = MATH_EXP; math_operand0 = math_result_q; end
      MC_SUM_SCALE: begin math_operation = MATH_MUL; math_operand0 = running_sum_q; math_operand1 = old_scale_q; end
      MC_SUM_ADD: begin math_operation = MATH_ADD; math_operand0 = running_sum_q; math_operand1 = math_result_q; end
      MC_RECIP: begin math_operation = MATH_RECIP; math_operand0 = running_sum_q; end
      default: begin end
    endcase
  end

  assign math_req_valid_o = sum_req || state_q == ST_MATH_REQ ||
      (weight_pass && weight_issue_q<valid_length_q);
  assign math_rsp_ready_o = state_q == ST_MATH_RSP || state_q == ST_MATH_DRAIN || weight_pass || sum_rsp_ready;
  assign math_operation_o = sum_req ? MATH_ADD : weight_pass ? MATH_WEIGHT : math_operation;
  assign math_operand0_o = sum_req ? sum_operand : weight_pass ? score_buffer_rdata : math_operand0;
  assign math_operand1_o = sum_req ? sum_rhs : weight_pass ? merged_max_q : math_operand1;

  genvar vec_lane;
  generate
    for (vec_lane = 0; vec_lane < LANES; vec_lane = vec_lane + 1) begin : g_vec_fma
      assign fma_req_valid_o[vec_lane] = vec_fma_issue;
      assign fma_req_a_o[vec_lane*64 +: 64] =
          {32'd0, pv_bank_rdata[vec_lane]};
      assign fma_req_b_o[vec_lane*64 +: 64] =
          {32'd0, old_rescale_q ? (final_scale_q ? recip_q : old_scale_q) : weight_q};
      assign fma_req_c_o[vec_lane*64 +: 64] =
          {32'd0, old_rescale_q ? 32'd0 :
            numerator_bypass_valid ? numerator_bypass_data[vec_lane] :
            (lane_num_bank_valid_q[vec_lane] ?
              lane_num_bank_rdata[vec_lane] : 32'd0)};
      assign fma_req_tag_o[vec_lane*6 +: 6] = vector_base_q;
      assign fma_rsp_ready_o[vec_lane] = 1'b1;
      if (EXTERNAL_FMA_MASK[vec_lane]) begin : g_external_fma
        assign vec_fma_s_ready[vec_lane] = fma_req_ready_i[vec_lane];
        assign vec_fma_m_valid[vec_lane] = fma_rsp_valid_i[vec_lane];
        assign vec_fma_m_result[vec_lane] =
            fma_rsp_result_i[vec_lane*64 +: 64];
        assign vec_fma_m_tag[vec_lane] = fma_rsp_tag_i[vec_lane*6 +: 6];
      end else begin : g_local_fma
        npu_mixed_fma_pipeline #(.TAG_WIDTH(6)) u_fma (
          .clk_i(clk_i), .reset_n(reset_n),
          .clear_i(state_q == ST_IDLE),
          .s_valid_i(vec_fma_issue), .s_ready_o(vec_fma_s_ready[vec_lane]),
          .s_fp16_i(1'b0),
          .s_a_i(fma_req_a_o[vec_lane*64 +: 64]),
          .s_b_i(fma_req_b_o[vec_lane*64 +: 64]),
          .s_c_i(fma_req_c_o[vec_lane*64 +: 64]),
          .s_a_i32_i(1'b0), .s_a_fraction_bits_i(5'd0),
          .s_tag_i(vector_base_q),
          .m_valid_o(vec_fma_m_valid[vec_lane]),
          .m_ready_i(1'b1),
          .m_result_o(vec_fma_m_result[vec_lane]),
          .m_tag_o(vec_fma_m_tag[vec_lane])
        );
      end
    end
  endgenerate

  integer init_lane;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE; read_kind_q <= RD_NONE; math_context_q <= MC_NONE;
      value_prefetch_q <= 1'b0; value_stage_q <= VALUE_DONE;
      early_value_q<=0;value_index_q<=0;
      math_inflight_q <= 1'b0;
      write_kind_q <= WR_MAGIC; mode_q <= 0; int16_mode_q <= 1'b0;
      score_exponent_q <= 4'd0; value_exponent_q <= 6'd0;
      valid_length_q <= 0; index_q <= 0;
      lane_q <= 0; src0_base_q <= 0; src1_base_q <= 0; dst_base_q <= 0;
      vector_base_q <= 0;
      running_max_q <= 32'hff80_0000; running_sum_q <= 0; merged_max_q <= 32'hff80_0000;
      chunk_max_q <= 32'hff80_0000; chunk_max_i16_q <= -16'sd32768;
      chunk_max_value_q <= 32'hff80_0000;
      score_max_valid_q <= 1'b0; score_max_i16_q <= 1'b0;
      score_max_fp32_q <= 32'd0; score_max_int16_q <= -16'sd32768;
      score_q <= 0; weight_q <= 0;
      weight_issue_q<=0;weight_retire_q<=0;
      weight_stream_q<=1'b0;
      old_scale_q <= 0;
      old_rescale_q <= 1'b0; final_scale_q <= 1'b0; recip_q <= 0;
      math_result_q <= 0; magic_response_q <= 0;
      magic_check_pending_q <= 1'b0;
      write_value_q <= 0; write_value_hi_q <= 0; write_wide_q <= 1'b0;
      write_addr_q <= 0; wr_fault_q <= 1'b0;
      score_cache_valid_q <= 1'b0;
      score_cache_word_q <= 64'd0;
      score_cache_base_q <= 8'd0;
      num_cache_valid_q <= 1'b0; num_cache_word_q <= 64'd0;
      num_cache_beat_q <= 18'd0;
      response_byte_offset_q <= 3'd0;
      status_q <= NPU_STATUS_SUCCESS; fault_addr_q <= 0; progress_q <= 0;
      lane_num_valid_q <= 64'd0;
      lane_num_bank_valid_q <= '0;
      lane_num_output_index_q <= 2'd0;
      vector_issue_count_q <= 0;
      vector_pending_q<=0;vector_pending_nonzero_q<=1'b0;next_value_prepared_q<=0;
      numerator_pending_q<=0;vector_operands_valid_q<=0;
      value_read_quads_q<=0;row_prepare_q<=0;
      vector_base_q <= 0;
    end else begin
      if (task_start) begin
        fault_addr_q <= 48'd0;
        value_prefetch_q <= 1'b0; value_stage_q <= VALUE_DONE;
      early_value_q<=0;value_index_q<=0;
      math_inflight_q <= 1'b0;
        state_q <= (desc_valid_i && length_i != 0 && length_i <= 8'd128 &&
                    valid_length_i != 0 && valid_length_i <= length_i &&
                    stats_mode_i <= 2) ? ST_READ_REQ : ST_DONE;
        status_q <= (desc_valid_i && length_i != 0 && length_i <= 8'd128 &&
                     valid_length_i != 0 && valid_length_i <= length_i &&
                     stats_mode_i <= 2) ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        mode_q <= stats_mode_i;
        valid_length_q <= valid_length_i; src0_base_q <= src0_base_i;
        src1_base_q <= src1_base_i; dst_base_q <= dst_base_i;
        int16_mode_q <= int16_mode_i;
        score_exponent_q <= score_exponent_i;
        value_exponent_q <= value_exponent_i;
        score_cache_valid_q <= 1'b0;
        num_cache_valid_q <= 1'b0;
        num_read_addr_q <= dst_base_i + 20'd16;
        write_wide_q <= 1'b0;
        index_q <= 0; lane_q <= 0; chunk_max_q <= 32'hff80_0000;
        chunk_max_i16_q <= -16'sd32768;
        score_max_valid_q <= 1'b0;
        magic_check_pending_q <= 1'b0;
        vector_base_q <= 0;
        vector_issue_count_q <= 0;
        vector_pending_q<=0;vector_pending_nonzero_q<=1'b0;next_value_prepared_q<=0;
      numerator_pending_q<=0;vector_operands_valid_q<=0;
      value_read_quads_q<=0;row_prepare_q<=0;
        running_max_q <= 32'hff80_0000; running_sum_q <= 0; old_scale_q <= 0;
        old_rescale_q <= 1'b0; final_scale_q <= 1'b0;
        progress_q <= 0;
        weight_issue_q<=0;weight_retire_q<=0;
        wr_fault_q <= 1'b0;
        // INT16 与 FP32 V 均启用权重流与连续 chunk 预取，消除标量 EXP/SUM 串行气泡。
        weight_stream_q <= ENABLE_WEIGHT_STREAM && valid_length_i >= 8'd2;
        read_kind_q <= stats_mode_i == 2 ? RD_MAGIC :
                       stats_mode_i == 1 ? RD_MAGIC : RD_SCORE;
        lane_num_valid_q <= 64'd0;
        lane_num_bank_valid_q <= '0;
      end else begin
        row_prepare_q<=0;
        if(pv_bank_read_valid)value_read_quads_q<={1'b0,pv_bank_read_addr[0]}+5'd1;
        if(math_req_valid_o && math_req_ready_i) math_inflight_q <= 1'b1;
        if(math_rsp_valid_i && math_rsp_ready_o) math_inflight_q <= 1'b0;
        if(sum_update)running_sum_q<=sum_result;
        if(vec_retire_fire)numerator_pending_q[vec_fma_m_tag[0][5:BANK_BITS]]<=0;
        if(vec_issue_fire)numerator_pending_q[vector_base_q[5:BANK_BITS]]<=1;
        if(vec_issue_fire)vector_operands_valid_q<=pv_bank_read_valid && (vector_issue_count_q<GROUPS-1 || row_handoff);
        else if(pv_bank_read_valid)vector_operands_valid_q<=1;
        case({vec_issue_fire,vec_retire_fire})
          2'b10: begin vector_pending_q<=vector_pending_q+1'b1; vector_pending_nonzero_q<=1'b1; end
          2'b01: begin vector_pending_q<=vector_pending_q-1'b1; vector_pending_nonzero_q<=(vector_pending_q!=5'd1); end
          default:begin end
        endcase
        if(state_q == ST_MATH_DRAIN && !math_inflight_q && !vector_pending_nonzero_q)
          state_q <= ST_DONE;
        // Register each returned score before updating the running maximum.
        // READ_REQ provides the cycle needed to commit this candidate while
        // the next L1 request is issued, so steady-state score throughput is
        // unchanged and the response-byte mux/conversion no longer feeds the
        // chunk-maximum comparator in the same cycle.
        score_max_valid_q <= 1'b0;
        if (score_max_valid_q) begin
          if (score_max_i16_q) begin
            if ($signed(score_max_int16_q) > chunk_max_i16_q)
              chunk_max_i16_q <= score_max_int16_q;
          end else if (fp32_less_than_local(chunk_max_q, score_max_fp32_q)) begin
            chunk_max_q <= score_max_fp32_q;
          end
        end
        if (read_response_event && read_kind_q == RD_SCORE &&
            (cache_hit_retire ||
             (response_fire && l1_rsp_status_i == 0))) begin
          score_max_valid_q <= 1'b1;
          score_max_i16_q <= int16_mode_q;
          score_max_fp32_q <= response_value;
          score_max_int16_q <= response_score_i16;
        end
        if (lane_num_bank_read_valid) begin
          lane_num_output_index_q <= lane_num_read_index[BANK_BITS-1:0];
          for (init_lane = 0; init_lane < LANES; init_lane = init_lane + 1)
            lane_num_bank_valid_q[init_lane] <=
                lane_num_valid_q[{lane_num_read_index[5:BANK_BITS], BANK_BITS'(init_lane)}];
        end
        if (state_q == ST_DONE && done_ready_i) state_q <= ST_IDLE;
        if (state_q == ST_READ_REQ && request_fire) begin
          response_byte_offset_q <= read_addr[2:0];
          state_q <= ST_READ_RSP;
        end
        if(weight_read) state_q<=ST_WEIGHT_USE;
        if(state_q==ST_WEIGHT_USE) begin
          weight_q<=weight_buffer_rdata;math_result_q<=weight_buffer_rdata;
          math_context_q<=MC_SUM_ADD;state_q<=ST_MATH_REQ;
          lane_q<=0;read_kind_q<=RD_VALUE;
          if(!early_value_q)begin
            value_prefetch_q<=1'b1;value_stage_q<=VALUE_REQ;value_index_q<=index_q;
          end
        end
        // 写回流水：连续发射 WR_MAX/WR_SUM/WR_MAGIC/WR_NUM[0..63]，并在 ST_WRITE_RSP 统一排空在途写响应。
        if (state_q == ST_WRITE_REQ) begin
          if (wr_fault_q) begin
            state_q <= wr_addr_empty_after ? ST_DONE : ST_WRITE_RSP;
          end else if (wr_issue_fire) begin
            case (write_kind_q)
              WR_MAX: begin
                if (write_wide_q) begin
                  write_kind_q <= WR_MAGIC;
                  write_addr_q <= dst_base_q;
                  write_value_q <= STATE_MAGIC;
                  write_wide_q <= 1'b0;
                end else begin
                  write_kind_q <= WR_SUM;
                  write_addr_q <= dst_base_q + 20'd12;
                  write_value_q <= running_sum_q;
                  write_wide_q <= 1'b0;
                end
              end
              WR_SUM: begin
                write_kind_q <= WR_MAGIC;
                write_addr_q <= dst_base_q;
                write_value_q <= STATE_MAGIC;
                write_wide_q <= 1'b0;
              end
              WR_MAGIC: begin
                write_kind_q <= WR_NUM;
                lane_q <= 6'd0;
                write_addr_q <= dst_base_q + 20'd16;
                write_value_q <= lane_num_bank_valid_q[0] ? lane_num_bank_rdata[0] : 32'd0;
                write_value_hi_q <= lane_num_bank_valid_q[1] ? lane_num_bank_rdata[1] : 32'd0;
                write_wide_q <= dst_wide_aligned;
              end
              WR_NUM: begin
                if (write_wide_q) begin
                  if (lane_q == 6'd62) begin
                    state_q <= ST_WRITE_RSP;
                  end else begin
                    lane_q <= lane_q + 6'd2;
                    write_addr_q <= dst_base_q + 20'd16 + {12'd0, lane_q + 6'd2, 2'b00};
                    write_value_q <= lane_num_bank_valid_q[{lane_num_output_index_q[BANK_BITS-1:1], 1'b0}]
                        ? lane_num_bank_rdata[{lane_num_output_index_q[BANK_BITS-1:1], 1'b0}] : 32'd0;
                    write_value_hi_q <= lane_num_bank_valid_q[{lane_num_output_index_q[BANK_BITS-1:1], 1'b1}]
                        ? lane_num_bank_rdata[{lane_num_output_index_q[BANK_BITS-1:1], 1'b1}] : 32'd0;
                  end
                end else if (lane_q == 6'd63) begin
                  state_q <= ST_WRITE_RSP;
                end else begin
                  lane_q <= lane_q + 1'b1;
                  write_addr_q <= dst_base_q + 20'd16 + {12'd0, lane_q + 1'b1, 2'b00};
                  write_value_q <= lane_num_bank_valid_q[lane_num_output_index_q]
                      ? lane_num_bank_rdata[lane_num_output_index_q] : 32'd0;
                end
              end
              default: state_q <= ST_WRITE_RSP;
            endcase
          end
        end
        if (wr_rsp_fire) begin
          if (l1_rsp_status_i != 3'd0) begin
            if (!wr_fault_q) begin
              wr_fault_q <= 1'b1;
              status_q <= l1_rsp_status_i == 3'd2 ? NPU_STATUS_BUS_DECERR :
                          l1_rsp_status_i == 3'd3 ? NPU_STATUS_BUS_SLVERR : NPU_STATUS_ADDR_FAULT;
              fault_addr_q <= {27'd0, wr_addr_m_data};
            end
          end else if (!wr_fault_q && write_kind_q == WR_FINAL_NUM) begin
            progress_q <= progress_q + 16'd1;
          end
        end
        if (state_q == ST_WRITE_RSP) begin
          if (write_kind_q == WR_FINAL_NUM) begin
            if (wr_rsp_fire) begin
              if (l1_rsp_status_i != 3'd0) state_q <= ST_DONE;
              else if (lane_q == 6'd63) begin
                status_q <= NPU_STATUS_SUCCESS;
                state_q <= ST_DONE;
              end else begin
                lane_q <= lane_q + 1'b1;
                read_kind_q <= RD_FINAL_NUM;
                state_q <= ST_READ_REQ;
              end
            end
          end else if (wr_addr_empty_after) begin
            if (!wr_fault_q && !(wr_rsp_fire && l1_rsp_status_i != 3'd0)) begin
              status_q <= NPU_STATUS_SUCCESS;
              // 与 CModel 对齐：FINAL 上报 64 通道进度，INIT_UPDATE/UPDATE 上报 valid_length * (64 + 2)。
              progress_q <= (mode_q == 2'd2)
                  ? 16'd64
                  : ({2'd0, valid_length_q, 6'd0} + {7'd0, valid_length_q, 1'b0});
            end
            state_q <= ST_DONE;
          end
        end

        if(value_stream_start && value_stream_ready)value_stage_q<=VALUE_RSP;
        if(value_stream_done)value_stage_q<=VALUE_DONE;
        if (!ENABLE_VALUE_STREAM && value_prefetch_q && value_stage_q == VALUE_REQ && request_fire) begin
          response_byte_offset_q <= read_addr[2:0];
          value_stage_q <= VALUE_RSP;
        end
        if (value_response_event && l1_rsp_status_i == 0)
          value_stage_q <= VALUE_COMMIT;
        if (value_commit_event) begin
          if (value_next_lane < 7'd64) begin
            lane_q <= value_next_lane[5:0];
            value_stage_q <= VALUE_REQ;
          end else value_stage_q <= VALUE_DONE;
        end

        if (response_fire && !value_stream_owner && !wr_in_write_phase && l1_rsp_status_i != 0) begin
          value_prefetch_q <= 1'b0;
          status_q <= l1_rsp_status_i == 3'd2 ? NPU_STATUS_BUS_DECERR :
                      l1_rsp_status_i == 3'd3 ? NPU_STATUS_BUS_SLVERR : NPU_STATUS_ADDR_FAULT;
          fault_addr_q <= {27'd0, l1_req_addr_o}; state_q <= ST_DONE;
        end else if (read_response_event) begin
          if (!cache_hit_retire && response_fire) begin
            if (score_read_kind) begin
              score_cache_word_q <= l1_rsp_rdata_i;
              score_cache_base_q <= int16_mode_q
                  ? {index_q[7:2],2'b00} : {index_q[7:1],1'b0};
              score_cache_valid_q <= 1'b1;
            end
            if (num_read_kind) begin
              num_cache_word_q <= l1_rsp_rdata_i;
              num_cache_beat_q <= read_addr[20:3];
              num_cache_valid_q <= 1'b1;
            end
          end
          case (read_kind_q)
            RD_MAGIC: begin
              magic_response_q <= response_value;
              magic_check_pending_q <= 1'b1;
            end
            RD_MAX: begin running_max_q <= response_value; read_kind_q <= RD_SUM; state_q <= ST_READ_REQ; end
            RD_SUM: begin
              running_sum_q <= response_value;
              if (mode_q == 2) begin math_context_q <= MC_RECIP; state_q <= ST_MATH_REQ; end
              else begin
                index_q <= 0;
                chunk_max_q <= 32'hff80_0000;
                chunk_max_i16_q <= -16'sd32768;
                read_kind_q <= RD_SCORE;
                state_q <= ST_READ_REQ;
              end
            end
            RD_SCORE: begin
              score_q <= response_value;
              if (index_q + 1'b1 < valid_length_q) begin
                index_q <= index_q + 1'b1;
                state_q <= ST_READ_REQ;
              end else begin
                state_q <= ST_MAX_DRAIN;
              end
            end
            RD_NUM, RD_FINAL_NUM: begin
              num_read_addr_q <= num_read_addr_q + 20'd4;
              // Gather old numerators in the existing banked value buffer;
              // one vector MUL pass replaces 64 scalar round trips.
              if (lane_q != 6'd63) begin
                lane_q <= lane_q + 1'b1;
                state_q <= ST_READ_REQ;
              end else begin
                vector_base_q <= 6'd0;
                vector_issue_count_q <= 5'd0;
                state_q <= ST_VEC_MUL_PRIME;
              end
            end
            RD_LANE_SCORE, RD_SUM_SCORE: begin
              score_q <= response_value;
              math_context_q <= read_kind_q == RD_SUM_SCORE ? MC_SUM_DIFF : MC_SCORE_DIFF;
              state_q <= ST_MATH_REQ;
              lane_q <= 0; read_kind_q <= RD_VALUE;
              value_prefetch_q <= 1'b1; value_stage_q <= VALUE_REQ;value_index_q<=index_q;
            end
            RD_VALUE: if (!value_prefetch_q) state_q <= ST_VALUE_COMMIT;
            
            default: begin status_q <= NPU_STATUS_BAD_DESC; state_q <= ST_DONE; end
          endcase
        end

        /* Register the magic read before comparing it so the response byte
         * mux does not feed the read-kind/state feedback path. The extra
         * setup cycle is per task; score/value streaming stays one beat/cycle. */
        if (magic_check_pending_q) begin
          magic_check_pending_q <= 1'b0;
          if (magic_response_q != STATE_MAGIC) begin
            status_q <= NPU_STATUS_BAD_DESC;
            state_q <= ST_DONE;
          end else if (mode_q == 2) begin
            read_kind_q <= RD_SUM;
            state_q <= ST_READ_REQ;
          end else begin
            read_kind_q <= RD_MAX;
            state_q <= ST_READ_REQ;
          end
        end

        if (state_q == ST_MATH_REQ && math_req_ready_i) state_q <= ST_MATH_RSP;
        if (state_q == ST_MAX_DRAIN && !score_max_valid_q) begin
          /* Convert the INT16 chunk maximum in its own cycle. Keeping this
           * result registered prevents the leading-bit normalization and
           * FP32 compare/mux from forming one long path into merged_max_q. */
          chunk_max_value_q <= chunk_max_value;
          state_q <= ST_MERGE_MAX;
        end
        /* Keep the two ordered FP32 comparisons in separate cycles. Score
         * ingestion remains one value per cycle; only the chunk boundary
         * gains this single merge cycle. */
        if (state_q == ST_MERGE_MAX) begin
          merged_max_q <= fp32_less_than_local(running_max_q, chunk_max_value_q)
              ? chunk_max_value_q : running_max_q;
          if(weight_stream_q) begin
            weight_issue_q<=0;weight_retire_q<=0;state_q<=ST_WEIGHT_PRIME;
          end else if (mode_q == 0 || running_sum_q == 0) begin
            lane_q <= 0;
            index_q <= 0;
            old_scale_q <= 32'h3f80_0000;
            read_kind_q <= RD_LANE_SCORE;
            state_q <= ST_READ_REQ;
          end else begin
            math_context_q <= MC_OLD_DIFF;
            state_q <= ST_MATH_REQ;
          end
        end
        if(state_q==ST_WEIGHT_PRIME) state_q<=ST_WEIGHT_STREAM;
        if(weight_issue) weight_issue_q<=weight_issue_q+1'b1;
        if(weight_retire) begin
          weight_retire_q<=weight_retire_q+1'b1;
          if(weight_retire_q+1'b1==valid_length_q) begin
            if(mode_q==0 || running_sum_q==0) begin
              lane_q<=0;index_q<=0;old_scale_q<=32'h3f80_0000;
              read_kind_q<=RD_LANE_SCORE;state_q<=ST_READ_REQ;
            end else begin math_context_q<=MC_OLD_DIFF;state_q<=ST_MATH_REQ;end
          end
        end
        if (state_q == ST_MATH_RSP && math_rsp_valid) begin
          math_result_q <= math_rsp_result;
          case (math_context_q)
            MC_RECIP: begin
              recip_q <= math_rsp_result;
              old_rescale_q <= 1'b1; final_scale_q <= 1'b1;
              lane_q <= 0; read_kind_q <= RD_FINAL_NUM;
              state_q <= ST_READ_REQ;
            end
            MC_OLD_DIFF: begin math_context_q <= MC_OLD_EXP; state_q <= ST_MATH_REQ; end
            MC_OLD_EXP: begin
              old_scale_q <= math_rsp_result;
              old_rescale_q <= 1'b1;
              lane_q <= 0;
              read_kind_q <= RD_NUM;
              state_q <= ST_READ_REQ;
            end
            MC_SCORE_DIFF: begin math_context_q <= MC_SCORE_EXP; state_q <= ST_MATH_REQ; end
            MC_SCORE_EXP: begin
              weight_q <= math_rsp_result;
              math_context_q <= MC_SUM_ADD;
              state_q <= ST_MATH_REQ;
            end
            MC_SUM_SCALE: begin
              running_sum_q <= math_rsp_result;
              lane_q <= 0;
              index_q <= 0;
              read_kind_q <= RD_LANE_SCORE;
              state_q <= ST_READ_REQ;
            end
            MC_SUM_DIFF: begin math_context_q <= MC_SUM_EXP; state_q <= ST_MATH_REQ; end
            MC_SUM_EXP: begin math_context_q <= MC_SUM_ADD; state_q <= ST_MATH_REQ; end
            MC_SUM_ADD: begin
              running_sum_q <= math_rsp_result;
              state_q <= ST_VALUE_WAIT;
            end
                  default: begin end
          endcase
        end

        if (vector_launch) begin
          value_prefetch_q <= 1'b0;early_value_q<=0;
          vector_base_q <= 6'd0;
          vector_issue_count_q <= 5'd0;
          value_read_quads_q<=5'd1;
          row_prepare_q<=1'b1;
          state_q <= ST_VEC_MUL_ISSUE;
        end

        if (state_q == ST_VALUE_COMMIT) begin
          if(value_next_lane < 7'd64) begin
            lane_q <= value_next_lane[5:0];
            state_q <= ST_READ_REQ;
          end else begin
            vector_base_q <= 6'd0;
            vector_issue_count_q <= 5'd0;
            state_q <= ST_VEC_MUL_PRIME;
          end
        end

        if (state_q == ST_VEC_MUL_PRIME && pv_bank_read_valid)
          state_q <= ST_VEC_MUL_ISSUE;
        if((state_q == ST_VEC_MUL_PRIME && pv_bank_read_valid) || row_prepare_q)begin
          if(PREFETCH_VALUE_DURING_VECTOR && OVERLAP_VALUE_PREPARE && ENABLE_VALUE_STREAM &&
              weight_stream_q && !old_rescale_q && index_q+1'b1<valid_length_q)begin
            // 已同步读取的V驻留在RAM输出寄存器；逐quad信用保护尚未读取的槽。
            early_value_q<=1;value_index_q<=index_q+1'b1;
            value_prefetch_q<=1;value_stage_q<=VALUE_REQ;
          end
        end
        if (state_q == ST_NUM_OUT_PRIME) state_q <= ST_NUM_OUT_START;
        if (state_q == ST_NUM_OUT_START) begin
          lane_q <= 6'd0;
          write_kind_q <= WR_NUM;
          write_addr_q <= dst_base_q + 20'd16;
          write_value_q <= lane_num_bank_rdata[0];
          write_value_hi_q <= lane_num_bank_rdata[1];
          write_wide_q <= dst_wide_aligned;
          state_q <= ST_WRITE_REQ;
        end

        if (vec_issue_fire) begin
          vector_issue_count_q <= vector_issue_count_q + 1'b1;
          if (vector_issue_count_q < 5'(GROUPS-1))
            vector_base_q <= vector_base_q + 6'(LANES);
          else begin
            vector_base_q <= 6'd0;
            if(OVERLAP_VALUE_PREPARE && ENABLE_VALUE_STREAM && weight_stream_q &&
                !old_rescale_q && index_q+1'b1<valid_length_q)begin
              // 所有V输入已被FMA事务接收，现有缓冲可覆盖下一行。
              // 分子按slot信用读取，错误及最终输出仍等待所有在途响应。
              next_value_prepared_q<=1;
              index_q<=index_q+1'b1;lane_q<=0;
              if(sum_active)begin
                weight_q<=sum_weight;state_q<=ST_VALUE_WAIT;
                if(row_handoff)begin
                  vector_issue_count_q<=0;value_read_quads_q<=1;
                  value_prefetch_q<=0;early_value_q<=0;
                  row_prepare_q<=1;state_q<=ST_VEC_MUL_ISSUE;
                end
              end else begin read_kind_q<=RD_LANE_SCORE;state_q<=ST_READ_REQ;end
            end else state_q <= ST_VEC_MUL_WAIT;
          end
        end

        if (vec_retire_fire) begin
          for (init_lane = 0; init_lane < LANES; init_lane = init_lane + 1)
            lane_num_valid_q[vec_fma_m_tag[init_lane] + 6'(init_lane)] <= 1'b1;
          if (vec_fma_m_tag[0] == 6'(64-LANES)) begin
            if(!(next_value_prepared_q || next_row_advance))begin vector_base_q<=0;vector_issue_count_q<=0;end
            if(next_value_prepared_q || next_row_advance)begin
              // 下一行的math/V准备可能仍在进行，不覆盖其控制状态。
              // 老行退休和新行换行同拍时，新信用必须保留，不能由退休清零覆盖。
              next_value_prepared_q<=next_row_advance;
            end else if (old_rescale_q) begin
              if (final_scale_q) begin
                state_q <= ST_NUM_OUT_PRIME;
              end else begin
                old_rescale_q <= 1'b0;
                math_context_q <= MC_SUM_SCALE;
                state_q <= ST_MATH_REQ;
              end
            end else if (index_q + 1'b1 < valid_length_q) begin
              index_q <= index_q + 1'b1;
              lane_q <= 0;
              read_kind_q <= RD_LANE_SCORE;
              state_q <= ST_READ_REQ;
            end else begin
              write_kind_q <= WR_MAX;
              write_addr_q <= dst_base_q + 20'd8;
              write_value_q <= merged_max_q;
              write_value_hi_q <= running_sum_q;
              write_wide_q <= dst_wide_aligned;
              state_q <= ST_WRITE_REQ;
            end
          end
        end

        // An L1 fault can coincide with a scalar math response. Fault owns
        // the state transition; drain the accepted recipe before returning
        // completion so the next task cannot consume a stale math result.
        if(response_fire && !value_stream_owner && !wr_in_write_phase && l1_rsp_status_i != 0) begin
          value_prefetch_q <= 1'b0;
          state_q <= ST_MATH_DRAIN;
        end
        // 行读取器已经排空所有接受的响应；再排空数学流水，才能发布错误完成。
        if(value_stream_done && value_stream_status!=0)begin
          value_prefetch_q<=0;
          status_q<=value_stream_status==3'd2 ? NPU_STATUS_BUS_DECERR :
              value_stream_status==3'd3 ? NPU_STATUS_BUS_SLVERR : NPU_STATUS_ADDR_FAULT;
          fault_addr_q<={27'd0,value_stream_fault};
          state_q<=ST_MATH_DRAIN;
        end
      end
    end
  end
`ifndef SYNTHESIS
  logic stalled_quad_q;
  logic previous_row_overlap_q;
  logic [LANES*(64*3+6)-1:0] stalled_operands_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin stalled_quad_q<=0;previous_row_overlap_q<=0;end
    else begin
      if(previous_row_overlap_q)assert(next_value_prepared_q)
        else $fatal(1,"PV retirement erased a simultaneous next-row advance");
      previous_row_overlap_q<=next_row_advance && vec_retire_fire && vec_fma_m_tag[0]==6'(64-LANES);
      if(stalled_quad_q && vec_fma_issue)
        assert({fma_req_a_o,fma_req_b_o,fma_req_c_o,fma_req_tag_o}==stalled_operands_q)
          else $fatal(1,"PV held operands changed under FMA backpressure");
      stalled_quad_q<=vec_fma_issue && !vec_fma_all_ready;
      if(vec_fma_issue && !vec_fma_all_ready)
        stalled_operands_q<={fma_req_a_o,fma_req_b_o,fma_req_c_o,fma_req_tag_o};
    end
  always_ff @(posedge clk_i) if(reset_n)begin
    if(state_q==ST_IDLE || state_q==ST_DONE)assert(!math_req_valid_o)
      else $fatal(1,"PV emitted a math request outside an active task");
    if(vec_issue_fire)assert(!numerator_pending_q[vector_base_q[5:BANK_BITS]] ||
        (vec_retire_fire && vec_fma_m_tag[0][5:BANK_BITS]==vector_base_q[5:BANK_BITS]))
      else $fatal(1,"PV numerator reissued before its previous writeback");
    if(vec_fma_all_valid)assert(vector_pending_q!=0 && numerator_pending_q[vec_fma_m_tag[0][5:BANK_BITS]])
      else $fatal(1,"PV response without an accepted vector transaction");
    if(done_valid_o)assert(vector_pending_q==0 && !math_inflight_q && !value_store_pending)
      else $fatal(1,"PV completed with outstanding arithmetic");
  end
`endif
endmodule
