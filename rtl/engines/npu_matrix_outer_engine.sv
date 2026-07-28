module npu_matrix_outer_engine (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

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

  /*
   * The engine computes one row and eight adjacent output columns at a
   * time.  Operand requests alternate A, B, A, B.  A four-entry response
   * tag queue lets requests continue while earlier reads return.  A B
   * response enters a registered MAC stage, so memory traffic and the
   * eight-lane multiply-accumulate operation proceed at the same time.
   */
  typedef enum logic [3:0] {
    ST_IDLE        = 4'd0,
    ST_START_TILE  = 4'd1,
    ST_LOAD        = 4'd2,
    ST_LOAD_DRAIN  = 4'd3,
    ST_PSUM_READ_REQ = 4'd4,
    ST_PSUM_READ_CAPTURE = 4'd5,
    ST_PSUM_WRITE  = 4'd6,
    ST_EPILOGUE    = 4'd7,
    ST_C_READ_REQ  = 4'd8,
    ST_C_READ_RSP  = 4'd9,
    ST_C_WRITE_REQ = 4'd10,
    ST_C_WRITE_RSP = 4'd11,
    ST_NEXT_TILE   = 4'd12,
    ST_DONE        = 4'd13,
    ST_C_PACK      = 4'd14
  } state_t;

  localparam int unsigned RESPONSE_TAGS = 4;
  localparam int unsigned RESPONSE_TAG_W = $clog2(RESPONSE_TAGS);
  localparam logic [RESPONSE_TAG_W:0] RESPONSE_TAG_LIMIT = 3'd4;
  localparam int unsigned PSUM_WORDS = 2048;

  state_t state_q;
  logic [7:0] opcode_q;
  logic [31:0] matrix_m_q;
  logic [31:0] matrix_n_q;
  logic [31:0] matrix_k_q;
  logic [31:0] lda_bytes_q;
  logic [31:0] ldc_bytes_q;
  logic [31:0] b_n_tiles_q;
  logic [7:0] requant_shift_q;

  logic [31:0] row_q;
  logic [31:0] n_tile_q;
  logic [31:0] issue_k_q;
  logic issue_b_q;
  logic [3:0] valid_lanes_q;
  logic [2:0] epilogue_lane_q;
  logic [2:0] c_beat_q;

  logic [63:0] b_base_q;
  logic [63:0] a_row_base_q;
  logic [63:0] c_row_base_q;
  logic [63:0] issue_a_addr_q;
  logic [63:0] b_n_tile_base_q;
  logic [63:0] issue_b_block_base_q;

  logic signed [7:0] a_response_value_q;
  logic mac_valid_q;
  logic mac_last_q;
  logic signed [7:0] mac_a_q;
  logic [63:0] mac_b_q;
  logic signed [63:0] accum_q [0:7];
  logic [63:0] output_data_q;
  logic [63:0] c_write_data_q;

  /*
   * One 64x64 INT32 output block. The memory has a registered read port and
   * no reset so FPGA synthesis can infer a 16 KiB block RAM.
   */
  (* ram_style = "block" *)
  logic [63:0] psum_ram_q [0:PSUM_WORDS-1];
  logic psum_ram_read_en;
  logic psum_ram_write_en;
  logic [10:0] psum_ram_addr;
  logic [63:0] psum_ram_write_data;
  logic [63:0] psum_ram_read_data_q;
  logic psum_valid_q;
  logic psum_has_data_q;
  logic [31:0] psum_m_q;
  logic [31:0] psum_n_q;
  logic [31:0] psum_ldc_bytes_q;
  logic [63:0] psum_c_base_q;
  logic bypass_active_q;

  logic [RESPONSE_TAG_W-1:0] response_head_q;
  logic [RESPONSE_TAG_W-1:0] response_tail_q;
  logic [RESPONSE_TAG_W:0] response_count_q;
  logic response_tag_is_b_q [0:RESPONSE_TAGS-1];
  logic response_tag_last_q [0:RESPONSE_TAGS-1];
  logic [2:0] response_tag_a_lane_q [0:RESPONSE_TAGS-1];
  logic [47:0] response_tag_addr_q [0:RESPONSE_TAGS-1];

  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;

  wire unused_command_id = ^command_id_i;
  wire unused_desc_fields = ^{
    desc_i[2047:1424],
    desc_i[1415:864],
    desc_i[831:800],
    desc_i[767:608],
    desc_i[511:320],
    desc_i[255:192],
    desc_i[63:0]
  };

  wire [63:0] load_a_read_addr =
    {issue_a_addr_q[63:3], 3'b000};
  wire [63:0] load_b_read_addr =
    issue_b_block_base_q +
    {57'd0, issue_k_q[3:0], 3'b000};
  wire [63:0] load_read_addr =
    issue_b_q ? load_b_read_addr : load_a_read_addr;
  wire [47:0] load_fault_addr =
    issue_b_q
      ? load_b_read_addr[47:0]
      : issue_a_addr_q[47:0];
  wire load_has_request = issue_k_q < matrix_k_q;
  wire load_addr_valid = load_read_addr[63:20] == 0;
  wire response_head_is_b =
    response_tag_is_b_q[response_head_q];
  wire response_head_last =
    response_tag_last_q[response_head_q];
  wire [2:0] response_head_a_lane =
    response_tag_a_lane_q[response_head_q];
  wire [47:0] response_head_addr =
    response_tag_addr_q[response_head_q];
  wire response_available = response_count_q != 0;
  wire response_is_error =
    l1_rsp_valid_i && l1_rsp_status_i != 0;
  wire load_rsp_can_accept =
    response_available &&
    (
      !response_head_is_b ||
      !mac_valid_q ||
      response_is_error
    );
  wire load_response_pop =
    l1_rsp_valid_i &&
    (
      (state_q == ST_LOAD && load_rsp_can_accept) ||
      (state_q == ST_LOAD_DRAIN && response_available)
    );
  wire response_has_space =
    response_count_q < RESPONSE_TAG_LIMIT ||
    load_response_pop;
  wire load_request_push =
    state_q == ST_LOAD &&
    l1_req_valid_o && l1_req_ready_i;
  wire [63:0] c_tile_addr =
    c_row_base_q +
    (opcode_q == NPU_MATRIX_GEMM
      ? ({32'd0, n_tile_q} << 3)
      : ({32'd0, n_tile_q} << 5));
  wire [63:0] c_beat_addr =
    c_tile_addr + {58'd0, c_beat_q, 3'b000};
  wire [31:0] n_tile_first_col = n_tile_q << 3;
  wire [32:0] n_remaining =
    {1'b0, matrix_n_q} - {1'b0, n_tile_first_col};
  wire [3:0] next_valid_lanes =
    n_remaining >= 33'd8 ? 4'd8 : n_remaining[3:0];
  wire [3:0] valid_c_beats = (valid_lanes_q + 1'b1) >> 1;
  wire [10:0] psum_tile_word_addr =
    {row_q[5:0], 5'd0} +
    {6'd0, n_tile_q[2:0], 2'd0} +
    {8'd0, c_beat_q};
  wire [2:0] psum_lane0 = {c_beat_q[1:0], 1'b0};
  wire [2:0] psum_lane1 = psum_lane0 + 1'b1;

  wire [31:0] incoming_m = desc_i[16'h40 * 8 +: 32];
  wire [31:0] incoming_n = desc_i[16'h44 * 8 +: 32];
  wire [31:0] incoming_k = desc_i[16'h48 * 8 +: 32];
  wire [31:0] incoming_ldc = desc_i[16'h68 * 8 +: 32];
  wire [63:0] incoming_c_base = desc_i[256 +: 64];
  wire incoming_psum_match =
    psum_valid_q &&
    psum_m_q == incoming_m &&
    psum_n_q == incoming_n &&
    psum_ldc_bytes_q == incoming_ldc &&
    psum_c_base_q == incoming_c_base;
  wire incoming_local_desc_valid =
    desc_i[7:0] == 8'h01 &&
    desc_i[15:8] == 8'h02 &&
    desc_i[31:16] == 16'd256 &&
    incoming_m != 0 && incoming_m <= 32'd64 &&
    incoming_n != 0 && incoming_n <= 32'd64 &&
    incoming_k == 0 &&
    desc_i[16'h4c * 8 +: 32] == 32'd1 &&
    desc_i[16'h5c * 8 +: 32] == 32'd0 &&
    desc_i[64 +: 192] == 0 &&
    desc_i[320 +: 128] == 0 &&
    incoming_ldc >= (incoming_n << 2) &&
    incoming_ldc[2:0] == 3'd0 &&
    incoming_c_base[63:20] == 0 &&
    incoming_c_base[2:0] == 0 &&
    desc_i[448 + 6 +: 2] == NPU_DTYPE_INT32 &&
    desc_i[16'h92 * 8 +: 8] == 8'd4 &&
    desc_i[16'h9c * 8 +: 32] == 0 &&
    desc_i[16'ha0 * 8 +: 32] == 0 &&
    desc_i[16'hb0 * 8 +: 16] == 0;
  wire incoming_accum_desc_valid =
    desc_i[7:0] == 8'h01 &&
    desc_i[15:8] == 8'h02 &&
    desc_i[31:16] == 16'd256 &&
    incoming_m != 0 && incoming_m <= 32'd64 &&
    incoming_n != 0 && incoming_n <= 32'd64 &&
    incoming_k != 0 && incoming_k <= 32'd64 &&
    desc_i[16'h4c * 8 +: 32] == 32'd1 &&
    desc_i[16'h5c * 8 +: 32] == 32'h0000_0040 &&
    desc_i[16'h60 * 8 +: 32] >= incoming_k &&
    desc_i[16'h64 * 8 +: 32] >= incoming_n &&
    incoming_ldc >= (incoming_n << 2) &&
    incoming_ldc[2:0] == 3'd0 &&
    desc_i[64 + 20 +: 44] == 0 &&
    desc_i[128 + 20 +: 44] == 0 &&
    desc_i[128 +: 3] == 0 &&
    incoming_c_base[63:20] == 0 &&
    incoming_c_base[2:0] == 0 &&
    desc_i[192 +: 64] == incoming_c_base &&
    desc_i[448 +: 2] == NPU_DTYPE_INT8 &&
    desc_i[448 + 2 +: 2] == NPU_DTYPE_INT8 &&
    desc_i[448 + 6 +: 2] == NPU_DTYPE_INT32 &&
    desc_i[16'h90 * 8 +: 8] == 8'd0 &&
    desc_i[16'h91 * 8 +: 8] == 8'd2 &&
    desc_i[16'h92 * 8 +: 8] == 8'd4 &&
    desc_i[16'h9c * 8 +: 32] == 0 &&
    desc_i[16'ha0 * 8 +: 32] == 0 &&
    desc_i[16'hb0 * 8 +: 16] == 0;

  function automatic logic [7:0] lane_strobe(
    input logic [3:0] lane_count
  );
    case (lane_count)
      4'd1: return 8'h01;
      4'd2: return 8'h03;
      4'd3: return 8'h07;
      4'd4: return 8'h0f;
      4'd5: return 8'h1f;
      4'd6: return 8'h3f;
      4'd7: return 8'h7f;
      4'd8: return 8'hff;
      default: return 8'h00;
    endcase
  endfunction

  function automatic logic [7:0] accum_strobe(
    input logic [3:0] lane_count,
    input logic [2:0] beat_index
  );
    logic [4:0] first_lane;
    begin
      first_lane = {2'd0, beat_index} << 1;
      if (first_lane + 2 <= lane_count)
        return 8'hff;
      return 8'h0f;
    end
  endfunction

  function automatic logic [7:0] requant_int8_nearest_even(
    input logic signed [63:0] value,
    input logic [7:0] shift
  );
    logic negative;
    logic signed [63:0] narrowed_value;
    logic [63:0] magnitude;
    logic [63:0] quotient;
    logic [63:0] remainder;
    logic [63:0] halfway;
    logic increment;
    logic [64:0] rounded_magnitude;
    logic signed [65:0] rounded_value;
    begin
      if (value < -64'sd2147483648)
        narrowed_value = -64'sd2147483648;
      else if (value > 64'sd2147483647)
        narrowed_value = 64'sd2147483647;
      else
        narrowed_value = value;
      negative = narrowed_value < 0;
      magnitude =
        negative
          ? $unsigned(-narrowed_value)
          : $unsigned(narrowed_value);
      if (shift == 0) begin
        quotient = magnitude;
        remainder = 64'd0;
        halfway = 64'd0;
        increment = 1'b0;
      end else begin
        quotient = magnitude >> shift;
        remainder = magnitude & ((64'd1 << shift) - 1'b1);
        halfway = 64'd1 << (shift - 1'b1);
        increment =
          remainder > halfway ||
          (remainder == halfway && quotient[0]);
      end
      rounded_magnitude =
        {1'b0, quotient} + {{64{1'b0}}, increment};
      rounded_value = negative
        ? -$signed({1'b0, rounded_magnitude})
        : $signed({1'b0, rounded_magnitude});
      if (rounded_value < -66'sd128)
        return 8'h80;
      if (rounded_value > 66'sd127)
        return 8'h7f;
      return rounded_value[7:0];
    end
  endfunction

  function automatic logic [31:0] add_int32_saturate(
    input logic signed [63:0] accumulator,
    input logic [31:0] old_value
  );
    logic signed [64:0] sum;
    begin
      sum =
        {accumulator[63], accumulator} +
        {{33{old_value[31]}}, old_value};
      if (sum < -65'sd2147483648)
        return 32'h8000_0000;
      if (sum > 65'sd2147483647)
        return 32'h7fff_ffff;
      return sum[31:0];
    end
  endfunction

  wire [63:0] psum_packed_accum = {
    add_int32_saturate(accum_q[psum_lane1], 32'd0),
    add_int32_saturate(accum_q[psum_lane0], 32'd0)
  };

  task automatic fail_task(
    input logic [7:0] fail_status,
    input logic [47:0] fail_addr
  );
    begin
      status_q <= fail_status;
      fault_addr_q <= fail_addr;
      psum_valid_q <= 1'b0;
      psum_has_data_q <= 1'b0;
      state_q <= ST_DONE;
    end
  endtask

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  always_comb begin
    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;
    psum_ram_read_en = 1'b0;
    psum_ram_write_en = 1'b0;
    psum_ram_addr = psum_tile_word_addr;
    psum_ram_write_data = psum_packed_accum;

    case (state_q)
      ST_LOAD: begin
        l1_req_valid_o =
          load_has_request &&
          load_addr_valid &&
          response_has_space &&
          !response_is_error;
        l1_req_addr_o = load_read_addr[19:0];
        l1_rsp_ready_o = load_rsp_can_accept;
      end

      ST_LOAD_DRAIN:
        l1_rsp_ready_o = response_available;

      ST_PSUM_READ_REQ:
        psum_ram_read_en = 1'b1;

      ST_PSUM_WRITE:
        psum_ram_write_en = 1'b1;

      ST_C_READ_REQ: begin
        l1_req_valid_o = c_beat_addr[63:20] == 0;
        l1_req_addr_o = c_beat_addr[19:0];
      end

      ST_C_READ_RSP:
        l1_rsp_ready_o = 1'b1;

      ST_C_WRITE_REQ: begin
        l1_req_valid_o =
          (opcode_q == NPU_MATRIX_GEMM
            ? c_tile_addr[63:20] == 0
            : c_beat_addr[63:20] == 0);
        l1_req_write_o = 1'b1;
        if (opcode_q == NPU_MATRIX_GEMM) begin
          l1_req_addr_o = c_tile_addr[19:0];
          l1_req_wdata_o = output_data_q;
          l1_req_wstrb_o = lane_strobe(valid_lanes_q);
        end else begin
          l1_req_addr_o = c_beat_addr[19:0];
          l1_req_wdata_o = c_write_data_q;
          l1_req_wstrb_o =
            accum_strobe(valid_lanes_q, c_beat_q);
        end
      end

      ST_C_WRITE_RSP:
        l1_rsp_ready_o = 1'b1;

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i) begin
    if (psum_ram_write_en)
      psum_ram_q[psum_ram_addr] <= psum_ram_write_data;
    if (psum_ram_read_en)
      psum_ram_read_data_q <= psum_ram_q[psum_ram_addr];
  end

  integer lane;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      opcode_q <= NPU_MATRIX_GEMM;
      matrix_m_q <= 32'd0;
      matrix_n_q <= 32'd0;
      matrix_k_q <= 32'd0;
      lda_bytes_q <= 32'd0;
      ldc_bytes_q <= 32'd0;
      b_n_tiles_q <= 32'd0;
      requant_shift_q <= 8'd0;
      row_q <= 32'd0;
      n_tile_q <= 32'd0;
      issue_k_q <= 32'd0;
      issue_b_q <= 1'b0;
      valid_lanes_q <= 4'd0;
      epilogue_lane_q <= 3'd0;
      c_beat_q <= 3'd0;
      b_base_q <= 64'd0;
      a_row_base_q <= 64'd0;
      c_row_base_q <= 64'd0;
      issue_a_addr_q <= 64'd0;
      b_n_tile_base_q <= 64'd0;
      issue_b_block_base_q <= 64'd0;
      a_response_value_q <= 8'sd0;
      mac_valid_q <= 1'b0;
      mac_last_q <= 1'b0;
      mac_a_q <= 8'sd0;
      mac_b_q <= 64'd0;
      output_data_q <= 64'd0;
      c_write_data_q <= 64'd0;
      psum_valid_q <= 1'b0;
      psum_has_data_q <= 1'b0;
      psum_m_q <= 32'd0;
      psum_n_q <= 32'd0;
      psum_ldc_bytes_q <= 32'd0;
      psum_c_base_q <= 64'd0;
      bypass_active_q <= 1'b0;
      response_head_q <= '0;
      response_tail_q <= '0;
      response_count_q <= '0;
      for (lane = 0; lane < RESPONSE_TAGS; lane = lane + 1) begin
        response_tag_is_b_q[lane] <= 1'b0;
        response_tag_last_q[lane] <= 1'b0;
        response_tag_a_lane_q[lane] <= 3'd0;
        response_tag_addr_q[lane] <= 48'd0;
      end
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= 64'd0;
      for (lane = 0; lane < 8; lane = lane + 1)
        accum_q[lane] <= 64'sd0;
    end else begin
      case ({load_request_push, load_response_pop})
        2'b10: begin
          response_tag_is_b_q[response_tail_q] <= issue_b_q;
          response_tag_last_q[response_tail_q] <=
            issue_b_q && issue_k_q + 1 >= matrix_k_q;
          response_tag_a_lane_q[response_tail_q] <=
            issue_a_addr_q[2:0];
          response_tag_addr_q[response_tail_q] <= load_fault_addr;
          response_tail_q <= response_tail_q + 1'b1;
          response_count_q <= response_count_q + 1'b1;
        end

        2'b01: begin
          response_head_q <= response_head_q + 1'b1;
          response_count_q <= response_count_q - 1'b1;
        end

        2'b11: begin
          response_tag_is_b_q[response_tail_q] <= issue_b_q;
          response_tag_last_q[response_tail_q] <=
            issue_b_q && issue_k_q + 1 >= matrix_k_q;
          response_tag_a_lane_q[response_tail_q] <=
            issue_a_addr_q[2:0];
          response_tag_addr_q[response_tail_q] <= load_fault_addr;
          response_head_q <= response_head_q + 1'b1;
          response_tail_q <= response_tail_q + 1'b1;
        end

        default: begin end
      endcase

      case (state_q)
        ST_IDLE: begin
          status_q <= NPU_STATUS_SUCCESS;
          fault_addr_q <= 48'd0;
          progress_q <= 64'd0;
          if (task_valid_i) begin
            opcode_q <= opcode_i;
            matrix_m_q <= desc_i[16'h40 * 8 +: 32];
            matrix_n_q <= desc_i[16'h44 * 8 +: 32];
            matrix_k_q <= desc_i[16'h48 * 8 +: 32];
            lda_bytes_q <= desc_i[16'h60 * 8 +: 32];
            ldc_bytes_q <= desc_i[16'h68 * 8 +: 32];
            b_n_tiles_q <=
              (desc_i[16'h44 * 8 +: 32] + 32'd7) >> 3;
            requant_shift_q <= desc_i[16'hb1 * 8 +: 8];
            b_base_q <= desc_i[128 +: 64];
            a_row_base_q <= desc_i[64 +: 64];
            c_row_base_q <= desc_i[256 +: 64];
            b_n_tile_base_q <= desc_i[128 +: 64];
            row_q <= 32'd0;
            n_tile_q <= 32'd0;
            bypass_active_q <= 1'b0;
            if (opcode_i == NPU_MATRIX_GEMM_ZERO_LOCAL) begin
              if (incoming_local_desc_valid) begin
                psum_valid_q <= 1'b1;
                psum_has_data_q <= 1'b0;
                psum_m_q <= incoming_m;
                psum_n_q <= incoming_n;
                psum_ldc_bytes_q <= incoming_ldc;
                psum_c_base_q <= incoming_c_base;
                progress_q <=
                  {32'd0, incoming_m} * {32'd0, incoming_n};
                state_q <= ST_DONE;
              end else begin
                psum_valid_q <= 1'b0;
                psum_has_data_q <= 1'b0;
                status_q <= NPU_STATUS_BAD_DESC;
                state_q <= ST_DONE;
              end
            end else if (
              opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD ||
              (opcode_i == NPU_MATRIX_GEMM_ACCUM &&
               psum_valid_q)
            ) begin
              if (!incoming_accum_desc_valid ||
                  !incoming_psum_match) begin
                psum_valid_q <= 1'b0;
                psum_has_data_q <= 1'b0;
                status_q <= NPU_STATUS_BAD_DESC;
                state_q <= ST_DONE;
              end else begin
                bypass_active_q <= 1'b1;
                state_q <= ST_START_TILE;
              end
            end else begin
              if (psum_valid_q) begin
                psum_valid_q <= 1'b0;
                psum_has_data_q <= 1'b0;
              end
              state_q <= ST_START_TILE;
            end
          end
        end

        ST_START_TILE: begin
          issue_k_q <= 32'd0;
          issue_b_q <= 1'b0;
          valid_lanes_q <= next_valid_lanes;
          epilogue_lane_q <= 3'd0;
          c_beat_q <= 3'd0;
          issue_a_addr_q <= a_row_base_q;
          issue_b_block_base_q <= b_n_tile_base_q;
          a_response_value_q <= 8'sd0;
          mac_valid_q <= 1'b0;
          mac_last_q <= 1'b0;
          response_head_q <= '0;
          response_tail_q <= '0;
          response_count_q <= '0;
          output_data_q <= 64'd0;
          for (lane = 0; lane < 8; lane = lane + 1)
            accum_q[lane] <= 64'sd0;
          if (bypass_active_q && psum_has_data_q)
            state_q <= ST_PSUM_READ_REQ;
          else
            state_q <= ST_LOAD;
        end

        ST_PSUM_READ_REQ:
          state_q <= ST_PSUM_READ_CAPTURE;

        ST_PSUM_READ_CAPTURE: begin
          accum_q[psum_lane0] <=
            {{32{psum_ram_read_data_q[31]}},
             psum_ram_read_data_q[31:0]};
          accum_q[psum_lane1] <=
            {{32{psum_ram_read_data_q[63]}},
             psum_ram_read_data_q[63:32]};
          if (c_beat_q + 1 >= valid_c_beats) begin
            c_beat_q <= 3'd0;
            state_q <= ST_LOAD;
          end else begin
            c_beat_q <= c_beat_q + 1'b1;
            state_q <= ST_PSUM_READ_REQ;
          end
        end

        ST_LOAD: begin
          if (load_has_request && !load_addr_valid) begin
            status_q <= NPU_STATUS_ADDR_FAULT;
            fault_addr_q <= load_fault_addr;
            mac_valid_q <= 1'b0;
            psum_valid_q <= 1'b0;
            psum_has_data_q <= 1'b0;
            state_q <= ST_LOAD_DRAIN;
          end else begin
            if (load_request_push) begin
              if (!issue_b_q) begin
                issue_b_q <= 1'b1;
              end else begin
                issue_b_q <= 1'b0;
                issue_k_q <= issue_k_q + 1'b1;
                issue_a_addr_q <= issue_a_addr_q + 1'b1;
                if (issue_k_q[3:0] == 4'hf)
                  issue_b_block_base_q <=
                    issue_b_block_base_q +
                    ({32'd0, b_n_tiles_q} << 7);
              end
            end

            if (mac_valid_q) begin
              for (lane = 0; lane < 8; lane = lane + 1)
                accum_q[lane] <=
                  accum_q[lane] +
                  ($signed(mac_a_q) *
                   $signed(mac_b_q[lane * 8 +: 8]));
              mac_valid_q <= 1'b0;
              if (mac_last_q) begin
                if (opcode_q == NPU_MATRIX_GEMM) begin
                  epilogue_lane_q <= 3'd0;
                  state_q <= ST_EPILOGUE;
                end else if (
                  opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD
                ) begin
                  c_beat_q <= 3'd0;
                  state_q <= ST_PSUM_WRITE;
                end else if (bypass_active_q) begin
                  c_beat_q <= 3'd0;
                  state_q <= ST_C_PACK;
                end else begin
                  c_beat_q <= 3'd0;
                  state_q <= ST_C_READ_REQ;
                end
              end
            end

            if (load_response_pop) begin
              if (l1_rsp_status_i != 0) begin
                status_q <=
                  memory_status_to_task(l1_rsp_status_i);
                fault_addr_q <= response_head_addr;
                mac_valid_q <= 1'b0;
                psum_valid_q <= 1'b0;
                psum_has_data_q <= 1'b0;
                state_q <= ST_LOAD_DRAIN;
              end else if (response_head_is_b) begin
                mac_a_q <= a_response_value_q;
                mac_b_q <= l1_rsp_rdata_i;
                mac_last_q <= response_head_last;
                mac_valid_q <= 1'b1;
              end else begin
                a_response_value_q <=
                  $signed(
                    l1_rsp_rdata_i[
                      response_head_a_lane * 8 +: 8
                    ]
                  );
              end
            end
          end
        end

        ST_LOAD_DRAIN: begin
          mac_valid_q <= 1'b0;
          if (
            response_count_q == 0 ||
            (response_count_q == 1 && load_response_pop)
          )
            state_q <= ST_DONE;
        end

        ST_PSUM_WRITE: begin
          if (c_beat_q + 1 >= valid_c_beats) begin
            progress_q <=
              progress_q + {60'd0, valid_lanes_q};
            state_q <= ST_NEXT_TILE;
          end else begin
            c_beat_q <= c_beat_q + 1'b1;
          end
        end

        ST_EPILOGUE: begin
          output_data_q[epilogue_lane_q * 8 +: 8] <=
            requant_int8_nearest_even(
              accum_q[epilogue_lane_q],
              requant_shift_q
            );
          if (epilogue_lane_q == 3'd7)
            state_q <= ST_C_WRITE_REQ;
          else
            epilogue_lane_q <= epilogue_lane_q + 1'b1;
        end

        ST_C_PACK: begin
          c_write_data_q <= psum_packed_accum;
          state_q <= ST_C_WRITE_REQ;
        end

        ST_C_READ_REQ:
          if (c_beat_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, c_beat_addr[47:0]);
          else if (l1_req_ready_i)
            state_q <= ST_C_READ_RSP;

        ST_C_READ_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                c_beat_addr[47:0]
              );
            else begin
              c_write_data_q[31:0] <=
                add_int32_saturate(
                  accum_q[{c_beat_q[1:0], 1'b0}],
                  l1_rsp_rdata_i[31:0]
                );
              c_write_data_q[63:32] <=
                add_int32_saturate(
                  accum_q[
                    {c_beat_q[1:0], 1'b0} + 3'd1
                  ],
                  l1_rsp_rdata_i[63:32]
                );
              state_q <= ST_C_WRITE_REQ;
            end
          end

        ST_C_WRITE_REQ: begin
          if (
            (opcode_q == NPU_MATRIX_GEMM &&
             c_tile_addr[63:20] != 0) ||
            (opcode_q != NPU_MATRIX_GEMM &&
             c_beat_addr[63:20] != 0)
          )
            fail_task(
              NPU_STATUS_ADDR_FAULT,
              opcode_q == NPU_MATRIX_GEMM
                ? c_tile_addr[47:0]
                : c_beat_addr[47:0]
            );
          else if (l1_req_ready_i)
            state_q <= ST_C_WRITE_RSP;
        end

        ST_C_WRITE_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                opcode_q == NPU_MATRIX_GEMM
                  ? c_tile_addr[47:0]
                  : c_beat_addr[47:0]
              );
            else if (
              opcode_q == NPU_MATRIX_GEMM ||
              c_beat_q + 1 >= valid_c_beats
            ) begin
              progress_q <=
                progress_q + {60'd0, valid_lanes_q};
              state_q <= ST_NEXT_TILE;
            end else begin
              c_beat_q <= c_beat_q + 1'b1;
              if (bypass_active_q)
                state_q <= ST_C_PACK;
              else
                state_q <= ST_C_READ_REQ;
            end
          end

        ST_NEXT_TILE:
          if (n_tile_q + 1 < b_n_tiles_q) begin
            n_tile_q <= n_tile_q + 1'b1;
            b_n_tile_base_q <= b_n_tile_base_q + 64'd128;
            state_q <= ST_START_TILE;
          end else if (row_q + 1 < matrix_m_q) begin
            row_q <= row_q + 1'b1;
            n_tile_q <= 32'd0;
            a_row_base_q <=
              a_row_base_q + {32'd0, lda_bytes_q};
            c_row_base_q <=
              c_row_base_q + {32'd0, ldc_bytes_q};
            b_n_tile_base_q <= b_base_q;
            state_q <= ST_START_TILE;
          end else begin
            status_q <= NPU_STATUS_SUCCESS;
            if (opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD) begin
              psum_has_data_q <= 1'b1;
            end else if (
              opcode_q == NPU_MATRIX_GEMM_ACCUM &&
              bypass_active_q
            ) begin
              psum_valid_q <= 1'b0;
              psum_has_data_q <= 1'b0;
              bypass_active_q <= 1'b0;
            end
            state_q <= ST_DONE;
          end

        ST_DONE:
          if (done_ready_i)
            state_q <= ST_IDLE;

        default: begin
          psum_valid_q <= 1'b0;
          psum_has_data_q <= 1'b0;
          state_q <= ST_IDLE;
        end
      endcase
    end
  end

endmodule
