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
   * time.  Each K step reads one signed INT8 A value and one 64-bit row
   * from the KT16/NT8 tiled B tensor, then updates eight accumulators.
   */
  typedef enum logic [3:0] {
    ST_IDLE,
    ST_START_TILE,
    ST_A_REQ,
    ST_A_RSP,
    ST_B_REQ,
    ST_B_RSP,
    ST_MAC,
    ST_EPILOGUE,
    ST_C_READ_REQ,
    ST_C_READ_RSP,
    ST_C_WRITE_REQ,
    ST_C_WRITE_RSP,
    ST_NEXT_TILE,
    ST_DONE
  } state_t;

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
  logic [31:0] k_q;
  logic [3:0] valid_lanes_q;
  logic [2:0] epilogue_lane_q;
  logic [2:0] c_beat_q;

  logic [63:0] b_base_q;
  logic [63:0] a_row_base_q;
  logic [63:0] c_row_base_q;
  logic [63:0] a_k_addr_q;
  logic [63:0] b_n_tile_base_q;
  logic [63:0] b_k_block_base_q;

  logic signed [7:0] a_value_q;
  logic [63:0] b_row_q;
  logic signed [63:0] accum_q [0:7];
  logic [63:0] output_data_q;
  logic [63:0] c_write_data_q;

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

  wire [63:0] a_read_addr =
    {a_k_addr_q[63:3], 3'b000};
  wire [63:0] b_row_addr =
    b_k_block_base_q + {57'd0, k_q[3:0], 3'b000};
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

  task automatic fail_task(
    input logic [7:0] fail_status,
    input logic [47:0] fail_addr
  );
    begin
      status_q <= fail_status;
      fault_addr_q <= fail_addr;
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

    case (state_q)
      ST_A_REQ: begin
        l1_req_valid_o = a_read_addr[63:20] == 0;
        l1_req_addr_o = a_read_addr[19:0];
      end

      ST_A_RSP:
        l1_rsp_ready_o = 1'b1;

      ST_B_REQ: begin
        l1_req_valid_o = b_row_addr[63:20] == 0;
        l1_req_addr_o = b_row_addr[19:0];
      end

      ST_B_RSP:
        l1_rsp_ready_o = 1'b1;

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
      k_q <= 32'd0;
      valid_lanes_q <= 4'd0;
      epilogue_lane_q <= 3'd0;
      c_beat_q <= 3'd0;
      b_base_q <= 64'd0;
      a_row_base_q <= 64'd0;
      c_row_base_q <= 64'd0;
      a_k_addr_q <= 64'd0;
      b_n_tile_base_q <= 64'd0;
      b_k_block_base_q <= 64'd0;
      a_value_q <= 8'sd0;
      b_row_q <= 64'd0;
      output_data_q <= 64'd0;
      c_write_data_q <= 64'd0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= 64'd0;
      for (lane = 0; lane < 8; lane = lane + 1)
        accum_q[lane] <= 64'sd0;
    end else begin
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
            state_q <= ST_START_TILE;
          end
        end

        ST_START_TILE: begin
          k_q <= 32'd0;
          valid_lanes_q <= next_valid_lanes;
          epilogue_lane_q <= 3'd0;
          c_beat_q <= 3'd0;
          a_k_addr_q <= a_row_base_q;
          b_k_block_base_q <= b_n_tile_base_q;
          output_data_q <= 64'd0;
          for (lane = 0; lane < 8; lane = lane + 1)
            accum_q[lane] <= 64'sd0;
          state_q <= ST_A_REQ;
        end

        ST_A_REQ:
          if (a_k_addr_q[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, a_k_addr_q[47:0]);
          else if (l1_req_ready_i)
            state_q <= ST_A_RSP;

        ST_A_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                a_k_addr_q[47:0]
              );
            else begin
              a_value_q <=
                $signed(
                  l1_rsp_rdata_i[
                    a_k_addr_q[2:0] * 8 +: 8
                  ]
                );
              state_q <= ST_B_REQ;
            end
          end

        ST_B_REQ:
          if (b_row_addr[63:20] != 0)
            fail_task(NPU_STATUS_ADDR_FAULT, b_row_addr[47:0]);
          else if (l1_req_ready_i)
            state_q <= ST_B_RSP;

        ST_B_RSP:
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(
                memory_status_to_task(l1_rsp_status_i),
                b_row_addr[47:0]
              );
            else begin
              b_row_q <= l1_rsp_rdata_i;
              state_q <= ST_MAC;
            end
          end

        ST_MAC: begin
          for (lane = 0; lane < 8; lane = lane + 1)
            accum_q[lane] <=
              accum_q[lane] +
              ($signed(a_value_q) *
               $signed(b_row_q[lane * 8 +: 8]));
          if (k_q + 1 >= matrix_k_q) begin
            if (opcode_q == NPU_MATRIX_GEMM) begin
              epilogue_lane_q <= 3'd0;
              state_q <= ST_EPILOGUE;
            end else begin
              c_beat_q <= 3'd0;
              state_q <= ST_C_READ_REQ;
            end
          end else begin
            k_q <= k_q + 1'b1;
            a_k_addr_q <= a_k_addr_q + 1'b1;
            if (k_q[3:0] == 4'hf)
              b_k_block_base_q <=
                b_k_block_base_q +
                ({32'd0, b_n_tiles_q} << 7);
            state_q <= ST_A_REQ;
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
            state_q <= ST_DONE;
          end

        ST_DONE:
          if (done_ready_i)
            state_q <= ST_IDLE;

        default:
          state_q <= ST_IDLE;
      endcase
    end
  end

endmodule
