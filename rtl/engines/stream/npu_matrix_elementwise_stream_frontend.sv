/*
 * P0 protocol model for the unified Matrix/elementwise wide stream.
 *
 * Every input token is one complete 128-byte L1 row. source_id_i marks its
 * role. Local binary operations consume SRC0 then SRC1; SELECT also consumes
 * PRED; unary operations consume only SRC0. A 32-lane ALU processes one
 * logical chunk per cycle, so full INT4/8/16/32 rows take 8/4/2/1 cycles.
 * Matrix arithmetic is forwarded to a PE adapter.
 *
 * Single-entry input/output elastic buffers break L1 ready paths. They are
 * an area probe, not the final bank-local storage implementation.
 */
module npu_matrix_elementwise_stream_frontend #(
  parameter int unsigned MATRIX_ROWS = 16,
  parameter int unsigned READ_TOKEN_W = MATRIX_ROWS * 64,
  parameter int unsigned SIMD_LANES = MATRIX_ROWS * 2,
  parameter int unsigned READ_FIFO_DEPTH = 1,
  parameter int unsigned WRITE_FIFO_DEPTH = 1
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          clear_i,

  input  logic          cfg_valid_i,
  output logic          cfg_ready_o,
  input  logic          cfg_matrix_i,
  input  logic [7:0]    cfg_opcode_i,
  input  logic [1:0]    cfg_src_dtype_i,
  input  logic [1:0]    cfg_dst_dtype_i,
  input  logic [2:0]    cfg_compare_mode_i,
  input  logic [1:0]    cfg_overflow_mode_i,
  input  logic signed [31:0] cfg_scalar0_i,
  input  logic signed [31:0] cfg_scalar1_i,

  input  logic          wide_read_valid_i,
  output logic          wide_read_ready_o,
  input  logic [2:0]    wide_read_source_id_i,
  input  logic [2:0]    wide_read_phase_i,
  input  logic [READ_TOKEN_W-1:0] wide_read_data_i,
  input  logic [READ_TOKEN_W/8-1:0] wide_read_byte_mask_i,
  input  logic [8:0]    wide_read_element_count_i,
  input  logic          wide_read_last_i,

  output logic          matrix_req_valid_o,
  input  logic          matrix_req_ready_i,
  output logic [7:0]    matrix_req_opcode_o,
  output logic [1:0]    matrix_req_src_dtype_o,
  output logic [1:0]    matrix_req_dst_dtype_o,
  output logic [2:0]    matrix_req_source_id_o,
  output logic [2:0]    matrix_req_phase_o,
  output logic [READ_TOKEN_W-1:0] matrix_req_data_o,
  output logic [READ_TOKEN_W/8-1:0] matrix_req_byte_mask_o,
  output logic [8:0]    matrix_req_element_count_o,
  output logic          matrix_req_last_o,

  input  logic          matrix_rsp_valid_i,
  output logic          matrix_rsp_ready_o,
  input  logic [READ_TOKEN_W-1:0] matrix_rsp_data_i,
  input  logic [READ_TOKEN_W/8-1:0] matrix_rsp_byte_mask_i,
  input  logic [8:0]    matrix_rsp_element_count_i,
  input  logic          matrix_rsp_last_i,
  input  logic          matrix_rsp_fault_i,

  output logic          wide_write_valid_o,
  input  logic          wide_write_ready_i,
  output logic [READ_TOKEN_W-1:0] wide_write_data_o,
  output logic [READ_TOKEN_W/8-1:0] wide_write_byte_mask_o,
  output logic [8:0]    wide_write_element_count_o,
  output logic          wide_write_last_o,
  output logic          wide_write_fault_o,
  output logic          busy_o
);
  import npu_engine_pkg::*;

  localparam logic [2:0] SOURCE_SRC0 = 3'd0;
  localparam logic [2:0] SOURCE_SRC1 = 3'd1;
  localparam logic [2:0] SOURCE_PRED = 3'd3;

  localparam int unsigned TOKEN_BYTES = READ_TOKEN_W / 8;
  localparam int unsigned READ_RECORD_W =
    3 + 3 + READ_TOKEN_W + TOKEN_BYTES + 9 + 1;
  localparam int unsigned WRITE_RECORD_W =
    READ_TOKEN_W + TOKEN_BYTES + 9 + 1 + 1;

  typedef enum logic [1:0] {
    LOCAL_COLLECT,
    LOCAL_COMPUTE,
    LOCAL_EMIT
  } local_state_e;

  logic cfg_active_q;
  logic cfg_matrix_q;
  logic [7:0] cfg_opcode_q;
  logic [1:0] cfg_src_dtype_q;
  logic [1:0] cfg_dst_dtype_q;
  logic [2:0] cfg_compare_mode_q;
  logic [1:0] cfg_overflow_mode_q;
  logic signed [31:0] cfg_scalar0_q;
  logic signed [31:0] cfg_scalar1_q;

  logic read_fifo_s_ready;
  logic read_fifo_m_valid;
  logic read_fifo_m_ready;
  logic [READ_RECORD_W-1:0] read_fifo_m_data;
  logic [2:0] read_source_id;
  logic [2:0] read_phase;
  logic [READ_TOKEN_W-1:0] read_data;
  logic [TOKEN_BYTES-1:0] read_byte_mask;
  logic [8:0] read_element_count;
  logic read_last;

  logic write_fifo_s_valid;
  logic write_fifo_s_ready;
  logic [WRITE_RECORD_W-1:0] write_fifo_s_data;
  logic write_fifo_m_valid;
  logic [WRITE_RECORD_W-1:0] write_fifo_m_data;

  local_state_e local_state_q;
  logic [1:0] collect_phase_q;
  logic [READ_TOKEN_W-1:0] src0_shift_q;
  logic [READ_TOKEN_W-1:0] src1_shift_q;
  logic [READ_TOKEN_W-1:0] predicate_shift_q;
  logic [READ_TOKEN_W-1:0] result_q;
  logic [TOKEN_BYTES-1:0] result_mask_q;
  logic [8:0] result_count_q;
  logic result_last_q;
  logic result_fault_q;
  logic [3:0] chunk_index_q;
  logic [3:0] chunk_count_q;

  logic local_opcode_known;
  logic local_binary_opcode;
  logic local_predicate_opcode;
  logic local_config_bad;
  logic [8:0] source_capacity;
  logic [8:0] destination_capacity;
  logic [5:0] active_lane_count;
  logic [8:0] chunk_element_base;
  logic [READ_TOKEN_W-1:0] alu_result;
  logic alu_overflow_fault;
  logic [TOKEN_BYTES-1:0] generated_result_mask;
  logic [9:0] result_byte_count;

  wire cfg_accept = cfg_valid_i && cfg_ready_o;
  wire output_accept = wide_write_valid_o && wide_write_ready_i;
  wire read_accept = read_fifo_m_valid && read_fifo_m_ready;
  wire local_last_chunk = chunk_index_q + 1'b1 >= chunk_count_q;

  assign cfg_ready_o = !cfg_active_q &&
    !read_fifo_m_valid && !write_fifo_m_valid;
  assign wide_read_ready_o = cfg_active_q && read_fifo_s_ready;
  assign busy_o = cfg_active_q || read_fifo_m_valid || write_fifo_m_valid;

  npu_sync_fifo #(
    .WIDTH(READ_RECORD_W), .DEPTH(READ_FIFO_DEPTH)
  ) u_wide_read_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(clear_i),
    .s_valid_i(wide_read_valid_i && cfg_active_q),
    .s_ready_o(read_fifo_s_ready),
    .s_data_i({wide_read_last_i, wide_read_element_count_i,
      wide_read_byte_mask_i, wide_read_data_i, wide_read_phase_i,
      wide_read_source_id_i}),
    .m_valid_o(read_fifo_m_valid), .m_ready_i(read_fifo_m_ready),
    .m_data_o(read_fifo_m_data), .empty_after_o()
  );

  assign {read_last, read_element_count, read_byte_mask, read_data,
    read_phase, read_source_id} = read_fifo_m_data;

  always_comb begin
    local_opcode_known = 1'b1;
    local_binary_opcode = 1'b1;
    local_predicate_opcode = 1'b0;
    case (cfg_opcode_q)
      NPU_VECTOR_ADD, NPU_VECTOR_SUB, NPU_VECTOR_MAX,
      NPU_VECTOR_MIN, NPU_VECTOR_CMP: begin end
      NPU_VECTOR_SELECT: local_predicate_opcode = 1'b1;
      NPU_VECTOR_CLAMP,
      NPU_VECTOR_RELU: local_binary_opcode = 1'b0;
      default: begin
        local_opcode_known = 1'b0;
        local_binary_opcode = 1'b0;
      end
    endcase

    case (cfg_src_dtype_q)
      NPU_DTYPE_INT4: source_capacity = 9'(READ_TOKEN_W / 4);
      NPU_DTYPE_INT8: source_capacity = 9'(READ_TOKEN_W / 8);
      NPU_DTYPE_INT16: source_capacity = 9'(READ_TOKEN_W / 16);
      default: source_capacity = 9'(READ_TOKEN_W / 32);
    endcase
    case (cfg_dst_dtype_q)
      NPU_DTYPE_INT4: destination_capacity = 9'(READ_TOKEN_W / 4);
      NPU_DTYPE_INT8: destination_capacity = 9'(READ_TOKEN_W / 8);
      NPU_DTYPE_INT16: destination_capacity = 9'(READ_TOKEN_W / 16);
      default: destination_capacity = 9'(READ_TOKEN_W / 32);
    endcase

    local_config_bad = !local_opcode_known ||
      read_element_count == 0 ||
      read_element_count > source_capacity ||
      read_element_count > destination_capacity ||
      ((cfg_opcode_q == NPU_VECTOR_ADD ||
        cfg_opcode_q == NPU_VECTOR_SUB ||
        cfg_opcode_q == NPU_VECTOR_MAX ||
        cfg_opcode_q == NPU_VECTOR_MIN ||
        cfg_opcode_q == NPU_VECTOR_SELECT ||
        cfg_opcode_q == NPU_VECTOR_CLAMP ||
        cfg_opcode_q == NPU_VECTOR_RELU) &&
       cfg_dst_dtype_q != cfg_src_dtype_q) ||
      (cfg_opcode_q == NPU_VECTOR_CMP &&
       cfg_dst_dtype_q != NPU_DTYPE_INT8) ||
      (cfg_opcode_q == NPU_VECTOR_CLAMP &&
       cfg_scalar0_q > cfg_scalar1_q);

    chunk_element_base = 9'(chunk_index_q) * 9'(SIMD_LANES);
    if (result_count_q - chunk_element_base >= 9'(SIMD_LANES))
      active_lane_count = 6'(SIMD_LANES);
    else
      active_lane_count = 6'(result_count_q - chunk_element_base);

    case (cfg_dst_dtype_q)
      NPU_DTYPE_INT4: result_byte_count =
        ({1'b0, read_element_count} + 1'b1) >> 1;
      NPU_DTYPE_INT8: result_byte_count = {1'b0, read_element_count};
      NPU_DTYPE_INT16: result_byte_count = {read_element_count, 1'b0};
      default: result_byte_count = 10'({read_element_count, 2'b00});
    endcase
    generated_result_mask = '0;
    for (integer byte_index = 0; byte_index < TOKEN_BYTES;
         byte_index = byte_index + 1) begin
      if (byte_index < result_byte_count)
        generated_result_mask[byte_index] = 1'b1;
    end
  end

  npu_stream_elementwise_alu #(
    .MATRIX_ROWS(MATRIX_ROWS), .TOKEN_W(READ_TOKEN_W),
    .SIMD_LANES(SIMD_LANES)
  ) u_local_alu (
    .opcode_i(cfg_opcode_q), .src_dtype_i(cfg_src_dtype_q),
    .dst_dtype_i(cfg_dst_dtype_q), .compare_mode_i(cfg_compare_mode_q),
    .overflow_mode_i(cfg_overflow_mode_q), .scalar0_i(cfg_scalar0_q),
    .scalar1_i(cfg_scalar1_q), .src0_i(src0_shift_q),
    .src1_i(src1_shift_q),
    .predicate_i(predicate_shift_q[SIMD_LANES-1:0]),
    .element_count_i(active_lane_count), .result_o(alu_result),
    .overflow_fault_o(alu_overflow_fault)
  );

  assign matrix_req_valid_o = cfg_active_q && cfg_matrix_q &&
    read_fifo_m_valid;
  assign matrix_req_opcode_o = cfg_opcode_q;
  assign matrix_req_src_dtype_o = cfg_src_dtype_q;
  assign matrix_req_dst_dtype_o = cfg_dst_dtype_q;
  assign matrix_req_source_id_o = read_source_id;
  assign matrix_req_phase_o = read_phase;
  assign matrix_req_data_o = read_data;
  assign matrix_req_byte_mask_o = read_byte_mask;
  assign matrix_req_element_count_o = read_element_count;
  assign matrix_req_last_o = read_last;

  assign read_fifo_m_ready = cfg_active_q &&
    (cfg_matrix_q ? matrix_req_ready_i : local_state_q == LOCAL_COLLECT);
  assign matrix_rsp_ready_o = cfg_active_q && cfg_matrix_q &&
    write_fifo_s_ready;
  assign write_fifo_s_valid = cfg_active_q &&
    (cfg_matrix_q ? matrix_rsp_valid_i : local_state_q == LOCAL_EMIT);
  assign write_fifo_s_data = cfg_matrix_q ? {
    matrix_rsp_fault_i, matrix_rsp_last_i, matrix_rsp_element_count_i,
    matrix_rsp_byte_mask_i, matrix_rsp_data_i
  } : {
    result_fault_q, result_last_q, result_count_q,
    result_mask_q, result_q
  };

  npu_sync_fifo #(
    .WIDTH(WRITE_RECORD_W), .DEPTH(WRITE_FIFO_DEPTH)
  ) u_wide_write_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(clear_i),
    .s_valid_i(write_fifo_s_valid), .s_ready_o(write_fifo_s_ready),
    .s_data_i(write_fifo_s_data), .m_valid_o(write_fifo_m_valid),
    .m_ready_i(wide_write_ready_i), .m_data_o(write_fifo_m_data),
    .empty_after_o()
  );

  assign wide_write_valid_o = write_fifo_m_valid;
  assign {wide_write_fault_o, wide_write_last_o,
    wide_write_element_count_o, wide_write_byte_mask_o,
    wide_write_data_o} = write_fifo_m_data;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      cfg_active_q <= 1'b0;
      local_state_q <= LOCAL_COLLECT;
      collect_phase_q <= 2'd0;
      chunk_index_q <= 4'd0;
      chunk_count_q <= 4'd0;
      result_fault_q <= 1'b0;
    end else if (clear_i) begin
      cfg_active_q <= 1'b0;
      local_state_q <= LOCAL_COLLECT;
      collect_phase_q <= 2'd0;
      chunk_index_q <= 4'd0;
      chunk_count_q <= 4'd0;
      result_fault_q <= 1'b0;
    end else begin
      if (cfg_accept) begin
        cfg_active_q <= 1'b1;
        local_state_q <= LOCAL_COLLECT;
        collect_phase_q <= 2'd0;
        result_fault_q <= 1'b0;
      end else if (output_accept && wide_write_last_o) begin
        cfg_active_q <= 1'b0;
      end

      if (!cfg_matrix_q) begin
        case (local_state_q)
          LOCAL_COLLECT: if (read_accept) begin
            case (collect_phase_q)
          2'd0: begin
            result_fault_q <= local_config_bad ||
              read_source_id != SOURCE_SRC0 || read_phase != 3'd0;
            chunk_index_q <= 4'd0;
            chunk_count_q <= 4'((read_element_count +
              9'(SIMD_LANES - 1)) / 9'(SIMD_LANES));
            if (local_binary_opcode) begin
              collect_phase_q <= 2'd1;
            end else begin
              local_state_q <= LOCAL_COMPUTE;
            end
          end
          2'd1: begin
            result_fault_q <= result_fault_q ||
              read_source_id != SOURCE_SRC1 ||
              read_phase != 3'd0 ||
              read_element_count != result_count_q ||
              read_last != result_last_q;
            if (local_predicate_opcode) begin
              collect_phase_q <= 2'd2;
            end else begin
              local_state_q <= LOCAL_COMPUTE;
            end
          end
          default: begin
            result_fault_q <= result_fault_q ||
              read_source_id != SOURCE_PRED ||
              read_phase != 3'd0 ||
              read_element_count != result_count_q ||
              read_last != result_last_q;
            local_state_q <= LOCAL_COMPUTE;
          end
            endcase
          end

          LOCAL_COMPUTE: begin
            result_fault_q <= result_fault_q || alu_overflow_fault;
            if (local_last_chunk) begin
              local_state_q <= LOCAL_EMIT;
            end else begin
              chunk_index_q <= chunk_index_q + 1'b1;
            end
          end

          default: if (write_fifo_s_ready) begin
            local_state_q <= LOCAL_COLLECT;
            collect_phase_q <= 2'd0;
          end
        endcase
      end
    end
  end

  // Wide payload is intentionally reset-free. Valid/state bits above make
  // its value unobservable until the corresponding source has been captured.
  always_ff @(posedge clk_i) begin
    if (!clear_i && !cfg_matrix_q) begin
      case (local_state_q)
        LOCAL_COLLECT: if (read_accept) begin
          case (collect_phase_q)
            2'd0: begin
              src0_shift_q <= read_data;
              result_q <= '0;
              result_count_q <= read_element_count;
              result_last_q <= read_last;
              if (!local_binary_opcode)
                result_mask_q <= generated_result_mask;
            end
            2'd1: begin
              src1_shift_q <= read_data;
              if (!local_predicate_opcode)
                result_mask_q <= generated_result_mask;
            end
            default: begin
              predicate_shift_q <= read_data;
              result_mask_q <= generated_result_mask;
            end
          endcase
        end
        LOCAL_COMPUTE: begin
          case (cfg_dst_dtype_q)
            NPU_DTYPE_INT4:
              result_q[chunk_index_q * SIMD_LANES * 4 +:
                SIMD_LANES * 4] <= alu_result[SIMD_LANES * 4-1:0];
            NPU_DTYPE_INT8:
              result_q[chunk_index_q * SIMD_LANES * 8 +:
                SIMD_LANES * 8] <= alu_result[SIMD_LANES * 8-1:0];
            NPU_DTYPE_INT16:
              result_q[chunk_index_q * SIMD_LANES * 16 +:
                SIMD_LANES * 16] <= alu_result[SIMD_LANES * 16-1:0];
            default: result_q <= alu_result;
          endcase
          case (cfg_src_dtype_q)
            NPU_DTYPE_INT4: begin
              src0_shift_q <= src0_shift_q >> (SIMD_LANES * 4);
              src1_shift_q <= src1_shift_q >> (SIMD_LANES * 4);
            end
            NPU_DTYPE_INT8: begin
              src0_shift_q <= src0_shift_q >> (SIMD_LANES * 8);
              src1_shift_q <= src1_shift_q >> (SIMD_LANES * 8);
            end
            NPU_DTYPE_INT16: begin
              src0_shift_q <= src0_shift_q >> (SIMD_LANES * 16);
              src1_shift_q <= src1_shift_q >> (SIMD_LANES * 16);
            end
            default: begin
              src0_shift_q <= '0;
              src1_shift_q <= '0;
            end
          endcase
          predicate_shift_q <= predicate_shift_q >> SIMD_LANES;
        end
        default: begin end
      endcase
    end
  end

  always_ff @(posedge clk_i) begin
    if (cfg_accept) begin
      cfg_matrix_q <= cfg_matrix_i;
      cfg_opcode_q <= cfg_opcode_i;
      cfg_src_dtype_q <= cfg_src_dtype_i;
      cfg_dst_dtype_q <= cfg_dst_dtype_i;
      cfg_compare_mode_q <= cfg_compare_mode_i;
      cfg_overflow_mode_q <= cfg_overflow_mode_i;
      cfg_scalar0_q <= cfg_scalar0_i;
      cfg_scalar1_q <= cfg_scalar1_i;
    end
  end

  initial begin
    if (MATRIX_ROWS < 1 || MATRIX_ROWS > 16)
      $fatal(1, "MATRIX_ROWS must be between 1 and 16");
    if (READ_TOKEN_W != MATRIX_ROWS * 64 ||
        SIMD_LANES != MATRIX_ROWS * 2)
      $fatal(1, "stream width and SIMD lanes must track MATRIX_ROWS");
  end
endmodule
