module npu_dma_datapath (
  input  logic          clk_i,
  input  logic [4:0]    state_i,
  input  logic [2047:0] desc_i,
  input  logic [7:0]    opcode_i,

  input  logic          task_accept_i,
  input  logic          shape_start_i,
  input  logic          prep_fill_i,
  input  logic          read_capture_i,
  input  logic [63:0]   read_data_i,
  input  logic          source_cache_capture_i,
  input  logic          convert_i,
  input  logic          rmw_capture_i,
  input  logic [63:0]   rmw_data_i,
  input  logic          write_success_i,
  input  logic          burst_error_beat_i,
  input  logic          burst_drain_i,
  input  logic          stream_complete_i,
  input  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W:0]
                       stream_completed_beats_i,
  input  logic          advance_i,
  input  logic          gather_index_capture_i,
  input  logic [63:0]   gather_index_data_i,
  input  logic          gather_mul_step_i,

  output logic [7:0]    src_space_o,
  output logic [7:0]    dst_space_o,
  output logic [48:0]   current_src_addr_o,
  output logic [48:0]   current_dst_addr_o,
  output logic          source_in_range_o,
  output logic          source_cache_hit_o,
  output logic          destination_in_range_o,
  output logic          source_alignment_ok_o,
  output logic          destination_alignment_ok_o,
  output logic          region_valid_o,
  output logic          regions_overlap_o,
  output logic          fast_candidate_o,
  output logic          fast_beat_o,
  output logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
                         fast_beats_remaining_o,
  output logic          fast_row_has_more_o,
  output logic          fast_burst_row_has_more_o,
  output logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
                       fast_prefetch_beats_o,
  output logic          fast_prefetch_repeat_o,
  output logic          fast_prefetch_triple_o,
  output logic          fast_after_prefetch_row_has_more_o,
  output logic          fast_after_two_prefetch_row_has_more_o,
  output logic          fast_after_three_prefetch_row_has_more_o,
  output logic          transpose_tile_mode_o,
  output logic          transpose_tile_read_last_o,
  output logic          transpose_tile_write_last_o,
  output logic          transpose_tile_more_o,
  output logic          shape_last_bit_o,
  output logic          shape_more_dims_o,
  output logic          shape_zero_o,
  output logic          shape_overflow_o,
  output logic [63:0]   write_data_o,
  output logic [7:0]    write_strb_o,
  output logic [63:0]   progress_o,
  output logic [1:0]    advance_action_o,
  output logic [20:0]   gather_index_addr_o,
  output logic          gather_index_in_range_o,
  output logic          gather_mul_last_o
);

  import npu_engine_pkg::*;

  localparam logic [4:0] ST_CHECK        = 5'd1;
  localparam logic [4:0] ST_SHAPE_LOAD   = 5'd2;
  localparam logic [4:0] ST_SHAPE_MUL    = 5'd3;
  localparam logic [4:0] ST_CURSOR_INIT  = 5'd5;
  localparam logic [4:0] ST_PREP         = 5'd6;
  localparam logic [4:0] ST_READ_REQ     = 5'd9;
  localparam logic [4:0] ST_FAST_LIMITS  = 5'd7;
  localparam logic [4:0] ST_FAST_SELECT  = 5'd8;
  localparam logic [4:0] ST_FAST_PREFETCH_LIMITS = 5'd24;
  localparam logic [4:0] ST_FAST_PREFETCH_SELECT = 5'd25;
  localparam logic [4:0] ST_FAST_PREFETCH_FLAGS = 5'd26;
  localparam logic [4:0] ST_READ_RSP     = 5'd10;
  localparam logic [4:0] ST_CONVERT      = 5'd11;
  localparam logic [4:0] ST_RMW_RSP      = 5'd13;
  localparam logic [4:0] ST_WRITE_RSP    = 5'd15;
  localparam logic [4:0] ST_WRITE_REQ    = 5'd14;
  localparam logic [4:0] ST_BURST_DRAIN  = 5'd16;
  localparam logic [4:0] ST_ADVANCE      = 5'd17;
  localparam logic [4:0] ST_STREAM_WAIT  = 5'd19;
  localparam logic [4:0] ST_GATHER_INDEX_RSP = 5'd21;
  localparam logic [4:0] ST_GATHER_MUL   = 5'd22;

  localparam logic [1:0] ADVANCE_PREP  = 2'd0;
  localparam logic [1:0] ADVANCE_AGAIN = 2'd1;
  localparam logic [1:0] ADVANCE_DONE  = 2'd2;
  localparam logic [1:0] ADVANCE_GATHER = 2'd3;

  logic signed [31:0] source_value_q;
  logic signed [31:0] result_q;
  logic [63:0] rmw_beat_q;
  logic [63:0] source_cache_q;
  logic [45:0] source_cache_addr_q;
  logic source_cache_valid_q;
  logic fast_beat_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_beats_remaining_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_row_limit_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_src_region_limit_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_dst_region_limit_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_page_limit_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_burst_limit_q;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_prefetch_limit_q;
  logic [8:0] fast_selected_limit_q;
  logic [9:0] fast_prefetch_row_beats_q;
  logic [9:0] fast_prefetch_src_region_beats_left_q;
  logic [9:0] fast_prefetch_dst_region_beats_left_q;
  logic [9:0] fast_prefetch_page_beats_left_q;
  logic fast_burst_row_has_more_q;
  logic fast_prefetch_repeat_q;
  logic fast_prefetch_triple_q;
  logic fast_after_prefetch_row_has_more_q;
  logic fast_after_two_prefetch_row_has_more_q;
  logic fast_after_three_prefetch_row_has_more_q;
  logic [63:0] progress_q;

  logic [31:0] index_q [0:3];
  logic [31:0] inner_index_q;
  logic [48:0] src_dim_offset_q [0:3];
  logic [48:0] dst_dim_offset_q [0:3];
  logic [48:0] src_inner_base_q;
  logic [48:0] dst_inner_base_q;
  logic [48:0] current_src_addr_q;
  logic [48:0] current_dst_addr_q;
  logic [2:0] advance_dim_q;

  logic [15:0] segment_index_q;
  logic [15:0] segment_byte_q;
  logic [48:0] src_segment_base_q;
  logic [48:0] dst_segment_base_q;

  logic [31:0] transpose_row_q;
  logic [31:0] transpose_col_q;
  logic [48:0] transpose_src_row_base_q;
  logic [48:0] transpose_dst_inner_base_q;
  logic [48:0] transpose_dst_col_base_q;
  logic [48:0] transpose_dst_row_offset_q;
  logic [48:0] transpose_tile_src_cursor_q;
  logic [48:0] transpose_tile_dst_cursor_q;
  logic [1:0] transpose_tile_read_index_q;
  logic [1:0] transpose_tile_write_index_q;
  logic [255:0] transpose_tile_data_q;
  wire [7:0] transpose_tile_write_bit_index =
    {2'b00, transpose_tile_write_index_q, 4'b0000};
  logic same_space_q;

  logic [8:0] gather_block_index_q;
  logic [48:0] indexed_linear_base_q;
  logic [48:0] gather_mul_accum_q;
  logic [48:0] gather_mul_multiplicand_q;
  logic [12:0] gather_mul_multiplier_q;
  logic [3:0] gather_mul_bit_q;

  logic [95:0] shape_product_q;
  logic [95:0] shape_mul_accum_q;
  logic [95:0] shape_mul_multiplicand_q;
  logic [31:0] shape_mul_multiplier_q;
  logic [5:0] shape_mul_bit_q;
  logic [2:0] shape_dim_q;
  logic shape_zero_q;
  logic shape_overflow_q;

  wire [63:0] src_base = desc_i[64 +: 64];
  wire [63:0] index_base = desc_i[128 +: 64];
  wire [63:0] dst_base = desc_i[256 +: 64];
  wire [31:0] numeric_cfg = desc_i[448 +: 32];
  wire [1:0] src_dtype = numeric_cfg[1:0];
  wire [1:0] dst_dtype = numeric_cfg[7:6];
  wire [7:0] rank = desc_i[16'h40 * 8 +: 8];
  wire [7:0] src_space = desc_i[16'h41 * 8 +: 8];
  wire [7:0] dst_space = desc_i[16'h42 * 8 +: 8];
  wire [7:0] convert_mode = desc_i[16'h43 * 8 +: 8];
  wire [7:0] burst_beats_minus1 = desc_i[16'h44 * 8 +: 8];
  wire [159:0] shape_packed = desc_i[16'h48 * 8 +: 160];
  wire [159:0] src_stride_packed = desc_i[16'h60 * 8 +: 160];
  wire [159:0] dst_stride_packed = desc_i[16'h78 * 8 +: 160];
  wire [31:0] fill_value = desc_i[16'h90 * 8 +: 32];
  wire [63:0] src_region_bytes = desc_i[16'h98 * 8 +: 64];
  wire [63:0] dst_region_bytes = desc_i[16'ha0 * 8 +: 64];
  wire [15:0] segment_count = desc_i[16'ha8 * 8 +: 16];
  wire [15:0] segment_bytes = desc_i[16'haa * 8 +: 16];
  wire [31:0] segment_stride = desc_i[16'hac * 8 +: 32];
  wire unused_desc_fields = ^{
    desc_i[2047:1408],
    desc_i[1215:1184],
    desc_i[1151:1120],
    desc_i[959:928],
    desc_i[767:736],
    desc_i[575:552],
    desc_i[511:480],
    desc_i[447:320],
    desc_i[255:192],
    desc_i[63:0]
  };
  wire unused_addr_high = ^{src_base[63:48], dst_base[63:48]};
  wire unused_numeric_cfg = ^{numeric_cfg[31:8], numeric_cfg[5:2]};
  wire unused_burst_bits = ^burst_beats_minus1[7:6];

  wire byte_mode =
    opcode_i == NPU_DMA_PACK || opcode_i == NPU_DMA_SPLIT;
  wire gather_mode = opcode_i == NPU_DMA_GATHER_ND;
  wire scatter_mode = opcode_i == NPU_DMA_SCATTER_ND;
  wire indexed_mode = gather_mode || scatter_mode;
  wire opaque_byte_mode = byte_mode || indexed_mode;
  wire [1:0] transfer_src_dtype =
    opaque_byte_mode ? NPU_DTYPE_INT8 : src_dtype;
  wire [1:0] transfer_dst_dtype =
    opaque_byte_mode ? NPU_DTYPE_INT8 : dst_dtype;

  wire [31:0] shape_0 = shape_packed[31:0];
  wire [31:0] shape_1 = shape_packed[63:32];
  wire [31:0] shape_2 = shape_packed[95:64];
  wire [31:0] shape_3 = shape_packed[127:96];
  wire [31:0] shape_4 = shape_packed[159:128];
  wire [31:0] src_stride_0 = src_stride_packed[31:0];
  wire [31:0] src_stride_1 = src_stride_packed[63:32];
  wire [31:0] src_stride_2 = src_stride_packed[95:64];
  wire [31:0] src_stride_3 = src_stride_packed[127:96];
  wire [31:0] src_stride_4 = src_stride_packed[159:128];
  wire [31:0] dst_stride_0 = dst_stride_packed[31:0];
  wire [31:0] dst_stride_1 = dst_stride_packed[63:32];
  wire [31:0] dst_stride_2 = dst_stride_packed[95:64];
  wire [31:0] dst_stride_3 = dst_stride_packed[127:96];
  wire [31:0] dst_stride_4 = dst_stride_packed[159:128];

  wire transpose_tile_mode =
    opcode_i == NPU_DMA_TRANSPOSE_2D && rank == 8'd2 &&
    src_space == 8'd0 && dst_space == 8'd0 &&
    src_dtype == NPU_DTYPE_INT16 && dst_dtype == NPU_DTYPE_INT16 &&
    convert_mode == 8'd0 && shape_0 != 0 && shape_1 != 0 &&
    shape_0[1:0] == 2'b00 && shape_1[1:0] == 2'b00 &&
    src_base[2:0] == 3'b000 && dst_base[2:0] == 3'b000 &&
    src_stride_0[2:0] == 3'b000 && dst_stride_0[2:0] == 3'b000 &&
    {2'b00, src_stride_0} >= {1'b0, shape_1, 1'b0} &&
    {2'b00, dst_stride_0} >= {1'b0, shape_0, 1'b0};

  logic [31:0] shape_for_shape_dim;
  logic [31:0] shape_for_inner_dim;
  logic [31:0] shape_for_advance_dim;
  logic [31:0] src_stride_for_advance_dim;
  logic [31:0] dst_stride_for_advance_dim;
  logic signed [31:0] fill_integer;
  logic signed [31:0] clipped_source_value;
  logic [7:0] fast_elements;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_row_limit;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_src_region_limit;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_dst_region_limit;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_page_limit;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_selected_limit;
  logic [10:0] fast_row_beats_after_burst;
  logic [9:0] fast_prefetch_row_beats;
  logic [9:0] fast_prefetch_src_region_beats_left;
  logic [9:0] fast_prefetch_dst_region_beats_left;
  logic [9:0] fast_prefetch_page_beats_left;
  logic [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_prefetch_limit;
  logic fast_prefetch_repeat_ok;
  logic fast_prefetch_triple_ok;
  logic [31:0] stream_completed_elements;
  logic [95:0] shape_mul_sum;
  logic [48:0] gather_mul_sum;
  logic [20:0] gather_index_addr_wide;

  wire [31:0] fast_remaining_elements =
    byte_mode
      ? ({16'd0, segment_bytes} - {16'd0, segment_byte_q})
      : (shape_for_inner_dim - inner_index_q);
  wire [9:0] fast_prefetch_two_beats =
    {fast_burst_limit_q, 1'b0};
  wire [9:0] fast_prefetch_three_beats =
    {1'b0, fast_burst_limit_q} + {fast_burst_limit_q, 1'b0};
  wire [9:0] fast_prefetch_three_limit =
    {1'b0, fast_prefetch_limit_q} + {fast_prefetch_limit_q, 1'b0};
  wire [9:0] fast_prefetch_limit_beats = {1'b0, fast_prefetch_limit_q};
  wire fast_inner_index_in_row = inner_index_q <= shape_for_inner_dim;
  wire fast_aligned_byte_segment =
    byte_mode && src_space == 0 && dst_space == 0 &&
    segment_bytes >= 16'd8 && segment_bytes[2:0] == 3'd0 &&
    segment_stride[2:0] == 3'd0;
  wire [NPU_DMA_FAST_BEAT_COUNT_W-1:0] fast_requested_beats =
    (src_space == 1 && dst_space == 0)
      ? ({1'b0, burst_beats_minus1} + 9'd1)
      : 9'd1;
  wire [49:0] src_region_sum =
    {2'b00, src_base[47:0]} + {1'b0, src_region_bytes[48:0]};
  wire [49:0] dst_region_sum =
    {2'b00, dst_base[47:0]} + {1'b0, dst_region_bytes[48:0]};
  logic [48:0] src_region_end, dst_region_end;
  // Region boundaries are task constants. ST_CHECK precedes every consumer,
  // including REGION_CHECK, cursor initialization and the fast burst stream.
  always_ff @(posedge clk_i) begin
    if (state_i == ST_CHECK) begin
      src_region_end <= ((|src_region_bytes[63:49]) || (|src_region_sum[49:48]))
          ? {1'b1, 48'd0} : src_region_sum[48:0];
      dst_region_end <= ((|dst_region_bytes[63:49]) || (|dst_region_sum[49:48]))
          ? {1'b1, 48'd0} : dst_region_sum[48:0];
    end
  end

  // An element occupies at most four bytes. Split the comparison at an
  // eight-byte boundary: only the low four bits need the byte-count adder.
  // A high-word gap >=2 always fits, gap 1 provides 8+end_low bytes, and
  // gap 0 provides end_low bytes. A negative high gap never fits.
  function automatic logic beat_within_end(
    input logic [48:0] address,
    input logic [48:0] region_end,
    input logic [2:0] byte_count
  );
    logic [46:0] high_gap;
    logic [3:0] low_end;
    begin
      high_gap = {1'b0, region_end[48:3]} - {1'b0, address[48:3]};
      low_end = {1'b0, address[2:0]} + {1'b0, byte_count};
      beat_within_end = !high_gap[46] && ((|high_gap[45:1]) ||
          {high_gap[0], region_end[2:0]} >= low_end);
    end
  endfunction
  wire [45:0] fast_src_region_beats_left =
    46'((current_src_addr_q <= src_region_end
       ? src_region_end - current_src_addr_q : 49'd0) >> 3);
  wire [45:0] fast_dst_region_beats_left =
    46'((current_dst_addr_q <= dst_region_end
       ? dst_region_end - current_dst_addr_q : 49'd0) >> 3);
  wire [31:0] fast_row_beats =
    transfer_src_dtype == NPU_DTYPE_INT8
      ? (fast_remaining_elements >> 3)
      : (transfer_src_dtype == NPU_DTYPE_INT16
         ? (fast_remaining_elements >> 2)
         : (fast_remaining_elements >> 1));
  wire fast_row_partial =
    transfer_src_dtype == NPU_DTYPE_INT8
      ? (|fast_remaining_elements[2:0])
      : (transfer_src_dtype == NPU_DTYPE_INT16
         ? (|fast_remaining_elements[1:0])
         : fast_remaining_elements[0]);
  wire [9:0] fast_page_beats_left =
    10'((13'd4096 - {1'b0, current_src_addr_q[11:0]}) >> 3);
  wire [11:0] fast_prefetch_src_page_offset = current_src_addr_q[11:0] +
    {fast_selected_limit_q, 3'b000};
  wire [9:0] fast_prefetch_page_beats_left_wire =
    10'((13'd4096 - {1'b0, fast_prefetch_src_page_offset}) >> 3);
  wire source_addr_fits_space =
    src_space == 0 ? (current_src_addr_q[48:21] == 0)
                   : (current_src_addr_q[48] == 0);
  wire destination_addr_fits_space =
    dst_space == 0 ? (current_dst_addr_q[48:21] == 0)
                   : (current_dst_addr_q[48] == 0);

  wire [8:0] fast_min_row_src = fast_row_limit_q < fast_src_region_limit_q
    ? fast_row_limit_q : fast_src_region_limit_q;
  wire [8:0] fast_min_dst_page = fast_dst_region_limit_q < fast_page_limit_q
    ? fast_dst_region_limit_q : fast_page_limit_q;
  wire [8:0] fast_min_boundaries = fast_min_row_src < fast_min_dst_page
    ? fast_min_row_src : fast_min_dst_page;

  wire [8:0] fast_prefetch_row_cap = fast_prefetch_row_beats_q >= 10'd256
    ? 9'd256 : fast_prefetch_row_beats_q[8:0];
  wire [8:0] fast_prefetch_src_cap = fast_prefetch_src_region_beats_left_q >= 10'd256
    ? 9'd256 : fast_prefetch_src_region_beats_left_q[8:0];
  wire [8:0] fast_prefetch_dst_cap = fast_prefetch_dst_region_beats_left_q >= 10'd256
    ? 9'd256 : fast_prefetch_dst_region_beats_left_q[8:0];
  wire [8:0] fast_prefetch_page_cap = (src_space != 1 || dst_space != 0) ||
      fast_prefetch_page_beats_left_q >= 10'd256
    ? 9'd256 : fast_prefetch_page_beats_left_q[8:0];
  wire [8:0] fast_prefetch_min_row_src = fast_prefetch_row_cap < fast_prefetch_src_cap
    ? fast_prefetch_row_cap : fast_prefetch_src_cap;
  wire [8:0] fast_prefetch_min_dst_page = fast_prefetch_dst_cap < fast_prefetch_page_cap
    ? fast_prefetch_dst_cap : fast_prefetch_page_cap;
  wire [8:0] fast_prefetch_min_boundaries = fast_prefetch_min_row_src < fast_prefetch_min_dst_page
    ? fast_prefetch_min_row_src : fast_prefetch_min_dst_page;

  always_comb begin
    fast_selected_limit = fast_burst_limit_q < fast_min_boundaries
      ? fast_burst_limit_q : fast_min_boundaries;

    case (shape_dim_q)
      3'd0: shape_for_shape_dim = shape_0;
      3'd1: shape_for_shape_dim = shape_1;
      3'd2: shape_for_shape_dim = shape_2;
      3'd3: shape_for_shape_dim = shape_3;
      3'd4: shape_for_shape_dim = shape_4;
      default: shape_for_shape_dim = 32'd0;
    endcase

    case (rank)
      8'd1: shape_for_inner_dim = shape_0;
      8'd2: shape_for_inner_dim = shape_1;
      8'd3: shape_for_inner_dim = shape_2;
      8'd4: shape_for_inner_dim = shape_3;
      8'd5: shape_for_inner_dim = shape_4;
      default: shape_for_inner_dim = 32'd0;
    endcase

    case (advance_dim_q)
      3'd0: begin
        shape_for_advance_dim = shape_0;
        src_stride_for_advance_dim = src_stride_0;
        dst_stride_for_advance_dim = dst_stride_0;
      end
      3'd1: begin
        shape_for_advance_dim = shape_1;
        src_stride_for_advance_dim = src_stride_1;
        dst_stride_for_advance_dim = dst_stride_1;
      end
      3'd2: begin
        shape_for_advance_dim = shape_2;
        src_stride_for_advance_dim = src_stride_2;
        dst_stride_for_advance_dim = dst_stride_2;
      end
      3'd3: begin
        shape_for_advance_dim = shape_3;
        src_stride_for_advance_dim = src_stride_3;
        dst_stride_for_advance_dim = dst_stride_3;
      end
      3'd4: begin
        shape_for_advance_dim = shape_4;
        src_stride_for_advance_dim = src_stride_4;
        dst_stride_for_advance_dim = dst_stride_4;
      end
      default: begin
        shape_for_advance_dim = 32'd0;
        src_stride_for_advance_dim = 32'd0;
        dst_stride_for_advance_dim = 32'd0;
      end
    endcase

    case (dst_dtype)
      NPU_DTYPE_INT8: fill_integer = {{24{fill_value[7]}}, fill_value[7:0]};
      NPU_DTYPE_INT16: fill_integer = {{16{fill_value[15]}}, fill_value[15:0]};
      default: fill_integer = fill_value;
    endcase

    case (dst_dtype)
      NPU_DTYPE_INT8: begin
        if (source_value_q < -32'sd128)
          clipped_source_value = -32'sd128;
        else if (source_value_q > 32'sd127)
          clipped_source_value = 32'sd127;
        else
          clipped_source_value = source_value_q;
      end
      NPU_DTYPE_INT16: begin
        if (source_value_q < -32'sd32768)
          clipped_source_value = -32'sd32768;
        else if (source_value_q > 32'sd32767)
          clipped_source_value = 32'sd32767;
        else
          clipped_source_value = source_value_q;
      end
      default: clipped_source_value = source_value_q;
    endcase

    case (transfer_src_dtype)
      NPU_DTYPE_INT8: fast_elements = 8'd8;
      NPU_DTYPE_INT16: fast_elements = 8'd4;
      default: fast_elements = 8'd2;
    endcase

    case (transfer_src_dtype)
      NPU_DTYPE_INT8:
        stream_completed_elements = {22'd0, stream_completed_beats_i} << 3;
      NPU_DTYPE_INT16:
        stream_completed_elements = {22'd0, stream_completed_beats_i} << 2;
      default:
        stream_completed_elements = {22'd0, stream_completed_beats_i} << 1;
    endcase

    if (fast_row_beats >= NPU_DMA_FAST_MAX_BEATS)
      fast_row_limit = NPU_DMA_FAST_MAX_BEATS;
    else
      fast_row_limit = {1'b0, fast_row_beats[7:0]};

    if (fast_src_region_beats_left[45:8] != 0)
      fast_src_region_limit = NPU_DMA_FAST_MAX_BEATS;
    else
      fast_src_region_limit = {1'b0, fast_src_region_beats_left[7:0]};

    if (fast_dst_region_beats_left[45:8] != 0)
      fast_dst_region_limit = NPU_DMA_FAST_MAX_BEATS;
    else
      fast_dst_region_limit = {1'b0, fast_dst_region_beats_left[7:0]};

    if (src_space == 1 && dst_space == 0) begin
      if (fast_page_beats_left[9:8] != 0)
        fast_page_limit = NPU_DMA_FAST_MAX_BEATS;
      else
        fast_page_limit = {1'b0, fast_page_beats_left[7:0]};
    end else begin
      fast_page_limit = 9'd1;
    end

    /* Every fast burst is capped at 256 beats and lookahead at three bursts.
     * The row/region comparisons therefore need at most 768 beats. Saturate
     * post-burst capacities at 1023 before comparing; this avoids carrying
     * 32/46-bit subtract-and-compare cones through prefetch selection. */
    if (|fast_row_beats[31:11]) begin
      fast_row_beats_after_burst = 11'd1023;
      fast_prefetch_row_beats = 10'd1023;
    end else if (fast_row_beats[10:0] > {2'b0, fast_selected_limit_q}) begin
      fast_row_beats_after_burst =
        fast_row_beats[10:0] - {2'b0, fast_selected_limit_q};
      if (fast_row_beats_after_burst[10])
        fast_prefetch_row_beats = 10'd1023;
      else
        fast_prefetch_row_beats = fast_row_beats_after_burst[9:0];
    end else begin
      fast_row_beats_after_burst = 11'd0;
      fast_prefetch_row_beats = 10'd0;
    end
    if (|fast_src_region_beats_left[45:10])
      fast_prefetch_src_region_beats_left = 10'd1023;
    else if (fast_src_region_beats_left[9:0] > {1'b0, fast_selected_limit_q})
      fast_prefetch_src_region_beats_left =
        fast_src_region_beats_left[9:0] - {1'b0, fast_selected_limit_q};
    else
      fast_prefetch_src_region_beats_left = 10'd0;
    if (|fast_dst_region_beats_left[45:10])
      fast_prefetch_dst_region_beats_left = 10'd1023;
    else if (fast_dst_region_beats_left[9:0] > {1'b0, fast_selected_limit_q})
      fast_prefetch_dst_region_beats_left =
        fast_dst_region_beats_left[9:0] - {1'b0, fast_selected_limit_q};
    else
      fast_prefetch_dst_region_beats_left = 10'd0;
    fast_prefetch_page_beats_left = fast_prefetch_page_beats_left_wire;
    fast_prefetch_limit = fast_burst_limit_q < fast_prefetch_min_boundaries
      ? fast_burst_limit_q : fast_prefetch_min_boundaries;

    /* Permit a second look-ahead only when two full bursts still fit in
     * every compiler-provided boundary.  The stream mover can then keep
     * three AXI bursts in flight without crossing a row, region, or page. */
    fast_prefetch_repeat_ok =
      (fast_prefetch_limit_q == fast_burst_limit_q) &&
      (fast_prefetch_row_beats_q >= fast_prefetch_two_beats) &&
      (fast_prefetch_src_region_beats_left_q >= fast_prefetch_two_beats) &&
      (fast_prefetch_dst_region_beats_left_q >= fast_prefetch_two_beats) &&
      ((src_space != 1 || dst_space != 0) ||
       (fast_prefetch_page_beats_left_q >=
        fast_prefetch_two_beats));
    /* A third look-ahead is only admitted when three complete bursts still
     * fit in every boundary checked above.  This keeps the stream mover
     * position-independent and avoids crossing a row/region/4 KiB page while
     * the cursor is intentionally held until the whole stream drains. */
    fast_prefetch_triple_ok =
      fast_prefetch_repeat_ok &&
      (fast_prefetch_row_beats_q >= fast_prefetch_three_beats) &&
      (fast_prefetch_src_region_beats_left_q >= fast_prefetch_three_beats) &&
      (fast_prefetch_dst_region_beats_left_q >= fast_prefetch_three_beats) &&
      ((src_space != 1 || dst_space != 0) ||
       (fast_prefetch_page_beats_left_q >=
        fast_prefetch_three_beats));

    shape_mul_sum = shape_mul_accum_q +
      (shape_mul_multiplier_q[0] ? shape_mul_multiplicand_q : 96'd0);
    gather_mul_sum = gather_mul_accum_q +
      (gather_mul_multiplier_q[0] ? gather_mul_multiplicand_q : 49'd0);
    gather_index_addr_wide =
      index_base[20:0] + {10'd0, gather_block_index_q, 2'd0};
  end

  always_comb begin
    advance_action_o = ADVANCE_AGAIN;
    case (opcode_i)
      NPU_DMA_GATHER_ND,
      NPU_DMA_SCATTER_ND: begin
        if (inner_index_q + 32'd1 < shape_0)
          advance_action_o = ADVANCE_PREP;
        else if ({7'd0, gather_block_index_q} + 16'd1 < segment_count)
          advance_action_o = ADVANCE_GATHER;
        else
          advance_action_o = ADVANCE_DONE;
      end
      NPU_DMA_PACK,
      NPU_DMA_SPLIT: begin
        if (segment_byte_q + 16'd1 < segment_bytes)
          advance_action_o = ADVANCE_PREP;
        else if (segment_index_q + 16'd1 < segment_count)
          advance_action_o = ADVANCE_PREP;
        else
          advance_action_o = ADVANCE_DONE;
      end
      NPU_DMA_TRANSPOSE_2D: begin
        if (transpose_col_q + 32'd1 < shape_1)
          advance_action_o = ADVANCE_PREP;
        else if (transpose_row_q + 32'd1 < shape_0)
          advance_action_o = ADVANCE_PREP;
        else
          advance_action_o = ADVANCE_DONE;
      end
      default: begin
        if (advance_dim_q == 3'd7) begin
          if (inner_index_q + 32'd1 < shape_for_inner_dim)
            advance_action_o = ADVANCE_PREP;
          else if (rank == 8'd1)
            advance_action_o = ADVANCE_DONE;
          else
            advance_action_o = ADVANCE_AGAIN;
        end else if (index_q[advance_dim_q[1:0]] + 32'd1 <
                     shape_for_advance_dim) begin
          advance_action_o = ADVANCE_PREP;
        end else if (advance_dim_q == 3'd0) begin
          advance_action_o = ADVANCE_DONE;
        end else begin
          advance_action_o = ADVANCE_AGAIN;
        end
      end
    endcase
  end

  assign src_space_o = src_space;
  assign dst_space_o = dst_space;
  assign current_src_addr_o =
    transpose_tile_mode &&
    (state_i == ST_READ_REQ || state_i == ST_READ_RSP)
      ? transpose_tile_src_cursor_q : current_src_addr_q;
  assign current_dst_addr_o =
    transpose_tile_mode &&
    (state_i == ST_WRITE_REQ || state_i == ST_WRITE_RSP)
      ? transpose_tile_dst_cursor_q : current_dst_addr_q;
  assign source_in_range_o =
    src_region_bytes != 0 &&
    source_addr_fits_space &&
    current_src_addr_q >= {1'b0, src_base[47:0]} &&
    beat_within_end(current_src_addr_q, src_region_end,
                    dtype_storage_bytes(transfer_src_dtype));
  assign destination_in_range_o =
    dst_region_bytes != 0 &&
    destination_addr_fits_space &&
    current_dst_addr_q >= {1'b0, dst_base[47:0]} &&
    beat_within_end(current_dst_addr_q, dst_region_end,
                    dtype_storage_bytes(transfer_dst_dtype));
  assign source_alignment_ok_o =
    !((transfer_src_dtype == NPU_DTYPE_INT32 &&
       current_src_addr_q[2:0] > 3'd4) ||
      (transfer_src_dtype == NPU_DTYPE_INT16 &&
       current_src_addr_q[2:0] > 3'd6));
  assign destination_alignment_ok_o =
    !((transfer_dst_dtype == NPU_DTYPE_INT32 &&
       current_dst_addr_q[2:0] > 3'd4) ||
      (transfer_dst_dtype == NPU_DTYPE_INT16 &&
       current_dst_addr_q[2:0] > 3'd6));
  assign region_valid_o =
    dst_region_bytes != 0 &&
    (opcode_i == NPU_DMA_FILL || src_region_bytes != 0);
  assign regions_overlap_o =
    opcode_i != NPU_DMA_FILL &&
    src_space == dst_space &&
    {1'b0, src_base[47:0]} < dst_region_end &&
    {1'b0, dst_base[47:0]} < src_region_end;
  assign fast_candidate_o =
    (((opcode_i == NPU_DMA_COPY_1D || opcode_i == NPU_DMA_COPY_ND ||
       opcode_i == NPU_DMA_GATHER_ND ||
       opcode_i == NPU_DMA_SCATTER_ND) && !byte_mode) ||
     fast_aligned_byte_segment) &&
    convert_mode == 8'd0 &&
    transfer_src_dtype == transfer_dst_dtype &&
    current_src_addr_q[2:0] == 3'd0 &&
    current_dst_addr_q[2:0] == 3'd0 &&
    fast_remaining_elements >= {24'd0, fast_elements};
  assign transpose_tile_mode_o = transpose_tile_mode;
  assign transpose_tile_read_last_o =
    transpose_tile_read_index_q == 2'd3;
  assign transpose_tile_write_last_o =
    transpose_tile_write_index_q == 2'd3;
  assign transpose_tile_more_o =
    transpose_col_q + 32'd4 < shape_1 ||
    transpose_row_q + 32'd4 < shape_0;
  assign source_cache_hit_o = byte_mode &&
    source_cache_valid_q &&
    source_cache_addr_q == current_src_addr_q[48:3];
  assign fast_beat_o = fast_beat_q;
  assign fast_beats_remaining_o = fast_beats_remaining_q;
  assign fast_row_has_more_o =
    byte_mode
      ? ({16'd0, segment_byte_q} + 32'd8 < {16'd0, segment_bytes})
      : (inner_index_q + {24'd0, fast_elements} < shape_for_inner_dim);
  assign fast_burst_row_has_more_o =
    fast_burst_row_has_more_q;
  assign fast_prefetch_beats_o =
    (fast_beat_q && src_space == 1 && dst_space == 0 &&
     fast_burst_row_has_more_q) ? fast_prefetch_limit_q : 9'd0;
  assign fast_prefetch_repeat_o =
    (fast_beat_q && src_space == 1 && dst_space == 0 &&
     fast_burst_row_has_more_q) ? fast_prefetch_repeat_q : 1'b0;
  assign fast_prefetch_triple_o =
    (fast_beat_q && src_space == 1 && dst_space == 0 &&
     fast_burst_row_has_more_q) ? fast_prefetch_triple_q : 1'b0;
  assign fast_after_prefetch_row_has_more_o =
    fast_after_prefetch_row_has_more_q;
  assign fast_after_two_prefetch_row_has_more_o =
    fast_after_two_prefetch_row_has_more_q;
  assign fast_after_three_prefetch_row_has_more_o =
    fast_after_three_prefetch_row_has_more_q;
  assign shape_last_bit_o = shape_mul_bit_q == 6'd31;
  assign shape_more_dims_o = {5'd0, shape_dim_q} + 8'd1 < rank;
  assign shape_zero_o = shape_zero_q || shape_for_shape_dim == 0;
  assign shape_overflow_o =
    shape_overflow_q || shape_mul_sum[95:64] != 0 ||
    shape_mul_sum[63:0] == 64'hffff_ffff_ffff_ffff;
  assign progress_o = progress_q;
  assign gather_index_addr_o = gather_index_addr_wide;
  assign gather_index_in_range_o =
    index_base[63:21] == 0 && gather_index_addr_wide <= 21'h17_fffc;
  assign gather_mul_last_o = gather_mul_bit_q == 4'd12;

  always_comb begin
    if (fast_beat_q) begin
      write_data_o = rmw_beat_q;
      write_strb_o = 8'hff;
    end else if (transpose_tile_mode) begin
      write_strb_o = 8'hff;
      write_data_o = {
        transpose_tile_data_q[8'd192 + transpose_tile_write_bit_index +: 16],
        transpose_tile_data_q[8'd128 + transpose_tile_write_bit_index +: 16],
        transpose_tile_data_q[8'd64 + transpose_tile_write_bit_index +: 16],
        transpose_tile_data_q[transpose_tile_write_bit_index +: 16]
      };
    end else begin
      write_data_o = store_element_data(
        64'd0, result_q, current_dst_addr_q[2:0], transfer_dst_dtype
      );
      write_strb_o =
        store_element_strb(current_dst_addr_q[2:0], transfer_dst_dtype);
    end
  end

  // All storage in this datapath is initialized by task acceptance or by the
  // cursor and shape setup states.  The controller owns asynchronous reset
  // and suppresses these update strobes while reset is asserted.
  always_ff @(posedge clk_i) begin
    logic signed [31:0] converted_value;
    integer dimension;
    if (task_accept_i) begin
        progress_q <= 64'd0;
        fast_beat_q <= 1'b0;
        fast_beats_remaining_q <= 9'd0;
        fast_prefetch_limit_q <= 9'd0;
        fast_burst_row_has_more_q <= 1'b0;
        fast_prefetch_repeat_q <= 1'b0;
        fast_prefetch_triple_q <= 1'b0;
        fast_after_prefetch_row_has_more_q <= 1'b0;
        fast_after_two_prefetch_row_has_more_q <= 1'b0;
        fast_after_three_prefetch_row_has_more_q <= 1'b0;
        same_space_q <= 1'b0;
        source_cache_q <= 64'd0;
        source_cache_addr_q <= 46'd0;
        source_cache_valid_q <= 1'b0;
        transpose_tile_read_index_q <= 2'd0;
        transpose_tile_write_index_q <= 2'd0;
    end else case (state_i)
        ST_CHECK: begin
          same_space_q <= (src_space == dst_space);
          if (shape_start_i) begin
            shape_product_q <= 96'd1;
            shape_dim_q <= 3'd0;
            shape_zero_q <= 1'b0;
            shape_overflow_q <= 1'b0;
          end
        end

        ST_SHAPE_LOAD: begin
          shape_mul_accum_q <= 96'd0;
          shape_mul_multiplicand_q <= shape_product_q;
          shape_mul_multiplier_q <= shape_for_shape_dim;
          shape_mul_bit_q <= 6'd0;
          if (shape_for_shape_dim == 0)
            shape_zero_q <= 1'b1;
        end

        ST_SHAPE_MUL: begin
          if (shape_mul_bit_q == 6'd31) begin
            shape_product_q <= shape_mul_sum;
            if (shape_mul_sum[95:64] != 0)
              shape_overflow_q <= 1'b1;
            if ({5'd0, shape_dim_q} + 8'd1 < rank)
              shape_dim_q <= shape_dim_q + 3'd1;
          end else begin
            shape_mul_accum_q <= shape_mul_sum;
            shape_mul_multiplicand_q <= shape_mul_multiplicand_q << 1;
            shape_mul_multiplier_q <= shape_mul_multiplier_q >> 1;
            shape_mul_bit_q <= shape_mul_bit_q + 6'd1;
          end
        end

        ST_CURSOR_INIT: begin
          for (dimension = 0; dimension < 4; dimension = dimension + 1) begin
            index_q[dimension] <= 32'd0;
            src_dim_offset_q[dimension] <= 49'd0;
            dst_dim_offset_q[dimension] <= 49'd0;
          end
          src_inner_base_q <= {1'b0, src_base[47:0]};
          dst_inner_base_q <= {1'b0, dst_base[47:0]};
          current_src_addr_q <= {1'b0, src_base[47:0]};
          current_dst_addr_q <= {1'b0, dst_base[47:0]};
          inner_index_q <= 32'd0;
          advance_dim_q <= 3'd7;
          segment_index_q <= 16'd0;
          segment_byte_q <= 16'd0;
          src_segment_base_q <= {1'b0, src_base[47:0]};
          dst_segment_base_q <= {1'b0, dst_base[47:0]};
          transpose_row_q <= 32'd0;
          transpose_col_q <= 32'd0;
          transpose_src_row_base_q <= {1'b0, src_base[47:0]};
          transpose_dst_inner_base_q <= {1'b0, dst_base[47:0]};
          transpose_dst_col_base_q <= {1'b0, dst_base[47:0]};
          transpose_dst_row_offset_q <= 49'd0;
          transpose_tile_src_cursor_q <= {1'b0, src_base[47:0]};
          transpose_tile_dst_cursor_q <= {1'b0, dst_base[47:0]};
          transpose_tile_read_index_q <= 2'd0;
          transpose_tile_write_index_q <= 2'd0;
          gather_block_index_q <= 9'd0;
          indexed_linear_base_q <= scatter_mode
            ? {1'b0, src_base[47:0]}
            : {1'b0, dst_base[47:0]};
        end

        ST_GATHER_INDEX_RSP: begin
          if (gather_index_capture_i) begin
            gather_mul_accum_q <= 49'd0;
            gather_mul_multiplicand_q <=
              gather_index_addr_wide[2]
                ? {17'd0, gather_index_data_i[63:32]}
                : {17'd0, gather_index_data_i[31:0]};
            gather_mul_multiplier_q <= segment_bytes[12:0];
            gather_mul_bit_q <= 4'd0;
          end
        end

        ST_GATHER_MUL: begin
          if (gather_mul_step_i) begin
            if (gather_mul_bit_q == 4'd12) begin
              current_src_addr_q <= scatter_mode
                ? indexed_linear_base_q
                : {1'b0, src_base[47:0]} + gather_mul_sum;
              current_dst_addr_q <= scatter_mode
                ? {1'b0, dst_base[47:0]} + gather_mul_sum
                : indexed_linear_base_q;
              inner_index_q <= 32'd0;
              advance_dim_q <= 3'd7;
            end else begin
              gather_mul_accum_q <= gather_mul_sum;
              gather_mul_multiplicand_q <=
                gather_mul_multiplicand_q << 1;
              gather_mul_multiplier_q <= gather_mul_multiplier_q >> 1;
              gather_mul_bit_q <= gather_mul_bit_q + 4'd1;
            end
          end
        end

        ST_PREP: begin
          rmw_beat_q <= 64'd0;
          fast_beat_q <= 1'b0;
          if (source_cache_capture_i)
            source_value_q <= 32'(load_element(
              source_cache_q, current_src_addr_q[2:0], transfer_src_dtype
            ));
          if (prep_fill_i)
            result_q <= fill_integer;
        end

        ST_FAST_LIMITS: begin
          fast_row_limit_q <= fast_row_limit;
          fast_src_region_limit_q <= fast_src_region_limit;
          fast_dst_region_limit_q <= fast_dst_region_limit;
          fast_page_limit_q <= fast_page_limit;
          fast_burst_limit_q <= fast_requested_beats;
        end

        ST_FAST_SELECT: begin
          fast_selected_limit_q <= fast_selected_limit;
          fast_burst_row_has_more_q <=
            fast_inner_index_in_row &&
            (fast_row_beats > {23'd0, fast_selected_limit} ||
             (fast_row_beats == {23'd0, fast_selected_limit} &&
              fast_row_partial));
          fast_beat_q <= fast_selected_limit != 0;
          if (fast_selected_limit != 0)
            fast_beats_remaining_q <= fast_selected_limit;
        end

        ST_FAST_PREFETCH_LIMITS: begin
          fast_prefetch_row_beats_q <= fast_prefetch_row_beats;
          fast_prefetch_src_region_beats_left_q <= fast_prefetch_src_region_beats_left;
          fast_prefetch_dst_region_beats_left_q <= fast_prefetch_dst_region_beats_left;
          fast_prefetch_page_beats_left_q <= fast_prefetch_page_beats_left;
        end

        ST_FAST_PREFETCH_SELECT:
          fast_prefetch_limit_q <= fast_prefetch_limit;

        ST_FAST_PREFETCH_FLAGS: begin
          fast_prefetch_repeat_q <= fast_prefetch_repeat_ok;
          fast_prefetch_triple_q <= fast_prefetch_triple_ok;
          fast_after_prefetch_row_has_more_q <=
            fast_inner_index_in_row &&
            (fast_prefetch_row_beats_q > fast_prefetch_limit_beats ||
             (fast_prefetch_row_beats_q == fast_prefetch_limit_beats &&
              fast_row_partial));
          fast_after_two_prefetch_row_has_more_q <=
            fast_inner_index_in_row &&
            (fast_prefetch_row_beats_q > fast_prefetch_two_beats ||
             (fast_prefetch_row_beats_q == fast_prefetch_two_beats &&
              fast_row_partial));
          fast_after_three_prefetch_row_has_more_q <=
            fast_inner_index_in_row &&
            (fast_prefetch_row_beats_q > fast_prefetch_three_limit ||
             (fast_prefetch_row_beats_q == fast_prefetch_three_limit &&
              fast_row_partial));
        end

        ST_READ_RSP: begin
          if (burst_error_beat_i) begin
            fast_beats_remaining_q <= fast_beats_remaining_q - 1'b1;
          end else if (read_capture_i) begin
            if (transpose_tile_mode) begin
              transpose_tile_data_q[
                {transpose_tile_read_index_q, 6'b000000} +: 64
              ] <= read_data_i;
              transpose_tile_src_cursor_q <=
                transpose_tile_src_cursor_q + {17'd0, src_stride_0};
              if (transpose_tile_read_index_q == 2'd3)
                transpose_tile_read_index_q <= 2'd0;
              else
                transpose_tile_read_index_q <=
                  transpose_tile_read_index_q + 2'd1;
            end else if (byte_mode) begin
              source_cache_q <= read_data_i;
              source_cache_addr_q <= current_src_addr_q[48:3];
              source_cache_valid_q <= 1'b1;
            end
            if (fast_beat_q && same_space_q) begin
              rmw_beat_q <= read_data_i;
            end else if (!fast_beat_q) begin
              source_value_q <= 32'(load_element(
                read_data_i, current_src_addr_q[2:0], transfer_src_dtype
              ));
            end
          end
        end

        ST_CONVERT: begin
          if (convert_i) begin
            converted_value = source_value_q;
            if (convert_mode == 8'd2)
              converted_value = clipped_source_value;
            result_q <= converted_value;
            rmw_beat_q <= 64'd0;
          end
        end

        ST_RMW_RSP: begin
          if (rmw_capture_i)
            rmw_beat_q <= rmw_data_i;
        end

        ST_WRITE_RSP: begin
          if (burst_error_beat_i) begin
            fast_beats_remaining_q <= fast_beats_remaining_q - 1'b1;
          end else if (write_success_i) begin
            if (transpose_tile_mode) begin
              progress_q <= progress_q + 64'd8;
              if (transpose_tile_write_index_q != 2'd3) begin
                transpose_tile_write_index_q <=
                  transpose_tile_write_index_q + 2'd1;
                transpose_tile_dst_cursor_q <=
                  transpose_tile_dst_cursor_q + {17'd0, dst_stride_0};
              end else begin
                transpose_tile_write_index_q <= 2'd0;
                if (transpose_col_q + 32'd4 < shape_1) begin
                  transpose_col_q <= transpose_col_q + 32'd4;
                  transpose_dst_col_base_q <= transpose_dst_col_base_q +
                    {15'd0, dst_stride_0, 2'b00};
                  transpose_tile_src_cursor_q <= transpose_src_row_base_q +
                    {16'd0, transpose_col_q, 1'b0} + 49'd8;
                  transpose_tile_dst_cursor_q <= transpose_dst_col_base_q +
                    {15'd0, dst_stride_0, 2'b00} +
                    transpose_dst_row_offset_q;
                  current_src_addr_q <= transpose_src_row_base_q +
                    {16'd0, transpose_col_q, 1'b0} + 49'd8;
                  current_dst_addr_q <= transpose_dst_col_base_q +
                    {15'd0, dst_stride_0, 2'b00} +
                    transpose_dst_row_offset_q;
                end else if (transpose_row_q + 32'd4 < shape_0) begin
                  transpose_row_q <= transpose_row_q + 32'd4;
                  transpose_col_q <= 32'd0;
                  transpose_src_row_base_q <= transpose_src_row_base_q +
                    {15'd0, src_stride_0, 2'b00};
                  transpose_dst_row_offset_q <=
                    transpose_dst_row_offset_q + 49'd8;
                  transpose_dst_col_base_q <= {1'b0, dst_base[47:0]};
                  transpose_tile_src_cursor_q <= transpose_src_row_base_q +
                    {15'd0, src_stride_0, 2'b00};
                  transpose_tile_dst_cursor_q <= {1'b0, dst_base[47:0]} +
                    transpose_dst_row_offset_q + 49'd8;
                  current_src_addr_q <= transpose_src_row_base_q +
                    {15'd0, src_stride_0, 2'b00};
                  current_dst_addr_q <= {1'b0, dst_base[47:0]} +
                    transpose_dst_row_offset_q + 49'd8;
                end
              end
            end else if (fast_beat_q) begin
              progress_q <= progress_q + 64'd8;
              if (byte_mode) begin
                segment_byte_q <= segment_byte_q + 16'd8;
                current_src_addr_q <= current_src_addr_q + 49'd8;
                current_dst_addr_q <= current_dst_addr_q + 49'd8;
              end else if (fast_beats_remaining_q > 9'd1) begin
                fast_beats_remaining_q <= fast_beats_remaining_q - 1'b1;
                inner_index_q <= inner_index_q + {24'd0, fast_elements};
                current_src_addr_q <= current_src_addr_q + 49'd8;
                current_dst_addr_q <= current_dst_addr_q + 49'd8;
              end else if (fast_row_has_more_o) begin
                fast_beats_remaining_q <= 9'd0;
                inner_index_q <= inner_index_q + {24'd0, fast_elements};
                current_src_addr_q <= current_src_addr_q + 49'd8;
                current_dst_addr_q <= current_dst_addr_q + 49'd8;
              end else begin
                fast_beats_remaining_q <= 9'd0;
                inner_index_q <=
                  inner_index_q + {24'd0, fast_elements} - 1'b1;
                current_src_addr_q <= current_src_addr_q + 49'd8 -
                  {46'd0, dtype_storage_bytes(transfer_src_dtype)};
                current_dst_addr_q <= current_dst_addr_q + 49'd8 -
                  {46'd0, dtype_storage_bytes(transfer_dst_dtype)};
                advance_dim_q <= 3'd7;
              end
            end else begin
              progress_q <= progress_q +
                {61'd0, dtype_bytes(transfer_dst_dtype)};
              advance_dim_q <= 3'd7;
            end
          end
        end

        ST_BURST_DRAIN: begin
          if (burst_drain_i) begin
            if (fast_beats_remaining_q == 9'd1)
              fast_beats_remaining_q <= 9'd0;
            else
              fast_beats_remaining_q <= fast_beats_remaining_q - 1'b1;
          end
        end

        ST_STREAM_WAIT: begin
          if (stream_complete_i) begin
            progress_q <= progress_q + {51'd0, stream_completed_beats_i, 3'd0};
            inner_index_q <= inner_index_q + stream_completed_elements;
            current_src_addr_q <= current_src_addr_q +
              {35'd0, stream_completed_beats_i, 3'd0};
            current_dst_addr_q <= current_dst_addr_q +
              {35'd0, stream_completed_beats_i, 3'd0};
            fast_beats_remaining_q <= 9'd0;
          end
        end

        ST_ADVANCE: begin
          if (advance_i) begin
            case (opcode_i)
              NPU_DMA_GATHER_ND,
              NPU_DMA_SCATTER_ND: begin
                if ({7'd0, gather_block_index_q} + 16'd1 <
                    segment_count) begin
                  gather_block_index_q <= gather_block_index_q + 9'd1;
                  indexed_linear_base_q <=
                    indexed_linear_base_q + {33'd0, segment_bytes};
                end
              end
              NPU_DMA_PACK,
              NPU_DMA_SPLIT: begin
                if (segment_byte_q + 16'd1 < segment_bytes) begin
                  segment_byte_q <= segment_byte_q + 16'd1;
                  current_src_addr_q <= current_src_addr_q + 49'd1;
                  current_dst_addr_q <= current_dst_addr_q + 49'd1;
                end else if (segment_index_q + 16'd1 < segment_count) begin
                  segment_index_q <= segment_index_q + 16'd1;
                  segment_byte_q <= 16'd0;
                  if (opcode_i == NPU_DMA_PACK) begin
                    src_segment_base_q <=
                      src_segment_base_q + {17'd0, segment_stride};
                    dst_segment_base_q <=
                      dst_segment_base_q + {33'd0, segment_bytes};
                    current_src_addr_q <=
                      src_segment_base_q + {17'd0, segment_stride};
                    current_dst_addr_q <=
                      dst_segment_base_q + {33'd0, segment_bytes};
                  end else begin
                    src_segment_base_q <=
                      src_segment_base_q + {33'd0, segment_bytes};
                    dst_segment_base_q <=
                      dst_segment_base_q + {17'd0, segment_stride};
                    current_src_addr_q <=
                      src_segment_base_q + {33'd0, segment_bytes};
                    current_dst_addr_q <=
                      dst_segment_base_q + {17'd0, segment_stride};
                  end
                end
              end

              NPU_DMA_TRANSPOSE_2D: begin
                if (transpose_col_q + 32'd1 < shape_1) begin
                  transpose_col_q <= transpose_col_q + 32'd1;
                  current_src_addr_q <= current_src_addr_q +
                    {46'd0, dtype_bytes(src_dtype)};
                  current_dst_addr_q <= current_dst_addr_q +
                    {17'd0, dst_stride_0};
                end else if (transpose_row_q + 32'd1 < shape_0) begin
                  transpose_row_q <= transpose_row_q + 32'd1;
                  transpose_col_q <= 32'd0;
                  transpose_src_row_base_q <=
                    transpose_src_row_base_q + {17'd0, src_stride_0};
                  current_src_addr_q <=
                    transpose_src_row_base_q + {17'd0, src_stride_0};
                  transpose_dst_inner_base_q <= transpose_dst_inner_base_q +
                    {46'd0, dtype_bytes(dst_dtype)};
                  current_dst_addr_q <= transpose_dst_inner_base_q +
                    {46'd0, dtype_bytes(dst_dtype)};
                end
              end

              default: begin
                if (advance_dim_q == 3'd7) begin
                  if (inner_index_q + 32'd1 < shape_for_inner_dim) begin
                    inner_index_q <= inner_index_q + 32'd1;
                    current_src_addr_q <= current_src_addr_q +
                      {46'd0, dtype_bytes(src_dtype)};
                    current_dst_addr_q <= current_dst_addr_q +
                      {46'd0, dtype_bytes(dst_dtype)};
                  end else begin
                    inner_index_q <= 32'd0;
                    if (rank != 8'd1)
                      advance_dim_q <= rank[2:0] - 3'd2;
                  end
                end else if (index_q[advance_dim_q[1:0]] + 32'd1 <
                             shape_for_advance_dim) begin
                  index_q[advance_dim_q[1:0]] <=
                    index_q[advance_dim_q[1:0]] + 32'd1;
                  src_dim_offset_q[advance_dim_q[1:0]] <=
                    src_dim_offset_q[advance_dim_q[1:0]] +
                    {17'd0, src_stride_for_advance_dim};
                  dst_dim_offset_q[advance_dim_q[1:0]] <=
                    dst_dim_offset_q[advance_dim_q[1:0]] +
                    {17'd0, dst_stride_for_advance_dim};
                  src_inner_base_q <= src_inner_base_q +
                    {17'd0, src_stride_for_advance_dim};
                  dst_inner_base_q <= dst_inner_base_q +
                    {17'd0, dst_stride_for_advance_dim};
                  current_src_addr_q <= src_inner_base_q +
                    {17'd0, src_stride_for_advance_dim};
                  current_dst_addr_q <= dst_inner_base_q +
                    {17'd0, dst_stride_for_advance_dim};
                  advance_dim_q <= 3'd7;
                end else begin
                  index_q[advance_dim_q[1:0]] <= 32'd0;
                  src_inner_base_q <= src_inner_base_q -
                    src_dim_offset_q[advance_dim_q[1:0]];
                  dst_inner_base_q <= dst_inner_base_q -
                    dst_dim_offset_q[advance_dim_q[1:0]];
                  src_dim_offset_q[advance_dim_q[1:0]] <= 49'd0;
                  dst_dim_offset_q[advance_dim_q[1:0]] <= 49'd0;
                  if (advance_dim_q != 3'd0)
                    advance_dim_q <= advance_dim_q - 3'd1;
                end
              end
            endcase
          end
        end

        default: begin
        end
      endcase
  end

endmodule
