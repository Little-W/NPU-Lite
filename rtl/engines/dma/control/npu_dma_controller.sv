module npu_dma_controller #(parameter bit ENABLE_L1_CONVERT_PIPELINE=1'b1) (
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
  output logic          l1_copy_mode_o,
  output logic [63:0]   l1_copy_progress_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i,

  output logic          l1_copy_write_req_valid_o,
  input  logic          l1_copy_write_req_ready_i,
  output logic [20:0]   l1_copy_write_req_addr_o,
  output logic [63:0]   l1_copy_write_req_data_o,
  output logic [7:0]    l1_copy_write_req_strb_o,
  input  logic          l1_copy_write_rsp_valid_i,
  output logic          l1_copy_write_rsp_ready_o,
  input  logic [2:0]    l1_copy_write_rsp_status_i,

  output logic          mif_req_valid_o,
  input  logic          mif_req_ready_i,
  output logic          mif_req_write_o,
  output logic [47:0]   mif_req_addr_o,
  output logic [63:0]   mif_req_wdata_o,
  output logic [7:0]    mif_req_wstrb_o,
  output logic [7:0]    mif_req_burst_len_o,
  input  logic          mif_rsp_valid_i,
  output logic          mif_rsp_ready_o,
  input  logic [63:0]   mif_rsp_rdata_i,
  input  logic [2:0]    mif_rsp_status_i,

  output logic [4:0]    dp_state_o,
  output logic [2047:0] dp_desc_o,
  output logic [7:0]    dp_opcode_o,
  output logic          dp_task_accept_o,
  output logic          dp_shape_start_o,
  output logic          dp_prep_fill_o,
  output logic          dp_read_capture_o,
  output logic [63:0]   dp_read_data_o,
  output logic          dp_source_cache_capture_o,
  output logic          dp_convert_o,
  output logic          dp_rmw_capture_o,
  output logic [63:0]   dp_rmw_data_o,
  output logic          dp_write_success_o,
  output logic          dp_burst_error_beat_o,
  output logic          dp_burst_drain_o,
  output logic          dp_stream_complete_o,
  output logic          dp_advance_o,
  output logic          dp_gather_index_capture_o,
  output logic [63:0]   dp_gather_index_data_o,
  output logic          dp_gather_mul_step_o,

  output logic          stream_start_o,
  output logic          stream_prefetch_valid_o,
  output logic [47:0]   stream_prefetch_addr_o,
  output logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
                       stream_prefetch_beats_o,
  input  logic          stream_done_i,
  input  logic [2:0]    stream_prefetch_issued_i,
  input  logic          stream_error_i,
  input  logic [2:0]    stream_error_status_i,
  input  logic [47:0]   stream_error_addr_i,

  input  logic [7:0]    dp_src_space_i,
  input  logic [7:0]    dp_dst_space_i,
  input  logic [48:0]   dp_current_src_addr_i,
  input  logic [48:0]   dp_current_dst_addr_i,
  input  logic          dp_source_in_range_i,
  input  logic          dp_source_cache_hit_i,
  input  logic          dp_destination_in_range_i,
  input  logic          dp_source_alignment_ok_i,
  input  logic          dp_destination_alignment_ok_i,
  input  logic          dp_region_valid_i,
  input  logic          dp_regions_overlap_i,
  input  logic          dp_fast_candidate_i,
  input  logic          dp_fast_beat_i,
  input  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
                         dp_fast_beats_remaining_i,
  input  logic          dp_fast_row_has_more_i,
  input  logic          dp_fast_burst_row_has_more_i,
  input  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
                       dp_fast_prefetch_beats_i,
  input  logic          dp_fast_prefetch_repeat_i,
  input  logic          dp_fast_prefetch_triple_i,
  input  logic          dp_fast_after_prefetch_row_has_more_i,
  input  logic          dp_fast_after_two_prefetch_row_has_more_i,
  input  logic          dp_fast_after_three_prefetch_row_has_more_i,
  input  logic          dp_transpose_tile_mode_i,
  input  logic          dp_transpose_tile_read_last_i,
  input  logic          dp_transpose_tile_write_last_i,
  input  logic          dp_transpose_tile_more_i,
  input  logic          dp_shape_last_bit_i,
  input  logic          dp_shape_more_dims_i,
  input  logic          dp_shape_zero_i,
  input  logic          dp_shape_overflow_i,
  input  logic [63:0]   dp_write_data_i,
  input  logic [7:0]    dp_write_strb_i,
  input  logic [1:0]    dp_advance_action_i,
  input  logic [20:0]   dp_gather_index_addr_i,
  input  logic          dp_gather_index_in_range_i,
  input  logic          dp_gather_mul_last_i
);

  import npu_engine_pkg::*;

  typedef enum logic [4:0] {
    ST_IDLE,
    ST_CHECK,
    ST_SHAPE_LOAD,
    ST_SHAPE_MUL,
    ST_REGION_CHECK,
    ST_CURSOR_INIT,
    ST_PREP,
    ST_FAST_LIMITS,
    ST_FAST_SELECT,
    ST_READ_REQ,
    ST_READ_RSP,
    ST_CONVERT,
    ST_RMW_REQ,
    ST_RMW_RSP,
    ST_WRITE_REQ,
    ST_WRITE_RSP,
    ST_BURST_DRAIN,
    ST_ADVANCE,
    ST_DONE,
    ST_STREAM_WAIT,
    ST_GATHER_INDEX_REQ,
    ST_GATHER_INDEX_RSP,
    ST_GATHER_MUL,
    ST_L1_COPY_RUN = 5'd23,
    ST_FAST_PREFETCH_LIMITS = 5'd24,
    ST_FAST_PREFETCH_SELECT = 5'd25,
    ST_FAST_PREFETCH_FLAGS = 5'd26,
    ST_L1_CONVERT_RUN = 5'd27
  } state_t;

  localparam logic [1:0] ADVANCE_PREP  = 2'd0;
  localparam logic [1:0] ADVANCE_DONE  = 2'd2;
  localparam logic [1:0] ADVANCE_GATHER = 2'd3;

  state_t state_q;
  logic [2047:0] desc_q;
  logic [7:0] opcode_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic l1_copy_mode_q;
  logic l1_copy_pipeline_eligible_q;
  logic l1_convert_eligible_q,l1_convert_selected_q;
  wire l1_convert_candidate,l1_convert_eligible,l1_convert_done,l1_convert_read_ready,l1_convert_write_ready;
  wire [7:0] l1_convert_status;
  wire [47:0] l1_convert_fault;
  wire [63:0] l1_convert_progress;
  npu_dma_l1_read_req_t l1_convert_read_req;
  npu_dma_l1_write_req_t l1_convert_write_req;
  npu_dma_l1_copy_cmd_t l1_copy_cmd;
  npu_dma_l1_read_req_t l1_copy_read_req;
  npu_dma_l1_read_rsp_t l1_copy_read_rsp;
  npu_dma_l1_write_req_t l1_copy_write_req;
  npu_dma_l1_write_rsp_t l1_copy_write_rsp;
  logic l1_copy_pipeline_done;
  logic [7:0] l1_copy_status;
  logic [47:0] l1_copy_fault_addr;
  logic [63:0] l1_copy_progress;
  logic l1_copy_read_rsp_ready;
  logic l1_copy_write_rsp_ready;

  // 通用L1转置与复制共用父调度状态及独立写端口；选择在开始拍锁存。
  logic transpose_eligible_q,transpose_selected_q;
  wire transpose_eligible,transpose_done,transpose_read_ready,transpose_write_ready;
  wire [7:0] transpose_status;
  wire [47:0] transpose_fault;
  wire [63:0] transpose_progress;
  npu_dma_l1_transpose_cmd_t transpose_cmd;
  npu_dma_l1_read_req_t transpose_read_req,linear_read_req;
  npu_dma_l1_write_req_t transpose_write_req,linear_write_req;
  wire linear_done,linear_read_ready,linear_write_ready;
  wire [7:0] linear_status;
  wire [47:0] linear_fault;
  wire [63:0] linear_progress;
  assign l1_copy_read_req=transpose_selected_q ? transpose_read_req : linear_read_req;
  assign l1_copy_write_req=transpose_selected_q ? transpose_write_req : linear_write_req;
  assign l1_copy_pipeline_done=transpose_selected_q ? transpose_done : linear_done;
  assign l1_copy_status=transpose_selected_q ? transpose_status : linear_status;
  assign l1_copy_fault_addr=transpose_selected_q ? transpose_fault : linear_fault;
  assign l1_copy_progress=transpose_selected_q ? transpose_progress : linear_progress;
  assign l1_copy_read_rsp_ready=transpose_selected_q ? transpose_read_ready : linear_read_ready;
  assign l1_copy_write_rsp_ready=transpose_selected_q ? transpose_write_ready : linear_write_ready;
  npu_dma_l1_transpose_admission u_transpose_admission(
    .clk_i,.reset_n,.capture_i(state_q==ST_CHECK),.opcode_i(opcode_q),.descriptor_i(desc_q),
    .eligible_o(transpose_eligible),.command_o(transpose_cmd));
  npu_dma_l1_transpose_pipeline u_transpose_pipeline(
    .clk_i,.reset_n,.start_i(state_q==ST_FAST_SELECT && transpose_eligible_q),.cmd_i(transpose_cmd),
    .done_o(transpose_done),.status_o(transpose_status),.fault_addr_o(transpose_fault),
    .progress_o(transpose_progress),.read_req_o(transpose_read_req),
    .read_req_ready_i(l1_req_ready_i && transpose_selected_q),
    .read_rsp_i(l1_copy_read_rsp),.read_rsp_ready_o(transpose_read_ready),
    .write_req_o(transpose_write_req),.write_req_ready_i(l1_copy_write_req_ready_i && transpose_selected_q),
    .write_rsp_i(l1_copy_write_rsp),.write_rsp_ready_o(transpose_write_ready));

  wire [7:0] desc_version = desc_q[7:0];
  wire [7:0] desc_type = desc_q[15:8];
  wire [15:0] desc_bytes = desc_q[31:16];
  wire [63:0] src_base = desc_q[64 +: 64];
  wire [63:0] index_base = desc_q[128 +: 64];
  wire [63:0] dst_base = desc_q[256 +: 64];
  wire [31:0] numeric_cfg = desc_q[448 +: 32];
  wire [1:0] src_dtype = numeric_cfg[1:0];
  wire [1:0] dst_dtype = numeric_cfg[7:6];
  wire [7:0] rank = desc_q[16'h40 * 8 +: 8];
  wire [7:0] src_space = desc_q[16'h41 * 8 +: 8];
  wire [7:0] dst_space = desc_q[16'h42 * 8 +: 8];
  wire [7:0] convert_mode = desc_q[16'h43 * 8 +: 8];
  wire [7:0] max_outstanding = desc_q[16'h45 * 8 +: 8];
  wire src_reserved_bit = desc_q[16'h46 * 8];
  wire dst_reserved_bit = desc_q[16'h47 * 8];
  wire [159:0] shape_packed = desc_q[16'h48 * 8 +: 160];
  wire [63:0] src_region_bytes = desc_q[16'h98 * 8 +: 64];
  wire [63:0] dst_region_bytes = desc_q[16'ha0 * 8 +: 64];
  wire [15:0] segment_count = desc_q[16'ha8 * 8 +: 16];
  wire [15:0] segment_bytes = desc_q[16'haa * 8 +: 16];
  wire [31:0] segment_stride = desc_q[16'hac * 8 +: 32];
  wire [33:0] l1_copy_transfer_bytes =
    src_dtype == NPU_DTYPE_INT32
      ? ({2'd0, shape_packed[31:0]} << 2)
      : src_dtype == NPU_DTYPE_INT16
        ? ({2'd0, shape_packed[31:0]} << 1)
        : {2'd0, shape_packed[31:0]};
  wire [17:0] l1_copy_transfer_beats =
    l1_copy_transfer_bytes[20:3];
  logic l1_segment_copy_eligible;
  npu_dma_l1_copy_cmd_t l1_segment_copy_cmd;
  npu_dma_l1_segment_copy_admission u_segment_copy_admission(
    .clk_i,.reset_n,.capture_i(state_q==ST_CHECK),
    .opcode_i(opcode_q),.descriptor_i(desc_q),
    .at_first_byte_i(dp_progress_i==0 && dp_current_src_addr_i=={1'b0,src_base[47:0]} &&
                     dp_current_dst_addr_i=={1'b0,dst_base[47:0]}),
    .eligible_o(l1_segment_copy_eligible),.command_o(l1_segment_copy_cmd));
  always_comb begin
    l1_copy_cmd = '0;
    l1_copy_cmd.src_base = dp_current_src_addr_i[20:0];
    l1_copy_cmd.dst_base = dp_current_dst_addr_i[20:0];
    l1_copy_cmd.beat_count = l1_copy_transfer_beats;
    l1_copy_cmd.outstanding_limit=5'd8;
    if(l1_segment_copy_eligible)l1_copy_cmd=l1_segment_copy_cmd;
  end
  assign l1_copy_read_rsp = {
    l1_rsp_valid_i && state_q==ST_L1_COPY_RUN, l1_rsp_rdata_i, l1_rsp_status_i
  };
  assign l1_copy_write_rsp = {
    l1_copy_write_rsp_valid_i && state_q==ST_L1_COPY_RUN, l1_copy_write_rsp_status_i
  };
  assign l1_copy_write_req_valid_o = l1_convert_selected_q ? l1_convert_write_req.valid : l1_copy_write_req.valid;
  assign l1_copy_write_req_addr_o = l1_convert_selected_q ? l1_convert_write_req.addr : l1_copy_write_req.addr;
  assign l1_copy_write_req_data_o = l1_convert_selected_q ? l1_convert_write_req.data : l1_copy_write_req.data;
  assign l1_copy_write_req_strb_o = l1_convert_selected_q ? l1_convert_write_req.strb : l1_copy_write_req.strb;
  assign l1_copy_write_rsp_ready_o = l1_convert_selected_q ? l1_convert_write_ready : l1_copy_write_rsp_ready;
  assign l1_copy_progress_o = l1_convert_selected_q ? l1_convert_progress : l1_copy_progress;

  wire [20:0] l1_copy_src_offset =
    dp_current_src_addr_i[20:0] - src_base[20:0];
  wire [20:0] l1_copy_dst_offset =
    dp_current_dst_addr_i[20:0] - dst_base[20:0];
  wire unused_command_id = ^command_id_i;
  wire unused_desc_fields = ^{
    src_base[20:0],
    numeric_cfg[16:10],
    numeric_cfg[5:2],
    shape_packed[159:32],
    index_base[20:0],
    dp_current_src_addr_i[48],
    dp_current_dst_addr_i[48]
  };

  wire opcode_is_known =
    opcode_q == NPU_DMA_COPY_1D ||
    opcode_q == NPU_DMA_COPY_ND ||
    opcode_q == NPU_DMA_FILL ||
    opcode_q == NPU_DMA_TRANSPOSE_2D ||
    opcode_q == NPU_DMA_PACK ||
    opcode_q == NPU_DMA_SPLIT ||
    opcode_q == NPU_DMA_GATHER_ND ||
    opcode_q == NPU_DMA_SCATTER_ND;
  wire byte_mode =
    opcode_q == NPU_DMA_PACK || opcode_q == NPU_DMA_SPLIT;
  wire gather_mode = opcode_q == NPU_DMA_GATHER_ND;
  wire scatter_mode = opcode_q == NPU_DMA_SCATTER_ND;
  wire indexed_mode = gather_mode || scatter_mode;
  wire dtype_conversion_valid =
    opcode_q == NPU_DMA_FILL || indexed_mode ||
    ((convert_mode == 0 && src_dtype == dst_dtype) ||
     (convert_mode == 1 &&
      ((src_dtype == NPU_DTYPE_INT8 &&
        (dst_dtype == NPU_DTYPE_INT16 || dst_dtype == NPU_DTYPE_INT32)) ||
       (src_dtype == NPU_DTYPE_INT16 && dst_dtype == NPU_DTYPE_INT32))) ||
     (convert_mode == 2 &&
      ((src_dtype == NPU_DTYPE_INT32 &&
        (dst_dtype == NPU_DTYPE_INT16 || dst_dtype == NPU_DTYPE_INT8)) ||
       (src_dtype == NPU_DTYPE_INT16 && dst_dtype == NPU_DTYPE_INT8))));
  wire descriptor_check_ok =
    opcode_is_known &&
    desc_version == 8'h01 && desc_type == 8'h01 &&
    desc_bytes == 16'd256 &&
    (opcode_q == NPU_DMA_FILL || dtype_valid(src_dtype)) &&
    dtype_valid(dst_dtype) &&
    numeric_cfg[9:8] == 2'd0 && numeric_cfg[31:17] == 15'd0 &&
    rank != 0 && rank <= 5 && src_space <= 1 && dst_space <= 1 &&
    convert_mode <= 2 &&
    max_outstanding != 0 && max_outstanding <= 16 &&
    desc_q[16'h46 * 8 + 7 -: 7] == 0 &&
    desc_q[16'h47 * 8 + 7 -: 7] == 0 &&
    !src_reserved_bit && !dst_reserved_bit &&
    !((src_space == 0 && src_base[63:21] != 0 &&
       opcode_q != NPU_DMA_FILL) ||
      (src_space == 1 && src_base[63:48] != 0 &&
       opcode_q != NPU_DMA_FILL) ||
      (dst_space == 0 && dst_base[63:21] != 0) ||
      (dst_space == 1 && dst_base[63:48] != 0)) &&
    !(opcode_q == NPU_DMA_COPY_1D && rank != 1) &&
    !(opcode_q == NPU_DMA_TRANSPOSE_2D &&
      (rank != 2 || src_dtype != dst_dtype || convert_mode != 0)) &&
    !(byte_mode &&
      (rank != 1 || convert_mode != 0 || src_dtype != dst_dtype ||
       segment_count == 0 || segment_bytes == 0 ||
       segment_stride < segment_bytes ||
       shape_packed[31:0] != {16'd0, segment_count})) &&
    !(indexed_mode &&
      (rank != 1 ||
       src_space != (scatter_mode ? 8'd0 : 8'd1) ||
       dst_space != (scatter_mode ? 8'd1 : 8'd0) ||
       index_base[63:21] != 0 || convert_mode != 0 ||
       src_dtype != dst_dtype || numeric_cfg[3:2] != NPU_DTYPE_INT32 ||
       segment_count == 0 || segment_count > 16'd256 ||
       segment_bytes == 0 || segment_bytes > 16'd4096 ||
       segment_stride != 0 ||
       shape_packed[31:0] != {16'd0, segment_bytes} ||
       shape_packed[159:32] != 0)) &&
    !(opcode_q == NPU_DMA_FILL && convert_mode != 0) &&
    dtype_conversion_valid;
  wire l1_copy_pipeline_eligible =
    l1_segment_copy_eligible || (opcode_q == NPU_DMA_COPY_1D && rank == 8'd1 &&
    src_space == 8'd0 && dst_space == 8'd0 &&
    src_dtype == dst_dtype && convert_mode == 8'd0 &&
    dp_source_in_range_i && dp_destination_in_range_i &&
    dp_fast_candidate_i && dp_current_src_addr_i[2:0] == 3'd0 &&
    dp_current_dst_addr_i[2:0] == 3'd0 &&
    l1_copy_transfer_bytes != 0 &&
    l1_copy_transfer_bytes[33:21] == 0 &&
    l1_copy_transfer_bytes[2:0] == 0 &&
    l1_copy_transfer_bytes[20:0] <= src_region_bytes[20:0] &&
    l1_copy_transfer_bytes[20:0] <= dst_region_bytes[20:0] &&
    dp_current_src_addr_i[48:21] == 0 &&
    dp_current_dst_addr_i[48:21] == 0 &&
    src_base[63:21] == 0 && dst_base[63:21] == 0 &&
    src_region_bytes[63:21] == 0 && dst_region_bytes[63:21] == 0 &&
    dp_current_src_addr_i[20:0] >= src_base[20:0] &&
    dp_current_dst_addr_i[20:0] >= dst_base[20:0] &&
    l1_copy_src_offset <=
      src_region_bytes[20:0] - l1_copy_transfer_bytes[20:0] &&
    l1_copy_dst_offset <=
      dst_region_bytes[20:0] - l1_copy_transfer_bytes[20:0]);

  npu_dma_l1_convert_admission u_convert_admission(
    .opcode_i(opcode_q),.rank_i(rank),.src_space_i(src_space),.dst_space_i(dst_space),
    .convert_mode_i(convert_mode),.src_dtype_i(src_dtype),.dst_dtype_i(dst_dtype),
    .elements_i(shape_packed[31:0]),.src_addr_i(dp_current_src_addr_i),.dst_addr_i(dp_current_dst_addr_i),
    .src_base_i(src_base),.dst_base_i(dst_base),.src_region_i(src_region_bytes),.dst_region_i(dst_region_bytes),
    .candidate_o(l1_convert_candidate),.eligible_o(l1_convert_eligible));
  npu_dma_l1_convert_pipeline u_l1_convert_pipeline(
    .clk_i,.reset_n,.start_i(state_q==ST_FAST_SELECT && l1_convert_eligible_q),
    .cmd_i(l1_copy_cmd),.widen_i(src_dtype==NPU_DTYPE_INT16),.max_outstanding_i(max_outstanding[4:0]),
    .done_o(l1_convert_done),.status_o(l1_convert_status),.fault_addr_o(l1_convert_fault),
    .progress_o(l1_convert_progress),.read_req_o(l1_convert_read_req),.read_req_ready_i(l1_req_ready_i),
    .read_rsp_i({l1_rsp_valid_i && state_q==ST_L1_CONVERT_RUN,l1_rsp_rdata_i,l1_rsp_status_i}),
    .read_rsp_ready_o(l1_convert_read_ready),.write_req_o(l1_convert_write_req),
    .write_req_ready_i(l1_copy_write_req_ready_i),
    .write_rsp_i({l1_copy_write_rsp_valid_i && state_q==ST_L1_CONVERT_RUN,l1_copy_write_rsp_status_i}),
    .write_rsp_ready_o(l1_convert_write_ready));

  npu_dma_l1_copy_pipeline u_l1_copy_pipeline (
    .clk_i,
    .reset_n,
    .start_i(state_q == ST_FAST_SELECT && l1_copy_pipeline_eligible_q && !transpose_eligible_q),
    .cmd_i(l1_copy_cmd),
    .done_o(linear_done),
    .status_o(linear_status),
    .fault_addr_o(linear_fault),
    .progress_o(linear_progress),
    .read_req_o(linear_read_req),
    .read_req_ready_i(l1_req_ready_i),
    .read_rsp_i({l1_copy_read_rsp.valid && !transpose_selected_q,l1_copy_read_rsp.data,l1_copy_read_rsp.status}),
    .read_rsp_ready_o(linear_read_ready),
    .write_req_o(linear_write_req),
    .write_req_ready_i(l1_copy_write_req_ready_i),
    .write_rsp_i({l1_copy_write_rsp.valid && !transpose_selected_q,l1_copy_write_rsp.status}),
    .write_rsp_ready_o(linear_write_ready)
  );

  wire read_rsp_valid =
    dp_src_space_i == 0 ? l1_rsp_valid_i : mif_rsp_valid_i;
  wire [63:0] read_rsp_data =
    dp_src_space_i == 0 ? l1_rsp_rdata_i : mif_rsp_rdata_i;
  wire [2:0] read_rsp_status =
    dp_src_space_i == 0 ? l1_rsp_status_i : mif_rsp_status_i;
  wire write_rsp_valid =
    dp_dst_space_i == 0 ? l1_rsp_valid_i : mif_rsp_valid_i;
  wire [2:0] write_rsp_status =
    dp_dst_space_i == 0 ? l1_rsp_status_i : mif_rsp_status_i;
  wire read_rsp_ready =
    dp_src_space_i == 0 ? l1_rsp_ready_o : mif_rsp_ready_o;
  wire write_rsp_ready =
    dp_dst_space_i == 0 ? l1_rsp_ready_o : mif_rsp_ready_o;
  wire read_rsp_fire = read_rsp_valid && read_rsp_ready;
  wire write_rsp_fire = write_rsp_valid && write_rsp_ready;
  wire read_req_ready =
    dp_src_space_i == 0 ? l1_req_ready_i : mif_req_ready_i;
  wire rmw_req_ready =
    dp_dst_space_i == 0 ? l1_req_ready_i : mif_req_ready_i;
  wire write_req_ready =
    dp_dst_space_i == 0 ? l1_req_ready_i : mif_req_ready_i;
  logic [47:0] stream_prefetch_addr_sum;
  logic [9:0] stream_prefetch_offset_beats;
  logic [12:0] stream_prefetch_offset_bytes;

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

  task automatic finish_task;
    begin
      status_q <= NPU_STATUS_SUCCESS;
      state_q <= ST_DONE;
    end
  endtask

  always_comb begin
    task_ready_o = state_q == ST_IDLE;
    done_valid_o = state_q == ST_DONE;
    done_status_o = status_q;
    done_fault_addr_o = fault_addr_q;
    l1_copy_mode_o = l1_copy_mode_q;

    dp_state_o = state_q;
    dp_desc_o = desc_q;
    dp_opcode_o = opcode_q;
    dp_task_accept_o = state_q == ST_IDLE && task_valid_i;
    dp_shape_start_o =
      state_q == ST_CHECK && descriptor_check_ok && !byte_mode &&
      !indexed_mode;
    dp_prep_fill_o =
      state_q == ST_PREP && dp_destination_in_range_i &&
      opcode_q == NPU_DMA_FILL;
    dp_read_capture_o = read_rsp_fire && read_rsp_status == 0;
    dp_read_data_o = read_rsp_data;
    dp_source_cache_capture_o = state_q == ST_PREP &&
      dp_source_cache_hit_i;
    dp_convert_o = state_q == ST_CONVERT && dp_destination_alignment_ok_i;
    dp_rmw_capture_o =
      state_q == ST_RMW_RSP && write_rsp_fire && write_rsp_status == 0;
    dp_rmw_data_o =
      dp_dst_space_i == 0 ? l1_rsp_rdata_i : mif_rsp_rdata_i;
    dp_write_success_o =
      state_q == ST_WRITE_RSP && write_rsp_fire && write_rsp_status == 0;
    dp_burst_error_beat_o =
      ((state_q == ST_READ_RSP && read_rsp_fire && read_rsp_status != 0) ||
       (state_q == ST_WRITE_RSP && write_rsp_fire &&
        write_rsp_status != 0)) &&
      dp_fast_beat_i && dp_src_space_i == 1 &&
      dp_fast_beats_remaining_i > 9'd1;
    dp_burst_drain_o = state_q == ST_BURST_DRAIN && mif_rsp_valid_i;
    dp_stream_complete_o = state_q == ST_STREAM_WAIT && stream_done_i &&
      !stream_error_i;
    dp_advance_o = state_q == ST_ADVANCE;
    dp_gather_index_capture_o =
      state_q == ST_GATHER_INDEX_RSP && l1_rsp_valid_i &&
      l1_rsp_status_i == 0;
    dp_gather_index_data_o = l1_rsp_rdata_i;
    dp_gather_mul_step_o = state_q == ST_GATHER_MUL;

    stream_start_o = state_q == ST_READ_REQ && dp_fast_beat_i &&
      dp_src_space_i == 1 && dp_dst_space_i == 0 && mif_req_ready_i;
    stream_prefetch_valid_o = state_q == ST_STREAM_WAIT &&
      ((stream_prefetch_issued_i == 3'd0 &&
        dp_fast_prefetch_beats_i != 0) ||
       (stream_prefetch_issued_i == 3'd1 &&
        dp_fast_prefetch_repeat_i) ||
       (stream_prefetch_issued_i == 3'd2 &&
        dp_fast_prefetch_triple_i));
    /* The stream window admits at most two look-ahead bursts.  Combine the
     * beat offset at its natural 10-bit width, then use one address adder.
     * Keeping the offset narrow avoids synthesizing two cascaded 48-bit
     * additions and a wide multiply on the prefetch request path. */
    case (stream_prefetch_issued_i)
      3'd0: stream_prefetch_offset_beats =
        {1'b0, dp_fast_beats_remaining_i};
      3'd1: stream_prefetch_offset_beats =
        {1'b0, dp_fast_beats_remaining_i} +
        {1'b0, dp_fast_prefetch_beats_i};
      3'd2: stream_prefetch_offset_beats =
        {1'b0, dp_fast_beats_remaining_i} +
        {dp_fast_prefetch_beats_i, 1'b0};
      default: stream_prefetch_offset_beats = 10'd0;
    endcase
    stream_prefetch_offset_bytes = {stream_prefetch_offset_beats, 3'b000};
    stream_prefetch_addr_sum = dp_current_src_addr_i[47:0] +
      {35'd0, stream_prefetch_offset_bytes};
    stream_prefetch_addr_o = stream_prefetch_addr_sum;
    stream_prefetch_beats_o = dp_fast_prefetch_beats_i;

    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 21'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;

    mif_req_valid_o = 1'b0;
    mif_req_write_o = 1'b0;
    mif_req_addr_o = 48'd0;
    mif_req_wdata_o = 64'd0;
    mif_req_wstrb_o = 8'd0;
    mif_req_burst_len_o = 8'd0;
    mif_rsp_ready_o = 1'b0;

    if (state_q == ST_GATHER_INDEX_REQ) begin
      l1_req_valid_o = dp_gather_index_in_range_i;
      l1_req_addr_o = {dp_gather_index_addr_i[20:3], 3'b000};
    end

    if (state_q == ST_GATHER_INDEX_RSP)
      l1_rsp_ready_o = 1'b1;

    if (state_q == ST_READ_REQ) begin
      if (dp_src_space_i == 0) begin
        l1_req_valid_o = 1'b1;
        l1_req_addr_o = {dp_current_src_addr_i[20:3], 3'b000};
      end else begin
        mif_req_valid_o = 1'b1;
        mif_req_addr_o = {dp_current_src_addr_i[47:3], 3'b000};
        if (dp_fast_beat_i)
          mif_req_burst_len_o =
            dp_fast_beats_remaining_i[7:0] - 8'd1;
      end
    end

    if (state_q == ST_L1_COPY_RUN) begin
      l1_req_valid_o = l1_copy_read_req.valid;
      l1_req_addr_o = l1_copy_read_req.addr;
      l1_rsp_ready_o = l1_copy_read_rsp_ready;
    end

    if(state_q==ST_L1_CONVERT_RUN)begin
      l1_req_valid_o=l1_convert_read_req.valid;
      l1_req_addr_o=l1_convert_read_req.addr;
      l1_rsp_ready_o=l1_convert_read_ready;
    end

    if (state_q == ST_RMW_REQ) begin
      if (dp_dst_space_i == 0) begin
        l1_req_valid_o = 1'b1;
        l1_req_addr_o = {dp_current_dst_addr_i[20:3], 3'b000};
      end else begin
        mif_req_valid_o = 1'b1;
        mif_req_addr_o = {dp_current_dst_addr_i[47:3], 3'b000};
      end
    end

    if (state_q == ST_WRITE_REQ) begin
      if (dp_dst_space_i == 0) begin
        l1_req_valid_o = 1'b1;
        l1_req_write_o = 1'b1;
        l1_req_addr_o = {dp_current_dst_addr_i[20:3], 3'b000};
        l1_req_wdata_o = dp_write_data_i;
        l1_req_wstrb_o = dp_write_strb_i;
      end else begin
        mif_req_valid_o = 1'b1;
        mif_req_write_o = 1'b1;
        mif_req_addr_o = {dp_current_dst_addr_i[47:3], 3'b000};
        mif_req_wdata_o = dp_write_data_i;
        mif_req_wstrb_o = dp_write_strb_i;
      end
    end

    if (state_q == ST_READ_RSP) begin
      if (dp_fast_beat_i && dp_src_space_i == 0 &&
                   dp_dst_space_i == 1) begin
        if (read_rsp_status == 0) begin
          mif_req_valid_o = read_rsp_valid;
          mif_req_write_o = 1'b1;
          mif_req_addr_o = {dp_current_dst_addr_i[47:3], 3'b000};
          mif_req_wdata_o = read_rsp_data;
          mif_req_wstrb_o = 8'hff;
          l1_rsp_ready_o = mif_req_ready_i;
        end else begin
          l1_rsp_ready_o = 1'b1;
        end
      end else if (dp_src_space_i == 0) begin
        l1_rsp_ready_o = 1'b1;
      end else begin
        mif_rsp_ready_o = 1'b1;
      end
    end

    if (state_q == ST_RMW_RSP || state_q == ST_WRITE_RSP) begin
      if (dp_dst_space_i == 0)
        l1_rsp_ready_o = 1'b1;
      else
        mif_rsp_ready_o = 1'b1;
    end

    if (state_q == ST_BURST_DRAIN)
      mif_rsp_ready_o = 1'b1;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      l1_copy_mode_q <= 1'b0;
      l1_convert_selected_q<=0;
      transpose_selected_q<=0;
    end else begin
      case (state_q)
        ST_IDLE: begin
          status_q <= NPU_STATUS_SUCCESS;
          fault_addr_q <= 48'd0;
          l1_copy_mode_q <= 1'b0;
          l1_convert_selected_q<=0;
      transpose_selected_q<=0;
          if (task_valid_i) begin
            desc_q <= desc_i;
            opcode_q <= opcode_i;
            state_q <= ST_CHECK;
          end
        end

        ST_CHECK: begin
          if (!opcode_is_known)
            fail_task(NPU_STATUS_ILLEGAL_OPCODE, 48'd0);
          else if (desc_version != 8'h01 || desc_type != 8'h01 ||
                   desc_bytes != 16'd256)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if ((opcode_q != NPU_DMA_FILL && !dtype_valid(src_dtype)) ||
                   !dtype_valid(dst_dtype) ||
                   numeric_cfg[9:8] != 2'd0 ||
                   numeric_cfg[31:17] != 15'd0)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (rank == 0 || rank > 5 || src_space > 1 || dst_space > 1 ||
                   convert_mode > 2 ||
                   max_outstanding == 0 || max_outstanding > 16 ||
                   desc_q[16'h46 * 8 + 7 -: 7] != 0 ||
                   desc_q[16'h47 * 8 + 7 -: 7] != 0)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (src_reserved_bit != 1'b0 || dst_reserved_bit != 1'b0)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if ((src_space == 0 && src_base[63:21] != 0 &&
                    opcode_q != NPU_DMA_FILL) ||
                   (src_space == 1 && src_base[63:48] != 0 &&
                    opcode_q != NPU_DMA_FILL) ||
                   (dst_space == 0 && dst_base[63:21] != 0) ||
                   (dst_space == 1 && dst_base[63:48] != 0))
            fail_task(NPU_STATUS_ADDR_FAULT, 48'd0);
          else if (opcode_q == NPU_DMA_COPY_1D && rank != 1)
            fail_task(NPU_STATUS_BAD_SHAPE, 48'd0);
          else if (opcode_q == NPU_DMA_TRANSPOSE_2D &&
                   (rank != 2 || src_dtype != dst_dtype || convert_mode != 0))
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (byte_mode &&
                   (rank != 1 || convert_mode != 0 || src_dtype != dst_dtype ||
                    segment_count == 0 || segment_bytes == 0 ||
                    segment_stride < segment_bytes ||
                    shape_packed[31:0] != {16'd0, segment_count}))
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (indexed_mode &&
                   (rank != 1 ||
                    src_space != (scatter_mode ? 8'd0 : 8'd1) ||
                    dst_space != (scatter_mode ? 8'd1 : 8'd0) ||
                    index_base[63:21] != 0 || convert_mode != 0 ||
                    src_dtype != dst_dtype ||
                    numeric_cfg[3:2] != NPU_DTYPE_INT32 ||
                    segment_count == 0 || segment_count > 16'd256 ||
                    segment_bytes == 0 || segment_bytes > 16'd4096 ||
                    segment_stride != 0 ||
                    shape_packed[31:0] != {16'd0, segment_bytes} ||
                    shape_packed[159:32] != 0))
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (opcode_q == NPU_DMA_FILL && convert_mode != 0)
            fail_task(NPU_STATUS_BAD_DESC, 48'd0);
          else if (!dtype_conversion_valid)
            fail_task(NPU_STATUS_DTYPE_UNSUPPORTED, 48'd0);
          else if (byte_mode || indexed_mode)
            state_q <= ST_REGION_CHECK;
          else
            state_q <= ST_SHAPE_LOAD;
        end

        ST_SHAPE_LOAD:
          state_q <= ST_SHAPE_MUL;

        ST_SHAPE_MUL: begin
          if (dp_shape_last_bit_i) begin
            if (dp_shape_more_dims_i)
              state_q <= ST_SHAPE_LOAD;
            else if (dp_shape_zero_i)
              finish_task();
            else if (dp_shape_overflow_i)
              fail_task(NPU_STATUS_BAD_SHAPE, 48'd0);
            else
              state_q <= ST_REGION_CHECK;
          end
        end

        ST_REGION_CHECK: begin
          if (!dp_region_valid_i)
            fail_task(NPU_STATUS_ADDR_FAULT, 48'd0);
          else if (dp_regions_overlap_i)
            fail_task(NPU_STATUS_ADDR_OVERLAP, dst_base[47:0]);
          else
            state_q <= ST_CURSOR_INIT;
        end

        ST_CURSOR_INIT:
          state_q <= indexed_mode ? ST_GATHER_INDEX_REQ : ST_PREP;

        ST_GATHER_INDEX_REQ: begin
          if (!dp_gather_index_in_range_i)
            fail_task(NPU_STATUS_ADDR_FAULT,
                      {27'd0, dp_gather_index_addr_i});
          else if (l1_req_ready_i)
            state_q <= ST_GATHER_INDEX_RSP;
        end

        ST_GATHER_INDEX_RSP: begin
          if (l1_rsp_valid_i) begin
            if (l1_rsp_status_i != 0)
              fail_task(memory_status_to_task(l1_rsp_status_i),
                        {27'd0, dp_gather_index_addr_i});
            else
              state_q <= ST_GATHER_MUL;
          end
        end

        ST_GATHER_MUL:
          if (dp_gather_mul_last_i)
            state_q <= ST_PREP;

        ST_PREP: begin
          if (!dp_destination_in_range_i)
            fail_task(NPU_STATUS_ADDR_FAULT, dp_current_dst_addr_i[47:0]);
          else if (opcode_q == NPU_DMA_FILL)
            state_q <= ST_WRITE_REQ;
          else if (!dp_source_in_range_i)
            fail_task(NPU_STATUS_ADDR_FAULT, dp_current_src_addr_i[47:0]);
          else if (!dp_source_alignment_ok_i)
            fail_task(NPU_STATUS_ADDR_FAULT, dp_current_src_addr_i[47:0]);
          else if (dp_source_cache_hit_i)
            state_q <= ST_CONVERT;
          else if (transpose_eligible)
            state_q <= ST_FAST_LIMITS;
          else if (dp_transpose_tile_mode_i)
            state_q <= ST_READ_REQ;
          else if (dp_fast_candidate_i || (ENABLE_L1_CONVERT_PIPELINE && l1_convert_candidate))
            state_q <= ST_FAST_LIMITS;
          else
            state_q <= ST_READ_REQ;
        end

        ST_FAST_LIMITS: begin
          l1_copy_pipeline_eligible_q <= l1_copy_pipeline_eligible || transpose_eligible;
          transpose_eligible_q<=transpose_eligible;
          l1_convert_eligible_q<=ENABLE_L1_CONVERT_PIPELINE && l1_convert_eligible;
          state_q <= ST_FAST_SELECT;
        end

        ST_FAST_SELECT: begin
          if (l1_copy_pipeline_eligible_q || l1_convert_eligible_q) begin
            l1_copy_mode_q <= 1'b1;
            l1_convert_selected_q<=l1_convert_eligible_q;
            transpose_selected_q<=transpose_eligible_q;
            state_q <= l1_convert_eligible_q ? ST_L1_CONVERT_RUN : ST_L1_COPY_RUN;
          end else if (dp_src_space_i == 1 && dp_dst_space_i == 0) begin
            state_q <= ST_FAST_PREFETCH_LIMITS;
          end else begin
            state_q <= ST_READ_REQ;
          end
        end

        ST_FAST_PREFETCH_LIMITS:
          state_q <= ST_FAST_PREFETCH_SELECT;

        ST_FAST_PREFETCH_SELECT:
          state_q <= ST_FAST_PREFETCH_FLAGS;

        ST_FAST_PREFETCH_FLAGS:
          state_q <= ST_READ_REQ;

        ST_L1_COPY_RUN:
          if (l1_copy_pipeline_done) begin
            if (l1_copy_status != NPU_STATUS_SUCCESS)
              fail_task(l1_copy_status, l1_copy_fault_addr);
            else
              finish_task();
          end

        ST_L1_CONVERT_RUN:
          if(l1_convert_done)begin
            if(l1_convert_status!=NPU_STATUS_SUCCESS)fail_task(l1_convert_status,l1_convert_fault);
            else finish_task();
          end

        ST_READ_REQ:
          if (read_req_ready) begin
            if (dp_fast_beat_i && dp_src_space_i == 1 &&
                dp_dst_space_i == 0)
              state_q <= ST_STREAM_WAIT;
            else
              state_q <= ST_READ_RSP;
          end

        ST_STREAM_WAIT:
          if (stream_done_i) begin
            if (stream_error_i)
              fail_task(memory_status_to_task(stream_error_status_i),
                        stream_error_addr_i);
            else begin
              case (stream_prefetch_issued_i)
                3'd0: begin
                  if (dp_fast_burst_row_has_more_i)
                    state_q <= ST_PREP;
                  else
                    state_q <= ST_ADVANCE;
                end
                3'd1: begin
                  if (dp_fast_after_prefetch_row_has_more_i)
                    state_q <= ST_PREP;
                  else
                    state_q <= ST_ADVANCE;
                end
                3'd2: begin
                  if (dp_fast_after_two_prefetch_row_has_more_i)
                    state_q <= ST_PREP;
                  else
                    state_q <= ST_ADVANCE;
                end
                default: begin
                  if (dp_fast_after_three_prefetch_row_has_more_i)
                    state_q <= ST_PREP;
                  else
                    state_q <= ST_ADVANCE;
                end
              endcase
            end
          end

        ST_READ_RSP:
          if (read_rsp_fire) begin
            if (read_rsp_status != 0) begin
              if (dp_fast_beat_i && dp_src_space_i == 1 &&
                  dp_fast_beats_remaining_i > 9'd1) begin
                status_q <= memory_status_to_task(read_rsp_status);
                fault_addr_q <= dp_current_src_addr_i[47:0];
                state_q <= ST_BURST_DRAIN;
              end else begin
                fail_task(memory_status_to_task(read_rsp_status),
                          dp_current_src_addr_i[47:0]);
              end
            end else if (dp_fast_beat_i) begin
              if (dp_src_space_i == dp_dst_space_i)
                state_q <= ST_WRITE_REQ;
              else
                state_q <= ST_WRITE_RSP;
            end else if (dp_transpose_tile_mode_i) begin
              if (dp_transpose_tile_read_last_i)
                state_q <= ST_WRITE_REQ;
              else
                state_q <= ST_READ_REQ;
            end else begin
              state_q <= ST_CONVERT;
            end
          end

        ST_CONVERT: begin
          if (!dp_destination_alignment_ok_i)
            fail_task(NPU_STATUS_ADDR_FAULT, dp_current_dst_addr_i[47:0]);
          else
            state_q <= ST_WRITE_REQ;
        end

        ST_RMW_REQ:
          if (rmw_req_ready)
            state_q <= ST_RMW_RSP;

        ST_RMW_RSP:
          if (write_rsp_fire) begin
            if (write_rsp_status != 0)
              fail_task(memory_status_to_task(write_rsp_status),
                        dp_current_dst_addr_i[47:0]);
            else
              state_q <= ST_WRITE_REQ;
          end

        ST_WRITE_REQ:
          if (write_req_ready)
            state_q <= ST_WRITE_RSP;

        ST_WRITE_RSP:
          if (write_rsp_fire) begin
            if (write_rsp_status != 0) begin
              if (dp_fast_beat_i && dp_src_space_i == 1 &&
                  dp_fast_beats_remaining_i > 9'd1) begin
                status_q <= memory_status_to_task(write_rsp_status);
                fault_addr_q <= dp_current_dst_addr_i[47:0];
                state_q <= ST_BURST_DRAIN;
              end else begin
                fail_task(memory_status_to_task(write_rsp_status),
                          dp_current_dst_addr_i[47:0]);
              end
            end else if (dp_transpose_tile_mode_i) begin
              if (!dp_transpose_tile_write_last_i)
                state_q <= ST_WRITE_REQ;
              else if (dp_transpose_tile_more_i)
                state_q <= ST_PREP;
              else
                finish_task();
            end else if (dp_fast_beat_i) begin
              if (dp_fast_beats_remaining_i > 9'd1)
                state_q <= ST_READ_RSP;
              else if (dp_fast_row_has_more_i)
                state_q <= ST_PREP;
              else
                state_q <= ST_ADVANCE;
            end else begin
              state_q <= ST_ADVANCE;
            end
          end

        ST_BURST_DRAIN:
          if (mif_rsp_valid_i) begin
            if (dp_fast_beats_remaining_i == 9'd1)
              state_q <= ST_DONE;
          end

        ST_ADVANCE: begin
          case (dp_advance_action_i)
            ADVANCE_PREP: state_q <= ST_PREP;
            ADVANCE_DONE: finish_task();
            ADVANCE_GATHER: state_q <= ST_GATHER_INDEX_REQ;
            default: state_q <= ST_ADVANCE;
          endcase
        end

        ST_DONE:
          if (done_ready_i)
            state_q <= ST_IDLE;

        default: state_q <= ST_IDLE;
      endcase
    end
  end

endmodule
