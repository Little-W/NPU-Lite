module npu_dma_engine #(parameter bit ENABLE_L1_CONVERT_PIPELINE=1'b1) (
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

  // Board Ethernet RX sideband.  This path bypasses the descriptor command
  // decoder and uses the same response-backed MIF writer as descriptor DMA.
  input  logic [63:0]   s_axis_eth_rx_tdata_i,
  input  logic [7:0]    s_axis_eth_rx_tkeep_i,
  input  logic          s_axis_eth_rx_tlast_i,
  input  logic          s_axis_eth_rx_tvalid_i,
  output logic          s_axis_eth_rx_tready_o,
  input  logic          external_axis_start_i,
  input  logic [47:0]   external_axis_dst_addr_i,
  input  logic [20:0]   external_axis_byte_count_i,
  output logic          external_axis_ready_o,
  output logic          external_axis_active_o,
  output logic          external_axis_done_o,
  output logic          external_axis_protocol_error_o,
  output logic          external_axis_bus_error_o,
  output logic [2:0]    external_axis_bus_error_status_o,
  output logic [47:0]   external_axis_fault_addr_o
);

  logic [4:0] dp_state;
  logic [2047:0] dp_desc;
  logic [7:0] dp_opcode;
  logic dp_task_accept;
  logic dp_shape_start;
  logic dp_prep_fill;
  logic dp_read_capture;
  logic [63:0] dp_read_data;
  logic dp_source_cache_capture;
  logic dp_source_cache_hit;
  logic dp_convert;
  logic dp_rmw_capture;
  logic [63:0] dp_rmw_data;
  logic dp_write_success;
  logic dp_burst_error_beat;
  logic dp_burst_drain;
  logic dp_stream_complete;
  logic dp_advance;
  logic dp_gather_index_capture;
  logic [63:0] dp_gather_index_data;
  logic dp_gather_mul_step;

  logic stream_start;
  logic stream_active;
  logic stream_done;
  logic [2:0] stream_prefetch_count;
  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W:0]
    stream_completed_beats;
  logic stream_error;
  logic [2:0] stream_error_status;
  logic [47:0] stream_error_addr;

  logic [7:0] dp_src_space;
  logic [7:0] dp_dst_space;
  logic [48:0] dp_current_src_addr;
  logic [48:0] dp_current_dst_addr;
  logic dp_source_in_range;
  logic dp_destination_in_range;
  logic dp_source_alignment_ok;
  logic dp_destination_alignment_ok;
  logic dp_region_valid;
  logic dp_regions_overlap;
  logic dp_fast_candidate;
  logic dp_fast_beat;
  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
    dp_fast_beats_remaining;
  logic dp_fast_row_has_more;
  logic dp_fast_burst_row_has_more;
  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
    dp_fast_prefetch_beats;
  logic dp_fast_prefetch_repeat;
  logic dp_fast_prefetch_triple;
  logic dp_fast_after_prefetch_row_has_more;
  logic dp_fast_after_two_prefetch_row_has_more;
  logic dp_fast_after_three_prefetch_row_has_more;
  logic dp_transpose_tile_mode;
  logic dp_transpose_tile_read_last;
  logic dp_transpose_tile_write_last;
  logic dp_transpose_tile_more;
  logic dp_shape_last_bit;
  logic dp_shape_more_dims;
  logic dp_shape_zero;
  logic dp_shape_overflow;
  logic [63:0] dp_write_data;
  logic [7:0] dp_write_strb;
  logic [63:0] dp_progress;
  logic [1:0] dp_advance_action;
  logic [20:0] dp_gather_index_addr;
  logic dp_gather_index_in_range;
  logic dp_gather_mul_last;

  // 普通 DMA 请求先排入两项寄存 FIFO，切断 descriptor/range→L1 idle/仲裁的长路径。
  // 生产者按 FIFO 接收记账，原有响应计数仍以真实 L1 返回完成；每拍最多发射一项。
  typedef struct packed {
    logic write;
    logic [20:0] addr;
    logic [63:0] data;
    logic [7:0] strobe;
  } dma_l1_request_t;
  dma_l1_request_t ingress_request, queued_request;
  logic ingress_valid, ingress_ready, queued_valid;
  npu_sync_fifo #(.WIDTH($bits(dma_l1_request_t)),.DEPTH(2),
                  .CUT_READY(1'b1),.REGISTER_STORAGE(1'b1)) u_l1_request_fifo (
    .clk_i,.reset_n,.clear_i(1'b0),
    .s_valid_i(ingress_valid),.s_ready_o(ingress_ready),.s_data_i(ingress_request),
    .m_valid_o(queued_valid),.m_ready_i(l1_req_ready_i),.m_data_o(queued_request),
    .empty_after_o()
  );
  assign l1_req_valid_o = queued_valid;
  assign l1_req_write_o = queued_request.write;
  assign l1_req_addr_o = queued_request.addr;
  assign l1_req_wdata_o = queued_request.data;
  assign l1_req_wstrb_o = queued_request.strobe;
`ifndef SYNTHESIS
  always_ff @(posedge clk_i) if(reset_n && done_valid_o)
    assert(!queued_valid) else $fatal(1,"DMA completed before queued L1 issue drained");
`endif

  logic ctrl_l1_req_valid;
  logic ctrl_l1_req_write;
  logic [20:0] ctrl_l1_req_addr;
  logic [63:0] ctrl_l1_req_wdata;
  logic [7:0] ctrl_l1_req_wstrb;
  logic ctrl_l1_rsp_ready;
  logic ctrl_l1_copy_write_req_valid;
  logic [20:0] ctrl_l1_copy_write_req_addr;
  logic [63:0] ctrl_l1_copy_write_req_data;
  logic [7:0] ctrl_l1_copy_write_req_strb;
  logic ctrl_l1_copy_write_rsp_ready;
  logic ctrl_l1_copy_mode;
  logic [63:0] ctrl_l1_copy_progress;
  logic ctrl_mif_req_valid;
  logic ctrl_mif_req_write;
  logic [47:0] ctrl_mif_req_addr;
  logic [63:0] ctrl_mif_req_wdata;
  logic [7:0] ctrl_mif_req_wstrb;
  logic [7:0] ctrl_mif_req_burst_len;
  logic ctrl_mif_rsp_ready;
  logic ctrl_stream_prefetch_valid;
  logic [47:0] ctrl_stream_prefetch_addr;
  logic [npu_engine_pkg::NPU_DMA_FAST_BEAT_COUNT_W-1:0]
    ctrl_stream_prefetch_beats;
  logic stream_prefetch_fire;
  logic stream_l1_req_valid;
  logic stream_l1_req_write;
  logic [20:0] stream_l1_req_addr;
  logic [63:0] stream_l1_req_wdata;
  logic [7:0] stream_l1_req_wstrb;
  logic stream_l1_rsp_ready;
  logic stream_mif_rsp_ready;
  logic ctrl_task_ready;
  logic axis_rx_active;
  logic axis_rx_done;
  logic axis_rx_protocol_error;
  logic axis_rx_bus_error;
  logic [2:0] axis_rx_bus_error_status;
  logic [47:0] axis_rx_fault_addr;
  logic axis_rx_mif_req_valid;
  logic axis_rx_mif_req_write;
  logic [47:0] axis_rx_mif_req_addr;
  logic [63:0] axis_rx_mif_req_wdata;
  logic [7:0] axis_rx_mif_req_wstrb;
  logic [7:0] axis_rx_mif_req_burst_len;
  logic axis_rx_mif_rsp_ready;
  logic axis_rx_start;

  npu_dma_controller #(.ENABLE_L1_CONVERT_PIPELINE(ENABLE_L1_CONVERT_PIPELINE)) u_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i && !axis_rx_active && !axis_rx_start),
    .task_ready_o(ctrl_task_ready),
    .opcode_i(opcode_i),
    .command_id_i(command_id_i),
    .desc_i(desc_i),
    .done_valid_o(done_valid_o),
    .done_ready_i(done_ready_i),
    .done_status_o(done_status_o),
    .done_fault_addr_o(done_fault_addr_o),
    .l1_copy_mode_o(ctrl_l1_copy_mode),
    .l1_copy_progress_o(ctrl_l1_copy_progress),
    .l1_req_valid_o(ctrl_l1_req_valid),
    .l1_req_ready_i(ingress_ready),
    .l1_req_write_o(ctrl_l1_req_write),
    .l1_req_addr_o(ctrl_l1_req_addr),
    .l1_req_wdata_o(ctrl_l1_req_wdata),
    .l1_req_wstrb_o(ctrl_l1_req_wstrb),
    .l1_rsp_valid_i((stream_active || axis_rx_active) ? 1'b0 : l1_rsp_valid_i),
    .l1_rsp_ready_o(ctrl_l1_rsp_ready),
    .l1_rsp_rdata_i((stream_active || axis_rx_active) ? 64'd0 : l1_rsp_rdata_i),
    .l1_rsp_status_i((stream_active || axis_rx_active) ? 3'd0 : l1_rsp_status_i),
    .l1_copy_write_req_valid_o(ctrl_l1_copy_write_req_valid),
    .l1_copy_write_req_ready_i(l1_copy_write_req_ready_i),
    .l1_copy_write_req_addr_o(ctrl_l1_copy_write_req_addr),
    .l1_copy_write_req_data_o(ctrl_l1_copy_write_req_data),
    .l1_copy_write_req_strb_o(ctrl_l1_copy_write_req_strb),
    .l1_copy_write_rsp_valid_i(
      stream_active ? 1'b0 : l1_copy_write_rsp_valid_i),
    .l1_copy_write_rsp_ready_o(ctrl_l1_copy_write_rsp_ready),
    .l1_copy_write_rsp_status_i(
      stream_active ? 3'd0 : l1_copy_write_rsp_status_i),
    .mif_req_valid_o(ctrl_mif_req_valid),
    .mif_req_ready_i(mif_req_ready_i),
    .mif_req_write_o(ctrl_mif_req_write),
    .mif_req_addr_o(ctrl_mif_req_addr),
    .mif_req_wdata_o(ctrl_mif_req_wdata),
    .mif_req_wstrb_o(ctrl_mif_req_wstrb),
    .mif_req_burst_len_o(ctrl_mif_req_burst_len),
    .mif_rsp_valid_i((stream_active || axis_rx_active) ? 1'b0 : mif_rsp_valid_i),
    .mif_rsp_ready_o(ctrl_mif_rsp_ready),
    .mif_rsp_rdata_i((stream_active || axis_rx_active) ? 64'd0 : mif_rsp_rdata_i),
    .mif_rsp_status_i((stream_active || axis_rx_active) ? 3'd0 : mif_rsp_status_i),
    .dp_state_o(dp_state),
    .dp_desc_o(dp_desc),
    .dp_opcode_o(dp_opcode),
    .dp_task_accept_o(dp_task_accept),
    .dp_shape_start_o(dp_shape_start),
    .dp_prep_fill_o(dp_prep_fill),
    .dp_read_capture_o(dp_read_capture),
    .dp_read_data_o(dp_read_data),
    .dp_source_cache_capture_o(dp_source_cache_capture),
    .dp_convert_o(dp_convert),
    .dp_rmw_capture_o(dp_rmw_capture),
    .dp_rmw_data_o(dp_rmw_data),
    .dp_write_success_o(dp_write_success),
    .dp_burst_error_beat_o(dp_burst_error_beat),
    .dp_burst_drain_o(dp_burst_drain),
    .dp_stream_complete_o(dp_stream_complete),
    .dp_advance_o(dp_advance),
    .dp_gather_index_capture_o(dp_gather_index_capture),
    .dp_gather_index_data_o(dp_gather_index_data),
    .dp_gather_mul_step_o(dp_gather_mul_step),
    .stream_start_o(stream_start),
    .stream_prefetch_valid_o(ctrl_stream_prefetch_valid),
    .stream_prefetch_addr_o(ctrl_stream_prefetch_addr),
    .stream_prefetch_beats_o(ctrl_stream_prefetch_beats),
    .stream_done_i(stream_done),
    .stream_prefetch_issued_i(stream_prefetch_count),
    .stream_error_i(stream_error),
    .stream_error_status_i(stream_error_status),
    .stream_error_addr_i(stream_error_addr),
    .dp_src_space_i(dp_src_space),
    .dp_dst_space_i(dp_dst_space),
    .dp_current_src_addr_i(dp_current_src_addr),
    .dp_current_dst_addr_i(dp_current_dst_addr),
    .dp_source_in_range_i(dp_source_in_range),
    .dp_source_cache_hit_i(dp_source_cache_hit),
    .dp_destination_in_range_i(dp_destination_in_range),
    .dp_source_alignment_ok_i(dp_source_alignment_ok),
    .dp_destination_alignment_ok_i(dp_destination_alignment_ok),
    .dp_region_valid_i(dp_region_valid),
    .dp_regions_overlap_i(dp_regions_overlap),
    .dp_fast_candidate_i(dp_fast_candidate),
    .dp_fast_beat_i(dp_fast_beat),
    .dp_fast_beats_remaining_i(dp_fast_beats_remaining),
    .dp_fast_row_has_more_i(dp_fast_row_has_more),
    .dp_fast_burst_row_has_more_i(dp_fast_burst_row_has_more),
    .dp_fast_prefetch_beats_i(dp_fast_prefetch_beats),
    .dp_fast_prefetch_repeat_i(dp_fast_prefetch_repeat),
    .dp_fast_prefetch_triple_i(dp_fast_prefetch_triple),
    .dp_fast_after_prefetch_row_has_more_i(
      dp_fast_after_prefetch_row_has_more),
    .dp_fast_after_two_prefetch_row_has_more_i(
      dp_fast_after_two_prefetch_row_has_more),
    .dp_fast_after_three_prefetch_row_has_more_i(
      dp_fast_after_three_prefetch_row_has_more),
    .dp_transpose_tile_mode_i(dp_transpose_tile_mode),
    .dp_transpose_tile_read_last_i(dp_transpose_tile_read_last),
    .dp_transpose_tile_write_last_i(dp_transpose_tile_write_last),
    .dp_transpose_tile_more_i(dp_transpose_tile_more),
    .dp_shape_last_bit_i(dp_shape_last_bit),
    .dp_shape_more_dims_i(dp_shape_more_dims),
    .dp_shape_zero_i(dp_shape_zero),
    .dp_shape_overflow_i(dp_shape_overflow),
    .dp_write_data_i(dp_write_data),
    .dp_write_strb_i(dp_write_strb),
    .dp_advance_action_i(dp_advance_action),
    .dp_gather_index_addr_i(dp_gather_index_addr),
    .dp_gather_index_in_range_i(dp_gather_index_in_range),
    .dp_gather_mul_last_i(dp_gather_mul_last)
  );

  npu_dma_datapath u_datapath (
    .clk_i(clk_i),
    .state_i(dp_state),
    .desc_i(dp_desc),
    .opcode_i(dp_opcode),
    .task_accept_i(dp_task_accept),
    .shape_start_i(dp_shape_start),
    .prep_fill_i(dp_prep_fill),
    .read_capture_i(dp_read_capture),
    .read_data_i(dp_read_data),
    .source_cache_capture_i(dp_source_cache_capture),
    .convert_i(dp_convert),
    .rmw_capture_i(dp_rmw_capture),
    .rmw_data_i(dp_rmw_data),
    .write_success_i(dp_write_success),
    .burst_error_beat_i(dp_burst_error_beat),
    .burst_drain_i(dp_burst_drain),
    .stream_complete_i(dp_stream_complete),
    .stream_completed_beats_i(stream_completed_beats),
    .advance_i(dp_advance),
    .gather_index_capture_i(dp_gather_index_capture),
    .gather_index_data_i(dp_gather_index_data),
    .gather_mul_step_i(dp_gather_mul_step),
    .src_space_o(dp_src_space),
    .dst_space_o(dp_dst_space),
    .current_src_addr_o(dp_current_src_addr),
    .current_dst_addr_o(dp_current_dst_addr),
    .source_in_range_o(dp_source_in_range),
    .source_cache_hit_o(dp_source_cache_hit),
    .destination_in_range_o(dp_destination_in_range),
    .source_alignment_ok_o(dp_source_alignment_ok),
    .destination_alignment_ok_o(dp_destination_alignment_ok),
    .region_valid_o(dp_region_valid),
    .regions_overlap_o(dp_regions_overlap),
    .fast_candidate_o(dp_fast_candidate),
    .fast_beat_o(dp_fast_beat),
    .fast_beats_remaining_o(dp_fast_beats_remaining),
    .fast_row_has_more_o(dp_fast_row_has_more),
    .fast_burst_row_has_more_o(dp_fast_burst_row_has_more),
    .fast_prefetch_beats_o(dp_fast_prefetch_beats),
    .fast_prefetch_repeat_o(dp_fast_prefetch_repeat),
    .fast_prefetch_triple_o(dp_fast_prefetch_triple),
    .fast_after_prefetch_row_has_more_o(
      dp_fast_after_prefetch_row_has_more),
    .fast_after_two_prefetch_row_has_more_o(
      dp_fast_after_two_prefetch_row_has_more),
    .fast_after_three_prefetch_row_has_more_o(
      dp_fast_after_three_prefetch_row_has_more),
    .transpose_tile_mode_o(dp_transpose_tile_mode),
    .transpose_tile_read_last_o(dp_transpose_tile_read_last),
    .transpose_tile_write_last_o(dp_transpose_tile_write_last),
    .transpose_tile_more_o(dp_transpose_tile_more),
    .shape_last_bit_o(dp_shape_last_bit),
    .shape_more_dims_o(dp_shape_more_dims),
    .shape_zero_o(dp_shape_zero),
    .shape_overflow_o(dp_shape_overflow),
    .write_data_o(dp_write_data),
    .write_strb_o(dp_write_strb),
    .progress_o(dp_progress),
    .advance_action_o(dp_advance_action),
    .gather_index_addr_o(dp_gather_index_addr),
    .gather_index_in_range_o(dp_gather_index_in_range),
    .gather_mul_last_o(dp_gather_mul_last)
  );

  npu_dma_system_to_l1_stream u_system_to_l1_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .start_i(stream_start),
    .dst_addr_i(dp_current_dst_addr[20:0]),
    .src_addr_i(dp_current_src_addr[47:0]),
    .beats_i(dp_fast_beats_remaining),
    .prefetch_fire_i(stream_prefetch_fire),
    .prefetch_beats_i(ctrl_stream_prefetch_beats),
    .prefetch_count_o(stream_prefetch_count),
    .completed_beats_o(stream_completed_beats),
    .active_o(stream_active),
    .done_o(stream_done),
    .error_o(stream_error),
    .error_status_o(stream_error_status),
    .error_addr_o(stream_error_addr),
    .mif_rsp_valid_i(mif_rsp_valid_i),
    .mif_rsp_ready_o(stream_mif_rsp_ready),
    .mif_rsp_rdata_i(mif_rsp_rdata_i),
    .mif_rsp_status_i(mif_rsp_status_i),
    .l1_req_valid_o(stream_l1_req_valid),
    .l1_req_ready_i(ingress_ready),
    .l1_req_write_o(stream_l1_req_write),
    .l1_req_addr_o(stream_l1_req_addr),
    .l1_req_wdata_o(stream_l1_req_wdata),
    .l1_req_wstrb_o(stream_l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(stream_l1_rsp_ready),
    .l1_rsp_status_i(l1_rsp_status_i)
  );

  // Ethernet packets are written directly to the configured destination in
  // external memory.  The receiver only drives MIF while active, so the
  // descriptor/prefetch path remains unchanged for normal DMA traffic.
  always_comb begin
    axis_rx_start = (external_axis_start_i === 1'b1) &&
                    ctrl_task_ready && !stream_active && !axis_rx_active;
  end

  npu_dma_axis_rx_stream u_axis_rx_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .start_i(axis_rx_start),
    .dst_addr_i(external_axis_dst_addr_i),
    .byte_count_i(external_axis_byte_count_i),
    .active_o(axis_rx_active),
    .done_o(axis_rx_done),
    .protocol_error_o(axis_rx_protocol_error),
    .bus_error_o(axis_rx_bus_error),
    .bus_error_status_o(axis_rx_bus_error_status),
    .fault_addr_o(axis_rx_fault_addr),
    .s_axis_tdata_i(s_axis_eth_rx_tdata_i),
    .s_axis_tkeep_i(s_axis_eth_rx_tkeep_i),
    .s_axis_tlast_i(s_axis_eth_rx_tlast_i),
    .s_axis_tvalid_i(s_axis_eth_rx_tvalid_i),
    .s_axis_tready_o(s_axis_eth_rx_tready_o),
    .mif_req_valid_o(axis_rx_mif_req_valid),
    .mif_req_ready_i(mif_req_ready_i),
    .mif_req_write_o(axis_rx_mif_req_write),
    .mif_req_addr_o(axis_rx_mif_req_addr),
    .mif_req_wdata_o(axis_rx_mif_req_wdata),
    .mif_req_wstrb_o(axis_rx_mif_req_wstrb),
    .mif_req_burst_len_o(axis_rx_mif_req_burst_len),
    .mif_rsp_valid_i(mif_rsp_valid_i),
    .mif_rsp_ready_o(axis_rx_mif_rsp_ready),
    .mif_rsp_status_i(mif_rsp_status_i)
  );

  always_comb begin
    ingress_valid = stream_active ? stream_l1_req_valid : ctrl_l1_req_valid;
    ingress_request.write = stream_active ? stream_l1_req_write : ctrl_l1_req_write;
    ingress_request.addr = stream_active ? stream_l1_req_addr : ctrl_l1_req_addr;
    ingress_request.data = stream_active ? stream_l1_req_wdata : ctrl_l1_req_wdata;
    ingress_request.strobe = stream_active ? stream_l1_req_wstrb : ctrl_l1_req_wstrb;
    l1_copy_write_req_valid_o = ctrl_l1_copy_write_req_valid;
    l1_copy_write_req_addr_o = ctrl_l1_copy_write_req_addr;
    l1_copy_write_req_data_o = ctrl_l1_copy_write_req_data;
    l1_copy_write_req_strb_o = ctrl_l1_copy_write_req_strb;
    l1_copy_write_rsp_ready_o = ctrl_l1_copy_write_rsp_ready;
    l1_rsp_ready_o = stream_active ? stream_l1_rsp_ready : ctrl_l1_rsp_ready;
    if (axis_rx_active || axis_rx_start) begin
      mif_req_valid_o = axis_rx_mif_req_valid;
      mif_req_write_o = axis_rx_mif_req_write;
      mif_req_addr_o = axis_rx_mif_req_addr;
      mif_req_wdata_o = axis_rx_mif_req_wdata;
      mif_req_wstrb_o = axis_rx_mif_req_wstrb;
      mif_req_burst_len_o = axis_rx_mif_req_burst_len;
      mif_rsp_ready_o = axis_rx_mif_rsp_ready;
    end else begin
      mif_req_valid_o = stream_active ? ctrl_stream_prefetch_valid
                                      : ctrl_mif_req_valid;
      mif_req_write_o = stream_active ? 1'b0 : ctrl_mif_req_write;
      mif_req_addr_o = stream_active ? ctrl_stream_prefetch_addr
                                     : ctrl_mif_req_addr;
      mif_req_wdata_o = stream_active ? 64'd0 : ctrl_mif_req_wdata;
      mif_req_wstrb_o = stream_active ? 8'd0 : ctrl_mif_req_wstrb;
      mif_req_burst_len_o = stream_active
        ? ctrl_stream_prefetch_beats[7:0] - 8'd1 : ctrl_mif_req_burst_len;
      mif_rsp_ready_o = stream_active ? stream_mif_rsp_ready : ctrl_mif_rsp_ready;
    end
  end

  assign stream_prefetch_fire = stream_active &&
    ctrl_stream_prefetch_valid && mif_req_ready_i;

  always_comb begin
    task_ready_o = ctrl_task_ready && !axis_rx_active && !axis_rx_start;
    external_axis_ready_o = ctrl_task_ready && !stream_active &&
                             !axis_rx_active && !task_valid_i;
    external_axis_active_o = axis_rx_active;
    external_axis_done_o = axis_rx_done;
    external_axis_protocol_error_o = axis_rx_protocol_error;
    external_axis_bus_error_o = axis_rx_bus_error;
    external_axis_bus_error_status_o = axis_rx_bus_error_status;
    external_axis_fault_addr_o = axis_rx_fault_addr;
  end

  assign done_progress_o = ctrl_l1_copy_mode
    ? ctrl_l1_copy_progress : dp_progress;
endmodule
