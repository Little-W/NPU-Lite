/* Direct Array 面板端口与标量 L1 端口的组合请求/响应路由。 */
module npu_matrix_direct_l1_interface (
  input  npu_matrix_direct_array_pkg::direct_state_t state_i,
  input  logic compact_a_i,
  input  logic compact_c_i,
  input  logic accumulate_c_i,
  input  logic requant_enable_i,
  input  logic awq_grouped_requant_i,
  input  logic awq_group_intermediate_i,
  input  logic use_a_cache_i,
  input  logic request_more_panel_i,
  input  logic a_cache_panel_credit_i,
  input  logic quant_profile_prefetch_active_i,
  input  logic a_cache_quant_prefetch_active_i,
  input  logic [1:0] dtype_i,
  input  logic [20:0] a_panel_addr_i,
  input  logic [20:0] a_tile_base_i,
  input  logic [20:0] b_tile_base_i,
  input  logic [20:0] c_tile_base_i,
  input  logic [20:0] requant_addr_i,
  input  logic [19:0] awq_profile_record_bytes_i,
  input  logic [14:0] group_count_i,
  input  logic [14:0] request_group_i,
  input  logic [2:0] output_pair_i,
  input  logic [3:0] accum_request_count_i,
  input  logic [9:0] a_cache_request_count_i,
  input  logic [8:0] a_cache_response_count_i,
  input  logic [1:0] quant_profile_prefetch_request_count_i,
  input  logic [1:0] quant_profile_prefetch_beats_i,
  input  logic [2:0] quant_chunk_i,
  input  logic [6:0] partial_block_i,
  input  logic q4_block_partials_i,
  input  logic q6_block_partials_i,
  input  logic [63:0] quant_chunk_data_i,
  input  logic [511:0] output_low_i,
  input  logic [511:0] output_high_i,
  input  logic panel_req_ready_i,
  input  logic a_cache_read_ready_i,
  input  logic panel_rsp_valid_i,
  input  logic [2:0] panel_rsp_status_i,
  input  logic operand_load_ready_i,
  input  logic accum_load_ready_i,
  input  logic l1_rsp_valid_i,
  input  logic [2:0] l1_rsp_status_i,
  input  logic [63:0] l1_rsp_rdata_i,
  input  logic [63:0] output_word_i,
  // 只门控新的结果请求；已接受的写响应保持独立接收。
  input logic output_data_ready_i,
  output logic panel_req_valid_o,
  output logic panel_req_write_o,
  output logic panel_req_b_only_o,
  output logic panel_req_compact_a_o,
  output logic [1:0] panel_req_dtype_o,
  output logic [20:0] panel_req_a_base_o,
  output logic [20:0] panel_req_b_base_o,
  output logic [20:0] panel_req_c_base_o,
  output logic [14:0] panel_req_group_o,
  output logic [2:0] panel_req_pair_o,
  output logic [1023:0] panel_req_wdata_o,
  output logic panel_rsp_ready_o,
  output logic operand_load_valid_o,
  output logic l1_req_valid_o,
  output logic l1_req_write_o,
  output logic [20:0] l1_req_addr_o,
  output logic [63:0] l1_req_wdata_o,
  output logic [7:0] l1_req_wstrb_o,
  output logic l1_rsp_ready_o,
  output logic a_cache_write_valid_o,
  output logic [8:0] a_cache_write_index_o,
  output logic [63:0] a_cache_write_data_o,
  output logic a_cache_read_valid_o,
  output logic [8:0] a_cache_read_index_o,
  output logic a_cache_profile_prefetch_o,
  output logic a_cache_load_active_o,
  output logic [20:0] a_cache_load_base_o
);
  import npu_engine_pkg::*;
  import npu_matrix_direct_array_pkg::*;

  wire panel_response_error = panel_rsp_status_i != 3'd0;
  wire compact_c_load_request = compact_c_i &&
    ((state_i == ST_TILE_SETUP && accumulate_c_i) ||
     (state_i == ST_ACCUM_LOAD && accum_request_count_i < 4'd8));
  wire compact_c_store_request = compact_c_i &&
    state_i == ST_OUT_STORE && !requant_enable_i && output_data_ready_i;
  wire quant_c_store_request = requant_enable_i &&
    state_i == ST_QUANT_STORE && !awq_group_intermediate_i;
  wire a_cache_quant_prefetch_active = a_cache_quant_prefetch_active_i;
  assign a_cache_profile_prefetch_o = use_a_cache_i && awq_grouped_requant_i &&
    (state_i == ST_PARAM_REQ0 || state_i == ST_PARAM_WAIT0 ||
     state_i == ST_PARAM_REQ1 || state_i == ST_PARAM_WAIT1 ||
     state_i == ST_PARAM_CHECK || a_cache_quant_prefetch_active);
  assign a_cache_load_active_o = state_i == ST_A_CACHE_REQ ||
    a_cache_profile_prefetch_o;
  assign a_cache_load_base_o = a_cache_quant_prefetch_active
    ? a_tile_base_i + 20'd128 : a_tile_base_i;

  for (genvar row = 0; row < 16; row++) begin : g_output_wdata
    assign panel_req_wdata_o[row*64 +: 64] = {
      output_high_i[row*32 +: 32], output_low_i[row*32 +: 32]
    };
  end

  always_comb begin
    panel_req_valid_o = 1'b0;
    panel_req_write_o = 1'b0;
    panel_req_b_only_o = 1'b0;
    panel_req_compact_a_o = compact_a_i;
    panel_req_dtype_o = dtype_i;
    panel_req_a_base_o = compact_a_i ? a_panel_addr_i : a_tile_base_i;
    panel_req_b_base_o = b_tile_base_i;
    panel_req_c_base_o = c_tile_base_i;
    panel_req_group_o = request_group_i;
    panel_req_pair_o = output_pair_i;
    panel_rsp_ready_o = 1'b0;
    operand_load_valid_o = 1'b0;

    if (state_i == ST_PARAM_REQ0 || state_i == ST_PARAM_REQ1) begin
      panel_req_valid_o = 1'b1;
      panel_req_dtype_o = NPU_DTYPE_INT32;
      panel_req_c_base_o = requant_addr_i;
      panel_req_pair_o = state_i == ST_PARAM_REQ0 ? 3'd0 : 3'd1;
    end
    if (state_i == ST_PARAM_WAIT0 || state_i == ST_PARAM_WAIT1)
      panel_rsp_ready_o = 1'b1;

    /* 下一 AWQ profile 仅在当前中间组的量化尾段预取，避免越过组边界。 */
    if (quant_profile_prefetch_active_i) begin
      panel_rsp_ready_o = 1'b1;
      if (quant_profile_prefetch_request_count_i <
          quant_profile_prefetch_beats_i) begin
        panel_req_valid_o = 1'b1;
        panel_req_dtype_o = NPU_DTYPE_INT32;
        panel_req_c_base_o = requant_addr_i + awq_profile_record_bytes_i;
        panel_req_pair_o = {2'd0, quant_profile_prefetch_request_count_i[0]};
      end
    end

    if (state_i == ST_TILE_SETUP && accumulate_c_i && !compact_c_i) begin
      panel_req_valid_o = 1'b1;
      panel_req_dtype_o = NPU_DTYPE_INT32;
      panel_req_pair_o = 3'd0;
    end else if ((state_i == ST_TILE_SETUP && !accumulate_c_i &&
                  !use_a_cache_i) || state_i == ST_PANEL_PRIME ||
        ((state_i == ST_PANEL_WAIT || state_i == ST_COMPUTE) &&
         request_more_panel_i && (!use_a_cache_i || a_cache_panel_credit_i))) begin
      panel_req_valid_o = 1'b1;
      panel_req_b_only_o = use_a_cache_i;
    end

    if (state_i == ST_ACCUM_LOAD && !compact_c_i) begin
      if (accum_request_count_i < 4'd8) begin
        panel_req_valid_o = 1'b1;
        panel_req_dtype_o = NPU_DTYPE_INT32;
        panel_req_pair_o = accum_request_count_i[2:0];
      end
      panel_rsp_ready_o = accum_load_ready_i;
    end

    if (state_i == ST_PANEL_WAIT || state_i == ST_COMPUTE ||
        state_i == ST_COMPUTE_DRAIN) begin
      panel_rsp_ready_o = operand_load_ready_i;
      operand_load_valid_o = panel_rsp_valid_i && panel_rsp_ready_o &&
                             !panel_response_error;
    end
    if (state_i == ST_OUT_STORE && !compact_c_i) begin
      panel_req_valid_o = output_data_ready_i;
      panel_req_write_o = 1'b1;
      panel_rsp_ready_o = panel_rsp_valid_i;
    end else if (state_i == ST_OUT_WAIT && !compact_c_i) begin
      panel_rsp_ready_o = panel_rsp_valid_i;
    end
    /* B-only 与缓存 A 读取成对接收，先预留同步 RAM 的响应入口。 */
    if (panel_req_b_only_o && !a_cache_read_ready_i)
      panel_req_valid_o = 1'b0;
  end

  assign l1_req_valid_o =
    (a_cache_load_active_o &&
     {5'd0, a_cache_request_count_i} < group_count_i) ||
    compact_c_load_request || compact_c_store_request || quant_c_store_request;
  assign l1_req_write_o = compact_c_store_request || quant_c_store_request;
  assign l1_req_addr_o = quant_c_store_request
    ? c_tile_base_i + {14'd0, quant_chunk_i, 3'd0}
    : a_cache_load_active_o
    ? a_cache_load_base_o + (compact_a_i
        ? {7'd0, a_cache_request_count_i, 3'd0}
        : {3'd0, a_cache_request_count_i, 7'd0})
    : c_tile_base_i + ((q4_block_partials_i || q6_block_partials_i)
        ? {7'd0, partial_block_i, 6'd0} : 20'd0) +
      (compact_c_store_request ? {14'd0, output_pair_i, 3'd0}
        : {13'd0, accum_request_count_i, 3'd0});
  assign l1_req_wdata_o = quant_c_store_request
    ? quant_chunk_data_i[63:0] : output_word_i;
  assign l1_req_wstrb_o = compact_c_store_request || quant_c_store_request
    ? 8'hff : 8'd0;
  assign l1_rsp_ready_o = a_cache_load_active_o ||
    (compact_c_i && state_i == ST_ACCUM_LOAD &&
     (requant_enable_i || accum_load_ready_i)) ||
    (compact_c_i && (state_i == ST_OUT_STORE || state_i == ST_OUT_WAIT)) ||
    state_i == ST_QUANT_WAIT;
  assign a_cache_write_valid_o = a_cache_load_active_o && l1_rsp_valid_i &&
    l1_rsp_ready_o && l1_rsp_status_i == 3'd0;
  assign a_cache_write_index_o = a_cache_response_count_i[8:0];
  assign a_cache_write_data_o = l1_rsp_rdata_i;
  assign a_cache_read_valid_o = panel_req_valid_o && panel_req_ready_i &&
    panel_req_b_only_o && !panel_req_write_o;
  assign a_cache_read_index_o = request_group_i[8:0];
endmodule
