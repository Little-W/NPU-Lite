// GROUP_REQUANT 的各类内存流地址与 beat 索引集中生成；模块不保存状态。
module npu_matrix_group_requant_address (
  input  npu_matrix_group_requant_address_pkg::npu_matrix_group_requant_address_req_t req_i,
  output npu_matrix_group_requant_address_pkg::npu_matrix_group_requant_address_rsp_t rsp_o
);
  import npu_matrix_group_requant_address_pkg::*;

  logic [2:0] state_stream_beat;
  logic [3:0] accum_shift_beat_count;
  logic [3:0] wide_stream_column;
  logic accum_meta_req_is_shift, accum_meta_rsp_is_shift;
  logic [3:0] accum_meta_req_index, accum_meta_rsp_index;

  always_comb begin
    rsp_o = '0;
    state_stream_beat = 3'd0;

    // Profile/状态、activation、scratch 各自使用独立递增 beat 计数。
    rsp_o.profile_stream_addr = req_i.profile_group_addr +
      ({15'd0, req_i.profile_req} << 3);
    rsp_o.profile_header_stream_addr = req_i.profile_addr +
      ({16'd0, req_i.profile_header_req} << 3);
    unique case (req_i.state_req)
      3'd0: state_stream_beat = 3'd0;
      3'd1: state_stream_beat = 3'd1;
      3'd2: state_stream_beat = 3'd3;
      3'd3: state_stream_beat = 3'd6;
      default: state_stream_beat = 3'd7;
    endcase
    rsp_o.state_stream_addr = req_i.state_addr +
      ({17'd0, state_stream_beat} << 3);
    rsp_o.scratch_stream_addr = req_i.output_addr +
      (req_i.double_scratch ? ({19'd0, req_i.group[0]} << 6) : 20'd0) +
      ({16'd0, req_i.scratch_req} << 3);
    rsp_o.activation_stream_addr = req_i.activation_addr +
      {7'd0, req_i.group, req_i.activation_req[3:0], 3'b000};

    // Compact-wide 每列一个 beat；legacy 格式保留低/高两拍符号扩展布局。
    rsp_o.wide_beat_count = req_i.compact_wide
      ? {1'b0, req_i.tile_columns} : {req_i.tile_columns, 1'b0};
    rsp_o.wide_stream_addr = req_i.wide_addr +
      ({14'd0, req_i.wide_req} << 3);
    wide_stream_column = req_i.compact_wide
      ? req_i.wide_req[3:0] : req_i.wide_req[4:1];
    rsp_o.final_wide_beat_count = req_i.compact_wide
      ? {1'b0, req_i.tile_columns} : {req_i.tile_columns, 1'b0};
    rsp_o.final_wide_rsp_column = req_i.compact_wide
      ? req_i.final_wide_rsp[3:0] : req_i.final_wide_rsp[4:1];
    rsp_o.final_wide_stream_addr = req_i.wide_addr +
      ({14'd0, req_i.final_wide_req} << 3);
    rsp_o.wide_read_column = req_i.state_is_wide
      ? wide_stream_column
      : req_i.state_is_final_wide
        ? rsp_o.final_wide_rsp_column : req_i.scale_read_column;

    // ACCUM 元数据流先写 packed shift，再写 tile summary，最后写 tile count。
    accum_shift_beat_count = req_i.tile_columns > 8 ? 4'd2 : 4'd1;
    rsp_o.accum_meta_beat_count = accum_shift_beat_count + 4'd5;
    accum_meta_req_is_shift = req_i.accum_meta_req < accum_shift_beat_count;
    accum_meta_rsp_is_shift = req_i.accum_meta_rsp < accum_shift_beat_count;
    accum_meta_req_index = req_i.accum_meta_req - accum_shift_beat_count;
    accum_meta_rsp_index = req_i.accum_meta_rsp - accum_shift_beat_count;
    rsp_o.accum_meta_req_addr = accum_meta_req_is_shift
      ? req_i.shift_addr + ({16'd0, req_i.accum_meta_req} << 3)
      : accum_meta_req_index < 4
        ? req_i.summary_addr + ({5'd0, req_i.tile_index[14:0]} << 5) +
          ({16'd0, accum_meta_req_index} << 3)
        : req_i.state_addr + 20'd48;
    rsp_o.accum_meta_rsp_addr = accum_meta_rsp_is_shift
      ? req_i.shift_addr + ({16'd0, req_i.accum_meta_rsp} << 3)
      : accum_meta_rsp_index < 4
        ? req_i.summary_addr + ({5'd0, req_i.tile_index[14:0]} << 5) +
          ({16'd0, accum_meta_rsp_index} << 3)
        : req_i.state_addr + 20'd48;
    rsp_o.accum_meta_req_data = accum_meta_req_is_shift
      ? (req_i.accum_meta_req == 0 ? req_i.shift_data0 : req_i.shift_data1)
      : accum_meta_req_index == 0
        ? {27'd0, req_i.tile_columns, 12'd0, req_i.tile_base}
        : accum_meta_req_index == 1 ? {56'd0, req_i.tile_shift}
        : accum_meta_req_index == 2 ? req_i.tile_max
        : accum_meta_req_index == 3 ? 64'd0
        : {req_i.reduce_count, req_i.tile_index + 1'b1};
    rsp_o.accum_meta_req_strobe = accum_meta_req_is_shift
      ? (req_i.accum_meta_req == 0 ? req_i.shift_strobe0 : req_i.shift_strobe1)
      : 8'hff;
  end
endmodule
