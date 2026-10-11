/* GROUP_REQUANT profile/state 响应校验及紧凑 profile 字段解包。 */
module npu_matrix_group_requant_profile_decode (
  input  logic        compact_i,
  input  logic [3:0]  header_index_i,
  input  logic [4:0]  entry_index_i,
  input  logic [4:0]  tile_columns_i,
  input  logic [7:0]  base_shift_i,
  input  logic [5:0]  group_count_i,
  input  logic [19:0] output_columns_i,
  input  logic [63:0] profile_bytes_i,
  input  logic [13:0] required_profile_bytes_i,
  input  logic [1:0]  phase_i,
  input  logic [2:0]  state_index_i,
  input  logic [14:0] total_tiles_i,
  input  logic [63:0] response_data_i,
  output logic        has_second_entry_o,
  output logic        entry_invalid_o,
  output logic        header_invalid_o,
  output logic        state_invalid_o,
  output logic [30:0] multiplier0_o,
  output logic [30:0] multiplier1_o,
  output logic [7:0]  shift0_o,
  output logic [7:0]  shift1_o,
  output logic [7:0]  zero0_o,
  output logic [7:0]  zero1_o
);
  localparam logic [31:0] GROUP_REQUANT_MAGIC = 32'h3452_514d;
  localparam logic [31:0] M4TS_MAGIC = 32'h5354_344d;

  logic [7:0] compact_shift0, compact_shift1;
  logic compact_entry0_invalid, compact_entry1_invalid;
  logic legacy_entry_invalid;

  // 64-bit 流式 profile 每拍可携带两个紧凑列参数；legacy 格式每拍广播一列。
  assign compact_shift0 = base_shift_i + {4'd0,response_data_i[31:28]};
  assign compact_shift1 = base_shift_i + {4'd0,response_data_i[63:60]};
  assign compact_entry0_invalid = response_data_i[23] ||
      compact_shift0 == 0 || compact_shift0 > 63;
  assign compact_entry1_invalid = response_data_i[55] ||
      compact_shift1 == 0 || compact_shift1 > 63;
  assign legacy_entry_invalid = response_data_i[31] ||
      !response_data_i[30] || response_data_i[6:0] != 7'd0 ||
      response_data_i[39:32] == 0 || response_data_i[39:32] > 63 ||
      $signed(response_data_i[47:40]) < -8 ||
      $signed(response_data_i[47:40]) > 7 || response_data_i[63:48] != 0;

  assign has_second_entry_o = {entry_index_i,1'b1} < {1'b0,tile_columns_i};
  assign entry_invalid_o = compact_i
      ? (compact_entry0_invalid ||
         (has_second_entry_o && compact_entry1_invalid))
      : legacy_entry_invalid;

  // Profile header 固定为 8 个 64-bit beat，严格核对格式、shape 与区域长度。
  always_comb begin
    header_invalid_o =
      (header_index_i == 0 &&
       (response_data_i[31:0] != GROUP_REQUANT_MAGIC ||
        (response_data_i[63:32] != 32'd2 &&
         response_data_i[63:32] != 32'd3))) ||
      (header_index_i == 1 &&
       (response_data_i[31:0] != 32'd128 ||
        response_data_i[63:32] != {26'd0,group_count_i})) ||
      (header_index_i == 2 &&
       (response_data_i[31:0] != {12'd0,output_columns_i} ||
        (compact_i
          ? (response_data_i[63:32] == 0 || response_data_i[63:32] > 63)
          : response_data_i[63:32] != 0))) ||
      (header_index_i == 3 &&
       (response_data_i[31:0] != 0 ||
        response_data_i[63:32] != (compact_i ? 32'd4 : 32'd8) ||
        profile_bytes_i < {50'd0,required_profile_bytes_i})) ||
      (header_index_i >= 4 && response_data_i != 0);

    state_invalid_o =
      (state_index_i == 0 &&
       (response_data_i[31:0] != M4TS_MAGIC ||
        response_data_i[63:32] != 32'd2)) ||
      (state_index_i == 1 &&
       ((response_data_i[31:0] & 32'd1) == 0 ||
        response_data_i[63:32] != {17'd0,total_tiles_i})) ||
      (state_index_i == 2 && phase_i != 2'd1 &&
       (response_data_i[31] || !response_data_i[30] ||
        response_data_i[6:0] != 7'd0 ||
        response_data_i[39:32] == 0 || response_data_i[39:32] > 63));
  end

  // 输出 multiplier 保持现有 31-bit Q31 ABI，紧凑格式只补齐省略的高低位。
  assign multiplier0_o = compact_i
      ? {1'b1,response_data_i[22:0],7'd0} : response_data_i[30:0];
  assign multiplier1_o = compact_i
      ? {1'b1,response_data_i[54:32],7'd0} : response_data_i[30:0];
  assign shift0_o = compact_i ? compact_shift0 : response_data_i[39:32];
  assign shift1_o = compact_i ? compact_shift1 : response_data_i[39:32];
  assign zero0_o = compact_i
      ? {{4{response_data_i[27]}},response_data_i[27:24]}
      : response_data_i[47:40];
  assign zero1_o = compact_i
      ? {{4{response_data_i[59]}},response_data_i[59:56]}
      : response_data_i[47:40];
endmodule
