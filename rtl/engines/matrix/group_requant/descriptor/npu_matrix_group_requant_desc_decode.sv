/* Descriptor decoder for MATRIX_GROUP_REQUANT_GEMM (external command field 48).
 *
 * GROUP_REQUANT v2 deliberately uses only L1 addresses at the Matrix boundary.  A
 * compiler-generated DMA command stages W4/profile/state/summary/wide tiles
 * between DDR and the addresses decoded here.  Keeping that boundary explicit
 * avoids adding an unarbitrated DDR master to the Matrix engine.
 */
module npu_matrix_group_requant_desc_decode (
  input  logic [2047:0] desc_i,
  output logic          valid_o,
  output logic          v2_o,
  output logic          compact_wide_o,
  output logic [1:0]    phase_o,
  output logic          first_o,
  output logic          last_o,
  output logic [31:0]   rows_o,
  output logic [31:0]   n_o,
  output logic [31:0]   k_o,
  output logic [31:0]   tile_base_o,
  output logic [31:0]   tile_cols_o,
  output logic [31:0]   total_tiles_o,
  output logic [20:0]   source_addr_o,
  output logic [20:0]   weights_addr_o,
  output logic [20:0]   profile_addr_o,
  output logic [20:0]   output_addr_o,
  output logic [20:0]   activation_addr_o,
  output logic [20:0]   wide_addr_o,
  output logic [20:0]   common_shift_addr_o,
  output logic [20:0]   bias_addr_o,
  output logic [20:0]   output_scale_addr_o,
  output logic [20:0]   state_addr_o,
  output logic [20:0]   summary_addr_o,
  output logic [63:0]   source_bytes_o,
  output logic [63:0]   weights_bytes_o,
  output logic [63:0]   profile_bytes_o,
  output logic [63:0]   output_bytes_o,
  output logic [63:0]   activation_bytes_o,
  output logic [63:0]   wide_bytes_o,
  output logic [31:0]   state_bytes_o,
  output logic [31:0]   summary_bytes_o,
  output logic [31:0]   summary_stride_o
);
  localparam logic [7:0] NPU_ENGINE_MATRIX = 8'd2;
  localparam logic [31:0] NPU_GROUP_REQUANT_STATE_BYTES = 32'd64;
  /* base/cols (8), shift/phase/reserved (8), exact max magnitude (128 b). */
  localparam logic [31:0] NPU_GROUP_REQUANT_SUMMARY_BYTES = 32'd32;

  logic [7:0] version;
  logic [7:0] engine;
  logic [15:0] descriptor_bytes;
  logic [31:0] op_flags;
  logic [31:0] phase_flags;
  logic [31:0] numeric_cfg;
  logic [31:0] extra_spaces;
  logic [31:0] common_shift_bytes;
  logic [31:0] bias_bytes;
  logic [31:0] output_scale_bytes;
  logic phase_regions_valid;
  logic operands_in_l1;
  logic l1_ranges_valid;
  logic reserved_zero;
  logic [5:0] group_count;
  logic [15:0] weights_min_bytes;
  logic [15:0] profile_min_bytes;
  logic [9:0] wide_min_bytes;
  logic tiled_version;
  logic [5:0] output_min_bytes;
  logic [31:0] expected_tiles;
  logic [36:0] summary_min_bytes;
  logic batch_version;
  logic [22:0] source_batch_min_bytes;
  logic [22:0] activation_batch_min_bytes;
  logic [22:0] shift_batch_min_bytes;
  logic [22:0] wide_batch_min_bytes;
  logic [22:0] state_batch_min_bytes;
  logic [22:0] summary_batch_min_bytes;
  logic batch_regions_valid;

  function automatic logic [22:0] rows_multiply(
    input logic [20:0] value,
    input logic [31:0] rows
  );
    begin
      case (rows[2:0])
        3'd1: rows_multiply = {2'b0, value};
        3'd2: rows_multiply = {1'b0, value, 1'b0};
        3'd3: rows_multiply = {1'b0, value, 1'b0} + {2'b0, value};
        3'd4: rows_multiply = {value, 2'b0};
        default: rows_multiply = 23'd0;
      endcase
    end
  endfunction

  function automatic logic l1_range_valid(
    input logic [63:0] address,
    input logic [63:0] bytes
  );
    logic [21:0] end_address;
    begin
      /* The Matrix-visible L1 address space is exactly 20 bits.  Reject
       * nonzero upper bits first, then do the bounds sum at 21 bits.  This is
       * equivalent to the former 65-bit add/compare without building a wide
       * carry chain for address bits that can never be valid. */
      end_address = {1'b0, address[20:0]} + {1'b0, bytes[20:0]};
      l1_range_valid = address[63:21] == 44'd0 &&
        bytes[63:21] == 44'd0 && bytes[20:0] != 21'd0 &&
        (!end_address[21] || end_address[20:0] == 20'd0);
    end
  endfunction

  always @* begin
    version = desc_i[7:0];
    engine = desc_i[15:8];
    descriptor_bytes = desc_i[31:16];
    op_flags = desc_i[63:32];
    rows_o = desc_i[32'h40*8 +: 32];
    n_o = desc_i[32'h44*8 +: 32];
    k_o = desc_i[32'h48*8 +: 32];
    tile_base_o = desc_i[32'h50*8 +: 32];
    tile_cols_o = desc_i[32'h54*8 +: 32];
    phase_o = desc_i[32'h58*8 +: 2];
    phase_flags = desc_i[32'h5c*8 +: 32];
    first_o = phase_flags[0];
    last_o = phase_flags[1];
    source_addr_o = desc_i[32'h08*8 +: 21];
    weights_addr_o = desc_i[32'h10*8 +: 21];
    profile_addr_o = desc_i[32'h18*8 +: 21];
    output_addr_o = desc_i[32'h20*8 +: 21];
    activation_addr_o = desc_i[32'h28*8 +: 21];
    wide_addr_o = desc_i[32'h30*8 +: 21];
    common_shift_addr_o = desc_i[32'h90*8 +: 21];
    bias_addr_o = desc_i[32'h98*8 +: 21];
    output_scale_addr_o = desc_i[32'ha0*8 +: 21];
    state_addr_o = desc_i[32'hb8*8 +: 21];
    summary_addr_o = desc_i[32'hc8*8 +: 21];
    source_bytes_o = desc_i[32'h60*8 +: 64];
    weights_bytes_o = desc_i[32'h68*8 +: 64];
    profile_bytes_o = desc_i[32'h70*8 +: 64];
    output_bytes_o = desc_i[32'h78*8 +: 64];
    activation_bytes_o = desc_i[32'h80*8 +: 64];
    wide_bytes_o = desc_i[32'h88*8 +: 64];
    state_bytes_o = desc_i[32'hc0*8 +: 32];
    total_tiles_o = desc_i[32'hc4*8 +: 32];
    summary_bytes_o = desc_i[32'hd0*8 +: 32];
    summary_stride_o = desc_i[32'hd4*8 +: 32];
    numeric_cfg = desc_i[32'h38*8 +: 32];
    common_shift_bytes = desc_i[32'ha8*8 +: 32];
    bias_bytes = desc_i[32'hac*8 +: 32];
    output_scale_bytes = desc_i[32'hb0*8 +: 32];
    extra_spaces = desc_i[32'hb4*8 +: 32];
    group_count = k_o[12:7];
    weights_min_bytes = {group_count,10'd0};
    /* The profile header selects legacy 8-byte or compact 4-byte entries.
     * The controller performs the exact post-header bound check. */
    profile_min_bytes = 16'd64+
      (({5'd0,group_count}*
        {6'd0,((tile_cols_o[4:0]+5'd1)>>1)}) << 3);
    wide_min_bytes = (version == 8'd3 || version == 8'd4)
      ? {tile_cols_o[6:0],3'd0}
      : {tile_cols_o[5:0],4'd0};
    output_min_bytes = {tile_cols_o[4:0],1'b0};
    expected_tiles = (n_o+32'd15) >> 4;
    summary_min_bytes = {total_tiles_o,5'd0};
    batch_version = version == 8'd4;
    source_batch_min_bytes = rows_multiply(
      {5'd0,((({2'd0,k_o[12:0]}<<2)+15'd7) & 15'h7ff8)}, rows_o);
    activation_batch_min_bytes = rows_multiply(
      {7'd0,((k_o[12:0]+13'd7)&13'h1ff8)}, rows_o);
    // 指针已指向本tile首列，只要求覆盖最后一行的有效列，不重复要求完整N列尾部。
    shift_batch_min_bytes = rows_multiply(
      {1'd0,((n_o[18:0]+19'd7)&19'h7fff8)}, rows_o-32'd1)+{18'd0,tile_cols_o[4:0]};
    wide_batch_min_bytes = rows_multiply({n_o[16:0],3'b000}, rows_o-32'd1)+
      {15'd0,tile_cols_o[4:0],3'b000};
    state_batch_min_bytes = rows_multiply(20'd64, rows_o);
    summary_batch_min_bytes = rows_multiply(
      summary_min_bytes[20:0], rows_o);
    batch_regions_valid =
      (!batch_version && rows_o == 32'd1) ||
      (batch_version && rows_o >= 2 && rows_o <= 4 &&
       n_o[31:17] == 0 &&
       source_bytes_o[63:21] == 0 &&
       {2'd0,source_bytes_o[20:0]} >= source_batch_min_bytes &&
       activation_bytes_o[63:21] == 0 &&
       {2'd0,activation_bytes_o[20:0]} >= activation_batch_min_bytes &&
       common_shift_bytes[31:21] == 0 &&
       {2'd0,common_shift_bytes[20:0]} >= shift_batch_min_bytes &&
       wide_bytes_o[63:21] == 0 &&
       {2'd0,wide_bytes_o[20:0]} >= wide_batch_min_bytes &&
       state_bytes_o[31:21] == 0 &&
       {2'd0,state_bytes_o[20:0]} >= state_batch_min_bytes &&
       summary_bytes_o[31:21] == 0 && summary_min_bytes[36:21] == 0 &&
       {2'd0,summary_bytes_o[20:0]} >= summary_batch_min_bytes &&
       output_scale_bytes[31:21] == 0 &&
       {2'd0,output_scale_bytes[20:0]} >= {18'd0,rows_o[2:0],2'b00});
    if (batch_version && phase_o == 2'd3)
      batch_regions_valid = batch_regions_valid &&
        output_bytes_o[63:21] == 0 &&
        {2'd0,output_bytes_o[20:0]} >= rows_multiply(
          {1'd0,((n_o[18:0]*19'd2+19'd7)&19'h7fff8)}, rows_o-32'd1)+
            {17'd0,tile_cols_o[4:0],1'b0};
    v2_o = version == 8'd2;
    compact_wide_o = version == 8'd3 || version == 8'd4;
    tiled_version = v2_o || compact_wide_o || batch_version;
    /* Descriptor v2 reserves every byte outside the frozen map.  Checking
     * these fields makes unknown ABI extensions fail closed and keeps unused
     * descriptor bits from masking a layout error. */
    reserved_zero = desc_i[2047:1728] == '0 &&
      desc_i[32'h4c*8 +: 32] == 0;
    operands_in_l1 = op_flags == 0 && extra_spaces == 0;
    l1_ranges_valid =
      l1_range_valid(desc_i[32'h08*8 +: 64], source_bytes_o) &&
      l1_range_valid(desc_i[32'h10*8 +: 64], weights_bytes_o) &&
      l1_range_valid(desc_i[32'h18*8 +: 64], profile_bytes_o) &&
      l1_range_valid(desc_i[32'h20*8 +: 64], output_bytes_o) &&
      l1_range_valid(desc_i[32'h28*8 +: 64], activation_bytes_o) &&
      l1_range_valid(desc_i[32'h30*8 +: 64], wide_bytes_o) &&
      l1_range_valid(desc_i[32'h90*8 +: 64],
                     {32'd0, common_shift_bytes}) &&
      l1_range_valid(desc_i[32'ha0*8 +: 64],
                     {32'd0, output_scale_bytes}) &&
      l1_range_valid(desc_i[32'hb8*8 +: 64], {32'd0, state_bytes_o}) &&
      l1_range_valid(desc_i[32'hc8*8 +: 64], {32'd0, summary_bytes_o});
    phase_regions_valid =
      (phase_o == 2'd1 &&
      activation_bytes_o >= {32'd0, k_o} &&
      weights_bytes_o >= {48'd0,weights_min_bytes} &&
      profile_bytes_o >= {48'd0,profile_min_bytes} &&
       wide_bytes_o >= {54'd0,wide_min_bytes} &&
       common_shift_bytes >= tile_cols_o) ||
      (phase_o == 2'd2 && output_scale_bytes >= 4) ||
      (phase_o == 2'd3 && output_bytes_o >= {58'd0,output_min_bytes} &&
       wide_bytes_o >= {54'd0,wide_min_bytes} &&
       common_shift_bytes >= tile_cols_o);
    valid_o = engine == NPU_ENGINE_MATRIX && descriptor_bytes == 16'd256 &&
      tiled_version && operands_in_l1 && l1_ranges_valid &&
      phase_regions_valid &&
      numeric_cfg == 32'h0000_10c2 &&
      batch_regions_valid &&
      n_o != 0 && k_o >= 256 && k_o <= 4864 && k_o[6:0] == 7'd0 &&
      phase_o >= 2'd1 && phase_flags[31:2] == 30'd0 &&
      total_tiles_o == expected_tiles &&
      tile_cols_o != 0 && tile_cols_o <= 32'd16 && tile_base_o[3:0] == 0 &&
      tile_base_o < n_o && tile_cols_o <= n_o - tile_base_o &&
      common_shift_addr_o[2:0] == 3'd0 &&
      desc_i[32'h98*8 +: 64] == 0 && bias_bytes == 0 &&
      state_bytes_o >= NPU_GROUP_REQUANT_STATE_BYTES &&
      summary_stride_o == NPU_GROUP_REQUANT_SUMMARY_BYTES &&
      {5'd0,summary_bytes_o} >= summary_min_bytes &&
      reserved_zero;
  end
endmodule
