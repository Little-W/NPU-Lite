`timescale 1ns/1ps

module tb_npu_matrix_group_requant_desc_decode;
  logic [2047:0] desc;
  logic valid;
  logic v2;
  logic compact_wide;
  logic [1:0] phase;
  logic first;
  logic last;
  logic [31:0] rows, n, k, tile_base, tile_cols, total_tiles;
  logic [20:0] source_addr, weights_addr, profile_addr, output_addr;
  logic [20:0] activation_addr, wide_addr, common_shift_addr, bias_addr;
  logic [20:0] output_scale_addr, state_addr, summary_addr;
  logic [63:0] source_bytes, weights_bytes, profile_bytes, output_bytes;
  logic [63:0] activation_bytes, wide_bytes;
  logic [31:0] state_bytes, summary_bytes, summary_stride;

  npu_matrix_group_requant_desc_decode dut (
    .desc_i(desc), .valid_o(valid), .v2_o(v2),
    .compact_wide_o(compact_wide),
    .phase_o(phase),
    .first_o(first), .last_o(last), .rows_o(rows), .n_o(n), .k_o(k),
    .tile_base_o(tile_base), .tile_cols_o(tile_cols),
    .total_tiles_o(total_tiles), .source_addr_o(source_addr),
    .weights_addr_o(weights_addr), .profile_addr_o(profile_addr),
    .output_addr_o(output_addr), .activation_addr_o(activation_addr),
    .wide_addr_o(wide_addr), .common_shift_addr_o(common_shift_addr),
    .bias_addr_o(bias_addr), .output_scale_addr_o(output_scale_addr),
    .state_addr_o(state_addr), .summary_addr_o(summary_addr),
    .source_bytes_o(source_bytes), .weights_bytes_o(weights_bytes),
    .profile_bytes_o(profile_bytes), .output_bytes_o(output_bytes),
    .activation_bytes_o(activation_bytes), .wide_bytes_o(wide_bytes),
    .state_bytes_o(state_bytes), .summary_bytes_o(summary_bytes),
    .summary_stride_o(summary_stride)
  );

  task automatic put64(input integer byte_offset, input logic [63:0] value);
    desc[byte_offset*8 +: 64] = value;
  endtask
  task automatic put32(input integer byte_offset, input logic [31:0] value);
    desc[byte_offset*8 +: 32] = value;
  endtask
  task automatic check_valid(input logic expected, input [255:0] label);
    begin
      #1;
      if (valid != expected)
        $fatal(1, "GROUP_REQUANT descriptor %0s valid=%0b expected=%0b rows=%0d batch=%0b ranges=%0b phase=%0b common=%0d wide=%0d state=%0d summary=%0d scale=%0d source=%0d act=%0d",
          label, valid, expected, rows, dut.batch_regions_valid,
          dut.l1_ranges_valid, dut.phase_regions_valid, dut.common_shift_bytes,
          wide_bytes, state_bytes, summary_bytes, dut.output_scale_bytes,
          source_bytes, activation_bytes);
    end
  endtask

  initial begin
    desc = '0;
    desc[7:0] = 8'd2;
    desc[15:8] = 8'd2;
    desc[31:16] = 16'd256;
    put32(56, 32'h0000_10c2);
    put64(8, 64'h0000_0000_0000_1000);
    put64(16, 64'h0000_0000_0000_2000);
    put64(24, 64'h0000_0000_0000_3000);
    put64(32, 64'h0000_0000_0000_4000);
    put64(40, 64'h0000_0000_0000_5000);
    put64(48, 64'h0000_0000_0000_6000);
    put64(144, 64'h0000_0000_0000_7000);
    put64(152, 64'd0);
    put64(160, 64'h0000_0000_0000_7200);
    put32(64, 32'd1);
    put32(68, 32'd17);
    put32(72, 32'd256);
    put32(80, 32'd0);
    put32(84, 32'd16);
    put32(88, 32'd1);
    put32(92, 32'd1);
    put64(96, 64'd1024);
    put64(104, 64'd2048);
    put64(112, 64'd320);
    put64(120, 64'd64);
    put64(128, 64'd256);
    put64(136, 64'd256);
    put64(184, 64'h0000_0000_0000_8000);
    put32(192, 32'd64);
    put32(196, 32'd2);
    put64(200, 64'h0000_0000_0000_8100);
    put32(208, 32'd64);
    put32(212, 32'd32);
    put32(168, 32'd16);
    put32(172, 32'd0);
    put32(176, 32'd4);
    put32(180, 32'd0);
    desc[216*8 +: 8] = 8'd0;
    check_valid(1'b1, "v2_l1_accum");
    if (!v2 || phase != 2'd1 || !first || last || n != 17 || k != 256 ||
        total_tiles != 2 || state_addr != 21'h08000 || summary_addr != 21'h08100)
      $fatal(1, "GROUP_REQUANT v2 fields v2=%0b phase=%0d first=%0b last=%0b n=%0d k=%0d tiles=%0d state=%05x summary=%05x",
             v2, phase, first, last, n, k, total_tiles, state_addr, summary_addr);
    desc[32 +: 1] = 1'b1;
    check_valid(1'b0, "ddr_operand_rejected");
    desc[32 +: 1] = 1'b0;
    desc[7:0] = 8'd3;
    put64(136, 64'd128);
    check_valid(1'b1, "v3_compact_wide");
    if (v2 || !compact_wide)
      $fatal(1, "GROUP_REQUANT v3 version decode v2=%0b compact=%0b",
             v2, compact_wide);
    put64(136, 64'd127);
    check_valid(1'b0, "v3_compact_wide_short");
    put64(136, 64'd272);
    desc[7:0] = 8'd4;
    put32(64, 32'd2);
    put64(96, 64'd2048);
    put64(128, 64'd512);
    put64(136, 64'd272);
    put64(144, 64'd48);
    put32(168, 32'd48);
    put64(160, 64'h0000_0000_0000_7200);
    put32(176, 32'd8);
    put32(192, 32'd128);
    put32(208, 32'd128);
    check_valid(1'b1, "v4_two_row_compact_wide");
    if (!compact_wide || rows != 2)
      $fatal(1, "GROUP_REQUANT v4 rows decode compact=%0b rows=%0d",
             compact_wide, rows);
    put64(136, 64'd263);
    check_valid(1'b0, "v4_short_wide_rows_rejected");
    // 四行N=19的最后3列：指针已偏移16列，region为last-row offset+tail。
    put32(64,32'd4);put32(68,32'd19);put32(80,32'd16);put32(84,32'd3);
    put32(88,32'd3);put32(92,32'd2);
    put64(96,64'd4096);put64(128,64'd1024);
    put64(136,64'd480);put32(168,32'd75);put64(120,64'd126);
    put32(192,32'd256);put32(208,32'd256);put32(176,32'd16);
    check_valid(1'b1,"v4_last_tile_exact_regions");
    put64(136,64'd479);check_valid(1'b0,"v4_last_tile_short_wide");put64(136,64'd480);
    put32(168,32'd74);check_valid(1'b0,"v4_last_tile_short_shift");put32(168,32'd75);
    put64(120,64'd125);check_valid(1'b0,"v4_last_tile_short_output");put64(120,64'd126);
    put32(176,32'd15);check_valid(1'b0,"v4_four_row_short_scale");put32(176,32'd16);
    put32(68,32'd17);put32(80,32'd0);put32(84,32'd16);
    put32(88,32'd1);put32(92,32'd1);put64(120,64'd64);
    desc[7:0] = 8'd2;
    put32(64, 32'd1);
    put64(96, 64'd1024);
    put64(128, 64'd256);
    put64(144, 64'd16);
    put64(160, 64'h0000_0000_0000_7200);
    put32(176, 32'd4);
    put32(192, 32'd64);
    put32(208, 32'd64);
    put64(136, 64'd256);
    put64(144, 64'h0000_0000_0000_7001);
    check_valid(1'b0, "unaligned_common_shift_rejected");
    put64(144, 64'h0000_0000_0000_7000);
    check_valid(1'b1, "aligned_common_shift_accepted");
    put64(8, 64'h0000_0000_001f_fc00);
    check_valid(1'b1, "l1_range_exact_end_accepted");
    put64(8, 64'h0000_0000_001f_fc01);
    check_valid(1'b0, "l1_range_past_end_rejected");
    put64(8, 64'h0000_0000_0000_1000);
    put64(96, 64'h0000_0001_0000_0400);
    check_valid(1'b0, "l1_range_nonzero_length_high_bits_rejected");
    put64(96, 64'd1024);
    put64(8, 64'h0000_0000_0000_1000);
    put32(88, 32'd0);
    check_valid(1'b0, "prep_rejected");
    put32(88, 32'd4);
    check_valid(1'b0, "invalid_phase_rejected");
    $display("PASS: GROUP_REQUANT v2/v3/v4 descriptor decode and L1 boundary");
    $finish;
  end
endmodule
