/* MQR profile 首次读取与分组预取共用的寄存/格式展开。 */
module npu_matrix_direct_profile_store (
  input  logic clk_i,
  input  logic reset_n,
  /* 新任务开始时清空旧 profile，避免失败路径复用上次数据。 */
  input  logic clear_i,
  /* 首次读取的 profile 第 0/1 个 128-byte beat。 */
  input  logic param0_valid_i,
  input  logic param1_valid_i,
  /* AWQ 组间预取返回的一个有效 beat。 */
  input  logic prefetch_valid_i,
  /* profile ABI：compact 模式每次携带 16 项，普通模式分两拍。 */
  input  logic compact_i,
  input  logic ultra_compact_i,
  input  logic [1:0] prefetch_response_count_i,
  input  logic [2047:0] panel_data_i,
  output logic [511:0] header_o,
  output logic [63:0] entry_o [0:15]
);
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      header_o <= '0;
      for (integer entry = 0; entry < 16; entry++)
        entry_o[entry] <= 64'd0;
    end else if (clear_i) begin
      header_o <= '0;
      for (integer entry = 0; entry < 16; entry++)
        entry_o[entry] <= 64'd0;
    end else if (param0_valid_i || prefetch_valid_i) begin
      if (compact_i) begin
        for (integer entry = 0; entry < 16; entry++) begin
          if (ultra_compact_i)
            entry_o[entry] <= {
              16'd0,
              4'd0,
              panel_data_i[entry*32+26 +: 4],
              panel_data_i[entry*32+30 +: 2],
              (6'd23 + {2'd0, panel_data_i[entry*32+22 +: 4]}),
              1'b0,
              panel_data_i[entry*32 +: 22],
              9'd0
            };
          else
            entry_o[entry] <= panel_data_i[entry*64 +: 64];
        end
      end else if (param0_valid_i || prefetch_response_count_i == 2'd0) begin
        header_o <= panel_data_i[511:0];
        for (integer entry = 0; entry < 8; entry++)
          entry_o[entry] <= panel_data_i[(8+entry)*64 +: 64];
      end else begin
        for (integer entry = 0; entry < 8; entry++)
          entry_o[8+entry] <= panel_data_i[entry*64 +: 64];
      end
    end else if (param1_valid_i) begin
      for (integer entry = 0; entry < 8; entry++)
        entry_o[8+entry] <= panel_data_i[entry*64 +: 64];
    end
  end
endmodule
