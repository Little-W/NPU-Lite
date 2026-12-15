module npu_matrix_group_requant_context (
  input  wire clk_i,
  input  wire reset_n,
  input  wire task_fire_i,
  input  wire batch_advance_i,
  input  wire check_state_i,
  input  wire [2047:0] desc_i,
  output wire npu_matrix_group_requant_context_pkg::npu_matrix_group_requant_context_t context_o
);
  npu_matrix_group_requant_context_pkg::npu_matrix_group_requant_context_t context_q;
  // batch 行跨度只供本寄存器模块推进基址，属于私有状态，不从上下文接口导出。
  logic [20:0] batch_activation_stride_q;
  logic [20:0] batch_output_stride_q;
  logic [20:0] batch_wide_stride_q;
  logic [20:0] batch_shift_stride_q;
  logic [20:0] batch_summary_stride_q;

  // 任务握手时一次性捕获静态字段；batch_advance 只推进可变行基址。
  // CHECK 周期预计算 stride，后续请求地址路径不再包含乘法。
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      context_q <= '0;
      batch_activation_stride_q <= '0;
      batch_output_stride_q <= '0;
      batch_wide_stride_q <= '0;
      batch_shift_stride_q <= '0;
      batch_summary_stride_q <= '0;
    end else if (task_fire_i) begin
      context_q.desc_first <= desc_i[32'h5c*8];
      context_q.desc_last <= desc_i[32'h5c*8+1];
      context_q.desc_compact_wide <= desc_i[7:0] == 8'd3 || desc_i[7:0] == 8'd4;
      context_q.desc_phase <= desc_i[32'h58*8 +: 2];
      context_q.desc_rows <= desc_i[32'h40*8 +: 3];
      context_q.desc_n <= desc_i[32'h44*8 +: 20];
      context_q.desc_k <= desc_i[32'h48*8 +: 13];
      context_q.desc_tile_base <= desc_i[32'h50*8 +: 21];
      context_q.desc_tile_cols <= desc_i[32'h54*8 +: 5];
      context_q.desc_total_tiles <= desc_i[32'hc4*8 +: 15];
      context_q.weights_addr_base <= desc_i[32'h10*8 +: 21];
      context_q.profile_addr_base <= desc_i[32'h18*8 +: 21];
      context_q.output_addr_base <= desc_i[32'h20*8 +: 21];
      context_q.activation_addr_base <= desc_i[32'h28*8 +: 21];
      context_q.wide_addr_base <= desc_i[32'h30*8 +: 21];
      context_q.shift_addr_base <= desc_i[32'h90*8 +: 21];
      context_q.output_scale_addr_base <= desc_i[32'ha0*8 +: 21];
      context_q.state_addr_base <= desc_i[32'hb8*8 +: 21];
      context_q.summary_addr_base <= desc_i[32'hc8*8 +: 21];
      context_q.profile_bytes <= desc_i[32'h70*8 +: 64];
      context_q.output_bytes <= desc_i[32'h78*8 +: 64];
    end else begin
      if (check_state_i) begin
        batch_activation_stride_q <= (21'(context_q.desc_k)+21'd7)&21'h1ffff8;
        batch_output_stride_q <= ((21'(context_q.desc_n)<<1)+21'd7)&21'h1ffff8;
        batch_wide_stride_q <= 21'(context_q.desc_n)<<3;
        batch_shift_stride_q <= (21'(context_q.desc_n)+21'd7)&21'h1ffff8;
        batch_summary_stride_q <= 21'(context_q.desc_total_tiles)<<5;
      end
      if (batch_advance_i) begin
        if (context_q.desc_phase == 2'd3)
          context_q.output_addr_base <= context_q.output_addr_base+
                                        batch_output_stride_q;
        context_q.activation_addr_base <= context_q.activation_addr_base+
                                          batch_activation_stride_q;
        context_q.wide_addr_base <= context_q.wide_addr_base+
                                    batch_wide_stride_q;
        context_q.shift_addr_base <= context_q.shift_addr_base+
                                     batch_shift_stride_q;
        context_q.state_addr_base <= context_q.state_addr_base+20'd64;
        context_q.summary_addr_base <= context_q.summary_addr_base+
                                       batch_summary_stride_q;
        context_q.output_scale_addr_base <= context_q.output_scale_addr_base+
                                           20'd4;
      end
    end
  end

  assign context_o = context_q;
endmodule
