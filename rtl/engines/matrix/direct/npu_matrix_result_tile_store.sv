// 16 个单写单读 BRAM bank 保存逻辑 16×16 结果；只复位有效位，不复位 RAM 载荷。
// bank={row[1:0],col[1:0]}，地址={row[3:2],col[3:2]}。
module npu_matrix_result_tile_store #(
  parameter int RESULT_BITS = 34
) (
  input wire  clk_i, reset_n, invalidate_output_i,
  input wire  consume_i, // 接收整对列结果时清除valid，和控制器pair推进同沿。
  input wire  capture_valid_i,
  input wire  [1:0] topology_i,
  input wire  [3:0] capture_a_group_i,
  input wire  [1:0] capture_b_group_i,
  input wire  [16*RESULT_BITS-1:0] capture_data_i,
  output wire  capture_pending_o,
  input wire  prepare_i,
  input wire  [2:0] pair_i,
  input wire  compact_i,
  output wire  prepared_o,
  output wire  [511:0] low_o,high_o,raw_partial_o
);
  // 16-PE 阵列可逐拍退休。16 项 BRAM FIFO 吸收最多一整行 tile 的突发，
  // 后端仍以每 bank 单写口排空 1×16 的四相写入，避免覆盖尚未写完的载荷。
  localparam int CAPTURE_W=8+16*RESULT_BITS;
  logic capture_ready, queued_valid, queued_ready;
  logic [CAPTURE_W-1:0] queued_payload;
  wire queued_take=queued_valid && queued_ready;
  wire [1:0] queued_topology=queued_payload[CAPTURE_W-1-:2];
  wire [3:0] queued_a=queued_payload[CAPTURE_W-3-:4];
  wire [1:0] queued_b=queued_payload[16*RESULT_BITS+:2];
  // 宽载荷显式映射同步BRAM，避免RAMD32读出短路径的hold违例及大型LUTRAM。
  npu_sync_fifo #(.WIDTH(CAPTURE_W),.DEPTH(16),.BLOCK_RAM(1)) u_capture_fifo (
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(invalidate_output_i),
    .s_valid_i(capture_valid_i),.s_ready_o(capture_ready),
    .s_data_i({topology_i,capture_a_group_i,capture_b_group_i,capture_data_i}),
    .m_valid_o(queued_valid),.m_ready_i(queued_ready),.m_data_o(queued_payload),
    .empty_after_o()
  );
  logic write_active_q;
  logic [1:0] write_phase_q,write_last_q,write_topology_q;
  logic [3:0] write_a_q;
  logic [1:0] write_b_q;
  logic [16*RESULT_BITS-1:0] write_payload_q;
  logic [15:0] bank_valid_q [0:15];
  logic [RESULT_BITS-1:0] shadow_q [0:31];
  logic read_active_q,read_pending_q,prepared_q;
  logic [2:0] read_issue_q;
  logic [1:0] read_tag_q;
  logic [2:0] pair_q;
  // 仅保存第 2..15 行准备结果（前两行由 shadow_q 实时直出），节省 128 个触发器。
  logic [511:64] low_q, high_q;
  logic [15:0] read_valid_mask_q;
  wire [RESULT_BITS-1:0] bank_data [0:15];
  wire [31:0] clipped_bank [0:15];
  wire [31:0] clipped_shadow [0:31];
  wire write_last = write_phase_q == write_last_q;
  wire read_request = read_active_q && read_issue_q < 3'd4 && !invalidate_output_i;
  wire [3:0] read_address = {read_issue_q[1:0],pair_q[2:1]};
  assign capture_pending_o = write_active_q || queued_valid;
  assign queued_ready = !write_active_q || write_last;
  assign prepared_o = prepared_q;

  // 首两行的少量旁路寄存保留实时 raw/compact 输出，不为量化重排增加准备周期。
  for(genvar element=0;element<32;element++)begin:g_shadow_output
    if(RESULT_BITS==34)begin:g_wide
      assign clipped_shadow[element] = shadow_q[element][33] ? 32'h7fffffff :
        shadow_q[element][32] ? 32'h80000000 : shadow_q[element][31:0];
    end else begin:g_narrow
      assign clipped_shadow[element] = shadow_q[element][32]==shadow_q[element][31]
        ? shadow_q[element][31:0] : shadow_q[element][32] ? 32'h80000000 : 32'h7fffffff;
    end
  end
  for(genvar row=0;row<16;row++)begin:g_output
    if(row<2)begin:g_live_rows
      assign low_o[row*32+:32] = compact_i ? clipped_shadow[row*2] : clipped_shadow[row*16+{pair_i,1'b0}];
      assign high_o[row*32+:32] = compact_i ? clipped_shadow[row*2+1] : clipped_shadow[row*16+{pair_i,1'b0}+1];
    end else begin:g_prepared_rows
      assign low_o[row*32+:32] = compact_i ? clipped_shadow[row*2] : low_q[row*32+:32];
      assign high_o[row*32+:32] = compact_i ? clipped_shadow[row*2+1] : high_q[row*32+:32];
    end
    assign raw_partial_o[row*32+:32] = shadow_q[row][31:0];
  end

  // 4×4 一拍写完，2×8 两拍，1×16 四拍；最短四拍 capture 间隔仍可连续替换。
  for(genvar bank=0;bank<16;bank++)begin:g_bank
    localparam int ROW_CLASS=bank/4;
    localparam int COL_CLASS=bank%4;
    logic write_enable;
    logic [3:0] write_address;
    logic [3:0] source_lane;
    always_comb begin
      write_enable=1'b0;write_address='0;source_lane='0;
      case(write_topology_q)
        2'd0:begin
          write_enable=write_active_q && write_a_q[3:2]==0;
          write_address={write_a_q[1:0],write_b_q};
          source_lane=4'(bank);
        end
        2'd1:begin
          write_enable=write_active_q && !write_a_q[3] && !write_b_q[1] &&
            1'(ROW_CLASS/2)==write_a_q[0];
          write_address={write_a_q[2:1],write_b_q[0],write_phase_q[0]};
          source_lane=4'((ROW_CLASS%2)*8)+{write_phase_q,2'(COL_CLASS)};
        end
        2'd2:begin
          write_enable=write_active_q && 2'(ROW_CLASS)==write_a_q[1:0];
          write_address={write_a_q[3:2],write_phase_q};
          source_lane={write_phase_q,2'(COL_CLASS)};
        end
        default:begin end
      endcase
    end
    npu_sync_sdp_ram #(.WIDTH(RESULT_BITS),.DEPTH(16),.BLOCK_RAM(1'b1)) u_payload (
      .clk_i(clk_i),.write_valid_i(write_enable),.write_addr_i(write_address),
      .write_data_i(write_payload_q[source_lane*RESULT_BITS+:RESULT_BITS]),
      .read_valid_i(read_request),.read_addr_i(read_address),.read_data_o(bank_data[bank])
    );
    always_ff @(posedge clk_i or negedge reset_n)begin
      if(!reset_n)bank_valid_q[bank]<='0;
      else if(write_enable)bank_valid_q[bank][write_address]<=1'b1;
    end
    always_ff @(posedge clk_i)if(read_request)
      read_valid_mask_q[bank]<=bank_valid_q[bank][read_address];
    if(RESULT_BITS==34)begin:g_wide
      assign clipped_bank[bank]=!read_valid_mask_q[bank] ? 32'd0 :
        bank_data[bank][33] ? 32'h7fffffff : bank_data[bank][32] ? 32'h80000000 : bank_data[bank][31:0];
    end else begin:g_narrow
      assign clipped_bank[bank]=!read_valid_mask_q[bank] ? 32'd0 :
        bank_data[bank][32]==bank_data[bank][31] ? bank_data[bank][31:0] :
        bank_data[bank][32] ? 32'h80000000 : 32'h7fffffff;
    end
  end

  always_ff @(posedge clk_i)if(queued_take)
    write_payload_q<=queued_payload[0+:16*RESULT_BITS];
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      write_active_q<=0;write_phase_q<=0;write_last_q<=0;
      write_topology_q<=0;write_a_q<=0;write_b_q<=0;
      for(integer index=0;index<32;index++)shadow_q[index]<='0;
    end else begin
      if(write_active_q)begin
        if(write_last)write_active_q<=0;
        else write_phase_q<=write_phase_q+1'b1;
      end
      if(queued_take)begin
        write_active_q<=queued_topology!=2'd3;write_phase_q<=0;
        write_last_q<=queued_topology==2'd2 ? 2'd3 : queued_topology==2'd1 ? 2'd1 : 2'd0;
        write_topology_q<=queued_topology;write_a_q<=queued_a;write_b_q<=queued_b;
      end
      if(capture_valid_i)begin
        for(integer row=0;row<2;row++)begin
          for(integer col=0;col<16;col++)begin
            if(topology_i==2'd0 && capture_a_group_i==0 && 2'(col/4)==capture_b_group_i)
              shadow_q[row*16+col]<=capture_data_i[(row*4+col%4)*RESULT_BITS+:RESULT_BITS];
            if(topology_i==2'd1 && capture_a_group_i==0 && !capture_b_group_i[1] &&
                1'(col/8)==capture_b_group_i[0])
              shadow_q[row*16+col]<=capture_data_i[(row*8+col%8)*RESULT_BITS+:RESULT_BITS];
            if(topology_i==2'd2 && capture_a_group_i==4'(row))
              shadow_q[row*16+col]<=capture_data_i[col*RESULT_BITS+:RESULT_BITS];
          end
        end
      end
    end
  end

  // 固定目标行只共享四类源，避免变量写索引生成全宽散射选择网络。
  for(genvar row=2;row<16;row++)begin:g_prepared_register
    always_ff @(posedge clk_i or negedge reset_n)begin
      if(!reset_n)begin low_q[row*32+:32]<=0;high_q[row*32+:32]<=0;end
      else if(read_pending_q && read_tag_q==2'(row/4) && !invalidate_output_i && !capture_valid_i)begin
        low_q[row*32+:32]<=clipped_bank[(row%4)*4+int'(pair_q[0])*2];
        high_q[row*32+:32]<=clipped_bank[(row%4)*4+int'(pair_q[0])*2+1];
      end
    end
  end
  // 普通输出四拍扫描四个 row block；payload 与 read_tag 在同步 RAM 后对齐。
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      read_active_q<=0;read_pending_q<=0;read_issue_q<=0;read_tag_q<=0;
      prepared_q<=0;pair_q<=0;
    end else if(invalidate_output_i || capture_valid_i)begin
      read_active_q<=0;read_pending_q<=0;prepared_q<=0;read_issue_q<=0;
    end else begin
      if(consume_i)prepared_q<=0;
      read_pending_q<=read_request;
      if(read_request)begin read_issue_q<=read_issue_q+1'b1;read_tag_q<=read_issue_q[1:0];end
      if(read_pending_q)begin
        if(read_tag_q==2'd3)begin read_active_q<=0;prepared_q<=1;end
      end
      if(prepare_i && !read_active_q && !capture_pending_o && !prepared_q)begin
        read_active_q<=1;prepared_q<=0;read_issue_q<=0;pair_q<=pair_i;
      end
    end
  end
`ifndef SYNTHESIS
  always @(posedge clk_i)if(reset_n)begin
    if(capture_valid_i && !capture_ready)
      $fatal(1,"result capture FIFO overflow");
    if(capture_valid_i && read_active_q && !invalidate_output_i)
      $fatal(1,"result BRAM capture overlapped prepared output read");
  end
`endif
  initial if(RESULT_BITS!=33 && RESULT_BITS!=34)$fatal(1,"result store expects 33 or 34 bits");
endmodule
