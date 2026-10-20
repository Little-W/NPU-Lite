`timescale 1ns/1ps
// 三源并发突发读、回压、DMA 写及复位排空，检查入口寄存隔离的完整系统行为。
module tb_npu_mif_system_path;
  localparam int AXI_ID_W=8, AXI_ADDR_W=40;
  logic  clk_i = 0;
  logic  reset_n = 0;
  logic  error_clear_i;
  logic [2:0] req_valid_i;
  logic [2:0] req_ready_o;
  logic [2:0] req_write_i;
  logic [3*48-1:0] req_addr_i;
  logic [3*64-1:0] req_wdata_i;
  logic [3*8-1:0] req_wstrb_i;
  logic [3*8-1:0] req_burst_len_i;
  logic [2:0] rsp_valid_o;
  logic [2:0] rsp_ready_i;
  logic [3*64-1:0] rsp_rdata_o;
  logic [3*3-1:0] rsp_status_o;
  logic [47:0] addr_base_i;
  logic [47:0] addr_limit_i;
  logic  activity_o;
  logic  idle_o;
  logic  error_valid_o;
  logic [47:0] error_addr_o;
  logic [2:0] error_status_o;
  logic [AXI_ID_W-1:0] m_axi_awid_o;
  logic [AXI_ADDR_W-1:0] m_axi_awaddr_o;
  logic [7:0] m_axi_awlen_o;
  logic [2:0] m_axi_awsize_o;
  logic [1:0] m_axi_awburst_o;
  logic  m_axi_awlock_o;
  logic [3:0] m_axi_awcache_o;
  logic [2:0] m_axi_awprot_o;
  logic [3:0] m_axi_awqos_o;
  logic  m_axi_awvalid_o;
  logic  m_axi_awready_i;
  logic [63:0] m_axi_wdata_o;
  logic [7:0] m_axi_wstrb_o;
  logic  m_axi_wlast_o;
  logic  m_axi_wvalid_o;
  logic  m_axi_wready_i;
  logic [AXI_ID_W-1:0] m_axi_bid_i;
  logic [1:0] m_axi_bresp_i;
  logic  m_axi_bvalid_i;
  logic  m_axi_bready_o;
  logic [AXI_ID_W-1:0] m_axi_arid_o;
  logic [AXI_ADDR_W-1:0] m_axi_araddr_o;
  logic [7:0] m_axi_arlen_o;
  logic [2:0] m_axi_arsize_o;
  logic [1:0] m_axi_arburst_o;
  logic  m_axi_arlock_o;
  logic [3:0] m_axi_arcache_o;
  logic [2:0] m_axi_arprot_o;
  logic [3:0] m_axi_arqos_o;
  logic  m_axi_arvalid_o;
  logic  m_axi_arready_i;
  logic [AXI_ID_W-1:0] m_axi_rid_i;
  logic [63:0] m_axi_rdata_i;
  logic [1:0] m_axi_rresp_i;
  logic  m_axi_rlast_i;
  logic  m_axi_rvalid_i;
  logic  m_axi_rready_o;
  logic [31:0] read_count,write_count;
  logic protocol_error;
  int unsigned cycle_count,phase;
  int unsigned sent[3],received[3];
  int unsigned extra_sent[3],extra_received[3];
  int unsigned writes_sent,writes_received;
  logic overlap_seen;
  always #2.5 clk_i=~clk_i;
  npu_mif_system_path dut(.*);
  tb_axi_memory_model #(.MEM_BYTES(65536),.EXTERNAL_LATENCY_CYCLES(7)) memory (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .backpressure_enable_i(1'b1),
    .s_axi_awid_i(m_axi_awid_o),
    .s_axi_awaddr_i(m_axi_awaddr_o),
    .s_axi_awlen_i(m_axi_awlen_o),
    .s_axi_awsize_i(m_axi_awsize_o),
    .s_axi_awburst_i(m_axi_awburst_o),
    .s_axi_awlock_i(m_axi_awlock_o),
    .s_axi_awcache_i(m_axi_awcache_o),
    .s_axi_awprot_i(m_axi_awprot_o),
    .s_axi_awqos_i(m_axi_awqos_o),
    .s_axi_awvalid_i(m_axi_awvalid_o),
    .s_axi_awready_o(m_axi_awready_i),
    .s_axi_wdata_i(m_axi_wdata_o),
    .s_axi_wstrb_i(m_axi_wstrb_o),
    .s_axi_wlast_i(m_axi_wlast_o),
    .s_axi_wvalid_i(m_axi_wvalid_o),
    .s_axi_wready_o(m_axi_wready_i),
    .s_axi_bid_o(m_axi_bid_i),
    .s_axi_bresp_o(m_axi_bresp_i),
    .s_axi_bvalid_o(m_axi_bvalid_i),
    .s_axi_bready_i(m_axi_bready_o),
    .s_axi_arid_i(m_axi_arid_o),
    .s_axi_araddr_i(m_axi_araddr_o),
    .s_axi_arlen_i(m_axi_arlen_o),
    .s_axi_arsize_i(m_axi_arsize_o),
    .s_axi_arburst_i(m_axi_arburst_o),
    .s_axi_arlock_i(m_axi_arlock_o),
    .s_axi_arcache_i(m_axi_arcache_o),
    .s_axi_arprot_i(m_axi_arprot_o),
    .s_axi_arqos_i(m_axi_arqos_o),
    .s_axi_arvalid_i(m_axi_arvalid_o),
    .s_axi_arready_o(m_axi_arready_i),
    .s_axi_rid_o(m_axi_rid_i),
    .s_axi_rdata_o(m_axi_rdata_i),
    .s_axi_rresp_o(m_axi_rresp_i),
    .s_axi_rlast_o(m_axi_rlast_i),
    .s_axi_rvalid_o(m_axi_rvalid_i),
    .s_axi_rready_i(m_axi_rready_o),
    .read_handshake_count_o(read_count),
    .write_handshake_count_o(write_count),
    .protocol_error_o(protocol_error)
  );

  for(genvar client=0;client<3;client++) begin : g_clients
    // 各读请求为八拍，三个客户端使用不相交地址且同时保持 valid。
    always_comb begin
      req_valid_i[client] = 0;
      req_write_i[client] = 0;
      req_addr_i[client*48+:48] = 48'(client*16384+sent[client]*64);
      req_wdata_i[client*64+:64] = 0;
      req_wstrb_i[client*8+:8] = 8'hff;
      req_burst_len_i[client*8+:8] = 8'd7;
      rsp_ready_i[client] = cycle_count % (client+3) != 0;
      if(phase==0) req_valid_i[client] = sent[client]<12;
      if(phase==1 && client==0) begin
        // 读写双工属于同一 DMA owner；不同客户端仍按事务窗口轮换。
        req_valid_i[client] = writes_sent<17;
        req_write_i[client] = writes_sent!=0;
        req_addr_i[client*48+:48] = writes_sent==0 ? 48'd49408 :
          48'(49152+(writes_sent-1)*8);
        req_wdata_i[client*64+:64] = 64'hfeedface00000000 | 64'(writes_sent-1);
        req_burst_len_i[client*8+:8] = writes_sent==0 ? 8'd7 : 8'd0;
      end
      if(phase==1 && client!=0) begin
        req_valid_i[client] = extra_sent[client]<4;
        req_addr_i[client*48+:48] = 48'(client*16384+extra_sent[client]*64);
      end
      if(phase==2) req_valid_i[client] = 1;
    end
  end
  always_ff @(posedge clk_i) begin
    if(!reset_n) begin
      cycle_count<=0; writes_sent<=0; writes_received<=0;overlap_seen<=0;
      for(int client=0;client<3;client++) begin
        sent[client]<=0;received[client]<=0;extra_sent[client]<=0;extra_received[client]<=0;
      end
    end else begin
      cycle_count<=cycle_count+1;
      assert(cycle_count<20000) else $fatal(1,"MIF cut timeout phase=%0d",phase);
      assert(!protocol_error) else $fatal(1,"AXI protocol error");
      // AW 可比 AR 早一拍；以存储模型同时存在实际读写事务为准，
      // 不能只统计“AW 当拍已收到 R”的一种握手相位。
      if((memory.write_pending_q && memory.read_pending_q) ||
         (m_axi_awvalid_o && m_axi_awready_i && m_axi_arvalid_o && m_axi_arready_i))
        overlap_seen<=1;
      for(int client=0;client<3;client++) begin
        if(req_valid_i[client] && req_ready_o[client]) begin
          if(phase==0) sent[client]<=sent[client]+1;
          if(phase==1 && client==0) writes_sent<=writes_sent+1;
          if(phase==1 && client!=0) extra_sent[client]<=extra_sent[client]+1;
        end
        if(rsp_valid_o[client] && rsp_ready_i[client]) begin
          assert(rsp_status_o[client*3+:3]==0) else $fatal(1,"unexpected MIF status");
          if(phase==0) begin
            assert(rsp_rdata_o[client*64+:64] ==
              (64'hcafe000000000000 | 64'(client*2048+received[client])))
              else $fatal(1,"response reorder client=%0d beat=%0d data=%h",client,
                received[client],rsp_rdata_o[client*64+:64]);
            received[client]<=received[client]+1;
          end
          if(phase==1 && client==0) begin
            if(writes_received<8)
              assert(rsp_rdata_o[client*64+:64] ==
                (64'hcafe000000000000 | 64'(6176+writes_received)))
                else $fatal(1,"write response bypassed DMA read beat=%0d data=%h",
                  writes_received,rsp_rdata_o[client*64+:64]);
            writes_received<=writes_received+1;
          end
          if(phase==1 && client!=0) begin
            assert(rsp_rdata_o[client*64+:64] ==
              (64'hcafe000000000000 | 64'(client*2048+extra_received[client])))
              else $fatal(1,"concurrent write/read response mismatch");
            extra_received[client]<=extra_received[client]+1;
          end
          if(phase==3) $fatal(1,"response survived reset");
        end
      end
      // 单纯填入入口 FIFO 不能被当作已经排空；ready 不依赖 AXI 接收状态。
      if(|dut.ingress_valid) assert(!idle_o) else $fatal(1,"idle with queued requests");
    end
  end
  initial begin
    phase=3; error_clear_i=0; addr_base_i=0;addr_limit_i=65535;
    for(int word_index=0;word_index<8192;word_index++)
      memory.write_u64(64'(word_index*8),64'hcafe000000000000|64'(word_index));
    repeat(5) @(negedge clk_i);
    reset_n=1;phase=0;
    wait(received[0]==96 && received[1]==96 && received[2]==96);
    @(negedge clk_i);phase=3;
    repeat(10) @(negedge clk_i);
    assert(idle_o && read_count==288 && !error_valid_o)
      else $fatal(1,"read drain mismatch read_count=%0d idle=%0b",read_count,idle_o);
    phase=1;
    wait(writes_received==24 && extra_received[1]==32 && extra_received[2]==32);
    @(negedge clk_i);phase=3;
    repeat(10) @(negedge clk_i);
    assert(idle_o && write_count==16 && read_count==360 && overlap_seen)
      else $fatal(1,"write drain/overlap mismatch overlap=%0b",overlap_seen);
    for(int index=0;index<16;index++)
      assert(memory.read_u64(64'(49152+index*8)) == (64'hfeedface00000000|64'(index)))
        else $fatal(1,"write mismatch index=%0d",index);
    // 入口有未完成请求时复位，所有 FIFO 和 AXI 模型同时复位，禁止旧响应泄漏。
    phase=2;
    repeat(3) @(negedge clk_i);
    assert(!idle_o) else $fatal(1,"queued traffic reported idle");
    reset_n=0;phase=3;
    repeat(5) @(negedge clk_i);
    reset_n=1;
    repeat(30) @(negedge clk_i);
    assert(idle_o && !rsp_valid_o && !m_axi_arvalid_o && !m_axi_awvalid_o)
      else $fatal(1,"reset did not drain cut registers");
    $display("TB_MIF_SYSTEM_CUT_PASS read_beats=360 write_beats=16 duplex=pass reset=pass");
    $finish;
  end
endmodule
