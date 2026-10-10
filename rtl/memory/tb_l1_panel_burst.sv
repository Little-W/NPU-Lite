module tb_l1_panel_burst #(parameter int BANKS=4);
  import npu_rtl_pkg::*;
  localparam int CLIENTS=2, COUNT=1000;
  logic clk=0,reset_n=0;
  always #5 clk=~clk;
  logic [1:0] req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  logic [41:0] req_addr;
  logic [127:0] req_wdata,rsp_rdata;
  logic [15:0] req_wstrb;
  logic [5:0] rsp_status;
  logic pv,pr,po,pordy,bonly,compact;
  logic [1:0] dtype;
  logic [19:0] abase,bbase,cbase;
  logic [14:0] group_id;
  logic [2:0] pair_id,pstatus;
  logic [2047:0] pdata;
  logic [2047:0] expected[COUNT],held;
  int issued=0,retired=0,reads[2],read_done[2],cycles=0;
  logic stalled=0, accepted_panel=0;
  function automatic logic [63:0] pattern(input int address);
    return 64'h5ab0_dcf2_9187_0000 ^ (64'(address)*64'h10203);
  endfunction
  npu_l1buf #(.CLIENTS(CLIENTS),.BANKS(BANKS),.L1_BYTES(4096)) dut(
    .clk_i(clk),.reset_n(reset_n),.req_valid_i(req_valid),.req_ready_o(req_ready),
    .req_write_i(req_write),.req_addr_i(req_addr),.req_wdata_i(req_wdata),.req_wstrb_i(req_wstrb),
    .rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),.rsp_rdata_o(rsp_rdata),.rsp_status_o(rsp_status),
    .panel_req_valid_i(pv),.panel_req_ready_o(pr),.panel_req_write_i(1'b0),
    .panel_req_b_only_i(bonly),.panel_req_compact_a_i(compact),.panel_req_dtype_i(dtype),
    .panel_req_a_base_i(abase),.panel_req_b_base_i(bbase),.panel_req_c_base_i(cbase),
    .panel_req_group_i(group_id),.panel_req_pair_i(pair_id),.panel_req_wdata_i(1024'd0),
    .panel_rsp_valid_o(po),.panel_rsp_ready_i(pordy),.panel_rsp_rdata_o(pdata),.panel_rsp_status_o(pstatus),
    .l1_idle_o(),.write_pending_o(),.panel_write_pending_o());
  initial begin
    req_valid=0;req_write=0;req_addr=0;req_wdata=0;req_wstrb='1;rsp_ready='1;
    pv=0;pordy=0;bonly=0;compact=0;dtype=NPU_DTYPE_INT8;abase=0;bbase=0;cbase=0;group_id=0;pair_id=0;
    reads[0]=0;reads[1]=0;read_done[0]=0;read_done[1]=0;
    repeat(4) @(negedge clk);reset_n=1;
    for(int word_id=0;word_id<512;word_id++) begin
      @(negedge clk);req_valid=1;req_write=1;req_addr=42'(word_id*8);req_wdata=128'(pattern(word_id*8));
      do @(posedge clk);while(!req_ready[0]);
      @(negedge clk);req_valid=0;
      do @(posedge clk);while(!rsp_valid[0]);
      if(rsp_status[2:0]!=NPU_L1_OK) $fatal(1,"warmup failed");
    end
    @(negedge clk);req_valid=0;req_write=0;
    while(retired<COUNT) begin
      if(!pv || accepted_panel) begin
        pv=issued<COUNT && $urandom_range(0,3)!=0;
        dtype=2'($urandom_range(0,3));bonly=dtype!=NPU_DTYPE_INT32 && $urandom_range(0,1);compact=$urandom_range(0,1);
        abase=20'($urandom_range(0,127)*8);bbase=20'(2048+$urandom_range(0,63)*8);
        cbase=20'($urandom_range(0,127)*8);group_id=15'($urandom_range(0,3));pair_id=3'($urandom_range(0,7));
      end
      pordy=(cycles%29>=13) && $urandom_range(0,3)!=0;
      for(int c=0;c<2;c++) begin
        req_valid[c]=cycles%2==c && $urandom_range(0,3)!=0;
        req_addr[c*21+:21]=21'(c==0 ? 0 : 2048);
        rsp_ready[c]=$urandom_range(0,3)!=0;
      end
      @(posedge clk);
      if(stalled && (!po || pdata!==held)) $fatal(1,"panel changed during stall");
      accepted_panel=pv && pr;
      if(accepted_panel) begin
        expected[issued]='0;
        if(dtype==NPU_DTYPE_INT32) begin
          for(int l=0;l<16;l++) expected[issued][l*64+:64]=pattern(int'(cbase)+int'(pair_id)*128+l*8);
        end else begin
          if(!bonly) for(int l=0;l<16;l++)
            expected[issued][l*64+:64]=pattern(int'(abase)+(compact ? 0 : int'(group_id)*128)+l*8);
          for(int l=0;l<(dtype==NPU_DTYPE_INT4 ? 16 : dtype==NPU_DTYPE_INT8 ? 8 : 4);l++)
            expected[issued][(16+l)*64+:64]=pattern(int'(bbase)+int'(group_id)*(dtype==NPU_DTYPE_INT4 ?128 : dtype==NPU_DTYPE_INT8 ?64 :32)+l*8);
        end
        issued++;
      end
      if(po && pordy) begin
        if(retired>=issued || pstatus!=NPU_L1_OK || pdata!==expected[retired])
          $fatal(1,"panel mismatch banks=%0d retired=%0d status=%0d actual=%h expected=%h",BANKS,retired,pstatus,pdata,expected[retired]);
        retired++;
      end
      for(int c=0;c<2;c++) begin
        if(req_valid[c] && req_ready[c]) reads[c]++;
        if(rsp_valid[c] && rsp_ready[c]) begin
          if(read_done[c]>=reads[c] || rsp_status[c*3+:3]!=NPU_L1_OK ||
             rsp_rdata[c*64+:64]!==pattern(c==0 ?0 :2048)) $fatal(1,"ordinary read mismatch");
          read_done[c]++;
        end
      end
      stalled=po && !pordy;held=pdata;
      cycles++;
      if(cycles>50000)$fatal(1,"burst timeout");
      @(negedge clk);
    end
    pv=0;req_valid=0;rsp_ready='1;pordy=1;
    repeat(20) @(negedge clk);
    $display("PASS: banks=%0d 1000 back-to-back mixed-width panels, concurrent ordinary reads and long response stalls cycles=%0d",BANKS,cycles);
    $finish;
  end
  initial begin #1000000;$fatal(1,"global timeout");end
endmodule
