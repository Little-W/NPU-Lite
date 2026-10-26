// 使用真实16-bank、2MiB伪双端L1，比较转换流水与原scalar DMA，不以理想RAM代替仲裁。
module tb_npu_dma_l1_convert_banked #(parameter bit ENABLE_CONVERT=1'b1,parameter bit MEMORY_STALL=1'b0);
  import npu_engine_pkg::*;
  logic clk=0,reset_n=0;
  always #2.5 clk=~clk;
  logic task_valid=0,task_ready,done_valid;
  logic [7:0] dma_opcode=NPU_DMA_COPY_1D;
  logic [2047:0] desc;
  logic [7:0] status;
  logic [47:0] fault;
  logic [63:0] progress;
  logic [2:0] req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  logic [62:0] req_addr;
  logic [191:0] req_data,rsp_data;
  logic [23:0] req_strb;
  logic [8:0] rsp_status;
  logic bfm_valid=0,bfm_write=0;
  logic [20:0] bfm_addr=0;
  logic [63:0] bfm_data=0;
  logic dma_valid,dma_write,dma_ready,dma_rsp_ready;
  logic [20:0] dma_addr;
  logic [63:0] dma_data;
  logic [7:0] dma_strb;
  logic copy_valid,copy_rsp_ready;
  logic copy_ready;
  logic [20:0] copy_addr;
  logic [63:0] copy_data;
  logic [7:0] copy_strb;
  logic mif_req;
  integer cycles=0,reads=0,writes=0,duplex=0;
  logic measuring=0;
  integer fault_read_index=-1,fault_write_index=-1,read_responses=0,write_responses=0;
  wire [2:0] read_status=(fault_read_index>=0 && read_responses==fault_read_index) ? 3'd2 : rsp_status[5:3];
  wire [2:0] write_status=(fault_write_index>=0 && write_responses==fault_write_index) ? 3'd2 : rsp_status[8:6];
  integer io_phase_q=0;
  wire allow_read=!MEMORY_STALL || io_phase_q%11>=3;
  wire allow_write=!MEMORY_STALL || io_phase_q%97>=48;
  logic [7:0] expected [0:1023];
  assign req_valid={copy_valid && allow_write,dma_valid && allow_read,bfm_valid};
  assign req_write={1'b1,dma_write,bfm_write};
  assign req_addr={copy_addr,dma_addr,bfm_addr};
  assign req_data={copy_data,dma_data,bfm_data};
  assign req_strb={copy_strb,dma_strb,8'hff};
  assign rsp_ready={copy_rsp_ready,dma_rsp_ready,1'b1};
  assign dma_ready=req_ready[1] && allow_read;
  assign copy_ready=req_ready[2] && allow_write;
  npu_l1buf #(.CLIENTS(3),.L1_BYTES(2*1024*1024),.BANKS(16)) u_l1(
    .clk_i(clk),.reset_n,.req_valid_i(req_valid),.req_ready_o(req_ready),.req_write_i(req_write),
    .req_addr_i(req_addr),.req_wdata_i(req_data),.req_wstrb_i(req_strb),
    .rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),.rsp_rdata_o(rsp_data),.rsp_status_o(rsp_status),
    .panel_req_valid_i(1'b0),.panel_req_ready_o(),.panel_req_write_i(1'b0),
    .panel_req_b_only_i(1'b0),.panel_req_compact_a_i(1'b0),.panel_req_dtype_i(2'd0),
    .panel_req_a_base_i(21'd0),.panel_req_b_base_i(21'd0),.panel_req_c_base_i(21'd0),
    .panel_req_group_i(15'd0),.panel_req_pair_i(3'd0),.panel_req_wdata_i(1024'd0),
    .panel_rsp_valid_o(),.panel_rsp_ready_i(1'b0),.panel_rsp_rdata_o(),.panel_rsp_status_o(),
    .l1_idle_o(),.write_pending_o(),.panel_write_pending_o());
  npu_dma_engine #(.ENABLE_L1_CONVERT_PIPELINE(ENABLE_CONVERT)) dut(
    .clk_i(clk),.reset_n,.task_valid_i(task_valid),.task_ready_o(task_ready),
    .opcode_i(dma_opcode),.command_id_i(12'd0),.desc_i(desc),
    .done_valid_o(done_valid),.done_ready_i(1'b1),.done_status_o(status),.done_fault_addr_o(fault),
    .done_progress_o(progress),.l1_req_valid_o(dma_valid),.l1_req_ready_i(dma_ready),
    .l1_req_write_o(dma_write),.l1_req_addr_o(dma_addr),.l1_req_wdata_o(dma_data),.l1_req_wstrb_o(dma_strb),
    .l1_rsp_valid_i(rsp_valid[1]),.l1_rsp_ready_o(dma_rsp_ready),.l1_rsp_rdata_i(rsp_data[127:64]),.l1_rsp_status_i(read_status),
    .l1_copy_write_req_valid_o(copy_valid),.l1_copy_write_req_ready_i(copy_ready),
    .l1_copy_write_req_addr_o(copy_addr),.l1_copy_write_req_data_o(copy_data),.l1_copy_write_req_strb_o(copy_strb),
    .l1_copy_write_rsp_valid_i(rsp_valid[2]),.l1_copy_write_rsp_ready_o(copy_rsp_ready),.l1_copy_write_rsp_status_i(write_status),
    .mif_req_valid_o(mif_req),.mif_req_ready_i(1'b1),.mif_req_write_o(),.mif_req_addr_o(),
    .mif_req_wdata_o(),.mif_req_wstrb_o(),.mif_req_burst_len_o(),.mif_rsp_valid_i(1'b0),
    .mif_rsp_ready_o(),.mif_rsp_rdata_i(64'd0),.mif_rsp_status_i(3'd0),
    .s_axis_eth_rx_tdata_i(64'd0),.s_axis_eth_rx_tkeep_i(8'd0),.s_axis_eth_rx_tlast_i(1'b0),
    .s_axis_eth_rx_tvalid_i(1'b0),.s_axis_eth_rx_tready_o(),
    .external_axis_start_i(1'b0),.external_axis_dst_addr_i(48'd0),
    .external_axis_byte_count_i(21'd0),.external_axis_ready_o(),.external_axis_active_o(),
    .external_axis_done_o(),.external_axis_protocol_error_o(),.external_axis_bus_error_o(),
    .external_axis_bus_error_status_o(),.external_axis_fault_addr_o());
  always @(posedge clk)if(reset_n)begin
    cycles++;
    if(task_valid && task_ready)io_phase_q<=0;
    else io_phase_q<=io_phase_q+1;
    if(task_valid && task_ready)begin reads=0;writes=0;duplex=0;end
    if(task_valid && task_ready)begin read_responses<=0;write_responses<=0;end
    else begin
      if(rsp_valid[1] && dma_rsp_ready)read_responses<=read_responses+1;
      if(rsp_valid[2] && copy_rsp_ready)write_responses<=write_responses+1;
    end
    if(measuring)begin
      if(req_valid[1] && req_ready[1] && !req_write[1])reads++;
      if((req_valid[1] && req_ready[1] && req_write[1]) || (req_valid[2] && req_ready[2]))writes++;
      if(req_valid[1] && req_ready[1] && !req_write[1] && req_valid[2] && req_ready[2])duplex++;
    end
    assert(!mif_req)else $fatal(1,"local conversion emitted DDR request");
  end
  task automatic bfm(input bit write_word,input integer addr,input logic [63:0] data,output logic [63:0] result);
    @(negedge clk);bfm_write=write_word;bfm_addr=21'(addr);bfm_data=data;bfm_valid=1;
    do @(posedge clk);while(!req_ready[0]);
    @(negedge clk);bfm_valid=0;
    do @(posedge clk);while(!rsp_valid[0]);
    assert(rsp_status[2:0]==0)else $fatal(1,"banked BFM failed");
    result=rsp_data[63:0];@(negedge clk);
  endtask
  `include "tb_npu_dma_l1_segment_cases.svh"
  `include "tb_npu_dma_l1_transpose_cases.svh"
  task automatic run_case(input bit widen,input integer n,dst_phase,credits);
    logic [63:0] word_data,readback,digest;
    integer src_bytes,dst_bytes,src_addr,dst_addr,sample,golden,start;
    src_addr='h10000;dst_addr='h11000+dst_phase;
    src_bytes=n*(widen ? 2 : 4);dst_bytes=n*(widen ? 4 : 2);
    for(integer b=0;b<src_bytes;b+=8)begin
      word_data=0;
      for(integer e=0;e<(widen ? 4 : 2);e++)begin
        integer index;
        index=b/(widen ? 2 : 4)+e;
        if(widen)sample=$signed(16'(index*997+16'h8000));
        else case(index%6)
          0:sample=32'sh80000000;1:sample=-32769;2:sample=-1;
          3:sample=0;4:sample=32768;5:sample=32'sh7fffffff;
        endcase
        if(widen)word_data[e*16+:16]=16'(sample);
        else word_data[e*32+:32]=32'(sample);
        golden=widen ? sample : (sample< -32768 ? -32768 : sample>32767 ? 32767 : sample);
        for(integer k=0;k<(widen ? 4 : 2);k++)expected[index*(widen ? 4 : 2)+k]=8'(golden>>(k*8));
      end
      bfm(1,src_addr+b,word_data,readback);
    end
    desc=0;desc[7:0]=1;desc[15:8]=1;desc[31:16]=256;
    desc[64+:64]=64'(src_addr);desc[256+:64]=64'(dst_addr);
    desc[448+:32]=widen ? {24'd0,NPU_DTYPE_INT32,4'd0,NPU_DTYPE_INT16} :
        {24'd0,NPU_DTYPE_INT16,4'd0,NPU_DTYPE_INT32};
    desc['h40*8+:8]=1;desc['h43*8+:8]=widen ? 1 : 2;
    desc['h45*8+:8]=8'(credits);desc['h48*8+:32]=32'(n);
    desc['h98*8+:64]=64'(src_bytes);desc['ha0*8+:64]=64'(dst_bytes);
    while(!task_ready)@(negedge clk);
    @(negedge clk);task_valid=1;measuring=1;start=cycles;
    @(negedge clk);task_valid=0;
    do @(posedge clk);while(!done_valid);
    assert(status==0 && progress==64'(dst_bytes))else $fatal(1,"banked conversion failed status=%0d progress=%0d",status,progress);
    measuring=0;
    $display("DMA_CONVERT_BANKED_PROFILE widen=%0d elements=%0d phase=%0d credits=%0d cycles=%0d reads=%0d writes=%0d duplex=%0d",
      widen,n,dst_phase,credits,cycles-start,reads,writes,duplex);
    digest=64'hcbf29ce484222325;
    for(integer b=0;b<dst_bytes;b+=8)begin
      bfm(0,dst_addr+b,64'd0,readback);
      for(integer k=0;k<8;k++)begin
        assert(readback[k*8+:8]==expected[b+k])else $fatal(1,"banked conversion data mismatch");
        digest=(digest^64'(expected[b+k]))*64'h100000001b3;
      end
    end
    $display("DMA_CONVERT_BANKED_DIGEST widen=%0d elements=%0d phase=%0d credits=%0d digest=%h",widen,n,dst_phase,credits,digest);
  endtask
  initial begin
    desc=0;repeat(6)@(negedge clk);reset_n=1;repeat(4)@(negedge clk);
    if($test$plusargs("transposes"))begin
      check_transposes();$finish;
    end
    if($test$plusargs("segments"))begin
      check_segment_copies();$finish;
    end
    for(integer direction=0;direction<2;direction++)
      for(integer credit=1;credit<=4;credit*=2)begin
        run_case(1'(direction),128,0,credit);
        run_case(1'(direction),256,0,credit);
        run_case(1'(direction),256,8,credit);
      end
    $display("DMA_CONVERT_BANKED_ALL_PASS");$finish;
  end
  initial begin #5000000;$fatal(1,"banked conversion timeout");end
endmodule
