module tb_npu_complex_l1_row_reader #(parameter bit LARGE_STREAM=1'b0);
  localparam int ADDR_W=LARGE_STREAM ? 18 : 12;
  localparam int COUNT_W=LARGE_STREAM ? 15 : 9;
  localparam int MAX_BYTES=LARGE_STREAM ? 16384 : 256;
  logic clk=0,reset_n=0;
  always #5 clk=~clk;
  logic start_valid,start_ready,req_valid,req_ready,rsp_valid,rsp_ready;
  logic beat_valid,beat_ready,done_valid;
  logic [ADDR_W-1:0] base,req_addr,fault_addr;
  logic [COUNT_W-1:0] byte_count,row_index;
  logic [2:0] byte_offset,done_status,rsp_status,memory_status;
  logic [63:0] rdata;
  logic stall_mode,inject_fault,fault_tag_valid,fault_tag_ready,fault_tag;
  logic [ADDR_W-1:0] fault_target;
  integer phase=0;
  always @(posedge clk) if(!reset_n)phase<=0;else phase<=phase+1;
  assign beat_ready=!stall_mode || (phase%7!=2 && phase%7!=3);
  assign rsp_status=fault_tag ? 3'd2 : memory_status;
  npu_complex_l1_row_reader #(.ADDR_WIDTH(ADDR_W),.MAX_OUTSTANDING(8),
    .BYTE_COUNT_WIDTH(COUNT_W),.MAX_BYTES(MAX_BYTES),.STOP_ON_FAULT(LARGE_STREAM)) dut(
    .clk_i(clk),.reset_n,.start_valid_i(start_valid),.start_ready_o(start_ready),
    .base_i(base),.byte_count_i(byte_count),.req_valid_o(req_valid),.req_ready_i(req_ready),
    .req_addr_o(req_addr),.rsp_valid_i(rsp_valid),.rsp_ready_o(rsp_ready),.rsp_status_i(rsp_status),
    .beat_valid_o(beat_valid),.beat_ready_i(beat_ready),.beat_byte_offset_o(byte_offset),
    .beat_row_byte_index_o(row_index),.done_valid_o(done_valid),.done_ready_i(1'b1),
    .done_status_o(done_status),.done_fault_addr_o(fault_addr));
  npu_pipelined_memory_model #(.ADDR_W(ADDR_W),.MEM_BYTES(1<<ADDR_W),.RESPONSE_LATENCY(6)) mem(
    .clk_i(clk),.reset_n,.stall_mode_i(stall_mode),.req_valid_i(req_valid),.req_ready_o(req_ready),
    .req_write_i(1'b0),.req_addr_i(req_addr),.req_wdata_i(64'd0),.req_wstrb_i(8'd0),
    .rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),.rsp_rdata_o(rdata),.rsp_status_o(memory_status));
  npu_sync_fifo #(.WIDTH(1),.DEPTH(16),.REGISTER_STORAGE(1)) tags(
    .clk_i(clk),.reset_n,.clear_i(1'b0),.s_valid_i(req_valid && req_ready),
    .s_ready_o(fault_tag_ready),.s_data_i(inject_fault && req_addr==fault_target),
    .m_valid_o(fault_tag_valid),.m_ready_i(rsp_valid && rsp_ready),.m_data_o(fault_tag),.empty_after_o());
  logic blocked_q=0;
  logic [ADDR_W-1:0] held_addr_q;
  always @(posedge clk) if(!reset_n)blocked_q<=0;else begin
    if(blocked_q)assert(req_valid && req_addr==held_addr_q)
      else $fatal(1,"read request changed under backpressure");
    blocked_q<=req_valid && !req_ready;
    if(req_valid && !req_ready)held_addr_q<=req_addr;
    if(req_valid && req_ready)assert(fault_tag_ready)else $fatal(1,"tag overflow");
    if(rsp_valid)assert(fault_tag_valid)else $fatal(1,"missing response tag");
  end

  task automatic run(input integer address,bytes,input bit stalled,input integer bad_beat);
    integer cycles,got,beats,valid_bytes,peak_pending,first_issue,last_issue,issues;
    integer expected_offset,expected_beats,expected_status;
    begin
      @(negedge clk);
      base=ADDR_W'(address);byte_count=COUNT_W'(bytes);stall_mode=stalled;
      inject_fault=bad_beat>=0;fault_target=ADDR_W'((address & ~7)+8*bad_beat);
      assert(start_ready)else $fatal(1,"reader not ready");
      start_valid=1;
      @(negedge clk);start_valid=0;
      cycles=0;got=0;beats=0;peak_pending=0;first_issue=-1;last_issue=0;issues=0;
      while(!done_valid)begin
        @(posedge clk);cycles++;
        if(req_valid && req_ready)begin
          if(first_issue<0)first_issue=cycles;
          last_issue=cycles;issues++;
        end
        if(int'(dut.pending)>peak_pending)peak_pending=int'(dut.pending);
        if(beat_valid && beat_ready)begin
          expected_offset=beats==0 ? address%8 : 0;
          assert(int'(byte_offset)==expected_offset && int'(row_index)==got)
            else $fatal(1,"row metadata mismatch address=%0d got=%0d index=%0d offset=%0d",address,got,row_index,byte_offset);
          valid_bytes=8-expected_offset;
          if(valid_bytes>bytes-got)valid_bytes=bytes-got;
          for(integer b=0;b<valid_bytes;b++)
            assert(rdata[(b+expected_offset)*8+:8]==8'((address+got+b)*37+11))
              else $fatal(1,"row payload mismatch");
          got+=valid_bytes;beats++;
        end
        if(cycles>32768)$fatal(1,"row reader timeout");
      end
      expected_beats=bytes>0 && bytes<=MAX_BYTES && address+bytes<=(1<<ADDR_W) ?
          (bytes+address%8+7)/8 : 0;
      expected_status=expected_beats==0 ? 1 : bad_beat>=0 ? 2 : 0;
      assert((LARGE_STREAM && bad_beat>=0 ?
          beats>=bad_beat+1 && beats<=expected_beats : beats==expected_beats) &&
          issues==beats && done_status==3'(expected_status) &&
          mem.count_q==0 && dut.pending==0)
        else $fatal(1,"row completion mismatch addr=%0d bytes=%0d beats=%0d issues=%0d status=%0d queue=%0d",address,bytes,beats,issues,done_status,mem.count_q);
      if(expected_status==2)assert(fault_addr==fault_target)else $fatal(1,"wrong first fault address");
      if(!stalled && expected_beats>=16 && !(LARGE_STREAM && bad_beat>=0))begin
        assert(peak_pending>=6 && last_issue-first_issue==expected_beats-1)
          else $fatal(1,"row stream did not sustain consecutive reads pending=%0d span=%0d beats=%0d",peak_pending,last_issue-first_issue,expected_beats);
      end
      $display("ROW_READER_PASS address=%0d bytes=%0d stalled=%0d bad_beat=%0d cycles=%0d peak_pending=%0d",address,bytes,stalled,bad_beat,cycles,peak_pending);
      @(negedge clk);
    end
  endtask
  initial begin
    start_valid=0;base=0;byte_count=0;stall_mode=0;inject_fault=0;fault_target=0;
    for(integer i=0;i<(1<<ADDR_W);i++)mem.mem[i]=8'(i*37+11);
    repeat(3)@(negedge clk);reset_n=1;
    for(integer s=0;s<2;s++)begin
      for(integer offset=0;offset<8;offset++)begin
        run(256+offset,128,1'(s),-1);run(512+offset,256,1'(s),-1);
        run(768+offset,1,1'(s),-1);
      end
      run(1024,256,1'(s),0);run(1024,256,1'(s),7);run(1024,256,1'(s),31);
      run((1<<ADDR_W)-1,1,1'(s),-1);run((1<<ADDR_W)-2,4,1'(s),-1);run(1024,0,1'(s),-1);
      run(1024,MAX_BYTES+1,1'(s),-1);run(1024,128,1'(s),-1);
      if(LARGE_STREAM)begin
        run(8192,16384,1'(s),-1);run(8194,16384,1'(s),-1);
        run(8192,16384,1'(s),0);run(8192,16384,1'(s),15);
        run(8192,16384,1'(s),16);run(8192,16384,1'(s),2047);
      end
    end
    $display("tb_npu_complex_l1_row_reader PASS");$finish;
  end
endmodule
