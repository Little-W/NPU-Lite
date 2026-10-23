module tb_npu_mv_memory_path;
  parameter int TAG_DEPTH = 2;
  parameter int READ_LATENCY = 1;
  logic clk = 0;
  always #5 clk = ~clk;
  logic reset_n = 0;
  logic mv=0, mr, mw=0, mrv, mrr=1;
  logic [20:0] ma=0;
  logic [63:0] md=0, mrd;
  logic [7:0] ms=0;
  logic [2:0] mst;
  logic vv=0, vr, vw=0, vrv, vrr=1;
  logic [20:0] va=0;
  logic [63:0] vd=0, vrd;
  logic [7:0] vs=0;
  logic [2:0] vst;
  logic [1:0] lv, lr=3, lw, rv=0, rr;
  logic [41:0] la;
  logic [127:0] ld, rd=0;
  logic [15:0] ls;
  logic [5:0] rst=0;
  logic clear=0, ev=0, ehv=0, eha=0;
  logic [20:0] ea=0, eha_addr=0;
  logic [7:0] es=0;
  logic [31:0] hits, forwards;
  logic [$clog2(2*TAG_DEPTH+1)-1:0] outstanding;
  logic [3:0] occupancy;
  logic protocol_error;
  logic [63:0] mem [0:31];
  integer matrix_requests=0, vector_requests=0, cycles=0;
  logic reject_matrix_write=0;
  logic auto_matrix=0;
  integer auto_responses=0, supply_start, supply_cycles;
  logic [READ_LATENCY-1:0] delayed_valid='0;
  logic [63:0] delayed_data[READ_LATENCY];
  npu_mv_memory_path #(.RESPONSE_TAG_DEPTH(TAG_DEPTH)) dut (
    .clk_i(clk), .reset_n(reset_n), .protocol_error_clear_i(1'b0),
    .matrix_req_valid_i(mv), .matrix_req_ready_o(mr),
    .matrix_req_write_i(mw), .matrix_req_addr_i(ma),
    .matrix_req_wdata_i(md), .matrix_req_wstrb_i(ms),
    .matrix_pending_write_hazard_i(1'b0),
    .matrix_rsp_valid_o(mrv), .matrix_rsp_ready_i(mrr),
    .matrix_rsp_rdata_o(mrd), .matrix_rsp_status_o(mst),
    .vector_req_valid_i(vv), .vector_req_ready_o(vr),
    .vector_req_write_i(vw), .vector_req_addr_i(va),
    .vector_req_wdata_i(vd), .vector_req_wstrb_i(vs),
    .vector_rsp_valid_o(vrv), .vector_rsp_ready_i(vrr),
    .vector_rsp_rdata_o(vrd), .vector_rsp_status_o(vst),
    .l1_req_valid_o(lv), .l1_req_ready_i(lr), .l1_req_write_o(lw),
    .l1_req_addr_o(la), .l1_req_wdata_o(ld), .l1_req_wstrb_o(ls),
    .l1_rsp_valid_i(rv), .l1_rsp_ready_o(rr), .l1_rsp_rdata_i(rd),
    .l1_rsp_status_i(rst), .bypass_clear_i(clear),
    .external_write_valid_i(ev), .external_write_addr_i(ea),
    .external_write_byte_mask_i(es), .external_write_hazard_valid_i(ehv),
    .external_write_hazard_addr_i(eha_addr), .external_write_hazard_all_i(eha),
    .bypass_hit_count_o(hits), .vector_l1_count_o(forwards),
    .outstanding_o(outstanding), .bypass_occupancy_o(occupancy),
    .protocol_error_o(protocol_error)
  );
  // Matrix replies are manually released to exercise the exact admission
  // and insertion edges. Vector replies are an independent ordered L1 port.
  always @(posedge clk) if (reset_n) begin
    cycles <= cycles+1;
    if (cycles > 3000) $fatal(1,"memory path timeout");
    if (auto_matrix) begin
      if(READ_LATENCY==1)begin
        rv[0] <= lv[0] && lr[0];
        if(lv[0] && lr[0])rd[63:0] <= mem[la[7:3]];
      end else begin
        delayed_valid[0] <= lv[0] && lr[0];
        if(lv[0] && lr[0])delayed_data[0] <= mem[la[7:3]];
        for(integer stage=1;stage<READ_LATENCY-1;stage++)begin
          delayed_valid[stage] <= delayed_valid[stage-1];
          delayed_data[stage] <= delayed_data[stage-1];
        end
        rv[0] <= delayed_valid[READ_LATENCY-2];
        rd[63:0] <= delayed_data[READ_LATENCY-2];
      end
      rst[2:0] <= 0;
      if (rv[0] && rr[0]) begin
        if (rd[63:0] !== 64'(16+auto_responses))
          $fatal(1,"stream response reordered or dropped");
        auto_responses <= auto_responses+1;
      end
    end
    if (protocol_error) $fatal(1,"unexpected protocol error");
    if (lv[0] && lr[0]) begin
      matrix_requests <= matrix_requests+1;
      if (lw[0] && !reject_matrix_write)
        for (int b=0;b<8;b++) if (ls[b])
          mem[la[7:3]][b*8 +: 8] <= ld[b*8 +: 8];
    end
    if (rv[1] && rr[1]) rv[1] <= 0;
    if (lv[1] && lr[1]) begin
      if (rv[1] && !rr[1]) $fatal(1,"test Vector response queue full");
      vector_requests <= vector_requests+1;
      rv[1] <= 1;
      rd[127:64] <= mem[la[28:24]];
      rst[5:3] <= 0;
      if (lw[1]) for (int b=0;b<8;b++) if (ls[8+b])
        mem[la[28:24]][b*8 +: 8] <= ld[64+b*8 +: 8];
    end
  end
  task automatic tick(input int n=1);
    repeat(n) @(negedge clk);
  endtask
  task automatic request_matrix(input int addr, input logic [63:0] data,
                                input logic [7:0] mask=8'hff);
    int old_count;
    old_count=matrix_requests;
    @(negedge clk); mv=1; mw=1; ma=21'(addr); md=data; ms=mask;
    do @(posedge clk); while (!mr);
    @(negedge clk); mv=0;
    while(matrix_requests==old_count) @(negedge clk);
  endtask
  task automatic reply_matrix(input logic [2:0] status=0);
    @(negedge clk); rv[0]=1; rst[2:0]=status;
    do @(posedge clk); while (!rr[0]);
    @(negedge clk); rv[0]=0;
  endtask
  task automatic check_vector(input int addr, input logic [63:0] expected,
                              input int expect_hit=-1);
    int old_hits, old_requests;
    old_hits=hits; old_requests=vector_requests;
    @(negedge clk); vv=1; vw=0; va=21'(addr); vs=0;
    do @(posedge clk); while (!vr);
    @(negedge clk); vv=0;
    do @(posedge clk); while (!vrv);
    if (vst!=0 || vrd!==expected)
      $fatal(1,"Vector stale/misrouted response addr=%h actual=%h expected=%h",addr,vrd,expected);
    @(negedge clk);
    if (expect_hit==1 && (hits!=old_hits+1 || vector_requests!=old_requests))
      $fatal(1,"expected cache hit");
    if (expect_hit==0 && (hits!=old_hits || vector_requests!=old_requests+1))
      $fatal(1,"expected L1 fallback");
  endtask
  task automatic external_write(input int addr, input logic [63:0] data);
    ev=1; ea=21'(addr); es=8'hff; mem[addr/8]=data;
  endtask
  initial begin
    for (int i=0;i<32;i++) mem[i]=0;
    tick(3); reset_n=1; tick(2);
    request_matrix(16,64'h0102030405060708); reply_matrix(); tick(2);
    check_vector(16,64'h0102030405060708,1);
    // Partial writes retain the unrelated valid byte lanes.
    request_matrix(16,64'h1122334455667788,8'h0f); reply_matrix(); tick(2);
    check_vector(16,64'h0102030455667788,1);
    // Errors must not publish request data, including after an older hit.
    reject_matrix_write=1;
    request_matrix(16,64'hdeadbeefcafefeed); reply_matrix(3'd2);
    reject_matrix_write=0; tick(2);
    check_vector(16,64'h0102030455667788,0);
    // External overwrite on the response/admission edge wins over old fill.
    request_matrix(24,64'h1111222233334444);
    @(negedge clk); rv[0]=1; external_write(24,64'h9999aaaabbbbcccc);
    @(negedge clk); rv[0]=0; ev=0; tick(2);
    check_vector(24,64'h9999aaaabbbbcccc,0);
    // External overwrite on the following insertion edge also wins.
    request_matrix(32,64'h123456789abcdef0); reply_matrix();
    external_write(32,64'h0000111122223333); tick(); ev=0; tick();
    check_vector(32,64'h0000111122223333,0);
    // A newer Matrix write accepted before the older completion suppresses it.
    request_matrix(40,64'h100);
    request_matrix(40,64'h200);
    reply_matrix(); reply_matrix(); tick(2);
    check_vector(40,64'h200,1);
    // A newer write on the insertion edge invalidates the delayed old fill.
    request_matrix(48,64'h300);
    fork
      request_matrix(48,64'h400);
      begin tick(); reply_matrix(); end
    join
    reply_matrix(); tick(2);
    check_vector(48,64'h400,1);
    // Clear on admission and on insertion must discard the optional snoop.
    request_matrix(56,64'h500);
    @(negedge clk); clear=1; rv[0]=1;
    @(negedge clk); clear=0; rv[0]=0; tick(2);
    check_vector(56,64'h500,0);
    request_matrix(64,64'h600); reply_matrix(); clear=1; tick();clear=0; tick();
    check_vector(64,64'h600,0);
    // Stable completion metadata while downstream response is stalled.
    request_matrix(72,64'h700); mrr=0;
    @(negedge clk);rv[0]=1;tick(3);
    if (!mrv || mst!=0) $fatal(1,"lost backpressured Matrix response");
    external_write(72,64'h800); tick(); ev=0; mrr=1;
    @(negedge clk); rv[0]=0; tick(2);
    check_vector(72,64'h800,0);
    // Held external-write hazard forces an ordinary read even with a hit.
    request_matrix(80,64'h900);reply_matrix();tick(2);
    ehv=1;eha_addr=80;check_vector(80,64'h900,0);ehv=0;
    // Vector writes invalidate Matrix bytes; they must never expose old data.
    request_matrix(88,64'ha00);reply_matrix();tick(2);
    @(negedge clk);vv=1;vw=1;va=88;vd=64'hb00;vs=8'hff;
    do @(posedge clk);while(!vr);
    @(negedge clk);vv=0;
    do @(posedge clk);while(!vrv);
    tick(2);check_vector(88,64'hb00,0);
    // Request backpressure holds the exact write until L1 accepts it.
    lr[0]=0;
    fork
      request_matrix(96,64'hc00);
      begin tick(5);lr[0]=1; end
    join
    reply_matrix();tick(2);check_vector(96,64'hc00,1);
    // FIFO 队首是读、第二项是写时，Vector 也必须等待后面的写完成。
    // 只检查 Matrix 队首会从 bypass cache 提前返回旧值。
    request_matrix(112,64'hd00);reply_matrix();tick(2);
    check_vector(112,64'hd00,1);
    lr[0]=0;
    @(negedge clk);mv=1;mw=0;ma=128;ms=0;
    do @(posedge clk);while(!mr);
    @(negedge clk);mv=0;
    @(negedge clk);mv=1;mw=1;ma=112;md=64'he00;ms=8'hff;
    do @(posedge clk);while(!mr);
    @(negedge clk);mv=0;
    @(negedge clk);vv=1;vw=0;va=112;
    do @(posedge clk);while(!vr);
    @(negedge clk);vv=0;tick(3);
    if(vrv || lv[1])$fatal(1,"queued Matrix tail write did not block stale Vector read");
    lr[0]=1;tick(3);reply_matrix();tick(2);
    if(vrv || lv[1])$fatal(1,"Matrix write response still pending");
    reply_matrix();
    do @(posedge clk);while(!vrv);
    if(vst!=0 || vrd!==64'he00)$fatal(1,"queued tail write lost or bypass returned stale data");
    tick(2);
    $display("MV_QUEUED_TAIL_WRITE_HAZARD_PASS");
    if (outstanding!=0) $fatal(1,"outstanding count did not drain");
    // Sustained reads must preserve ordering and measure useful admission,
    // rather than count a nonempty request state as bus utilization.
    for (int i=16;i<32;i++) mem[i]=64'(i);
    @(negedge clk);auto_matrix=1;mv=1;mw=0;ms=0;ma=128;
    supply_start=cycles;
    for (int i=0;i<16;i++) begin
      do @(posedge clk);while(!mr);
      @(negedge clk);ma=21'(136+8*i);
    end
    mv=0;
    while(auto_responses<16) @(negedge clk);
    supply_cycles=cycles-supply_start;auto_matrix=0;rv[0]=0;tick(2);
    if (outstanding!=0) $fatal(1,"stream did not drain");
    if(TAG_DEPTH>=READ_LATENCY+1 && supply_cycles>16+READ_LATENCY+2)
      $fatal(1,"sustained supply contains avoidable admission bubbles");
    $display("MV_MEMORY_SUPPLY depth=%0d latency=%0d beats=16 cycles=%0d",TAG_DEPTH,READ_LATENCY,supply_cycles);
    $display("MV_MEMORY_PATH_PASS depth=%0d cycles=%0d matrix=%0d vector_l1=%0d hits=%0d",TAG_DEPTH,cycles,matrix_requests,vector_requests,hits);
    $finish;
  end
endmodule
