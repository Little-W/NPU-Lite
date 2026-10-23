module tb_l1_bank_parallel #(parameter int unsigned BANKS=4, CLIENTS=5);
  import npu_rtl_pkg::*;
  localparam int C = CLIENTS;
  // 每个客户端有独立的 512-byte 区域；覆盖原生 256-bit DMA 的全部 15 个客户端。
  localparam int BYTES = ((C*512+4095)/4096)*4096;
  localparam int N = 128;
  logic clk;
  initial clk = 0;
  always #5 clk = !clk;
  logic reset_n = 0;
  logic [C-1:0] req_valid, req_ready, req_write, rsp_valid, rsp_ready;
  logic [C*21-1:0] req_addr;
  logic [C*64-1:0] req_wdata, rsp_rdata;
  logic [C*8-1:0] req_wstrb;
  logic [C*3-1:0] rsp_status;
  wire unused_panel_ready, unused_panel_rsp_valid;
  wire [2047:0] unused_panel_rdata;
  wire [2:0] unused_panel_status;
  logic idle;
  logic [C-1:0] write_pending;
  wire unused_panel_write_pending;
  logic [63:0] shadow [BYTES/8];
  logic [63:0] expected [C][512];
  logic [2:0] expected_status [C][512];
  int sent [C], received [C];
  int same_cycles, colored_cycles, rw_cycles, ww_cycles, alias_cycles;
  int random_seed = 32'h143829;
  npu_l1buf #(.CLIENTS(C), .L1_BYTES(BYTES), .BANKS(BANKS)) dut (
    .clk_i(clk), .reset_n(reset_n),
    .req_valid_i(req_valid), .req_ready_o(req_ready), .req_write_i(req_write),
    .req_addr_i(req_addr), .req_wdata_i(req_wdata), .req_wstrb_i(req_wstrb),
    .rsp_valid_o(rsp_valid), .rsp_ready_i(rsp_ready),
    .rsp_rdata_o(rsp_rdata), .rsp_status_o(rsp_status),
    .panel_req_valid_i(1'b0), .panel_req_ready_o(unused_panel_ready), .panel_req_write_i(1'b0),
    .panel_req_b_only_i(1'b0),
    .panel_req_compact_a_i(1'b0),
    .panel_req_dtype_i(NPU_DTYPE_INT8), .panel_req_a_base_i(20'd0),
    .panel_req_b_base_i(20'd0), .panel_req_c_base_i(20'd0),
    .panel_req_group_i(15'd0), .panel_req_pair_i(3'd0), .panel_req_wdata_i('0),
    .panel_rsp_valid_o(unused_panel_rsp_valid), .panel_rsp_ready_i(1'b1), .panel_rsp_rdata_o(unused_panel_rdata),
    .panel_rsp_status_o(unused_panel_status), .write_pending_o(write_pending), .panel_write_pending_o(unused_panel_write_pending), .l1_idle_o(idle)
  );

`ifndef L1_SERIAL_BASELINE
  for (genvar b = 0; b < BANKS; b++) begin : g_check_bank
    always @(posedge clk or negedge reset_n)
      if (reset_n && dut.bank_read_enable[b] && dut.bank_write_enable[b]
          && dut.bank_read_row[b] == dut.bank_write_row[b])
        $fatal(1, "same-address 1R1W collision on bank %0d", b);
  end
`endif

  task automatic write_word(input int address, input logic [63:0] data);
    @(negedge clk);
    req_valid = 1; req_write = 1; req_addr = '0; req_addr[20:0] = 21'(address);
    req_wdata = '0; req_wdata[63:0] = data; req_wstrb = '1;
    do @(posedge clk); while (!req_ready[0]);
    @(negedge clk); req_valid = '0;
    do @(posedge clk); while (!rsp_valid[0]);
    if (rsp_status[2:0] != NPU_L1_OK) $fatal(1, "initial write failed");
    shadow[address/8] = data;
    @(negedge clk);
  endtask

  task automatic stream(input string label, input logic [19:0] a0, input logic [19:0] a1,
                        input logic [1:0] writes, output int cycles);
    @(negedge clk);
    for (int c=0;c<C;c++) begin sent[c]=0;received[c]=0; end
    req_valid='0; req_write='0; req_write[1:0]=writes;
    req_addr='0; req_addr[20:0]=21'(a0);req_addr[41:21]=21'(a1);
    req_wdata='0; req_wdata[63:0]=64'h1357;req_wdata[127:64]=64'h1357;
    req_wstrb='1; rsp_ready='1; cycles=0;
    while (received[0] < N || received[1] < N) begin
      req_valid[0]=sent[0]<N; req_valid[1]=sent[1]<N;
      @(posedge clk);
      for (int c=0;c<2;c++) begin
        if(req_valid[c] && req_ready[c]) sent[c]++;
        if(rsp_valid[c] && rsp_ready[c]) begin
          if(received[c]>=sent[c] || rsp_status[c*3+:3]!=NPU_L1_OK ||
             rsp_rdata[c*64+:64] !== (writes[c] ? 64'd0 : 64'h1357))
            $fatal(1,"stream %s response mismatch client=%0d",label,c);
          received[c]++;
        end
      end
      cycles++;
      if(cycles>4*N+30) $fatal(1,"stream timeout %s",label);
      @(negedge clk);
    end
    req_valid='0;
    repeat(3) @(negedge clk);
    if(!idle) $fatal(1,"L1 not idle after stream");
    $display("L1_BANK_PERF case=%s requests=%0d cycles=%0d",label,2*N,cycles);
  endtask

  task automatic randomized;
    int cycle,total_received;
    logic [C-1:0] accepted;
    logic [63:0] held [C];
    logic [2:0] held_status [C];
    logic [C-1:0] stalled;
    @(negedge clk);
    req_valid='0; rsp_ready='0; stalled='0; accepted='1;
    for(int c=0;c<C;c++) begin sent[c]=0;received[c]=0; end
    cycle=0;total_received=0;
    while(total_received<C*N) begin
      for(int c=0;c<C;c++) begin
        if(accepted[c] || !req_valid[c]) begin
          req_valid[c]=sent[c]<N && ($urandom_range(0,3)!=0);
          // Disjoint client regions keep the software scoreboard independent
          // of arbitration while exercising all bank indices and byte masks.
          req_addr[c*21+:21]=21'(c*512+$urandom_range(0,63)*8);
          if(sent[c]%29==5) req_addr[c*21+:21]=21'(BYTES+8*c);
          if(sent[c]%31==7) req_addr[c*21+:21]=21'(c*512+3);
          req_write[c]=$urandom_range(0,1)!=0;
          req_wdata[c*64+:64]={$urandom,$urandom};
          req_wstrb[c*8+:8]=8'($urandom);
        end
        // One blocked consumer must not stall unrelated clients.
        rsp_ready[c]=(c!=0 || cycle%40>=20) && $urandom_range(0,3)!=0;
      end
      @(posedge clk);
      accepted=req_valid & req_ready;
      for(int c=0;c<C;c++) begin
        int address;
        if(stalled[c] && (!rsp_valid[c] || rsp_rdata[c*64+:64]!==held[c]
                            || rsp_status[c*3+:3]!==held_status[c]))
          $fatal(1,"response changed under backpressure client=%0d",c);
        if(accepted[c]) begin
          address=int'(req_addr[c*21+:21]);
          expected_status[c][sent[c]]=address%8 != 0 ? NPU_L1_PROTOCOL_ERROR
              : address>=BYTES ? NPU_L1_ADDR_FAULT : NPU_L1_OK;
          expected[c][sent[c]]=0;
          if(expected_status[c][sent[c]]==NPU_L1_OK) begin
            if(req_write[c]) begin
              for(int b=0;b<8;b++)
                if(req_wstrb[c*8+b]) shadow[address/8][b*8+:8]=req_wdata[c*64+b*8+:8];
            end else expected[c][sent[c]]=shadow[address/8];
          end
          sent[c]++;
        end
        if(rsp_valid[c] && rsp_ready[c]) begin
          if(received[c]>=sent[c] || rsp_status[c*3+:3]!==expected_status[c][received[c]]
              || rsp_rdata[c*64+:64]!==expected[c][received[c]])
            $fatal(1,"random response mismatch client=%0d response=%0d",c,received[c]);
          received[c]++;
          total_received++;
        end
        stalled[c]=rsp_valid[c] && !rsp_ready[c];
        held[c]=rsp_rdata[c*64+:64]; held_status[c]=rsp_status[c*3+:3];
      end
      cycle++;
      if(cycle>10000) $fatal(1,"random requests did not drain");
      @(negedge clk);
    end
    req_valid='0; rsp_ready='1;
    repeat(3) @(negedge clk);
    if(!idle) $fatal(1,"L1 not idle after randomized requests");
    $display("L1_BANK_RANDOM requests=%0d cycles=%0d",C*N,cycle);
  endtask

  // 空闲快照不得跨越新入队、RAM 访问或未消费的响应而误报。
  task automatic idle_quiescence;
    @(negedge clk);
    repeat(4) @(negedge clk);
    if(!idle) $fatal(1,"idle did not assert after reset drain");
    rsp_ready='0; req_valid=1; req_write=1; req_addr='0;
    req_wdata[63:0]=64'h1357; req_wstrb='1;
    #1;
    if(idle) $fatal(1,"new request did not immediately revoke idle");
    do @(posedge clk); while(!req_ready[0]);
    @(negedge clk); req_valid=0;
    #1;
    if(idle) $fatal(1,"old empty snapshot survived accepted request");
    repeat(12) begin
      @(negedge clk);
      if(idle) $fatal(1,"idle asserted before blocked response was consumed");
    end
    if(!rsp_valid[0]) $fatal(1,"idle test write did not complete");
    rsp_ready='1;
    @(posedge clk);
    repeat(4) @(negedge clk);
    if(!idle) $fatal(1,"idle did not recover after response drain");
    $display("PASS: conservative idle snapshot and immediate request revoke");
  endtask

  task automatic queued_write_hazard;
    int responses [C];
    int total;
    // 其他客户端占用同一 bank 的轮转时隙，让本客户端的读和写同时排队。
    // 不依赖内部响应 FIFO 深度或额度是在入队还是执行时分配。
    // 先让最高编号客户端完成一次读，确保轮转从编号 0 开始。
    @(negedge clk); rsp_ready='1; req_addr='0; req_write='0;
    req_valid='0; req_valid[C-1]=1;
    do @(posedge clk); while(!req_ready[C-1]);
    @(negedge clk); req_valid='0;
    do @(posedge clk); while(!rsp_valid[C-1]);
    repeat(4) @(negedge clk);
    @(negedge clk); rsp_ready='1; req_addr='0; req_write='0;
    req_valid='1; req_wdata='0; req_wdata[63:0]=64'h2468; req_wstrb='1;
    for(int c=0;c<C;c++) responses[c]=0;
    @(posedge clk);
    if(req_ready!='1) $fatal(1,"hazard competitors were not accepted");
    @(negedge clk); req_valid='d1;
    @(posedge clk);
    if(!req_ready[0]) $fatal(1,"hazard read not accepted");
    @(negedge clk); req_write[0]=1;
    @(posedge clk);
    if(!req_ready[0]) $fatal(1,"hazard tail write not accepted");
    @(negedge clk); req_valid='0;
    if(dut.request_write_q[0] || !dut.request_write_mem[0][!dut.request_head_q[0]])
      $fatal(1,"hazard test did not queue a write behind a read");
    // 15 clients 时至少有 6 个竞争时隙，覆盖头读尚未发射的尾写。
    total=0;
    while(total<C+2) begin
      if(dut.request_count_q[0]!=0 &&
         (dut.request_write_mem[0][dut.request_head_q[0]] || dut.request_count_q[0]==2))
        if(!write_pending[0]) $fatal(1,"queued write lost hazard");
      @(posedge clk);
      for(int c=0;c<C;c++) if(rsp_valid[c]) begin
        if(rsp_status[c*3+:3]!=NPU_L1_OK) $fatal(1,"hazard response failed");
        responses[c]++; total++;
      end
      @(negedge clk);
    end
    for(int c=0;c<C;c++)
      if(responses[c]!=(c==0 ? 3:1)) $fatal(1,"hazard response count mismatch");
    repeat(4) @(negedge clk);
    if(!idle || (|write_pending)) $fatal(1,"write hazard did not drain");
    req_valid=1; req_write=0;
    do @(posedge clk); while(!req_ready[0]);
    @(negedge clk); req_valid=0;
    do @(posedge clk); while(!rsp_valid[0]);
    if(rsp_rdata[63:0]!=64'h2468) $fatal(1,"queued write did not commit");
    @(negedge clk);
    $display("PASS: L1 FIFO-tail and committed-write hazard lifetime");
  endtask

  // 以外部握手守恒关系复核全部额度，覆盖满/空与同拍入队消费。
  integer inflight [C];
  always @(posedge clk) begin
    for(int c=0;c<C;c++) begin
      if(!reset_n) inflight[c]=0;
      else begin
        if(inflight[c] != int'(dut.reserved_count_q[c]))
          $fatal(1,"credit conservation mismatch client=%0d expected=%0d actual=%0d",
                 c,inflight[c],dut.reserved_count_q[c]);
        if(inflight[c] != int'(dut.request_count_q[c])+int'(dut.completion_banked_valid_q[c])+
             int'(dut.completion_issue_valid_q[c])+int'(dut.completion_valid_q[c])+
             int'(dut.response_stage_valid_q[c])+int'(dut.rsp_count_q[c]))
          $fatal(1,"credit pipeline accounting mismatch client=%0d",c);
        inflight[c] += int'(req_valid[c] && req_ready[c]) - int'(rsp_valid[c] && rsp_ready[c]);
        if(inflight[c]<0 || inflight[c]>8) $fatal(1,"unbounded inflight requests client=%0d",c);
      end
    end
  end

  task automatic saturated_response;
    int accepted, consumed, cycles;
    @(negedge clk); rsp_ready='0; req_valid='d1; req_write='0; req_addr='0;
    accepted=0;cycles=0;
    while(accepted<8) begin
      @(posedge clk); if(req_ready[0]) accepted++;
      @(negedge clk); cycles++;
      if(cycles>40) $fatal(1,"response reservation fill timeout");
    end
    req_valid='0;
    repeat(20) begin
      @(negedge clk);
      if(req_ready[0] || !rsp_valid[0] || idle)
        $fatal(1,"response saturation lost admission protection");
    end
    consumed=0; rsp_ready='1;
    while(consumed<accepted) begin
      @(posedge clk); if(rsp_valid[0]) begin
        if(rsp_status[2:0]!=NPU_L1_OK || rsp_rdata[63:0]!=64'h2468)
          $fatal(1,"response saturation data/status mismatch");
        consumed++;
      end
      @(negedge clk);
    end
    repeat(4) @(negedge clk);
    if(!idle || !req_ready[0]) $fatal(1,"response saturation did not drain");
    $display("PASS: eight reserved responses survive prolonged backpressure");
  endtask

  initial begin
    req_valid='0; req_write='0;req_addr='0;req_wdata='0;req_wstrb='0;rsp_ready='1;
    random_seed=$urandom(random_seed);
    repeat(3) @(negedge clk); reset_n=1;
    for(int w=0;w<BYTES/8;w++) write_word(w*8,64'h1357);
    stream("read_same_bank",0,128,2'b00,same_cycles);
    stream("read_colored_banks",0,20'(BANKS*4),2'b00,colored_cycles);
    stream("read_write_distinct_rows",0,128,2'b10,rw_cycles);
    stream("write_same_bank",0,128,2'b11,ww_cycles);
    stream("read_write_alias",0,0,2'b10,alias_cycles);
`ifndef L1_SERIAL_BASELINE
    if(colored_cycles*18>=same_cycles*10 || rw_cycles*18>=same_cycles*10)
      $fatal(1,"bank separation and 1R1W must approach twice the conflicting throughput");
    if(ww_cycles<2*N || alias_cycles<2*N) $fatal(1,"conflicting requests were not serialized");
`endif
    randomized();
    idle_quiescence();
    queued_write_hazard();
    saturated_response();
    $display("PASS: bank arbitration, 1R1W hazards, byte writes, ordered responses and backpressure");
    $finish;
  end
  initial begin #1000000; $fatal(1,"global timeout"); end
endmodule
