// Sustained stream contract: real mixed-FMA pipelines and beat/cycle L1.
module tb_npu_complex_mixed_fma_stream #(parameter bit SHARE_FMA = 1'b0,
  parameter int PHYSICAL_PIPELINES = 1, FP16_ELEMENTS = 1, STREAM_SLOTS = 16);
  import npu_engine_pkg::*;
  logic clk=0, reset_n=0;
  always #5 clk=~clk;
  logic task_valid=0,task_ready,done_valid;
  logic fp16=0,fixed_mode=0,add_mode=0,f2i_mode=0;
  logic [8:0] length=256;
  logic [20:0] row_stride=1024, src0_base=21'h1000;
  logic [7:0] done_status;
  logic [47:0] done_fault;
  logic [63:0] done_progress;
  logic req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  logic [20:0] req_addr;
  logic [63:0] req_wdata,rsp_rdata;
  logic [7:0] req_wstrb;
  logic [2:0] rsp_status;
  logic write_req_valid,write_req_ready,write_rsp_valid,write_rsp_ready;
  logic [20:0] write_req_addr;
  logic [63:0] write_req_wdata;
  logic [7:0] write_req_wstrb;
  logic [2:0] write_rsp_status;
  logic [7:0] l1_mem [0:32767];
  logic [31:0] cycle_count;
  integer simultaneous_l1_ops;
  logic [1:0] fv,fr,mv,mr,ai32;
  logic fma_core_eligible,fma_core_issue,fma_core_result;
  logic [1:0][63:0] fa,fb,fc,result;
  logic [1:0][4:0] frac;
  logic [1:0][22:0] tag,result_tag;

  npu_complex_mixed_fma_stream #(.RESIDENT_SLOTS(STREAM_SLOTS)) dut (
    .clk_i(clk),.reset_n(reset_n),.task_valid_i(task_valid),.task_ready_o(task_ready),
    .desc_valid_i(1'b1),.fp16_i(fp16),.add_i(add_mode),.convert_only_i(1'b0),
    .f2i_only_i(f2i_mode),.input_fixed_i(fixed_mode),.output_fixed_i(fixed_mode||f2i_mode),
    .input_fraction_bits_i(5'd4),.output_fraction_bits_i(5'd4),
    .src0_base_i(src0_base),.src1_base_i(21'h3000),.dst_base_i(21'h5000),
    .row_stride_i(row_stride),.length_i(length),.rows_i(6'd4),
    .done_valid_o(done_valid),.done_ready_i(1'b1),.done_status_o(done_status),
    .done_fault_addr_o(done_fault),.done_progress_o(done_progress),
    .write_intent_o(),.write_intent_addr_o(),
    .l1_req_valid_o(req_valid),.l1_req_ready_i(req_ready),.l1_req_write_o(req_write),
    .l1_req_addr_o(req_addr),.l1_req_wdata_o(req_wdata),.l1_req_wstrb_o(req_wstrb),
    .l1_rsp_valid_i(rsp_valid),.l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_rdata),.l1_rsp_status_i(rsp_status),
    .l1_write_req_valid_o(write_req_valid),
    .l1_write_req_ready_i(write_req_ready),
    .l1_write_req_addr_o(write_req_addr),
    .l1_write_req_wdata_o(write_req_wdata),
    .l1_write_req_wstrb_o(write_req_wstrb),
    .l1_write_rsp_valid_i(write_rsp_valid),
    .l1_write_rsp_ready_o(write_rsp_ready),
    .l1_write_rsp_status_i(write_rsp_status),
    .fma0_req_valid_o(fv[0]),
    .fma0_req_ready_i(fr[0]),
    .fma0_req_a_o(fa[0]),
    .fma0_req_b_o(fb[0]),
    .fma0_req_c_o(fc[0]),
    .fma0_req_a_i32_o(ai32[0]),
    .fma0_req_fraction_bits_o(frac[0]),
    .fma0_req_tag_o(tag[0]),
    .fma0_rsp_valid_i(mv[0]),
    .fma0_rsp_ready_o(mr[0]),
    .fma0_rsp_result_i(result[0]),
    .fma0_rsp_tag_i(result_tag[0]),
    .fma1_req_valid_o(fv[1]),
    .fma1_req_ready_i(fr[1]),
    .fma1_req_a_o(fa[1]),
    .fma1_req_b_o(fb[1]),
    .fma1_req_c_o(fc[1]),
    .fma1_req_a_i32_o(ai32[1]),
    .fma1_req_fraction_bits_o(frac[1]),
    .fma1_req_tag_o(tag[1]),
    .fma1_rsp_valid_i(mv[1]),
    .fma1_rsp_ready_o(mr[1]),
    .fma1_rsp_result_i(result[1]),
    .fma1_rsp_tag_i(result_tag[1])
  );
  if (SHARE_FMA) begin : g_shared_backend
  logic [1:0] pipe_valid,pipe_ready;
  logic [1:0][63:0] pipe_result;
  logic [1:0][22:0] pipe_tag;
  npu_complex_shared_fma_pipeline #(
    .PHYSICAL_PIPELINES(PHYSICAL_PIPELINES), .FP16_ELEMENTS(FP16_ELEMENTS)
  ) shared_fma (
    .clk_i(clk),.reset_n(reset_n),.clear_i(task_ready),.fp16_i(fp16),
    .s_valid_i(fv),.s_ready_o(fr),.s_a_i(fa),.s_b_i(fb),.s_c_i(fc),
    .s_a_i32_i(ai32),.s_fraction_i(frac),.s_tag_i(tag),
    .m_valid_o(pipe_valid),.m_ready_i(pipe_ready),
    .m_result_o(pipe_result),.m_tag_o(pipe_tag)
  );
  if (PHYSICAL_PIPELINES == 1) begin : g_shared_monitor
  assign fma_core_eligible=shared_fma.g_shared.u_fma.u_arithmetic.s_valid_i;
  assign fma_core_issue=shared_fma.g_shared.u_fma.u_arithmetic.s_valid_i &&
      shared_fma.g_shared.u_fma.u_arithmetic.s_ready_o;
  assign fma_core_result=shared_fma.g_shared.u_fma.u_arithmetic.m_valid_o &&
      shared_fma.g_shared.u_fma.u_arithmetic.m_ready_i;
  end else begin : g_parallel_monitor
    assign fma_core_eligible=|fv;
    assign fma_core_issue=|(fv&fr);
    assign fma_core_result=|(pipe_valid&pipe_ready);
  end
  for(genvar i=0;i<2;i++) begin : g_result
    npu_sync_fifo #(.WIDTH(87),.DEPTH(2),.CUT_READY(1'b1),.CIRCULAR_DEPTH2(1'b1)) fifo (
      .clk_i(clk),.reset_n(reset_n),.clear_i(task_ready),
      .s_valid_i(pipe_valid[i]),.s_ready_o(pipe_ready[i]),
      .s_data_i({pipe_tag[i],pipe_result[i]}),
      .m_valid_o(mv[i]),.m_ready_i(mr[i]),
      .m_data_o({result_tag[i],result[i]}),.empty_after_o()
    );
  end
  if (PHYSICAL_PIPELINES == 1) begin : g_shared_stability
  logic backend_blocked=0;
  logic [222:0] backend_packet;
  always @(posedge clk) begin
    if(!reset_n || task_ready) backend_blocked<=0;
    else begin
      if(backend_blocked && (!shared_fma.g_shared.request_valid ||
        {shared_fma.g_shared.selected,shared_fma.g_shared.selected_head}!=backend_packet))
        $fatal(1,"shared backend changed blocked packet");
      backend_blocked<=shared_fma.g_shared.request_valid && !shared_fma.g_shared.request_ready;
      if(shared_fma.g_shared.request_valid && !shared_fma.g_shared.request_ready)
        backend_packet<={shared_fma.g_shared.selected,shared_fma.g_shared.selected_head};
    end
  end
  end
  end else begin : g_independent_backends
  assign fma_core_eligible=|fv;
  assign fma_core_issue=|(fv&fr);
  assign fma_core_result=|(mv&mr);
  for(genvar i=0;i<2;i++) begin : g_fma
    npu_mixed_fma_pipeline #(.TAG_WIDTH(23)) fma (
      .clk_i(clk),.reset_n(reset_n),.clear_i(task_ready),
      .s_valid_i(fv[i]),.s_ready_o(fr[i]),.s_fp16_i(fp16),
      .s_a_i(fa[i]),.s_b_i(fb[i]),.s_c_i(fc[i]),
      .s_a_i32_i(ai32[i]),.s_a_fraction_bits_i(frac[i]),.s_tag_i(tag[i]),
      .m_valid_o(mv[i]),.m_ready_i(mr[i]),.m_result_o(result[i]),.m_tag_o(result_tag[i])
    );
  end
  end
  logic stall_mode;
  logic read_blocked=0, write_blocked=0;
  logic [20:0] blocked_read_addr;
  logic [91:0] blocked_write_request;
  integer blocked_cycles=0;
  always @(posedge clk) begin
    if(!reset_n) begin
      read_blocked<=0;
      write_blocked<=0;
    end
    else begin
      if(read_blocked && (!req_valid || req_addr!=blocked_read_addr))
        $fatal(1,"mixed stream changed a blocked read request");
      if(write_blocked && (!write_req_valid ||
          {write_req_addr,write_req_wdata,write_req_wstrb}!=blocked_write_request))
        $fatal(1,"mixed stream changed a blocked write request");
      read_blocked<=req_valid && !req_ready;
      write_blocked<=write_req_valid && !write_req_ready;
      if(req_valid && !req_ready) blocked_read_addr<=req_addr;
      if(write_req_valid && !write_req_ready) begin
        blocked_write_request<={write_req_addr,write_req_wdata,write_req_wstrb};
        blocked_cycles<=blocked_cycles+1;
      end
      if(req_valid && req_ready && write_req_valid && write_req_ready)
        simultaneous_l1_ops<=simultaneous_l1_ops+1;
    end
  end
  assign req_ready = (!stall_mode || cycle_count[2:0] != 3'd3) &&
                     (!rsp_valid || rsp_ready);
  assign write_req_ready = (!stall_mode || cycle_count[2:0] != 3'd5) &&
                           (!write_rsp_valid || write_rsp_ready);
  always_ff @(posedge clk) begin
    if(!reset_n) begin
      rsp_valid<=1'b0; write_rsp_valid<=1'b0;
      rsp_rdata<=64'd0; rsp_status<=3'd0; write_rsp_status<=3'd0;
      cycle_count<=0;
    end else begin
      cycle_count<=cycle_count+1'b1;
      if(rsp_valid && rsp_ready) rsp_valid<=1'b0;
      if(write_rsp_valid && write_rsp_ready) write_rsp_valid<=1'b0;
      if(req_valid && req_ready) begin
        if({1'b0,req_addr}+21'd7 >= 21'd32768) begin
          rsp_rdata<=64'd0; rsp_status<=3'd1;
        end else begin
          for(integer b=0;b<8;b++) rsp_rdata[b*8+:8]<=l1_mem[int'(req_addr)+b];
          rsp_status<=3'd0;
        end
        rsp_valid<=1'b1;
      end
      if(write_req_valid && write_req_ready) begin
        if({1'b0,write_req_addr}+21'd7 >= 21'd32768)
          write_rsp_status<=3'd1;
        else begin
          for(integer b=0;b<8;b++) if(write_req_wstrb[b])
            l1_mem[int'(write_req_addr)+b]<=write_req_wdata[b*8+:8];
          write_rsp_status<=3'd0;
        end
        write_rsp_valid<=1'b1;
      end
    end
  end
  task automatic put(input integer addr,input logic [31:0] data,input integer bytes);
    for(integer b=0;b<bytes;b++) l1_mem[addr+b]=data[b*8+:8];
  endtask
  function automatic logic [31:0] get(input integer addr,input integer bytes);
    logic [31:0] value;
    value=0;
    for(integer b=0;b<bytes;b++) value[b*8+:8]=l1_mem[addr+b];
    return value;
  endfunction
  task automatic run(input integer kind,input integer n);
    integer bytes,cycles,requests,fma_issues,fma_results,core_issues,core_results;
    integer core_eligible,output_gap,max_output_gap,last_output_cycle;
    integer first_core_issue,last_core_issue;
    integer first_write,last_write,write_beats;
    begin
      @(negedge clk);fp16=kind!=0;fixed_mode=kind==2;
      bytes=kind==0?4:2;row_stride=21'(bytes*512);
      length=9'(n);
      for(integer r=0;r<4;r++)
        for(integer lane=0;lane<512;lane++) begin
          put('h1000+r*int'(row_stride)+lane*bytes,kind==0?32'h3f800000:kind==1?32'h3c00:32'd16,bytes);
          put('h3000+r*int'(row_stride)+lane*bytes,kind==0?32'h40000000:kind==1?32'h4000:32'd32,bytes);
          put('h5000+r*int'(row_stride)+lane*bytes,add_mode ? (kind==0?32'h41100000:kind==1?32'h4880:32'd144) :
              (kind==0?32'h40400000:kind==1?32'h4200:32'd48),bytes);
        end
      task_valid=1;@(negedge clk);task_valid=0;
      cycles=0;requests=0;fma_issues=0;fma_results=0;core_issues=0;core_results=0;
      first_core_issue=-1;last_core_issue=-1;
      core_eligible=0;output_gap=0;max_output_gap=0;last_output_cycle=-1;
      first_write=-1;last_write=-1;write_beats=0;
      while(!done_valid && cycles<30000) begin
        @(posedge clk);cycles++;
        if(req_valid&&req_ready) requests++;
        if(write_req_valid&&write_req_ready)begin
          requests++;write_beats++;
          if(first_write<0)first_write=cycles;
          last_write=cycles;
        end
        if(|(fv&fr)) fma_issues++;
        if(fma_core_eligible) begin
          core_eligible++;
          if(fma_core_issue) begin
            core_issues++;
            if(first_core_issue<0)first_core_issue=cycles;
            last_core_issue=cycles;
          end
        end
        if(fma_core_result) core_results++;
        if(|(mv&mr)) begin
          fma_results++;
          if(last_output_cycle>=0) begin
            output_gap=cycles-last_output_cycle;
            if(output_gap>max_output_gap) max_output_gap=output_gap;
          end
          last_output_cycle=cycles;
        end
      end
      if(!done_valid || done_status!=NPU_STATUS_SUCCESS || done_fault!=0 || done_progress!=64'(4*n))
        $fatal(1,"mixed stream status=%h progress=%0d cycles=%0d",done_status,done_progress,cycles);
      for(integer r=0;r<4;r++)
        for(integer lane=0;lane<512;lane++)
          if(get('h5000+r*int'(row_stride)+lane*bytes,bytes) !=
             (lane<n ? (f2i_mode ? 32'd16 : add_mode ? (kind==0?32'h40400000:kind==1?32'h4200:32'd48) :
              (kind==0?32'h40a00000:kind==1?32'h4500:32'd80))
              : (add_mode ? (kind==0?32'h41100000:kind==1?32'h4880:32'd144) :
              (kind==0?32'h40400000:kind==1?32'h4200:32'd48))))
            $fatal(1,"mixed stream kind=%0d n=%0d row=%0d lane=%0d",kind,n,r,lane);
      $display("MIXED_STREAM kind=%0d length=%0d rows=4 cycles=%0d requests=%0d fma_issues=%0d fma_results=%0d core_issues=%0d core_results=%0d core_eligible=%0d max_output_gap=%0d stall=%0d",kind,n,cycles,requests,fma_issues,fma_results,core_issues,core_results,core_eligible,max_output_gap,stall_mode);
      $display("MIXED_OUTPUT_SUPPLY f2i=%0d kind=%0d length=%0d slots=%0d stall=%0d writes=%0d output_span=%0d task_cycles=%0d span_basis_points=%0d task_basis_points=%0d",
        f2i_mode,kind,n,STREAM_SLOTS,stall_mode,write_beats,last_write-first_write+1,
        cycles,write_beats*10000/(last_write-first_write+1),write_beats*10000/cycles);
      if(core_issues!=core_results)$fatal(1,"physical issue/result accounting mismatch");
      if(f2i_mode && (core_issues || fma_issues))$fatal(1,"pure F2I unnecessarily occupied FMA");
      if(f2i_mode && !stall_mode && STREAM_SLOTS>=16 && n>=255 &&
          write_beats*100 < (last_write-first_write+1)*95)
        $fatal(1,"F2I steady output utilization below 95%%");
      if(!f2i_mode && SHARE_FMA && PHYSICAL_PIPELINES==1 && FP16_ELEMENTS==1 && kind!=0 && n>=255 && core_issues*100<cycles*95)
        $fatal(1,"physical arithmetic task utilization below 95%%");
      if(!f2i_mode && SHARE_FMA && PHYSICAL_PIPELINES==1 && FP16_ELEMENTS==1 && kind==1 && n>=255 && 4*n*100<cycles*95)
        $fatal(1,"unpadded FP16 useful lane utilization below 95%%");
      $display("MIXED_PHYSICAL_UTIL kind=%0d length=%0d stall=%0d issues=%0d results=%0d issue_span=%0d task_cycles=%0d issue_span_pct=%0d task_pct=%0d useful_elements=%0d useful_task_basis_points=%0d",
        kind,n,stall_mode,core_issues,core_results,last_core_issue-first_core_issue+1,
        cycles,core_issues*100/(last_core_issue-first_core_issue+1),core_issues*100/cycles,
        4*n,4*n*10000/cycles);
      @(negedge clk);
    end
  endtask
  task automatic run_fault(input integer kind);
    integer cycles;
    begin
      @(negedge clk); fp16=kind!=0; fixed_mode=kind==2; length=256; row_stride=1024;
      src0_base=kind==0 ? 21'h7ff8 : 21'h7ff0;
      task_valid=1; @(negedge clk); task_valid=0;
      cycles=0;
      while(!done_valid && cycles<30000) begin @(posedge clk); cycles++; end
      if(!done_valid || done_status!=NPU_STATUS_ADDR_FAULT || done_fault!=48'h8000 ||
         dut.read_tag_m_valid || dut.write_tag_m_valid || req_valid ||
         write_req_valid || rsp_valid || write_rsp_valid)
        $fatal(1,"mixed fault did not drain status=%h fault=%h",done_status,done_fault);
      $display("MIXED_STREAM_FAULT_DRAIN cycles=%0d fault=%h",cycles,done_fault);
      @(negedge clk); src0_base=21'h1000;
    end
  endtask
  initial begin
    stall_mode=$test$plusargs("stall");
    add_mode=$test$plusargs("add");
    f2i_mode=$test$plusargs("f2i");
    $display("MIXED_STREAM_OPERATION add=%0d f2i=%0d shared=%0d",add_mode,f2i_mode,SHARE_FMA);
    simultaneous_l1_ops=0;
    repeat(4) @(posedge clk);@(negedge clk);reset_n=1;
    for(integer kind=0;kind<(f2i_mode?2:3);kind++) begin
      run(kind,1);run(kind,7);run(kind,8);run(kind,9);
      run(kind,15);run(kind,16);run(kind,31);run(kind,63);
      run(kind,255);run(kind,256);run(kind,511);
    end
    if(simultaneous_l1_ops==0)
      $fatal(1,"split L1 read/write clients never overlapped");
    $display("MIXED_STREAM_L1_OVERLAP simultaneous_read_write_cycles=%0d",
      simultaneous_l1_ops);
    for(integer kind=0;kind<(f2i_mode?2:3);kind++)begin run_fault(kind);run(kind,63);end
    run(0,256);
    if(stall_mode && blocked_cycles==0) $fatal(1,"stall was not exercised");
    $display("MIXED_STREAM_BACKPRESSURE blocked_cycles=%0d",blocked_cycles);
    $display("tb_npu_complex_mixed_fma_stream PASS");$finish;
  end
  initial begin #5000000;$fatal(1,"mixed stream timeout");end
endmodule
