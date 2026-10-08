// Sustained stream contract: real mixed-FMA pipelines and beat/cycle L1.
module tb_npu_complex_mixed_fma_stream #(parameter bit SHARE_FMA = 1'b0);
  import npu_engine_pkg::*;
  logic clk=0, reset_n=0;
  always #5 clk=~clk;
  logic task_valid=0,task_ready,done_valid;
  logic fp16=0,fixed_mode=0;
  logic [8:0] length=256;
  logic [19:0] row_stride=1024, src0_base=20'h1000;
  logic [7:0] done_status;
  logic [47:0] done_fault;
  logic [63:0] done_progress;
  logic req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  logic [19:0] req_addr;
  logic [63:0] req_wdata,rsp_rdata;
  logic [7:0] req_wstrb;
  logic [2:0] rsp_status;
  logic [1:0] fv,fr,mv,mr,ai32;
  logic [1:0][63:0] fa,fb,fc,result;
  logic [1:0][4:0] frac;
  logic [1:0][22:0] tag,result_tag;

  npu_complex_mixed_fma_stream dut (
    .clk_i(clk),.reset_n(reset_n),.task_valid_i(task_valid),.task_ready_o(task_ready),
    .desc_valid_i(1'b1),.fp16_i(fp16),.add_i(1'b0),.convert_only_i(1'b0),
    .f2i_only_i(1'b0),.input_fixed_i(fixed_mode),.output_fixed_i(fixed_mode),
    .input_fraction_bits_i(5'd4),.output_fraction_bits_i(5'd4),
    .src0_base_i(src0_base),.src1_base_i(20'h3000),.dst_base_i(20'h5000),
    .row_stride_i(row_stride),.length_i(length),.rows_i(6'd4),
    .done_valid_o(done_valid),.done_ready_i(1'b1),.done_status_o(done_status),
    .done_fault_addr_o(done_fault),.done_progress_o(done_progress),
    .write_intent_o(),.write_intent_addr_o(),
    .l1_req_valid_o(req_valid),.l1_req_ready_i(req_ready),.l1_req_write_o(req_write),
    .l1_req_addr_o(req_addr),.l1_req_wdata_o(req_wdata),.l1_req_wstrb_o(req_wstrb),
    .l1_rsp_valid_i(rsp_valid),.l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_rdata),.l1_rsp_status_i(rsp_status),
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
  npu_complex_shared_fma_pipeline shared_fma (
    .clk_i(clk),.reset_n(reset_n),.clear_i(task_ready),.fp16_i(fp16),
    .s_valid_i(fv),.s_ready_o(fr),.s_a_i(fa),.s_b_i(fb),.s_c_i(fc),
    .s_a_i32_i(ai32),.s_fraction_i(frac),.s_tag_i(tag),
    .m_valid_o(pipe_valid),.m_ready_i(pipe_ready),
    .m_result_o(pipe_result),.m_tag_o(pipe_tag)
  );
  for(genvar i=0;i<2;i++) begin : g_result
    npu_sync_fifo #(.WIDTH(87),.DEPTH(2),.CUT_READY(1'b1),.CIRCULAR_DEPTH2(1'b1)) fifo (
      .clk_i(clk),.reset_n(reset_n),.clear_i(task_ready),
      .s_valid_i(pipe_valid[i]),.s_ready_o(pipe_ready[i]),
      .s_data_i({pipe_tag[i],pipe_result[i]}),
      .m_valid_o(mv[i]),.m_ready_i(mr[i]),
      .m_data_o({result_tag[i],result[i]}),.empty_after_o()
    );
  end
  logic backend_blocked=0;
  logic [222:0] backend_packet;
  always @(posedge clk) begin
    if(!reset_n || task_ready) backend_blocked<=0;
    else begin
      if(backend_blocked && (!shared_fma.request_valid ||
        {shared_fma.selected,shared_fma.selected_head}!=backend_packet))
        $fatal(1,"shared backend changed blocked packet");
      backend_blocked<=shared_fma.request_valid && !shared_fma.request_ready;
      if(shared_fma.request_valid && !shared_fma.request_ready)
        backend_packet<={shared_fma.selected,shared_fma.selected_head};
    end
  end
  end else begin : g_independent_backends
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
  logic blocked=0;
  logic [92:0] blocked_request;
  integer blocked_cycles=0;
  always @(posedge clk) begin
    if(!reset_n) blocked<=0;
    else begin
      if(blocked && (!req_valid || {req_write,req_addr,req_wdata,req_wstrb}!=blocked_request))
        $fatal(1,"mixed stream changed a blocked request");
      blocked<=req_valid && !req_ready;
      if(req_valid && !req_ready) begin
        blocked_request<={req_write,req_addr,req_wdata,req_wstrb};
        blocked_cycles<=blocked_cycles+1;
      end
    end
  end
  npu_pipelined_memory_model #(.ADDR_W(20),.MEM_BYTES(32768),
    .QUEUE_DEPTH(16),.RESPONSE_LATENCY(1)) l1 (
    .clk_i(clk),.reset_n(reset_n),.stall_mode_i(stall_mode),
    .req_valid_i(req_valid),.req_ready_o(req_ready),.req_write_i(req_write),
    .req_addr_i(req_addr),.req_wdata_i(req_wdata),.req_wstrb_i(req_wstrb),
    .rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),
    .rsp_rdata_o(rsp_rdata),.rsp_status_o(rsp_status)
  );
  task automatic put(input integer addr,input logic [31:0] data,input integer bytes);
    for(integer b=0;b<bytes;b++) l1.mem[addr+b]=data[b*8+:8];
  endtask
  function automatic logic [31:0] get(input integer addr,input integer bytes);
    logic [31:0] value;
    value=0;
    for(integer b=0;b<bytes;b++) value[b*8+:8]=l1.mem[addr+b];
    return value;
  endfunction
  task automatic run(input integer kind,input integer n);
    integer bytes,cycles,requests,fma_issues;
    begin
      @(negedge clk);fp16=kind!=0;fixed_mode=kind==2;
      bytes=kind==0?4:2;row_stride=20'(bytes*256);
      length=9'(n);
      for(integer r=0;r<4;r++)
        for(integer lane=0;lane<256;lane++) begin
          put('h1000+r*int'(row_stride)+lane*bytes,kind==0?32'h3f800000:kind==1?32'h3c00:32'd16,bytes);
          put('h3000+r*int'(row_stride)+lane*bytes,kind==0?32'h40000000:kind==1?32'h4000:32'd32,bytes);
          put('h5000+r*int'(row_stride)+lane*bytes,kind==0?32'h40400000:kind==1?32'h4200:32'd48,bytes);
        end
      task_valid=1;@(negedge clk);task_valid=0;
      cycles=0;requests=0;fma_issues=0;
      while(!done_valid && cycles<30000) begin
        @(posedge clk);cycles++;
        if(req_valid&&req_ready) requests++;
        if(fv[0]&&fr[0]) fma_issues++;
      end
      if(!done_valid || done_status!=NPU_STATUS_SUCCESS || done_fault!=0 || done_progress!=64'(4*n))
        $fatal(1,"mixed stream status=%h progress=%0d cycles=%0d",done_status,done_progress,cycles);
      for(integer r=0;r<4;r++)
        for(integer lane=0;lane<256;lane++)
          if(get('h5000+r*int'(row_stride)+lane*bytes,bytes) !=
             (lane<n ? (kind==0?32'h40a00000:kind==1?32'h4500:32'd80)
                     : (kind==0?32'h40400000:kind==1?32'h4200:32'd48)))
            $fatal(1,"mixed stream kind=%0d n=%0d row=%0d lane=%0d",kind,n,r,lane);
      $display("MIXED_STREAM kind=%0d length=%0d rows=4 cycles=%0d requests=%0d fma_issues=%0d stall=%0d",kind,n,cycles,requests,fma_issues,stall_mode);
      @(negedge clk);
    end
  endtask
  task automatic run_fault;
    integer cycles;
    begin
      @(negedge clk); fp16=0; fixed_mode=0; length=256; row_stride=1024;
      src0_base=20'h7ff8;
      task_valid=1; @(negedge clk); task_valid=0;
      cycles=0;
      while(!done_valid && cycles<30000) begin @(posedge clk); cycles++; end
      if(!done_valid || done_status!=NPU_STATUS_ADDR_FAULT || done_fault!=48'h8000 ||
         l1.count_q!=0 || req_valid || rsp_valid)
        $fatal(1,"mixed fault did not drain status=%h fault=%h pending=%0d",done_status,done_fault,l1.count_q);
      $display("MIXED_STREAM_FAULT_DRAIN cycles=%0d fault=%h",cycles,done_fault);
      @(negedge clk); src0_base=20'h1000;
    end
  endtask
  initial begin
    stall_mode=$test$plusargs("stall");
    repeat(4) @(posedge clk);@(negedge clk);reset_n=1;
    for(integer kind=0;kind<3;kind++) begin run(kind,256);run(kind,255);end
    run_fault(); run(0,256);
    if(stall_mode && blocked_cycles==0) $fatal(1,"stall was not exercised");
    $display("MIXED_STREAM_BACKPRESSURE blocked_cycles=%0d",blocked_cycles);
    $display("tb_npu_complex_mixed_fma_stream PASS");$finish;
  end
  initial begin #5000000;$fatal(1,"mixed stream timeout");end
endmodule
