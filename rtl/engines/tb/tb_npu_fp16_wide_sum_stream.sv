module tb_npu_fp16_wide_sum_stream;
  import npu_engine_pkg::*;
  logic clk=0,reset_n=0,task_valid=0,task_ready,done_valid,done_ready=0;
  logic [19:0] src=0,dst=20'h800;
  logic [7:0] status;
  logic [47:0] fault;
  logic [63:0] progress;
  logic req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  logic [19:0] req_addr;
  logic [63:0] req_data,rsp_data;
  logic [7:0] req_strb;
  logic [2:0] rsp_status;
  integer consecutive=0,maximum_consecutive=0,accepted=0,retired=0;
  logic held=0;
  logic [92:0] held_request;
  wire stall=$test$plusargs("stall");
  always #5 clk=~clk;
  npu_complex_fp16_wide_sum_stream dut (
    .clk_i(clk),.reset_n,.clear_i(1'b0),.task_valid_i(task_valid),.desc_valid_i(1'b1),.task_ready_o(task_ready),
    .src_base_i(src),.dst_base_i(dst),.src_row_stride_i(20'd512),.dst_row_stride_i(20'd8),
    .length_i(9'd256),.rows_i(6'd1),.slice_role_i(3'd0),.done_valid_o(done_valid),.done_ready_i(done_ready),
    .done_status_o(status),.done_fault_addr_o(fault),.done_progress_o(progress),.write_intent_o(),.write_intent_addr_o(),
    .l1_req_valid_o(req_valid),.l1_req_ready_i(req_ready),.l1_req_write_o(req_write),.l1_req_addr_o(req_addr),
    .l1_req_wdata_o(req_data),.l1_req_wstrb_o(req_strb),.l1_rsp_valid_i(rsp_valid),.l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_data),.l1_rsp_status_i(rsp_status)
  );
  npu_pipelined_memory_model #(.MEM_BYTES(4096)) mem (
    .clk_i(clk),.reset_n,.stall_mode_i(stall),.req_valid_i(req_valid),.req_ready_o(req_ready),
    .req_write_i(req_write),.req_addr_i(req_addr),.req_wdata_i(req_data),.req_wstrb_i(req_strb),
    .rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),.rsp_rdata_o(rsp_data),.rsp_status_o(rsp_status)
  );
  always @(posedge clk) if(reset_n) begin
    if(held&&(!req_valid||{req_write,req_addr,req_data,req_strb}!==held_request))
      $fatal(1,"wide SUM changed request during backpressure");
    held<=req_valid&&!req_ready;
    held_request<={req_write,req_addr,req_data,req_strb};
    if(req_valid&&req_ready) accepted++;
    if(rsp_valid&&rsp_ready) retired++;
    if(req_valid&&req_ready&&!req_write) begin
      consecutive++;
      if(consecutive>maximum_consecutive) maximum_consecutive=consecutive;
    end else consecutive=0;
  end
  task automatic run(input logic[7:0] expected_status,input logic[47:0] expected_fault);
    integer timeout;
    logic [119:0] expected_done;
    @(negedge clk);task_valid=1;
    while(!task_ready) @(negedge clk);
    @(negedge clk);task_valid=0;timeout=0;
    while(!done_valid&&timeout<1000) begin @(negedge clk);timeout++;end
    if(!done_valid||status!=expected_status||fault!=expected_fault)
      $fatal(1,"wide SUM status=%0d expected=%0d fault=%h expected=%h",status,expected_status,fault,expected_fault);
    if(accepted!=retired) $fatal(1,"wide SUM finished before draining accepted=%0d retired=%0d",accepted,retired);
    expected_done={status,fault,progress};
    repeat(3) begin
      @(negedge clk);
      if(!done_valid||{status,fault,progress}!==expected_done||req_valid)
        $fatal(1,"wide SUM completion changed under backpressure");
    end
    if(expected_status==NPU_STATUS_SUCCESS&&progress!=1) $fatal(1,"wide SUM progress");
    @(negedge clk);done_ready=1;
    @(negedge clk);done_ready=0;
  endtask
  initial begin
    for(int i=0;i<4096;i++) mem.mem[i]=0;
    for(int i=0;i<256;i++) begin mem.mem[i*2]=0;mem.mem[i*2+1]=8'h3c;end
    repeat(3) @(negedge clk);reset_n=1;
    run(NPU_STATUS_SUCCESS,0);
    if({mem.mem['h803],mem.mem['h802],mem.mem['h801],mem.mem['h800]}!==32'h43800000)
      $fatal(1,"wide SUM normal output");
    if(!stall&&maximum_consecutive!=64) $fatal(1,"read pipeline contains bubbles: consecutive=%0d",maximum_consecutive);
    src=20'hf00;run(NPU_STATUS_ADDR_FAULT,48'h1000);
    src=0;dst=20'h1000;run(NPU_STATUS_ADDR_FAULT,48'h1000);
    dst=20'h800;run(NPU_STATUS_SUCCESS,0);
    $display("FP16_WIDE_SUM_STREAM_PASS stall=%0d max_consecutive=%0d accepted=%0d retired=%0d",stall,maximum_consecutive,accepted,retired);
    $finish;
  end
  initial begin #1000000;$fatal(1,"wide SUM stream watchdog");end
endmodule
