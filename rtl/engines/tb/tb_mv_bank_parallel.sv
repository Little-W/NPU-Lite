module tb_mv_bank_parallel;
  import npu_rtl_pkg::*;
  logic clk, reset_n=0;
  initial clk=0;
  always #5 clk=!clk;
  logic [1:0] source_valid, source_ready, source_write, source_rsp_valid, source_rsp_ready;
  logic [39:0] source_addr;
  logic [127:0] source_wdata, source_rdata;
  logic [15:0] source_wstrb;
  logic [5:0] source_status;
  logic [2:0] outstanding;
  logic protocol_error, clear_cache;
  logic [1:0] req_valid, req_ready, req_write, rsp_valid, rsp_ready;
  logic [39:0] req_addr;
  logic [127:0] req_wdata, rsp_rdata;
  logic [15:0] req_wstrb;
  logic [5:0] rsp_status;
  logic [31:0] bypass_hits;
  logic [1:0] unused_output_hazard;
  logic [1:0] buffered_valid, buffered_ready, buffered_write;
  logic [39:0] buffered_addr;
  logic [127:0] buffered_wdata;
  logic [15:0] buffered_wstrb;
  logic idle;
  int parallel_count;
  wire [31:0] unused_vector_count;
  wire [3:0] unused_bypass_occupancy;
  wire [1:0] unused_l1_write_pending;
  wire unused_panel_ready, unused_panel_rsp_valid, unused_panel_write_pending;
  wire [2047:0] unused_panel_rdata;
  wire [2:0] unused_panel_status;
  npu_mv_memory_path #(.RESPONSE_TAG_DEPTH(2), .L1_PORTS(2)) path (
    .clk_i(clk), .reset_n(reset_n), .protocol_error_clear_i(1'b0),
    .matrix_req_valid_i(source_valid[0]), .matrix_req_ready_o(source_ready[0]),
    .matrix_req_write_i(source_write[0]), .matrix_req_addr_i(source_addr[19:0]),
    .matrix_req_wdata_i(source_wdata[63:0]), .matrix_req_wstrb_i(source_wstrb[7:0]),
    .matrix_pending_write_hazard_i(unused_output_hazard[0]),
    .matrix_rsp_valid_o(source_rsp_valid[0]), .matrix_rsp_ready_i(source_rsp_ready[0]),
    .matrix_rsp_rdata_o(source_rdata[63:0]), .matrix_rsp_status_o(source_status[2:0]),
    .vector_req_valid_i(source_valid[1]), .vector_req_ready_o(source_ready[1]),
    .vector_req_write_i(source_write[1]), .vector_req_addr_i(source_addr[39:20]),
    .vector_req_wdata_i(source_wdata[127:64]), .vector_req_wstrb_i(source_wstrb[15:8]),
    .vector_rsp_valid_o(source_rsp_valid[1]), .vector_rsp_ready_i(source_rsp_ready[1]),
    .vector_rsp_rdata_o(source_rdata[127:64]), .vector_rsp_status_o(source_status[5:3]),
    .l1_req_valid_o(req_valid), .l1_req_ready_i(req_ready), .l1_req_write_o(req_write),
    .l1_req_addr_o(req_addr), .l1_req_wdata_o(req_wdata), .l1_req_wstrb_o(req_wstrb),
    .l1_rsp_valid_i(rsp_valid), .l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_rdata), .l1_rsp_status_i(rsp_status),
    .bypass_clear_i(clear_cache), .external_write_valid_i(1'b0),
    .external_write_addr_i(20'd0), .external_write_byte_mask_i(8'd0),
    .external_write_hazard_valid_i(1'b0), .external_write_hazard_addr_i(20'd0),
    .external_write_hazard_all_i(1'b0), .bypass_hit_count_o(bypass_hits),
    .vector_l1_count_o(unused_vector_count), .outstanding_o(outstanding), .bypass_occupancy_o(unused_bypass_occupancy),
    .protocol_error_o(protocol_error)
  );
  for(genvar c=0;c<2;c++) begin : g_fifo
    npu_mv_l1_request_fifo #(.DEPTH(2)) fifo (
      .clk_i(clk), .reset_n(reset_n), .s_valid_i(req_valid[c]), .s_ready_o(req_ready[c]),
      .s_write_i(req_write[c]), .s_addr_i(req_addr[c*20+:20]),
      .s_wdata_i(req_wdata[c*64+:64]), .s_wstrb_i(req_wstrb[c*8+:8]),
      .m_valid_o(buffered_valid[c]), .m_ready_i(buffered_ready[c]),
      .m_write_o(buffered_write[c]), .m_addr_o(buffered_addr[c*20+:20]),
      .m_wdata_o(buffered_wdata[c*64+:64]), .m_wstrb_o(buffered_wstrb[c*8+:8]),
      .pending_write_query_valid_i(source_valid[1]),
      .pending_write_query_addr_i(source_addr[39:20]), .pending_write_hazard_o(unused_output_hazard[c])
    );
  end
  npu_l1buf #(.CLIENTS(2), .L1_BYTES(4096)) l1 (
    .clk_i(clk), .reset_n(reset_n), .req_valid_i(buffered_valid),
    .req_ready_o(buffered_ready), .req_write_i(buffered_write),
    .req_addr_i({1'b0, buffered_addr[39:20], 1'b0, buffered_addr[19:0]}),
    .req_wdata_i(buffered_wdata), .req_wstrb_i(buffered_wstrb), .rsp_valid_o(rsp_valid),
    .rsp_ready_i(rsp_ready), .rsp_rdata_o(rsp_rdata), .rsp_status_o(rsp_status),
    .panel_req_valid_i(1'b0), .panel_req_ready_o(unused_panel_ready), .panel_req_write_i(1'b0),
    .panel_req_b_only_i(1'b0),
    .panel_req_compact_a_i(1'b0),
    .panel_req_dtype_i(NPU_DTYPE_INT8), .panel_req_a_base_i(20'd0),
    .panel_req_b_base_i(20'd0), .panel_req_c_base_i(20'd0), .panel_req_group_i(15'd0),
    .panel_req_pair_i(3'd0), .panel_req_wdata_i('0), .panel_rsp_valid_o(unused_panel_rsp_valid),
    .panel_rsp_ready_i(1'b1), .panel_rsp_rdata_o(unused_panel_rdata), .panel_rsp_status_o(unused_panel_status), .write_pending_o(unused_l1_write_pending), .panel_write_pending_o(unused_panel_write_pending), .l1_idle_o(idle)
  );
  always @(posedge clk or negedge reset_n) if(!reset_n) parallel_count <= 0; else begin
    if(protocol_error) $fatal(1,"memory path protocol error");
    if(&(buffered_valid & buffered_ready)) parallel_count <= parallel_count + 1;
  end
  task automatic send(input int client, input bit write_access,
                      input logic [19:0] address, input logic [63:0] data);
    @(negedge clk);
    source_valid[client]=1;source_write[client]=write_access;
    source_addr[client*20+:20]=20'(address); source_wdata[client*64+:64]=data;
    source_wstrb[client*8+:8]=8'hff;
    do @(posedge clk); while(!source_ready[client]);
    @(negedge clk); source_valid[client]=0;
  endtask
  task automatic response(input int client,input logic[63:0] data);
    do @(posedge clk); while(!source_rsp_valid[client]);
    if(source_status[client*3+:3]!=0 || source_rdata[client*64+:64]!==data)
      $fatal(1,"response mismatch client=%0d expected=%h actual=%h",client,data,source_rdata[client*64+:64]);
    @(negedge clk);
  endtask
  task automatic initialize_word(input logic [19:0] address,input logic[63:0] data);
    send(0,1,address,data);response(0,0);
  endtask
  initial begin
    source_valid='0;source_write='0;source_addr='0;source_wdata='0;
    source_wstrb='0;source_rsp_ready='1;clear_cache=0;
    repeat(3) @(negedge clk);reset_n=1;
    initialize_word(0,64'h1122); initialize_word(64,64'h3344);
    clear_cache=1; @(negedge clk);clear_cache=0;
    // Both independent channels traverse their FIFOs in the same cycle.
    fork
      begin send(0,0,0,0); response(0,64'h1122); end
      begin send(1,0,64,0); response(1,64'h3344); end
    join
    if(parallel_count==0) $fatal(1,"Matrix and Vector were serialized before L1");
    // Hold the Matrix acknowledgement: Vector must not pass its same-address
    // pending write, even after that write leaves the output request FIFO.
    source_rsp_ready[0]=0;
    fork
      send(0,1,0,64'h7788);
      send(1,0,0,0);
    join
    repeat(12) begin
      @(negedge clk);
      if(source_rsp_valid[1]) $fatal(1,"Vector passed unacknowledged Matrix write");
    end
    source_rsp_ready[0]=1;
    fork response(0,0);response(1,64'h7788);join
    if(bypass_hits==0) $fatal(1,"completed write did not populate bypass cache");
    // Each port may have two outstanding reads; the exported sum must hold 4.
    clear_cache=1;@(negedge clk);clear_cache=0;source_rsp_ready='0;
    fork
      begin send(0,0,0,0);send(0,0,64,0);end
      begin send(1,0,64,0);send(1,0,0,0);end
    join
    repeat(12) @(negedge clk);
    if(outstanding!=4) $fatal(1,"wrong outstanding count %0d",outstanding);
    source_rsp_ready='1;
    fork
      begin response(0,64'h7788);response(0,64'h3344);end
      begin response(1,64'h3344);response(1,64'h7788);end
    join
    repeat(5) @(negedge clk);
    if(outstanding!=0 || !idle) $fatal(1,"parallel responses did not drain");
    $display("PASS: independent MV channels, pending-write ordering, bypass and four outstanding responses");
    $finish;
  end
  initial begin #100000; $fatal(1,"global timeout");end
endmodule
