`timescale 1ns/1ps
// 21-bit 普通/DMA 地址口的容量验收；尤其检查 bit20 不与低 1 MiB 别名。
module tb_npu_l1buf_2m;
  logic clk = 0;
  always #2.5 clk = ~clk;
  logic reset_n = 0;
  logic valid = 0, ready, write_req = 0;
  logic [20:0] addr = 0;
  logic [63:0] wdata = 0, rdata;
  logic rsp_valid;
  logic panel_valid=0, panel_ready, panel_response;
  logic [2047:0] panel_data;
  logic [2:0] panel_status;
  logic [2:0] status;
  npu_l1buf #(.CLIENTS(1), .L1_BYTES(2*1024*1024), .BANKS(16)) dut (
    .clk_i(clk), .reset_n(reset_n),
    .req_valid_i(valid), .req_ready_o(ready), .req_write_i(write_req),
    .req_addr_i(addr), .req_wdata_i(wdata), .req_wstrb_i(8'hff),
    .rsp_valid_o(rsp_valid), .rsp_ready_i(1'b1), .rsp_rdata_o(rdata), .rsp_status_o(status),
    .panel_req_valid_i(panel_valid), .panel_req_ready_o(panel_ready), .panel_req_write_i(1'b0),
    .panel_req_b_only_i(1'b0), .panel_req_compact_a_i(1'b0), .panel_req_dtype_i(2'd2),
    .panel_req_a_base_i(21'd0), .panel_req_b_base_i(21'd0), .panel_req_c_base_i(21'h180000),
    .panel_req_group_i(15'd0), .panel_req_pair_i(3'd0), .panel_req_wdata_i('0),
    .panel_rsp_valid_o(panel_response), .panel_rsp_ready_i(1'b1), .panel_rsp_rdata_o(panel_data), .panel_rsp_status_o(panel_status),
    .l1_idle_o(), .write_pending_o(), .panel_write_pending_o()
  );
  task automatic access_word(input bit wr, input logic [20:0] address,
                              input logic [63:0] data, input logic [2:0] expected_status);
    @(negedge clk);
    valid = 1; write_req = wr; addr = address; wdata = data;
    do @(posedge clk); while (!ready);
    @(negedge clk); valid = 0;
    while (!rsp_valid) @(negedge clk);
    if (status !== expected_status || (!wr && status == 0 && rdata !== data))
      $fatal(1, "L1_2M addr=%h write=%b status=%d got=%h expected=%h", address,wr,status,rdata,data);
    @(negedge clk);
  endtask
  initial begin
    repeat (4) @(negedge clk); reset_n = 1;
    access_word(1,21'h000000,64'h123456789abcdef0,0);
    access_word(1,21'h100000,64'hfedcba9876543210,0);
    access_word(1,21'h1ffff8,64'h55aa00ff11223344,0);
    access_word(0,21'h000000,64'h123456789abcdef0,0);
    access_word(0,21'h100000,64'hfedcba9876543210,0);
    access_word(0,21'h1ffff8,64'h55aa00ff11223344,0);
    access_word(0,21'h1ffffc,64'd0,3'd3);
    for (integer word_index=0; word_index<16; word_index++)
      access_word(1,21'(21'h180000+word_index*8),64'(word_index+100),0);
    @(negedge clk);panel_valid=1;
    do @(posedge clk); while(!panel_ready);
    @(negedge clk);panel_valid=0;
    while(!panel_response) @(negedge clk);
    if(panel_status!=0) $fatal(1,"high panel status=%0d",panel_status);
    for (integer word_index=0; word_index<16; word_index++)
      if(panel_data[word_index*64+:64]!==64'(word_index+100))
        $fatal(1,"high panel word=%0d got=%h",word_index,panel_data[word_index*64+:64]);
    $display("NPU_L1BUF_2M_PASS high_panel_read high_address_no_alias clock_period_ns=5");
    $finish;
  end
  initial begin #100000; $fatal(1,"L1_2M timeout"); end
endmodule
