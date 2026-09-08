module tb_npu_dma_engine;
  import npu_engine_pkg::*;

  logic clk;
  logic reset_n;
  logic task_valid;
  logic task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic done_valid;
  logic done_ready;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;

  logic l1_req_valid;
  logic l1_req_ready;
  logic l1_req_write;
  logic [19:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid;
  logic l1_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;

  logic mif_req_valid;
  logic mif_req_ready;
  logic mif_req_write;
  logic [47:0] mif_req_addr;
  logic [63:0] mif_req_wdata;
  logic [7:0] mif_req_wstrb;
  logic [7:0] mif_req_burst_len;
  logic mif_rsp_valid;
  logic mif_rsp_ready;
  logic [63:0] mif_rsp_rdata;
  logic [2:0] mif_rsp_status;
  longint unsigned cycle_count;
  longint unsigned transfer_start_cycle;

  npu_dma_engine dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .done_valid_o(done_valid),
    .done_ready_i(done_ready),
    .done_status_o(done_status),
    .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .l1_req_valid_o(l1_req_valid),
    .l1_req_ready_i(l1_req_ready),
    .l1_req_write_o(l1_req_write),
    .l1_req_addr_o(l1_req_addr),
    .l1_req_wdata_o(l1_req_wdata),
    .l1_req_wstrb_o(l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid),
    .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata),
    .l1_rsp_status_i(l1_rsp_status),
    .mif_req_valid_o(mif_req_valid),
    .mif_req_ready_i(mif_req_ready),
    .mif_req_write_o(mif_req_write),
    .mif_req_addr_o(mif_req_addr),
    .mif_req_wdata_o(mif_req_wdata),
    .mif_req_wstrb_o(mif_req_wstrb),
    .mif_req_burst_len_o(mif_req_burst_len),
    .mif_rsp_valid_i(mif_rsp_valid),
    .mif_rsp_ready_o(mif_rsp_ready),
    .mif_rsp_rdata_i(mif_rsp_rdata),
    .mif_rsp_status_i(mif_rsp_status)
  );

  npu_single_beat_memory_model #(
    .ADDR_W(20),
    .MEM_BYTES(4096)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(l1_req_valid),
    .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .req_burst_len_i(8'd0),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status)
  );

  npu_single_beat_memory_model #(
    .ADDR_W(48),
    .MEM_BYTES(4096)
  ) mif (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(mif_req_valid),
    .req_ready_o(mif_req_ready),
    .req_write_i(mif_req_write),
    .req_addr_i(mif_req_addr),
    .req_wdata_i(mif_req_wdata),
    .req_wstrb_i(mif_req_wstrb),
    .req_burst_len_i(mif_req_burst_len),
    .rsp_valid_o(mif_rsp_valid),
    .rsp_ready_i(mif_rsp_ready),
    .rsp_rdata_o(mif_rsp_rdata),
    .rsp_status_o(mif_rsp_status)
  );

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n)
      cycle_count <= 0;
    else
      cycle_count <= cycle_count + 1;
  end

  task automatic put8(input integer offset, input logic [7:0] value);
    desc[offset * 8 +: 8] = value;
  endtask

  task automatic put16(input integer offset, input logic [15:0] value);
    desc[offset * 8 +: 16] = value;
  endtask

  task automatic put32(input integer offset, input logic [31:0] value);
    desc[offset * 8 +: 32] = value;
  endtask

  task automatic put64(input integer offset, input logic [63:0] value);
    desc[offset * 8 +: 64] = value;
  endtask

  task automatic submit_and_expect_fault(
    input logic [7:0] expected_status,
    input logic [47:0] expected_fault_addr
  );
    integer timeout;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!task_ready)
        $fatal(1, "dma task_ready timeout");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 50000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!done_valid)
        $fatal(1, "dma done timeout");
      if (done_status !== expected_status)
        $fatal(1, "dma status %02x expected %02x",
               done_status, expected_status);
      if (done_fault_addr !== expected_fault_addr)
        $fatal(1, "dma fault address %012x expected %012x",
               done_fault_addr, expected_fault_addr);
    end
  endtask

  task automatic submit_and_expect(input logic [7:0] expected_status);
    submit_and_expect_fault(expected_status, 48'd0);
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    opcode = NPU_DMA_COPY_1D;
    command_id = 12'h201;
    desc = '0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    l1.mem['h100] = 8'h81;
    l1.mem['h101] = 8'h02;
    l1.mem['h102] = 8'h7f;
    l1.mem['h103] = 8'h55;

    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h100);
    put64('h20, 64'h200);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd4);
    put64('h98, 64'd4);
    put64('ha0, 64'd4);

    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "DMA progress %0d expected 4", done_progress);
    if (l1.mem['h200] != 8'h81 ||
        l1.mem['h201] != 8'h02 ||
        l1.mem['h202] != 8'h7f ||
        l1.mem['h203] != 8'h55)
      $fatal(1, "DMA COPY_1D data mismatch");

    l1.mem['h300] = 8'h02;
    l1.mem['h301] = 8'h00;
    l1.mem['h302] = 8'h00;
    l1.mem['h303] = 8'h00;
    l1.mem['h304] = 8'h00;
    l1.mem['h305] = 8'h00;
    l1.mem['h306] = 8'h00;
    l1.mem['h307] = 8'h00;
    for (int unsigned byte_index = 0;
         byte_index < 16; byte_index++) begin
      l1.mem['h380 + byte_index] = 8'hc0 + 8'(byte_index);
    end
    desc = '0;
    opcode = NPU_DMA_SCATTER_ND;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h380);
    put64('h10, 64'h300);
    put64('h20, 64'h100);
    put32('h38, 32'h0000_0049);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd1);
    put8('h43, 8'd0);
    put8('h44, 8'd15);
    put8('h45, 8'd1);
    put32('h48, 32'd8);
    put64('h98, 64'd16);
    put64('ha0, 64'd24);
    put16('ha8, 16'd2);
    put16('haa, 16'd8);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 16)
      $fatal(1, "DMA SCATTER_ND progress %0d expected 16", done_progress);
    for (int unsigned byte_index = 0;
         byte_index < 8; byte_index++) begin
      if (mif.mem['h110 + byte_index] !== 8'hc0 + 8'(byte_index))
        $fatal(1, "DMA SCATTER_ND indexed record mismatch byte=%0d",
               byte_index);
      if (mif.mem['h100 + byte_index] !== 8'hc8 + 8'(byte_index))
        $fatal(1, "DMA SCATTER_ND packed source mismatch byte=%0d",
               byte_index);
    end

    desc['h38 * 8 + 8 +: 2] = 2'd1;
    submit_and_expect(NPU_STATUS_BAD_DESC);

    l1.mem['h300] = 8'hf8;
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h300);
    put64('h20, 64'h340);
    put32('h38, 32'h0000_0001);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd1);
    put64('h98, 64'd1);
    put64('ha0, 64'd1);
    submit_and_expect(NPU_STATUS_DTYPE_UNSUPPORTED);

    put32('h38, 32'h0000_0041);
    put8('h46, 8'd1);
    submit_and_expect(NPU_STATUS_BAD_DESC);

    l1.mem['h500] = 8'h34;
    l1.mem['h501] = 8'h12;
    l1.mem['h502] = 8'hfe;
    l1.mem['h503] = 8'hff;
    l1.mem['h504] = 8'h30;
    l1.mem['h505] = 8'h75;
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h500);
    put64('h20, 64'h520);
    put32('h38, 32'h0000_00c3);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd3);
    put64('h98, 64'd6);
    put64('ha0, 64'd6);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 6)
      $fatal(1, "DMA INT16 progress %0d expected 6",
             done_progress);
    if (l1.mem['h520] != 8'h34 || l1.mem['h521] != 8'h12 ||
        l1.mem['h522] != 8'hfe || l1.mem['h523] != 8'hff ||
        l1.mem['h524] != 8'h30 || l1.mem['h525] != 8'h75)
      $fatal(1, "DMA INT16 COPY_1D mismatch");

    for (int unsigned byte_index = 0;
         byte_index < 1024; byte_index++) begin
      mif.mem['h800 + byte_index] = 8'((byte_index * 37 + 11) & 'hff);
    end
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h800);
    put64('h20, 64'h800);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd1);
    put8('h41, 8'd1);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd15);
    put8('h45, 8'd8);
    put32('h48, 32'd1024);
    put64('h98, 64'd1024);
    put64('ha0, 64'd1024);
    transfer_start_cycle = cycle_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    $display(
      "TB_DMA_ALIGNED_1K cycles=%0d cycles_per_beat=%0f",
      cycle_count - transfer_start_cycle,
      real'(cycle_count - transfer_start_cycle) / 128.0
    );
    for (int unsigned byte_index = 0;
         byte_index < 1024; byte_index++) begin
      if (l1.mem['h800 + byte_index] !==
          8'((byte_index * 37 + 11) & 'hff)) begin
        $fatal(1, "DMA aligned transfer mismatch byte=%0d", byte_index);
      end
    end

    /*
     * INT32 to INT8 conversion checks signed saturation at both limits and
     * verifies byte writes do not depend on an unnecessary read-modify-write.
     */
    l1.mem['h600] = 8'h38;
    l1.mem['h601] = 8'hff;
    l1.mem['h602] = 8'hff;
    l1.mem['h603] = 8'hff;
    l1.mem['h604] = 8'h80;
    l1.mem['h605] = 8'hff;
    l1.mem['h606] = 8'hff;
    l1.mem['h607] = 8'hff;
    l1.mem['h608] = 8'h7f;
    l1.mem['h609] = 8'h00;
    l1.mem['h60a] = 8'h00;
    l1.mem['h60b] = 8'h00;
    l1.mem['h60c] = 8'h2c;
    l1.mem['h60d] = 8'h01;
    l1.mem['h60e] = 8'h00;
    l1.mem['h60f] = 8'h00;
    desc = '0;
    opcode = NPU_DMA_COPY_1D;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h600);
    put64('h20, 64'h700);
    put32('h38, 32'h0000_0042);
    put8('h40, 8'd1);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd2);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd4);
    put64('h98, 64'd16);
    put64('ha0, 64'd4);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "DMA narrowing progress %0d expected 4",
             done_progress);
    if (l1.mem['h700] != 8'h80 ||
        l1.mem['h701] != 8'h80 ||
        l1.mem['h702] != 8'h7f ||
        l1.mem['h703] != 8'h7f)
      $fatal(1, "DMA INT32-to-INT8 saturation mismatch");

    /*
     * Rank-five traversal exercises all four stored outer indices.  Unit
     * dimensions intentionally force the cursor to carry across each level.
     */
    l1.mem['hc00] = 8'ha1;
    l1.mem['hc01] = 8'hb2;
    l1.mem['hc02] = 8'hc3;
    l1.mem['hc03] = 8'hd4;
    desc = '0;
    opcode = NPU_DMA_COPY_ND;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'hc00);
    put64('h20, 64'hc80);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd5);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'd2);
    put32('h4c, 32'd1);
    put32('h50, 32'd1);
    put32('h54, 32'd2);
    put32('h58, 32'd1);
    put32('h60, 32'd2);
    put32('h64, 32'd2);
    put32('h68, 32'd2);
    put32('h6c, 32'd1);
    put32('h70, 32'd1);
    put32('h78, 32'd2);
    put32('h7c, 32'd2);
    put32('h80, 32'd2);
    put32('h84, 32'd1);
    put32('h88, 32'd1);
    put64('h98, 64'd4);
    put64('ha0, 64'd4);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "DMA rank-five progress %0d expected 4",
             done_progress);
    if (l1.mem['hc80] != 8'ha1 ||
        l1.mem['hc81] != 8'hb2 ||
        l1.mem['hc82] != 8'hc3 ||
        l1.mem['hc83] != 8'hd4)
      $fatal(1, "DMA rank-five COPY_ND mismatch");

    /*
     * The shape product exceeds 64 bits only after the third factor.  The
     * following zero-dimension case also checks that an empty tensor wins
     * over an otherwise overflowing product.
     */
    desc = '0;
    opcode = NPU_DMA_COPY_ND;
    put8('h00, 8'h01);
    put8('h01, 8'h01);
    put16('h02, 16'd256);
    put64('h08, 64'h100);
    put64('h20, 64'h200);
    put32('h38, 32'h0000_0041);
    put8('h40, 8'd3);
    put8('h41, 8'd0);
    put8('h42, 8'd0);
    put8('h43, 8'd0);
    put8('h44, 8'd0);
    put8('h45, 8'd1);
    put32('h48, 32'hffff_ffff);
    put32('h4c, 32'hffff_ffff);
    put32('h50, 32'd2);
    put64('h98, 64'd1);
    put64('ha0, 64'd1);
    submit_and_expect(NPU_STATUS_BAD_SHAPE);

    put32('h50, 32'd0);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 0)
      $fatal(1, "DMA empty-tensor progress %0d expected 0",
             done_progress);

    $display("tb_npu_dma_engine PASS");
    $finish;
  end

  initial begin
    #2ms;
    $fatal(1, "tb_npu_dma_engine global timeout");
  end
endmodule
