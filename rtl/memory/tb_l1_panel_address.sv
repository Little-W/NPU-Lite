module tb_l1_panel_address;
  import npu_rtl_pkg::*;
  wire  unused_l1_write_pending;
  wire unused_panel_write_pending;
  logic clk, reset_n = 0;
  initial clk = 0;
  logic unused_l1_idle;
  always #5 clk = ~clk;
  logic valid, ready, write_access, b_only, rsp_valid, rsp_ready;
  logic [1:0] dtype;
  logic [19:0] a_base, b_base, c_base;
  logic [14:0] group_index;
  logic [2:0] status;
  logic normal_valid, normal_ready, normal_write, normal_rsp_valid;
  logic [20:0] normal_addr;
  logic [63:0] normal_wdata, normal_rdata;
  logic [2:0] normal_status;
  logic [1023:0] panel_wdata;
  logic [2047:0] panel_rdata;
  npu_l1buf #(.CLIENTS(1)) dut (
    .clk_i(clk), .reset_n(reset_n), .req_valid_i(normal_valid), .req_ready_o(normal_ready),
    .req_write_i(normal_write), .req_addr_i(normal_addr), .req_wdata_i(normal_wdata), .req_wstrb_i(8'hff),
    .rsp_valid_o(normal_rsp_valid), .rsp_ready_i(1'b1), .rsp_rdata_o(normal_rdata), .rsp_status_o(normal_status),
    .panel_req_valid_i(valid), .panel_req_ready_o(ready), .panel_req_write_i(write_access),
    .panel_req_b_only_i(b_only),
    .panel_req_compact_a_i(1'b0),
    .panel_req_dtype_i(dtype), .panel_req_a_base_i(a_base), .panel_req_b_base_i(b_base),
    .panel_req_c_base_i(c_base), .panel_req_group_i(group_index), .panel_req_pair_i(3'd0),
    .panel_req_wdata_i(panel_wdata), .panel_rsp_valid_o(rsp_valid), .panel_rsp_ready_i(rsp_ready),
    .panel_rsp_rdata_o(panel_rdata), .panel_rsp_status_o(status), .write_pending_o(unused_l1_write_pending), .panel_write_pending_o(unused_panel_write_pending), .l1_idle_o(unused_l1_idle)
  );

  task automatic check(input logic [2:0] expected);
    @(negedge clk);
    valid = 1;
    do begin
      @(posedge clk);
      if (write_access && !unused_panel_write_pending) $fatal(1, "panel write hazard missing");
    end while (!ready);
    @(negedge clk);
    valid = 0;
    for (int cycle = 0; cycle < 12 && !rsp_valid; cycle++) begin
      if (expected != NPU_L1_OK && (|dut.bank_read_enable || |dut.bank_write_enable))
        $fatal(1, "invalid panel touched a RAM bank");
      @(negedge clk);
    end
    if (!rsp_valid || status != expected)
      $fatal(1, "panel address status %0d expected %0d", status, expected);
    rsp_ready = 1;
    @(negedge clk);
    rsp_ready = 0;
  endtask

  function automatic logic [63:0] pattern(input logic [19:0] address);
    return 64'hbade_cafe_abc0_0000 ^ {44'd0, address};
  endfunction

  task automatic normal_access(input logic wr, input logic [19:0] address,
                               input logic [63:0] data);
    @(negedge clk);
    normal_valid = 1; normal_write = wr; normal_addr = {1'b0, address}; normal_wdata = data;
    do @(posedge clk); while (!normal_ready);
    @(negedge clk); normal_valid = 0;
    while (!normal_rsp_valid) @(negedge clk);
    if (normal_status != NPU_L1_OK || (!wr && normal_rdata !== data))
      $fatal(1, "ordinary access mismatch at %h: %h expected %h", address, normal_rdata, data);
    @(negedge clk);
  endtask

  task automatic check_panel_backpressure_holds_ram_output;
    logic [2047:0] held_panel_data;
    logic [2:0] held_status;
    begin
      write_access = 0;
      b_only = 1;
      dtype = NPU_DTYPE_INT4;
      b_base = 20'h4000;
      group_index = 15'd1;
      rsp_ready = 0;
      @(negedge clk);
      valid = 1;
      do @(posedge clk); while (!ready);
      @(negedge clk);
      valid = 0;
      while (!rsp_valid) @(negedge clk);
      held_panel_data = panel_rdata;
      held_status = status;

      // Queue an ordinary read while the panel consumer is stalled.  The
      // request may enter its two-entry queue, but it must not overwrite the
      // BRAM output registers that currently carry the panel response.
      normal_valid = 1;
      normal_write = 0;
      normal_addr = 21'h2000;
      normal_wdata = 0;
      do @(posedge clk); while (!normal_ready);
      @(negedge clk);
      normal_valid = 0;
      repeat (3) begin
        if (!rsp_valid || panel_rdata !== held_panel_data ||
            status !== held_status)
          $fatal(1, "panel response changed under backpressure");
        if (normal_rsp_valid)
          $fatal(1, "ordinary read overwrote a stalled panel response");
        @(negedge clk);
      end

      rsp_ready = 1;
      @(posedge clk);
      @(negedge clk);
      rsp_ready = 0;
      while (!normal_rsp_valid) @(negedge clk);
      if (normal_status != NPU_L1_OK ||
          normal_rdata !== pattern(20'h2000))
        $fatal(1, "ordinary read did not resume after panel response");
      b_only = 0;
    end
  endtask

  initial begin
    valid = 0; rsp_ready = 0; write_access = 0; b_only = 0;
    normal_valid = 0; normal_write = 0; normal_addr = 0; normal_wdata = 0; panel_wdata = 0;
    dtype = NPU_DTYPE_INT16; a_base = 0; b_base = 0; c_base = 0; group_index = 0;
    repeat (3) @(negedge clk);
    reset_n = 1;
    // A = 0x200000 used to wrap to zero in the 21-bit address expression,
    // while B = 0x80000 was legal: the complete high carry must be retained.
    group_index = 15'd16384;
    check(NPU_L1_ADDR_FAULT);
    group_index = 15'd32767;
    check(NPU_L1_ADDR_FAULT);
    group_index = 15'd0; a_base = 20'hfff88;
    check(NPU_L1_ADDR_FAULT);
    a_base = 20'hfff80;
    check(NPU_L1_OK);
    a_base = 20'h00001;
    check(NPU_L1_PROTOCOL_ERROR);
    write_access = 1; c_base = 20'hfff80;
    check(NPU_L1_OK);
    c_base = 20'hfff88;
    check(NPU_L1_ADDR_FAULT);
    // Every start bank, all AB widths and a nonzero group exercise bank
    // wrap and row carry. Address-derived words detect lane permutations.
    for (int word_index = 0; word_index < 64; word_index++) begin
      normal_access(1, 20'h2000 + 20'(word_index*8), pattern(20'h2000 + 20'(word_index*8)));
      normal_access(1, 20'h4000 + 20'(word_index*8), pattern(20'h4000 + 20'(word_index*8)));
    end
    check_panel_backpressure_holds_ram_output();
    for (int start_bank = 0; start_bank < 16; start_bank++) begin
      for (int mode = 0; mode < 3; mode++) begin
        write_access = 0;
        case (mode)
          0: dtype = NPU_DTYPE_INT4;
          1: dtype = NPU_DTYPE_INT8;
          default: dtype = NPU_DTYPE_INT16;
        endcase
        a_base = 20'h2000 + 20'(start_bank*8);
        b_base = 20'h4000 + 20'(((start_bank*7)%16)*8);
        group_index = 15'd1;
        check(NPU_L1_OK);
        for (int lane = 0; lane < 16; lane++)
          if (panel_rdata[lane*64 +: 64] !== pattern(a_base + 20'd128 + 20'(lane*8)))
            $fatal(1, "A bank rotation mismatch bank=%0d lane=%0d", start_bank, lane);
        for (int lane = 0; lane < 8; lane++)
          if (panel_rdata[(lane+16)*64 +: 64] !==
              ((mode < 2 || lane < 4)
                  ? pattern(b_base +
                      (mode == 0 ? 20'd128 :
                       (mode == 1 ? 20'd64 : 20'd32)) +
                      20'(lane*8))
                  : 64'd0))
            $fatal(1, "B bank rotation mismatch bank=%0d lane=%0d mode=%0d", start_bank, lane, mode);
      end
      write_access = 1; dtype = NPU_DTYPE_INT32;
      c_base = 20'h6000 + 20'(start_bank*8);
      for (int lane = 0; lane < 16; lane++) panel_wdata[lane*64 +: 64] = pattern(c_base + 20'(lane*8));
      check(NPU_L1_OK);
      for (int lane = 0; lane < 16; lane++)
        normal_access(0, c_base + 20'(lane*8), pattern(c_base + 20'(lane*8)));
      write_access = 0;
      check(NPU_L1_OK);
      if (panel_rdata[1023:0] !== panel_wdata || panel_rdata[2047:1024] !== 0)
        $fatal(1, "C bank rotation mismatch bank=%0d", start_bank);
    end
    $display("PASS: panel bounds, all 16 bank rotations, byte-aligned INT4/INT8/INT16 AB and INT32 C read/write");
    $finish;
  end
endmodule
