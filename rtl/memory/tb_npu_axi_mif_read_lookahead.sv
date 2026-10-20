`timescale 1ns/1ps

module tb_npu_axi_mif_read_lookahead;
  import npu_rtl_pkg::*;

  localparam logic [47:0] FIRST_ADDR = 48'h0000_0000_1000;
  localparam logic [47:0] SECOND_ADDR = 48'h0000_0000_1020;
  localparam logic [47:0] THIRD_ADDR = 48'h0000_0000_1038;
  localparam logic [47:0] FOURTH_ADDR = 48'h0000_0000_1048;
  localparam logic [47:0] FIFTH_ADDR = 48'h0000_0000_1050;
  localparam logic [47:0] SIXTH_ADDR = 48'h0000_0000_1058;
  localparam logic [47:0] SEVENTH_ADDR = 48'h0000_0000_1060;
  localparam logic [47:0] EIGHTH_ADDR = 48'h0000_0000_1068;
  localparam logic [47:0] NINTH_ADDR = 48'h0000_0000_1070;
  localparam int unsigned FIRST_BEATS = 4;
  localparam int unsigned SECOND_BEATS = 3;
  localparam int unsigned THIRD_BEATS = 2;
  localparam int unsigned FOURTH_BEATS = 1;
  localparam int unsigned FIFTH_BEATS = 1;
  localparam int unsigned SIXTH_BEATS = 1;
  localparam int unsigned SEVENTH_BEATS = 1;
  localparam int unsigned EIGHTH_BEATS = 1;
  localparam int unsigned NINTH_BEATS = 2;
  localparam int unsigned TOTAL_BEATS = FIRST_BEATS + SECOND_BEATS +
      THIRD_BEATS + FOURTH_BEATS + FIFTH_BEATS + SIXTH_BEATS +
      SEVENTH_BEATS + EIGHTH_BEATS + NINTH_BEATS;
  localparam logic [7:0] FIRST_LEN = 8'(FIRST_BEATS - 1);
  localparam logic [7:0] SECOND_LEN = 8'(SECOND_BEATS - 1);
  localparam logic [7:0] THIRD_LEN = 8'(THIRD_BEATS - 1);
  localparam logic [7:0] FOURTH_LEN = 8'(FOURTH_BEATS - 1);
  localparam logic [7:0] FIFTH_LEN = 8'(FIFTH_BEATS - 1);
  localparam logic [7:0] SIXTH_LEN = 8'(SIXTH_BEATS - 1);
  localparam logic [7:0] SEVENTH_LEN = 8'(SEVENTH_BEATS - 1);
  localparam logic [7:0] EIGHTH_LEN = 8'(EIGHTH_BEATS - 1);
  localparam logic [7:0] NINTH_LEN = 8'(NINTH_BEATS - 1);

  logic clk;
  logic reset_n;

  logic req_valid;
  logic req_ready;
  logic req_write;
  logic [47:0] req_addr;
  logic [63:0] req_wdata;
  logic [7:0] req_wstrb;
  logic [7:0] req_burst_len;
  logic rsp_valid;
  logic rsp_ready;
  logic [63:0] rsp_rdata;
  logic [2:0] rsp_status;

  logic [7:0] axi_awid;
  logic [39:0] axi_awaddr;
  logic [7:0] axi_awlen;
  logic [2:0] axi_awsize;
  logic [1:0] axi_awburst;
  logic axi_awlock;
  logic [3:0] axi_awcache;
  logic [2:0] axi_awprot;
  logic [3:0] axi_awqos;
  logic axi_awvalid;
  logic axi_awready;
  logic [63:0] axi_wdata;
  logic [7:0] axi_wstrb;
  logic axi_wlast;
  logic axi_wvalid;
  logic axi_wready;
  logic [7:0] axi_bid;
  logic [1:0] axi_bresp;
  logic axi_bvalid;
  logic axi_bready;
  logic [7:0] axi_arid;
  logic [39:0] axi_araddr;
  logic [7:0] axi_arlen;
  logic [2:0] axi_arsize;
  logic [1:0] axi_arburst;
  logic axi_arlock;
  logic [3:0] axi_arcache;
  logic [2:0] axi_arprot;
  logic [3:0] axi_arqos;
  logic axi_arvalid;
  logic axi_arready;
  logic [7:0] axi_rid;
  logic [63:0] axi_rdata;
  logic [1:0] axi_rresp;
  logic axi_rlast;
  logic axi_rvalid;
  logic axi_rready;
  logic error_valid;
  logic [47:0] error_addr;
  logic [2:0] error_status;
  logic mif_idle;

  int unsigned ar_accept_count;
  int unsigned read_rsp_count;
  int unsigned aw_accept_count;
  int unsigned w_accept_count;
  int unsigned write_rsp_count;
  logic write_phase;
  logic overlap_phase;

  always #5 clk = ~clk;

  npu_axi_mif_master dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(req_valid),
    .req_ready_o(req_ready),
    .req_write_i(req_write),
    .req_addr_i(req_addr),
    .req_wdata_i(req_wdata),
    .req_wstrb_i(req_wstrb),
    .req_burst_len_i(req_burst_len),
    .rsp_valid_o(rsp_valid),
    .rsp_ready_i(rsp_ready),
    .rsp_rdata_o(rsp_rdata),
    .rsp_status_o(rsp_status),
    .addr_base_i(FIRST_ADDR),
    .addr_limit_i(48'h0000_0000_10ff),
    .m_axi_awid_o(axi_awid),
    .m_axi_awaddr_o(axi_awaddr),
    .m_axi_awlen_o(axi_awlen),
    .m_axi_awsize_o(axi_awsize),
    .m_axi_awburst_o(axi_awburst),
    .m_axi_awlock_o(axi_awlock),
    .m_axi_awcache_o(axi_awcache),
    .m_axi_awprot_o(axi_awprot),
    .m_axi_awqos_o(axi_awqos),
    .m_axi_awvalid_o(axi_awvalid),
    .m_axi_awready_i(axi_awready),
    .m_axi_wdata_o(axi_wdata),
    .m_axi_wstrb_o(axi_wstrb),
    .m_axi_wlast_o(axi_wlast),
    .m_axi_wvalid_o(axi_wvalid),
    .m_axi_wready_i(axi_wready),
    .m_axi_bid_i(axi_bid),
    .m_axi_bresp_i(axi_bresp),
    .m_axi_bvalid_i(axi_bvalid),
    .m_axi_bready_o(axi_bready),
    .m_axi_arid_o(axi_arid),
    .m_axi_araddr_o(axi_araddr),
    .m_axi_arlen_o(axi_arlen),
    .m_axi_arsize_o(axi_arsize),
    .m_axi_arburst_o(axi_arburst),
    .m_axi_arlock_o(axi_arlock),
    .m_axi_arcache_o(axi_arcache),
    .m_axi_arprot_o(axi_arprot),
    .m_axi_arqos_o(axi_arqos),
    .m_axi_arvalid_o(axi_arvalid),
    .m_axi_arready_i(axi_arready),
    .m_axi_rid_i(axi_rid),
    .m_axi_rdata_i(axi_rdata),
    .m_axi_rresp_i(axi_rresp),
    .m_axi_rlast_i(axi_rlast),
    .m_axi_rvalid_i(axi_rvalid),
    .m_axi_rready_o(axi_rready),
    .error_clear_i(1'b0),
    .error_valid_o(error_valid),
    .error_addr_o(error_addr),
    .error_status_o(error_status),
    .mif_idle_o(mif_idle)
  );

  task automatic issue_request(
    input logic write_access,
    input logic [47:0] address,
    input logic [7:0] burst_len,
    input logic [63:0] write_data,
    input logic [7:0] write_strobe
  );
    begin
      @(negedge clk);
      req_write = write_access;
      req_addr = address;
      req_burst_len = burst_len;
      req_wdata = write_data;
      req_wstrb = write_strobe;
      req_valid = 1'b1;
      do @(posedge clk); while (!req_ready);
      @(negedge clk);
      req_valid = 1'b0;
    end
  endtask

  task automatic send_read_beat(
    input logic [63:0] data,
    input logic last
  );
    begin
      @(negedge clk);
      axi_rid = 8'd0;
      axi_rdata = data;
      axi_rresp = 2'b00;
      axi_rlast = last;
      axi_rvalid = 1'b1;
      do @(posedge clk); while (!axi_rready);
      @(negedge clk);
      axi_rvalid = 1'b0;
    end
  endtask

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      ar_accept_count <= 0;
      read_rsp_count <= 0;
      aw_accept_count <= 0;
      w_accept_count <= 0;
      write_rsp_count <= 0;
      overlap_phase <= 1'b0;
    end else begin
      if (axi_arvalid && axi_arready) begin
        if (axi_arid != 8'd0 || axi_arsize != 3'd3 ||
            axi_arburst != 2'b01 || axi_arlock ||
            axi_arcache != 4'b0011 || axi_arprot != 3'b000 ||
            axi_arqos != 4'd0) begin
          $fatal(1, "malformed ordered read address request");
        end
        if (ar_accept_count == 0 &&
            (axi_araddr != FIRST_ADDR[39:0] ||
             axi_arlen != FIRST_LEN)) begin
          $fatal(1, "first AR mismatch addr=%x len=%0d",
                 axi_araddr, axi_arlen);
        end
        if (ar_accept_count == 1 &&
            (axi_araddr != SECOND_ADDR[39:0] ||
             axi_arlen != SECOND_LEN)) begin
          $fatal(1, "lookahead AR mismatch addr=%x len=%0d",
                 axi_araddr, axi_arlen);
        end
        if (ar_accept_count == 2 &&
            (axi_araddr != THIRD_ADDR[39:0] ||
             axi_arlen != THIRD_LEN)) begin
          $fatal(1, "third lookahead AR mismatch addr=%x len=%0d",
                 axi_araddr, axi_arlen);
        end
        if (ar_accept_count == 3 &&
            (axi_araddr != FOURTH_ADDR[39:0] ||
             axi_arlen != FOURTH_LEN)) begin
          $fatal(1, "fourth lookahead AR mismatch addr=%x len=%0d",
                 axi_araddr, axi_arlen);
        end
        if (ar_accept_count == 4 &&
            (axi_araddr != FIFTH_ADDR[39:0] ||
             axi_arlen != FIFTH_LEN)) begin
          $fatal(1, "fifth lookahead AR mismatch addr=%x len=%0d",
                 axi_araddr, axi_arlen);
        end
        if (ar_accept_count == 5 &&
            (axi_araddr != SIXTH_ADDR[39:0] ||
             axi_arlen != SIXTH_LEN))
          $fatal(1, "sixth lookahead AR mismatch");
        if (ar_accept_count == 6 &&
            (axi_araddr != SEVENTH_ADDR[39:0] ||
             axi_arlen != SEVENTH_LEN))
          $fatal(1, "seventh lookahead AR mismatch");
        if (ar_accept_count == 7 &&
            (axi_araddr != EIGHTH_ADDR[39:0] ||
             axi_arlen != EIGHTH_LEN))
          $fatal(1, "eighth lookahead AR mismatch");
        if (ar_accept_count == 8 &&
            (axi_araddr != NINTH_ADDR[39:0] ||
             axi_arlen != NINTH_LEN))
          $fatal(1, "rolling-window AR mismatch");
        if (ar_accept_count >= 9)
          $fatal(1, "more than nine ordered ARs were accepted");
        ar_accept_count <= ar_accept_count + 1;
      end

      if (rsp_valid && rsp_ready) begin
        if (rsp_status != NPU_MEM_OK)
          $fatal(1, "unexpected MIF response status %0d", rsp_status);
        if (!write_phase && read_rsp_count < TOTAL_BEATS) begin
          if (rsp_rdata !=
              64'h5100_0000_0000_0000 + 64'(read_rsp_count))
            $fatal(1, "read response order mismatch index=%0d data=%x",
                   read_rsp_count, rsp_rdata);
          read_rsp_count <= read_rsp_count + 1;
        end else begin
          if (rsp_rdata != 64'd0)
            $fatal(1, "write completion carried nonzero data");
          write_rsp_count <= write_rsp_count + 1;
        end
      end

      if (axi_awvalid && axi_awready)
        aw_accept_count <= aw_accept_count + 1;
      if (axi_wvalid && axi_wready)
        w_accept_count <= w_accept_count + 1;
    end
  end

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    req_valid = 1'b0;
    req_write = 1'b0;
    req_addr = FIRST_ADDR;
    req_wdata = 64'd0;
    req_wstrb = 8'd0;
    req_burst_len = 8'd0;
    rsp_ready = 1'b1;
    axi_awready = 1'b1;
    axi_wready = 1'b1;
    axi_bid = 8'd0;
    axi_bresp = 2'b00;
    axi_bvalid = 1'b0;
    axi_arready = 1'b1;
    axi_rid = 8'd0;
    axi_rdata = 64'd0;
    axi_rresp = 2'b00;
    axi_rlast = 1'b0;
    axi_rvalid = 1'b0;
    write_phase = 1'b0;

    repeat (4) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;

    issue_request(1'b0, FIRST_ADDR, FIRST_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 1);

    /* AW/W overlap the first read. AXI B may return early, but the untagged
     * MIF response must wait until all accepted R beats have retired. */
    overlap_phase = 1'b1;
    issue_request(1'b1, 48'h0000_0000_1080, 8'd0,
                  64'h0123_4567_89ab_cdef, 8'hff);
    wait (aw_accept_count == 1 && w_accept_count == 1);
    @(negedge clk);
    axi_bvalid = 1'b1;
    do @(posedge clk); while (!axi_bready);
    @(negedge clk);
    axi_bvalid = 1'b0;
    repeat (3) begin
      @(posedge clk);
      if (rsp_valid) $fatal(1, "write response bypassed outstanding read data");
    end
    overlap_phase = 1'b0;
    issue_request(1'b0, SECOND_ADDR, SECOND_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 2);
    issue_request(1'b0, THIRD_ADDR, THIRD_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 3);
    issue_request(1'b0, FOURTH_ADDR, FOURTH_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 4);
    issue_request(1'b0, FIFTH_ADDR, FIFTH_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 5);
    issue_request(1'b0, SIXTH_ADDR, SIXTH_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 6);
    issue_request(1'b0, SEVENTH_ADDR, SEVENTH_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 7);
    issue_request(1'b0, EIGHTH_ADDR, EIGHTH_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 8);

    /* Eight ARs have been accepted before the first R beat.  The full ordered
     * read window must reject a ninth request, including a write. */
    @(negedge clk);
    req_valid = 1'b1;
    req_write = 1'b1;
    req_addr = 48'h0000_0000_1080;
    req_burst_len = 8'd0;
    req_wdata = 64'h0123_4567_89ab_cdef;
    req_wstrb = 8'hff;
    repeat (3) begin
      @(posedge clk);
      if (req_ready)
        $fatal(1, "write was accepted while ordered reads owned the MIF");
    end
    @(negedge clk);
    req_valid = 1'b0;

    for (int unsigned beat = 0; beat < FIRST_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 + 64'(beat),
                     beat == FIRST_BEATS - 1);
    end
    /* Completion of the first burst immediately releases one ring entry;
     * refill it before any response from the second burst arrives. */
    issue_request(1'b0, NINTH_ADDR, NINTH_LEN, 64'd0, 8'd0);
    wait (ar_accept_count == 9);
    for (int unsigned beat = 0; beat < SECOND_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 +
                     64'(FIRST_BEATS) + 64'(beat),
                     beat == SECOND_BEATS - 1);
    end
    for (int unsigned beat = 0; beat < THIRD_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 +
                     64'(FIRST_BEATS + SECOND_BEATS) + 64'(beat),
                     beat == THIRD_BEATS - 1);
    end
    for (int unsigned beat = 0; beat < FOURTH_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 +
                     64'(FIRST_BEATS) + 64'(SECOND_BEATS) +
                     64'(THIRD_BEATS) +
                     64'(beat), beat == FOURTH_BEATS - 1);
    end
    for (int unsigned beat = 0; beat < FIFTH_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 +
                     64'(FIRST_BEATS) + 64'(SECOND_BEATS) +
                     64'(THIRD_BEATS) + 64'(FOURTH_BEATS) + 64'(beat),
                     beat == FIFTH_BEATS - 1);
    end
    for (int unsigned beat = 0; beat < SIXTH_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 + 64'(FIRST_BEATS) +
                     64'(SECOND_BEATS) + 64'(THIRD_BEATS) +
                     64'(FOURTH_BEATS) + 64'(FIFTH_BEATS) + 64'(beat),
                     beat == SIXTH_BEATS - 1);
    end
    for (int unsigned beat = 0; beat < SEVENTH_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 + 64'(FIRST_BEATS) +
                     64'(SECOND_BEATS) + 64'(THIRD_BEATS) +
                     64'(FOURTH_BEATS) + 64'(FIFTH_BEATS) +
                     64'(SIXTH_BEATS) +
                     64'(beat), beat == SEVENTH_BEATS - 1);
    end
    for (int unsigned beat = 0; beat < EIGHTH_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 + 64'(FIRST_BEATS) +
                     64'(SECOND_BEATS) + 64'(THIRD_BEATS) +
                     64'(FOURTH_BEATS) + 64'(FIFTH_BEATS) +
                     64'(SIXTH_BEATS) + 64'(SEVENTH_BEATS) + 64'(beat),
                     beat == EIGHTH_BEATS - 1);
    end
    for (int unsigned beat = 0; beat < NINTH_BEATS; beat++) begin
      send_read_beat(64'h5100_0000_0000_0000 + 64'(FIRST_BEATS) +
                     64'(SECOND_BEATS) + 64'(THIRD_BEATS) +
                     64'(FOURTH_BEATS) + 64'(FIFTH_BEATS) +
                     64'(SIXTH_BEATS) + 64'(SEVENTH_BEATS) +
                     64'(EIGHTH_BEATS) + 64'(beat),
                     beat == NINTH_BEATS - 1);
    end
    wait (read_rsp_count == TOTAL_BEATS);
    wait (write_rsp_count == 1);
    wait (mif_idle);

    @(negedge clk);
    aw_accept_count = 0;
    w_accept_count = 0;
    write_rsp_count = 0;
    write_phase = 1'b1;
    issue_request(1'b1, 48'h0000_0000_1080, 8'd0,
                  64'h0123_4567_89ab_cdef, 8'hff);
    wait (aw_accept_count == 1 && w_accept_count == 1);
    if (axi_awid != 8'd0 || axi_awaddr != 40'h1080 || axi_awlen != 0 ||
        axi_awsize != 3'd3 || axi_awburst != 2'b01 || axi_awlock ||
        axi_awcache != 4'b0011 || axi_awprot != 3'b000 || axi_awqos != 0 ||
        axi_wdata != 64'h0123_4567_89ab_cdef || axi_wstrb != 8'hff ||
        !axi_wlast) begin
      $fatal(1, "write transaction changed after lookahead read completion");
    end
    @(negedge clk);
    axi_bvalid = 1'b1;
    do @(posedge clk); while (!axi_bready);
    @(negedge clk);
    axi_bvalid = 1'b0;
    wait (write_rsp_count == 1);
    wait (mif_idle);

    if (ar_accept_count != 9 || read_rsp_count != TOTAL_BEATS ||
        aw_accept_count != 1 || w_accept_count != 1 ||
        write_rsp_count != 1 || error_valid || error_addr != 0 ||
        error_status != NPU_MEM_OK) begin
      $fatal(1, "lookahead accounting or post-read write completion mismatch");
    end

    $display("TB_MIF_READ_LOOKAHEAD_PASS ar=%0d ordered_r=%0d write=%0d",
             ar_accept_count, read_rsp_count, write_rsp_count);
    $finish;
  end

  initial begin
    #10000;
    $fatal(1, "MIF read lookahead test timeout");
  end

endmodule
