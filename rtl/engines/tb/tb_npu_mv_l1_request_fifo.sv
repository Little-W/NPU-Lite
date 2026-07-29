`timescale 1ns/1ps

module tb_npu_mv_l1_request_fifo;

  localparam int REQUEST_COUNT = 256;

  logic clk;
  logic reset_n;
  logic s_valid;
  logic s_ready;
  logic s_write;
  logic [19:0] s_addr;
  logic [63:0] s_wdata;
  logic [7:0] s_wstrb;
  logic m_valid;
  logic m_ready;
  logic m_write;
  logic [19:0] m_addr;
  logic [63:0] m_wdata;
  logic [7:0] m_wstrb;
  logic pending_write_query_valid;
  logic [19:0] pending_write_query_addr;
  logic pending_write_hazard;

  logic expected_write [0:REQUEST_COUNT-1];
  logic [19:0] expected_addr [0:REQUEST_COUNT-1];
  logic [63:0] expected_wdata [0:REQUEST_COUNT-1];
  logic [7:0] expected_wstrb [0:REQUEST_COUNT-1];
  integer push_count;
  integer pop_count;
  logic [15:0] ready_lfsr;
  logic stalled_q;
  logic held_write_q;
  logic [19:0] held_addr_q;
  logic [63:0] held_wdata_q;
  logic [7:0] held_wstrb_q;
  logic saw_full_pop;
  logic saw_replace;

  npu_mv_l1_request_fifo #(
    .DEPTH(2)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .s_valid_i(s_valid),
    .s_ready_o(s_ready),
    .s_write_i(s_write),
    .s_addr_i(s_addr),
    .s_wdata_i(s_wdata),
    .s_wstrb_i(s_wstrb),
    .m_valid_o(m_valid),
    .m_ready_i(m_ready),
    .m_write_o(m_write),
    .m_addr_o(m_addr),
    .m_wdata_o(m_wdata),
    .m_wstrb_o(m_wstrb),
    .pending_write_query_valid_i(pending_write_query_valid),
    .pending_write_query_addr_i(pending_write_query_addr),
    .pending_write_hazard_o(pending_write_hazard)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  always @(negedge clk or negedge reset_n) begin
    if (!reset_n) begin
      ready_lfsr <= 16'h1ace;
      m_ready <= 1'b0;
    end else begin
      ready_lfsr <= {
        ready_lfsr[14:0],
        ready_lfsr[15] ^ ready_lfsr[13] ^
        ready_lfsr[12] ^ ready_lfsr[10]
      };
      m_ready <= ready_lfsr[0] || ready_lfsr[3];
    end
  end

  always @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      push_count <= 0;
      pop_count <= 0;
      stalled_q <= 1'b0;
      held_write_q <= 1'b0;
      held_addr_q <= 20'd0;
      held_wdata_q <= 64'd0;
      held_wstrb_q <= 8'd0;
      saw_full_pop <= 1'b0;
      saw_replace <= 1'b0;
    end else begin
      if (s_ready !== (dut.count_q < 2))
        $fatal(1, "s_ready depends on more than registered occupancy");
      if (dut.count_q == 2 && m_valid && m_ready) begin
        saw_full_pop <= 1'b1;
        if (s_ready)
          $fatal(1, "full FIFO exposed downstream ready upstream");
      end
      if (
        dut.count_q == 1 &&
        s_valid && s_ready &&
        m_valid && m_ready
      )
        saw_replace <= 1'b1;

      if (stalled_q) begin
        if (
          !m_valid ||
          m_write !== held_write_q ||
          m_addr !== held_addr_q ||
          m_wdata !== held_wdata_q ||
          m_wstrb !== held_wstrb_q
        )
          $fatal(1, "output payload changed while stalled");
      end
      stalled_q <= m_valid && !m_ready;
      if (m_valid && !m_ready) begin
        held_write_q <= m_write;
        held_addr_q <= m_addr;
        held_wdata_q <= m_wdata;
        held_wstrb_q <= m_wstrb;
      end

      if (s_valid && s_ready) begin
        if (push_count >= REQUEST_COUNT)
          $fatal(1, "accepted too many source requests");
        expected_write[push_count] <= s_write;
        expected_addr[push_count] <= s_addr;
        expected_wdata[push_count] <= s_wdata;
        expected_wstrb[push_count] <= s_wstrb;
        push_count <= push_count + 1;
      end

      if (m_valid && m_ready) begin
        if (pop_count >= push_count)
          $fatal(1, "non-fall-through FIFO returned an unqueued request");
        if (
          m_write !== expected_write[pop_count] ||
          m_addr !== expected_addr[pop_count] ||
          m_wdata !== expected_wdata[pop_count] ||
          m_wstrb !== expected_wstrb[pop_count]
        )
          $fatal(
            1,
            "request mismatch index=%0d got=%0b/%h/%h/%h",
            pop_count,
            m_write,
            m_addr,
            m_wdata,
            m_wstrb
          );
        pop_count <= pop_count + 1;
      end
    end
  end

  initial begin : run_test
    integer request;
    integer timeout;

    reset_n = 1'b0;
    s_valid = 1'b0;
    s_write = 1'b0;
    s_addr = 20'd0;
    s_wdata = 64'd0;
    s_wstrb = 8'd0;
    pending_write_query_valid = 1'b0;
    pending_write_query_addr = 20'd0;

    repeat (4) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;

    for (request = 0; request < REQUEST_COUNT; request++) begin
      s_valid = 1'b1;
      s_write = request[0];
      s_addr = 20'((request * 8) & 20'hffff8);
      s_wdata = {
        16'h5aa5,
        16'(request ^ 16'h35c7),
        16'(request * 17),
        16'(request)
      };
      s_wstrb = 8'(8'h01 << (request & 7));
      do @(posedge clk); while (!s_ready);
      @(negedge clk);
    end
    s_valid = 1'b0;

    timeout = 0;
    while (pop_count != REQUEST_COUNT && timeout < 5000) begin
      @(posedge clk);
      timeout++;
    end
    if (pop_count != REQUEST_COUNT)
      $fatal(
        1,
        "drain timeout pushed=%0d popped=%0d",
        push_count,
        pop_count
      );
    if (!saw_full_pop)
      $fatal(1, "test never exercised a pop from a full FIFO");
    if (!saw_replace)
      $fatal(1, "test never exercised count=1 push+pop");
    if (dut.count_q != 0 || m_valid)
      $fatal(1, "FIFO did not return empty after the test");

    $display(
      "MV_L1_REQUEST_FIFO_PASS pushed=%0d popped=%0d",
      push_count,
      pop_count
    );
    $finish;
  end

  initial begin
    #1ms;
    $fatal(1, "tb_npu_mv_l1_request_fifo global timeout");
  end

endmodule
