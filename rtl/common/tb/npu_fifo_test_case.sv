module npu_fifo_test_case #(
  parameter int unsigned WIDTH = 64,
  parameter int unsigned DEPTH = 2,
  parameter bit CIRCULAR_DEPTH2 = 1'b0,
  parameter bit REGISTER_STORAGE = 1'b0
) (output logic done_o);
  logic clk;
  logic reset_n;
  logic clear;
  logic s_valid, s_ready, m_valid, m_ready, empty_after;
  logic [WIDTH-1:0] s_data, m_data;
  logic [WIDTH-1:0] expected[$];
  int replacements = 0;
  int stalls = 0;
  int flushes = 0;
  int after_count;
  logic push, pop;
  logic [WIDTH-1:0] discarded;
  int unsigned random_state = 32'h6358fa91;

  always #5 clk = ~clk;
  npu_sync_fifo #(
    .WIDTH(WIDTH), .DEPTH(DEPTH), .CIRCULAR_DEPTH2(CIRCULAR_DEPTH2),
    .REGISTER_STORAGE(REGISTER_STORAGE)
  ) dut (
    .clk_i(clk), .reset_n(reset_n), .clear_i(clear),
    .s_valid_i(s_valid), .s_ready_o(s_ready), .s_data_i(s_data),
    .m_valid_o(m_valid), .m_ready_i(m_ready), .m_data_o(m_data),
    .empty_after_o(empty_after)
  );

  // An independent software queue checks order and occupancy, including
  // replacement while full and clear with a stalled output.
  initial begin
    done_o = 0;
    clk = 0;
    reset_n = 0;
    clear = 0;
    s_valid = 0;
    m_ready = 0;
    s_data = 0;
    repeat (2) @(negedge clk);
    reset_n = 1;
    for (int cycle = 0; cycle < 10000 + 4 * DEPTH; cycle++) begin
      @(negedge clk);
      random_state = random_state ^ (random_state << 13);
      random_state = random_state ^ (random_state >> 17);
      random_state = random_state ^ (random_state << 5);
      clear = cycle > 4 * DEPTH && cycle % 101 == 100;
      // Fill, replace while full, then drain before randomized traffic.
      if (cycle < DEPTH + 4) begin
        s_valid = 1; m_ready = 0;
      end else if (cycle < 2 * DEPTH + 8) begin
        s_valid = 1; m_ready = 1;
      end else if (cycle < 3 * DEPTH + 12) begin
        s_valid = 0; m_ready = 1;
      end else begin
        m_ready = random_state[0];
        s_valid = random_state[1];
      end
      s_data = WIDTH'({random_state, 32'(cycle)});
      #1;
      if (m_valid !== (expected.size() != 0))
        $fatal(1, "FIFO validity mismatch cycle=%0d", cycle);
      if (s_ready !== (expected.size() < int'(DEPTH) || m_ready))
        $fatal(1, "FIFO readiness mismatch cycle=%0d", cycle);
      if (m_valid && m_data !== expected[0])
        $fatal(1, "FIFO order mismatch cycle=%0d", cycle);
      push = s_valid && s_ready;
      pop = m_valid && m_ready;
      after_count = expected.size() + int'(push) - int'(pop);
      if (empty_after !== (after_count == 0))
        $fatal(1, "FIFO completion prediction mismatch cycle=%0d", cycle);
      if (expected.size() == int'(DEPTH) && push && pop) replacements++;
      if (m_valid && !m_ready) stalls++;
      @(posedge clk);
      if (clear) begin
        if (expected.size() != 0) flushes++;
        expected.delete();
      end else begin
        if (pop) discarded = expected.pop_front();
        if (push) expected.push_back(s_data);
      end
    end
    if (replacements < 4 || stalls < 100 || flushes < 10)
      $fatal(1, "FIFO corner-case coverage insufficient");
    $display("FIFO PASS depth=%0d width=%0d replacements=%0d stalls=%0d flushes=%0d",
             DEPTH, WIDTH, replacements, stalls, flushes);
    done_o = 1;
    wait (1'b0);
  end
  wire unused_discarded = ^discarded;
endmodule
