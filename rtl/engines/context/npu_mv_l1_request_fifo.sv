module npu_mv_l1_request_fifo #(
  parameter int unsigned DEPTH = 2,
  localparam int unsigned PTR_W =
    (DEPTH <= 1) ? 1 : $clog2(DEPTH),
  localparam int unsigned COUNT_W =
    (DEPTH <= 1) ? 1 : $clog2(DEPTH + 1)
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          s_valid_i,
  output logic          s_ready_o,
  input  logic          s_write_i,
  input  logic [19:0]   s_addr_i,
  input  logic [63:0]   s_wdata_i,
  input  logic [7:0]    s_wstrb_i,

  output logic          m_valid_o,
  input  logic          m_ready_i,
  output logic          m_write_o,
  output logic [19:0]   m_addr_o,
  output logic [63:0]   m_wdata_o,
  output logic [7:0]    m_wstrb_o,

  input  logic          pending_write_query_valid_i,
  input  logic [19:0]   pending_write_query_addr_i,
  output logic          pending_write_hazard_o
);

  logic entry_valid_q [0:DEPTH-1];
  logic write_q [0:DEPTH-1];
  logic [19:0] addr_q [0:DEPTH-1];
  logic [63:0] wdata_q [0:DEPTH-1];
  logic [7:0] wstrb_q [0:DEPTH-1];
  logic [PTR_W-1:0] head_q;
  logic [PTR_W-1:0] tail_q;
  logic [COUNT_W-1:0] count_q;
  logic push;
  logic pop;

  function automatic logic [PTR_W-1:0] next_ptr(
    input logic [PTR_W-1:0] current
  );
    if (current == PTR_W'(DEPTH - 1))
      return '0;
    return current + 1'b1;
  endfunction

  /*
   * s_ready_o depends only on registered occupancy.  In particular, a full
   * FIFO does not expose m_ready_i through a same-cycle pop/push path.
   */
  assign s_ready_o = count_q < COUNT_W'(DEPTH);
  assign m_valid_o = count_q != 0;
  assign m_write_o = m_valid_o ? write_q[head_q] : 1'b0;
  assign m_addr_o = m_valid_o ? addr_q[head_q] : 20'd0;
  assign m_wdata_o = m_valid_o ? wdata_q[head_q] : 64'd0;
  assign m_wstrb_o = m_valid_o ? wstrb_q[head_q] : 8'd0;

  assign push = s_valid_i && s_ready_o;
  assign pop = m_valid_o && m_ready_i;

  /*
   * The hazard query scans registered entries only.  Keeping source inputs
   * out of this expression prevents an upstream address calculation from
   * reaching Vector request ready through the cache lookup logic.
   */
  always_comb begin
    pending_write_hazard_o = 1'b0;
    for (integer entry = 0; entry < DEPTH; entry++) begin
      if (
        pending_write_query_valid_i &&
        entry_valid_q[entry] &&
        write_q[entry] &&
        addr_q[entry][19:3] ==
          pending_write_query_addr_i[19:3]
      )
        pending_write_hazard_o = 1'b1;
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      head_q <= '0;
      tail_q <= '0;
      count_q <= '0;
      for (integer entry = 0; entry < DEPTH; entry++) begin
        entry_valid_q[entry] <= 1'b0;
        write_q[entry] <= 1'b0;
        addr_q[entry] <= 20'd0;
        wdata_q[entry] <= 64'd0;
        wstrb_q[entry] <= 8'd0;
      end
    end else begin
      if (push) begin
        entry_valid_q[tail_q] <= 1'b1;
        write_q[tail_q] <= s_write_i;
        addr_q[tail_q] <= s_addr_i;
        wdata_q[tail_q] <= s_wdata_i;
        wstrb_q[tail_q] <= s_wstrb_i;
        tail_q <= next_ptr(tail_q);
      end

      if (pop) begin
        entry_valid_q[head_q] <= 1'b0;
        head_q <= next_ptr(head_q);
      end

      case ({push, pop})
        2'b10: count_q <= count_q + 1'b1;
        2'b01: count_q <= count_q - 1'b1;
        default: begin end
      endcase
    end
  end

  wire unused_pending_write_query_addr_low =
    ^pending_write_query_addr_i[2:0];

  initial begin
    if (DEPTH < 2)
      $error("DEPTH must be at least two");
  end

endmodule
