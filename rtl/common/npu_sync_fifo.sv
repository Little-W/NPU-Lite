/* Synchronous FIFO with configurable capacity and registered head data.
 * Full queues accept replacement on a simultaneous pop. clear_i discards
 * all entries synchronously and wins over push/pop; payload never resets.
 */
module npu_sync_fifo #(
  parameter int unsigned WIDTH = 64,
  parameter int unsigned DEPTH = 2,
  // For very wide, shallow payload queues, keep the two entries stationary
  // and rotate head/tail pointers instead of copying the tail payload into
  // the head register on a full pop. This can reduce write-side muxing at the
  // cost of a combinational head-select mux. Disabled for ordinary queues.
  parameter bit CIRCULAR_DEPTH2 = 1'b0,
  // When set, a full FIFO does not expose the downstream ready signal at its
  // input. This deliberately trades one upstream stall at the full-to-not-full
  // transition for a hard combinational timing boundary.
  parameter bit CUT_READY = 1'b0,
  // Store shallow payloads in registers instead of inferring a distributed
  // or block RAM. Useful when direct RAM-address paths need extra hold delay.
  parameter bit REGISTER_STORAGE = 1'b0,
  parameter bit BLOCK_RAM = 1'b0
) (
  input  logic             clk_i,
  input  logic             reset_n,
  input  logic             clear_i,
  input  logic             s_valid_i,
  output logic             s_ready_o,
  input  logic [WIDTH-1:0] s_data_i,
  output logic             m_valid_o,
  input  logic             m_ready_i,
  output logic [WIDTH-1:0] m_data_o,
  output logic             empty_after_o
);
  if (DEPTH == 1) begin : g_single_entry
    logic valid_q;
    logic [WIDTH-1:0] data_q;
    wire push = s_valid_i && s_ready_o;
    wire pop = valid_q && m_ready_i;

    assign s_ready_o = !valid_q || pop;
    assign m_valid_o = valid_q;
    assign m_data_o = data_q;
    assign empty_after_o = !push && (!valid_q || pop);

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) valid_q <= 1'b0;
      else if (clear_i) valid_q <= 1'b0;
      else if (push || pop) valid_q <= push;
    end
    always_ff @(posedge clk_i) begin
      if (!clear_i && push) data_q <= s_data_i;
    end
  end else if (DEPTH == 2 && CIRCULAR_DEPTH2) begin : g_two_entries_circular
    logic [WIDTH-1:0] entry0_q, entry1_q;
    logic head_q, tail_q;
    logic [1:0] count_q;
    wire push = s_valid_i && s_ready_o;
    wire pop = m_valid_o && m_ready_i;
    wire full = count_q == 2'd2;

    assign s_ready_o = !full || (!CUT_READY && pop);
    assign m_valid_o = count_q != 0;
    assign m_data_o = head_q ? entry1_q : entry0_q;
    assign empty_after_o = !push &&
      (count_q == 0 || (pop && !full));

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        head_q <= 1'b0;
        tail_q <= 1'b0;
        count_q <= 2'd0;
      end else if (clear_i) begin
        head_q <= 1'b0;
        tail_q <= 1'b0;
        count_q <= 2'd0;
      end else begin
        if (push) tail_q <= ~tail_q;
        if (pop) head_q <= ~head_q;
        case ({push, pop})
          2'b10: count_q <= count_q + 1'b1;
          2'b01: count_q <= count_q - 1'b1;
          default: begin end
        endcase
      end
    end

    always_ff @(posedge clk_i) begin
      if (!clear_i && push) begin
        if (tail_q) entry1_q <= s_data_i;
        else entry0_q <= s_data_i;
      end
    end
  end else if (DEPTH == 2) begin : g_two_entries
    logic valid_q, full_q;
    logic [WIDTH-1:0] head_q, tail_q;
    wire push = s_valid_i && s_ready_o;
    wire pop = valid_q && m_ready_i;

    assign s_ready_o = !full_q || (!CUT_READY && pop);
    assign m_valid_o = valid_q;
    assign m_data_o = head_q;
    assign empty_after_o = !push && (!valid_q || (pop && !full_q));

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        valid_q <= 1'b0;
        full_q <= 1'b0;
      end else if (clear_i) begin
        valid_q <= 1'b0;
        full_q <= 1'b0;
      end else begin
        case ({push, pop})
          2'b10: begin
            valid_q <= 1'b1;
            full_q <= valid_q;
          end
          2'b01: begin
            valid_q <= full_q;
            full_q <= 1'b0;
          end
          default: begin end
        endcase
      end
    end

    always_ff @(posedge clk_i) begin
      if (!clear_i) begin
        if (pop && full_q)
          head_q <= tail_q;
        else if (push && (!valid_q || pop))
          head_q <= s_data_i;
        if (push && valid_q && (!pop || full_q))
          tail_q <= s_data_i;
      end
    end
  end else if (REGISTER_STORAGE) begin : g_register_entries
    localparam int unsigned PTR_WIDTH = $clog2(DEPTH);
    localparam int unsigned COUNT_WIDTH = $clog2(DEPTH + 1);
    logic [WIDTH-1:0] payload_q [0:DEPTH-1];
    logic [PTR_WIDTH-1:0] head_q, tail_q;
    logic [COUNT_WIDTH-1:0] count_q;
    wire [PTR_WIDTH-1:0] next_head = head_q == PTR_WIDTH'(DEPTH - 1)
        ? '0 : head_q + 1'b1;
    wire [PTR_WIDTH-1:0] next_tail = tail_q == PTR_WIDTH'(DEPTH - 1)
        ? '0 : tail_q + 1'b1;
    wire push = s_valid_i && s_ready_o;
    wire pop = m_valid_o && m_ready_i;

    assign s_ready_o = count_q < COUNT_WIDTH'(DEPTH) || (!CUT_READY && pop);
    assign m_valid_o = count_q != 0;
    assign empty_after_o = !push &&
        (count_q == 0 || (pop && count_q == COUNT_WIDTH'(1)));

    always_comb begin
      m_data_o = '0;
      for (integer entry = 0; entry < DEPTH; entry++) begin
        if (head_q == PTR_WIDTH'(entry))
          m_data_o = payload_q[entry];
      end
    end

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        head_q <= '0;
        tail_q <= '0;
        count_q <= '0;
      end else if (clear_i) begin
        head_q <= '0;
        tail_q <= '0;
        count_q <= '0;
      end else begin
        if (pop) head_q <= next_head;
        if (push) tail_q <= next_tail;
        case ({push, pop})
          2'b10: count_q <= count_q + 1'b1;
          2'b01: count_q <= count_q - 1'b1;
          default: begin end
        endcase
      end
    end

    for (genvar entry = 0; entry < DEPTH; entry++) begin : g_entry_register
      always_ff @(posedge clk_i) begin
        if (!clear_i && push && tail_q == PTR_WIDTH'(entry))
          payload_q[entry] <= s_data_i;
      end
    end
  end else begin : g_ram_entries
    localparam int unsigned PTR_WIDTH = $clog2(DEPTH);
    localparam int unsigned COUNT_WIDTH = $clog2(DEPTH + 1);
    logic [PTR_WIDTH-1:0] head_q, tail_q;
    logic [COUNT_WIDTH-1:0] count_q;
    logic head_from_ram_q;
    logic [WIDTH-1:0] bypass_data_q, ram_data;
    wire [PTR_WIDTH-1:0] next_head = head_q == PTR_WIDTH'(DEPTH - 1)
        ? '0 : head_q + 1'b1;
    wire [PTR_WIDTH-1:0] next_tail = tail_q == PTR_WIDTH'(DEPTH - 1)
        ? '0 : tail_q + 1'b1;
    wire push = s_valid_i && s_ready_o;
    wire pop = m_valid_o && m_ready_i;
    wire prefetch = pop && count_q > COUNT_WIDTH'(1);
    wire bypass = push && (count_q == 0 ||
                          (pop && count_q == COUNT_WIDTH'(1)));

    assign s_ready_o = count_q < COUNT_WIDTH'(DEPTH) || (!CUT_READY && pop);
    assign m_valid_o = count_q != 0;
    assign m_data_o = head_from_ram_q ? ram_data : bypass_data_q;
    assign empty_after_o = !push &&
        (count_q == 0 || (pop && count_q == COUNT_WIDTH'(1)));

    // The current head is already registered. Popping it synchronously
    // reads the next entry, so consecutive pops need no extra bubble.
    // Replacing the sole entry bypasses RAM; a full replacement writes the
    // old head slot and reads its successor, avoiding read/write aliasing.
    npu_sync_sdp_ram #(.WIDTH(WIDTH), .DEPTH(DEPTH), .BLOCK_RAM(BLOCK_RAM)) u_payload_ram (
      .clk_i(clk_i),
      .write_valid_i(push && !clear_i),
      .write_addr_i(tail_q),
      .write_data_i(s_data_i),
      .read_valid_i(prefetch && !clear_i),
      .read_addr_i(next_head),
      .read_data_o(ram_data)
    );

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        head_q <= '0;
        tail_q <= '0;
        count_q <= '0;
        head_from_ram_q <= 1'b0;
      end else if (clear_i) begin
        head_q <= '0;
        tail_q <= '0;
        count_q <= '0;
        head_from_ram_q <= 1'b0;
      end else begin
        if (pop) head_q <= next_head;
        if (push) tail_q <= next_tail;
        if (prefetch) head_from_ram_q <= 1'b1;
        else if (bypass) head_from_ram_q <= 1'b0;
        case ({push, pop})
          2'b10: count_q <= count_q + 1'b1;
          2'b01: count_q <= count_q - 1'b1;
          default: begin end
        endcase
      end
    end
    always_ff @(posedge clk_i) begin
      if (!clear_i && bypass) bypass_data_q <= s_data_i;
    end
  end

  initial begin
    if (DEPTH < 1 || WIDTH < 1)
      $fatal(1, "npu_sync_fifo requires positive DEPTH and WIDTH");
  end
endmodule
