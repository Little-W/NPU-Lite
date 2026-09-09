/*
 * The Event Table uses five identical synchronous memories.  Every memory
 * receives the same write, while each copy supplies one independent read
 * port.  After reset_n rises, an address counter clears one row per cycle.
 * Requests remain stopped until that initialization pass completes.
 *
 * Entry layout:
 *   [18:7] producer command ID
 *   [6:3]  generation
 *   [2:0]  state
 */
module npu_event_table_sync #(
  parameter int unsigned EVENT_COUNT = 255,
  parameter bit READ0_RESPONSE_FORWARD = 1'b1,
  parameter bit READ1_RESPONSE_FORWARD = 1'b1,
  parameter bit READ2_RESPONSE_FORWARD = 1'b1,
  parameter bit READ3_RESPONSE_FORWARD = 1'b1,
  parameter bit READ4_RESPONSE_FORWARD = 1'b1,
  localparam int unsigned EVENT_ADDR_W =
    (EVENT_COUNT <= 1) ? 1 : $clog2(EVENT_COUNT)
) (
  input  logic                    clk_i,
  input  logic                    reset_n,
  input  logic                    clear_i,
  output logic                    init_done_o,

  input  logic                    write_valid_i,
  input  logic [EVENT_ADDR_W-1:0] write_addr_i,
  input  logic [18:0]             write_data_i,

  input  logic                    read0_valid_i,
  input  logic [EVENT_ADDR_W-1:0] read0_addr_i,
  output logic                    read0_valid_o,
  output logic [18:0]             read0_data_o,

  input  logic                    read1_valid_i,
  input  logic [EVENT_ADDR_W-1:0] read1_addr_i,
  output logic                    read1_valid_o,
  output logic [18:0]             read1_data_o,

  input  logic                    read2_valid_i,
  input  logic [EVENT_ADDR_W-1:0] read2_addr_i,
  output logic                    read2_valid_o,
  output logic [18:0]             read2_data_o,

  input  logic                    read3_valid_i,
  input  logic [EVENT_ADDR_W-1:0] read3_addr_i,
  output logic                    read3_valid_o,
  output logic [18:0]             read3_data_o,

  input  logic                    read4_valid_i,
  input  logic [EVENT_ADDR_W-1:0] read4_addr_i,
  output logic                    read4_valid_o,
  output logic [18:0]             read4_data_o
);
  localparam logic [18:0] EVENT_RESET_ENTRY = 19'd0;

  /*
   * A 255 x 19 copy fits in one RAMB18 on 7-series devices.  Separate
   * declarations keep inference predictable and give each client a
   * synchronous read port while retaining one common write.
   */
  logic [18:0] event_mem0_q [0:EVENT_COUNT-1];
  logic [18:0] event_mem1_q [0:EVENT_COUNT-1];
  logic [18:0] event_mem2_q [0:EVENT_COUNT-1];
  logic [18:0] event_mem3_q [0:EVENT_COUNT-1];
  logic [18:0] event_mem4_q [0:EVENT_COUNT-1];
  logic [EVENT_ADDR_W-1:0] init_addr_q;
  logic                    memory_write_valid;
  logic [EVENT_ADDR_W-1:0] memory_write_addr;
  logic [18:0]             memory_write_data;
  logic [18:0] event_mem0_read_q;
  logic [18:0] event_mem1_read_q;
  logic [18:0] event_mem2_read_q;
  logic [18:0] event_mem3_read_q;
  logic [18:0] event_mem4_read_q;
  logic [EVENT_ADDR_W-1:0] read0_addr_q;
  logic [EVENT_ADDR_W-1:0] read1_addr_q;
  logic [EVENT_ADDR_W-1:0] read2_addr_q;
  logic [EVENT_ADDR_W-1:0] read3_addr_q;
  logic [EVENT_ADDR_W-1:0] read4_addr_q;
  logic        read0_bypass_valid_q;
  logic        read1_bypass_valid_q;
  logic        read2_bypass_valid_q;
  logic        read3_bypass_valid_q;
  logic        read4_bypass_valid_q;
  logic [18:0] read0_bypass_data_q;
  logic [18:0] read1_bypass_data_q;
  logic [18:0] read2_bypass_data_q;
  logic [18:0] read3_bypass_data_q;
  logic [18:0] read4_bypass_data_q;

  always_comb begin
    memory_write_valid = 1'b1;
    memory_write_addr = init_addr_q;
    memory_write_data = EVENT_RESET_ENTRY;
    if (init_done_o) begin
      memory_write_valid = write_valid_i;
      memory_write_addr = write_addr_i;
      memory_write_data = write_data_i;
    end
  end

  always_comb begin
    read0_data_o = event_mem0_read_q;
    read1_data_o = event_mem1_read_q;
    read2_data_o = event_mem2_read_q;
    read3_data_o = event_mem3_read_q;
    read4_data_o = event_mem4_read_q;

    if (read0_bypass_valid_q)
      read0_data_o = read0_bypass_data_q;
    if (read1_bypass_valid_q)
      read1_data_o = read1_bypass_data_q;
    if (read2_bypass_valid_q)
      read2_data_o = read2_bypass_data_q;
    if (read3_bypass_valid_q)
      read3_data_o = read3_bypass_data_q;
    if (read4_bypass_valid_q)
      read4_data_o = read4_bypass_data_q;

    /*
     * A write may arrive one cycle after a read request, while that request's
     * registered response is being consumed.  Forward that write before the
     * request-cycle forwarding register and the block-RAM output.  The
     * configuration is disabled for command-admission ports because that
     * command's own reservation write is computed from the same response.
     */
    if (READ0_RESPONSE_FORWARD && read0_valid_o && write_valid_i &&
        (read0_addr_q == write_addr_i))
      read0_data_o = write_data_i;
    if (READ1_RESPONSE_FORWARD && read1_valid_o && write_valid_i &&
        (read1_addr_q == write_addr_i))
      read1_data_o = write_data_i;
    if (READ2_RESPONSE_FORWARD && read2_valid_o && write_valid_i &&
        (read2_addr_q == write_addr_i))
      read2_data_o = write_data_i;
    if (READ3_RESPONSE_FORWARD && read3_valid_o && write_valid_i &&
        (read3_addr_q == write_addr_i))
      read3_data_o = write_data_i;
    if (READ4_RESPONSE_FORWARD && read4_valid_o && write_valid_i &&
        (read4_addr_q == write_addr_i))
      read4_data_o = write_data_i;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      init_addr_q <= '0;
      init_done_o <= 1'b0;
      read0_valid_o <= 1'b0;
      read1_valid_o <= 1'b0;
      read2_valid_o <= 1'b0;
      read3_valid_o <= 1'b0;
      read4_valid_o <= 1'b0;
      read0_addr_q <= '0;
      read1_addr_q <= '0;
      read2_addr_q <= '0;
      read3_addr_q <= '0;
      read4_addr_q <= '0;
      read0_bypass_valid_q <= 1'b0;
      read1_bypass_valid_q <= 1'b0;
      read2_bypass_valid_q <= 1'b0;
      read3_bypass_valid_q <= 1'b0;
      read4_bypass_valid_q <= 1'b0;
      read0_bypass_data_q <= '0;
      read1_bypass_data_q <= '0;
      read2_bypass_data_q <= '0;
      read3_bypass_data_q <= '0;
      read4_bypass_data_q <= '0;
    end else if (clear_i) begin
      init_addr_q <= '0;
      init_done_o <= 1'b0;
      read0_valid_o <= 1'b0;
      read1_valid_o <= 1'b0;
      read2_valid_o <= 1'b0;
      read3_valid_o <= 1'b0;
      read4_valid_o <= 1'b0;
      read0_bypass_valid_q <= 1'b0;
      read1_bypass_valid_q <= 1'b0;
      read2_bypass_valid_q <= 1'b0;
      read3_bypass_valid_q <= 1'b0;
      read4_bypass_valid_q <= 1'b0;
    end else begin
      if (!init_done_o) begin
        if (init_addr_q == EVENT_ADDR_W'(EVENT_COUNT - 1)) begin
          init_done_o <= 1'b1;
        end else begin
          init_addr_q <= init_addr_q + 1'b1;
        end
      end

      read0_valid_o <= init_done_o && read0_valid_i;
      read1_valid_o <= init_done_o && read1_valid_i;
      read2_valid_o <= init_done_o && read2_valid_i;
      read3_valid_o <= init_done_o && read3_valid_i;
      read4_valid_o <= init_done_o && read4_valid_i;
      if (read0_valid_i) begin
        read0_addr_q <= read0_addr_i;
        read0_bypass_valid_q <= write_valid_i
                              && (write_addr_i == read0_addr_i);
        read0_bypass_data_q <= write_data_i;
      end
      if (read1_valid_i) begin
        read1_addr_q <= read1_addr_i;
        read1_bypass_valid_q <= write_valid_i
                              && (write_addr_i == read1_addr_i);
        read1_bypass_data_q <= write_data_i;
      end
      if (read2_valid_i) begin
        read2_addr_q <= read2_addr_i;
        read2_bypass_valid_q <= write_valid_i
                              && (write_addr_i == read2_addr_i);
        read2_bypass_data_q <= write_data_i;
      end
      if (read3_valid_i) begin
        read3_addr_q <= read3_addr_i;
        read3_bypass_valid_q <= write_valid_i
                              && (write_addr_i == read3_addr_i);
        read3_bypass_data_q <= write_data_i;
      end
      if (read4_valid_i) begin
        read4_addr_q <= read4_addr_i;
        read4_bypass_valid_q <= write_valid_i
                              && (write_addr_i == read4_addr_i);
        read4_bypass_data_q <= write_data_i;
      end
    end
  end

  /*
   * The memory process has no reset branch, which keeps the arrays compatible
   * with block RAM inference.  Initialization owns the common write port;
   * normal writes begin on the cycle after the last row is cleared.
   */
  always_ff @(posedge clk_i) begin
    if (read0_valid_i)
      event_mem0_read_q <= event_mem0_q[read0_addr_i];
    if (read1_valid_i)
      event_mem1_read_q <= event_mem1_q[read1_addr_i];
    if (read2_valid_i)
      event_mem2_read_q <= event_mem2_q[read2_addr_i];
    if (read3_valid_i)
      event_mem3_read_q <= event_mem3_q[read3_addr_i];
    if (read4_valid_i)
      event_mem4_read_q <= event_mem4_q[read4_addr_i];

    if (memory_write_valid) begin
      event_mem0_q[memory_write_addr] <= memory_write_data;
      event_mem1_q[memory_write_addr] <= memory_write_data;
      event_mem2_q[memory_write_addr] <= memory_write_data;
      event_mem3_q[memory_write_addr] <= memory_write_data;
      event_mem4_q[memory_write_addr] <= memory_write_data;
    end
  end
endmodule
