module npu_pipelined_memory_model #(
  parameter integer ADDR_W = 20,
  parameter integer MEM_BYTES = 4096,
  parameter integer QUEUE_DEPTH = 16,
  parameter integer RESPONSE_LATENCY = 2,
  localparam integer PTR_W = $clog2(QUEUE_DEPTH),
  localparam integer COUNT_W = $clog2(QUEUE_DEPTH + 1)
) (
  input  logic                clk_i,
  input  logic                reset_n,
  input  logic                stall_mode_i,
  input  logic                req_valid_i,
  output logic                req_ready_o,
  input  logic                req_write_i,
  input  logic [ADDR_W-1:0]   req_addr_i,
  input  logic [63:0]         req_wdata_i,
  input  logic [7:0]          req_wstrb_i,
  output logic                rsp_valid_o,
  input  logic                rsp_ready_i,
  output logic [63:0]         rsp_rdata_o,
  output logic [2:0]          rsp_status_o
);

  logic [7:0] mem [0:MEM_BYTES-1];
  logic [63:0] response_data_q [0:QUEUE_DEPTH-1];
  logic [2:0] response_status_q [0:QUEUE_DEPTH-1];
  longint unsigned response_due_q [0:QUEUE_DEPTH-1];
  logic [PTR_W-1:0] head_q;
  logic [PTR_W-1:0] tail_q;
  logic [COUNT_W-1:0] count_q;
  longint unsigned cycle_q;
  longint unsigned accepted_q;
  longint unsigned last_due_q;
  longint unsigned requested_due;
  longint unsigned ordered_due;
  logic request_push;
  logic response_pop;
  logic queue_has_space;
  logic request_pattern_allows;
  integer lane;

  assign queue_has_space =
    count_q < COUNT_W'(QUEUE_DEPTH) || response_pop;
  assign request_pattern_allows =
    !stall_mode_i ||
    (
      cycle_q[2:0] != 3'd2 &&
      cycle_q[2:0] != 3'd5
    );
  assign req_ready_o = queue_has_space && request_pattern_allows;
  assign request_push = req_valid_i && req_ready_o;

  assign rsp_valid_o =
    count_q != 0 && cycle_q >= response_due_q[head_q];
  assign rsp_rdata_o = response_data_q[head_q];
  assign rsp_status_o = response_status_q[head_q];
  assign response_pop = rsp_valid_o && rsp_ready_i;

  always @* begin
    requested_due =
      cycle_q +
      64'(RESPONSE_LATENCY) +
      (
        stall_mode_i
          ? {62'd0, accepted_q[1:0]}
          : 64'd0
      );
    if (requested_due > last_due_q)
      ordered_due = requested_due;
    else
      ordered_due = last_due_q + 1'b1;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      head_q <= '0;
      tail_q <= '0;
      count_q <= '0;
      cycle_q <= 64'd0;
      accepted_q <= 64'd0;
      last_due_q <= 64'd0;
      for (lane = 0; lane < QUEUE_DEPTH; lane = lane + 1) begin
        response_data_q[lane] <= 64'd0;
        response_status_q[lane] <= 3'd0;
        response_due_q[lane] <= 64'd0;
      end
    end else begin
      cycle_q <= cycle_q + 1'b1;

      if (request_push) begin
        response_data_q[tail_q] <= 64'd0;
        response_due_q[tail_q] <= ordered_due;
        last_due_q <= ordered_due;
        accepted_q <= accepted_q + 1'b1;
        if (
          req_addr_i[2:0] != 0 ||
          req_addr_i > ADDR_W'(MEM_BYTES - 8)
        ) begin
          response_status_q[tail_q] <=
            req_addr_i[2:0] != 0 ? 3'd3 : 3'd2;
        end else begin
          response_status_q[tail_q] <= 3'd0;
          for (lane = 0; lane < 8; lane = lane + 1) begin
            response_data_q[tail_q][lane * 8 +: 8] <=
              mem[int'(req_addr_i) + lane];
            if (req_write_i && req_wstrb_i[lane])
              mem[int'(req_addr_i) + lane] <=
                req_wdata_i[lane * 8 +: 8];
          end
        end
      end

      case ({request_push, response_pop})
        2'b10: begin
          tail_q <= tail_q + 1'b1;
          count_q <= count_q + 1'b1;
        end
        2'b01: begin
          head_q <= head_q + 1'b1;
          count_q <= count_q - 1'b1;
        end
        2'b11: begin
          head_q <= head_q + 1'b1;
          tail_q <= tail_q + 1'b1;
        end
        default: begin end
      endcase
    end
  end

  initial begin
    if (QUEUE_DEPTH < 2 || (QUEUE_DEPTH & (QUEUE_DEPTH - 1)) != 0)
      $error("QUEUE_DEPTH must be a power of two of at least two");
    if (RESPONSE_LATENCY < 1)
      $error("RESPONSE_LATENCY must be positive");
  end

endmodule

// Unit-test memory for clients that use the physical 1R1W L1 organization.
// Read and write requests are accepted independently and may handshake on the
// same cycle. A read observes the value before a same-cycle write (read-first).
module npu_pipelined_dual_memory_model #(
  parameter integer ADDR_W = 20,
  parameter integer MEM_BYTES = 4096,
  parameter integer QUEUE_DEPTH = 16,
  localparam integer PTR_W = $clog2(QUEUE_DEPTH),
  localparam integer COUNT_W = $clog2(QUEUE_DEPTH + 1)
) (
  input logic clk_i,
  input logic reset_n,
  input logic stall_mode_i,
  input logic read_req_valid_i,
  output logic read_req_ready_o,
  input logic [ADDR_W-1:0] read_req_addr_i,
  input logic read_req_write_i,
  input logic [63:0] read_req_data_i,
  input logic [7:0] read_req_strb_i,
  output logic read_rsp_valid_o,
  input logic read_rsp_ready_i,
  output logic [63:0] read_rsp_data_o,
  output logic [2:0] read_rsp_status_o,
  input logic write_req_valid_i,
  output logic write_req_ready_o,
  input logic [ADDR_W-1:0] write_req_addr_i,
  input logic [63:0] write_req_data_i,
  input logic [7:0] write_req_strb_i,
  output logic write_rsp_valid_o,
  input logic write_rsp_ready_i,
  output logic [2:0] write_rsp_status_o
);
  logic [7:0] mem [0:MEM_BYTES-1];
  logic [63:0] read_data_q [0:QUEUE_DEPTH-1];
  logic [2:0] read_status_q [0:QUEUE_DEPTH-1];
  logic [2:0] write_status_q [0:QUEUE_DEPTH-1];
  logic [PTR_W-1:0] read_head_q, read_tail_q;
  logic [PTR_W-1:0] write_head_q, write_tail_q;
  logic [COUNT_W-1:0] read_count_q, write_count_q;
  logic [31:0] cycle_q;
  wire read_pop = read_rsp_valid_o && read_rsp_ready_i;
  wire write_pop = write_rsp_valid_o && write_rsp_ready_i;
  wire read_pattern_allows = !stall_mode_i || cycle_q[2:0] != 3'd2;
  wire write_pattern_allows = !stall_mode_i || cycle_q[2:0] != 3'd5;
  wire read_push = read_req_valid_i && read_req_ready_o;
  wire write_push = write_req_valid_i && write_req_ready_o;
  integer lane;

  // Kept visible for the surrounding complex-engine testbench's memory
  // initialization and result checks.
  wire [COUNT_W:0] count_q = read_count_q + write_count_q;
  assign read_req_ready_o = read_pattern_allows &&
      (read_count_q < COUNT_W'(QUEUE_DEPTH) || read_pop);
  assign write_req_ready_o = write_pattern_allows &&
      (write_count_q < COUNT_W'(QUEUE_DEPTH) || write_pop);
  assign read_rsp_valid_o = read_count_q != 0;
  assign read_rsp_data_o = read_data_q[read_head_q];
  assign read_rsp_status_o = read_status_q[read_head_q];
  assign write_rsp_valid_o = write_count_q != 0;
  assign write_rsp_status_o = write_status_q[write_head_q];

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      read_head_q <= '0;
      read_tail_q <= '0;
      read_count_q <= '0;
      write_head_q <= '0;
      write_tail_q <= '0;
      write_count_q <= '0;
      cycle_q <= '0;
    end else begin
      cycle_q <= cycle_q + 1'b1;
      if (read_push) begin
        if (read_req_addr_i[2:0] != 0 ||
            read_req_addr_i > ADDR_W'(MEM_BYTES - 8)) begin
          read_data_q[read_tail_q] <= 64'd0;
          read_status_q[read_tail_q] <= read_req_addr_i[2:0] != 0 ? 3'd3 : 3'd2;
        end else begin
          read_status_q[read_tail_q] <= 3'd0;
          read_data_q[read_tail_q] <= 64'd0;
          for (lane = 0; lane < 8; lane = lane + 1) begin
            if (read_req_write_i && read_req_strb_i[lane])
              mem[int'(read_req_addr_i) + lane] <= read_req_data_i[lane*8 +: 8];
            else if (!read_req_write_i)
              read_data_q[read_tail_q][lane*8 +: 8] <=
                  mem[int'(read_req_addr_i) + lane];
          end
        end
      end
      if (write_push) begin
        if (write_req_addr_i[2:0] != 0 ||
            write_req_addr_i > ADDR_W'(MEM_BYTES - 8)) begin
          write_status_q[write_tail_q] <= write_req_addr_i[2:0] != 0 ? 3'd3 : 3'd2;
        end else begin
          write_status_q[write_tail_q] <= 3'd0;
          for (lane = 0; lane < 8; lane = lane + 1)
            if (write_req_strb_i[lane])
              mem[int'(write_req_addr_i) + lane] <= write_req_data_i[lane*8 +: 8];
        end
      end
      case ({read_push, read_pop})
        2'b10: begin read_tail_q <= read_tail_q + 1'b1; read_count_q <= read_count_q + 1'b1; end
        2'b01: begin read_head_q <= read_head_q + 1'b1; read_count_q <= read_count_q - 1'b1; end
        2'b11: begin read_tail_q <= read_tail_q + 1'b1; read_head_q <= read_head_q + 1'b1; end
        default: begin end
      endcase
      case ({write_push, write_pop})
        2'b10: begin write_tail_q <= write_tail_q + 1'b1; write_count_q <= write_count_q + 1'b1; end
        2'b01: begin write_head_q <= write_head_q + 1'b1; write_count_q <= write_count_q - 1'b1; end
        2'b11: begin write_tail_q <= write_tail_q + 1'b1; write_head_q <= write_head_q + 1'b1; end
        default: begin end
      endcase
    end
  end

  initial begin
    if (QUEUE_DEPTH < 2 || (QUEUE_DEPTH & (QUEUE_DEPTH - 1)) != 0)
      $error("QUEUE_DEPTH must be a power of two of at least two");
  end
endmodule
