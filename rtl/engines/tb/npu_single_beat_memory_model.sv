module npu_single_beat_memory_model #(
  parameter integer ADDR_W = 21,
  parameter integer MEM_BYTES = 4096,
  // Extra cycles from a request/response handshake to RVALID.  Defaults
  // preserve the original immediate-next-cycle model; DMA tests can model a
  // deterministic DDR first-beat and inter-beat delay without changing the
  // DUT protocol.
  parameter integer READ_FIRST_RESPONSE_DELAY = 0,
  parameter integer READ_INTERBEAT_DELAY = 0,
  parameter bit ENABLE_SECOND_WRITE_PORT = 1'b0,
  localparam integer MAX_RESPONSE_DELAY =
    READ_FIRST_RESPONSE_DELAY > READ_INTERBEAT_DELAY
      ? READ_FIRST_RESPONSE_DELAY : READ_INTERBEAT_DELAY,
  localparam integer RESPONSE_DELAY_W =
    MAX_RESPONSE_DELAY > 0 ? $clog2(MAX_RESPONSE_DELAY + 1) : 1
) (
  input  logic                clk_i,
  input  logic                reset_n,
  input  logic                req_valid_i,
  output logic                req_ready_o,
  input  logic                req_write_i,
  input  logic [ADDR_W-1:0]   req_addr_i,
  input  logic [63:0]         req_wdata_i,
  input  logic [7:0]          req_wstrb_i,
  input  logic [7:0]          req_burst_len_i,
  output logic                rsp_valid_o,
  input  logic                rsp_ready_i,
  output logic [63:0]         rsp_rdata_o,
  output logic [2:0]          rsp_status_o,
  input  logic                write2_valid_i,
  output logic                write2_ready_o,
  input  logic [ADDR_W-1:0]   write2_addr_i,
  input  logic [63:0]         write2_data_i,
  input  logic [7:0]          write2_strb_i,
  output logic                write2_rsp_valid_o,
  input  logic                write2_rsp_ready_i,
  output logic [2:0]          write2_rsp_status_o
);

  logic [7:0] mem [0:MEM_BYTES-1];
  logic pending_q;
  logic response_wait_q;
  logic [RESPONSE_DELAY_W-1:0] response_wait_cycles_q;
  logic [63:0] response_data_q;
  logic [2:0] response_status_q;
  logic write2_rsp_valid_q;
  logic [2:0] write2_rsp_status_q;
  logic [ADDR_W-1:0] request_addr_q;
  logic [8:0] beats_remaining_q;
  localparam integer MEM_ADDR_W = $clog2(MEM_BYTES);
  logic [MEM_ADDR_W-1:0] address_index;
  integer lane;

  assign req_ready_o = !pending_q && !response_wait_q;
  assign rsp_valid_o = pending_q;
  assign rsp_rdata_o = response_data_q;
  assign rsp_status_o = response_status_q;
  assign write2_ready_o = ENABLE_SECOND_WRITE_PORT && !write2_rsp_valid_q;
  assign write2_rsp_valid_o = write2_rsp_valid_q;
  assign write2_rsp_status_o = write2_rsp_status_q;
  assign address_index = req_addr_i[MEM_ADDR_W-1:0];

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      pending_q <= 1'b0;
      response_wait_q <= 1'b0;
      response_wait_cycles_q <= '0;
      response_data_q <= 64'd0;
      response_status_q <= 3'd0;
      write2_rsp_valid_q <= 1'b0;
      write2_rsp_status_q <= 3'd0;
      request_addr_q <= '0;
      beats_remaining_q <= 9'd0;
    end else begin
      if (write2_rsp_valid_q && write2_rsp_ready_i)
        write2_rsp_valid_q <= 1'b0;

      if (ENABLE_SECOND_WRITE_PORT && write2_valid_i && write2_ready_o) begin
        write2_rsp_valid_q <= 1'b1;
        if (write2_addr_i > ADDR_W'(MEM_BYTES - 8)) begin
          write2_rsp_status_q <= 3'd2;
        end else begin
          write2_rsp_status_q <= 3'd0;
          for (lane = 0; lane < 8; lane = lane + 1)
            if (write2_strb_i[lane])
              mem[int'(write2_addr_i[MEM_ADDR_W-1:0]) + lane] <=
                write2_data_i[lane * 8 +: 8];
        end
      end

      if (response_wait_q) begin
        if (response_wait_cycles_q == 0) begin
          response_wait_q <= 1'b0;
          pending_q <= 1'b1;
        end else begin
          response_wait_cycles_q <= response_wait_cycles_q - 1'b1;
        end
      end

      if (pending_q && rsp_ready_i) begin
        if (beats_remaining_q > 9'd1) begin
          request_addr_q <= request_addr_q + ADDR_W'(8);
          beats_remaining_q <= beats_remaining_q - 1'b1;
          response_data_q <= 64'd0;
          if (request_addr_q > ADDR_W'(MEM_BYTES - 16)) begin
            response_status_q <= 3'd2;
          end else begin
            response_status_q <= 3'd0;
            for (lane = 0; lane < 8; lane = lane + 1) begin
              response_data_q[lane * 8 +: 8] <=
                mem[int'(request_addr_q[MEM_ADDR_W-1:0]) + 8 + lane];
            end
          end
          if (READ_INTERBEAT_DELAY != 0) begin
            pending_q <= 1'b0;
            response_wait_q <= 1'b1;
            response_wait_cycles_q <=
              RESPONSE_DELAY_W'(READ_INTERBEAT_DELAY - 1);
          end
        end else begin
          pending_q <= 1'b0;
          beats_remaining_q <= 9'd0;
        end
      end

      if (req_valid_i && req_ready_o) begin
        if (READ_FIRST_RESPONSE_DELAY == 0) begin
          pending_q <= 1'b1;
        end else begin
          response_wait_q <= 1'b1;
          response_wait_cycles_q <=
            RESPONSE_DELAY_W'(READ_FIRST_RESPONSE_DELAY - 1);
        end
        request_addr_q <= req_addr_i;
        beats_remaining_q <= {1'b0, req_burst_len_i} + 9'd1;
        response_data_q <= 64'd0;
        if ((req_addr_i > ADDR_W'(MEM_BYTES - 8)) ||
            (req_write_i && (req_burst_len_i != 8'd0))) begin
          response_status_q <= 3'd2;
        end else begin
          response_status_q <= 3'd0;
          for (lane = 0; lane < 8; lane = lane + 1) begin
            response_data_q[lane * 8 +: 8] <=
              mem[int'(address_index) + lane];
            if (req_write_i && req_wstrb_i[lane])
              mem[int'(address_index) + lane] <=
                req_wdata_i[lane * 8 +: 8];
          end
        end
      end
    end
  end

  initial begin
    if (READ_FIRST_RESPONSE_DELAY < 0 || READ_INTERBEAT_DELAY < 0)
      $error("npu_single_beat_memory_model response delays must be non-negative");
  end

endmodule
