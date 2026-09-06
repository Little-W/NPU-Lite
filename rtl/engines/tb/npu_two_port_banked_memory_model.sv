module npu_two_port_banked_memory_model #(
  parameter integer ADDR_W = 20,
  parameter integer MEM_BYTES = 8192,
  parameter integer BANKS = 16
) (
  input  logic                clk_i,
  input  logic                reset_n,
  input  logic [1:0]          req_valid_i,
  output logic [1:0]          req_ready_o,
  input  logic [1:0]          req_write_i,
  input  logic [2*ADDR_W-1:0] req_addr_i,
  input  logic [127:0]        req_wdata_i,
  input  logic [15:0]         req_wstrb_i,
  output logic [1:0]          rsp_valid_o,
  input  logic [1:0]          rsp_ready_i,
  output logic [127:0]        rsp_rdata_o,
  output logic [5:0]          rsp_status_o
);

  localparam integer MEM_ADDR_W = $clog2(MEM_BYTES);
  localparam integer BANK_W = $clog2(BANKS);
  logic [7:0] mem [0:MEM_BYTES-1];
  logic [1:0] pending_q;
  logic [127:0] response_data_q;
  logic [5:0] response_status_q;
  logic conflict_priority_q;
  logic [BANK_W-1:0] request_bank [0:1];
  integer port;
  integer lane;

  assign request_bank[0] = req_addr_i[3 +: BANK_W];
  assign request_bank[1] = req_addr_i[ADDR_W + 3 +: BANK_W];

  always_comb begin
    req_ready_o = ~pending_q;
    if (req_valid_i == 2'b11 && req_ready_o == 2'b11 &&
        request_bank[0] == request_bank[1]) begin
      if (conflict_priority_q)
        req_ready_o[0] = 1'b0;
      else
        req_ready_o[1] = 1'b0;
    end
  end

  assign rsp_valid_o = pending_q;
  assign rsp_rdata_o = response_data_q;
  assign rsp_status_o = response_status_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      pending_q <= 2'b00;
      response_data_q <= 128'd0;
      response_status_q <= 6'd0;
      conflict_priority_q <= 1'b0;
    end else begin
      for (port = 0; port < 2; port = port + 1) begin
        if (pending_q[port] && rsp_ready_i[port])
          pending_q[port] <= 1'b0;

        if (req_valid_i[port] && req_ready_o[port]) begin
          pending_q[port] <= 1'b1;
          response_data_q[port*64 +: 64] <= 64'd0;
          if (req_addr_i[port*ADDR_W +: ADDR_W] >
              ADDR_W'(MEM_BYTES - 8)) begin
            response_status_q[port*3 +: 3] <= 3'd2;
          end else begin
            response_status_q[port*3 +: 3] <= 3'd0;
            for (lane = 0; lane < 8; lane = lane + 1) begin
              response_data_q[port*64 + lane*8 +: 8] <=
                mem[int'(req_addr_i[
                  port*ADDR_W +: MEM_ADDR_W
                ]) + lane];
              if (req_write_i[port] && req_wstrb_i[port*8 + lane])
                mem[int'(req_addr_i[
                  port*ADDR_W +: MEM_ADDR_W
                ]) + lane] <= req_wdata_i[port*64 + lane*8 +: 8];
            end
          end
        end
      end

      if (req_valid_i == 2'b11 && req_ready_o != 2'b00 &&
          request_bank[0] == request_bank[1])
        conflict_priority_q <= ~conflict_priority_q;
    end
  end

  initial begin
    if (BANKS != 16)
      $fatal(1, "test memory bank mapping must match the 16-bank L1BUF");
  end

endmodule
