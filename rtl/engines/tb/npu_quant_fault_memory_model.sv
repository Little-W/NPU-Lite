// 测试专用：有序多在途 L1 响应模型，可注入地址故障及握手反压。
module npu_quant_fault_memory_model #(
  parameter integer ADDR_W = 21,
  parameter integer MEM_BYTES = 4096,
  parameter integer QUEUE_DEPTH = 16,
  parameter integer RESPONSE_LATENCY = 2,
  localparam integer PTR_W = $clog2(QUEUE_DEPTH),
  localparam integer COUNT_W = $clog2(QUEUE_DEPTH + 1)
) (
  input  logic                clk_i,
  input  logic                reset_n,
  input  logic                stall_mode_i,
  input logic fault_enable_i,input logic [ADDR_W-1:0] fault_address_i,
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
        end else if(fault_enable_i && req_addr_i==fault_address_i)begin
          response_status_q[tail_q]<=3'd2;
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
