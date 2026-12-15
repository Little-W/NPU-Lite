// 汇总各 L1 写端口的地址冲突，并记录最近一次已接受写事务供旁路判断。
module npu_matrix_write_hazard (
  input  wire logic                                       clk_i,               // 系统时钟
  input  wire logic                                       reset_n,             // 同步低有效复位
  input  wire npu_write_event_pkg::npu_write_event_t [3:0] hazard_candidates_i, // 四路写冲突候选事件
  input  wire npu_write_event_pkg::npu_write_event_t [4:0] accepted_writes_i,   // 五路已接受 L1 写事件
  output wire logic                                       hazard_valid_o,      // 写冲突有效标志
  output wire logic [20:0]                                hazard_addr_o,       // 最高优先级写冲突地址
  output wire logic                                       hazard_multiple_o,   // 多路同时冲突标志
  output wire logic                                       recent_write_valid_o,// 最近一次写有效
  output wire logic [20:0]                                recent_write_addr_o, // 最近一次写地址
  output wire logic [7:0]                                 recent_write_strb_o  // 最近一次写字节使能
);
  import npu_write_event_pkg::*;

  logic        hazard_valid_comb;
  logic [20:0] hazard_addr_comb;
  logic        hazard_multiple_comb;
  logic        recent_write_valid_q;
  logic [20:0] recent_write_addr_q;
  logic [7:0]  recent_write_strb_q;

  // 写冲突选择优先级保持为 Complex、DMA copy、DMA L1、AXI 前端。
  always_comb begin
    logic [3:0] candidate_valid;
    candidate_valid = {
      hazard_candidates_i[3].valid,
      hazard_candidates_i[2].valid,
      hazard_candidates_i[1].valid,
      hazard_candidates_i[0].valid
    };
    hazard_valid_comb = |candidate_valid;
    hazard_multiple_comb = (candidate_valid[0] && candidate_valid[1]) ||
                           (candidate_valid[0] && candidate_valid[2]) ||
                           (candidate_valid[0] && candidate_valid[3]) ||
                           (candidate_valid[1] && candidate_valid[2]) ||
                           (candidate_valid[1] && candidate_valid[3]) ||
                           (candidate_valid[2] && candidate_valid[3]);
    hazard_addr_comb = 21'd0;
    if (candidate_valid[3])
      hazard_addr_comb = hazard_candidates_i[3].addr;
    else if (candidate_valid[2])
      hazard_addr_comb = hazard_candidates_i[2].addr;
    else if (candidate_valid[1])
      hazard_addr_comb = hazard_candidates_i[1].addr;
    else if (candidate_valid[0])
      hazard_addr_comb = hazard_candidates_i[0].addr;
  end

  // 最近一次已接受写依次采用 AXI 前端、DMA copy、DMA L1、Complex 双口优先级。
  always_ff @(posedge clk_i) begin
    if (!reset_n) begin
      recent_write_valid_q <= 1'b0;
      recent_write_addr_q  <= 21'd0;
      recent_write_strb_q  <= 8'd0;
    end else begin
      recent_write_valid_q <= 1'b0;
      if (accepted_writes_i[0].valid) begin
        recent_write_valid_q <= 1'b1;
        recent_write_addr_q  <= accepted_writes_i[0].addr;
        recent_write_strb_q  <= accepted_writes_i[0].strb;
      end else if (accepted_writes_i[1].valid) begin
        recent_write_valid_q <= 1'b1;
        recent_write_addr_q  <= accepted_writes_i[1].addr;
        recent_write_strb_q  <= accepted_writes_i[1].strb;
      end else if (accepted_writes_i[2].valid) begin
        recent_write_valid_q <= 1'b1;
        recent_write_addr_q  <= accepted_writes_i[2].addr;
        recent_write_strb_q  <= accepted_writes_i[2].strb;
      end else if (accepted_writes_i[3].valid) begin
        recent_write_valid_q <= 1'b1;
        recent_write_addr_q  <= accepted_writes_i[3].addr;
        recent_write_strb_q  <= accepted_writes_i[3].strb;
      end else if (accepted_writes_i[4].valid) begin
        recent_write_valid_q <= 1'b1;
        recent_write_addr_q  <= accepted_writes_i[4].addr;
        recent_write_strb_q  <= accepted_writes_i[4].strb;
      end
    end
  end

  assign hazard_valid_o       = hazard_valid_comb;
  assign hazard_addr_o        = hazard_addr_comb;
  assign hazard_multiple_o    = hazard_multiple_comb;
  assign recent_write_valid_o = recent_write_valid_q;
  assign recent_write_addr_o  = recent_write_addr_q;
  assign recent_write_strb_o  = recent_write_strb_q;
endmodule
