// 汇总各 L1 写端口的地址冲突，并记录最近一次已接受写事务供旁路判断。
module npu_matrix_write_hazard (
  input  logic clk_i,
  input  logic reset_n,
  input  npu_write_event_pkg::npu_write_event_t [3:0] hazard_candidates_i,
  input  npu_write_event_pkg::npu_write_event_t [4:0] accepted_writes_i,
  output logic hazard_valid_o,
  output logic [20:0] hazard_addr_o,
  output logic hazard_multiple_o,
  output logic recent_write_valid_o,
  output logic [20:0] recent_write_addr_o,
  output logic [7:0] recent_write_strb_o
);
  import npu_write_event_pkg::*;

  // 写冲突选择优先级保持为 Complex、DMA copy、DMA L1、AXI 前端。
  always_comb begin
    logic [3:0] candidate_valid;
    candidate_valid = {
      hazard_candidates_i[3].valid,
      hazard_candidates_i[2].valid,
      hazard_candidates_i[1].valid,
      hazard_candidates_i[0].valid
    };
    hazard_valid_o = |candidate_valid;
    hazard_multiple_o = (candidate_valid[0] && candidate_valid[1]) ||
                        (candidate_valid[0] && candidate_valid[2]) ||
                        (candidate_valid[0] && candidate_valid[3]) ||
                        (candidate_valid[1] && candidate_valid[2]) ||
                        (candidate_valid[1] && candidate_valid[3]) ||
                        (candidate_valid[2] && candidate_valid[3]);
    hazard_addr_o = 20'd0;
    if (candidate_valid[3])
      hazard_addr_o = hazard_candidates_i[3].addr;
    else if (candidate_valid[2])
      hazard_addr_o = hazard_candidates_i[2].addr;
    else if (candidate_valid[1])
      hazard_addr_o = hazard_candidates_i[1].addr;
    else if (candidate_valid[0])
      hazard_addr_o = hazard_candidates_i[0].addr;
  end

  // 最近一次已接受写依次采用 AXI 前端、DMA copy、DMA L1、Complex 双口优先级。
  always_ff @(posedge clk_i) begin
    if (!reset_n) begin
      recent_write_valid_o <= 1'b0;
      recent_write_addr_o <= 20'd0;
      recent_write_strb_o <= 8'd0;
    end else begin
      recent_write_valid_o <= 1'b0;
      if (accepted_writes_i[0].valid) begin
        recent_write_valid_o <= 1'b1;
        recent_write_addr_o <= accepted_writes_i[0].addr;
        recent_write_strb_o <= accepted_writes_i[0].strb;
      end else if (accepted_writes_i[1].valid) begin
        recent_write_valid_o <= 1'b1;
        recent_write_addr_o <= accepted_writes_i[1].addr;
        recent_write_strb_o <= accepted_writes_i[1].strb;
      end else if (accepted_writes_i[2].valid) begin
        recent_write_valid_o <= 1'b1;
        recent_write_addr_o <= accepted_writes_i[2].addr;
        recent_write_strb_o <= accepted_writes_i[2].strb;
      end else if (accepted_writes_i[3].valid) begin
        recent_write_valid_o <= 1'b1;
        recent_write_addr_o <= accepted_writes_i[3].addr;
        recent_write_strb_o <= accepted_writes_i[3].strb;
      end else if (accepted_writes_i[4].valid) begin
        recent_write_valid_o <= 1'b1;
        recent_write_addr_o <= accepted_writes_i[4].addr;
        recent_write_strb_o <= accepted_writes_i[4].strb;
      end
    end
  end
endmodule
