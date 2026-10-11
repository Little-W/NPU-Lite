// Scalar Matrix 的 L1 请求字段选择；地址有效性由主控制器先行检查。
module npu_matrix_scalar_l1_issue (
  input  npu_matrix_scalar_pkg::npu_matrix_scalar_state_t state_i,
  input  logic          inline_requant_i,
  input  logic          a_addr_valid_i,
  input  logic          b_addr_valid_i,
  input  logic          c_addr_valid_i,
  input  logic          src2_addr_valid_i,
  input  logic          bias_addr_valid_i,
  input  logic          requant_addr_valid_i,
  input  logic          a_beat_cache_hit_i,
  input  logic          b_beat_cache_hit_i,
  // 地址检查已在主控制器完成；这里只保留 20-bit L1 byte address 的 beat index。
  input  logic [16:0]   a_addr_i,
  input  logic [16:0]   b_addr_i,
  input  logic [16:0]   c_addr_i,
  input  logic [16:0]   src2_addr_i,
  input  logic [16:0]   bias_addr_i,
  input  logic [16:0]   requant_addr_i,
  input  logic [63:0]   write_data_i,
  input  logic [7:0]    write_strobe_i,
  output logic          l1_req_valid_o,
  output logic          l1_req_write_o,
  output logic [19:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  output logic          l1_rsp_ready_o
);
  import npu_matrix_scalar_pkg::*;

  // 同一拍只发出一个已通过地址检查的访问；缓存命中在 REQ 阶段本地完成。
  always_comb begin
    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;

    case (state_i)
      ST_A_REQ: begin
        if (a_addr_valid_i && !a_beat_cache_hit_i) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {a_addr_i, 3'b000};
        end
      end
      ST_B_REQ: begin
        if (b_addr_valid_i && !b_beat_cache_hit_i) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {b_addr_i, 3'b000};
        end
      end
      ST_SRC2_REQ: begin
        if (src2_addr_valid_i) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {src2_addr_i, 3'b000};
        end
      end
      ST_BIAS_REQ: begin
        if (bias_addr_valid_i) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {bias_addr_i, 3'b000};
        end
      end
      ST_REQUANT_REQ: begin
        if (!inline_requant_i && requant_addr_valid_i) begin
          l1_req_valid_o = 1'b1;
          l1_req_addr_o = {requant_addr_i, 3'b000};
        end
      end
      ST_WRITE_REQ: begin
        if (c_addr_valid_i) begin
          l1_req_valid_o = 1'b1;
          l1_req_write_o = 1'b1;
          l1_req_addr_o = {c_addr_i, 3'b000};
          l1_req_wdata_o = write_data_i;
          l1_req_wstrb_o = write_strobe_i;
        end
      end
      ST_A_RSP, ST_B_RSP, ST_SRC2_RSP, ST_BIAS_RSP,
      ST_REQUANT_RSP, ST_WRITE_RSP: l1_rsp_ready_o = 1'b1;
      default: begin end
    endcase
  end
endmodule
