// Scalar Matrix 的 L1 请求字段选择；地址有效性由主控制器先行检查。
module npu_matrix_scalar_l1_issue (
  input  wire npu_matrix_scalar_pkg::npu_matrix_scalar_state_t state_i, // 当前状态
  input  wire        inline_requant_i,     // 内联量化标志
  input  wire        a_addr_valid_i,       // A 地址有效
  input  wire        b_addr_valid_i,       // B 地址有效
  input  wire        c_addr_valid_i,       // C 地址有效
  input  wire        src2_addr_valid_i,    // SRC2 地址有效
  input  wire        bias_addr_valid_i,    // 偏置地址有效
  input  wire        requant_addr_valid_i, // 量化参数地址有效
  input  wire        a_beat_cache_hit_i,   // A 行缓存命中
  input  wire        b_beat_cache_hit_i,   // B 行缓存命中
  // 地址检查已在主控制器完成；这里保留 21-bit L1 字节地址的 8B 拍索引。
  input  wire [17:0] a_addr_i,             // A 拍地址
  input  wire [17:0] b_addr_i,             // B 拍地址
  input  wire [17:0] c_addr_i,             // C 拍地址
  input  wire [17:0] src2_addr_i,          // SRC2 拍地址
  input  wire [17:0] bias_addr_i,          // 偏置拍地址
  input  wire [17:0] requant_addr_i,       // 量化参数拍地址
  input  wire [63:0] write_data_i,         // 写回数据
  input  wire [7:0]  write_strobe_i,       // 写字节使能
  output wire        l1_req_valid_o,       // L1 请求有效
  output wire        l1_req_write_o,       // L1 写标志
  output wire [20:0] l1_req_addr_o,        // L1 21-bit 字节地址
  output wire [63:0] l1_req_wdata_o,       // L1 写数据
  output wire [7:0]  l1_req_wstrb_o,       // L1 写掩码
  output wire        l1_rsp_ready_o        // L1 响应就绪
);
  import npu_matrix_scalar_pkg::*;

  logic        req_valid_comb;
  logic        req_write_comb;
  logic [20:0] req_addr_comb;
  logic [63:0] req_wdata_comb;
  logic [7:0]  req_wstrb_comb;
  logic        rsp_ready_comb;

  assign l1_req_valid_o = req_valid_comb;
  assign l1_req_write_o = req_write_comb;
  assign l1_req_addr_o  = req_addr_comb;
  assign l1_req_wdata_o = req_wdata_comb;
  assign l1_req_wstrb_o = req_wstrb_comb;
  assign l1_rsp_ready_o = rsp_ready_comb;

  // 同一拍只发出一个已通过地址检查的访问；缓存命中在 REQ 阶段本地完成。
  always_comb begin
    req_valid_comb = 1'b0;
    req_write_comb = 1'b0;
    req_addr_comb  = 21'd0;
    req_wdata_comb = 64'd0;
    req_wstrb_comb = 8'd0;
    rsp_ready_comb = 1'b0;

    case (state_i)
      ST_A_REQ: begin
        if (a_addr_valid_i && !a_beat_cache_hit_i) begin
          req_valid_comb = 1'b1;
          req_addr_comb  = {a_addr_i, 3'b000};
        end
      end
      ST_B_REQ: begin
        if (b_addr_valid_i && !b_beat_cache_hit_i) begin
          req_valid_comb = 1'b1;
          req_addr_comb  = {b_addr_i, 3'b000};
        end
      end
      ST_SRC2_REQ: begin
        if (src2_addr_valid_i) begin
          req_valid_comb = 1'b1;
          req_addr_comb  = {src2_addr_i, 3'b000};
        end
      end
      ST_BIAS_REQ: begin
        if (bias_addr_valid_i) begin
          req_valid_comb = 1'b1;
          req_addr_comb  = {bias_addr_i, 3'b000};
        end
      end
      ST_REQUANT_REQ: begin
        if (!inline_requant_i && requant_addr_valid_i) begin
          req_valid_comb = 1'b1;
          req_addr_comb  = {requant_addr_i, 3'b000};
        end
      end
      ST_WRITE_REQ: begin
        if (c_addr_valid_i) begin
          req_valid_comb = 1'b1;
          req_write_comb = 1'b1;
          req_addr_comb  = {c_addr_i, 3'b000};
          req_wdata_comb = write_data_i;
          req_wstrb_comb = write_strobe_i;
        end
      end
      ST_A_RSP, ST_B_RSP, ST_SRC2_RSP, ST_BIAS_RSP,
      ST_REQUANT_RSP, ST_WRITE_RSP: rsp_ready_comb = 1'b1;
      default: begin end
    endcase
  end
endmodule
