// Complex 引擎统一 L1 请求多路选择与响应路由模块：
// 直接复用任务路由器锁存的 4-bit 活跃客户端编号（active_client_id_i），
// 消除冗余优先级编码链，采用单级 12 路平衡 4:1->3:1 6-LUT 多路选择树与请求 FIFO。
module npu_complex_l1_request_mux (
  input  wire                                                clk_i,               // 时钟
  input  wire                                                reset_n,             // 低有效异步复位
  input  wire                                                task_active_i,       // 当前任务活跃标志
  input  wire [3:0]                                          active_client_id_i,  // 当前活跃客户端编号（0..11）
  input  wire npu_complex_l1_route_pkg::npu_complex_l1_request_t client_req_i [0:11], // 12 路客户端 L1 请求
  output wire [11:0]                                         client_req_ready_o,  // 12 路客户端请求就绪
  input  wire [11:0]                                         client_rsp_ready_i,  // 12 路客户端响应就绪
  output wire [11:0]                                         client_rsp_valid_o,  // 12 路客户端响应有效
  input  wire                                                l1_req_ready_i,      // 下游 L1 请求就绪
  output wire                                                l1_req_valid_o,      // 下游 L1 请求有效
  output wire                                                l1_req_write_o,      // 下游 L1 写标志
  output wire [20:0]                                         l1_req_addr_o,       // 下游 L1 地址
  output wire [63:0]                                         l1_req_wdata_o,      // 下游 L1 写数据
  output wire [7:0]                                          l1_req_wstrb_o,      // 下游 L1 写字节掩码
  input  wire                                                l1_rsp_valid_i,      // 下游 L1 响应有效
  output wire                                                l1_rsp_ready_o       // 下游 L1 响应就绪
);
  import npu_complex_l1_route_pkg::*;

  // 12 路活跃 L1 客户端编号（与 npu_complex_task_router 的 TC_* 编码严格一致）：
  // 0 慢速控制器、1 RoPE、2 QUANT、3 QACT、4 ARGMAX、5 FP32 SUM、
  // 6 FP16 SUM、7 MAC、8 混合 FMA、9 动态量化、10 RMS-A8、11 在线 Softmax。
  localparam int REQ_TOTAL_W = $bits(npu_complex_l1_route_pkg::npu_complex_l1_request_t);
  localparam int REQUEST_W   = REQ_TOTAL_W - 1;

  logic [11:0] owner_onehot;
  wire         request_fifo_ready;
  wire [REQUEST_W-1:0] request_fifo_payload;

  always_comb begin
    owner_onehot = 12'd0;
    if (active_client_id_i < 4'd12)
      owner_onehot[active_client_id_i] = 1'b1;
    else
      owner_onehot[0] = 1'b1;
  end

  assign client_req_ready_o = owner_onehot & {12{request_fifo_ready}};
  assign client_rsp_valid_o = owner_onehot & {12{l1_rsp_valid_i}};

  // 将 12 路结构体请求显式打包为等宽向量，送入 4:1 -> 3:1 平衡 6-LUT 选择树（仅 2 级 LUT）。
  wire [REQ_TOTAL_W-1:0] req_vec [0:11];
  assign req_vec[0]  = {client_req_i[0].valid,  client_req_i[0].write,  client_req_i[0].address,  client_req_i[0].write_data,  client_req_i[0].write_strobe};
  assign req_vec[1]  = {client_req_i[1].valid,  client_req_i[1].write,  client_req_i[1].address,  client_req_i[1].write_data,  client_req_i[1].write_strobe};
  assign req_vec[2]  = {client_req_i[2].valid,  client_req_i[2].write,  client_req_i[2].address,  client_req_i[2].write_data,  client_req_i[2].write_strobe};
  assign req_vec[3]  = {client_req_i[3].valid,  client_req_i[3].write,  client_req_i[3].address,  client_req_i[3].write_data,  client_req_i[3].write_strobe};
  assign req_vec[4]  = {client_req_i[4].valid,  client_req_i[4].write,  client_req_i[4].address,  client_req_i[4].write_data,  client_req_i[4].write_strobe};
  assign req_vec[5]  = {client_req_i[5].valid,  client_req_i[5].write,  client_req_i[5].address,  client_req_i[5].write_data,  client_req_i[5].write_strobe};
  assign req_vec[6]  = {client_req_i[6].valid,  client_req_i[6].write,  client_req_i[6].address,  client_req_i[6].write_data,  client_req_i[6].write_strobe};
  assign req_vec[7]  = {client_req_i[7].valid,  client_req_i[7].write,  client_req_i[7].address,  client_req_i[7].write_data,  client_req_i[7].write_strobe};
  assign req_vec[8]  = {client_req_i[8].valid,  client_req_i[8].write,  client_req_i[8].address,  client_req_i[8].write_data,  client_req_i[8].write_strobe};
  assign req_vec[9]  = {client_req_i[9].valid,  client_req_i[9].write,  client_req_i[9].address,  client_req_i[9].write_data,  client_req_i[9].write_strobe};
  assign req_vec[10] = {client_req_i[10].valid, client_req_i[10].write, client_req_i[10].address, client_req_i[10].write_data, client_req_i[10].write_strobe};
  assign req_vec[11] = {client_req_i[11].valid, client_req_i[11].write, client_req_i[11].address, client_req_i[11].write_data, client_req_i[11].write_strobe};

  wire [REQ_TOTAL_W-1:0] req_mux_l1 [0:2];
  wire [2:0]             rsp_ready_l1;
  for (genvar g = 0; g < 3; g++) begin : g_l1_mux_l1
    assign req_mux_l1[g] = active_client_id_i[1]
        ? (active_client_id_i[0] ? req_vec[4*g+3] : req_vec[4*g+2])
        : (active_client_id_i[0] ? req_vec[4*g+1] : req_vec[4*g+0]);
    assign rsp_ready_l1[g] = active_client_id_i[1]
        ? (active_client_id_i[0] ? client_rsp_ready_i[4*g+3] : client_rsp_ready_i[4*g+2])
        : (active_client_id_i[0] ? client_rsp_ready_i[4*g+1] : client_rsp_ready_i[4*g+0]);
  end

  wire [REQ_TOTAL_W-1:0] req_mux_sel = active_client_id_i[3]
      ? req_mux_l1[2]
      : (active_client_id_i[2] ? req_mux_l1[1] : req_mux_l1[0]);
  assign l1_rsp_ready_o = active_client_id_i[3]
      ? rsp_ready_l1[2]
      : (active_client_id_i[2] ? rsp_ready_l1[1] : rsp_ready_l1[0]);

  wire                 request_fifo_valid = req_mux_sel[REQ_TOTAL_W-1];
  wire [REQUEST_W-1:0] request_fifo_data  = req_mux_sel[REQUEST_W-1:0];

  // FIFO 保留外部请求的稳定性，并隔离算子发射逻辑与 L1 ready 路径。
  wire unused_fifo_empty;
  npu_sync_fifo #(.WIDTH(REQUEST_W), .DEPTH(2), .CUT_READY(1'b1)) u_request_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(!task_active_i),
    .s_valid_i(request_fifo_valid),
    .s_ready_o(request_fifo_ready),
    .s_data_i(request_fifo_data),
    .m_valid_o(l1_req_valid_o),
    .m_ready_i(l1_req_ready_i),
    .m_data_o(request_fifo_payload),
    .empty_after_o(unused_fifo_empty)
  );

  assign {l1_req_write_o, l1_req_addr_o, l1_req_wdata_o, l1_req_wstrb_o} =
      request_fifo_payload;
endmodule
