module npu_complex_l1_request_mux (
  input  logic                                              clk_i,
  input  logic                                              reset_n,
  input  logic                                              task_active_i,
  input  logic                                              stream_selected_i,
  input  logic                                              fp32_selected_i,
  input  logic                                              sum_selected_i,
  input  logic                                              sum_fp16_i,
  input  logic                                              mac_selected_i,
  input  logic                                              mixed_selected_i,
  input  logic                                              dynamic_selected_i,
  input  logic                                              dynamic_rms_i,
  input  logic                                              online_selected_i,
  input  npu_complex_l1_route_pkg::npu_complex_l1_request_t client_req_i [0:9],
  output logic [9:0]                                        client_req_ready_o,
  input  logic [9:0]                                        client_rsp_ready_i,
  output logic [9:0]                                        client_rsp_valid_o,
  input  logic                                              l1_req_ready_i,
  output logic                                              l1_req_valid_o,
  output logic                                              l1_req_write_o,
  output logic [20:0]                                       l1_req_addr_o,
  output logic [63:0]                                       l1_req_wdata_o,
  output logic [7:0]                                        l1_req_wstrb_o,
  input  logic                                              l1_rsp_valid_i,
  output logic                                              l1_rsp_ready_o
);
  import npu_complex_l1_route_pkg::*;

  // 客户编号：0 慢速控制器、1 流算子、2 FP32、3/4 FP32/FP16 SUM，
  // 5 MAC、6 混合 FMA、7/8 动态量化/RMS-A8、9 在线 Softmax。
  logic [9:0] owner;
  localparam int REQUEST_W = $bits(npu_complex_l1_route_pkg::npu_complex_l1_request_t)-1;
  logic [REQUEST_W-1:0] request_fifo_data;
  logic request_fifo_valid, request_fifo_ready;
  // valid 独立握手；载荷宽度由 package 推导，不能截断扩容后的地址或写标志。
  logic [REQUEST_W-1:0] request_fifo_payload;

  // 保持原有互斥任务仲裁优先级；选择与 FIFO 的登记边界均不增加周期。
  always_comb begin
    owner = '0;
    if (dynamic_selected_i)
      owner[dynamic_rms_i ? 8 : 7] = 1'b1;
    else if (online_selected_i)
      owner[9] = 1'b1;
    else if (mixed_selected_i)
      owner[6] = 1'b1;
    else if (mac_selected_i)
      owner[5] = 1'b1;
    else if (sum_selected_i)
      owner[sum_fp16_i ? 4 : 3] = 1'b1;
    else if (fp32_selected_i)
      owner[2] = 1'b1;
    else if (stream_selected_i)
      owner[1] = 1'b1;
    else
      owner[0] = 1'b1;

    client_req_ready_o = owner & {10{request_fifo_ready}};
    client_rsp_valid_o = owner & {10{l1_rsp_valid_i}};
    l1_rsp_ready_o = |(owner & client_rsp_ready_i);
  end

  always_comb begin
    request_fifo_valid = 1'b0;
    request_fifo_data = '0;
    for (int client = 0; client < 10; client++) begin
      if (owner[client]) begin
        request_fifo_valid = client_req_i[client].valid;
        request_fifo_data = {
          client_req_i[client].write,
          client_req_i[client].address,
          client_req_i[client].write_data,
          client_req_i[client].write_strobe
        };
      end
    end
  end

  // FIFO 保留外部请求的稳定性，并隔离算子发射逻辑与 L1 ready 路径。
  npu_sync_fifo #(.WIDTH(REQUEST_W), .DEPTH(2), .CUT_READY(1'b1)) u_request_fifo (
    .clk_i,
    .reset_n,
    .clear_i(!task_active_i),
    .s_valid_i(request_fifo_valid),
    .s_ready_o(request_fifo_ready),
    .s_data_i(request_fifo_data),
    .m_valid_o(l1_req_valid_o),
    .m_ready_i(l1_req_ready_i),
    .m_data_o(request_fifo_payload),
    .empty_after_o()
  );

  assign {l1_req_write_o, l1_req_addr_o, l1_req_wdata_o, l1_req_wstrb_o} =
    request_fifo_payload;
endmodule
