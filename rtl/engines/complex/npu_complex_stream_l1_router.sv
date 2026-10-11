module npu_complex_stream_l1_router (
  input  logic                                      stream_active_i,
  // 优先级从高到低为 ARGMAX、QACT、QUANT、RoPE。
  input  logic [3:0]                                selected_i,
  input  npu_complex_l1_route_pkg::npu_complex_l1_request_t argmax_request_i,
  input  npu_complex_l1_route_pkg::npu_complex_l1_request_t qact_request_i,
  input  npu_complex_l1_route_pkg::npu_complex_l1_request_t quant_request_i,
  input  npu_complex_l1_route_pkg::npu_complex_l1_request_t rope_request_i,
  input  logic                                      request_ready_i,
  input  logic                                      response_valid_i,
  input  logic [3:0]                                response_ready_i,
  output npu_complex_l1_route_pkg::npu_complex_l1_request_t request_o,
  output logic [3:0]                                client_request_ready_o,
  output logic [3:0]                                client_response_valid_o,
  output logic                                      response_ready_o
);
  logic [3:0] selected_onehot;

  // 同一任务只会选中一个流式算子；按固定优先级形成请求，不增加 FIFO 或时钟级。
  always_comb begin
    if (selected_i[3])
      selected_onehot = 4'b1000;
    else if (selected_i[2])
      selected_onehot = 4'b0100;
    else if (selected_i[1])
      selected_onehot = 4'b0010;
    else
      selected_onehot = 4'b0001;

    if (selected_i[3])
      request_o = argmax_request_i;
    else if (selected_i[2])
      request_o = qact_request_i;
    else if (selected_i[1])
      request_o = quant_request_i;
    else
      request_o = rope_request_i;

    client_request_ready_o = selected_onehot & {4{request_ready_i}};
    client_response_valid_o = selected_onehot &
        {4{stream_active_i && response_valid_i}};

    if (selected_i[3])
      response_ready_o = response_ready_i[3];
    else if (selected_i[2])
      response_ready_o = response_ready_i[2];
    else if (selected_i[1])
      response_ready_o = response_ready_i[1];
    else
      response_ready_o = response_ready_i[0];
  end
endmodule
