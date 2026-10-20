// 流式算子 L1 端口选择、请求 FIFO 与写冲突意图。保留原请求优先级、流水级和回压传播。
module npu_complex_l1_fabric (
  input logic clk_i,
  input logic reset_n,
  input npu_complex_engine_partition_pkg::complex_l1_fabric_req_t req_i,
  output npu_complex_engine_partition_pkg::complex_l1_fabric_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_engine_partition_pkg::*;
  logic [20:0] argmax_stream_l1_req_addr ;
  logic  argmax_stream_l1_req_ready ;
  logic  argmax_stream_l1_req_valid ;
  logic [63:0] argmax_stream_l1_req_wdata ;
  logic  argmax_stream_l1_req_write ;
  logic [7:0] argmax_stream_l1_req_wstrb ;
  logic  argmax_stream_l1_rsp_ready ;
  logic  argmax_stream_l1_rsp_valid ;
  logic [20:0] dynamic_l1_req_addr ;
  logic  dynamic_l1_req_ready ;
  logic  dynamic_l1_req_valid ;
  logic [63:0] dynamic_l1_req_wdata ;
  logic  dynamic_l1_req_write ;
  logic [7:0] dynamic_l1_req_wstrb ;
  logic [63:0] dynamic_l1_rsp_rdata ;
  logic  dynamic_l1_rsp_ready ;
  logic [2:0] dynamic_l1_rsp_status ;
  logic  dynamic_l1_rsp_valid ;
  logic  dynamic_rms_q ;
  logic  dynamic_selected_q ;
  logic [20:0] fp32_l1_req_addr ;
  logic  fp32_l1_req_ready ;
  logic  fp32_l1_req_valid ;
  logic [63:0] fp32_l1_req_wdata ;
  logic  fp32_l1_req_write ;
  logic [7:0] fp32_l1_req_wstrb ;
  logic [63:0] fp32_l1_rsp_rdata ;
  logic  fp32_l1_rsp_ready ;
  logic [2:0] fp32_l1_rsp_status ;
  logic  fp32_l1_rsp_valid ;
  logic  fp32_selected_q ;
  logic [20:0] hsum_l1_req_addr ;
  logic  hsum_l1_req_ready ;
  logic  hsum_l1_req_valid ;
  logic [63:0] hsum_l1_req_wdata ;
  logic  hsum_l1_req_write ;
  logic [7:0] hsum_l1_req_wstrb ;
  logic  hsum_l1_rsp_ready ;
  logic  hsum_l1_rsp_valid ;
  npu_complex_l1_route_pkg::npu_complex_l1_request_t  l1_client_req [0:9];
  logic [9:0] l1_client_req_ready ;
  logic [9:0] l1_client_rsp_ready ;
  logic [9:0] l1_client_rsp_valid ;
  logic [20:0] l1_req_addr_o ;
  logic  l1_req_ready_i ;
  logic  l1_req_valid_o ;
  logic [63:0] l1_req_wdata_o ;
  logic  l1_req_write_o ;
  logic [7:0] l1_req_wstrb_o ;
  logic [63:0] l1_rsp_rdata_i ;
  logic  l1_rsp_ready_o ;
  logic [2:0] l1_rsp_status_i ;
  logic  l1_rsp_valid_i ;
  logic [20:0] l1_write_req_addr_o ;
  logic  l1_write_req_ready_i ;
  logic  l1_write_req_valid_o ;
  logic [63:0] l1_write_req_wdata_o ;
  logic [7:0] l1_write_req_wstrb_o ;
  logic  l1_write_rsp_ready_o ;
  logic [2:0] l1_write_rsp_status_i ;
  logic  l1_write_rsp_valid_i ;
  logic [20:0] mac_l1_req_addr ;
  logic  mac_l1_req_ready ;
  logic  mac_l1_req_valid ;
  logic [63:0] mac_l1_req_wdata ;
  logic  mac_l1_req_write ;
  logic [7:0] mac_l1_req_wstrb ;
  logic [63:0] mac_l1_rsp_rdata ;
  logic  mac_l1_rsp_ready ;
  logic [2:0] mac_l1_rsp_status ;
  logic  mac_l1_rsp_valid ;
  logic  mac_selected_q ;
  logic [20:0] mixed_l1_req_addr ;
  logic  mixed_l1_req_ready ;
  logic  mixed_l1_req_valid ;
  logic [63:0] mixed_l1_req_wdata ;
  logic  mixed_l1_req_write ;
  logic [7:0] mixed_l1_req_wstrb ;
  logic [63:0] mixed_l1_rsp_rdata ;
  logic  mixed_l1_rsp_ready ;
  logic [2:0] mixed_l1_rsp_status ;
  logic  mixed_l1_rsp_valid ;
  logic [20:0] mixed_l1_write_req_addr ;
  logic  mixed_l1_write_req_ready ;
  logic  mixed_l1_write_req_valid ;
  logic [63:0] mixed_l1_write_req_wdata ;
  logic [7:0] mixed_l1_write_req_wstrb ;
  logic  mixed_l1_write_rsp_ready ;
  logic [2:0] mixed_l1_write_rsp_status ;
  logic  mixed_l1_write_rsp_valid ;
  logic  mixed_selected_q ;
  logic [20:0] online_l1_req_addr ;
  logic  online_l1_req_ready ;
  logic  online_l1_req_valid ;
  logic [63:0] online_l1_req_wdata ;
  logic  online_l1_req_write ;
  logic [7:0] online_l1_req_wstrb ;
  logic [63:0] online_l1_rsp_rdata ;
  logic  online_l1_rsp_ready ;
  logic [2:0] online_l1_rsp_status ;
  logic  online_l1_rsp_valid ;
  logic  online_selected_q ;
  logic [20:0] qact_stream_l1_req_addr ;
  logic  qact_stream_l1_req_ready ;
  logic  qact_stream_l1_req_valid ;
  logic [63:0] qact_stream_l1_req_wdata ;
  logic  qact_stream_l1_req_write ;
  logic [7:0] qact_stream_l1_req_wstrb ;
  logic  qact_stream_l1_rsp_ready ;
  logic  qact_stream_l1_rsp_valid ;
  logic [20:0] quant_stream_l1_req_addr ;
  logic  quant_stream_l1_req_ready ;
  logic  quant_stream_l1_req_valid ;
  logic [63:0] quant_stream_l1_req_wdata ;
  logic  quant_stream_l1_req_write ;
  logic [7:0] quant_stream_l1_req_wstrb ;
  logic  quant_stream_l1_rsp_ready ;
  logic  quant_stream_l1_rsp_valid ;
  logic [20:0] rms_l1_req_addr ;
  logic  rms_l1_req_ready ;
  logic  rms_l1_req_valid ;
  logic [63:0] rms_l1_req_wdata ;
  logic  rms_l1_req_write ;
  logic [7:0] rms_l1_req_wstrb ;
  logic  rms_l1_rsp_ready ;
  logic  rms_l1_rsp_valid ;
  logic [20:0] rope_stream_l1_req_addr ;
  logic  rope_stream_l1_req_ready ;
  logic  rope_stream_l1_req_valid ;
  logic [63:0] rope_stream_l1_req_wdata ;
  logic  rope_stream_l1_req_write ;
  logic [7:0] rope_stream_l1_req_wstrb ;
  logic  rope_stream_l1_rsp_ready ;
  logic  rope_stream_l1_rsp_valid ;
  logic [20:0] slow_l1_req_addr ;
  logic  slow_l1_req_ready ;
  logic  slow_l1_req_valid ;
  logic [63:0] slow_l1_req_wdata ;
  logic  slow_l1_req_write ;
  logic [7:0] slow_l1_req_wstrb ;
  logic [63:0] slow_l1_rsp_rdata ;
  logic  slow_l1_rsp_ready ;
  logic [2:0] slow_l1_rsp_status ;
  logic  slow_l1_rsp_valid ;
  logic  stream_argmax_q ;
  logic  stream_l1_req_ready ;
  npu_complex_l1_route_pkg::npu_complex_l1_request_t  stream_l1_request ;
  logic [63:0] stream_l1_rsp_rdata ;
  logic  stream_l1_rsp_ready ;
  logic [2:0] stream_l1_rsp_status ;
  logic  stream_l1_rsp_valid ;
  logic  stream_qact_q ;
  logic  stream_quant_q ;
  logic  stream_selected_q ;
  logic  sum_fp16_q ;
  logic [20:0] sum_l1_req_addr ;
  logic  sum_l1_req_ready ;
  logic  sum_l1_req_valid ;
  logic [63:0] sum_l1_req_wdata ;
  logic  sum_l1_req_write ;
  logic [7:0] sum_l1_req_wstrb ;
  logic [63:0] sum_l1_rsp_rdata ;
  logic  sum_l1_rsp_ready ;
  logic [2:0] sum_l1_rsp_status ;
  logic  sum_l1_rsp_valid ;
  logic  sum_selected_q ;
  logic  task_active_q ;
  logic [20:0] write_intent_addr_o ;
  logic  write_intent_o ;
  assign argmax_stream_l1_req_addr = req_i.argmax_stream_l1_req_addr;
  assign argmax_stream_l1_req_valid = req_i.argmax_stream_l1_req_valid;
  assign argmax_stream_l1_req_wdata = req_i.argmax_stream_l1_req_wdata;
  assign argmax_stream_l1_req_write = req_i.argmax_stream_l1_req_write;
  assign argmax_stream_l1_req_wstrb = req_i.argmax_stream_l1_req_wstrb;
  assign argmax_stream_l1_rsp_ready = req_i.argmax_stream_l1_rsp_ready;
  assign dynamic_l1_req_addr = req_i.dynamic_l1_req_addr;
  assign dynamic_l1_req_valid = req_i.dynamic_l1_req_valid;
  assign dynamic_l1_req_wdata = req_i.dynamic_l1_req_wdata;
  assign dynamic_l1_req_write = req_i.dynamic_l1_req_write;
  assign dynamic_l1_req_wstrb = req_i.dynamic_l1_req_wstrb;
  assign dynamic_l1_rsp_ready = req_i.dynamic_l1_rsp_ready;
  assign dynamic_rms_q = req_i.dynamic_rms_q;
  assign dynamic_selected_q = req_i.dynamic_selected_q;
  assign fp32_l1_req_addr = req_i.fp32_l1_req_addr;
  assign fp32_l1_req_valid = req_i.fp32_l1_req_valid;
  assign fp32_l1_req_wdata = req_i.fp32_l1_req_wdata;
  assign fp32_l1_req_write = req_i.fp32_l1_req_write;
  assign fp32_l1_req_wstrb = req_i.fp32_l1_req_wstrb;
  assign fp32_l1_rsp_ready = req_i.fp32_l1_rsp_ready;
  assign fp32_selected_q = req_i.fp32_selected_q;
  assign hsum_l1_req_addr = req_i.hsum_l1_req_addr;
  assign hsum_l1_req_valid = req_i.hsum_l1_req_valid;
  assign hsum_l1_req_wdata = req_i.hsum_l1_req_wdata;
  assign hsum_l1_req_write = req_i.hsum_l1_req_write;
  assign hsum_l1_req_wstrb = req_i.hsum_l1_req_wstrb;
  assign hsum_l1_rsp_ready = req_i.hsum_l1_rsp_ready;
  assign l1_req_ready_i = req_i.l1_req_ready_i;
  assign l1_rsp_rdata_i = req_i.l1_rsp_rdata_i;
  assign l1_rsp_status_i = req_i.l1_rsp_status_i;
  assign l1_rsp_valid_i = req_i.l1_rsp_valid_i;
  assign l1_write_req_ready_i = req_i.l1_write_req_ready_i;
  assign l1_write_rsp_status_i = req_i.l1_write_rsp_status_i;
  assign l1_write_rsp_valid_i = req_i.l1_write_rsp_valid_i;
  assign mac_l1_req_addr = req_i.mac_l1_req_addr;
  assign mac_l1_req_valid = req_i.mac_l1_req_valid;
  assign mac_l1_req_wdata = req_i.mac_l1_req_wdata;
  assign mac_l1_req_write = req_i.mac_l1_req_write;
  assign mac_l1_req_wstrb = req_i.mac_l1_req_wstrb;
  assign mac_l1_rsp_ready = req_i.mac_l1_rsp_ready;
  assign mac_selected_q = req_i.mac_selected_q;
  assign mixed_l1_req_addr = req_i.mixed_l1_req_addr;
  assign mixed_l1_req_valid = req_i.mixed_l1_req_valid;
  assign mixed_l1_req_wdata = req_i.mixed_l1_req_wdata;
  assign mixed_l1_req_write = req_i.mixed_l1_req_write;
  assign mixed_l1_req_wstrb = req_i.mixed_l1_req_wstrb;
  assign mixed_l1_rsp_ready = req_i.mixed_l1_rsp_ready;
  assign mixed_l1_write_req_addr = req_i.mixed_l1_write_req_addr;
  assign mixed_l1_write_req_valid = req_i.mixed_l1_write_req_valid;
  assign mixed_l1_write_req_wdata = req_i.mixed_l1_write_req_wdata;
  assign mixed_l1_write_req_wstrb = req_i.mixed_l1_write_req_wstrb;
  assign mixed_l1_write_rsp_ready = req_i.mixed_l1_write_rsp_ready;
  assign mixed_selected_q = req_i.mixed_selected_q;
  assign online_l1_req_addr = req_i.online_l1_req_addr;
  assign online_l1_req_valid = req_i.online_l1_req_valid;
  assign online_l1_req_wdata = req_i.online_l1_req_wdata;
  assign online_l1_req_write = req_i.online_l1_req_write;
  assign online_l1_req_wstrb = req_i.online_l1_req_wstrb;
  assign online_l1_rsp_ready = req_i.online_l1_rsp_ready;
  assign online_selected_q = req_i.online_selected_q;
  assign qact_stream_l1_req_addr = req_i.qact_stream_l1_req_addr;
  assign qact_stream_l1_req_valid = req_i.qact_stream_l1_req_valid;
  assign qact_stream_l1_req_wdata = req_i.qact_stream_l1_req_wdata;
  assign qact_stream_l1_req_write = req_i.qact_stream_l1_req_write;
  assign qact_stream_l1_req_wstrb = req_i.qact_stream_l1_req_wstrb;
  assign qact_stream_l1_rsp_ready = req_i.qact_stream_l1_rsp_ready;
  assign quant_stream_l1_req_addr = req_i.quant_stream_l1_req_addr;
  assign quant_stream_l1_req_valid = req_i.quant_stream_l1_req_valid;
  assign quant_stream_l1_req_wdata = req_i.quant_stream_l1_req_wdata;
  assign quant_stream_l1_req_write = req_i.quant_stream_l1_req_write;
  assign quant_stream_l1_req_wstrb = req_i.quant_stream_l1_req_wstrb;
  assign quant_stream_l1_rsp_ready = req_i.quant_stream_l1_rsp_ready;
  assign rms_l1_req_addr = req_i.rms_l1_req_addr;
  assign rms_l1_req_valid = req_i.rms_l1_req_valid;
  assign rms_l1_req_wdata = req_i.rms_l1_req_wdata;
  assign rms_l1_req_write = req_i.rms_l1_req_write;
  assign rms_l1_req_wstrb = req_i.rms_l1_req_wstrb;
  assign rms_l1_rsp_ready = req_i.rms_l1_rsp_ready;
  assign rope_stream_l1_req_addr = req_i.rope_stream_l1_req_addr;
  assign rope_stream_l1_req_valid = req_i.rope_stream_l1_req_valid;
  assign rope_stream_l1_req_wdata = req_i.rope_stream_l1_req_wdata;
  assign rope_stream_l1_req_write = req_i.rope_stream_l1_req_write;
  assign rope_stream_l1_req_wstrb = req_i.rope_stream_l1_req_wstrb;
  assign rope_stream_l1_rsp_ready = req_i.rope_stream_l1_rsp_ready;
  assign slow_l1_req_addr = req_i.slow_l1_req_addr;
  assign slow_l1_req_valid = req_i.slow_l1_req_valid;
  assign slow_l1_req_wdata = req_i.slow_l1_req_wdata;
  assign slow_l1_req_write = req_i.slow_l1_req_write;
  assign slow_l1_req_wstrb = req_i.slow_l1_req_wstrb;
  assign slow_l1_rsp_ready = req_i.slow_l1_rsp_ready;
  assign stream_argmax_q = req_i.stream_argmax_q;
  assign stream_qact_q = req_i.stream_qact_q;
  assign stream_quant_q = req_i.stream_quant_q;
  assign stream_selected_q = req_i.stream_selected_q;
  assign sum_fp16_q = req_i.sum_fp16_q;
  assign sum_l1_req_addr = req_i.sum_l1_req_addr;
  assign sum_l1_req_valid = req_i.sum_l1_req_valid;
  assign sum_l1_req_wdata = req_i.sum_l1_req_wdata;
  assign sum_l1_req_write = req_i.sum_l1_req_write;
  assign sum_l1_req_wstrb = req_i.sum_l1_req_wstrb;
  assign sum_l1_rsp_ready = req_i.sum_l1_rsp_ready;
  assign sum_selected_q = req_i.sum_selected_q;
  assign task_active_q = req_i.task_active_q;
  // A write becomes externally visible only after entering the registered L1
  // request boundary.  Advertise that retained FIFO head as the hazard intent;
  // a source-side request waiting to enter the FIFO cannot yet modify L1.
  assign l1_write_req_valid_o = mixed_selected_q && mixed_l1_write_req_valid;
  assign l1_write_req_addr_o = mixed_l1_write_req_addr;
  assign l1_write_req_wdata_o = mixed_l1_write_req_wdata;
  assign l1_write_req_wstrb_o = mixed_l1_write_req_wstrb;
  assign l1_write_rsp_ready_o = mixed_selected_q && mixed_l1_write_rsp_ready;
  assign write_intent_o = l1_write_req_valid_o ||
      (l1_req_valid_o && l1_req_write_o);
  assign write_intent_addr_o = l1_write_req_valid_o
      ? l1_write_req_addr_o : l1_req_addr_o;

  // RoPE、QACT、ARGMAX 和量化后处理共享一个 L1 流接口；包内仲裁保持原优先级和握手周期。
  logic [3:0] stream_client_req_ready;
  logic [3:0] stream_client_rsp_valid;
  npu_complex_stream_l1_router u_stream_l1_router (
    .stream_active_i(stream_selected_q),
    .selected_i({stream_argmax_q, stream_qact_q, stream_quant_q,
                 !(stream_argmax_q || stream_qact_q || stream_quant_q)}),
    .argmax_request_i({argmax_stream_l1_req_valid,
                       argmax_stream_l1_req_write,
                       argmax_stream_l1_req_addr,
                       argmax_stream_l1_req_wdata,
                       argmax_stream_l1_req_wstrb}),
    .qact_request_i({qact_stream_l1_req_valid, qact_stream_l1_req_write,
                     qact_stream_l1_req_addr, qact_stream_l1_req_wdata,
                     qact_stream_l1_req_wstrb}),
    .quant_request_i({quant_stream_l1_req_valid,
                      quant_stream_l1_req_write,
                      quant_stream_l1_req_addr,
                      quant_stream_l1_req_wdata,
                      quant_stream_l1_req_wstrb}),
    .rope_request_i({rope_stream_l1_req_valid, rope_stream_l1_req_write,
                     rope_stream_l1_req_addr, rope_stream_l1_req_wdata,
                     rope_stream_l1_req_wstrb}),
    .request_ready_i(stream_l1_req_ready),
    .response_valid_i(stream_l1_rsp_valid),
    .response_ready_i({argmax_stream_l1_rsp_ready,
                       qact_stream_l1_rsp_ready,
                       quant_stream_l1_rsp_ready,
                       rope_stream_l1_rsp_ready}),
    .request_o(stream_l1_request),
    .client_request_ready_o(stream_client_req_ready),
    .client_response_valid_o(stream_client_rsp_valid),
    .response_ready_o(stream_l1_rsp_ready)
  );
  assign {argmax_stream_l1_req_ready, qact_stream_l1_req_ready,
          quant_stream_l1_req_ready, rope_stream_l1_req_ready} =
      stream_client_req_ready;
  assign {argmax_stream_l1_rsp_valid, qact_stream_l1_rsp_valid,
          quant_stream_l1_rsp_valid, rope_stream_l1_rsp_valid} =
      stream_client_rsp_valid;

  // 将十类互斥 L1 请求按 package 记录打包，交由独立 fabric 统一仲裁和登记。
  always_comb begin
    l1_client_req[0] = '{valid:slow_l1_req_valid, write:slow_l1_req_write,
        address:slow_l1_req_addr, write_data:slow_l1_req_wdata,
        write_strobe:slow_l1_req_wstrb};
    l1_client_req[1] = stream_l1_request;
    l1_client_req[2] = '{valid:fp32_l1_req_valid, write:fp32_l1_req_write,
        address:fp32_l1_req_addr, write_data:fp32_l1_req_wdata,
        write_strobe:fp32_l1_req_wstrb};
    l1_client_req[3] = '{valid:sum_l1_req_valid, write:sum_l1_req_write,
        address:sum_l1_req_addr, write_data:sum_l1_req_wdata,
        write_strobe:sum_l1_req_wstrb};
    l1_client_req[4] = '{valid:hsum_l1_req_valid, write:hsum_l1_req_write,
        address:hsum_l1_req_addr, write_data:hsum_l1_req_wdata,
        write_strobe:hsum_l1_req_wstrb};
    l1_client_req[5] = '{valid:mac_l1_req_valid, write:mac_l1_req_write,
        address:mac_l1_req_addr, write_data:mac_l1_req_wdata,
        write_strobe:mac_l1_req_wstrb};
    l1_client_req[6] = '{valid:mixed_l1_req_valid, write:mixed_l1_req_write,
        address:mixed_l1_req_addr, write_data:mixed_l1_req_wdata,
        write_strobe:mixed_l1_req_wstrb};
    l1_client_req[7] = '{valid:dynamic_l1_req_valid,
        write:dynamic_l1_req_write, address:dynamic_l1_req_addr,
        write_data:dynamic_l1_req_wdata,
        write_strobe:dynamic_l1_req_wstrb};
    l1_client_req[8] = '{valid:rms_l1_req_valid, write:rms_l1_req_write,
        address:rms_l1_req_addr, write_data:rms_l1_req_wdata,
        write_strobe:rms_l1_req_wstrb};
    l1_client_req[9] = '{valid:online_l1_req_valid,
        write:online_l1_req_write, address:online_l1_req_addr,
        write_data:online_l1_req_wdata,
        write_strobe:online_l1_req_wstrb};
  end

  npu_complex_l1_request_mux u_l1_request_mux (
    .clk_i, .reset_n, .task_active_i(task_active_q),
    .stream_selected_i(stream_selected_q),
    .fp32_selected_i(fp32_selected_q), .sum_selected_i(sum_selected_q),
    .sum_fp16_i(sum_fp16_q), .mac_selected_i(mac_selected_q),
    .mixed_selected_i(mixed_selected_q),
    .dynamic_selected_i(dynamic_selected_q), .dynamic_rms_i(dynamic_rms_q),
    .online_selected_i(online_selected_q), .client_req_i(l1_client_req),
    .client_req_ready_o(l1_client_req_ready),
    .client_rsp_ready_i(l1_client_rsp_ready),
    .client_rsp_valid_o(l1_client_rsp_valid),
    .l1_req_ready_i(l1_req_ready_i), .l1_req_valid_o(l1_req_valid_o),
    .l1_req_write_o(l1_req_write_o), .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o), .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i), .l1_rsp_ready_o(l1_rsp_ready_o)
  );

  assign slow_l1_req_ready = l1_client_req_ready[0];
  assign stream_l1_req_ready = stream_selected_q && l1_client_req_ready[1];
  assign fp32_l1_req_ready = l1_client_req_ready[2];
  assign sum_l1_req_ready = l1_client_req_ready[3];
  assign hsum_l1_req_ready = l1_client_req_ready[4];
  assign mac_l1_req_ready = l1_client_req_ready[5];
  assign mixed_l1_req_ready = l1_client_req_ready[6];
  assign dynamic_l1_req_ready = l1_client_req_ready[7];
  assign rms_l1_req_ready = l1_client_req_ready[8];
  assign online_l1_req_ready = l1_client_req_ready[9];
  assign slow_l1_rsp_valid = l1_client_rsp_valid[0];
  assign stream_l1_rsp_valid = l1_client_rsp_valid[1];
  assign fp32_l1_rsp_valid = l1_client_rsp_valid[2];
  assign sum_l1_rsp_valid = l1_client_rsp_valid[3];
  assign hsum_l1_rsp_valid = l1_client_rsp_valid[4];
  assign mac_l1_rsp_valid = l1_client_rsp_valid[5];
  assign mixed_l1_rsp_valid = l1_client_rsp_valid[6];
  assign dynamic_l1_rsp_valid = l1_client_rsp_valid[7];
  assign rms_l1_rsp_valid = l1_client_rsp_valid[8];
  assign online_l1_rsp_valid = l1_client_rsp_valid[9];
  assign l1_client_rsp_ready = {online_l1_rsp_ready, rms_l1_rsp_ready,
      dynamic_l1_rsp_ready, mixed_l1_rsp_ready, mac_l1_rsp_ready,
      hsum_l1_rsp_ready, sum_l1_rsp_ready, fp32_l1_rsp_ready,
      stream_l1_rsp_ready, slow_l1_rsp_ready};
  assign slow_l1_rsp_rdata = l1_rsp_rdata_i;
  assign stream_l1_rsp_rdata = l1_rsp_rdata_i;
  assign fp32_l1_rsp_rdata = l1_rsp_rdata_i;
  assign sum_l1_rsp_rdata = l1_rsp_rdata_i;
  assign mac_l1_rsp_rdata = l1_rsp_rdata_i;
  assign mixed_l1_rsp_rdata = l1_rsp_rdata_i;
  assign dynamic_l1_rsp_rdata = l1_rsp_rdata_i;
  assign online_l1_rsp_rdata = l1_rsp_rdata_i;
  assign slow_l1_rsp_status = l1_rsp_status_i;
  assign stream_l1_rsp_status = l1_rsp_status_i;
  assign fp32_l1_rsp_status = l1_rsp_status_i;
  assign sum_l1_rsp_status = l1_rsp_status_i;
  assign mac_l1_rsp_status = l1_rsp_status_i;
  assign mixed_l1_rsp_status = l1_rsp_status_i;
  assign dynamic_l1_rsp_status = l1_rsp_status_i;
  assign online_l1_rsp_status = l1_rsp_status_i;
  assign mixed_l1_write_req_ready = mixed_selected_q &&
      l1_write_req_ready_i;
  assign mixed_l1_write_rsp_valid = mixed_selected_q &&
      l1_write_rsp_valid_i;
  assign mixed_l1_write_rsp_status = l1_write_rsp_status_i;

  assign rsp_o.argmax_stream_l1_req_ready = argmax_stream_l1_req_ready;
  assign rsp_o.argmax_stream_l1_rsp_valid = argmax_stream_l1_rsp_valid;
  assign rsp_o.dynamic_l1_req_ready = dynamic_l1_req_ready;
  assign rsp_o.dynamic_l1_rsp_rdata = dynamic_l1_rsp_rdata;
  assign rsp_o.dynamic_l1_rsp_status = dynamic_l1_rsp_status;
  assign rsp_o.dynamic_l1_rsp_valid = dynamic_l1_rsp_valid;
  assign rsp_o.fp32_l1_req_ready = fp32_l1_req_ready;
  assign rsp_o.fp32_l1_rsp_rdata = fp32_l1_rsp_rdata;
  assign rsp_o.fp32_l1_rsp_status = fp32_l1_rsp_status;
  assign rsp_o.fp32_l1_rsp_valid = fp32_l1_rsp_valid;
  assign rsp_o.hsum_l1_req_ready = hsum_l1_req_ready;
  assign rsp_o.hsum_l1_rsp_valid = hsum_l1_rsp_valid;
  assign rsp_o.l1_req_addr_o = l1_req_addr_o;
  assign rsp_o.l1_req_valid_o = l1_req_valid_o;
  assign rsp_o.l1_req_wdata_o = l1_req_wdata_o;
  assign rsp_o.l1_req_write_o = l1_req_write_o;
  assign rsp_o.l1_req_wstrb_o = l1_req_wstrb_o;
  assign rsp_o.l1_rsp_ready_o = l1_rsp_ready_o;
  assign rsp_o.l1_write_req_addr_o = l1_write_req_addr_o;
  assign rsp_o.l1_write_req_valid_o = l1_write_req_valid_o;
  assign rsp_o.l1_write_req_wdata_o = l1_write_req_wdata_o;
  assign rsp_o.l1_write_req_wstrb_o = l1_write_req_wstrb_o;
  assign rsp_o.l1_write_rsp_ready_o = l1_write_rsp_ready_o;
  assign rsp_o.mac_l1_req_ready = mac_l1_req_ready;
  assign rsp_o.mac_l1_rsp_rdata = mac_l1_rsp_rdata;
  assign rsp_o.mac_l1_rsp_status = mac_l1_rsp_status;
  assign rsp_o.mac_l1_rsp_valid = mac_l1_rsp_valid;
  assign rsp_o.mixed_l1_req_ready = mixed_l1_req_ready;
  assign rsp_o.mixed_l1_rsp_rdata = mixed_l1_rsp_rdata;
  assign rsp_o.mixed_l1_rsp_status = mixed_l1_rsp_status;
  assign rsp_o.mixed_l1_rsp_valid = mixed_l1_rsp_valid;
  assign rsp_o.mixed_l1_write_req_ready = mixed_l1_write_req_ready;
  assign rsp_o.mixed_l1_write_rsp_status = mixed_l1_write_rsp_status;
  assign rsp_o.mixed_l1_write_rsp_valid = mixed_l1_write_rsp_valid;
  assign rsp_o.online_l1_req_ready = online_l1_req_ready;
  assign rsp_o.online_l1_rsp_rdata = online_l1_rsp_rdata;
  assign rsp_o.online_l1_rsp_status = online_l1_rsp_status;
  assign rsp_o.online_l1_rsp_valid = online_l1_rsp_valid;
  assign rsp_o.qact_stream_l1_req_ready = qact_stream_l1_req_ready;
  assign rsp_o.qact_stream_l1_rsp_valid = qact_stream_l1_rsp_valid;
  assign rsp_o.quant_stream_l1_req_ready = quant_stream_l1_req_ready;
  assign rsp_o.quant_stream_l1_rsp_valid = quant_stream_l1_rsp_valid;
  assign rsp_o.rms_l1_req_ready = rms_l1_req_ready;
  assign rsp_o.rms_l1_rsp_valid = rms_l1_rsp_valid;
  assign rsp_o.rope_stream_l1_req_ready = rope_stream_l1_req_ready;
  assign rsp_o.rope_stream_l1_rsp_valid = rope_stream_l1_rsp_valid;
  assign rsp_o.slow_l1_req_ready = slow_l1_req_ready;
  assign rsp_o.slow_l1_rsp_rdata = slow_l1_rsp_rdata;
  assign rsp_o.slow_l1_rsp_status = slow_l1_rsp_status;
  assign rsp_o.slow_l1_rsp_valid = slow_l1_rsp_valid;
  assign rsp_o.stream_l1_rsp_rdata = stream_l1_rsp_rdata;
  assign rsp_o.stream_l1_rsp_status = stream_l1_rsp_status;
  assign rsp_o.sum_l1_req_ready = sum_l1_req_ready;
  assign rsp_o.sum_l1_rsp_rdata = sum_l1_rsp_rdata;
  assign rsp_o.sum_l1_rsp_status = sum_l1_rsp_status;
  assign rsp_o.sum_l1_rsp_valid = sum_l1_rsp_valid;
  assign rsp_o.write_intent_addr_o = write_intent_addr_o;
  assign rsp_o.write_intent_o = write_intent_o;
endmodule
