// 流式算子 L1 端口选择、请求 FIFO 与写冲突意图。保留原请求优先级、流水级和回压传播。
module npu_complex_l1_fabric (
  input  wire clk_i,   // 时钟
  input  wire reset_n, // 低有效异步复位
  input  wire npu_complex_engine_partition_pkg::complex_l1_fabric_req_t req_i, // L1 互连请求聚合输入
  output wire npu_complex_engine_partition_pkg::complex_l1_fabric_rsp_t rsp_o  // L1 互连响应聚合输出
);
  import npu_engine_pkg::*;
  import npu_complex_engine_partition_pkg::*;
  logic [3:0] active_client_id_q ;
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
  logic [20:0] hsum_l1_req_addr ;
  logic  hsum_l1_req_ready ;
  logic  hsum_l1_req_valid ;
  logic [63:0] hsum_l1_req_wdata ;
  logic  hsum_l1_req_write ;
  logic [7:0] hsum_l1_req_wstrb ;
  logic  hsum_l1_rsp_ready ;
  logic  hsum_l1_rsp_valid ;
  npu_complex_l1_route_pkg::npu_complex_l1_request_t  l1_client_req [0:11];
  logic [11:0] l1_client_req_ready ;
  logic [11:0] l1_client_rsp_ready ;
  logic [11:0] l1_client_rsp_valid ;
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
  logic [63:0] stream_l1_rsp_rdata ;
  logic [2:0] stream_l1_rsp_status ;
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
  logic  task_active_q ;
  logic [20:0] write_intent_addr_o ;
  logic  write_intent_o ;
  assign active_client_id_q = req_i.active_client_id_q;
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
  assign sum_l1_req_addr = req_i.sum_l1_req_addr;
  assign sum_l1_req_valid = req_i.sum_l1_req_valid;
  assign sum_l1_req_wdata = req_i.sum_l1_req_wdata;
  assign sum_l1_req_write = req_i.sum_l1_req_write;
  assign sum_l1_req_wstrb = req_i.sum_l1_req_wstrb;
  assign sum_l1_rsp_ready = req_i.sum_l1_rsp_ready;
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

  // 统一将 12 路活跃 L1 客户端打包送入单级 4:1->3:1 平衡多路选择树与请求 FIFO，
  // 移除原两级流式/主干级联仲裁与空闲 FP32 客户端。
  always_comb begin
    l1_client_req[0]  = '{valid:slow_l1_req_valid,          write:slow_l1_req_write,
        address:slow_l1_req_addr,          write_data:slow_l1_req_wdata,
        write_strobe:slow_l1_req_wstrb};
    l1_client_req[1]  = '{valid:rope_stream_l1_req_valid,   write:rope_stream_l1_req_write,
        address:rope_stream_l1_req_addr,   write_data:rope_stream_l1_req_wdata,
        write_strobe:rope_stream_l1_req_wstrb};
    l1_client_req[2]  = '{valid:quant_stream_l1_req_valid,  write:quant_stream_l1_req_write,
        address:quant_stream_l1_req_addr,  write_data:quant_stream_l1_req_wdata,
        write_strobe:quant_stream_l1_req_wstrb};
    l1_client_req[3]  = '{valid:qact_stream_l1_req_valid,   write:qact_stream_l1_req_write,
        address:qact_stream_l1_req_addr,   write_data:qact_stream_l1_req_wdata,
        write_strobe:qact_stream_l1_req_wstrb};
    l1_client_req[4]  = '{valid:argmax_stream_l1_req_valid, write:argmax_stream_l1_req_write,
        address:argmax_stream_l1_req_addr, write_data:argmax_stream_l1_req_wdata,
        write_strobe:argmax_stream_l1_req_wstrb};
    l1_client_req[5]  = '{valid:sum_l1_req_valid,           write:sum_l1_req_write,
        address:sum_l1_req_addr,           write_data:sum_l1_req_wdata,
        write_strobe:sum_l1_req_wstrb};
    l1_client_req[6]  = '{valid:hsum_l1_req_valid,          write:hsum_l1_req_write,
        address:hsum_l1_req_addr,          write_data:hsum_l1_req_wdata,
        write_strobe:hsum_l1_req_wstrb};
    l1_client_req[7]  = '{valid:mac_l1_req_valid,           write:mac_l1_req_write,
        address:mac_l1_req_addr,           write_data:mac_l1_req_wdata,
        write_strobe:mac_l1_req_wstrb};
    l1_client_req[8]  = '{valid:mixed_l1_req_valid,         write:mixed_l1_req_write,
        address:mixed_l1_req_addr,         write_data:mixed_l1_req_wdata,
        write_strobe:mixed_l1_req_wstrb};
    l1_client_req[9]  = '{valid:dynamic_l1_req_valid,       write:dynamic_l1_req_write,
        address:dynamic_l1_req_addr,       write_data:dynamic_l1_req_wdata,
        write_strobe:dynamic_l1_req_wstrb};
    l1_client_req[10] = '{valid:rms_l1_req_valid,           write:rms_l1_req_write,
        address:rms_l1_req_addr,           write_data:rms_l1_req_wdata,
        write_strobe:rms_l1_req_wstrb};
    l1_client_req[11] = '{valid:online_l1_req_valid,        write:online_l1_req_write,
        address:online_l1_req_addr,        write_data:online_l1_req_wdata,
        write_strobe:online_l1_req_wstrb};
  end

  npu_complex_l1_request_mux u_l1_request_mux (
    .clk_i(clk_i), .reset_n(reset_n), .task_active_i(task_active_q),
    .active_client_id_i(active_client_id_q),
    .client_req_i(l1_client_req),
    .client_req_ready_o(l1_client_req_ready),
    .client_rsp_ready_i(l1_client_rsp_ready),
    .client_rsp_valid_o(l1_client_rsp_valid),
    .l1_req_ready_i(l1_req_ready_i), .l1_req_valid_o(l1_req_valid_o),
    .l1_req_write_o(l1_req_write_o), .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o), .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i), .l1_rsp_ready_o(l1_rsp_ready_o)
  );

  assign slow_l1_req_ready          = l1_client_req_ready[0];
  assign rope_stream_l1_req_ready   = l1_client_req_ready[1];
  assign quant_stream_l1_req_ready  = l1_client_req_ready[2];
  assign qact_stream_l1_req_ready   = l1_client_req_ready[3];
  assign argmax_stream_l1_req_ready = l1_client_req_ready[4];
  assign sum_l1_req_ready           = l1_client_req_ready[5];
  assign hsum_l1_req_ready          = l1_client_req_ready[6];
  assign mac_l1_req_ready           = l1_client_req_ready[7];
  assign mixed_l1_req_ready         = l1_client_req_ready[8];
  assign dynamic_l1_req_ready       = l1_client_req_ready[9];
  assign rms_l1_req_ready           = l1_client_req_ready[10];
  assign online_l1_req_ready        = l1_client_req_ready[11];

  assign slow_l1_rsp_valid          = l1_client_rsp_valid[0];
  assign rope_stream_l1_rsp_valid   = l1_client_rsp_valid[1];
  assign quant_stream_l1_rsp_valid  = l1_client_rsp_valid[2];
  assign qact_stream_l1_rsp_valid   = l1_client_rsp_valid[3];
  assign argmax_stream_l1_rsp_valid = l1_client_rsp_valid[4];
  assign sum_l1_rsp_valid           = l1_client_rsp_valid[5];
  assign hsum_l1_rsp_valid          = l1_client_rsp_valid[6];
  assign mac_l1_rsp_valid           = l1_client_rsp_valid[7];
  assign mixed_l1_rsp_valid         = l1_client_rsp_valid[8];
  assign dynamic_l1_rsp_valid       = l1_client_rsp_valid[9];
  assign rms_l1_rsp_valid           = l1_client_rsp_valid[10];
  assign online_l1_rsp_valid        = l1_client_rsp_valid[11];

  assign l1_client_rsp_ready = {
      online_l1_rsp_ready, rms_l1_rsp_ready, dynamic_l1_rsp_ready,
      mixed_l1_rsp_ready, mac_l1_rsp_ready, hsum_l1_rsp_ready,
      sum_l1_rsp_ready, argmax_stream_l1_rsp_ready, qact_stream_l1_rsp_ready,
      quant_stream_l1_rsp_ready, rope_stream_l1_rsp_ready, slow_l1_rsp_ready};
  assign slow_l1_rsp_rdata = l1_rsp_rdata_i;
  assign stream_l1_rsp_rdata = l1_rsp_rdata_i;
  assign sum_l1_rsp_rdata = l1_rsp_rdata_i;
  assign mac_l1_rsp_rdata = l1_rsp_rdata_i;
  assign mixed_l1_rsp_rdata = l1_rsp_rdata_i;
  assign dynamic_l1_rsp_rdata = l1_rsp_rdata_i;
  assign online_l1_rsp_rdata = l1_rsp_rdata_i;
  assign slow_l1_rsp_status = l1_rsp_status_i;
  assign stream_l1_rsp_status = l1_rsp_status_i;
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
