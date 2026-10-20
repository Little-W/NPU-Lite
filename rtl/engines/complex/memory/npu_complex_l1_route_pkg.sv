package npu_complex_l1_route_pkg;
  // Complex 子算子的 L1 请求作为整体信号传递，避免地址、写数据和字节使能错配。
  typedef struct packed {
    logic        valid;
    logic        write;
    logic [20:0] address;
    logic [63:0] write_data;
    logic [7:0]  write_strobe;
  } npu_complex_l1_request_t;
endpackage
