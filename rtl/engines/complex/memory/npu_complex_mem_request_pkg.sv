package npu_complex_mem_request_pkg;
  // Controller 当前拍用于形成一次 L1 事务的状态与操作数。
  typedef struct packed {
    // 请求阶段互斥；QLT1 预取阶段可接收响应并等待 outstanding 清除。
    logic qparam_req;
    logic lut_preload;
    logic lut_preload_outstanding;
    // 参数表首地址、SiLU LUT 基址及当前 32-bit LUT word 序号。
    logic [19:0] qparam_addr;
    logic [19:0] lut_table_addr;
    logic [5:0] lut_word;
    // 普通标量访存地址与元素类型，由 controller 的地址游标提供。
    logic vlen_req;
    logic [19:0] vlen_addr;
    logic mask_req;
    logic [19:0] mask_addr;
    // 源操作数请求携带各自 dtype，目标请求携带打包后的 lane 数据。
    logic src0_req;
    logic [19:0] src0_addr;
    logic [1:0] src0_dtype;
    logic src1_req;
    logic [19:0] src1_addr;
    logic [1:0] src1_dtype;
    logic src2_req;
    logic [19:0] src2_addr;
    logic [1:0] src2_dtype;
    // dst_addr[20] 表示 INT4 半字配对缓存状态；defer 时本拍不写 L1。
    logic write_req;
    logic [20:0] dst_addr;
    logic packed_int4_defer;
    logic packed_int4_dst;
    logic [1:0] dst_dtype;
    // 奇数 INT4 lane 暂存低半字节，偶数 lane 组成最终 byte 写回。
    logic col_lsb;
    logic [3:0] int4_low_result;
    logic [31:0] result;
    logic response_wait;
  } npu_complex_mem_request_inputs_t;

  // 对外 L1 请求与响应握手字段，供 controller/测试平台成组连接。
  typedef struct packed {
    // valid/write/kind/address/value 与响应 ready 完全组合地产生。
    logic valid;
    logic write;
    logic [2:0] kind;
    logic [19:0] addr;
    logic [1:0] dtype;
    logic signed [31:0] value;
    logic response_ready;
  } npu_complex_mem_request_t;
endpackage
