/* Complex 双 lane 共享 FMA 的请求与响应字段定义。 */
package npu_complex_fma_lane_pkg;
  // 每条请求携带双操作数/累加数、INT32 输入模式、FP16 小数位数及返回标签。
  typedef struct packed {
    logic         valid;
    logic [63:0]  a;
    logic [63:0]  b;
    logic [63:0]  c;
    logic         a_i32;
    logic [4:0]   fraction_bits;
    logic [22:0]  tag;
  } npu_complex_fma_lane_req_t;

  // valid 与结果、标签同拍出队；标签随流水原样返回到对应客户端。
  typedef struct packed {
    logic         valid;
    logic [63:0]  result;
    logic [22:0]  tag;
  } npu_complex_fma_lane_rsp_t;
endpackage
