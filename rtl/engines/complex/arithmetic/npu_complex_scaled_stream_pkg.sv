// 互斥的动态A8/FP32重量化前端返回字段，共享同一L1和FMA/math客户端。
package npu_complex_scaled_stream_pkg;
  typedef struct packed {
    logic  task_ready_o;
    logic  done_valid_o;
    logic [7:0] done_status_o;
    logic [47:0] done_fault_addr_o;
    logic [63:0] done_progress_o;
    logic  write_intent_o;
    logic [20:0] write_intent_addr_o;
    logic  l1_req_valid_o;
    logic  l1_req_write_o;
    logic [20:0] l1_req_addr_o;
    logic [63:0] l1_req_wdata_o;
    logic [7:0] l1_req_wstrb_o;
    logic  l1_rsp_ready_o;
    logic  fma0_req_valid_o;
    logic [31:0] fma0_req_a_o;
    logic [31:0] fma0_req_b_o;
    logic [31:0] fma0_req_c_o;
    logic [22:0] fma0_req_tag_o;
    logic  fma0_rsp_ready_o;
    logic  fma1_req_valid_o;
    logic [31:0] fma1_req_a_o;
    logic [31:0] fma1_req_b_o;
    logic [31:0] fma1_req_c_o;
    logic [22:0] fma1_req_tag_o;
    logic  fma1_rsp_ready_o;
    logic  math_req_valid_o;
    logic [3:0] math_operation_o;
    logic [31:0] math_operand0_o;
    logic [31:0] math_operand1_o;
    logic  math_rsp_ready_o;
  } scaled_quant_outputs_t;
endpackage
