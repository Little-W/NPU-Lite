// Q31 两lane的载荷/标签合同；phase和元素索引随计算流水推进。
package npu_complex_quant_pair_pkg;
  typedef struct packed {
    logic signed [31:0] value,multiplier;
    logic signed [5:0] shift;
    logic [4:0] left_shift;
    logic signed [16:0] center1;
    logic [9:0] tag;
  } quant_pair_req_t;
  typedef struct packed {
    logic signed [31:0] value;
    logic [9:0] tag;
  } quant_pair_rsp_t;
endpackage
