package npu_complex_validation_pkg;
  import npu_complex_desc_decode_pkg::*;

  typedef enum logic [2:0] {
    CV_CHECK = 3'd0,
    CV_FUNCTION = 3'd1,
    CV_MISC = 3'd2,
    CV_ADDR = 3'd3,
    CV_MODE = 3'd4
  } npu_complex_validation_stage_t;

  // descriptor 检查器的输入快照；只传 ABI 字段视图和 raw-NORM 标志。
  typedef struct packed {
    npu_complex_validation_stage_t stage;
    logic [7:0] opcode;
    logic raw_fp32_norm_flag;
    logic [19:0] compact_a_row_bytes;
    npu_complex_desc_fields_t desc;
  } npu_complex_validation_req_t;

  // 错误优先级由检查 stage 保持；失败时返回软件可见状态和 fault 地址。
  typedef struct packed {
    logic fail;
    logic [7:0] status;
    logic [47:0] fault_addr;
  } npu_complex_validation_rsp_t;
endpackage
