package npu_complex_qparam_validation_pkg;
  typedef enum logic [2:0] {
    QPV_NONE = 3'd0,
    QPV_MUL = 3'd1,
    QPV_REQUANT = 3'd2,
    QPV_FP32_REQUANT = 3'd3,
    QPV_SOFTMAX = 3'd4,
    QPV_ACT = 3'd5,
    QPV_ADD = 3'd6,
    QPV_NORM = 3'd7
  } npu_complex_qparam_stage_t;

  typedef logic signed [31:0] npu_complex_qparam_array_t [0:15];

  // QPARAM 校验只依赖格式类别、元素类型和 NORM 函数配置。
  typedef struct packed {
    npu_complex_qparam_stage_t stage; // 当前待校验的量化参数格式/算子阶段。
    logic [1:0] src_dtype;            // 输入元素类型，决定零点和范围约束。
    logic [1:0] dst_dtype;            // 输出元素类型，决定输出范围约束。
    logic [1:0] round_mode;           // 舍入模式；静态 QACT LUT 仅接受 RNE。
    logic [31:0] function_mode;       // Complex 函数编号，限定 LUT 与 NORM 变体。
    logic layer_norm_mode;            // 仅 LayerNorm 变体使用 gamma/mean 相关参数。
  } npu_complex_qparam_validation_cfg_t;
endpackage
