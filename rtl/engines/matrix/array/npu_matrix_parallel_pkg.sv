package npu_matrix_parallel_pkg;
  // 大阵列内部固定的物理分组；模型shape、地址及缓存策略仍来自任务指令。
  localparam int PLANES=8,COLUMNS=16;
  typedef struct packed {
    logic valid,first,last;
    logic [11:0] tag;
    logic [PLANES-1:0] plane_mask;
    logic [COLUMNS-1:0] column_mask;
    logic [PLANES*64-1:0] a;
    // split-K时各plane权重不同，外积多M行时由取数端广播同一份B。
    logic [PLANES*COLUMNS*32-1:0] b;
  } parallel_step_t;
  typedef struct packed {
    logic valid;
    logic [11:0] tag;
    logic [PLANES*COLUMNS*48-1:0] partials;
  } parallel_result_t;
endpackage
