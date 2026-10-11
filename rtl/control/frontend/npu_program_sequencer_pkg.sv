// cmd128 程序取指器的状态编码集中定义，避免状态类型散落在控制模块中。
package npu_program_sequencer_pkg;
  // 主状态机负责取指命令派发、响应回收及循环地址补丁。
  typedef enum logic [3:0] {
    SEQ_IDLE,
    SEQ_WAIT_COMMAND,
    SEQ_LOAD_COMMAND,
    SEQ_SEND_LOW,
    SEQ_SEND_HIGH,
    SEQ_WAIT_RESPONSE,
    SEQ_WAIT_SLOT,
    SEQ_WAIT_BARRIER_BEFORE,
    SEQ_WAIT_BARRIER_AFTER,
    SEQ_SKIP_COMMANDS,
    SEQ_FAST_SKIP_WAIT,
    SEQ_WAIT_LOOP_DRAIN,
    SEQ_WAIT_DRAIN,
    SEQ_PATCH_POSITION,
    SEQ_PATCH_DELTA,
    SEQ_PATCH_APPLY
  } sequencer_state_e;

  // 预取状态机独立管理 MIF burst，允许取指与命令执行重叠。
  typedef enum logic [2:0] {
    FETCH_IDLE,
    FETCH_PLAN,
    FETCH_REQUEST,
    FETCH_BURST,
    FETCH_ABORT_DRAIN
  } fetch_state_e;
endpackage
