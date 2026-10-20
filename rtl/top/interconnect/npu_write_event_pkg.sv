// SoC L1 写请求仲裁和写后冲突检测共用的紧凑事件类型。
package npu_write_event_pkg;
  typedef struct packed {
    logic        valid;
    logic [20:0] addr;
    logic [7:0]  strb;
  } npu_write_event_t;
endpackage
