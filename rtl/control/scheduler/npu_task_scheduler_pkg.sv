// 调度器共用状态与结果分类函数；全部为纯组合转换，无隐藏寄存器状态。
package npu_task_scheduler_pkg;
  import npu_rtl_pkg::*;

  // Event 表写事务：同一周期候选由一个固定优先级选择器仲裁。
  typedef struct packed {
    logic        valid;
    logic [7:0]  address;
    logic [18:0] entry;
  } npu_task_event_write_req_t;

  // 引擎完成按 command ID 回配任务槽，并同步产生结果 RAM 写入条件。
  typedef struct packed {
    // 两个 Matrix 活动槽分别与返回 command ID 匹配的结果。
    logic [1:0] matrix_match;
    // 仅一个 Matrix 活动槽匹配时为 1；0 表示无匹配或重复匹配。
    logic       matrix_unique_match;
    // 唯一匹配槽位索引，同时用于完成回配与释放活动槽。
    logic       matrix_match_index;
    // 至少一个 Matrix 活动槽有效；作为 Matrix 完成通道 ready 条件。
    logic       matrix_active;
    // Matrix 活动槽有空位，可在同一周期接受新任务。
    logic       matrix_active_has_free;
    // 新 Matrix 任务的目标活动槽索引；满载替换时指向刚完成的槽。
    logic       matrix_active_alloc_index;
    // 综合空位与本周期有效完成后的可用容量判断派发许可。
    logic       matrix_accept_capacity;
    // 各引擎完成握手；完成 valid 与对应活动状态同时有效。
    logic       matrix_done_fire;
    logic       dma_done_fire;
    logic       vector_done_fire;
    logic       complex_done_fire;
    // 双 Matrix 回传无唯一 command ID 匹配时置位，供协议错误输出。
    logic       matrix_protocol_error;
    // 软件可见的终态码；非法码或 DMA/Vector/Complex ID 不匹配时转为 BAD_DESC。
    logic [3:0] dma_status;
    logic [3:0] matrix_status;
    logic [3:0] vector_status;
    logic [3:0] complex_status;
    // 仅对非终态任务允许写结果 RAM，防止重复完成覆盖已确认结果。
    logic       dma_write_valid;
    logic       matrix_write_valid;
    logic       vector_write_valid;
    logic       complex_write_valid;
  } npu_task_engine_completion_t;

  localparam logic [18:0] EVENT_RESET_ENTRY = {
    12'd0, 4'd0, NPU_EVENT_FREE
  };

  localparam logic [2:0] TASK_ERROR_STAGE_DEPENDENCY = 3'd7;

  function automatic logic terminal_state(input logic [3:0] state);
    return (state == NPU_TASK_SUCCESS) || (state == NPU_TASK_ERROR);
  endfunction

  function automatic logic [3:0] software_task_state(input logic [3:0] state);
    if (state == NPU_TASK_FREE) return 4'd0;
    if (state == NPU_TASK_RUNNING) return 4'd2;
    if (terminal_state(state)) return 4'd3;
    return 4'd1;
  endfunction

  function automatic logic task_status_valid(input logic [7:0] status);
    return status <= NPU_STATUS_ADDR_OVERLAP;
  endfunction

  function automatic logic engine_has_result(input logic [3:0] engine);
    return (engine == NPU_ENGINE_DMA) ||
           (engine == NPU_ENGINE_MATRIX) ||
           (engine == NPU_ENGINE_VECTOR) ||
           (engine == NPU_ENGINE_COMPLEX);
  endfunction

  function automatic logic [31:0] make_error_info(
    input logic [2:0] stage,
    input logic [7:0] status,
    input logic [7:0] opcode
  );
    logic [2:0] software_stage;
    begin
      software_stage = (stage == TASK_ERROR_STAGE_DEPENDENCY)
        ? 3'd6 : stage;
      return {1'b0, software_stage, 4'd0, status, 8'hff, opcode};
    end
  endfunction

  function automatic logic [7:0] task_metadata_status(
    input logic [2:0] error_stage
  );
    unique case (error_stage)
      3'd4: return NPU_STATUS_BAD_DESC;
      3'd5: return NPU_STATUS_ABORTED;
      3'd6: return NPU_STATUS_BAD_DESC;
      TASK_ERROR_STAGE_DEPENDENCY:
        return NPU_STATUS_DEPENDENCY_FAILED;
      default: return NPU_STATUS_SUCCESS;
    endcase
  endfunction

  function automatic logic engine_mask_selected(
    input logic [3:0] engine,
    input logic [3:0] engine_mask
  );
    unique case (engine)
      NPU_ENGINE_DMA:     return engine_mask[0];
      NPU_ENGINE_MATRIX:  return engine_mask[1];
      NPU_ENGINE_VECTOR:  return engine_mask[2];
      NPU_ENGINE_COMPLEX: return engine_mask[3];
      default:            return 1'b0;
    endcase
  endfunction

  // 返回 {failed, successful}；EVENT_COUNT 来自 scheduler 参数。
  function automatic logic [1:0] classify_wait_event(
    input logic [11:0] event_ref,
    input logic [3:0] event_generation,
    input logic [2:0] event_state,
    input logic [7:0] event_count
  );
    if (event_ref == NPU_EVENT_NONE) return 2'b01;
    if (event_ref[7:0] >= event_count) return 2'b10;
    if (event_generation != event_ref[11:8]) return 2'b10;
    if (event_state == NPU_EVENT_SUCCESS) return 2'b01;
    if ((event_state == NPU_EVENT_FREE) ||
        (event_state == NPU_EVENT_ERROR)) return 2'b10;
    return 2'b00;
  endfunction
endpackage
