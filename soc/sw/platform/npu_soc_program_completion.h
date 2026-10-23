#ifndef NPU_SOC_PROGRAM_COMPLETION_H
#define NPU_SOC_PROGRAM_COMPLETION_H

#include "npu_driver.h"

/* 元数据跳过或循环使静态指令数与实际任务数不同。队列短暂为空、累计任务数达标
 * 都不是程序结束；必须由硬件 sequencer 的 idle+sticky DONE 确认完整执行。 */
static inline int npu_soc_program_is_terminal(const npu_drv_program_status_t *status)
{
    return status->done != 0u &&
        (status->raw & NPU_DRV_PROGRAM_STATUS_BUSY) == 0u &&
        status->completed_count == status->submitted_count;
}

#endif
