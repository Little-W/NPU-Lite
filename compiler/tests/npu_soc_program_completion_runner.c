#include "npu_soc_program_completion.h"
#include <stdio.h>

int main(void)
{
    npu_drv_program_status_t s = {0};
    for (unsigned busy=0; busy<2; ++busy)
      for (unsigned done=0; done<2; ++done)
        for (unsigned equal=0; equal<2; ++equal) {
            s.raw = busy ? NPU_DRV_PROGRAM_STATUS_BUSY : 0;
            s.done = (uint8_t)done;
            s.submitted_count = 200000u; /* More than any earlier launch target. */
            s.completed_count = equal ? 200000u : 199999u;
            int expected = !busy && done && equal;
            if (npu_soc_program_is_terminal(&s) != expected) return 1;
        }
    s.done=1;s.raw=0;s.submitted_count=s.completed_count=7;
    if(!npu_soc_program_is_terminal(&s))return 2; /* Metadata can omit tasks. */
    s.raw=NPU_DRV_PROGRAM_STATUS_BUSY;
    if(npu_soc_program_is_terminal(&s))return 3; /* Loop barrier, not completion. */
    puts("SOC_PROGRAM_TERMINAL_PASS busy_barrier=not_terminal metadata_and_loop_counts=independent");
    return 0;
}
