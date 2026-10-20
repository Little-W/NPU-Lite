#ifndef NPU_SOC_SIM_CLOCK_H
#define NPU_SOC_SIM_CLOCK_H

#include <algorithm>
#include <cstdint>

#ifndef NPU_SOC_SIM_CLOCK_HZ
#define NPU_SOC_SIM_CLOCK_HZ 200000000ULL
#endif

namespace npu_soc_sim {
constexpr std::uint64_t clock_hz = NPU_SOC_SIM_CLOCK_HZ;
static_assert(clock_hz > 0 && clock_hz <= 500000000ULL,
              "the timed CPU model needs a half period of at least 1 ns");
constexpr std::uint64_t half_period_ps = 500000000000ULL / clock_hz;

// RTL 使用 1 ps 精度及部分 #1 ns 延迟。逐 0.5 ns 推进，同时访问半周期末尾，
// 避免改变频率后漏掉边沿之间的延迟事件。200 MHz 的半周期恰为 2500 ps。
template <typename Context, typename Top>
void advance_half_cycle(Context &context, Top &top)
{
    std::uint64_t remaining = half_period_ps;
    while (remaining != 0) {
        const auto step = std::min<std::uint64_t>(remaining, 500);
        context.timeInc(step);
        top.eval();
        remaining -= step;
    }
}
} // namespace npu_soc_sim
#endif
