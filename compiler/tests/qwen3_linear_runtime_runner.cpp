// Include the implementation to exercise the package reader and LinearEngine
// together, without adding a test-only API to the deployed runtime.
#include "../examples/qwen3_int8/qwen3_chat_runtime.cpp"
#include <cstdio>

int main(int argc, char **argv) {
  try {
    if (argc != 3 && argc != 4) return 2;
    qwen3::Package package(argv[1]);
    const std::string weight_name = argc == 4 ? argv[3] : "test.weight";
    const auto &weight = package.tensor(weight_name);
    const std::vector<std::size_t> row_counts = argc == 4
        ? std::vector<std::size_t>{1U}
        : std::vector<std::size_t>{1U, 7U, 16U, 33U};
    for (std::size_t rows : row_counts) {
      std::vector<float> source(rows * weight.shape[1]);
      for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 7.0F;
      std::vector<float> expected;
      {
        qwen3::LinearEngine cpu(package, "cpu");
        expected = cpu.linear(source, rows, weight_name);
      }
      qwen3::LinearEngine npu(package, argv[2]);
      const auto actual = npu.linear(source, rows, weight_name);
      const std::uint64_t cycles = npu.rtl_cycles();
      if (actual != expected) {
        std::fprintf(stderr, "linear mismatch for %zu rows\n", rows);
        for (std::size_t index = 0; index < actual.size(); ++index) {
          if (actual[index] != expected[index]) {
            std::fprintf(stderr,
                         "first mismatch at %zu: expected %.9g, actual %.9g\n",
                         index, expected[index], actual[index]);
            break;
          }
        }
        return 1;
      }
      if (argc == 4) {
        const auto profile = npu.mqr4_cycle_breakdown();
        const double physical_slot_utilization =
            profile.available_pe_slots == 0U ? 0.0 :
            100.0 * static_cast<double>(profile.active_pe_slots) /
                static_cast<double>(profile.available_pe_slots);
        const double global_pe_slot_utilization =
            profile.program_cycles == 0U ? 0.0 :
            100.0 * static_cast<double>(profile.active_pe_slots) /
                (static_cast<double>(profile.program_cycles) * 8.0);
        const std::uint64_t pe_compute_cycles =
            profile.available_pe_slots / 8U;
        const std::uint64_t total_macs =
            static_cast<std::uint64_t>(rows) * weight.shape[0] *
            weight.shape[1];
        const double macs_per_cycle = profile.program_cycles == 0U ? 0.0 :
            static_cast<double>(total_macs) /
                static_cast<double>(profile.program_cycles);
        const double peak_mac_utilization = macs_per_cycle * 100.0 / 64.0;
        std::printf(
            "MQR4_LINEAR weight=%s rows=%zu total_macs=%llu cycles=%llu "
            "macs_per_cycle=%.4f peak_64mac_utilization=%.4f%% "
            "dma_active=%llu dynamic_a8_active=%llu accum_active=%llu "
            "reduce_active=%llu final_active=%llu fp32_mac_active=%llu "
            "active_pe_slots=%llu available_pe_slots=%llu "
            "pe_compute_cycles=%llu physical_slot_utilization=%.4f%% "
            "pe_compute_cycle_coverage=%.4f%% "
            "global_pe_slot_utilization=%.4f%%\n",
            weight_name.c_str(), rows,
            static_cast<unsigned long long>(total_macs),
            static_cast<unsigned long long>(cycles), macs_per_cycle,
            peak_mac_utilization,
            static_cast<unsigned long long>(profile.dma_active_cycles),
            static_cast<unsigned long long>(
                profile.dynamic_a8_active_cycles),
            static_cast<unsigned long long>(profile.accum_active_cycles),
            static_cast<unsigned long long>(profile.reduce_active_cycles),
            static_cast<unsigned long long>(profile.final_active_cycles),
            static_cast<unsigned long long>(profile.fp32_mac_active_cycles),
            static_cast<unsigned long long>(profile.active_pe_slots),
            static_cast<unsigned long long>(profile.available_pe_slots),
            static_cast<unsigned long long>(pe_compute_cycles),
            physical_slot_utilization,
            profile.program_cycles == 0U ? 0.0 :
                100.0 * static_cast<double>(pe_compute_cycles) /
                    static_cast<double>(profile.program_cycles),
            global_pe_slot_utilization);
      }
    }
    std::puts("QWEN3_NATIVE_LINEAR PASS");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
