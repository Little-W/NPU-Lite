// Include the implementation to exercise the package reader and LinearEngine
// together, without adding a test-only API to the deployed runtime.
#include "../examples/qwen3_int8/qwen3_chat_runtime.cpp"
#include <cstdio>

namespace {

std::pair<std::uint32_t, int> profile_fixed_point(float value) {
  int exponent = 0;
  const double significand = std::frexp(static_cast<double>(value), &exponent);
  std::int64_t multiplier = static_cast<std::int64_t>(
      std::floor(significand * 2147483648.0 + 0.5));
  if (multiplier == INT64_C(2147483648)) {
    multiplier >>= 1;
    ++exponent;
  }
  return {static_cast<std::uint32_t>(multiplier), 31 - exponent};
}

int probe_compact_profile(qwen3::Package &package) {
  std::vector<std::string> weights;
  for (std::size_t layer = 0U;
       layer < package.config().layer_count; ++layer) {
    const std::string prefix =
        "model.layers." + std::to_string(layer) + ".";
    for (const char *suffix : {
             "self_attn.q_proj.weight", "self_attn.k_proj.weight",
             "self_attn.v_proj.weight", "self_attn.o_proj.weight",
             "mlp.gate_proj.weight", "mlp.up_proj.weight",
             "mlp.down_proj.weight"}) {
      weights.push_back(prefix + suffix);
    }
  }
  const std::size_t chunks =
      (package.config().vocab_size + package.config().vocab_chunk - 1U) /
      package.config().vocab_chunk;
  for (std::size_t chunk = 0U; chunk < chunks; ++chunk) {
    char name[32]{};
    std::snprintf(name, sizeof(name), "lm_head.%03zu", chunk);
    weights.emplace_back(name);
  }

  std::uint64_t entries = 0U;
  std::uint64_t tiles = 0U;
  std::uint64_t group_tiles = 0U;
  std::uint64_t top_bit_exact = 0U;
  std::uint64_t low_seven_zero = 0U;
  std::uint64_t reconstructed = 0U;
  std::array<std::uint64_t, 64> group_span_histogram{};
  int minimum_shift = 64;
  int maximum_shift = 0;
  int maximum_group_span = 0;
  int maximum_tile_span = 0;
  int minimum_zero = 127;
  int maximum_zero = -128;
  for (const std::string &weight_name : weights) {
    const qwen3::TensorView &scale = package.tensor(
        weight_name + ":scale", qwen3::kFloat32);
    const qwen3::TensorView &zero = package.tensor(
        weight_name + ":zero", qwen3::kInt8);
    const std::size_t groups = scale.shape[0];
    const std::size_t columns = scale.shape[1];
    for (std::size_t base = 0U; base < columns; base += 16U) {
      int tile_minimum_shift = 64;
      int tile_maximum_shift = 0;
      ++tiles;
      for (std::size_t group = 0U; group < groups; ++group) {
        int group_minimum_shift = 64;
        int group_maximum_shift = 0;
        ++group_tiles;
        for (std::size_t column = base;
             column < std::min(columns, base + 16U); ++column) {
          const std::size_t index = group * columns + column;
          const float value = qwen3::load_scalar<float>(
              scale.data + index * sizeof(float));
          const auto fixed = profile_fixed_point(value);
          const int zero_point = static_cast<std::int8_t>(zero.data[index]);
          ++entries;
          if ((fixed.first & UINT32_C(0xc0000000)) ==
              UINT32_C(0x40000000))
            ++top_bit_exact;
          if ((fixed.first & UINT32_C(0x7f)) == 0U)
            ++low_seven_zero;
          const std::uint32_t residue =
              (fixed.first >> 7U) & UINT32_C(0x007fffff);
          if ((UINT32_C(0x40000000) | (residue << 7U)) == fixed.first)
            ++reconstructed;
          minimum_shift = std::min(minimum_shift, fixed.second);
          maximum_shift = std::max(maximum_shift, fixed.second);
          group_minimum_shift = std::min(
              group_minimum_shift, fixed.second);
          group_maximum_shift = std::max(
              group_maximum_shift, fixed.second);
          tile_minimum_shift = std::min(tile_minimum_shift, fixed.second);
          tile_maximum_shift = std::max(tile_maximum_shift, fixed.second);
          minimum_zero = std::min(minimum_zero, zero_point);
          maximum_zero = std::max(maximum_zero, zero_point);
        }
        const int span = group_maximum_shift - group_minimum_shift;
        ++group_span_histogram[static_cast<std::size_t>(span)];
        maximum_group_span = std::max(maximum_group_span, span);
      }
      maximum_tile_span = std::max(
          maximum_tile_span, tile_maximum_shift - tile_minimum_shift);
    }
  }
  const std::uint64_t current_bytes =
      entries * 8U + tiles * NPU_MATRIX_MQR4_HEADER_BYTES;
  const std::uint64_t compact_bytes =
      entries * 4U + tiles * NPU_MATRIX_MQR4_HEADER_BYTES;
  const std::uint64_t saved_bytes = current_bytes - compact_bytes;
  std::printf(
      "MQR4_COMPACT_PROFILE entries=%llu tiles=%llu group_tiles=%llu "
      "top_bit_exact=%llu low7_zero=%llu reconstructed=%llu "
      "shift_min=%d shift_max=%d max_group_span=%d max_tile_span=%d "
      "zero_min=%d zero_max=%d current_bytes=%llu compact_bytes=%llu "
      "saved_bytes=%llu ideal_saved_cycles=%llu\n",
      static_cast<unsigned long long>(entries),
      static_cast<unsigned long long>(tiles),
      static_cast<unsigned long long>(group_tiles),
      static_cast<unsigned long long>(top_bit_exact),
      static_cast<unsigned long long>(low_seven_zero),
      static_cast<unsigned long long>(reconstructed), minimum_shift,
      maximum_shift, maximum_group_span, maximum_tile_span, minimum_zero,
      maximum_zero, static_cast<unsigned long long>(current_bytes),
      static_cast<unsigned long long>(compact_bytes),
      static_cast<unsigned long long>(saved_bytes),
      static_cast<unsigned long long>((saved_bytes + 7U) / 8U));
  std::printf("MQR4_COMPACT_PROFILE_GROUP_SPANS");
  for (std::size_t span = 0U; span < group_span_histogram.size(); ++span) {
    if (group_span_histogram[span] != 0U) {
      std::printf(" span%zu=%llu", span,
                  static_cast<unsigned long long>(
                      group_span_histogram[span]));
    }
  }
  std::putchar('\n');
  const bool exact = entries != 0U && top_bit_exact == entries &&
      low_seven_zero == entries && reconstructed == entries &&
      minimum_zero >= -8 && maximum_zero <= 7 &&
      maximum_group_span <= 7 && maximum_tile_span <= 15;
  std::puts(exact ? "MQR4_COMPACT_PROFILE_PROBE PASS" :
                    "MQR4_COMPACT_PROFILE_PROBE FAIL");
  return exact ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3 && argc != 4) return 2;
    qwen3::Package package(argv[1]);
    if (argc == 3 && std::string(argv[2]) == "profile_compact_probe")
      return probe_compact_profile(package);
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
