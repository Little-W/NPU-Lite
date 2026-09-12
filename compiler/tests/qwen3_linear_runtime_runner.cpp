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
        std::printf("MQR4_LINEAR weight=%s rows=%zu cycles=%llu\n",
                    weight_name.c_str(), rows,
                    static_cast<unsigned long long>(cycles));
      }
    }
    std::puts("QWEN3_NATIVE_LINEAR PASS");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
