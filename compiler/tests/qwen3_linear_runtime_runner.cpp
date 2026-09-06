// Include the implementation to exercise the package reader and LinearEngine
// together, without adding a test-only API to the deployed runtime.
#include "../examples/qwen3_int8/qwen3_chat_runtime.cpp"
#include <cstdio>

int main(int argc, char **argv) {
  try {
    if (argc != 3) return 2;
    qwen3::Package package(argv[1]);
    const auto &weight = package.tensor(
        "test.weight", package.config().linear_bits == 4U ? 4U : 2U);
    for (std::size_t rows : {1U, 7U, 16U, 33U}) {
      std::vector<float> source(rows * weight.shape[1]);
      for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 7.0F;
      std::vector<float> expected;
      {
        qwen3::LinearEngine cpu(package, "cpu");
        expected = cpu.linear(source, rows, "test.weight");
      }
      qwen3::LinearEngine npu(package, argv[2]);
      const auto actual = npu.linear(source, rows, "test.weight");
      if (actual != expected) {
        std::fprintf(stderr, "linear mismatch for %zu rows\n", rows);
        return 1;
      }
    }
    std::puts("QWEN3_NATIVE_LINEAR PASS");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
