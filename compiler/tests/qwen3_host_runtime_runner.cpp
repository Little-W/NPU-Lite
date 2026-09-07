#include "../examples/qwen3_int8/qwen3_chat_runtime.cpp"
#include <cstdio>

static void compare(const std::vector<float> &actual, const std::vector<float> &reference,
                    const char *name, double tolerance) {
  double error = 0, maximum = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i])) throw std::runtime_error("non-finite result");
    error = std::max(error, std::abs(static_cast<double>(actual[i]) - reference[i]));
    maximum = std::max(maximum, std::abs(static_cast<double>(reference[i])));
  }
  const double normalized = error / std::max(1.0, maximum);
  std::printf("%s max_normalized_error=%.9g\n", name, normalized);
  if (normalized > tolerance) throw std::runtime_error(std::string(name) + " quantization error");
}

int main(int argc, char **argv) {
  try {
    if (argc < 3) return 2;
    for (std::int64_t query : {-1, 255, 256, 512, 1030}) {
      for (std::size_t valid : {0U, 513U, 1031U}) {
        std::vector<float> scores(1031, std::numeric_limits<float>::quiet_NaN());
        const std::size_t visible = std::min(valid, static_cast<std::size_t>(query + 1));
        double total = 0;
        for (std::size_t i = 0; i < visible; ++i) {
          scores[i] = static_cast<float>(i) / 71 - 9;
          total += std::exp(static_cast<double>(scores[i]));
        }
        auto reference = scores;
        qwen3::causal_softmax_in_place(scores, query, valid);
        for (std::size_t i = 0; i < scores.size(); ++i) {
          const double expected = i < visible ? std::exp(reference[i]) / total : 0;
          if (!std::isfinite(scores[i]) || std::abs(scores[i] - expected) > 1e-8)
            throw std::runtime_error("causal Softmax mask or global reduction mismatch");
        }
      }
    }
    std::puts("CAUSAL_SOFTMAX_MASK_AND_SEGMENTS PASS");
    qwen3::Package package(argv[1]);
    qwen3::LinearEngine engine(package, argv[2]);
    {
      std::vector<float> logits(1024);
      for (std::size_t i = 0; i < logits.size(); ++i)
        logits[i] = static_cast<float>(static_cast<int>(i % 61) - 30);
      logits[700] = 123.0F;
      logits[701] = 123.0F;
      if (engine.argmax(logits) != 700U)
        throw std::runtime_error("raw binary32 Argmax mismatch");
      std::puts("RAW_BINARY32_ARGMAX PASS");
    }
    {
      constexpr std::size_t rows = 2, heads = 2, width = 128, first_position = 3;
      std::vector<float> values(rows * heads * width);
      for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = (static_cast<int>(i % 73) - 36) / 9.0F;
      auto reference = values;
      for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t head = 0; head < heads; ++head) {
          float *vector = reference.data() + (row * heads + head) * width;
          for (std::size_t item = 0; item < width / 2; ++item) {
            const double exponent = static_cast<double>(2 * item) / width;
            const double phase = static_cast<double>(first_position + row) /
                                 std::pow(1.0e6, exponent);
            const float cosine = static_cast<float>(std::cos(phase));
            const float sine = static_cast<float>(std::sin(phase));
            const float first = vector[item];
            const float second = vector[item + width / 2];
            vector[item] = first * cosine - second * sine;
            vector[item + width / 2] = second * cosine + first * sine;
          }
        }
      }
      if (!engine.rope(values, rows, heads, width, first_position))
        throw std::runtime_error("compiled RoPE path not enabled");
      compare(values, reference, "RoPE", 0.0003);

      std::vector<float> gamma(width);
      for (std::size_t item = 0; item < width; ++item)
        gamma[item] = (static_cast<int>(item % 29) - 14) / 11.0F;
      for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = (static_cast<int>(i % 73) - 36) / 9.0F;
      reference = values;
      qwen3::rms_norm_in_place(
          reference, rows * heads, width, gamma, 1e-6F);
      for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t head = 0; head < heads; ++head) {
          float *vector = reference.data() + (row * heads + head) * width;
          for (std::size_t item = 0; item < width / 2; ++item) {
            const double exponent = static_cast<double>(2 * item) / width;
            const double phase = static_cast<double>(first_position + row) /
                                 std::pow(1.0e6, exponent);
            const float cosine = static_cast<float>(std::cos(phase));
            const float sine = static_cast<float>(std::sin(phase));
            const float first = vector[item];
            const float second = vector[item + width / 2];
            vector[item] = first * cosine - second * sine;
            vector[item + width / 2] = second * cosine + first * sine;
          }
        }
      }
      if (!engine.rms_norm_rope(
              values, rows, heads, width, gamma, 1e-6F,
              first_position))
        throw std::runtime_error("connected RMSNorm/RoPE path not enabled");
      compare(values, reference, "RMSNorm/RoPE", 0.002);
    }
    {
      std::vector<float> scores(1031, std::numeric_limits<float>::quiet_NaN());
      for (std::size_t i = 0; i < 513; ++i)
        scores[i] = static_cast<float>(i) / 71 - 9;
      auto reference = scores;
      qwen3::causal_softmax_in_place(reference, 512, scores.size());
      engine.causal_softmax(scores, 512, scores.size());
      compare(scores, reference, "Softmax", 0.0001);
      for (std::size_t i = 513; i < scores.size(); ++i)
        if (scores[i] != 0.0F) throw std::runtime_error("masked Softmax output");
    }
    for (std::size_t width : {1024U, 3072U}) {
      if (!engine.integer_host_ops(width)) throw std::runtime_error("Host kernels not enabled");
      std::vector<float> x(width), y(width), gamma(width);
      for (std::size_t i = 0; i < width; ++i) {
        x[i] = (static_cast<int>(i % 53) - 26) / 5.0F;
        y[i] = (static_cast<int>(i % 37) - 18) / 11.0F;
        gamma[i] = (static_cast<int>(i % 23) - 11) / 9.0F;
      }
      auto actual = x, reference = x;
      qwen3::rms_norm_in_place(reference, 1, width, gamma, 1e-6F);
      engine.rms_norm(actual, 1, width, gamma, 1e-6F);
      compare(actual, reference, "RMSNorm", 0.002);
      actual = x; reference = x;
      qwen3::add_in_place(reference, y);
      engine.residual(actual, y, width);
      compare(actual, reference, "Residual", 0.0001);
      actual = x; reference = x;
      for (std::size_t i = 0; i < width; ++i)
        reference[i] = x[i] / (1.0F + std::exp(-x[i])) * y[i];
      engine.swiglu(actual, y, width);
      compare(actual, reference, "SwiGLU", 0.002);
      // Zero rows, outlier RMS range, and activation's explicit Host fallback.
      actual.assign(width, 0); reference = actual;
      engine.rms_norm(actual, 1, width, gamma, 1e-6F);
      compare(actual, reference, "Zero RMSNorm", 0);
      actual.assign(width, 0); actual[0] = 1e4F; reference = actual;
      qwen3::rms_norm_in_place(reference, 1, width, gamma, 1e-6F);
      engine.rms_norm(actual, 1, width, gamma, 1e-6F);
      compare(actual, reference, "Outlier RMSNorm", 0.002);
      actual = x; actual[0] = 100; reference = actual;
      for (std::size_t i = 0; i < width; ++i)
        reference[i] = actual[i] / (1.0F + std::exp(-std::max(-80.0F, std::min(80.0F, actual[i])))) * y[i];
      engine.swiglu(actual, y, width);
      compare(actual, reference, "SwiGLU fallback", 0);
    }
    std::printf("HOST_KERNEL_RTL_CYCLES=%llu\n", static_cast<unsigned long long>(engine.rtl_cycles()));
    if (argc > 3) {
      for (int scenario = 0; scenario < 5; ++scenario) {
        std::vector<float> x(1024), y(1024);
        for (std::size_t i = 0; i < x.size(); ++i) {
          const float sign = i % 2 ? -1.0F : 1.0F;
          x[i] = scenario < 2 ? 0 : sign * (scenario == 4 ? 1000.0F : 3.0F);
          y[i] = scenario == 0 ? 0 : scenario == 1 ? sign * 1e-20F :
                 scenario == 2 ? -x[i] : scenario == 3 ? x[i] : sign * 1e-4F;
        }
        auto reference = x;
        qwen3::add_in_place(reference, y);
        const double input_peak = std::abs(static_cast<double>(x[0])) + std::abs(static_cast<double>(y[0]));
        engine.residual(x, y, x.size());
        // Input rounding and QADD output rounding are bounded by the output scale.
        // Scale-relative checks detect losing tiny values when the other
        // input is all zero; an absolute 1e-4 tolerance would miss that bug.
        const double tolerance = input_peak / 32767 * 1.01 + 1e-35;
        for (std::size_t i = 0; i < x.size(); ++i)
          if (!std::isfinite(x[i]) || std::abs(static_cast<double>(x[i]) - reference[i]) > tolerance)
            throw std::runtime_error("Residual scale edge case");
      }
      std::puts("RESIDUAL_SCALE_EDGE_CASES PASS");
    }
    std::puts("QWEN3_NATIVE_HOST PASS");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
