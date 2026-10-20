#ifdef __cplusplus
#define _Static_assert static_assert
#endif
#include "npu_cmodel.h"
#include "npu_driver.h"
#include "npu_inline.h"
#undef _Static_assert
#include "qwen_hardware_float_ops.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
  npu_drv_payload80_t payload{};
  if (npu_drv_complex_fp32_silu_payload_encode(0x100U, 0x120U, 1U, 7U,
                                               &payload) != NPU_DRV_OK) return 9;
  npu_cmd_t command{};
  command.engine = NPU_ENGINE_COMPLEX; command.opcode = NPU_COMPLEX_ACT;
  command.inline_format = 1U; command.inline_dtype = NPU_DTYPE_INT32;
  command.inline_payload_lo = payload.lo; command.inline_payload_hi = payload.hi;
  command.wait_event[0] = command.wait_event[1] = command.signal_event = npu_event_none();
  npu_wire_limits_t limits;
  npu_wire_limits_reference(&limits);
  npu_task_request_t decoded{};
  npu_wire_meta_t meta{};
  if (npu_inline_decode_task(&command, &limits, &decoded, &meta) != NPU_STATUS_SUCCESS ||
      decoded.desc.complex.fp32_src0_i32 != 1U ||
      decoded.desc.complex.function != NPU_FUNC_SILU ||
      decoded.desc.complex.src0_scale != 1.0F ||
      decoded.desc.complex.dst_scale != 1.0F ||
      decoded.desc.complex.input_clip_max != 0x1.fffffep127F) return 10;
  command.inline_dtype = NPU_DTYPE_INT16;
  if (npu_inline_decode_task(&command, &limits, &decoded, &meta) == NPU_STATUS_SUCCESS)
    return 11;
  qwen3::HardwareFloatOps ops;
  std::vector<float> x(896U), gamma(896U);
  float lanes[4] = {};
  for (std::size_t i = 0U; i < x.size(); ++i) {
    x[i] = static_cast<float>(static_cast<int>(i % 31U) - 15) / 17.0F;
    gamma[i] = 0.5F + static_cast<float>(i % 7U) / 8.0F;
    volatile float square = x[i] * x[i];
    volatile float sum = lanes[i % 4U] + square;
    lanes[i % 4U] = sum;
  }
  volatile float a = lanes[0] + lanes[1], b = lanes[2] + lanes[3];
  volatile float sum = a + b;
  volatile float mean = sum * npu_reciprocal_approx(896.0F);
  volatile float variance = mean + 1e-6F;
  const float inverse = npu_rsqrt_approx(variance);
  auto actual = x;
  ops.rms_norm(actual, 1U, x.size(), gamma, 1e-6F);
  for (std::size_t i = 0U; i < x.size(); ++i) {
    volatile float product = gamma[i] * x[i];
    volatile float expected = product * inverse;
    if (actual[i] != expected) {
      std::cerr << "RMSNorm mismatch " << i << ' ' << actual[i] << ' ' << expected << '\n';
      return 1;
    }
  }
  std::vector<float> gate = {-80.0F, -2.0F, -0.5F, 0.0F, 0.5F, 2.0F, 80.0F};
  std::vector<float> up(gate.size(), 2.0F), original = gate;
  ops.swiglu(gate, up);
  for (std::size_t i = 0U; i < gate.size(); ++i) {
    volatile float expected = npu_silu_approx(original[i]) * up[i];
    if (gate[i] != expected) {
      std::cerr << "SwiGLU mismatch " << i << ' ' << gate[i] << ' ' << expected << '\n';
      return 2;
    }
  }
  std::vector<float> q(64U, 1.0F), k(64U, 2.0F);
  if (ops.dot(q.data(), k.data(), 64U, 0.125F) != 16.0F) {
    std::cerr << "QK mismatch\n";
    return 3;
  }
  std::vector<float> scores = {0.0F, 0.0F}, values(128U);
  for (std::size_t i = 0U; i < values.size(); ++i) values[i] = i < 64U ? 2.0F : 4.0F;
  float context[64];
  ops.softmax_pv(context, scores, values, 2U, 64U, 0U);
  for (float value : context) if (value != 3.0F) {
    std::cerr << "PV mismatch " << value << '\n';
    return 4;
  }
  float first = 2.0F, second = 3.0F, cosine = 1.0F, sine = 0.0F;
  ops.rope_pair(&first, &second, &cosine, &sine, 1U);
  if (first != 2.0F || second != 3.0F) return 5;
  std::array<std::uint32_t, 16> state;
  const auto a8 = ops.dynamic_a8(x, 0.98F, state);
  float maximum = 0.0F;
  for (float value : x) maximum = std::max(maximum, std::fabs(value));
  volatile float clipped = maximum * 0.98F;
  volatile float scale = clipped * 0x1.020408p-7F;
  float published;
  std::memcpy(&published, &state[4], sizeof(published));
  if (published != scale) return 7;
  const float recip = npu_reciprocal_approx(published);
  for (std::size_t i = 0U; i < x.size(); ++i) {
    volatile float product = x[i] * recip;
    const auto expected = static_cast<std::int8_t>(std::max(-128.0F,
        std::min(127.0F, std::nearbyint(product))));
    if (a8[i] != expected) return 8;
  }
  // 同一算子程序放到高 1 MiB，检查容量增加没有改变数值或产生地址别名。
  qwen3::HardwareFloatOps high_ops(1U << 20U);
  auto high_norm = x;
  high_ops.rms_norm(high_norm, 1U, x.size(), gamma, 1e-6F);
  if (high_norm != actual) return 12;
  auto high_gate = original;
  high_ops.swiglu(high_gate, up);
  if (high_gate != gate) return 13;
  if (high_ops.dot(q.data(), k.data(), 64U, 0.125F) != 16.0F) return 14;
  high_ops.softmax_pv(context, scores, values, 2U, 64U, 0U);
  for (float value : context) if (value != 3.0F) return 15;
  std::array<std::uint32_t, 16> high_state;
  if (high_ops.dynamic_a8(x, 0.98F, high_state) != a8 || high_state != state) return 16;
  high_ops.rope_pair(&first, &second, &cosine, &sine, 1U);
  if (first != 2.0F || second != 3.0F) return 17;
  if (argc == 2) {
    std::ofstream file(argv[1]);
    if (!file) return 6;
    auto write = [&file](float value) {
      std::uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      file << std::hex << std::setw(8) << std::setfill('0') << bits << '\n';
    };
    for (float value : x) write(value);
    for (float value : gamma) write(value);
    for (float value : actual) write(value);
    for (float value : original) write(value);
    for (float value : gate) write(value * 0.5F);  // RTL ACT emits SiLU before MUL(up).
    for (auto code : a8) file << std::hex << std::setw(8) << std::setfill('0')
                             << static_cast<unsigned>(static_cast<std::uint8_t>(code)) << '\n';
    for (auto word : state) file << std::hex << std::setw(8) << std::setfill('0') << word << '\n';
  }
  std::cout << "HARDWARE_FLOAT_OPS_PASS RMS896 SiLU FP32_SUM_QK ONLINE_PV ROPE_FMA A8_896 INLINE_SILU L1_2M_HIGH\n";
  return 0;
}
