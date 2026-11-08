#ifndef QWEN_HARDWARE_FLOAT_OPS_HPP
#define QWEN_HARDWARE_FLOAT_OPS_HPP

// CPU 与 CModel 共用硬件算子程序；每一步均执行实际 Complex descriptor。
// 此功能模型不计算总线/流水周期，不能据此宣称 SoC 达到 token/s 目标。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen3 {
class HardwareFloatOps {
 public:
  explicit HardwareFloatOps(std::size_t base_offset = 0U)
      : A(0x1000U + base_offset), B(0x10000U + base_offset),
        C(0x30000U + base_offset), STATE(0x40000U + base_offset),
        model_(std::make_unique<npu_model_t>()), l1_(NPU_REF_L1_BYTES) {
    if (base_offset > l1_.size() || STATE + 1024U > l1_.size())
      throw std::runtime_error("hardware reference scratch base exceeds target L1");
    npu_config_t config;
    npu_config_reference(&config);
    config.l1_bytes = l1_.size();
    if (npu_model_init(model_.get(), &config, l1_.data(), l1_.size(),
                       ddr_, sizeof(ddr_)) != NPU_STATUS_SUCCESS)
      throw std::runtime_error("cannot initialize hardware floating reference");
  }

  void rms_norm(std::vector<float> &values, std::size_t rows, std::size_t width,
                const std::vector<float> &gamma, float epsilon) {
    if (width == 0U || width > 4096U || gamma.size() != width ||
        values.size() != rows * width)
      throw std::runtime_error("hardware RMSNorm dimensions");
    put(B, gamma.data(), width);
    for (std::size_t row = 0U; row < rows; ++row) {
      put(A, values.data() + row * width, width);
      const bool sliced = width > 256U;
      for (unsigned pass = 0U; pass < (sliced ? 2U : 1U); ++pass) {
        for (std::size_t start = 0U; start < width; start += 256U) {
          const auto count = std::min<std::size_t>(256U, width - start);
          auto d = base(NPU_FUNC_RMSNORM, count);
          d.src0 = tensor(A + start * 4U, count);
          d.src1 = tensor(B + start * 4U, count);
          d.dst = tensor(C + start * 4U, count);
          d.fp32_src0_i32 = 1U;
          d.scale_mode = NPU_SCALE_PER_TENSOR;
          d.src0_scale = d.src1_scale = d.dst_scale = 1.0F;
          d.epsilon = epsilon;
          if (sliced) {
            const bool last = start + count == width;
            d.slice_role = pass == 0U
                ? (last ? NPU_COMPLEX_SLICE_REDUCE0_FINAL
                        : NPU_COMPLEX_SLICE_REDUCE0_PARTIAL)
                : (last ? NPU_COMPLEX_SLICE_OUTPUT_FINAL
                        : NPU_COMPLEX_SLICE_OUTPUT_PARTIAL);
          }
          run(NPU_COMPLEX_NORM, d);
        }
      }
      get(C, values.data() + row * width, width);
    }
  }

  void residual(std::vector<float> &values, const std::vector<float> &other) {
    if (values.size() != other.size())
      throw std::runtime_error("hardware residual dimensions");
    for (std::size_t start = 0U; start < values.size(); start += 256U) {
      const auto count = std::min<std::size_t>(256U, values.size() - start);
      put(A, values.data() + start, count);
      put(B, other.data() + start, count);
      auto d = base(NPU_FUNC_FP32_ADD, count);
      d.src0 = tensor(A, count); d.src1 = tensor(B, count); d.dst = tensor(C, count);
      run(NPU_COMPLEX_FP32_ADD, d);
      get(C, values.data() + start, count);
    }
  }

  // 静态输出量化由QFR2整数流水执行，随后由Complex恢复FP32数值。
  // 仅按实际RTL流支持的16..256项对齐分片；尾项补零后丢弃，不改变有效数据。
  void quantize_static(std::vector<float> &values, float scale, int bits) {
    std::uint32_t scale_bits;
    std::memcpy(&scale_bits, &scale, 4U);
    if ((bits != 8 && bits != 16) || (scale_bits >> 31) ||
        !(scale_bits & 0x7fffffffU) || (scale_bits & 0x7f800000U) == 0x7f800000U)
      throw std::runtime_error("hardware static quantization parameters");
    for (std::size_t start = 0U; start < values.size(); start += 256U) {
      const auto count = std::min<std::size_t>(256U, values.size() - start);
      const auto padded = std::max<std::size_t>(16U, (count + 7U) & ~std::size_t(7U));
      std::vector<float> input(padded, 0.0F);
      std::copy_n(values.data() + start, count, input.data());
      put(A, input.data(), padded);
      std::array<std::uint32_t, 16> params{};
      params[0] = NPU_QFP32_REQUANT_EXACT_PARAMS_MAGIC; params[1] = scale_bits;
      params[3] = bits == 16 ? UINT32_C(0xffff8000) : UINT32_C(0xffffff80);
      params[4] = bits == 16 ? 32767U : 127U;
      std::memcpy(l1_.data() + STATE, params.data(), sizeof(params));
      auto d = base(NPU_FUNC_FP32_REQUANTIZE, padded);
      d.src0 = tensor(A, padded); d.dst = tensor(C, padded);
      d.dst.dtype = bits == 16 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;
      d.dst.elem_stride_bytes = bits == 16 ? 2U : 1U;
      d.dst.region_bytes = d.dst.row_stride_bytes = padded * d.dst.elem_stride_bytes;
      d.quantized_fp32_requant = 1U; d.quant_params_addr = STATE;
      run(NPU_COMPLEX_FP32_REQUANTIZE, d);
      npu_dma_desc_t widen{};
      widen.rank = 1U; widen.src_space = widen.dst_space = NPU_SPACE_L1;
      widen.src_dtype = d.dst.dtype; widen.dst_dtype = NPU_DTYPE_INT32;
      widen.convert_mode = NPU_DMA_SIGN_EXTEND; widen.src_addr = C; widen.dst_addr = B;
      widen.shape[0] = static_cast<std::uint32_t>(padded);
      widen.src_region_bytes = d.dst.region_bytes; widen.dst_region_bytes = padded * 4U;
      widen.burst_beats = widen.max_outstanding = 1U;
      std::uint64_t progress = 0U;
      if (npu_dma_execute(model_.get(), NPU_DMA_COPY_1D, &widen, &progress) != NPU_STATUS_SUCCESS ||
          progress != padded * 4U) throw std::runtime_error("static quantization DMA widening failed");
      const std::vector<float> scales(padded, scale), zeros(padded, 0.0F);
      put(B + 0x8000U, scales.data(), padded); put(A, zeros.data(), padded);
      auto recover = base(NPU_FUNC_FP32_MAC, padded);
      recover.src0 = tensor(B, padded); recover.src1 = tensor(B + 0x8000U, padded);
      recover.dst = tensor(A, padded); recover.fp32_src0_i32 = 1U;
      run(NPU_COMPLEX_FP32_MAC, recover);
      get(A, input.data(), padded);
      std::copy_n(input.data(), count, values.data() + start);
    }
  }

  // 用于独立核对 CPU 的快速 A8 实现与实际 DYNAMIC_A8 指令。
  std::vector<std::int8_t> dynamic_a8(const std::vector<float> &source,
                                    float clipping,
                                    std::array<std::uint32_t, 16> &state) {
    if (source.empty() || source.size() > 4864U)
      throw std::runtime_error("hardware A8 dimensions");
    state.fill(0U);
    state[0] = NPU_MATRIX_MQR4_STATE_MAGIC;
    state[1] = NPU_MATRIX_MQR4_DESC_VERSION_TILED;
    state[3] = 1U;
    std::memcpy(&state[5], &clipping, sizeof(clipping));
    std::memcpy(l1_.data() + STATE, state.data(), 64U);
    put(A, source.data(), source.size());
    auto d = base(NPU_FUNC_DYNAMIC_A8, source.size());
    d.src0 = tensor(A, source.size());
    d.src1 = tensor(STATE, 16U);
    d.src1.dtype = NPU_DTYPE_INT8; d.src1.elem_stride_bytes = 1U;
    d.dst = tensor(C, source.size());
    d.dst.dtype = NPU_DTYPE_INT8; d.dst.elem_stride_bytes = 1U;
    d.dst.region_bytes = d.dst.row_stride_bytes = source.size();
    run(NPU_COMPLEX_DYNAMIC_A8, d);
    std::memcpy(state.data(), l1_.data() + STATE, 64U);
    std::vector<std::int8_t> codes(source.size());
    std::memcpy(codes.data(), l1_.data() + C, codes.size());
    return codes;
  }

  // x = s*q + r. DMA sign-extends the I8 codes; Complex computes FMA(q,-s,x).
  // Data-dependent conversion and subtraction never use Host floating math.
  std::vector<float> activation_residual(const std::vector<float> &source,
                                       float clipping) {
    std::array<std::uint32_t, 16> state;
    (void)dynamic_a8(source, clipping, state);
    npu_dma_desc_t widen{};
    widen.rank = 1U;
    widen.src_space = widen.dst_space = NPU_SPACE_L1;
    widen.src_dtype = NPU_DTYPE_INT8;
    widen.dst_dtype = NPU_DTYPE_INT32;
    widen.convert_mode = NPU_DMA_SIGN_EXTEND;
    widen.src_addr = C; widen.dst_addr = B;
    widen.shape[0] = static_cast<std::uint32_t>(source.size());
    // DMA innermost elements are contiguous by dtype; their descriptor
    // strides must be zero (only outer dimensions carry explicit strides).
    widen.src_region_bytes = source.size();
    widen.dst_region_bytes = source.size() * 4U;
    widen.burst_beats = 1U; widen.max_outstanding = 1U;
    std::uint64_t progress = 0U;
    const auto status = npu_dma_execute(
        model_.get(), NPU_DMA_COPY_1D, &widen, &progress);
    if (status != NPU_STATUS_SUCCESS || progress != source.size() * 4U)
      throw std::runtime_error("residual A8 sign-extension DMA failed: status=" +
          std::to_string(status) + " bytes=" + std::to_string(progress) +
          " expected=" + std::to_string(source.size() * 4U));
    // All of these values are static model data. Negate the live scale
    // with one scalar FMA. Using (-q)*s would change the sign of a zero
    // residual because the row-scale pre-multiply adds positive zero.
    const std::vector<float> ones(256U, 1.0F);
    const float minus_one = -1.0F, zero = 0.0F;
    put(B + 0x8000U, ones.data(), ones.size());
    put(B + 0x8400U, &minus_one, 1U);
    put(STATE + 64U, &zero, 1U);
    auto negate = base(NPU_FUNC_FP32_MAC, 1U);
    negate.src0 = tensor(STATE + 16U, 1U);
    negate.src1 = tensor(B + 0x8400U, 1U);
    negate.dst = tensor(STATE + 64U, 1U);
    run(NPU_COMPLEX_FP32_MAC, negate);
    for (std::size_t start = 0U; start < source.size(); start += 256U) {
      const auto count = std::min<std::size_t>(256U, source.size() - start);
      auto d = base(NPU_FUNC_FP32_MAC, count);
      d.src0 = tensor(B + start * 4U, count);
      d.src1 = tensor(B + 0x8000U, count);
      d.src1.row_stride_bytes = 0U;
      d.src1_broadcast = NPU_BROADCAST_FEATURE;
      d.src2 = tensor(STATE + 64U, 1U);
      d.src2.row_stride_bytes = 16U;
      d.src2.region_bytes = 16U;
      d.dst = tensor(A + start * 4U, count);
      d.fp32_src0_i32 = d.fp32_row_scale_enable = 1U;
      run(NPU_COMPLEX_FP32_MAC, d);
    }
    std::vector<float> result(source.size());
    get(A, result.data(), result.size());
    return result;
  }

  void swiglu(std::vector<float> &gate, const std::vector<float> &up) {
    if (gate.size() != up.size()) throw std::runtime_error("hardware SwiGLU dimensions");
    for (std::size_t start = 0U; start < gate.size(); start += 256U) {
      const auto count = std::min<std::size_t>(256U, gate.size() - start);
      put(A, gate.data() + start, count);
      auto d = base(NPU_FUNC_SILU, count);
      d.src0 = tensor(A, count); d.dst = tensor(C, count);
      d.fp32_src0_i32 = 1U;
      d.scale_mode = NPU_SCALE_PER_TENSOR;
      d.src0_scale = d.dst_scale = 1.0F;
      d.input_clip_min = -0x1.fffffep127F; d.input_clip_max = 0x1.fffffep127F;
      run(NPU_COMPLEX_ACT, d);
      std::vector<float> silu(count);
      get(C, silu.data(), count);
      multiply(silu.data(), up.data() + start, gate.data() + start, count);
    }
  }

  // 高精度 RoPE 由 FP32 MAC 组成，系数属于静态模型数据。此函数只接收
  // 系数，不在硬件数值路径内调用 sin/cos。保留 Q1.15 ROPE 指令供定点模型。
  void rope_pair(float *first, float *second, const float *cosine,
                 const float *sine, std::size_t count) {
    std::vector<float> p0(count), p1(count), old_first(first, first + count);
    multiply(second, sine, p0.data(), count);
    multiply(first, sine, p1.data(), count);
    for (float &v : p0) v = -v;
    mac(old_first.data(), cosine, p0.data(), first, count);
    mac(second, cosine, p1.data(), second, count);
  }

  float dot(const float *q, const float *k, std::size_t count, float factor) {
    if (count == 0U || count > 256U) throw std::runtime_error("hardware QK width");
    std::vector<float> product(count);
    multiply(q, k, product.data(), count);
    put(A, product.data(), count);
    auto d = base(NPU_FUNC_FP32_SUM, count);
    d.src0 = tensor(A, count); d.dst = tensor(C, 1U);
    run(NPU_COMPLEX_FP32_SUM, d);
    float sum = 0.0F, result = 0.0F;
    get(C, &sum, 1U);
    multiply(&sum, &factor, &result, 1U);
    return result;
  }

  void softmax_pv(float *output, const std::vector<float> &scores,
                  const std::vector<float> &values, std::size_t visible,
                  std::size_t value_stride, std::size_t head_offset) {
    if (visible == 0U || visible > scores.size() ||
        values.size() < visible * value_stride || head_offset + 64U > value_stride)
      throw std::runtime_error("hardware online Softmax/PV dimensions");
    npu_complex_desc_t last{};
    for (std::size_t start = 0U; start < visible; start += 128U) {
      const auto count = std::min<std::size_t>(128U, visible - start);
      put(A, scores.data() + start, count);
      for (std::size_t row = 0U; row < count; ++row)
        put(B + row * 256U,
            values.data() + (start + row) * value_stride + head_offset, 64U);
      auto d = base(NPU_FUNC_ONLINE_SOFTMAX_PV, count);
      d.src0 = tensor(A, count);
      d.src1 = tensor(B, count * 64U); d.src1.row_stride_bytes = 256U;
      d.dst = tensor(STATE, NPU_ONLINE_SOFTMAX_PV_STATE_BYTES / 4U);
      d.dst.row_stride_bytes = 4U;
      d.stats_mode = start == 0U ? NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE
                               : NPU_ONLINE_SOFTMAX_PV_UPDATE;
      run(NPU_COMPLEX_ONLINE_SOFTMAX_PV, d);
      last = d;
    }
    last.stats_mode = NPU_ONLINE_SOFTMAX_PV_FINAL;
    run(NPU_COMPLEX_ONLINE_SOFTMAX_PV, last);
    get(STATE + NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET, output, 64U);
  }

 private:
  const std::size_t A, B, C, STATE;
  std::unique_ptr<npu_model_t> model_;
  std::vector<std::uint8_t> l1_;
  std::uint8_t ddr_[8]{};

  static npu_tensor_t tensor(std::size_t address, std::size_t count) {
    npu_tensor_t t{};
    t.space = NPU_SPACE_L1; t.dtype = NPU_DTYPE_INT32; t.addr = address;
    t.region_bytes = ((count + 1U) / 2U) * 8U;
    t.row_stride_bytes = static_cast<std::uint32_t>(t.region_bytes);
    t.elem_stride_bytes = 4U;
    return t;
  }
  static npu_complex_desc_t base(npu_function_t function, std::size_t count) {
    npu_complex_desc_t d{};
    d.rows = 1U; d.length = d.valid_length = static_cast<std::uint32_t>(count);
    d.function = function; d.round_mode = NPU_ROUND_NEAREST_EVEN;
    d.overflow_mode = NPU_OVERFLOW_SATURATE;
    return d;
  }
  void put(std::size_t address, const float *source, std::size_t count) {
    if (address + count * 4U > l1_.size()) throw std::runtime_error("hardware scratch bounds");
    std::memcpy(l1_.data() + address, source, count * 4U);
  }
  void get(std::size_t address, float *destination, std::size_t count) const {
    std::memcpy(destination, l1_.data() + address, count * 4U);
  }
  void run(std::uint8_t opcode, const npu_complex_desc_t &desc) {
    std::uint64_t progress = 0U;
    const auto status = npu_complex_execute(model_.get(), opcode, &desc, &progress);
    if (status != NPU_STATUS_SUCCESS)
      throw std::runtime_error("hardware floating opcode=" + std::to_string(opcode) +
          " function=" + std::to_string(desc.function) +
          " status=" + std::to_string(status));
  }
  void multiply(const float *a, const float *b, float *output, std::size_t count) {
    std::vector<float> zeros(count, 0.0F);
    mac(a, b, zeros.data(), output, count);
  }
  void mac(const float *a, const float *b, const float *c,
           float *output, std::size_t count) {
    put(A, a, count); put(B, b, count); put(C, c, count);
    auto d = base(NPU_FUNC_FP32_MAC, count);
    d.src0 = tensor(A, count); d.src1 = tensor(B, count); d.dst = tensor(C, count);
    run(NPU_COMPLEX_FP32_MAC, d);
    get(C, output, count);
  }
};
}  // namespace qwen3
#endif
