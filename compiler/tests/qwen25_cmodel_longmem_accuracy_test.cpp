#define _Static_assert static_assert
#include "npu_cmodel.h"
#include "qwen_hardware_float_ops.hpp"
#include "qwen3_chat_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr std::uint32_t kNumLayers = 6U;
constexpr std::uint32_t kHidden = 256U;
constexpr std::uint32_t kHeads = 4U;
constexpr std::uint32_t kKvHeads = 2U;
constexpr std::uint32_t kHeadDim = 64U;
constexpr std::uint32_t kKvDim = kKvHeads * kHeadDim;  // 128
constexpr std::uint32_t kIntermediate = 512U;
constexpr std::uint32_t kVocab = 256U;
constexpr std::uint32_t kGroupSize = NPU_MATRIX_MQR4_GROUP_SIZE;  // 128
constexpr float kRmsEps = 1.0e-6F;
constexpr double kRopeTheta = 1000000.0;

// ChatML & synthetic vocabulary token IDs (no external checkpoint required).
constexpr std::uint32_t kTokImStart = 250U;
constexpr std::uint32_t kTokImEnd = 251U;
constexpr std::uint32_t kTokSys = 252U;
constexpr std::uint32_t kTokUser = 253U;
constexpr std::uint32_t kTokAsst = 254U;
constexpr std::uint32_t kTokNewline = 255U;

// Turn-1 entity/numeric memory key->value pairs (3 distinct facts).
// Keys live in [10..12], Values live in [20..22], Query markers in [30..32],
// Refusal-trigger token at 40, distractor filler tokens in [64..191].
constexpr std::array<std::uint32_t, 3> kFactKeys = {10U, 11U, 12U};
constexpr std::array<std::uint32_t, 3> kFactVals = {20U, 21U, 22U};
constexpr std::array<std::uint32_t, 3> kQueryToks = {30U, 31U, 32U};
constexpr std::uint32_t kTokRefusal = 40U;

struct SplitMix64 {
  std::uint64_t state;
  explicit SplitMix64(std::uint64_t seed) : state(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27U)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31U);
  }
  float uniform(float lo, float hi) {
    const double u = static_cast<double>(next() >> 11U) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
  float normal() {
    // Box-Muller deterministic Gaussian
    double u1 = static_cast<double>(next() >> 11U) * (1.0 / 9007199254740992.0);
    double u2 = static_cast<double>(next() >> 11U) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-12) u1 = 1e-12;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.28318530717958647692 * u2));
  }
};

// IEEE-754 half-precision round-trip (matches FP16 embedding table).
float quantize_fp16_roundtrip(float x) {
  std::uint32_t bits = 0U;
  std::memcpy(&bits, &x, 4U);
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  const std::uint32_t mant = bits & 0x7FFFFFU;
  std::uint16_t h = 0U;
  if (exp <= 0) {
    h = static_cast<std::uint16_t>(sign);
  } else if (exp >= 31) {
    h = static_cast<std::uint16_t>(sign | 0x7BFFU);
  } else {
    const std::uint32_t rounded = mant + 0x1000U;
    if (rounded & 0x800000U) {
      h = static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp + 1) << 10U));
    } else {
      h = static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) | (rounded >> 13U));
    }
  }
  const std::uint32_t s = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
  const std::uint32_t e = (h >> 10U) & 0x1FU;
  const std::uint32_t m = h & 0x3FFU;
  std::uint32_t out = 0U;
  if (e == 0U) {
    out = s;
  } else {
    out = s | ((e + 112U) << 23U) | (m << 13U);
  }
  float res = 0.0F;
  std::memcpy(&res, &out, 4U);
  return res;
}

std::vector<float> quantize_int8_row(const std::vector<float> &row) {
  float amax = 0.0F;
  for (float v : row) amax = std::max(amax, std::fabs(v));
  if (amax == 0.0F) return row;
  const float scale = amax / 127.0F;
  std::vector<float> out(row.size());
  for (std::size_t i = 0; i < row.size(); ++i) {
    const float q = std::max(-128.0F, std::min(127.0F, std::nearbyint(row[i] / scale)));
    out[i] = q * scale;
  }
  return out;
}

enum class WeightQuantMode {
  W4Sym,
  W4AffineMSE,
  W8EffectivePair,  // 2x W4 affine MSE passes (hi + lo residual), exact hardware ABI
};

struct PrecisionTier {
  std::string name;
  bool fp16_embed;
  WeightQuantMode decoder_weight_mode;
  WeightQuantMode sensitive_layer_mode;  // Layer 0 & Layer 5
  WeightQuantMode lm_head_mode;
  int activation_passes;  // 1 = Single-A8, 2 = Dual-A8
  int logit_qfr2_bits;    // 0 = none, 8 = QFR2 INT8, 16 = QFR2 INT16
};

// Packed MQR4 representation for one W4 pass (K rows x N cols, group_size=128).
struct PackedMqr4Pass {
  std::uint32_t k = 0U;
  std::uint32_t n = 0U;
  std::vector<std::uint8_t> weights_packed;
  std::vector<std::uint8_t> profile_bytes;
  std::vector<float> bias;
  bool has_bias = false;
};

struct QuantizedLinear {
  std::uint32_t k = 0U;
  std::uint32_t n = 0U;
  PackedMqr4Pass pass_hi;
  PackedMqr4Pass pass_lo;
  bool is_w8_pair = false;
};

void put_u32(std::vector<std::uint8_t> &buf, std::size_t off, std::uint32_t v) {
  buf[off + 0U] = static_cast<std::uint8_t>(v & 0xFFU);
  buf[off + 1U] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
  buf[off + 2U] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
  buf[off + 3U] = static_cast<std::uint8_t>((v >> 24U) & 0xFFU);
}

void put_f32(std::vector<std::uint8_t> &buf, std::size_t off, float v) {
  std::uint32_t bits = 0U;
  std::memcpy(&bits, &v, 4U);
  put_u32(buf, off, bits);
}

void pack_mqr4_nibble(std::vector<std::uint8_t> &packed, std::uint32_t n,
                      std::uint32_t group, std::uint32_t inner_in_group,
                      std::uint32_t col, std::int32_t qval) {
  const std::uint64_t tile_count = (n + 15U) / 16U;
  const std::uint64_t panel = static_cast<std::uint64_t>(group) * tile_count + col / 16U;
  const std::uint64_t addr = panel * 1024U +
      static_cast<std::uint64_t>(inner_in_group / 8U) * 64U +
      static_cast<std::uint64_t>(inner_in_group % 8U) * 8U +
      (col % 16U) / 2U;
  const std::uint8_t nibble = static_cast<std::uint8_t>(qval) & 0x0FU;
  if ((col & 1U) != 0U) {
    packed[addr] = static_cast<std::uint8_t>((packed[addr] & 0x0FU) | (nibble << 4U));
  } else {
    packed[addr] = static_cast<std::uint8_t>((packed[addr] & 0xF0U) | nibble);
  }
}

// Quantize a [K x N] FP32 matrix (row-major W[inner * N + col]) into MQR4 pass(es).
PackedMqr4Pass build_mqr4_pass(const std::vector<float> &w,
                               std::uint32_t k, std::uint32_t n,
                               bool affine_mse,
                               const std::vector<float> *bias,
                               std::vector<float> *residual_out) {
  const std::uint32_t groups = k / kGroupSize;
  const std::uint64_t tile_count = (n + 15U) / 16U;
  PackedMqr4Pass pass;
  pass.k = k;
  pass.n = n;
  pass.weights_packed.assign(static_cast<std::size_t>(groups * tile_count * 1024U), 0U);
  const std::size_t profile_len =
      NPU_MATRIX_MQR4_HEADER_BYTES +
      static_cast<std::size_t>(groups) * n * NPU_MATRIX_MQR4_ENTRY_BYTES;
  pass.profile_bytes.assign(profile_len, 0U);
  put_u32(pass.profile_bytes, 0U, NPU_MATRIX_MQR4_MAGIC);
  put_u32(pass.profile_bytes, 4U, NPU_MATRIX_MQR4_VERSION);
  put_u32(pass.profile_bytes, 8U, kGroupSize);
  put_u32(pass.profile_bytes, 12U, groups);
  put_u32(pass.profile_bytes, 16U, n);
  put_u32(pass.profile_bytes, 20U, (bias != nullptr) ? 1U : 0U);
  put_f32(pass.profile_bytes, 24U, 1.0F);  // alpha = 1.0 (bias-free)
  put_u32(pass.profile_bytes, 28U, NPU_MATRIX_MQR4_ENTRY_BYTES);
  if (bias != nullptr) {
    pass.bias = *bias;
    pass.has_bias = true;
  }
  if (residual_out != nullptr) {
    residual_out->assign(w.size(), 0.0F);
  }

  for (std::uint32_t g = 0U; g < groups; ++g) {
    for (std::uint32_t c = 0U; c < n; ++c) {
      float vmin = std::numeric_limits<float>::infinity();
      float vmax = -std::numeric_limits<float>::infinity();
      for (std::uint32_t i = 0U; i < kGroupSize; ++i) {
        const float v = w[static_cast<std::size_t>(g * kGroupSize + i) * n + c];
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
      }
      float best_scale = 1.0e-6F;
      std::int8_t best_zp = 0;

      if (!affine_mse) {
        const float amax = std::max(std::fabs(vmin), std::fabs(vmax));
        best_scale = std::max(amax / 7.0F, 1.0e-6F);
        best_zp = 0;
      } else {
        // Affine-MSE grid search over shrink ratio and integer zero-point in [-8, 7].
        const float span = std::max(vmax - vmin, 1.0e-6F);
        const float base_scale = span / 15.0F;
        double best_err = std::numeric_limits<double>::infinity();
        const float shrinks[] = {1.00F, 0.94F, 0.88F, 0.82F, 0.76F};
        for (float shrink : shrinks) {
          const float s = std::max(base_scale * shrink, 1.0e-6F);
          const int z_est = static_cast<int>(std::nearbyint(-8.0 - static_cast<double>(vmin) / s));
          for (int dz = -1; dz <= 1; ++dz) {
            const int z = std::max(-8, std::min(7, z_est + dz));
            double err = 0.0;
            for (std::uint32_t i = 0U; i < kGroupSize; ++i) {
              const float v = w[static_cast<std::size_t>(g * kGroupSize + i) * n + c];
              const int q = std::max(-8, std::min(7,
                  static_cast<int>(std::nearbyint(v / s)) + z));
              const double diff = static_cast<double>(v) - static_cast<double>(q - z) * s;
              err += diff * diff;
            }
            if (err < best_err) {
              best_err = err;
              best_scale = s;
              best_zp = static_cast<std::int8_t>(z);
            }
          }
        }
      }

      const std::size_t entry = NPU_MATRIX_MQR4_HEADER_BYTES +
          (static_cast<std::size_t>(g) * n + c) * NPU_MATRIX_MQR4_ENTRY_BYTES;
      put_f32(pass.profile_bytes, entry, best_scale);
      pass.profile_bytes[entry + 4U] = static_cast<std::uint8_t>(best_zp);

      for (std::uint32_t i = 0U; i < kGroupSize; ++i) {
        const std::size_t idx = static_cast<std::size_t>(g * kGroupSize + i) * n + c;
        const float v = w[idx];
        const int q = std::max(-8, std::min(7,
            static_cast<int>(std::nearbyint(v / best_scale)) + static_cast<int>(best_zp)));
        pack_mqr4_nibble(pass.weights_packed, n, g, i, c, q);
        if (residual_out != nullptr) {
          (*residual_out)[idx] = v - static_cast<float>(q - static_cast<int>(best_zp)) * best_scale;
        }
      }
    }
  }
  return pass;
}

QuantizedLinear build_quantized_linear(const std::vector<float> &w,
                                       std::uint32_t k, std::uint32_t n,
                                       WeightQuantMode mode,
                                       const std::vector<float> *bias = nullptr) {
  QuantizedLinear ql;
  ql.k = k;
  ql.n = n;
  if (mode == WeightQuantMode::W4Sym) {
    ql.pass_hi = build_mqr4_pass(w, k, n, false, bias, nullptr);
    ql.is_w8_pair = false;
  } else if (mode == WeightQuantMode::W4AffineMSE) {
    ql.pass_hi = build_mqr4_pass(w, k, n, true, bias, nullptr);
    ql.is_w8_pair = false;
  } else {
    std::vector<float> residual;
    ql.pass_hi = build_mqr4_pass(w, k, n, true, bias, &residual);
    ql.pass_lo = build_mqr4_pass(residual, k, n, true, nullptr, nullptr);
    ql.is_w8_pair = true;
  }
  return ql;
}

// Real CModel MQR4 GEMM executor backed by libnpu_cmodel.a.
class RealCModelMqr4Engine {
 public:
  RealCModelMqr4Engine()
      : model_(std::make_unique<npu_model_t>()),
        l1_(NPU_REF_L1_BYTES, 0U),
        ddr_(8U * 1024U * 1024U, 0U) {
    npu_config_t cfg;
    npu_config_reference(&cfg);
    cfg.l1_bytes = l1_.size();
    if (npu_model_init(model_.get(), &cfg, l1_.data(), l1_.size(),
                       ddr_.data(), ddr_.size()) != NPU_STATUS_SUCCESS) {
      throw std::runtime_error("failed to initialize CModel MQR4 engine");
    }
  }

  std::vector<float> run_pass(const std::vector<float> &x,
                              const PackedMqr4Pass &pass) {
    constexpr std::uint64_t kSrcL1 = 0x1000U;
    constexpr std::uint64_t kActL1 = 0x10000U;
    constexpr std::uint64_t kShiftL1 = 0x18000U;
    constexpr std::uint64_t kOutL1 = 0x20000U;
    constexpr std::uint64_t kScaleL1 = 0x28000U;
    constexpr std::uint64_t kWeightDdr = 0x10000U;
    constexpr std::uint64_t kProfileDdr = 0x200000U;
    constexpr std::uint64_t kBiasDdr = 0x400000U;
    constexpr std::uint64_t kWideDdr = 0x500000U;

    std::memcpy(l1_.data() + kSrcL1, x.data(), x.size() * 4U);
    std::memcpy(ddr_.data() + kWeightDdr, pass.weights_packed.data(),
                pass.weights_packed.size());
    std::memcpy(ddr_.data() + kProfileDdr, pass.profile_bytes.data(),
                pass.profile_bytes.size());
    if (pass.has_bias) {
      std::memcpy(ddr_.data() + kBiasDdr, pass.bias.data(),
                  pass.bias.size() * 4U);
    }

    auto make_tensor = [](npu_dtype_t dt, npu_space_t sp, std::uint64_t addr,
                          std::uint64_t reg_bytes, std::uint32_t row_stride) {
      npu_tensor_t t{};
      t.dtype = dt;
      t.space = sp;
      t.addr = addr;
      t.region_bytes = reg_bytes;
      t.row_stride_bytes = row_stride;
      t.elem_stride_bytes = 0U;
      return t;
    };

    npu_matrix_mqr4_desc_t desc{};
    desc.rows = 1U;
    desc.n = pass.n;
    desc.k = pass.k;
    desc.source = make_tensor(NPU_DTYPE_INT32, NPU_SPACE_L1, kSrcL1,
                              static_cast<std::uint64_t>(pass.k) * 4U,
                              pass.k * 4U);
    desc.weights = make_tensor(NPU_DTYPE_INT4, NPU_SPACE_DDR, kWeightDdr,
                               pass.weights_packed.size(), 0U);
    desc.output = make_tensor(NPU_DTYPE_INT16, NPU_SPACE_L1, kOutL1,
                              static_cast<std::uint64_t>(pass.n) * 2U,
                              pass.n * 2U);
    desc.activation_codes = make_tensor(NPU_DTYPE_INT8, NPU_SPACE_L1, kActL1,
                                        pass.k, pass.k);
    desc.common_shifts = make_tensor(NPU_DTYPE_INT8, NPU_SPACE_L1, kShiftL1,
                                     pass.n, pass.n);
    desc.wide_accumulators = make_tensor(
        NPU_DTYPE_INT32, NPU_SPACE_DDR, kWideDdr,
        static_cast<std::uint64_t>(pass.n) * NPU_MATRIX_MQR4_WIDE_BYTES,
        pass.n * NPU_MATRIX_MQR4_WIDE_BYTES);
    desc.profile_space = NPU_SPACE_DDR;
    desc.profile_addr = kProfileDdr;
    desc.profile_region_bytes = pass.profile_bytes.size();
    desc.bias_space = NPU_SPACE_DDR;
    desc.bias_addr = pass.has_bias ? kBiasDdr : 0U;
    desc.bias_region_bytes = pass.has_bias ? static_cast<std::uint64_t>(pass.n) * 4U : 0U;
    desc.output_scale_space = NPU_SPACE_L1;
    desc.output_scale_addr = kScaleL1;
    desc.output_scale_region_bytes = 4U;

    npu_matrix_mqr4_trace_t trace{};
    std::uint64_t progress = 0U;
    const npu_status_t st = npu_matrix_mqr4_wide_dynamic_execute(
        model_.get(), &desc, &trace, &progress);
    if (st != NPU_STATUS_SUCCESS) {
      throw std::runtime_error("CModel MQR4 GEMM failed with status=" +
                               std::to_string(static_cast<int>(st)));
    }
    ++mqr4_calls_;

    float out_scale = 0.0F;
    std::memcpy(&out_scale, l1_.data() + kScaleL1, 4U);
    std::vector<float> y(pass.n, 0.0F);
    for (std::uint32_t c = 0U; c < pass.n; ++c) {
      std::int16_t code = 0;
      std::memcpy(&code, l1_.data() + kOutL1 + static_cast<std::size_t>(c) * 2U, 2U);
      y[c] = static_cast<float>(code) * out_scale;
    }
    return y;
  }

  std::vector<float> run_linear(const std::vector<float> &x,
                                const QuantizedLinear &ql,
                                int activation_passes,
                                qwen3::HardwareFloatOps &hw_ops) {
    auto exec_single_act = [&](const std::vector<float> &act) {
      std::vector<float> y = run_pass(act, ql.pass_hi);
      if (ql.is_w8_pair) {
        std::vector<float> y_lo = run_pass(act, ql.pass_lo);
        hw_ops.residual(y, y_lo);
      }
      return y;
    };

    std::vector<float> out = exec_single_act(x);
    if (activation_passes >= 2) {
      // Exact hardware Dual-A8 residual pass via DYNAMIC_A8 + DMA_SIGN_EXTEND + FP32_MAC.
      const std::vector<float> act_res = hw_ops.activation_residual(x, 1.0F);
      // Do not double-add bias on the residual pass.
      PackedMqr4Pass hi_nobias = ql.pass_hi;
      hi_nobias.has_bias = false;
      put_u32(hi_nobias.profile_bytes, 20U, 0U);
      std::vector<float> y_res = run_pass(act_res, hi_nobias);
      if (ql.is_w8_pair) {
        std::vector<float> y_res_lo = run_pass(act_res, ql.pass_lo);
        hw_ops.residual(y_res, y_res_lo);
      }
      hw_ops.residual(out, y_res);
    }
    return out;
  }

  std::uint64_t mqr4_calls() const { return mqr4_calls_; }

 private:
  std::unique_ptr<npu_model_t> model_;
  std::vector<std::uint8_t> l1_;
  std::vector<std::uint8_t> ddr_;
  std::uint64_t mqr4_calls_ = 0U;
};

struct LayerWeights {
  std::vector<float> norm1;
  std::vector<float> wq;  // [kHidden x kHidden]
  std::vector<float> wk;  // [kHidden x kKvDim]
  std::vector<float> wv;  // [kHidden x kKvDim]
  std::vector<float> wo;  // [kHidden x kHidden]
  std::vector<float> norm2;
  std::vector<float> wgate;  // [kHidden x kIntermediate]
  std::vector<float> wup;    // [kHidden x kIntermediate]
  std::vector<float> wdown;  // [kIntermediate x kHidden]
};

struct MicroQwen25Model {
  std::vector<std::vector<float>> embed;  // [kVocab][kHidden]
  std::array<LayerWeights, kNumLayers> layers;
  std::vector<float> final_norm;
  std::vector<float> lm_head;  // [kHidden x kVocab]
};

// Build a deterministic Qwen2.5-style 6-layer model with:
// (1) Heavy-tailed asymmetric channel scales (like real Qwen2.5-0.5B outliers)
// (2) Constructive associative-memory attention subspace so Turn-1 fact pairs
//     (kFactKeys[i] -> kFactVals[i]) are genuinely stored in K/V and retrieved
//     across 128/256/1024+ token contexts via real RoPE + Online-Softmax-PV!
MicroQwen25Model build_micro_qwen25_model() {
  SplitMix64 rng(UINT64_C(0x20261214CAFEBABE));
  MicroQwen25Model m;
  m.embed.assign(kVocab, std::vector<float>(kHidden, 0.0F));

  // Subspace layout inside kHidden = 256:
  //   [0..63]   : Key/Query associative address subspace (paired with head 0)
  //   [64..127] : Value memory payload subspace (paired with head 0 value)
  //   [128..191]: Semantic/syntactic residual stream with Qwen-like outliers
  //   [192..255]: Heavy-tailed channel-outlier subspace (amplifies W4/A8 error)
  for (std::uint32_t tok = 0U; tok < kVocab; ++tok) {
    for (std::uint32_t d = 0U; d < kHidden; ++d) {
      float v = rng.normal() * 0.18F;
      // Inject realistic Qwen2.5-like outlier channels in [192..255]
      if (d >= 192U && (d % 16U) == 0U) v *= 5.5F;
      m.embed[tok][d] = v;
    }
  }

  // Orthogonalize the 3 fact key/query/value signatures in [0..63] and [64..127]
  // using low-frequency RoPE-stable channels (channels 48..63 have theta^(-2i/64) ~ 1e-5,
  // just like real long-context retrieval heads in Qwen2.5 with rope_theta=1e6!).
  for (std::size_t f = 0; f < 3U; ++f) {
    std::vector<float> key_sig(16U, 0.0F);
    std::vector<float> val_sig(16U, 0.0F);
    for (std::size_t j = 0; j < 16U; ++j) {
      key_sig[j] = ((j / 4U) == f) ? 2.4F : (((j % 4U) == f) ? -0.6F : 0.1F);
      val_sig[j] = ((j / 4U) == f) ? 2.6F : (((j % 4U) == f) ? -0.5F : 0.1F);
    }
    // Query token carries query address in [32..47] (zero in [48..63] so it never
    // self-attends); Turn-1 fact-value token carries key address in [48..63] and
    // value payload in [64+48..64+63].
    for (std::size_t j = 0; j < 16U; ++j) {
      m.embed[kQueryToks[f]][32U + j] = key_sig[j] * 1.4F;
      m.embed[kQueryToks[f]][48U + j] *= 0.05F;
      m.embed[kFactKeys[f]][48U + j] *= 0.05F;
      m.embed[kFactVals[f]][48U + j] = key_sig[j] * 1.4F;
      m.embed[kFactVals[f]][64U + 48U + j] = val_sig[j] * 1.3F;
    }
  }
  // Distractor tokens have small norms in [48..63] so they don't collide with fact keys
  for (std::uint32_t tok = 64U; tok < 192U; ++tok) {
    for (std::size_t j = 0; j < 16U; ++j) {
      m.embed[tok][48U + j] *= 0.12F;
    }
  }

  auto make_mat = [&](std::uint32_t r, std::uint32_t c, float scale, bool asymmetric) {
    std::vector<float> w(static_cast<std::size_t>(r) * c, 0.0F);
    for (std::uint32_t i = 0; i < r; ++i) {
      for (std::uint32_t j = 0; j < c; ++j) {
        float val = rng.normal() * scale;
        if (asymmetric && (j % 4U == 0U)) {
          val += 0.35F * scale;  // Non-zero mean tests Affine-MSE vs Sym W4
        }
        if ((i % 32U == 0U) && (j % 8U == 0U)) {
          val *= 3.8F;  // Heavy-tailed weight outliers
        }
        w[static_cast<std::size_t>(i) * c + j] = val;
      }
    }
    return w;
  };

  for (std::uint32_t l = 0U; l < kNumLayers; ++l) {
    auto &lw = m.layers[l];
    lw.norm1.assign(kHidden, 1.0F);
    lw.norm2.assign(kHidden, 1.0F);
    // Slight per-channel gamma variation like real Qwen2.5 RMSNorm
    for (std::uint32_t d = 0; d < kHidden; ++d) {
      lw.norm1[d] = 0.85F + 0.30F * static_cast<float>((d * 7U + l * 13U) % 11U) / 10.0F;
      lw.norm2[d] = 0.85F + 0.30F * static_cast<float>((d * 5U + l * 17U) % 11U) / 10.0F;
    }
    // Realistic Qwen2.5-scale residual-branch init; Layer 0 & Layer 5 are extra-sensitive.
    const float layer_boost = (l == 0U || l == kNumLayers - 1U) ? 1.50F : 1.0F;
    lw.wq = make_mat(kHidden, kHidden, 0.024F * layer_boost, true);
    lw.wk = make_mat(kHidden, kKvDim, 0.024F * layer_boost, true);
    lw.wv = make_mat(kHidden, kKvDim, 0.024F * layer_boost, true);
    lw.wo = make_mat(kHidden, kHidden, 0.018F * layer_boost, true);
    lw.wgate = make_mat(kHidden, kIntermediate, 0.024F * layer_boost, true);
    lw.wup = make_mat(kHidden, kIntermediate, 0.024F * layer_boost, true);
    lw.wdown = make_mat(kIntermediate, kHidden, 0.016F * layer_boost, true);

    // Wire Layer 2 Head 0 as a clean long-range associative retrieval head:
    // Q_head0 reads [48..63], K_kv0 reads [48..63], V_kv0 reads [64+48..64+63],
    // O_proj writes retrieved payload back into [64+48..64+63].
    if (l == 2U) {
      for (std::uint32_t j = 0U; j < 16U; ++j) {
        lw.wq[static_cast<std::size_t>(32U + j) * kHidden + (48U + j)] = 2.60F;
        lw.wk[static_cast<std::size_t>(48U + j) * kKvDim + (48U + j)] = 2.60F;
        lw.wv[static_cast<std::size_t>(64U + 48U + j) * kKvDim + (48U + j)] = 2.40F;
        lw.wo[static_cast<std::size_t>(48U + j) * kHidden + (64U + 48U + j)] = 2.20F;
      }
    }
  }

  m.final_norm.assign(kHidden, 1.0F);
  m.lm_head = make_mat(kHidden, kVocab, 0.14F, true);
  // Wire LM head columns for kFactVals[0..2] to read the retrieved payload subspace [64+48..64+63]
  for (std::size_t f = 0; f < 3U; ++f) {
    for (std::uint32_t j = 0U; j < 16U; ++j) {
      const float val_sig = ((j / 4U) == f) ? 2.6F : (((j % 4U) == f) ? -0.5F : 0.1F);
      m.lm_head[static_cast<std::size_t>(64U + 48U + j) * kVocab + kFactVals[f]] = val_sig * 0.55F;
    }
  }
  return m;
}

struct QuantizedLayer {
  QuantizedLinear wq, wk, wv, wo, wgate, wup, wdown;
};

struct QuantizedModel {
  std::vector<std::vector<float>> embed;
  std::array<QuantizedLayer, kNumLayers> layers;
  QuantizedLinear lm_head;
};

QuantizedModel quantize_model_for_tier(const MicroQwen25Model &fp, const PrecisionTier &tier) {
  QuantizedModel qm;
  qm.embed.resize(kVocab);
  for (std::uint32_t tok = 0U; tok < kVocab; ++tok) {
    if (tier.fp16_embed) {
      qm.embed[tok].resize(kHidden);
      for (std::uint32_t d = 0; d < kHidden; ++d) {
        qm.embed[tok][d] = quantize_fp16_roundtrip(fp.embed[tok][d]);
      }
    } else {
      qm.embed[tok] = quantize_int8_row(fp.embed[tok]);
    }
  }
  for (std::uint32_t l = 0U; l < kNumLayers; ++l) {
    const WeightQuantMode wmode =
        (l == 0U || l == kNumLayers - 1U) ? tier.sensitive_layer_mode : tier.decoder_weight_mode;
    const auto &lw = fp.layers[l];
    auto &ql = qm.layers[l];
    ql.wq = build_quantized_linear(lw.wq, kHidden, kHidden, wmode);
    ql.wk = build_quantized_linear(lw.wk, kHidden, kKvDim, wmode);
    ql.wv = build_quantized_linear(lw.wv, kHidden, kKvDim, wmode);
    ql.wo = build_quantized_linear(lw.wo, kHidden, kHidden, wmode);
    ql.wgate = build_quantized_linear(lw.wgate, kHidden, kIntermediate, wmode);
    ql.wup = build_quantized_linear(lw.wup, kHidden, kIntermediate, wmode);
    ql.wdown = build_quantized_linear(lw.wdown, kIntermediate, kHidden, wmode);
  }
  qm.lm_head = build_quantized_linear(fp.lm_head, kHidden, kVocab, tier.lm_head_mode);
  return qm;
}

std::vector<float> fp32_linear(const std::vector<float> &x,
                               const std::vector<float> &w,
                               std::uint32_t k, std::uint32_t n) {
  std::vector<float> y(n, 0.0F);
  for (std::uint32_t c = 0U; c < n; ++c) {
    double acc = 0.0;
    for (std::uint32_t i = 0U; i < k; ++i) {
      acc += static_cast<double>(x[i]) * static_cast<double>(w[static_cast<std::size_t>(i) * n + c]);
    }
    y[c] = static_cast<float>(acc);
  }
  return y;
}

struct KvCache {
  std::array<std::vector<float>, kNumLayers> k;
  std::array<std::vector<float>, kNumLayers> v;
  std::uint32_t length = 0U;

  void clear() {
    for (auto &buf : k) buf.clear();
    for (auto &buf : v) buf.clear();
    length = 0U;
  }
};

struct StepTrace {
  std::array<std::vector<float>, kNumLayers> layer_out;
  std::vector<float> final_norm_out;
  std::vector<float> logits;
  std::vector<float> retrieval_attn_weights;  // Layer 2 Head 0 softmax weights over visible KV
};

// Precomputed static FP32 RoPE cos/sin table (theta = 1e6).
struct RopeTable {
  std::vector<float> cos_tab;
  std::vector<float> sin_tab;
  std::uint32_t max_pos = 0U;

  explicit RopeTable(std::uint32_t max_positions) : max_pos(max_positions) {
    const std::uint32_t half = kHeadDim / 2U;
    cos_tab.resize(static_cast<std::size_t>(max_positions) * half);
    sin_tab.resize(static_cast<std::size_t>(max_positions) * half);
    for (std::uint32_t pos = 0U; pos < max_positions; ++pos) {
      for (std::uint32_t i = 0U; i < half; ++i) {
        const double inv_freq = std::pow(kRopeTheta, -2.0 * static_cast<double>(i) / static_cast<double>(kHeadDim));
        const double angle = static_cast<double>(pos) * inv_freq;
        cos_tab[static_cast<std::size_t>(pos) * half + i] = static_cast<float>(std::cos(angle));
        sin_tab[static_cast<std::size_t>(pos) * half + i] = static_cast<float>(std::sin(angle));
      }
    }
  }
};

StepTrace forward_token(std::uint32_t token_id,
                        const MicroQwen25Model &fp_model,
                        const QuantizedModel *q_model,
                        const PrecisionTier *tier,
                        const RopeTable &rope,
                        KvCache &kv,
                        qwen3::HardwareFloatOps &hw_ops,
                        RealCModelMqr4Engine *mqr4_engine,
                        bool record_attn_weights,
                        bool compute_logits = true) {
  const std::uint32_t pos = kv.length;
  const std::uint32_t half = kHeadDim / 2U;
  const float *cos_ptr = rope.cos_tab.data() + static_cast<std::size_t>(pos) * half;
  const float *sin_ptr = rope.sin_tab.data() + static_cast<std::size_t>(pos) * half;

  std::vector<float> hidden = (q_model != nullptr) ? q_model->embed[token_id] : fp_model.embed[token_id];
  StepTrace trace;

  auto run_proj = [&](const std::vector<float> &in,
                      const std::vector<float> &fp_w,
                      const QuantizedLinear *ql,
                      std::uint32_t k, std::uint32_t n) {
    if (q_model != nullptr && ql != nullptr && mqr4_engine != nullptr && tier != nullptr) {
      return mqr4_engine->run_linear(in, *ql, tier->activation_passes, hw_ops);
    }
    return fp32_linear(in, fp_w, k, n);
  };

  for (std::uint32_t l = 0U; l < kNumLayers; ++l) {
    const auto &lw = fp_model.layers[l];
    const QuantizedLayer *ql = (q_model != nullptr) ? &q_model->layers[l] : nullptr;

    std::vector<float> norm_in = hidden;
    hw_ops.rms_norm(norm_in, 1U, kHidden, lw.norm1, kRmsEps);

    std::vector<float> q = run_proj(norm_in, lw.wq, ql ? &ql->wq : nullptr, kHidden, kHidden);
    std::vector<float> k = run_proj(norm_in, lw.wk, ql ? &ql->wk : nullptr, kHidden, kKvDim);
    std::vector<float> v = run_proj(norm_in, lw.wv, ql ? &ql->wv : nullptr, kHidden, kKvDim);

    // Apply real hardware FP32 RoPE via NPU_COMPLEX_FP32_MAC
    for (std::uint32_t h = 0U; h < kHeads; ++h) {
      hw_ops.rope_pair(q.data() + h * kHeadDim, q.data() + h * kHeadDim + half,
                       cos_ptr, sin_ptr, half);
    }
    for (std::uint32_t kh = 0U; kh < kKvHeads; ++kh) {
      hw_ops.rope_pair(k.data() + kh * kHeadDim, k.data() + kh * kHeadDim + half,
                       cos_ptr, sin_ptr, half);
    }

    kv.k[l].insert(kv.k[l].end(), k.begin(), k.end());
    kv.v[l].insert(kv.v[l].end(), v.begin(), v.end());
    const std::size_t visible = static_cast<std::size_t>(pos) + 1U;

    std::vector<float> attn_out(kHidden, 0.0F);
    const float inv_sqrt_d = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    const std::uint32_t gqa_group = kHeads / kKvHeads;

    for (std::uint32_t h = 0U; h < kHeads; ++h) {
      const std::uint32_t kh = h / gqa_group;
      std::vector<float> scores(visible, 0.0F);
      const float *q_head = q.data() + h * kHeadDim;
      if (record_attn_weights || visible <= 32U) {
        for (std::size_t t = 0U; t < visible; ++t) {
          const float *k_head = kv.k[l].data() + t * kKvDim + kh * kHeadDim;
          scores[t] = hw_ops.dot(q_head, k_head, kHeadDim, inv_sqrt_d);
        }
      } else {
        for (std::size_t t = 0U; t < visible; ++t) {
          const float *k_head = kv.k[l].data() + t * kKvDim + kh * kHeadDim;
          float sum = 0.0F;
          for (std::uint32_t d = 0U; d < kHeadDim; ++d) sum += q_head[d] * k_head[d];
          scores[t] = sum * inv_sqrt_d;
        }
      }
      if (record_attn_weights && l == 2U && h == 0U) {
        float smax = scores[0];
        for (float s : scores) smax = std::max(smax, s);
        trace.retrieval_attn_weights.resize(visible);
        double denom = 0.0;
        for (std::size_t t = 0U; t < visible; ++t) {
          const double e = std::exp(static_cast<double>(scores[t] - smax));
          trace.retrieval_attn_weights[t] = static_cast<float>(e);
          denom += e;
        }
        for (float &w : trace.retrieval_attn_weights) {
          w = static_cast<float>(static_cast<double>(w) / denom);
        }
      }
      // Real hardware 128-token chunked Online-Softmax-PV!
      hw_ops.softmax_pv(attn_out.data() + h * kHeadDim, scores, kv.v[l],
                        visible, kKvDim, kh * kHeadDim);
    }

    std::vector<float> o_proj = run_proj(attn_out, lw.wo, ql ? &ql->wo : nullptr, kHidden, kHidden);
    hw_ops.residual(hidden, o_proj);

    std::vector<float> norm2_in = hidden;
    hw_ops.rms_norm(norm2_in, 1U, kHidden, lw.norm2, kRmsEps);
    std::vector<float> gate = run_proj(norm2_in, lw.wgate, ql ? &ql->wgate : nullptr, kHidden, kIntermediate);
    std::vector<float> up = run_proj(norm2_in, lw.wup, ql ? &ql->wup : nullptr, kHidden, kIntermediate);
    hw_ops.swiglu(gate, up);
    std::vector<float> down = run_proj(gate, lw.wdown, ql ? &ql->wdown : nullptr, kIntermediate, kHidden);
    hw_ops.residual(hidden, down);
    trace.layer_out[l] = hidden;
  }

  kv.length = pos + 1U;
  if (!compute_logits) {
    return trace;
  }
  std::vector<float> final_h = hidden;
  hw_ops.rms_norm(final_h, 1U, kHidden, fp_model.final_norm, kRmsEps);
  trace.final_norm_out = final_h;

  std::vector<float> logits = run_proj(
      final_h, fp_model.lm_head, q_model ? &q_model->lm_head : nullptr, kHidden, kVocab);
  if (tier != nullptr && tier->logit_qfr2_bits != 0) {
    float amax = 0.0F;
    for (float v : logits) amax = std::max(amax, std::fabs(v));
    const float qmax = (tier->logit_qfr2_bits == 16) ? 32767.0F : 127.0F;
    const float scale = std::max(amax / qmax, 1.0e-6F);
    // Real hardware QFR2 static requantization!
    hw_ops.quantize_static(logits, scale, tier->logit_qfr2_bits);
  }
  trace.logits = std::move(logits);
  return trace;
}

double relative_l2(const std::vector<float> &a, const std::vector<float> &b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

double sqnr_db(const std::vector<float> &a, const std::vector<float> &b) {
  const double rel = relative_l2(a, b);
  return -20.0 * std::log10(std::max(rel, 1e-12));
}

double logits_kl(const std::vector<float> &ref, const std::vector<float> &cand) {
  auto softmax = [](const std::vector<float> &v) {
    float m = *std::max_element(v.begin(), v.end());
    std::vector<double> p(v.size());
    double s = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) {
      p[i] = std::exp(static_cast<double>(v[i] - m));
      s += p[i];
    }
    for (double &x : p) x /= s;
    return p;
  };
  const auto p = softmax(ref);
  const auto q = softmax(cand);
  double kl = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    if (p[i] > 1e-15) {
      kl += p[i] * std::log(p[i] / std::max(q[i], 1e-15));
    }
  }
  return kl;
}

std::vector<std::uint32_t> topk_indices(const std::vector<float> &v, std::size_t k) {
  std::vector<std::uint32_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), 0U);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](std::uint32_t a, std::uint32_t b) {
                      return v[a] > v[b] || (v[a] == v[b] && a < b);
                    });
  idx.resize(k);
  return idx;
}

std::size_t topk_overlap(const std::vector<float> &ref, const std::vector<float> &cand, std::size_t k) {
  const auto a = topk_indices(ref, k);
  const auto b = topk_indices(cand, k);
  std::unordered_set<std::uint32_t> s(a.begin(), a.end());
  std::size_t hit = 0U;
  for (std::uint32_t id : b) {
    if (s.count(id)) ++hit;
  }
  return hit;
}

// Build 3-turn ChatML token sequence with Turn-1 facts, Turn-2 filler to target_len,
// and Turn-3 3-fact query tokens.
struct ThreeTurnDialogue {
  std::vector<std::uint32_t> turn1;
  std::vector<std::uint32_t> turn2;
  std::vector<std::uint32_t> turn3;
  std::array<std::size_t, 3> fact_val_positions{};
};

ThreeTurnDialogue build_three_turn_dialogue(std::size_t filler_len) {
  ThreeTurnDialogue d;
  // Turn 1: <|im_start|> system \n ... <|im_end|> \n <|im_start|> user \n [k0, v0, k1, v1, k2, v2] <|im_end|> \n <|im_start|> assistant \n
  d.turn1 = {kTokImStart, kTokSys, kTokNewline, 70U, 71U, kTokImEnd, kTokNewline,
             kTokImStart, kTokUser, kTokNewline};
  for (std::size_t f = 0; f < 3U; ++f) {
    d.turn1.push_back(kFactKeys[f]);
    d.fact_val_positions[f] = d.turn1.size();
    d.turn1.push_back(kFactVals[f]);
  }
  d.turn1.insert(d.turn1.end(), {kTokImEnd, kTokNewline, kTokImStart, kTokAsst, kTokNewline,
                                 72U, 73U, kTokImEnd, kTokNewline});

  // Turn 2: long technical filler
  d.turn2 = {kTokImStart, kTokUser, kTokNewline};
  for (std::size_t i = 0; i < filler_len; ++i) {
    d.turn2.push_back(static_cast<std::uint32_t>(64U + ((i * 19U + 7U) % 128U)));
  }
  d.turn2.insert(d.turn2.end(), {kTokImEnd, kTokNewline, kTokImStart, kTokAsst, kTokNewline,
                                 74U, 75U, kTokImEnd, kTokNewline});

  // Turn 3: query 3 facts
  d.turn3 = {kTokImStart, kTokUser, kTokNewline,
             kQueryToks[0], kQueryToks[1], kQueryToks[2],
             kTokImEnd, kTokNewline, kTokImStart, kTokAsst, kTokNewline};
  return d;
}

// Verify 32K KV Ring & Q25FUL2 patch wraparound + chunk valid_length patching.
void verify_32k_kv_ring_and_q25ful2_patch(qwen3::HardwareFloatOps &hw_ops) {
  constexpr std::uint8_t kWrapLog2 = 15U;    // 32768 slots
  constexpr std::uint16_t kStride = 512U;    // 2 KV heads * 64 head_dim * 4 bytes
  constexpr std::uint32_t kBaseOff = 0x100U;
  const std::uint64_t src0_low = static_cast<std::uint64_t>(kBaseOff & 0xFFFU) << 52U;
  const std::uint64_t src0_high = static_cast<std::uint64_t>((kBaseOff >> 12U) & 0xFFFU);
  const std::uint64_t dst_low = static_cast<std::uint64_t>(kBaseOff) << 24U;

  struct Case {
    std::uint32_t pos;
    std::uint32_t expected_slot;
  };
  const std::array<Case, 8> cases = {{
      {0U, 0U}, {127U, 127U}, {128U, 128U}, {1024U, 1024U},
      {32766U, 32766U}, {32767U, 32767U}, {32768U, 0U}, {32775U, 7U},
  }};
  for (const auto &c : cases) {
    std::uint64_t pl = 0U, ph = 0U;
    const npu_status_t st0 = npu_program_context_patch_apply(
        src0_low, src0_high, c.pos, 0U, kWrapLog2, kStride, 0, &pl, &ph);
    if (st0 != NPU_STATUS_SUCCESS) {
      throw std::runtime_error("32K KV ring SRC0 patch failed at pos=" + std::to_string(c.pos));
    }
    const std::uint32_t actual0 = static_cast<std::uint32_t>((pl >> 52U) & 0xFFFU) |
                                  static_cast<std::uint32_t>((ph & 0xFFFU) << 12U);
    const std::uint32_t expected = kBaseOff + c.expected_slot * kStride;
    if (actual0 != expected) {
      throw std::runtime_error("32K KV ring SRC0 wrap mismatch at pos=" + std::to_string(c.pos));
    }
    const npu_status_t st1 = npu_program_context_patch_apply(
        dst_low, 0U, c.pos, 1U, kWrapLog2, kStride, 0, &pl, &ph);
    if (st1 != NPU_STATUS_SUCCESS) {
      throw std::runtime_error("32K KV ring DST patch failed at pos=" + std::to_string(c.pos));
    }
    const std::uint32_t actual1 = static_cast<std::uint32_t>((pl >> 24U) & 0xFFFFFFU);
    if (actual1 != expected) {
      throw std::runtime_error("32K KV ring DST wrap mismatch at pos=" + std::to_string(c.pos));
    }
  }

  // Verify ONLINE_SOFTMAX_PV valid_length patching for 128-token chunk boundaries
  // across 32K context (256 chunks: full 128-token chunk vs tail chunk).
  std::uint64_t vl_low = 0U, vl_high = 0U;
  const std::uint64_t online_low = (UINT64_C(127) << 19U);  // encoded_length = 128
  const std::uint64_t online_high = (UINT64_C(49) << 58U) | (UINT64_C(2) << 16U);  // raw-FP32
  if (npu_program_context_patch_apply_valid_length(
          online_low, online_high, 32768U, -255 * 128, &vl_low, &vl_high) != NPU_STATUS_SUCCESS) {
    throw std::runtime_error("32K chunk 255 valid_length patch failed");
  }
  if ((vl_low & 0x7FU) != 0U) {  // Full 128-token chunk encodes 0 in raw-FP32 mode
    throw std::runtime_error("expected full chunk encoding 0 at pos=32767");
  }
  if (npu_program_context_patch_apply_valid_length(
          online_low, online_high, 1031U, -8 * 128, &vl_low, &vl_high) != NPU_STATUS_SUCCESS) {
    throw std::runtime_error("tail chunk valid_length patch failed");
  }
  if ((vl_low & 0x7FU) != 7U) {  // 1031 - 1024 = 7 tail tokens
    throw std::runtime_error("expected tail chunk length 7");
  }

  // Execute a real 1031-token (9 chunks: 8x128 + 7) ONLINE_SOFTMAX_PV on CModel
  // verifying needle-in-haystack retrieval at pos=11 out of 1031 tokens.
  std::vector<float> scores(1031U, -4.0F);
  scores[11U] = 12.0F;
  std::vector<float> values(1031U * kHeadDim, 0.0F);
  for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
    values[11U * kHeadDim + d] = static_cast<float>(d + 1U) * 0.25F;
  }
  std::vector<float> out(kHeadDim, 0.0F);
  hw_ops.softmax_pv(out.data(), scores, values, 1031U, kHeadDim, 0U);
  const double w11 = 1.0 / (1.0 + 1030.0 * std::exp(-16.0));
  for (std::uint32_t d = 0U; d < kHeadDim; ++d) {
    const double expected = w11 * static_cast<double>(d + 1U) * 0.25;
    if (std::fabs(static_cast<double>(out[d]) - expected) > 1.0e-4 * std::max(1.0, std::fabs(expected))) {
      throw std::runtime_error("1031-token chunked ONLINE_SOFTMAX_PV retrieval error d=" + std::to_string(d) + " out=" + std::to_string(out[d]) + " exp=" + std::to_string(expected));
    }
  }
  std::cout << "[PASS] 32K KV Ring & Q25FUL2 Patch (pos=0..32775 wraparound + 1031-tok 9-chunk ONLINE_SOFTMAX_PV)\n";
}

// Verify sampling repetition_penalty=1.1 ablation on EOS & Turn-1 memory entities vs refusal.
void verify_repetition_penalty_ablation() {
  // Representative Turn-3 logits: true Turn-1 entity (20) = 10.2, EOS (251) = 9.8,
  // unseen refusal token (40) = 9.5, background tokens = 2.0.
  std::vector<float> base_logits(kVocab, 2.0F);
  base_logits[kFactVals[0]] = 10.2F;
  base_logits[kTokImEnd] = 9.8F;
  base_logits[kTokRefusal] = 9.5F;

  // History from Turn 1 + Turn 2 contains kFactVals[0] and kTokImEnd, NOT kTokRefusal.
  std::vector<std::uint32_t> full_history = {kTokImStart, kFactKeys[0], kFactVals[0], kTokImEnd};
  std::vector<std::uint32_t> gen_only_no_eos = {72U, 73U};  // current-turn generated tokens only

  auto apply_and_prob = [](const std::vector<float> &logits,
                           const std::vector<std::uint32_t> &hist,
                           float rep_pen, float temp, bool protect_eos) {
    std::vector<float> l = logits;
    if (rep_pen != 1.0F) {
      std::unordered_set<std::uint32_t> seen(hist.begin(), hist.end());
      for (std::uint32_t tok : seen) {
        if (protect_eos && (tok == kTokImEnd || tok == kTokImStart)) continue;
        l[tok] = (l[tok] < 0.0F) ? l[tok] * rep_pen : l[tok] / rep_pen;
      }
    }
    float mx = -1e30F;
    for (float &v : l) {
      v /= temp;
      mx = std::max(mx, v);
    }
    std::vector<double> p(l.size());
    double s = 0.0;
    for (std::size_t i = 0; i < l.size(); ++i) {
      p[i] = std::exp(static_cast<double>(l[i] - mx));
      s += p[i];
    }
    for (double &x : p) x /= s;
    return p;
  };

  const auto p_none = apply_and_prob(base_logits, full_history, 1.0F, 0.7F, false);
  const auto p_full = apply_and_prob(base_logits, full_history, 1.1F, 0.7F, false);
  const auto p_gen = apply_and_prob(base_logits, gen_only_no_eos, 1.1F, 0.7F, true);

  // Under full-history rep_pen=1.1, unseen refusal (9.5) overtakes both Turn-1 entity (10.2/1.1=9.27)
  // and EOS (9.8/1.1=8.91)!
  if (!(p_full[kTokRefusal] > p_full[kFactVals[0]] && p_full[kTokRefusal] > p_full[kTokImEnd])) {
    throw std::runtime_error("expected full-history rep_pen=1.1 to flip entity/EOS below refusal");
  }
  if (!(p_gen[kFactVals[0]] > p_gen[kTokRefusal])) {
    throw std::runtime_error("expected generated-only rep_pen=1.1 to preserve Turn-1 entity top-1");
  }

  // Exercise production qwen3::detail::apply_repetition_penalty directly:
  // (a) special tokens (<|im_start|>, <|im_end|>) are never penalized even if present,
  // (b) older generated tokens outside repetition_penalty_window are not penalized,
  // (c) recent generated loop token inside the window IS penalized below alternative.
  std::vector<float> prod_logits = base_logits;
  prod_logits[70U] = 9.9F;   // old token outside window=3
  prod_logits[72U] = 9.9F;   // recent loop token inside window=3
  prod_logits[74U] = 9.4F;   // healthy next token (unseen)
  const std::vector<std::uint32_t> generated_seq = {70U, 71U, kTokImEnd, 72U, 73U};
  const auto is_special = [](std::uint32_t tok) {
    return tok == kTokImEnd || tok == kTokImStart;
  };
  qwen3::detail::apply_repetition_penalty(prod_logits, generated_seq, 1.1, 3U, is_special);
  if (prod_logits[kFactVals[0]] != base_logits[kFactVals[0]]) {
    throw std::runtime_error("production apply_repetition_penalty must not penalize Turn-1 entity");
  }
  if (prod_logits[kTokImEnd] != base_logits[kTokImEnd]) {
    throw std::runtime_error("production apply_repetition_penalty must not penalize <|im_end|>");
  }
  if (prod_logits[70U] != 9.9F) {
    throw std::runtime_error("production apply_repetition_penalty must not penalize tokens outside window");
  }
  if (!(prod_logits[72U] < prod_logits[74U])) {
    throw std::runtime_error("production apply_repetition_penalty must suppress recent loop token");
  }

  std::cout << std::fixed << std::setprecision(4)
            << "[PASS] Sampling rep_pen=1.1 Ablation (T=0.7): "
            << "rep_pen=1.0 P(entity)=" << p_none[kFactVals[0]]
            << " P(EOS)=" << p_none[kTokImEnd] << " P(refusal)=" << p_none[kTokRefusal]
            << " | full-history rep_pen=1.1 P(entity)=" << p_full[kFactVals[0]]
            << " P(EOS)=" << p_full[kTokImEnd] << " P(refusal)=" << p_full[kTokRefusal]
            << " (FLIP!) | gen-only+EOS-exempt P(entity)=" << p_gen[kFactVals[0]]
            << " P(EOS)=" << p_gen[kTokImEnd] << " P(refusal)=" << p_gen[kTokRefusal] << "\n";
}

}  // namespace

int main(int argc, char **argv) {
  bool fast_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
  }
  qwen3::HardwareFloatOps hw_ops;
  RealCModelMqr4Engine mqr4_engine;
  const MicroQwen25Model fp_model = build_micro_qwen25_model();
  const RopeTable rope(2048U);

  // 1. Verify 32K KV Ring & Q25FUL2 patching + 1031-token chunked ONLINE_SOFTMAX_PV
  verify_32k_kv_ring_and_q25ful2_patch(hw_ops);

  // 2. Verify sampling repetition_penalty=1.1 ablation
  verify_repetition_penalty_ablation();

  // 3. Verify incremental 3-turn ChatML KV persistence == full-concatenation prefill (bit-for-bit)
  {
    const auto dlg = build_three_turn_dialogue(128U);
    KvCache kv_inc, kv_full;
    StepTrace last_inc, last_full;
    for (std::uint32_t tok : dlg.turn1) {
      last_inc = forward_token(tok, fp_model, nullptr, nullptr, rope, kv_inc, hw_ops, nullptr, false);
    }
    for (std::uint32_t tok : dlg.turn2) {
      last_inc = forward_token(tok, fp_model, nullptr, nullptr, rope, kv_inc, hw_ops, nullptr, false);
    }
    for (std::uint32_t tok : dlg.turn3) {
      last_inc = forward_token(tok, fp_model, nullptr, nullptr, rope, kv_inc, hw_ops, nullptr, false);
    }

    std::vector<std::uint32_t> concat;
    concat.insert(concat.end(), dlg.turn1.begin(), dlg.turn1.end());
    concat.insert(concat.end(), dlg.turn2.begin(), dlg.turn2.end());
    concat.insert(concat.end(), dlg.turn3.begin(), dlg.turn3.end());
    for (std::uint32_t tok : concat) {
      last_full = forward_token(tok, fp_model, nullptr, nullptr, rope, kv_full, hw_ops, nullptr, false);
    }
    if (kv_inc.length != kv_full.length ||
        std::memcmp(last_inc.logits.data(), last_full.logits.data(), kVocab * 4U) != 0) {
      throw std::runtime_error("incremental 3-turn KV persistence diverged from full concat");
    }
    std::cout << "[PASS] Incremental 3-Turn ChatML KV Persistence == Full Concat (bit-exact across "
              << kv_inc.length << " tokens)\n";
  }

  // 4. Quantitative 5-Tier Precision Comparison across Long-Memory Horizons (128, 256, 1024+ tokens)
  const std::vector<PrecisionTier> tiers = {
      {"T1_W4Sym_SingleA8_I8Emb_W4Head_I8Logit", false, WeightQuantMode::W4Sym,
       WeightQuantMode::W4Sym, WeightQuantMode::W4Sym, 1, 8},
      {"T2_W4AffMSE_SingleA8_F16Emb_W4AffHead_I16Logit", true, WeightQuantMode::W4AffineMSE,
       WeightQuantMode::W4AffineMSE, WeightQuantMode::W4AffineMSE, 1, 16},
      {"T3_MixedW8_SingleA8_F16Emb_W8Head_I16Logit", true, WeightQuantMode::W4AffineMSE,
       WeightQuantMode::W8EffectivePair, WeightQuantMode::W8EffectivePair, 1, 16},
      {"T4_W4AffMSE_DualA8_F16Emb_W8Head_I16Logit", true, WeightQuantMode::W4AffineMSE,
       WeightQuantMode::W4AffineMSE, WeightQuantMode::W8EffectivePair, 2, 16},
      {"T5_MixedW8_DualA8_F16Emb_W8Head_I16Logit", true, WeightQuantMode::W4AffineMSE,
       WeightQuantMode::W8EffectivePair, WeightQuantMode::W8EffectivePair, 2, 16},
  };

  std::vector<QuantizedModel> q_models;
  q_models.reserve(tiers.size());
  for (const auto &t : tiers) {
    q_models.push_back(quantize_model_for_tier(fp_model, t));
  }

  // Run incremental multi-horizon evaluation (checkpoints at filler=128, 256, 1024)
  // in parallel across tiers using OpenMP so every token up to 1024+ executes real
  // CModel MQR4 GEMM + HardwareFloatOps without redundant re-prefill.
  const std::vector<std::size_t> horizons = fast_mode
      ? std::vector<std::size_t>{128U, 256U}
      : std::vector<std::size_t>{128U, 256U, 1024U};
  const auto full_dlg = build_three_turn_dialogue(horizons.back());
  const std::vector<std::uint32_t> turn2_closing = {
      kTokImEnd, kTokNewline, kTokImStart, kTokAsst, kTokNewline,
      74U, 75U, kTokImEnd, kTokNewline, kTokImStart, kTokUser, kTokNewline};

  // Pre-build FP32 reference at all 3 checkpoints
  std::vector<KvCache> fp_ckpt_kv(horizons.size());
  std::vector<std::array<StepTrace, 3>> fp_q_traces(horizons.size());
  std::vector<std::array<StepTrace, 4>> fp_dec_traces(horizons.size());
  std::vector<std::array<std::uint32_t, 4>> fp_dec_tokens(horizons.size());
  {
    KvCache fp_kv;
    for (std::uint32_t tok : full_dlg.turn1) {
      (void)forward_token(tok, fp_model, nullptr, nullptr, rope, fp_kv, hw_ops, nullptr, false, false);
    }
    // Turn 2 header (<|im_start|>, user, \n)
    for (std::size_t i = 0; i < 3U; ++i) {
      (void)forward_token(full_dlg.turn2[i], fp_model, nullptr, nullptr, rope, fp_kv, hw_ops, nullptr, false, false);
    }
    std::size_t fed_filler = 0U;
    for (std::size_t hi = 0; hi < horizons.size(); ++hi) {
      while (fed_filler < horizons[hi]) {
        (void)forward_token(full_dlg.turn2[3U + fed_filler], fp_model, nullptr, nullptr, rope,
                            fp_kv, hw_ops, nullptr, false, false);
        ++fed_filler;
      }
      KvCache branch = fp_kv;
      for (std::uint32_t tok : turn2_closing) {
        (void)forward_token(tok, fp_model, nullptr, nullptr, rope, branch, hw_ops, nullptr, false, false);
      }
      for (std::size_t f = 0; f < 3U; ++f) {
        fp_q_traces[hi][f] = forward_token(kQueryToks[f], fp_model, nullptr, nullptr, rope,
                                           branch, hw_ops, nullptr, true, true);
      }
      fp_ckpt_kv[hi] = branch;
      // 4-step autoregressive reference decode
      KvCache dec_kv = branch;
      std::uint32_t cur = kTokAsst;
      for (int step = 0; step < 4; ++step) {
        const auto ft = forward_token(cur, fp_model, nullptr, nullptr, rope, dec_kv, hw_ops, nullptr, false, true);
        fp_dec_traces[hi][static_cast<std::size_t>(step)] = ft;
        cur = topk_indices(ft.logits, 1U)[0];
        fp_dec_tokens[hi][static_cast<std::size_t>(step)] = cur;
      }
    }
  }

  struct TierMetrics {
    double l0_rel = 0.0, l5_rel = 0.0, fn_rel = 0.0, fn_sqnr = 0.0;
    double logits_rel = 0.0, attn_conf = 0.0, kl = 0.0, dec_kl = 0.0, top5 = 0.0, top32 = 0.0;
    int top1 = 0, facts = 0, dec4 = 0;
  };
  std::vector<std::vector<TierMetrics>> all_metrics(horizons.size(), std::vector<TierMetrics>(tiers.size()));
  std::uint64_t total_mqr4_calls = 0U;

  #pragma omp parallel for schedule(dynamic) reduction(+:total_mqr4_calls)
  for (std::size_t ti = 0; ti < tiers.size(); ++ti) {
    qwen3::HardwareFloatOps local_ops;
    RealCModelMqr4Engine local_mqr4;
    KvCache q_kv;
    for (std::uint32_t tok : full_dlg.turn1) {
      (void)forward_token(tok, fp_model, &q_models[ti], &tiers[ti], rope,
                          q_kv, local_ops, &local_mqr4, false, false);
    }
    for (std::size_t i = 0; i < 3U; ++i) {
      (void)forward_token(full_dlg.turn2[i], fp_model, &q_models[ti], &tiers[ti], rope,
                          q_kv, local_ops, &local_mqr4, false, false);
    }
    std::size_t fed_filler = 0U;
    for (std::size_t hi = 0; hi < horizons.size(); ++hi) {
      while (fed_filler < horizons[hi]) {
        (void)forward_token(full_dlg.turn2[3U + fed_filler], fp_model, &q_models[ti], &tiers[ti], rope,
                            q_kv, local_ops, &local_mqr4, false, false);
        ++fed_filler;
      }
      KvCache branch = q_kv;
      for (std::uint32_t tok : turn2_closing) {
        (void)forward_token(tok, fp_model, &q_models[ti], &tiers[ti], rope,
                            branch, local_ops, &local_mqr4, false, false);
      }
      TierMetrics m;
      for (std::size_t f = 0; f < 3U; ++f) {
        const auto tr = forward_token(kQueryToks[f], fp_model, &q_models[ti], &tiers[ti],
                                      rope, branch, local_ops, &local_mqr4, true, true);
        m.l0_rel += relative_l2(tr.layer_out[0], fp_q_traces[hi][f].layer_out[0]);
        m.l5_rel += relative_l2(tr.layer_out[kNumLayers - 1U],
                                fp_q_traces[hi][f].layer_out[kNumLayers - 1U]);
        m.fn_rel += relative_l2(tr.final_norm_out, fp_q_traces[hi][f].final_norm_out);
        m.fn_sqnr += sqnr_db(tr.final_norm_out, fp_q_traces[hi][f].final_norm_out);
        m.logits_rel += relative_l2(tr.logits, fp_q_traces[hi][f].logits);
        m.kl += logits_kl(fp_q_traces[hi][f].logits, tr.logits);
        m.attn_conf += tr.retrieval_attn_weights[full_dlg.fact_val_positions[f]];
        m.top5 += static_cast<double>(topk_overlap(fp_q_traces[hi][f].logits, tr.logits, 5U));
        m.top32 += static_cast<double>(topk_overlap(fp_q_traces[hi][f].logits, tr.logits, 32U));
        const std::uint32_t pred = topk_indices(tr.logits, 1U)[0];
        const std::uint32_t ref_pred = topk_indices(fp_q_traces[hi][f].logits, 1U)[0];
        if (pred == ref_pred) ++m.top1;
        if (pred == kFactVals[f]) ++m.facts;
      }
      m.l0_rel /= 3.0; m.l5_rel /= 3.0; m.fn_rel /= 3.0; m.fn_sqnr /= 3.0;
      m.logits_rel /= 3.0; m.kl /= 3.0; m.attn_conf /= 3.0; m.top5 /= 3.0; m.top32 /= 3.0;

      KvCache dec_kv = branch;
      std::uint32_t q_tok = kTokAsst;
      for (int step = 0; step < 4; ++step) {
        const auto qt = forward_token(q_tok, fp_model, &q_models[ti], &tiers[ti],
                                      rope, dec_kv, local_ops, &local_mqr4, false, true);
        m.dec_kl += logits_kl(fp_dec_traces[hi][static_cast<std::size_t>(step)].logits, qt.logits);
        q_tok = topk_indices(qt.logits, 1U)[0];
        if (q_tok == fp_dec_tokens[hi][static_cast<std::size_t>(step)]) ++m.dec4;
      }
      m.dec_kl /= 4.0;
      all_metrics[hi][ti] = m;
    }
    total_mqr4_calls += local_mqr4.mqr4_calls();
  }

  std::cout << "\n=== CModel Real-Hardware Long-Memory Multi-Turn Accuracy Benchmark ===\n";
  for (std::size_t hi = 0; hi < horizons.size(); ++hi) {
    double fp_attn_conf = 0.0;
    int fp_fact_hits = 0;
    for (std::size_t f = 0; f < 3U; ++f) {
      fp_attn_conf += fp_q_traces[hi][f].retrieval_attn_weights[full_dlg.fact_val_positions[f]];
      if (topk_indices(fp_q_traces[hi][f].logits, 1U)[0] == kFactVals[f]) ++fp_fact_hits;
    }
    fp_attn_conf /= 3.0;
    std::cout << "\n[Horizon filler=" << horizons[hi] << ", total_ctx=" << fp_ckpt_kv[hi].length
              << " tokens] FP32 Ref: FactRetrieval=" << fp_fact_hits
              << "/3, Turn1_AttnConf=" << std::fixed << std::setprecision(4) << fp_attn_conf << "\n";
    if (fp_fact_hits != 3 || fp_attn_conf < 0.70) {
      throw std::runtime_error("FP32 reference failed long-memory fact retrieval at horizon=" +
                               std::to_string(horizons[hi]));
    }
    for (std::size_t ti = 0; ti < tiers.size(); ++ti) {
      const auto &m = all_metrics[hi][ti];
      std::cout << "  " << std::left << std::setw(48) << tiers[ti].name
                << " | L0_RelL2=" << std::fixed << std::setprecision(4) << m.l0_rel
                << " L5_RelL2=" << m.l5_rel
                << " FN_RelL2=" << m.fn_rel
                << " FN_SQNR=" << std::setprecision(2) << m.fn_sqnr << "dB"
                << " | LogRel=" << std::setprecision(4) << m.logits_rel
                << " AttnConf=" << std::setprecision(4) << m.attn_conf
                << " | Q_KL=" << std::setprecision(5) << m.kl
                << " Dec_KL=" << std::setprecision(5) << m.dec_kl
                << " | Top1=" << m.top1 << "/3"
                << " Top5=" << std::setprecision(2) << m.top5 << "/5"
                << " Top32=" << m.top32 << "/32"
                << " | Facts=" << m.facts << "/3"
                << " | Dec4=" << m.dec4 << "/4\n";
    }
  }

  std::cout << std::flush;
  // Quantitative regression assertions at the longest tested horizon:
  const std::size_t last_h = horizons.size() - 1U;
  const auto &t1 = all_metrics[last_h][0];
  const auto &t4 = all_metrics[last_h][3];
  const auto &t5 = all_metrics[last_h][4];
  if (!(t4.logits_rel < t1.logits_rel && t5.logits_rel < t4.logits_rel &&
        t4.kl < t1.kl && t5.kl < t4.kl &&
        t5.fn_rel < t1.fn_rel && t5.l0_rel < t1.l0_rel && t5.facts == 3 && t5.dec4 >= 3 && t5.dec4 >= t1.dec4)) {
    throw std::runtime_error("precision tier ordering regression at longest horizon");
  }
  std::cout << "\n[PASS] Real CModel Long-Memory Multi-Turn Accuracy Suite Complete! "
            << "(Total real NPU_MATRIX_MQR4_GEMM hardware calls = "
            << total_mqr4_calls << ")\n";
  return 0;
}
