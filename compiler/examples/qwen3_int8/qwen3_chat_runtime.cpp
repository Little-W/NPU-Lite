#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#ifdef __cplusplus
#define _Static_assert static_assert
#endif
#include "npu_tvm_runtime.h"
#ifdef __cplusplus
#undef _Static_assert
#endif
#include "npu_mqr4_contract.h"
#ifdef __cplusplus
#define _Static_assert static_assert
#endif
#include "npu_cmodel.h"
#ifdef __cplusplus
#undef _Static_assert
#endif
#include "qwen3_chat_runtime.hpp"
#include "qwen_hardware_float_ops.hpp"

#include <unicode/errorcode.h>
#include <unicode/normalizer2.h>
#include <unicode/unistr.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <memory>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef QWEN3_CMODEL_PLATFORM
extern "C" int tvm_npu_test_platform_init(void);
extern "C" void tvm_npu_test_platform_shutdown(void);
#endif

namespace qwen3 {
namespace {

constexpr std::array<std::uint8_t, 8> kMagic = {'Q', 'N', 'P', 'U',
                                                'A', 'O', 'T', 0};
constexpr std::size_t kHeaderBytes = 192;
constexpr std::size_t kTensorRecordBytes = 112;
constexpr std::size_t kVocabRecordBytes = 16;
constexpr std::size_t kMergeRecordBytes = 16;
constexpr std::size_t kTemplateIndexBytes = 32;
constexpr std::uint32_t kBfloat16 = 1;
constexpr std::uint32_t kPackedInt8 = 2;
constexpr std::uint32_t kFloat32 = 3;
constexpr std::uint32_t kPackedInt4 = 4;
constexpr std::uint32_t kInt16 = 5;
constexpr std::uint32_t kDirectInt8 = 6;
constexpr std::uint32_t kDirectInt4 = 7;
constexpr std::uint32_t kInt8 = 8;
constexpr std::uint32_t kFloat16 = 9;
constexpr std::string_view kQuantContractName =
    "npu.quantization.contract.v1";
constexpr std::size_t kQuantContractColumns = 24U;
constexpr std::uint32_t kQuantFlagDynamicLinearA8 = 1U << 0U;
constexpr std::uint32_t kQuantFlagFp32SwiGlu = 1U << 1U;
constexpr std::uint32_t kQuantFlagLmHeadInt16 = 1U << 2U;
constexpr std::uint32_t kQuantFlagGroupDynamicLinearA8 = 1U << 3U;
constexpr std::uint32_t kQuantFlagSingleRoundGroupAccum = 1U << 4U;
constexpr std::uint32_t kQuantFlagFp32Attention = 1U << 5U;
constexpr std::uint32_t kQuantFlagFp32BlockOps = 1U << 6U;
constexpr std::uint32_t kQuantFlagFp32GroupAccum = 1U << 7U;
constexpr std::uint32_t kQuantFlagMatrixCommonShiftAccum = 1U << 8U;
constexpr std::uint32_t kQuantFlagDynamicLinearOutput = 1U << 9U;
constexpr std::uint32_t kQuantKnownFlags = kQuantFlagDynamicLinearA8 |
    kQuantFlagFp32SwiGlu | kQuantFlagLmHeadInt16 |
    kQuantFlagGroupDynamicLinearA8 | kQuantFlagSingleRoundGroupAccum |
    kQuantFlagFp32Attention | kQuantFlagFp32BlockOps |
    kQuantFlagFp32GroupAccum | kQuantFlagMatrixCommonShiftAccum |
    kQuantFlagDynamicLinearOutput;

__extension__ typedef __int128 WideInteger;
__extension__ typedef unsigned __int128 WideUnsigned;
constexpr std::size_t kTemplateHeaderBytes = 128;
constexpr std::size_t kAlignment = 64;
constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();
constexpr double kRtlClockHz = 200000000.0;
constexpr double kTargetCpuSlowdown = 500.0;
constexpr std::string_view kQwen25DefaultSystemPrompt =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

std::size_t requested_logit_topk() {
  const char *setting = std::getenv("QWEN_CHAT_LOGITS_TOPK");
  if (setting == nullptr || setting[0] == '\0' || setting[0] == '0') {
    return 0;
  }
  char *end = nullptr;
  errno = 0;
  const unsigned long value = std::strtoul(setting, &end, 10);
  if (errno != 0 || end == setting || *end != '\0' || value == 0UL ||
      value > 32UL) {
    fail("QWEN_CHAT_LOGITS_TOPK must be an integer in 1..32");
  }
  return static_cast<std::size_t>(value);
}

std::vector<std::uint32_t> requested_teacher_force_ids() {
  const char *setting = std::getenv("QWEN_CHAT_TEACHER_FORCE_IDS");
  if (setting == nullptr || setting[0] == '\0') {
    return {};
  }
  constexpr std::size_t kMaximumTokens = 4096U;
  std::vector<std::uint32_t> result;
  const char *cursor = setting;
  while (*cursor != '\0') {
    if (*cursor < '0' || *cursor > '9') {
      fail("QWEN_CHAT_TEACHER_FORCE_IDS must be comma-separated unsigned integers");
    }
    char *end = nullptr;
    errno = 0;
    const unsigned long value = std::strtoul(cursor, &end, 10);
    if (errno != 0 || end == cursor ||
        value > std::numeric_limits<std::uint32_t>::max()) {
      fail("QWEN_CHAT_TEACHER_FORCE_IDS contains an invalid token ID");
    }
    result.push_back(static_cast<std::uint32_t>(value));
    if (result.size() > kMaximumTokens) {
      fail("QWEN_CHAT_TEACHER_FORCE_IDS exceeds 4096 token IDs");
    }
    if (*end == '\0') {
      break;
    }
    if (*end != ',' || end[1] == '\0') {
      fail("QWEN_CHAT_TEACHER_FORCE_IDS must be comma-separated unsigned integers");
    }
    cursor = end + 1;
  }
  return result;
}

void trace_logit_topk(const std::vector<float> &logits, std::size_t index,
                      std::size_t position) {
  const std::size_t count = std::min(requested_logit_topk(), logits.size());
  if (count == 0U) {
    return;
  }
  struct RankedLogit {
    float value;
    std::uint32_t token;
  };
  const auto better = [](const RankedLogit &left, const RankedLogit &right) {
    return left.value > right.value ||
           (left.value == right.value && left.token < right.token);
  };
  std::vector<RankedLogit> top;
  top.reserve(count);
  for (std::size_t token = 0; token < logits.size(); ++token) {
    const RankedLogit candidate{
        logits[token], static_cast<std::uint32_t>(token)};
    const auto position_in_top =
        std::lower_bound(top.begin(), top.end(), candidate, better);
    if (position_in_top != top.end() || top.size() < count) {
      top.insert(position_in_top, candidate);
      if (top.size() > count) {
        top.pop_back();
      }
    }
  }
  std::cerr << "QWEN_CHAT_LOGITS_TOPK index=" << index
            << " position=" << position << " count=" << count;
  for (std::size_t rank = 0; rank < top.size(); ++rank) {
    std::cerr << " rank" << rank << "_id=" << top[rank].token
              << " rank" << rank << "_logit="
              << std::setprecision(std::numeric_limits<float>::max_digits10)
              << top[rank].value;
  }
  std::cerr << '\n' << std::flush;
}

class LogitSampler {
public:
  explicit LogitSampler(std::uint64_t seed) : random_(seed) {}

  void reset(std::uint64_t seed) { random_.seed(seed); }

  std::uint32_t select(
      const std::vector<float> &input,
      const std::vector<std::uint32_t> &history,
      const RuntimeOptions &options,
      const std::function<bool(std::uint32_t)> &is_special_token = {}) {
    if (input.empty()) {
      fail("sampling input must not be empty");
    }
    std::vector<float> logits = input;
    detail::apply_repetition_penalty(
        logits, history, options.repetition_penalty,
        options.repetition_penalty_window, is_special_token);
    const float inverse_temperature =
        1.0F / static_cast<float>(options.temperature);
    for (float &value : logits) {
      value *= inverse_temperature;
    }

    std::vector<std::uint32_t> candidates(logits.size());
    for (std::size_t index = 0; index < candidates.size(); ++index) {
      candidates[index] = static_cast<std::uint32_t>(index);
    }
    const auto better = [&logits](std::uint32_t left, std::uint32_t right) {
      const float left_value = logits[left];
      const float right_value = logits[right];
      if (std::isnan(left_value)) return false;
      if (std::isnan(right_value)) return true;
      return left_value > right_value ||
             (left_value == right_value && left < right);
    };
    const std::size_t top_k = options.top_k == 0U
        ? candidates.size()
        : std::min(options.top_k, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + top_k,
                      candidates.end(), better);
    candidates.resize(top_k);
    while (!candidates.empty() && std::isnan(logits[candidates.back()])) {
      candidates.pop_back();
    }
    if (candidates.empty()) {
      fail("all sampling logits are NaN");
    }

    std::vector<double> weights(candidates.size(), 0.0);
    const float maximum = logits[candidates.front()];
    if (std::isinf(maximum) && maximum > 0.0F) {
      for (std::size_t index = 0; index < candidates.size(); ++index) {
        weights[index] = logits[candidates[index]] == maximum ? 1.0 : 0.0;
      }
    } else {
      for (std::size_t index = 0; index < candidates.size(); ++index) {
        weights[index] = std::exp(
            static_cast<double>(logits[candidates[index]] - maximum));
      }
    }
    double total = 0.0;
    for (const double weight : weights) total += weight;
    if (!(total > 0.0) || !std::isfinite(total)) {
      fail("sampling probabilities are invalid");
    }
    const double nucleus_limit = total * options.top_p;
    double nucleus_total = 0.0;
    std::size_t nucleus_count = 0;
    while (nucleus_count < weights.size() && nucleus_total < nucleus_limit) {
      nucleus_total += weights[nucleus_count++];
    }
    candidates.resize(std::max<std::size_t>(1U, nucleus_count));
    weights.resize(candidates.size());
    total = 0.0;
    for (const double weight : weights) total += weight;

    std::uniform_real_distribution<double> distribution(0.0, total);
    const double sample = distribution(random_);
    double cumulative = 0.0;
    for (std::size_t index = 0; index < candidates.size(); ++index) {
      cumulative += weights[index];
      if (sample < cumulative || index + 1U == candidates.size()) {
        return candidates[index];
      }
    }
    return candidates.front();
  }

private:
  std::mt19937_64 random_;
};

std::size_t aligned(std::size_t value) {
  return (value + kAlignment - 1) / kAlignment * kAlignment;
}

template <typename T> T load_scalar(const std::uint8_t *source) {
  T value{};
  std::memcpy(&value, source, sizeof(value));
  return value;
}

class MappedFile {
public:
  explicit MappedFile(const std::string &path) {
    descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (descriptor_ < 0) {
      fail("cannot open deployment package " + path + ": " +
           std::strerror(errno));
    }
    struct stat status{};
    if (::fstat(descriptor_, &status) != 0 || status.st_size <= 0) {
      const std::string reason = std::strerror(errno);
      ::close(descriptor_);
      descriptor_ = -1;
      fail("cannot inspect deployment package " + path + ": " + reason);
    }
    bytes_ = static_cast<std::size_t>(status.st_size);
    void *mapping =
        ::mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, descriptor_, 0);
    if (mapping == MAP_FAILED) {
      const std::string reason = std::strerror(errno);
      ::close(descriptor_);
      descriptor_ = -1;
      fail("cannot map deployment package " + path + ": " + reason);
    }
    data_ = static_cast<const std::uint8_t *>(mapping);
  }

  ~MappedFile() {
    if (data_ != nullptr) {
      ::munmap(const_cast<std::uint8_t *>(data_), bytes_);
    }
    if (descriptor_ >= 0) {
      ::close(descriptor_);
    }
  }

  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;

  const std::uint8_t *at(std::uint64_t offset, std::uint64_t count) const {
    if (offset > bytes_ || count > bytes_ - static_cast<std::size_t>(offset)) {
      fail("deployment package contains an out-of-range section");
    }
    return data_ + offset;
  }

  std::size_t size() const { return bytes_; }

private:
  int descriptor_ = -1;
  const std::uint8_t *data_ = nullptr;
  std::size_t bytes_ = 0;
};

struct Config {
  std::uint32_t hidden_size = 0;
  std::uint32_t intermediate_size = 0;
  std::uint32_t layer_count = 0;
  std::uint32_t head_count = 0;
  std::uint32_t kv_head_count = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t linear_bits = 8;
  std::uint32_t vocab_chunk = 0;
  std::uint32_t prefill_rows = 0;
  std::uint32_t prefill_columns = 0;
  std::uint32_t decode_columns = 0;
  std::uint32_t quant_group_size = 0;
  bool awq_cpu_reference = false;
  bool quantized_cpu_reference = false;
  bool composition_bound_quant_reference = false;
  bool has_qk_norm = true;
  bool has_thinking_tokens = true;
  float epsilon = 0.0F;
  double rope_theta = 0.0;
  std::array<std::uint32_t, 2> stop_ids{};
  std::uint32_t im_start = 0;
  std::uint32_t im_end = 0;
};

struct TensorView {
  std::uint32_t kind = 0;
  std::uint32_t rank = 0;
  std::array<std::uint32_t, 3> shape{};
  const std::uint8_t *data = nullptr;
  std::size_t bytes = 0;
};

struct VocabView {
  const std::uint8_t *data = nullptr;
  std::size_t bytes = 0;
  bool special = false;
};

struct Merge {
  std::uint32_t result = 0;
  std::uint32_t rank = 0;
};

struct Segment {
  std::uint32_t offset = 0;
  std::uint32_t bytes = 0;
};

struct Patch {
  std::uint32_t offset = 0;
  std::uint8_t value = 0;
};

struct TemplateView {
  std::uint32_t operation_kind = 0;
  std::uint32_t rows = 0;
  std::uint32_t inner = 0;
  std::uint32_t columns = 0;
  std::uint32_t constant_bytes = 0;
  std::uint32_t linear_bits = 0;
  std::vector<std::uint16_t> command_ids;
  std::vector<npu_tvm_runtime_binding_t> inputs;
  std::vector<npu_tvm_runtime_binding_t> outputs;
  std::vector<npu_tvm_runtime_batch_t> batches;
  std::vector<Segment> segments;
  std::vector<Patch> patches;
  std::vector<npu_tvm_runtime_direct_panel_t> direct_panels;
  npu_tvm_runtime_model_t model{};
};

std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
  return (static_cast<std::uint64_t>(left) << 32U) | right;
}

std::uint64_t host_template_key(std::uint32_t kind, std::uint32_t width,
                                std::uint32_t rows) {
  return (static_cast<std::uint64_t>(kind) << 48U) |
         (static_cast<std::uint64_t>(rows) << 32U) | width;
}

class Package {
public:
  explicit Package(const std::string &path) : file_(path) {
    const std::uint8_t *header = file_.at(0, kHeaderBytes);
    if (!std::equal(kMagic.begin(), kMagic.end(), header) ||
        load_scalar<std::uint32_t>(header + 8) != kHeaderBytes ||
        load_scalar<std::uint32_t>(header + 12) != kAlignment ||
        load_scalar<std::uint64_t>(header + 16) != file_.size()) {
      fail("deployment package header is invalid");
    }
    config_.hidden_size = u32(header, 24);
    config_.intermediate_size = u32(header, 28);
    config_.layer_count = u32(header, 32);
    config_.head_count = u32(header, 36);
    config_.kv_head_count = u32(header, 40);
    config_.head_dim = u32(header, 44);
    config_.vocab_size = u32(header, 48);
    const std::uint32_t encoded_linear_bits = u32(header, 52);
    config_.linear_bits = encoded_linear_bits == 0U ? 8U : encoded_linear_bits;
    config_.vocab_chunk = u32(header, 56);
    config_.prefill_rows = u32(header, 60);
    config_.prefill_columns = u32(header, 152);
    config_.decode_columns = u32(header, 156);
    config_.quant_group_size = u32(header, 160);
    const std::uint32_t cpu_reference_marker = u32(header, 168);
    if (cpu_reference_marker > 4U) {
      fail("deployment package has an unknown CPU reference marker");
    }
    config_.awq_cpu_reference = cpu_reference_marker != 0U;
    config_.quantized_cpu_reference = cpu_reference_marker >= 2U;
    config_.composition_bound_quant_reference = cpu_reference_marker >= 3U;
    if (config_.composition_bound_quant_reference &&
        std::all_of(header + 172, header + 192,
                    [](std::uint8_t value) { return value == 0U; })) {
      fail("deployment package has an empty NPU composition identity");
    }
    const std::uint32_t architecture = u32(header, 164);
    if (architecture == 0U || architecture == 2U) {
      // 0 is the historical Qwen3 package encoding; 2 is the explicit
      // Qwen3 marker emitted by the current exporter.
      config_.has_qk_norm = true;
      config_.has_thinking_tokens = true;
    } else if (architecture == 1U) {
      config_.has_qk_norm = false;
      config_.has_thinking_tokens = false;
    } else {
      fail("deployment package has an unknown Qwen architecture marker");
    }
    config_.epsilon = load_scalar<float>(header + 64);
    config_.rope_theta = load_scalar<double>(header + 72);
    config_.stop_ids = {u32(header, 80), u32(header, 84)};
    config_.im_start = u32(header, 88);
    config_.im_end = u32(header, 92);
    const std::uint32_t tensor_count = u32(header, 96);
    const std::uint32_t vocab_count = u32(header, 100);
    const std::uint32_t merge_count = u32(header, 104);
    const std::uint32_t template_count = u32(header, 108);
    const std::uint64_t tensor_offset = u64(header, 112);
    const std::uint64_t vocab_offset = u64(header, 120);
    const std::uint64_t merge_offset = u64(header, 128);
    const std::uint64_t template_offset = u64(header, 136);
    const std::uint64_t byte_tokens_offset = u64(header, 144);
    validate_config(vocab_count);
    load_tensors(tensor_offset, tensor_count);
    const std::size_t head_repeat = lm_head_input_repeat();
    const bool extended_precision =
        head_repeat != 1U || activation_residual_passes() != 1U;
    if (extended_precision != (cpu_reference_marker == 4U)) {
      fail("paired precision requires CPU package marker 4; rebuild the package");
    }
    if (extended_precision &&
        (!config_.composition_bound_quant_reference ||
         !quant_global_flag(kQuantFlagFp32BlockOps) ||
         !quant_global_flag(kQuantFlagMatrixCommonShiftAccum) ||
         !quant_global_flag(kQuantFlagDynamicLinearOutput) ||
         !has_tensor("rope.coefficients.fp32", kFloat32))) {
      fail("paired precision requires the hardware floating Matrix contract");
    }
    if (config_.quantized_cpu_reference) {
      const TensorView &contract = tensor(
          std::string(kQuantContractName), kFloat32);
      if (contract.rank != 2U ||
          contract.shape[0] != config_.layer_count + 1U ||
          contract.shape[1] != kQuantContractColumns ||
          contract.bytes != static_cast<std::size_t>(contract.shape[0]) *
                                kQuantContractColumns * sizeof(float)) {
        fail("NPU quantized CPU reference contract has the wrong shape");
      }
      if (config_.composition_bound_quant_reference) {
        const bool hardware_fp16_embedding =
            has_tensor("model.embed_tokens.weight", kFloat16) &&
            quant_global_flag(kQuantFlagFp32BlockOps) &&
            has_tensor("rope.coefficients.fp32", kFloat32);
        if (!has_tensor("model.embed_tokens.weight", kInt8) &&
            !hardware_fp16_embedding) {
          fail("composition-bound CPU reference requires INT8 embedding or "
               "FP16 embedding with hardware floating block operations");
        }
        const std::size_t chunks =
            (config_.vocab_size + config_.vocab_chunk - 1U) /
            config_.vocab_chunk;
        for (std::size_t index = 0; index < chunks; ++index) {
          std::string suffix = std::to_string(index);
          suffix.insert(suffix.begin(), 3U - suffix.size(), '0');
          const std::string name = "lm_head." + suffix;
          if (!has_tensor(name, kDirectInt4) ||
              !has_tensor(name + ":zero", kInt8) ||
              !has_tensor(name + ":scale", kFloat32) ||
              tensor(name).rank != 2U ||
              tensor(name).shape[1] != config_.hidden_size * head_repeat) {
            fail("composition-bound CPU reference requires a quantized "
                 "INT4 LM Head");
          }
        }
      }
    }
    load_vocab(vocab_offset, vocab_count);
    load_merges(merge_offset, merge_count);
    load_templates(template_offset, template_count);
    if (config_.quantized_cpu_reference) {
      if (!has_tensor("rope.coefficients", kInt16)) {
        fail("NPU quantized CPU reference has no compiled RoPE table");
      }
      std::vector<std::size_t> widths{config_.hidden_size};
      for (std::size_t start = 0; start < config_.intermediate_size;
           start += 4096U) {
        widths.push_back(std::min<std::size_t>(
            4096U, config_.intermediate_size - start));
      }
      for (const std::size_t width : widths) {
        for (std::uint32_t kind = 1U; kind <= 5U; ++kind) {
          if (!has_host_template(kind, width)) {
            fail("NPU quantized CPU reference is missing a shared integer kernel");
          }
        }
      }
      for (const std::size_t width :
           {16U, 32U, 64U, 128U, 256U, 512U, 1024U, 2048U, 4096U}) {
        if (!has_host_template(6U, width)) {
          fail("NPU quantized CPU reference is missing a Softmax kernel");
        }
      }
      if (!has_host_template(7U, config_.head_dim)) {
        fail("NPU quantized CPU reference is missing a RoPE kernel");
      }
    }
    const std::uint8_t *byte_tokens = file_.at(byte_tokens_offset, 256U * 4U);
    for (std::size_t index = 0; index < byte_token_ids_.size(); ++index) {
      byte_token_ids_[index] = u32(byte_tokens, index * 4U);
      if (byte_token_ids_[index] >= vocab_.size()) {
        fail("deployment package byte token is outside the vocabulary");
      }
    }
  }

  const Config &config() const { return config_; }
  const std::array<std::uint32_t, 256> &byte_token_ids() const {
    return byte_token_ids_;
  }
  const std::vector<VocabView> &vocab() const { return vocab_; }
  std::uint32_t token_id(std::string_view text) const {
    std::size_t match = vocab_.size();
    for (std::size_t index = 0; index < vocab_.size(); ++index) {
      const VocabView &token = vocab_[index];
      if (token.bytes == text.size() &&
          std::memcmp(token.data, text.data(), text.size()) == 0) {
        if (match != vocab_.size()) {
          fail("deployment package has duplicate token text " +
               std::string(text));
        }
        match = index;
      }
    }
    if (match == vocab_.size()) {
      fail("deployment package has no required token " + std::string(text));
    }
    return static_cast<std::uint32_t>(match);
  }
  const std::unordered_map<std::uint64_t, Merge> &merges() const {
    return merges_;
  }

  const TensorView &tensor(const std::string &name, std::uint32_t kind) const {
    const auto iterator = tensors_.find(name);
    if (iterator == tensors_.end() || iterator->second.kind != kind) {
      fail("deployment tensor is missing or has the wrong type: " + name);
    }
    return iterator->second;
  }

  const TensorView &tensor(const std::string &name) const {
    const auto iterator = tensors_.find(name);
    if (iterator == tensors_.end()) {
      fail("deployment tensor is missing: " + name);
    }
    return iterator->second;
  }

  bool has_tensor(const std::string &name, std::uint32_t kind) const {
    const auto iterator = tensors_.find(name);
    return iterator != tensors_.end() && iterator->second.kind == kind;
  }

  std::size_t lm_head_input_repeat() const {
    const std::string name = "lm_head.input_repeat";
    if (tensors_.find(name) == tensors_.end()) return 1U;
    const TensorView &view = tensor(name, kInt8);
    if (view.rank != 1U || view.shape[0] != 1U || view.bytes != 1U ||
        view.data[0] != 2U) {
      fail("invalid paired LM Head input-repeat configuration");
    }
    return 2U;
  }

  std::size_t activation_residual_passes() const {
    const std::string name = "npu.a8_residual_passes";
    if (tensors_.find(name) == tensors_.end()) return 1U;
    const TensorView &view = tensor(name, kInt8);
    if (view.rank != 1U || view.shape[0] != 1U || view.bytes != 1U ||
        view.data[0] != 2U) {
      fail("invalid residual A8 pass configuration");
    }
    return 2U;
  }

  float quant_global(std::size_t column) const {
    return quant_contract(0U, column);
  }

  float quant_layer(std::size_t layer, std::size_t column) const {
    if (layer >= config_.layer_count) {
      fail("NPU quantization layer index is outside the model");
    }
    return quant_contract(layer + 1U, column);
  }

  bool quant_global_flag(std::uint32_t flag) const {
    return (quant_flags(0U) & flag) != 0U;
  }

  bool quant_layer_flag(std::size_t layer, std::uint32_t flag) const {
    if (layer >= config_.layer_count) {
      fail("NPU quantization layer index is outside the model");
    }
    return (quant_flags(layer + 1U) & flag) != 0U;
  }

  void require_mqr4_artifact_contract() const {
    const TensorView &contract = tensor(NPU_MQR4_ARTIFACT_NAME, kInt8);
    if (contract.rank != 1U || contract.shape[0] != NPU_MQR4_ARTIFACT_BYTES ||
        contract.bytes != NPU_MQR4_ARTIFACT_BYTES) {
      fail("MQR4 artifact contract has the wrong shape");
    }
    const auto word = [&contract](std::size_t index) {
      return load_scalar<std::uint32_t>(contract.data + index * 4U);
    };
    if (word(0U) != NPU_MQR4_ARTIFACT_MAGIC ||
        word(1U) != NPU_MQR4_ARTIFACT_VERSION ||
        word(2U) != NPU_MQR4_ARTIFACT_BYTES ||
        word(3U) != NPU_MQR4_REQUIRED_FLAGS ||
        word(4U) != NPU_MATRIX_MQR4_GROUP_SIZE ||
        // A program compiled for a smaller L1 remains legal on a larger
        // scratchpad. Reject capacity expansion beyond the real target.
        word(5U) == 0U || word(5U) > NPU_REF_L1_BYTES ||
        word(6U) != NPU_MQR4_SOURCE_IEEE754_BINARY32 ||
        word(7U) != NPU_MQR4_WEIGHT_DIRECT_W4 ||
        word(8U) != NPU_MQR4_OUTPUT_DYNAMIC_INT16 ||
        word(9U) != 128U) {
      fail("MQR4 artifact contract is incompatible with this CModel");
    }
    for (std::size_t index = 10U; index < 16U; ++index) {
      if (word(index) != 0U) {
        fail("MQR4 artifact contract reserved words are nonzero");
      }
    }
  }

  float quant_linear_activation_clipping(const std::string &weight_name) const {
    const std::string clip_name = weight_name + ":clip";
    if (!has_tensor(clip_name, kFloat32)) return 1.0F;
    const TensorView &clip = tensor(clip_name, kFloat32);
    if (clip.rank != 1U || clip.shape[0] != 1U ||
        clip.bytes != sizeof(float)) {
      fail("NPU Linear activation clipping tensor has the wrong shape");
    }
    const float value = load_scalar<float>(clip.data);
    if (!std::isfinite(value) || value <= 0.0F || value > 1.0F) {
      fail("NPU Linear activation clipping ratio is invalid");
    }
    return value;
  }

  TemplateView &matrix_template(std::uint32_t rows, std::uint32_t inner,
                                std::uint32_t columns,
                                std::uint32_t linear_bits) {
    const std::uint64_t key = template_key(rows, inner, columns, linear_bits);
    const auto iterator = template_by_shape_.find(key);
    if (iterator == template_by_shape_.end()) {
      fail("deployment package has no NPU program for requested matrix shape " +
           std::to_string(rows) + "x" + std::to_string(inner) + "x" +
           std::to_string(columns) + " INT" + std::to_string(linear_bits));
    }
    return templates_[iterator->second];
  }

  bool has_host_template(std::uint32_t kind, std::uint32_t width,
                         std::uint32_t rows = 1) const {
    return host_by_kind_width_.count(
        host_template_key(kind, width, rows)) != 0;
  }

  TemplateView &host_template(std::uint32_t kind, std::uint32_t width,
                              std::uint32_t rows = 1) {
    const auto found = host_by_kind_width_.find(
        host_template_key(kind, width, rows));
    if (found == host_by_kind_width_.end()) fail("missing integer Host kernel");
    return templates_[found->second];
  }

private:
  float quant_contract(std::size_t row, std::size_t column) const {
    if (!config_.quantized_cpu_reference || column >= kQuantContractColumns) {
      fail("NPU quantization contract is unavailable");
    }
    const TensorView &contract = tensor(
        std::string(kQuantContractName), kFloat32);
    const float value = load_scalar<float>(
        contract.data + (row * kQuantContractColumns + column) * sizeof(float));
    if (!std::isfinite(value) || value <= 0.0F) {
      fail("NPU quantization contract contains an invalid scale");
    }
    return value;
  }

  std::uint32_t quant_flags(std::size_t row) const {
    const float encoded = quant_contract(row, 23U);
    const float rounded = std::nearbyint(encoded);
    if (encoded != rounded || rounded < 0.0F ||
        rounded > static_cast<float>(kQuantKnownFlags)) {
      fail("NPU quantization profile flags are invalid");
    }
    const auto flags = static_cast<std::uint32_t>(rounded);
    if ((flags & ~kQuantKnownFlags) != 0U) {
      fail("NPU quantization profile has unknown flags");
    }
    return flags;
  }

  static std::uint32_t u32(const std::uint8_t *data, std::size_t offset) {
    return load_scalar<std::uint32_t>(data + offset);
  }
  static std::uint64_t u64(const std::uint8_t *data, std::size_t offset) {
    return load_scalar<std::uint64_t>(data + offset);
  }
  static std::uint64_t template_key(std::uint32_t rows, std::uint32_t inner,
                                    std::uint32_t columns,
                                    std::uint32_t linear_bits) {
    return (static_cast<std::uint64_t>(linear_bits == 8U) << 63U) |
           (static_cast<std::uint64_t>(rows) << 52U) |
           (static_cast<std::uint64_t>(inner) << 26U) | columns;
  }

  void validate_config(std::uint32_t vocab_count) const {
    const std::uint64_t query_width =
        static_cast<std::uint64_t>(config_.head_count) * config_.head_dim;
    const std::uint64_t key_value_width =
        static_cast<std::uint64_t>(config_.kv_head_count) * config_.head_dim;
    if (config_.hidden_size == 0 || config_.intermediate_size == 0 ||
        config_.layer_count == 0 || config_.head_count == 0 ||
        config_.kv_head_count == 0 || config_.head_dim == 0 ||
        config_.vocab_size == 0 || vocab_count != config_.vocab_size ||
        config_.hidden_size % 16U != 0U ||
        config_.intermediate_size % 16U != 0U ||
        query_width == 0 || query_width > 4096U || query_width % 16U != 0U ||
        key_value_width == 0 || key_value_width > 4096U ||
        key_value_width % 16U != 0U ||
        config_.head_dim > 256U || config_.head_dim % 2U != 0U ||
        config_.head_count % config_.kv_head_count != 0U ||
        (config_.linear_bits != 4U && config_.linear_bits != 8U) ||
        config_.vocab_chunk == 0U || config_.vocab_chunk > 4096U ||
        (config_.quant_group_size != 0U &&
         (config_.quant_group_size > 4096U ||
          config_.quant_group_size % 16U != 0U)) ||
        config_.prefill_rows == 0 ||
        (config_.prefill_columns > 4096 || config_.prefill_columns % 16 != 0) ||
        (config_.decode_columns > 4096 || config_.decode_columns % 16 != 0) ||
        config_.prefill_rows > 64 || !(config_.epsilon > 0.0F) ||
        !(config_.rope_theta > 1.0)) {
      fail("deployment package does not match the native Qwen profile");
    }
  }

  void load_tensors(std::uint64_t table_offset, std::uint32_t count) {
    const std::uint8_t *table = file_.at(
        table_offset, static_cast<std::uint64_t>(count) * kTensorRecordBytes);
    for (std::uint32_t index = 0; index < count; ++index) {
      const std::uint8_t *row = table + index * kTensorRecordBytes;
      const std::size_t name_length =
          strnlen(reinterpret_cast<const char *>(row), 72);
      if (name_length == 0 || name_length == 72) {
        fail("deployment package contains an invalid tensor name");
      }
      const std::string name(reinterpret_cast<const char *>(row), name_length);
      TensorView tensor;
      tensor.kind = u32(row, 72);
      tensor.rank = u32(row, 76);
      tensor.shape = {u32(row, 80), u32(row, 84), u32(row, 88)};
      const std::uint64_t offset = u64(row, 96);
      tensor.bytes = static_cast<std::size_t>(u64(row, 104));
      tensor.data = file_.at(offset, tensor.bytes);
      if (tensor.rank == 0 || tensor.rank > 3 ||
          !tensors_.emplace(name, tensor).second) {
        fail("deployment package contains an invalid tensor record");
      }
    }
  }

  void load_vocab(std::uint64_t table_offset, std::uint32_t count) {
    const std::uint8_t *table = file_.at(
        table_offset, static_cast<std::uint64_t>(count) * kVocabRecordBytes);
    vocab_.resize(count);
    for (std::uint32_t index = 0; index < count; ++index) {
      const std::uint8_t *row = table + index * kVocabRecordBytes;
      const std::uint64_t offset = u64(row, 0);
      vocab_[index].bytes = u32(row, 8);
      vocab_[index].special = (u32(row, 12) & 1U) != 0;
      vocab_[index].data = file_.at(offset, vocab_[index].bytes);
    }
  }

  void load_merges(std::uint64_t table_offset, std::uint32_t count) {
    const std::uint8_t *table = file_.at(
        table_offset, static_cast<std::uint64_t>(count) * kMergeRecordBytes);
    merges_.reserve(count * 2U);
    for (std::uint32_t index = 0; index < count; ++index) {
      const std::uint8_t *row = table + index * kMergeRecordBytes;
      const std::uint32_t left = u32(row, 0);
      const std::uint32_t right = u32(row, 4);
      const Merge merge{u32(row, 8), u32(row, 12)};
      if (left >= vocab_.size() || right >= vocab_.size() ||
          merge.result >= vocab_.size() ||
          !merges_.emplace(pair_key(left, right), merge).second) {
        fail("deployment package contains an invalid BPE merge");
      }
    }
  }

  static npu_tvm_runtime_binding_t binding(const std::uint8_t *row) {
    npu_tvm_runtime_binding_t result{};
    result.name = "tensor";
    result.base_select = row[0];
    result.dtype = row[1];
    result.rank = row[2];
    result.region_offset = u32(row, 4);
    result.bytes = u32(row, 8);
    for (std::size_t index = 0; index < 5; ++index) {
      result.shape[index] = u32(row, 12 + index * 4);
    }
    return result;
  }

  void load_templates(std::uint64_t table_offset, std::uint32_t count) {
    const std::uint8_t *table = file_.at(
        table_offset, static_cast<std::uint64_t>(count) * kTemplateIndexBytes);
    templates_.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
      const std::uint8_t *entry = table + index * kTemplateIndexBytes;
      const std::uint64_t block_offset = u64(entry, 16);
      const std::uint64_t block_bytes = u64(entry, 24);
      const std::uint8_t *header = file_.at(block_offset, kTemplateHeaderBytes);
      if (u32(entry, 0) != u32(header, 0) || u32(entry, 4) != u32(header, 4) ||
          u32(entry, 8) != u32(header, 8) ||
          u32(entry, 12) != u32(header, 12)) {
        fail("deployment package template index is inconsistent");
      }
      TemplateView value;
      value.rows = u32(header, 0);
      value.inner = u32(header, 4);
      value.columns = u32(header, 8);
      value.operation_kind = u32(header, 12);
      value.constant_bytes = u32(header, 16);
      const std::uint32_t command_count = u32(header, 28);
      const std::uint32_t command_id_count = u32(header, 32);
      const std::uint32_t input_count = u32(header, 36);
      const std::uint32_t output_count = u32(header, 40);
      const std::uint32_t batch_count = u32(header, 44);
      const std::uint32_t segment_count = u32(header, 48);
      const std::uint32_t patch_count = u32(header, 52);
      const std::uint32_t panel_count = u32(header, 120);
      std::uint64_t cursor = aligned(block_offset + kTemplateHeaderBytes);
      const std::uint8_t *commands = file_.at(cursor, command_count * 16ULL);
      cursor = aligned(cursor + command_count * 16ULL);
      const std::uint8_t *ids = file_.at(cursor, command_id_count * 2ULL);
      value.command_ids.reserve(command_id_count);
      for (std::uint32_t item = 0; item < command_id_count; ++item) {
        value.command_ids.push_back(
            load_scalar<std::uint16_t>(ids + item * 2U));
      }
      cursor = aligned(cursor + command_id_count * 2ULL);
      const std::uint8_t *bindings =
          file_.at(cursor, (input_count + output_count) * 32ULL);
      for (std::uint32_t item = 0; item < input_count; ++item) {
        value.inputs.push_back(binding(bindings + item * 32U));
      }
      for (std::uint32_t item = 0; item < output_count; ++item) {
        value.outputs.push_back(binding(bindings + (input_count + item) * 32U));
      }
      cursor = aligned(cursor + (input_count + output_count) * 32ULL);
      const std::uint8_t *batch_rows = file_.at(cursor, batch_count * 16ULL);
      for (std::uint32_t item = 0; item < batch_count; ++item) {
        const std::uint8_t *row = batch_rows + item * 16U;
        npu_tvm_runtime_batch_t batch{};
        batch.command_offset = u32(row, 0);
        batch.command_count = u32(row, 4);
        batch.command_id_offset = u32(row, 8);
        batch.host_sync_before = row[12];
        batch.host_sync_after = row[13];
        batch.contains_event_rearm = row[14];
        value.batches.push_back(batch);
      }
      cursor = aligned(cursor + batch_count * 16ULL);
      const std::uint8_t *segments = file_.at(cursor, segment_count * 8ULL);
      for (std::uint32_t item = 0; item < segment_count; ++item) {
        value.segments.push_back(
            Segment{u32(segments, item * 8U), u32(segments, item * 8U + 4U)});
      }
      cursor = aligned(cursor + segment_count * 8ULL);
      const std::uint8_t *patches = file_.at(cursor, patch_count * 8ULL);
      for (std::uint32_t item = 0; item < patch_count; ++item) {
        value.patches.push_back(
            Patch{u32(patches, item * 8U), patches[item * 8U + 4U]});
      }
      cursor = aligned(cursor + patch_count * 8ULL);
      const std::uint8_t *panels = file_.at(cursor, panel_count * 52ULL);
      for (std::uint32_t item = 0; item < panel_count; ++item) {
        const std::uint8_t *row = panels + item * 52U;
        npu_tvm_runtime_direct_panel_t panel{};
        panel.m = u32(row, 0);
        panel.n = u32(row, 4);
        panel.k = u32(row, 8);
        panel.dtype = row[12];
        panel.source_base_select = row[13];
        panel.destination_base_select = row[14];
        panel.packed_a_base_select = row[15];
        panel.packed_c_base_select = row[16];
        panel.output_dtype = row[17];
        panel.compact_a = row[18];
        panel.source_region_offset = u32(row, 20);
        panel.source_bytes = u32(row, 24);
        panel.destination_region_offset = u32(row, 28);
        panel.destination_bytes = u32(row, 32);
        panel.packed_a_region_offset = u32(row, 36);
        panel.packed_a_bytes = u32(row, 40);
        panel.packed_c_region_offset = u32(row, 44);
        panel.packed_c_bytes = u32(row, 48);
        if (panel.m != value.rows || panel.n != value.columns ||
            panel.k != value.inner ||
            (panel.dtype != NPU_DRV_DTYPE_INT4 &&
             panel.dtype != NPU_DRV_DTYPE_INT8) ||
            panel.m == 0 || panel.m > 64 ||
            panel.n == 0 || panel.n > 4096 || panel.k == 0) {
          fail("deployment Direct panel does not match its matrix template");
        }
        value.direct_panels.push_back(panel);
      }
      cursor = aligned(cursor + panel_count * 52ULL);
      if (cursor > block_offset + block_bytes ||
          value.operation_kind > 10U || u32(header, 124) != 0U || panel_count > 1U ||
          value.outputs.size() != 1U ||
          (value.operation_kind == 0U &&
           (value.inputs.size() != 1U || value.segments.size() != 1U))) {
        fail("deployment package contains an invalid NPU template");
      }
      if (value.operation_kind != 0) {
        const bool statistic = value.operation_kind == 1;
        const bool softmax = value.operation_kind == 6;
        const bool rope = value.operation_kind == 7;
        const bool head_norm_rope = value.operation_kind == 8;
        const bool fp32_mac = value.operation_kind == 9;
        const bool argmax = value.operation_kind == 10;
        const std::size_t expected_segments =
            (statistic || softmax || rope || fp32_mac || argmax) ? 0 :
            (value.operation_kind == 4 ? 2 : 1);
        if ((fp32_mac ? value.rows == 0 || value.rows > 64
                      : value.rows != 1) ||
            value.inner == 0 ||
            (argmax ? value.inner > (1U << 18U)
                    : value.inner > 16384U) ||
            value.columns != value.inner || panel_count != 0 ||
            (fp32_mac ?
                 (value.inputs.size() != 3U && value.inputs.size() != 4U) :
                 value.inputs.size() != ((statistic || softmax || argmax) ? 1U :
                                         (head_norm_rope ? 3U : 2U))) ||
            (softmax
                 ? value.segments.size() > 1U
                 : value.segments.size() != expected_segments))
          fail("invalid integer Host kernel layout");
        for (std::size_t input_index = 0;
             input_index < value.inputs.size(); ++input_index) {
          const auto &binding = value.inputs[input_index];
          const bool rms_gamma =
              (value.operation_kind == 5U || head_norm_rope) &&
              input_index == 1U;
          if (fp32_mac || argmax) {
            const bool feature_scale = input_index == 1U;
            const bool row_scale = value.inputs.size() == 4U &&
                input_index == 2U;
            if (binding.rank != 2 ||
                binding.shape[0] !=
                    (argmax || feature_scale ? 1U : value.rows) ||
                binding.shape[1] !=
                    (argmax ? value.inner : (row_scale ? 4U : value.inner)) ||
                binding.dtype != NPU_DRV_DTYPE_INT32)
              fail("invalid binary32 Host input binding");
          } else if ((!rms_gamma &&
                      (binding.rank != 2 || binding.shape[0] != 1 ||
                       binding.shape[1] != value.inner)) ||
                     (rms_gamma &&
                      (binding.rank != 1 ||
                       binding.shape[0] != value.inner)) ||
                     (binding.dtype != NPU_DRV_DTYPE_INT16 &&
                      !(value.operation_kind == 4U &&
                        binding.dtype == NPU_DRV_DTYPE_INT8))) {
            fail("invalid integer Host input binding");
          }
        }
        const auto &output = value.outputs.front();
        if (output.rank != 2 ||
            output.shape[0] != (fp32_mac ? value.rows : 1U) ||
            output.shape[1] != ((statistic || argmax) ? 1U : value.inner) ||
            output.dtype != ((statistic || fp32_mac || argmax)
                                  ? NPU_DRV_DTYPE_INT32
                                  : (value.operation_kind == 4U &&
                                             value.inputs.front().dtype ==
                                                 NPU_DRV_DTYPE_INT8
                                         ? NPU_DRV_DTYPE_INT8
                                         : NPU_DRV_DTYPE_INT16)))
          fail("invalid integer Host output binding");
        for (const auto &segment : value.segments) {
          if (segment.bytes != 64 || segment.offset % 64 != 0 ||
              segment.offset > value.constant_bytes ||
              segment.bytes > value.constant_bytes - segment.offset)
            fail("invalid integer Host parameter segment");
        }
      }
      if (value.operation_kind == 0U) {
        const std::uint8_t dtype = value.direct_panels.empty()
            ? value.inputs.front().dtype
            : value.direct_panels.front().dtype;
        if (dtype != value.inputs.front().dtype ||
            (dtype != NPU_DRV_DTYPE_INT4 && dtype != NPU_DRV_DTYPE_INT8)) {
          fail("matrix template has inconsistent input precision");
        }
        value.linear_bits = dtype == NPU_DRV_DTYPE_INT4 ? 4U : 8U;
      }
      value.model.abi_version = NPU_TVM_RUNTIME_ABI_VERSION;
      value.model.model_name = "qwen3_linear";
      value.model.command_bytes = commands;
      value.model.command_count = command_count;
      value.model.command_ids = value.command_ids.data();
      value.model.command_id_count = command_id_count;
      value.model.weight_bytes = value.constant_bytes;
      value.model.weight_base_select =
          static_cast<std::uint8_t>(u32(header, 20));
      value.model.weight_region_offset = u32(header, 24);
      for (std::size_t region = 0; region < 6; ++region) {
        value.model.region_bytes[region] = u32(header, 96 + region * 4U);
      }
      value.model.inputs = value.inputs.data();
      value.model.input_count = input_count;
      value.model.outputs = value.outputs.data();
      value.model.output_count = output_count;
      value.model.direct_panel_count = panel_count;
      value.model.batches = value.batches.data();
      value.model.batch_count = batch_count;
      value.model.l1_base = u32(header, 56);
      value.model.l1_bytes = u32(header, 60);
      value.model.l1_banks = u32(header, 64);
      value.model.ddr_region_capacity_bytes = u32(header, 68);
      value.model.task_entries = static_cast<std::uint16_t>(u32(header, 72));
      value.model.mt = static_cast<std::uint8_t>(u32(header, 76));
      value.model.kt = static_cast<std::uint8_t>(u32(header, 80));
      value.model.nt = static_cast<std::uint8_t>(u32(header, 84));
      value.model.base_mul_rows = static_cast<std::uint8_t>(u32(header, 88));
      value.model.base_mul_cols = static_cast<std::uint8_t>(u32(header, 92));
      const std::uint64_t key = template_key(
          value.rows, value.inner, value.columns, value.linear_bits);
      const bool inserted = value.operation_kind == 0
          ? template_by_shape_.emplace(key, templates_.size()).second
          : host_by_kind_width_.emplace(
                host_template_key(value.operation_kind, value.inner,
                                  value.rows),
                templates_.size()).second;
      if (!inserted) {
        fail("deployment package contains a duplicate NPU template");
      }
      templates_.push_back(std::move(value));
      TemplateView &stored = templates_.back();
      stored.model.command_ids = stored.command_ids.data();
      stored.model.inputs = stored.inputs.data();
      stored.model.outputs = stored.outputs.data();
      stored.model.batches = stored.batches.data();
      stored.model.direct_panels = stored.direct_panels.data();
    }
  }

  MappedFile file_;
  Config config_;
  std::unordered_map<std::string, TensorView> tensors_;
  std::vector<VocabView> vocab_;
  std::array<std::uint32_t, 256> byte_token_ids_{};
  std::unordered_map<std::uint64_t, Merge> merges_;
  std::vector<TemplateView> templates_;
  std::unordered_map<std::uint64_t, std::size_t> host_by_kind_width_;
  std::unordered_map<std::uint64_t, std::size_t> template_by_shape_;
};

class Tokenizer {
public:
  explicit Tokenizer(const Package &package)
      : package_(package), normalizer_(create_normalizer()),
        pattern_(compile_pattern()) {}

  ~Tokenizer() { pcre2_code_free(pattern_); }

  std::vector<std::uint32_t> encode(const std::string &text) const {
    UErrorCode status = U_ZERO_ERROR;
    const icu::UnicodeString source = icu::UnicodeString::fromUTF8(text);
    icu::UnicodeString normalized;
    normalizer_->normalize(source, normalized, status);
    if (U_FAILURE(status)) {
      fail("ICU could not normalize terminal input");
    }
    std::string utf8;
    normalized.toUTF8String(utf8);
    std::vector<std::uint32_t> result;
    pcre2_match_data *match_data =
        pcre2_match_data_create_from_pattern(pattern_, nullptr);
    if (match_data == nullptr) {
      fail("PCRE2 could not allocate tokenizer match data");
    }
    std::size_t position = 0;
    while (position < utf8.size()) {
      const int count = pcre2_match(
          pattern_, reinterpret_cast<PCRE2_SPTR>(utf8.data()), utf8.size(),
          position, PCRE2_NO_UTF_CHECK, match_data, nullptr);
      if (count < 0) {
        pcre2_match_data_free(match_data);
        fail("Qwen tokenizer pre-tokenizer did not cover UTF-8 input");
      }
      PCRE2_SIZE *range = pcre2_get_ovector_pointer(match_data);
      if (range[0] != position || range[1] <= range[0]) {
        pcre2_match_data_free(match_data);
        fail("Qwen tokenizer produced a non-contiguous match");
      }
      append_piece(std::string_view(utf8).substr(range[0], range[1] - range[0]),
                   result);
      position = range[1];
    }
    pcre2_match_data_free(match_data);
    return result;
  }

  std::string decode_token(std::uint32_t token) const {
    if (token >= package_.vocab().size()) {
      fail("model emitted a token outside the vocabulary");
    }
    const VocabView &value = package_.vocab()[token];
    if (value.special) {
      return {};
    }
    return std::string(reinterpret_cast<const char *>(value.data), value.bytes);
  }

private:
  static const icu::Normalizer2 *create_normalizer() {
    UErrorCode status = U_ZERO_ERROR;
    const icu::Normalizer2 *value = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status) || value == nullptr) {
      fail("ICU NFC normalizer is unavailable");
    }
    return value;
  }

  static pcre2_code *compile_pattern() {
    static constexpr char expression[] =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|"
        "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|"
        "\\s+(?!\\S)|\\s+";
    int error = 0;
    PCRE2_SIZE offset = 0;
    pcre2_code *value = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(expression), PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr);
    if (value == nullptr) {
      fail("PCRE2 could not compile the Qwen pre-tokenizer expression");
    }
    return value;
  }

  void append_piece(std::string_view piece,
                    std::vector<std::uint32_t> &output) const {
    std::vector<std::uint32_t> symbols;
    symbols.reserve(piece.size());
    for (const unsigned char byte : piece) {
      symbols.push_back(package_.byte_token_ids()[byte]);
    }
    while (symbols.size() > 1) {
      std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
      std::uint64_t best_pair = 0;
      bool found = false;
      for (std::size_t index = 0; index + 1 < symbols.size(); ++index) {
        const std::uint64_t key = pair_key(symbols[index], symbols[index + 1]);
        const auto iterator = package_.merges().find(key);
        if (iterator != package_.merges().end() &&
            iterator->second.rank < best_rank) {
          best_rank = iterator->second.rank;
          best_pair = key;
          found = true;
        }
      }
      if (!found) {
        break;
      }
      const Merge merge = package_.merges().at(best_pair);
      std::vector<std::uint32_t> next;
      next.reserve(symbols.size());
      for (std::size_t index = 0; index < symbols.size();) {
        if (index + 1 < symbols.size() &&
            pair_key(symbols[index], symbols[index + 1]) == best_pair) {
          next.push_back(merge.result);
          index += 2;
        } else {
          next.push_back(symbols[index]);
          ++index;
        }
      }
      symbols.swap(next);
    }
    output.insert(output.end(), symbols.begin(), symbols.end());
  }

  const Package &package_;
  const icu::Normalizer2 *normalizer_;
  pcre2_code *pattern_;
};

float bfloat16_to_float(const std::uint8_t *source) {
  const std::uint32_t bits =
      static_cast<std::uint32_t>(load_scalar<std::uint16_t>(source)) << 16U;
  return load_scalar<float>(reinterpret_cast<const std::uint8_t *>(&bits));
}

float float16_to_float(const std::uint8_t *source) {
  const std::uint16_t half = load_scalar<std::uint16_t>(source);
  const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
  const std::uint32_t exponent = (half >> 10U) & 0x1FU;
  const std::uint32_t fraction = half & 0x03FFU;
  std::uint32_t bits = sign;
  if (exponent == 0U) {
    if (fraction != 0U) {
      std::uint32_t normalized = fraction;
      std::uint32_t shift = 0U;
      while ((normalized & 0x0400U) == 0U) {
        normalized <<= 1U;
        ++shift;
      }
      normalized &= 0x03FFU;
      bits |= (113U - shift) << 23U;
      bits |= normalized << 13U;
    }
  } else if (exponent == 0x1FU) {
    bits |= 0x7F800000U | (fraction << 13U);
  } else {
    bits |= (exponent + 112U) << 23U;
    bits |= fraction << 13U;
  }
  return load_scalar<float>(reinterpret_cast<const std::uint8_t *>(&bits));
}

std::vector<float> float_tensor(const TensorView &tensor) {
  if ((tensor.kind != kBfloat16 && tensor.kind != kFloat16) ||
      tensor.bytes % 2U != 0U) {
    fail("invalid 16-bit floating tensor in deployment package");
  }
  std::vector<float> result(tensor.bytes / 2U);
  for (std::size_t index = 0; index < result.size(); ++index) {
    const std::uint8_t *source = tensor.data + index * 2U;
    result[index] = tensor.kind == kBfloat16
        ? bfloat16_to_float(source) : float16_to_float(source);
  }
  return result;
}

class RtlSimPlatform {
public:
  RtlSimPlatform() {
    library_ = ::dlopen("libqwen3_rtl_sim.so", RTLD_NOW | RTLD_LOCAL);
    if (library_ == nullptr) {
      const char *reason = ::dlerror();
      fail("cannot load libqwen3_rtl_sim.so; run "
           "'make qwen3-chat-rtl-build' first: " +
           std::string(reason == nullptr ? "unknown dynamic-loader error"
                                         : reason));
    }
    try {
      initialize_ = symbol<Initialize>("qwen3_rtl_sim_platform_init");
      shutdown_ = symbol<Shutdown>("qwen3_rtl_sim_platform_shutdown");
      cycles_ = symbol<Counter>("qwen3_rtl_sim_cycles");
      eval_nanoseconds_ =
          symbol<Counter>("qwen3_rtl_sim_eval_nanoseconds");
      memory_reads_ = symbol<Counter>("qwen3_rtl_sim_memory_reads");
      memory_writes_ = symbol<Counter>("qwen3_rtl_sim_memory_writes");
      last_query_snapshot_ =
          symbol<Counter>("qwen3_rtl_sim_last_query_snapshot");
      last_task_error_ =
          symbol<Counter>("qwen3_rtl_sim_last_task_error");
      last_submit_error_ =
          symbol<Counter>("qwen3_rtl_sim_last_submit_error");
      protocol_error_ = symbol<Flag>("qwen3_rtl_sim_protocol_error");
      last_error_ = symbol<LastError>("qwen3_rtl_sim_last_error");
      if (initialize_() != 0) {
        const char *detail = last_error_();
        fail("cannot initialize the RTL simulation platform: " +
             std::string(detail == nullptr || detail[0] == '\0'
                             ? "unknown RTL simulation error"
                             : detail));
      }
      initialized_ = true;
    } catch (...) {
      ::dlclose(library_);
      library_ = nullptr;
      throw;
    }
  }

  ~RtlSimPlatform() {
    if (initialized_) {
      shutdown_();
    }
    if (library_ != nullptr) {
      ::dlclose(library_);
    }
  }

  RtlSimPlatform(const RtlSimPlatform &) = delete;
  RtlSimPlatform &operator=(const RtlSimPlatform &) = delete;

  std::uint64_t cycles() const { return cycles_(); }
  std::uint64_t eval_nanoseconds() const { return eval_nanoseconds_(); }
  std::string failure_detail() const {
    const std::uint64_t task_error = last_task_error_();
    const std::uint64_t submit_error = last_submit_error_();
    const std::uint8_t task_status =
        static_cast<std::uint8_t>((task_error >> 4U) & 0xffU);
    const std::uint16_t command_id =
        static_cast<std::uint16_t>((task_error >> 12U) & 0x0fffU);
    std::ostringstream detail;
    if (task_error != 0U) {
      detail << ", RTL task command_id=" << command_id
             << ", task_status=" << status_name(task_status)
             << "(0x" << std::hex << static_cast<unsigned int>(task_status)
             << std::dec << ')';
    }
    if (submit_error != 0U) {
      const std::uint16_t submit_command_id = static_cast<std::uint16_t>(
          submit_error & NPU_DRV_MAX_COMMAND_ID);
      const std::uint8_t submit_status =
          static_cast<std::uint8_t>((submit_error >> 12U) & 0xffU);
      detail << ", RTL command acceptance command_id=" << submit_command_id
             << ", status=" << status_name(submit_status)
             << "(0x" << std::hex << static_cast<unsigned int>(submit_status)
             << std::dec << ')';
    }
    const char *platform_error = last_error_();
    if (platform_error != nullptr && platform_error[0] != '\0') {
      detail << ", platform_error=" << platform_error;
    }
    detail << ", cycles=" << cycles_()
           << ", memory_reads=" << memory_reads_()
           << ", memory_writes=" << memory_writes_()
           << ", protocol_error=" << protocol_error_()
           << ", debug_snapshot=0x" << std::hex << last_query_snapshot_();
    return detail.str();
  }

private:
  using Initialize = int (*)();
  using Shutdown = void (*)();
  using Counter = std::uint64_t (*)();
  using Flag = int (*)();
  using LastError = const char *(*)();

  static const char *status_name(std::uint8_t status) {
    switch (status) {
    case 0x00:
      return "SUCCESS";
    case 0x01:
      return "ILLEGAL_OPCODE";
    case 0x02:
      return "BAD_DESC";
    case 0x03:
      return "BAD_SHAPE";
    case 0x04:
      return "ADDR_FAULT";
    case 0x05:
      return "BUS_DECERR";
    case 0x06:
      return "BUS_SLVERR";
    case 0x07:
      return "DTYPE_UNSUPPORTED";
    case 0x08:
      return "DEPENDENCY_FAILED";
    case 0x09:
      return "TIMEOUT";
    case 0x0a:
      return "ABORTED";
    case 0x0b:
      return "L1_ECC_UNCORRECTABLE";
    case 0x0c:
      return "NUMERIC_EXCEPTION";
    case 0x0d:
      return "ADDR_OVERLAP";
    default:
      return "UNKNOWN";
    }
  }

  template <typename Function> Function symbol(const char *name) {
    ::dlerror();
    void *address = ::dlsym(library_, name);
    const char *reason = ::dlerror();
    if (reason != nullptr || address == nullptr) {
      fail("RTL simulation plugin has no symbol " + std::string(name) +
           ": " +
           std::string(reason == nullptr ? "unknown dynamic-loader error"
                                         : reason));
    }
    static_assert(sizeof(Function) == sizeof(address));
    Function function{};
    std::memcpy(&function, &address, sizeof(function));
    return function;
  }

  void *library_ = nullptr;
  Initialize initialize_ = nullptr;
  Shutdown shutdown_ = nullptr;
  Counter cycles_ = nullptr;
  Counter eval_nanoseconds_ = nullptr;
  Counter memory_reads_ = nullptr;
  Counter memory_writes_ = nullptr;
  Counter last_query_snapshot_ = nullptr;
  Counter last_task_error_ = nullptr;
  Counter last_submit_error_ = nullptr;
  Flag protocol_error_ = nullptr;
  LastError last_error_ = nullptr;
  bool initialized_ = false;
};

void rms_norm_in_place(std::vector<float> &, std::size_t, std::size_t,
                       const std::vector<float> &, float);
void add_in_place(std::vector<float> &, const std::vector<float> &);
void causal_softmax_in_place(
    std::vector<float> &, std::int64_t, std::size_t);

class LinearEngine {
public:
  using QParams = std::array<std::int32_t, 16>;

  struct Mqr4CycleBreakdown {
    std::uint64_t program_cycles = 0U;
    std::uint64_t dma_active_cycles = 0U;
    std::uint64_t dynamic_a8_active_cycles = 0U;
    std::uint64_t accum_active_cycles = 0U;
    std::uint64_t reduce_active_cycles = 0U;
    std::uint64_t final_active_cycles = 0U;
    std::uint64_t fp32_mac_active_cycles = 0U;
    std::uint64_t active_pe_slots = 0U;
    std::uint64_t available_pe_slots = 0U;
    std::uint64_t dma_ddr_read_bytes = 0U;
    std::uint64_t dma_ddr_write_bytes = 0U;
    std::uint64_t dma_l1_to_l1_bytes = 0U;
    std::uint64_t dma_weight_bytes = 0U;
    std::uint64_t dma_profile_bytes = 0U;
    std::uint64_t dma_activation_bytes = 0U;
    std::uint64_t dma_wide_bytes = 0U;
    std::uint64_t dma_shift_bytes = 0U;
    std::uint64_t dma_output_bytes = 0U;
    std::uint64_t dma_bias_bytes = 0U;
    std::uint64_t dma_constant_bytes = 0U;
    std::uint64_t unique_weight_bytes = 0U;
    std::uint64_t unique_profile_bytes = 0U;
  };

  LinearEngine(Package &package, const std::string &backend)
      : package_(package), use_npu_(backend != "cpu"),
        use_shared_integer_kernels_(
            backend == "cpu" && package.config().quantized_cpu_reference) {
    mqr4_cmodel_ = backend == "cmodel" &&
        package_.config().quantized_cpu_reference;
    if (mqr4_cmodel_) {
      if (package_.config().quant_group_size !=
              NPU_MATRIX_MQR4_GROUP_SIZE ||
          !package_.quant_global_flag(kQuantFlagDynamicLinearA8) ||
          !package_.quant_global_flag(kQuantFlagFp32SwiGlu) ||
          !package_.quant_global_flag(kQuantFlagLmHeadInt16) ||
          !package_.quant_global_flag(kQuantFlagSingleRoundGroupAccum) ||
          !package_.quant_global_flag(kQuantFlagFp32Attention) ||
          !package_.quant_global_flag(kQuantFlagFp32BlockOps) ||
          !package_.quant_global_flag(kQuantFlagDynamicLinearOutput) ||
          package_.quant_global_flag(kQuantFlagGroupDynamicLinearA8) ||
          package_.quant_global_flag(kQuantFlagFp32GroupAccum) ||
          !package_.quant_global_flag(kQuantFlagMatrixCommonShiftAccum)) {
        fail("the CModel MQR4 backend requires the v20 token-dynamic contract");
      }
      package_.require_mqr4_artifact_contract();
      // MQR4 owns only Linear.  Leave RoPE, normalization, attention,
      // residual and SwiGLU on the synchronized FP32 block implementation.
      use_npu_ = false;
    }
    if (use_npu_ && package_.config().awq_cpu_reference && !mqr4_cmodel_) {
      fail("the AWQ CPU reference package has no complete NPU command graph; use the AWQ composition for staged Matrix validation");
    }
    if ((backend == "cmodel" && !mqr4_cmodel_) ||
        use_shared_integer_kernels_) {
#ifdef QWEN3_CMODEL_PLATFORM
      if (tvm_npu_test_platform_init() != 0) {
        fail("cannot initialize the shared integer CModel platform");
      }
      owns_platform_ = true;
#else
      fail("this executable was built without a registered NPU platform");
#endif
    } else if (backend == "rtl_sim") {
      rtl_platform_ = std::make_unique<RtlSimPlatform>();
    } else if (backend != "cpu" && !mqr4_cmodel_) {
      fail("unknown linear execution backend: " + backend);
    }
  }

  ~LinearEngine() {
#ifdef QWEN3_CMODEL_PLATFORM
    if (owns_platform_) {
      tvm_npu_test_platform_shutdown();
    }
#endif
  }

  std::uint64_t rtl_cycles() const {
    if (mqr4_cmodel_) return mqr4_estimated_cycles_;
    return rtl_platform_ == nullptr ? 0U : rtl_platform_->cycles();
  }

  Mqr4CycleBreakdown mqr4_cycle_breakdown() const {
    Mqr4CycleBreakdown result = mqr4_cycle_breakdown_;
    result.program_cycles = mqr4_estimated_cycles_;
    result.unique_weight_bytes = mqr4_unique_weight_bytes_;
    result.unique_profile_bytes = mqr4_unique_profile_bytes_;
    return result;
  }

  std::uint64_t rtl_eval_nanoseconds() const {
    return rtl_platform_ == nullptr ? 0U
                                    : rtl_platform_->eval_nanoseconds();
  }

  const char *profile_backend_name() const {
    if (mqr4_cmodel_)
      return "cmodel_mqr4_compact_v3_complete_dma_prefetch";
    if (use_shared_integer_kernels_) return "quant_cpu";
    if (!use_npu_) return "cpu";
    return rtl_platform_ == nullptr ? "cmodel" : "rtl_sim";
  }

  bool quantized_cpu_reference() const {
    return (!use_npu_ || mqr4_cmodel_) &&
        package_.config().quantized_cpu_reference;
  }

  bool mqr4_cmodel() const { return mqr4_cmodel_; }

  bool hardware_float_reference() const {
    return quantized_cpu_reference() &&
        package_.has_tensor("rope.coefficients.fp32", kFloat32);
  }
  HardwareFloatOps &hardware_float_ops() {
    if (!hardware_float_ops_) hardware_float_ops_ = std::make_unique<HardwareFloatOps>();
    return *hardware_float_ops_;
  }

  void quantize_static(std::vector<float> &values, float scale,
                       int bits) {
    if (!std::isfinite(scale) || scale <= 0.0F ||
        (bits != 8 && bits != 16)) {
      fail("invalid static quantization boundary");
    }
    if (hardware_float_reference()) {
      hardware_float_ops().quantize_static(values, scale, bits);
      return;
    }
    const double lower = bits == 8 ? -128.0 : -32768.0;
    const double upper = bits == 8 ? 127.0 : 32767.0;
    for (float &value : values) {
      if (!std::isfinite(value)) {
        fail("non-finite value at static quantization boundary");
      }
      const double code = std::max(
          lower, std::min(
              upper, std::nearbyint(static_cast<double>(value) / scale)));
      value = static_cast<float>(code * scale);
    }
  }

  void requantize_static(std::vector<float> &values, float input_scale,
                         float output_scale, int input_bits,
                         int output_bits) const {
    if (!use_shared_integer_kernels_ || !std::isfinite(input_scale) ||
        input_scale <= 0.0F || !std::isfinite(output_scale) ||
        output_scale <= 0.0F ||
        (input_bits != 8 && input_bits != 16) ||
        (output_bits != 8 && output_bits != 16)) {
      fail("invalid static integer requantization boundary");
    }
    const std::int32_t input_min = input_bits == 8 ? -128 : -32768;
    const std::int32_t input_max = input_bits == 8 ? 127 : 32767;
    const std::int32_t output_min = output_bits == 8 ? -128 : -32768;
    const std::int32_t output_max = output_bits == 8 ? 127 : 32767;
    const auto fixed = q31_general(
        static_cast<double>(input_scale) / output_scale);
    const std::int32_t maximum_left_shift = input_bits == 8 ? 23 : 15;
    if (fixed.second > maximum_left_shift) {
      fail("static integer requantization can overflow its input dtype");
    }
    for (float &value : values) {
      const std::int32_t input =
          quantized_code(value, input_scale, input_min, input_max);
      const std::int32_t output = std::max(
          output_min, std::min(
              output_max,
              multiply_quantized(input, fixed.first, fixed.second)));
      value = static_cast<float>(output) * output_scale;
    }
  }

  void rms_norm_static(std::vector<float> &values, std::size_t rows,
                       std::size_t width, const std::vector<float> &gamma,
                       float input_scale, float output_scale,
                       float epsilon) {
    if (!use_shared_integer_kernels_ || width == 0U ||
        values.size() != rows * width || gamma.size() != width ||
        !package_.has_host_template(5U, width)) {
      fail("static quantized RMSNorm kernel is unavailable");
    }
    float gamma_maximum = 0.0F;
    for (const float value : gamma) {
      gamma_maximum = std::max(gamma_maximum, std::fabs(value));
    }
    const float gamma_scale = std::max(
        gamma_maximum / 32767.0F, std::ldexp(1.0F, -24));
    std::vector<std::int16_t> gamma_codes(width);
    for (std::size_t index = 0; index < width; ++index) {
      gamma_codes[index] = static_cast<std::int16_t>(std::max(
          -32767.0, std::min(32767.0,
              std::nearbyint(static_cast<double>(gamma[index]) /
                             gamma_scale))));
    }
    QParams params{};
    params[0] = 0x314d4e51;
    params[1] = float_word(input_scale);
    params[2] = float_word(gamma_scale);
    params[4] = float_word(output_scale);
    params[5] = float_word(epsilon);
    for (std::size_t row = 0; row < rows; ++row) {
      std::vector<std::int16_t> input(width);
      std::vector<std::int16_t> output(width);
      for (std::size_t index = 0; index < width; ++index) {
        input[index] = static_cast<std::int16_t>(std::max(
            -32768.0, std::min(32767.0,
                std::nearbyint(
                    static_cast<double>(values[row * width + index]) /
                    input_scale))));
      }
      execute_host(
          5U, width, {input.data(), gamma_codes.data()}, {params},
          output.data());
      for (std::size_t index = 0; index < width; ++index) {
        values[row * width + index] =
            static_cast<float>(output[index]) * output_scale;
      }
    }
  }

  void residual_static(std::vector<float> &values,
                       const std::vector<float> &other, std::size_t width,
                       float input0_scale, float input1_scale,
                       float output_scale) {
    if (!use_shared_integer_kernels_ || values.size() != other.size() ||
        width == 0U || values.size() % width != 0U ||
        !package_.has_host_template(2U, width)) {
      fail("static quantized residual kernel is unavailable");
    }
    const double twice_max =
        2.0 * std::max<double>(input0_scale, input1_scale);
    const auto multiplier0 = q31(input0_scale / twice_max);
    const auto multiplier1 = q31(input1_scale / twice_max);
    const auto output_multiplier = q31(
        twice_max / (32768.0 * static_cast<double>(output_scale)));
    QParams params{};
    params[0] = 0x31444151;
    params[4] = multiplier0.first;
    params[5] = multiplier1.first;
    params[6] = output_multiplier.first;
    params[7] = multiplier0.second;
    params[8] = multiplier1.second;
    params[9] = output_multiplier.second;
    params[10] = 15;
    params[11] = -32768;
    params[12] = 32767;
    for (std::size_t start = 0; start < values.size(); start += width) {
      std::vector<std::int16_t> input0(width);
      std::vector<std::int16_t> input1(width);
      std::vector<std::int16_t> output(width);
      for (std::size_t index = 0; index < width; ++index) {
        input0[index] = static_cast<std::int16_t>(std::max(
            -32768.0, std::min(32767.0,
                std::nearbyint(static_cast<double>(values[start + index]) /
                               input0_scale))));
        input1[index] = static_cast<std::int16_t>(std::max(
            -32768.0, std::min(32767.0,
                std::nearbyint(static_cast<double>(other[start + index]) /
                               input1_scale))));
      }
      execute_host(
          2U, width, {input0.data(), input1.data()}, {params}, output.data());
      for (std::size_t index = 0; index < width; ++index) {
        values[start + index] =
            static_cast<float>(output[index]) * output_scale;
      }
    }
  }

  std::vector<float> linear(const std::vector<float> &source, std::size_t rows,
                            const std::string &weight_name) {
    const TensorView &weight = package_.tensor(weight_name);
    if (weight.kind == kFloat16) {
      if (use_npu_) {
        fail("the AWQ CPU reference package cannot execute on an NPU backend");
      }
      std::vector<float> result = execute_float16(weight, source, rows);
      apply_bias(weight_name, result, weight.shape[0]);
      return result;
    }
    const TensorView &scale = package_.tensor(weight_name + ":scale", kFloat32);
    const std::size_t bits =
        (weight.kind == kPackedInt4 || weight.kind == kDirectInt4)
            ? 4U
            : (weight.kind == kPackedInt8 || weight.kind == kDirectInt8)
                  ? 8U
                  : 0U;
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    const std::size_t group_size = package_.config().quant_group_size == 0U
        ? inner : package_.config().quant_group_size;
    const std::size_t group_count = (inner + group_size - 1U) / group_size;
    const bool legacy_scale = package_.config().quant_group_size == 0U;
    if (package_.config().awq_cpu_reference) {
      if (use_npu_ && !mqr4_cmodel_) {
        fail("the AWQ CPU reference package cannot execute on an NPU backend");
      }
      std::vector<float> result = mqr4_cmodel_
          ? execute_mqr4_awq(
                weight_name, weight, scale, source, rows,
                group_size, group_count, bits)
          : package_.config().quantized_cpu_reference
          ? execute_quantized_awq(
                weight_name, weight, scale, source, rows,
                group_size, group_count, bits)
          : execute_awq(
                weight_name, weight, scale, source, rows,
                group_size, group_count, bits);
      if (!package_.config().quantized_cpu_reference && !a8_residual_active_) {
        apply_bias(weight_name, result, weight.shape[0]);
      }
      if (package_.activation_residual_passes() == 2U &&
          !a8_residual_active_) {
        std::vector<float> remainder(source.size());
        for (std::size_t row = 0U; row < rows; ++row) {
          const std::vector<float> input(source.begin() + row * inner,
                                        source.begin() + (row + 1U) * inner);
          const auto residual = hardware_float_ops().activation_residual(
              input, quantized_linear_contract(weight_name).activation_clipping_ratio);
          std::copy(residual.begin(), residual.end(), remainder.begin() + row * inner);
        }
        a8_residual_active_ = true;
        std::vector<float> correction;
        try {
          correction = linear(remainder, rows, weight_name);
        } catch (...) {
          a8_residual_active_ = false;
          throw;
        }
        a8_residual_active_ = false;
        // Second-pass residual execution skips bias accumulation directly
        // (via !a8_residual_active_), avoiding a duplicate bias addition
        // and a redundant Complex ADD subtraction pass.
        hardware_float_ops().residual(result, correction);
      }
      return result;
    }
    if (rows == 0 || source.size() != rows * inner || weight.rank != 2U ||
        bits == 0U ||
        weight.bytes != packed_weight_bytes(weight, group_size, bits) ||
        (legacy_scale
             ? scale.rank != 1U || scale.shape[0] != columns
             : scale.rank != 2U || scale.shape[0] != group_count ||
                   scale.shape[1] != columns) ||
        scale.bytes != group_count * columns * sizeof(float)) {
      fail("linear tensor dimensions do not match the deployment package");
    }
    std::vector<float> result(rows * columns, 0.0F);
    std::size_t row_start = 0;
    while (row_start < rows) {
      const std::size_t remaining = rows - row_start;
      const std::size_t active_rows =
          remaining == 1 ? 1
                         : std::min<std::size_t>(
                               remaining, package_.config().prefill_rows);
      const std::size_t template_rows = active_rows == 1
          ? 1
          : package_.config().prefill_columns == 0
                ? package_.config().prefill_rows
                : std::min<std::size_t>(
                      package_.config().prefill_rows,
                      ((active_rows + 15U) / 16U) * 16U);
      for (std::size_t group_start = 0; group_start < inner;
           group_start += group_size) {
        const std::size_t group_index = group_start / group_size;
        const std::size_t group_width =
            std::min(group_size, inner - group_start);
        std::vector<std::uint8_t> quantized;
        std::vector<float> activation_scales;
        quantize_source(source, row_start, active_rows, inner, group_start,
                        group_width, template_rows, bits, quantized,
                        activation_scales);
        if (use_npu_) {
          const std::size_t configured_columns = active_rows == 1 &&
                  package_.config().decode_columns != 0
              ? package_.config().decode_columns
              : package_.config().prefill_columns;
          const std::size_t column_block = configured_columns != 0
              ? configured_columns
              : std::min<std::size_t>(columns, 4096U);
          // Matrix descriptor byte fields contain a 13-bit M*N element
          // count.  M=1 Decode retains its wide Direct N tile; Prefill uses
          // an independently compiled, aligned N tile for each padded row
          // count so 16x512 never wraps that field.
          const std::size_t direct_prefill_limit = template_rows == 1U
              ? column_block
              : std::max<std::size_t>(
                    16U, ((8191U / template_rows) / 16U) * 16U);
          const std::size_t scheduled_columns =
              std::min(column_block, direct_prefill_limit);
          for (std::size_t column_start = 0; column_start < columns;
               column_start += scheduled_columns) {
            TemplateView &program = package_.matrix_template(
                template_rows, static_cast<std::uint32_t>(group_width),
                static_cast<std::uint32_t>(
                    std::min(scheduled_columns, columns - column_start)),
                static_cast<std::uint32_t>(bits));
            execute_npu(weight_name, program, weight, scale, quantized,
                        activation_scales, active_rows, result, row_start,
                        column_start, group_start, group_index, bits);
          }
        } else {
          execute_cpu(weight_name, weight, scale, quantized,
                      activation_scales, active_rows, result, row_start,
                      group_start, group_width, group_index, bits);
        }
      }
      row_start += active_rows;
    }
    apply_bias(weight_name, result, columns);
    return result;
  }

  bool integer_host_ops(std::size_t width) const {
    return use_npu_ && package_.has_host_template(1, width) &&
           package_.has_host_template(2, width) &&
           package_.has_host_template(3, width) && package_.has_host_template(4, width);
  }

  std::uint32_t argmax(const std::vector<float> &values) {
    if (values.empty()) fail("Argmax input must not be empty");
    if (!use_npu_ ||
        !package_.has_host_template(10, values.size())) {
      return static_cast<std::uint32_t>(std::distance(
          values.begin(), std::max_element(values.begin(), values.end())));
    }
    auto &program = package_.host_template(10, values.size());
    if (program.inputs.size() != 1U || program.outputs.size() != 1U ||
        program.segments.size() != 0U || program.rows != 1U ||
        program.inner != values.size() || program.columns != values.size()) {
      fail("raw binary32 Argmax template does not match its input");
    }
    std::vector<std::uint8_t> constants(program.constant_bytes, 0);
    for (const auto &patch : program.patches) {
      if (patch.offset >= constants.size()) {
        fail("Argmax constant patch is out of bounds");
      }
      constants[patch.offset] = patch.value;
    }
    std::array<std::int64_t, 2> input_shape{
        1, static_cast<std::int64_t>(values.size())};
    std::array<std::int64_t, 2> output_shape{1, 1};
    DLTensor input = make_tensor(
        const_cast<float *>(values.data()), input_shape.data(), 2, 32);
    DLTensor *input_pointer = &input;
    std::int32_t output = 0;
    DLTensor result = make_tensor(
        &output, output_shape.data(), 2, 32);
    DLTensor *result_pointer = &result;
    program.model.weights = constants.data();
    const int status = npu_tvm_runtime_invoke(
        &program.model, &input_pointer, 1, &result_pointer, 1);
    program.model.weights = nullptr;
    if (status != 0) {
      fail("raw binary32 Argmax failed: " + std::to_string(status) +
           (rtl_platform_ == nullptr ? std::string()
                                     : rtl_platform_->failure_detail()));
    }
    if (output < 0 || static_cast<std::size_t>(output) >= values.size()) {
      fail("raw binary32 Argmax produced an invalid index");
    }
    return static_cast<std::uint32_t>(output);
  }

  void rms_norm(std::vector<float> &values, std::size_t rows, std::size_t width,
                const std::vector<float> &gamma, float epsilon) {
    if (width == 0 || gamma.size() != width || values.size() != rows * width ||
        !std::isfinite(epsilon) || epsilon <= 0) fail("invalid integer RMSNorm dimensions or epsilon");
    if (!integer_host_ops(width)) {
      rms_norm_in_place(values, rows, width, gamma, epsilon);
      return;
    }
    const int limit = std::min(32767, static_cast<int>(std::sqrt(2147483647ULL / width)));
    const auto g = quantize_host(gamma.data(), width);
    for (std::size_t row = 0; row < rows; ++row) {
      auto x = quantize_host(values.data() + row * width, width, limit);
      if (package_.has_host_template(5, width)) {
        const double output_scale = std::max(
            1e-30, g.scale * std::sqrt(static_cast<double>(width)));
        QParams params{};
        params[0] = 0x314d4e51;
        params[1] = float_word(static_cast<float>(x.scale));
        params[2] = float_word(static_cast<float>(g.scale));
        params[4] = float_word(static_cast<float>(output_scale));
        params[5] = float_word(epsilon);
        std::vector<std::int16_t> output(width);
        execute_host(
            5,
            width,
            {x.values.data(), g.values.data()},
            {params},
            output.data());
        for (std::size_t i = 0; i < width; ++i) {
          values[row * width + i] =
              static_cast<float>(output[i] * output_scale);
        }
        continue;
      }
      std::int32_t squares = 0;
      execute_host(1, width, {x.values.data()}, {}, &squares);
      if (squares < 0) fail("integer RMS sum of squares overflow");
      // Only the row scalar reciprocal square root remains on the Host.
      const double inverse = 1.0 / std::sqrt(
          static_cast<double>(squares) * x.scale * x.scale / width + epsilon);
      const double output_scale = std::max(1e-30, x.scale * limit * g.scale * inverse);
      const auto params = multiply_params(x.scale * inverse, g.scale, output_scale);
      std::vector<std::int16_t> output(width);
      execute_host(3, width, {x.values.data(), g.values.data()}, {params}, output.data());
      for (std::size_t i = 0; i < width; ++i)
        values[row * width + i] = static_cast<float>(output[i] * output_scale);
    }
  }

  void residual(std::vector<float> &values, const std::vector<float> &other,
                std::size_t width) {
    if (!integer_host_ops(width)) {
      add_in_place(values, other);
      return;
    }
    if (values.size() != other.size() || values.size() % width != 0)
      fail("integer residual shape mismatch");
    for (std::size_t start = 0; start < values.size(); start += width) {
      auto x = quantize_host(values.data() + start, width);
      auto y = quantize_host(other.data() + start, width);
      // An all-zero tensor may use any positive scale. Match its nonzero
      // partner so the arbitrary zero-row scale=1 does not erase tiny values
      // through an underflowed Q31 multiplier or a coarse output scale.
      if (x.all_zero && !y.all_zero) x.scale = y.scale;
      if (y.all_zero && !x.all_zero) y.scale = x.scale;
      const double output_scale = x.scale + y.scale;
      const double twice_max = 2 * std::max(x.scale, y.scale);
      const auto m0 = q31(x.scale / twice_max), m1 = q31(y.scale / twice_max);
      const auto mo = q31(twice_max / (32768.0 * output_scale));
      QParams params{};
      params[0] = 0x31444151; params[4] = m0.first; params[5] = m1.first;
      params[6] = mo.first; params[7] = m0.second; params[8] = m1.second;
      params[9] = mo.second; params[10] = 15; params[11] = -32768; params[12] = 32767;
      std::vector<std::int16_t> output(width);
      execute_host(2, width, {x.values.data(), y.values.data()}, {params}, output.data());
      for (std::size_t i = 0; i < width; ++i)
        values[start + i] = static_cast<float>(output[i] * output_scale);
    }
  }

  void swiglu(std::vector<float> &gate, const std::vector<float> &up, std::size_t width) {
    if (width == 0 || gate.size() != up.size() || gate.size() % width != 0)
      fail("SwiGLU shape mismatch");
    for (std::size_t start = 0; start < gate.size(); start += width) {
      // Complex descriptors encode at most 4096 elements.  A wide SwiGLU is
      // independent per element, so replay 4096-element slices with no CPU
      // vector fallback. Quantization is intentionally per slice: each slice
      // has its own static Complex command and therefore its own scale.
      bool supported = true;
      for (std::size_t offset = 0; offset < width; offset += 4096U) {
        supported = supported && integer_host_ops(
            std::min<std::size_t>(4096U, width - offset));
      }
      // The public QACT clips its input. Preserve the existing Host formula
      // when that clipping would alter x * sigmoid(x) outside [-80, 80].
      for (std::size_t i = 0; i < width; ++i)
        supported = supported && std::isfinite(gate[start+i]) && std::abs(gate[start+i]) <= 80.0F;
      if (!supported) {
        for (std::size_t i = 0; i < width; ++i) {
          const float x = gate[start+i];
          gate[start+i] = x / (1.0F + std::exp(-std::max(-80.0F, std::min(80.0F, x)))) * up[start+i];
        }
        continue;
      }
      for (std::size_t offset = 0; offset < width; offset += 4096U) {
        const std::size_t count = std::min<std::size_t>(4096U, width - offset);
        auto x = quantize_host(gate.data() + start + offset, count);
        auto y = quantize_host(up.data() + start + offset, count);
        const double output_scale = std::max(
            1e-30, x.scale * y.scale * 32767.0);
        QParams activation{};
        activation[0] = 0x31544151;
        activation[1] = float_word(static_cast<float>(x.scale));
        activation[2] = float_word(static_cast<float>(x.scale));
        activation[5] = float_word(-80.0F); activation[6] = float_word(80.0F);
        std::vector<std::int16_t> output(count);
        execute_host(
            4, count, {x.values.data(), y.values.data()},
            {activation, multiply_params(x.scale, y.scale, output_scale)},
            output.data());
        for (std::size_t i = 0; i < count; ++i) {
          gate[start + offset + i] =
              static_cast<float>(output[i] * output_scale);
        }
      }
    }
  }

  void swiglu_static(std::vector<float> &gate,
                     const std::vector<float> &up, std::size_t width,
                     float gate_scale, float up_scale, float silu_scale,
                     float output_scale) {
    if (!use_shared_integer_kernels_ || width == 0U ||
        gate.size() != up.size() || gate.size() % width != 0U) {
      fail("static quantized SwiGLU dimensions are invalid");
    }
    QParams activation{};
    activation[0] = 0x31544c51;
    activation[1] = float_word(gate_scale);
    activation[2] = float_word(silu_scale);
    activation[5] = float_word(-16.0F);
    activation[6] = float_word(16.0F);
    const auto multiplier = q31_general(
        static_cast<double>(silu_scale) * up_scale / output_scale);
    QParams multiply{};
    multiply[0] = 0x314c4d51;
    multiply[4] = multiplier.first;
    multiply[5] = multiplier.second;
    multiply[6] = -128;
    multiply[7] = 127;
    for (std::size_t row_start = 0; row_start < gate.size();
         row_start += width) {
      for (std::size_t offset = 0; offset < width; offset += 4096U) {
        const std::size_t count =
            std::min<std::size_t>(4096U, width - offset);
        std::vector<std::int8_t> gate_codes(count);
        std::vector<std::int8_t> up_codes(count);
        std::vector<std::int8_t> output(count);
        for (std::size_t index = 0; index < count; ++index) {
          gate_codes[index] = static_cast<std::int8_t>(std::max(
              -128.0, std::min(127.0,
                  std::nearbyint(
                      static_cast<double>(gate[row_start + offset + index]) /
                      gate_scale))));
          up_codes[index] = static_cast<std::int8_t>(std::max(
              -128.0, std::min(127.0,
                  std::nearbyint(
                      static_cast<double>(up[row_start + offset + index]) /
                      up_scale))));
        }
        execute_host_i8(
            4U, count, {gate_codes.data(), up_codes.data()},
            {activation, multiply}, output.data());
        for (std::size_t index = 0; index < count; ++index) {
          gate[row_start + offset + index] =
              static_cast<float>(output[index]) * output_scale;
        }
      }
    }
  }

  void causal_softmax(
      std::vector<float> &scores,
      std::int64_t query_position,
      std::size_t valid_length) {
    if (query_position < -1 || valid_length > scores.size()) {
      fail("invalid causal Softmax bounds");
    }
    const std::size_t visible = query_position < 0
        ? 0
        : std::min<std::uint64_t>(
              valid_length,
              static_cast<std::uint64_t>(query_position) + 1U);
    if (visible == 0U) {
      std::fill(scores.begin(), scores.end(), 0.0F);
      return;
    }
    std::size_t bucket = 0;
    for (const std::size_t candidate :
         {16U, 32U, 64U, 128U, 256U, 512U, 1024U, 2048U, 4096U}) {
      if (candidate >= scores.size() &&
          package_.has_host_template(6, candidate)) {
        bucket = candidate;
        break;
      }
    }
    if (!use_npu_ || bucket == 0U) {
      causal_softmax_in_place(scores, query_position, valid_length);
      return;
    }
    constexpr float input_scale = 1.0F / 256.0F;
    constexpr float output_scale = 1.0F / 32767.0F;
    std::vector<std::int16_t> input(
        bucket, std::numeric_limits<std::int16_t>::min());
    for (std::size_t index = 0; index < visible; ++index) {
      if (!std::isfinite(scores[index])) {
        fail("non-finite unmasked Softmax input");
      }
      const float scaled = std::nearbyint(scores[index] / input_scale);
      input[index] = static_cast<std::int16_t>(std::max(
          -32767.0F, std::min(32767.0F, scaled)));
    }
    std::vector<std::int16_t> output(bucket);
    QParams parameters{};
    parameters[0] = 0x314d5351;
    parameters[1] = float_word(input_scale);
    parameters[2] = float_word(output_scale);
    const auto &program = package_.host_template(6U, bucket);
    execute_host(
        6, bucket, {input.data()},
        program.segments.empty() ? std::vector<QParams>{}
                                 : std::vector<QParams>{parameters},
        output.data());
    for (std::size_t index = 0; index < visible; ++index) {
      scores[index] = static_cast<float>(output[index]) * output_scale;
    }
    std::fill(scores.begin() + visible, scores.end(), 0.0F);
  }

  void causal_softmax_static(
      std::vector<float> &scores, std::int64_t query_position,
      std::size_t valid_length, float input_scale, float output_scale) {
    if (!use_shared_integer_kernels_ || query_position < -1 ||
        valid_length > scores.size()) {
      fail("static quantized Softmax bounds are invalid");
    }
    const std::size_t visible = query_position < 0
        ? 0U
        : std::min<std::uint64_t>(
              valid_length, static_cast<std::uint64_t>(query_position) + 1U);
    if (visible == 0U) {
      std::fill(scores.begin(), scores.end(), 0.0F);
      return;
    }
    std::size_t bucket = 0U;
    for (const std::size_t candidate :
         {16U, 32U, 64U, 128U, 256U, 512U, 1024U, 2048U, 4096U}) {
      if (candidate >= scores.size() &&
          package_.has_host_template(6U, candidate)) {
        bucket = candidate;
        break;
      }
    }
    if (bucket == 0U) fail("static quantized Softmax kernel is unavailable");
    std::vector<std::int16_t> input(
        bucket, std::numeric_limits<std::int16_t>::min());
    std::vector<std::int16_t> output(bucket);
    for (std::size_t index = 0; index < visible; ++index) {
      input[index] = static_cast<std::int16_t>(std::max(
          -32767.0, std::min(32767.0,
              std::nearbyint(static_cast<double>(scores[index]) /
                             input_scale))));
    }
    QParams parameters{};
    parameters[0] = 0x314d5351;
    parameters[1] = float_word(input_scale);
    parameters[2] = float_word(output_scale);
    execute_host(
        6U, bucket, {input.data()}, {parameters}, output.data());
    for (std::size_t index = 0; index < visible; ++index) {
      scores[index] = static_cast<float>(output[index]) * output_scale;
    }
    std::fill(scores.begin() + visible, scores.end(), 0.0F);
  }

  float qk_score_static(const float *query, const float *key,
                        std::size_t width, float query_scale,
                        float key_scale, float output_scale) const {
    if (!use_shared_integer_kernels_ || query == nullptr || key == nullptr ||
        width == 0U || !std::isfinite(query_scale) || query_scale <= 0.0F ||
        !std::isfinite(key_scale) || key_scale <= 0.0F ||
        !std::isfinite(output_scale) || output_scale <= 0.0F) {
      fail("static quantized QK dimensions or scales are invalid");
    }
    std::int64_t accumulator = 0;
    for (std::size_t index = 0; index < width; ++index) {
      const std::int32_t query_code = quantized_code(query[index], query_scale,
                                                     -32768, 32767);
      const std::int32_t key_code = quantized_code(key[index], key_scale,
                                                   -32768, 32767);
      accumulator = saturating_accumulate(accumulator,
          static_cast<std::int64_t>(query_code) * key_code);
    }
    const auto fixed = q31_general(
        static_cast<double>(query_scale) * key_scale /
        std::sqrt(static_cast<double>(width)) / output_scale);
    const std::int32_t code = std::max(
        -32768, std::min(32767, multiply_quantized(
            static_cast<std::int32_t>(accumulator), fixed.first,
            fixed.second)));
    return static_cast<float>(code) * output_scale;
  }

  void pv_context_static(float *destination,
                         const std::vector<float> &probabilities,
                         const std::vector<float> &value_cache,
                         std::size_t visible, std::size_t value_stride,
                         std::size_t value_offset, std::size_t width,
                         float probability_scale, float value_scale,
                         float output_scale, int output_bits = 8) const {
    if (!use_shared_integer_kernels_ || destination == nullptr ||
        visible > probabilities.size() || value_stride < width ||
        (visible != 0U &&
         (visible - 1U) * value_stride + value_offset + width >
             value_cache.size()) ||
        !std::isfinite(probability_scale) || probability_scale <= 0.0F ||
        !std::isfinite(value_scale) || value_scale <= 0.0F ||
        !std::isfinite(output_scale) || output_scale <= 0.0F ||
        (output_bits != 8 && output_bits != 16)) {
      fail("static quantized PV dimensions or scales are invalid");
    }
    const auto fixed = q31_general(
        static_cast<double>(probability_scale) * value_scale / output_scale);
    for (std::size_t item = 0; item < width; ++item) {
      std::int64_t accumulator = 0;
      for (std::size_t token = 0; token < visible; ++token) {
        const std::int32_t probability_code = quantized_code(
            probabilities[token], probability_scale, -32768, 32767);
        const std::int32_t value_code = quantized_code(
            value_cache[token * value_stride + value_offset + item],
            value_scale, -32768, 32767);
        accumulator = saturating_accumulate(
            accumulator,
            static_cast<std::int64_t>(probability_code) * value_code);
      }
      const std::int32_t lower = output_bits == 8 ? -128 : -32768;
      const std::int32_t upper = output_bits == 8 ? 127 : 32767;
      const std::int32_t code = std::max(
          lower, std::min(upper, multiply_quantized(
              static_cast<std::int32_t>(accumulator), fixed.first,
              fixed.second)));
      destination[item] = static_cast<float>(code) * output_scale;
    }
  }

  bool rope(std::vector<float> &values, std::size_t rows,
            std::size_t heads, std::size_t width,
            std::size_t first_position) {
    if (rows == 0U || heads == 0U || width < 2U || width > 256U ||
        (width & 1U) != 0U || values.size() != rows * heads * width) {
      fail("invalid RoPE dimensions");
    }
    if ((!use_npu_ && !use_shared_integer_kernels_) ||
        !package_.has_host_template(7, width) ||
        !package_.has_tensor("rope.coefficients", kInt16)) {
      return false;
    }
    const TensorView &table = package_.tensor("rope.coefficients", kInt16);
    if (table.rank != 2U || table.shape[1] != width ||
        table.bytes != static_cast<std::size_t>(table.shape[0]) * width * 2U) {
      fail("invalid compiled RoPE coefficient table");
    }
    if (first_position > table.shape[0] ||
        rows > table.shape[0] - first_position) {
      return false;
    }
    constexpr int kRoPEInputLimit = 23169;
    for (std::size_t row = 0; row < rows; ++row) {
      const auto *coefficients = reinterpret_cast<const std::int16_t *>(
          table.data + (first_position + row) * width * 2U);
      for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t start = (row * heads + head) * width;
        auto input = quantize_host(values.data() + start, width,
                                   kRoPEInputLimit);
        std::vector<std::int16_t> output(width);
        execute_host(7, width, {input.values.data(), coefficients}, {},
                     output.data());
        for (std::size_t item = 0; item < width; ++item) {
          values[start + item] =
              static_cast<float>(output[item] * input.scale);
        }
      }
    }
    return true;
  }

  bool rms_norm_rope(std::vector<float> &values, std::size_t rows,
                     std::size_t heads, std::size_t width,
                     const std::vector<float> &gamma, float epsilon,
                     std::size_t first_position) {
    if (rows == 0U || heads == 0U || width < 2U || width > 256U ||
        (width & 1U) != 0U || values.size() != rows * heads * width ||
        gamma.size() != width || !std::isfinite(epsilon) || epsilon <= 0) {
      fail("invalid fused RMSNorm/RoPE dimensions");
    }
    if ((!use_npu_ && !use_shared_integer_kernels_) ||
        !package_.has_host_template(8, width) ||
        !package_.has_tensor("rope.coefficients", kInt16)) {
      return false;
    }
    const TensorView &table = package_.tensor("rope.coefficients", kInt16);
    if (table.rank != 2U || table.shape[1] != width ||
        table.bytes != static_cast<std::size_t>(table.shape[0]) * width * 2U) {
      fail("invalid compiled RoPE coefficient table");
    }
    if (first_position > table.shape[0] ||
        rows > table.shape[0] - first_position) {
      return false;
    }
    const int limit = std::min(
        32767,
        static_cast<int>(std::sqrt(2147483647ULL / width)));
    const auto g = quantize_host(gamma.data(), width);
    const double output_scale = std::max(
        1e-30,
        g.scale * std::sqrt(static_cast<double>(width)) *
            1.4142135623730951);
    for (std::size_t row = 0; row < rows; ++row) {
      const auto *coefficients = reinterpret_cast<const std::int16_t *>(
          table.data + (first_position + row) * width * 2U);
      for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t start = (row * heads + head) * width;
        auto input = quantize_host(values.data() + start, width, limit);
        QParams params{};
        params[0] = 0x314d4e51;
        params[1] = float_word(static_cast<float>(input.scale));
        params[2] = float_word(static_cast<float>(g.scale));
        params[4] = float_word(static_cast<float>(output_scale));
        params[5] = float_word(epsilon);
        std::vector<std::int16_t> output(width);
        execute_host(
            8,
            width,
            {input.values.data(), g.values.data(), coefficients},
            {params},
            output.data());
        for (std::size_t item = 0; item < width; ++item) {
          values[start + item] =
              static_cast<float>(output[item] * output_scale);
        }
      }
    }
    return true;
  }

private:
  void apply_bias(const std::string &weight_name, std::vector<float> &values,
                  std::size_t columns) {
    if (weight_name.size() < 6U ||
        weight_name.compare(weight_name.size() - 6U, 6U, "weight") != 0) {
      return;
    }
    const std::string name =
        weight_name.substr(0, weight_name.size() - 6U) + "bias";
    const bool has_float16 = package_.has_tensor(name, kFloat16);
    const bool has_bfloat16 = package_.has_tensor(name, kBfloat16);
    if (!has_float16 && !has_bfloat16) {
      return;
    }
    auto found = cpu_biases_.find(name);
    if (found == cpu_biases_.end()) {
      found = cpu_biases_.emplace(name, float_tensor(package_.tensor(name))).first;
    }
    if (found->second.size() != columns || values.size() % columns != 0U) {
      fail("Linear bias dimensions do not match");
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
      values[index] += found->second[index % columns];
    }
  }

  std::vector<float> execute_float16(const TensorView &weight,
                                     const std::vector<float> &source,
                                     std::size_t rows) const {
    if (weight.rank != 2U || weight.bytes !=
            static_cast<std::size_t>(weight.shape[0]) * weight.shape[1] * 2U ||
        source.size() != rows * weight.shape[1]) {
      fail("float16 Linear tensor dimensions do not match");
    }
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    std::vector<float> result(rows * columns, 0.0F);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t output_signed = 0;
         output_signed < static_cast<std::int64_t>(result.size());
         ++output_signed) {
      const std::size_t output = static_cast<std::size_t>(output_signed);
      const std::size_t row = output / columns;
      const std::size_t column = output % columns;
      double accumulator = 0.0;
      for (std::size_t item = 0; item < inner; ++item) {
        accumulator += static_cast<double>(source[row * inner + item]) *
            float16_to_float(weight.data + (column * inner + item) * 2U);
      }
      result[output] = static_cast<float>(accumulator);
    }
    return result;
  }

  std::vector<float> execute_awq(const std::string &weight_name,
                                 const TensorView &weight,
                                 const TensorView &scale,
                                 const std::vector<float> &source,
                                 std::size_t rows,
                                 std::size_t group_size,
                                 std::size_t group_count,
                                 std::size_t bits) {
    const TensorView &zero = package_.tensor(weight_name + ":zero", kInt8);
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    if (bits != 4U || weight.rank != 2U || source.size() != rows * inner ||
        weight.bytes != packed_weight_bytes(weight, group_size, bits) ||
        zero.rank != 2U || zero.shape[0] != group_count ||
        zero.shape[1] != columns || zero.bytes != group_count * columns ||
        scale.rank != 2U || scale.shape[0] != group_count ||
        scale.shape[1] != columns ||
        scale.bytes != group_count * columns * sizeof(float)) {
      fail("AWQ Linear tensor dimensions do not match");
    }
    const CpuWeight &codes = cpu_weight(weight_name, weight, bits);
    const auto *weight_scales = reinterpret_cast<const float *>(scale.data);
    const auto *zero_points = reinterpret_cast<const std::int8_t *>(zero.data);
    std::vector<float> result(rows * columns, 0.0F);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t output_signed = 0;
         output_signed < static_cast<std::int64_t>(result.size());
         ++output_signed) {
      const std::size_t output = static_cast<std::size_t>(output_signed);
      const std::size_t row = output / columns;
      const std::size_t column = output % columns;
      double total = 0.0;
      for (std::size_t group = 0; group < group_count; ++group) {
        const std::size_t start = group * group_size;
        const std::size_t stop = std::min(inner, start + group_size);
        double partial = 0.0;
        const std::int32_t zero_point =
            zero_points[group * columns + column];
        for (std::size_t item = start; item < stop; ++item) {
          const std::int32_t code = codes.values[column * inner + item];
          partial += static_cast<double>(source[row * inner + item]) *
              static_cast<double>(code - zero_point);
        }
        total += partial * weight_scales[group * columns + column];
      }
      result[output] = static_cast<float>(total);
    }
    return result;
  }

  static std::int64_t round_shift_nearest_even(std::int64_t value,
                                                int shift) {
    if (shift <= 0) {
      if (shift < -31) fail("fixed-point left shift is outside contract");
      return value * (INT64_C(1) << -shift);
    }
    if (shift > 63) fail("fixed-point right shift is outside contract");
    const bool negative = value < 0;
    const std::uint64_t magnitude = negative
        ? static_cast<std::uint64_t>(-(value + 1)) + 1U
        : static_cast<std::uint64_t>(value);
    const std::uint64_t quotient = shift == 64 ? 0U : magnitude >> shift;
    const std::uint64_t mask = (UINT64_C(1) << shift) - 1U;
    const std::uint64_t remainder = magnitude & mask;
    const std::uint64_t halfway = UINT64_C(1) << (shift - 1);
    const std::uint64_t rounded = quotient +
        static_cast<std::uint64_t>(
            remainder > halfway ||
            (remainder == halfway && (quotient & 1U) != 0U));
    return negative ? -static_cast<std::int64_t>(rounded)
                    : static_cast<std::int64_t>(rounded);
  }

  static std::int64_t round_shift_nearest_even_wide(WideInteger value,
                                                     int shift) {
    if (shift < 0 || shift > 126) {
      fail("wide fixed-point rounding shift is outside contract");
    }
    if (shift == 0) {
      if (value < std::numeric_limits<std::int64_t>::min() ||
          value > std::numeric_limits<std::int64_t>::max())
        fail("wide fixed-point output exceeds INT64");
      return static_cast<std::int64_t>(value);
    }
    const bool negative = value < 0;
    const WideUnsigned magnitude = negative
        ? static_cast<WideUnsigned>(-(value + 1)) + 1U
        : static_cast<WideUnsigned>(value);
    const WideUnsigned quotient = magnitude >> shift;
    const WideUnsigned mask = (static_cast<WideUnsigned>(1U) << shift) - 1U;
    const WideUnsigned remainder = magnitude & mask;
    const WideUnsigned halfway = static_cast<WideUnsigned>(1U) << (shift - 1);
    const WideUnsigned rounded = quotient + static_cast<WideUnsigned>(
        remainder > halfway ||
        (remainder == halfway && (quotient & 1U) != 0U));
    const WideUnsigned positive_limit =
        static_cast<WideUnsigned>(std::numeric_limits<std::int64_t>::max());
    const WideUnsigned negative_limit = positive_limit + 1U;
    if ((!negative && rounded > positive_limit) ||
        (negative && rounded > negative_limit)) {
      fail("single-round group accumulator exceeds INT64 output range");
    }
    if (negative && rounded == negative_limit) {
      return std::numeric_limits<std::int64_t>::min();
    }
    const auto signed_rounded = static_cast<std::int64_t>(rounded);
    return negative ? -signed_rounded : signed_rounded;
  }

  static std::pair<std::int32_t, int> matrix_fixed_point(double value) {
    if (!std::isfinite(value) || value <= 0.0) {
      fail("invalid Matrix requantization multiplier");
    }
    int exponent = 0;
    const double significand = std::frexp(value, &exponent);
    std::int64_t multiplier = static_cast<std::int64_t>(
        std::floor(significand * 2147483648.0 + 0.5));
    if (multiplier == INT64_C(2147483648)) {
      multiplier >>= 1;
      ++exponent;
    }
    const int shift = 31 - exponent;
    if (shift < 1 || shift > 63) {
      fail("Matrix requantization multiplier is outside the hardware range");
    }
    return {static_cast<std::int32_t>(multiplier), shift};
  }

  struct QuantizedLinearContract {
    float input_scale;
    float output_scale;
    float activation_clipping_ratio;
    bool dynamic_activation_scale;
    bool group_dynamic_activation_scale;
    bool single_round_group_accumulation;
    bool fp32_group_accumulation;
    bool matrix_common_shift_accumulation;
    bool dynamic_output_scale;
  };

  QuantizedLinearContract quantized_linear_contract(
      const std::string &weight_name) const {
    if (weight_name.rfind("lm_head.", 0U) == 0U) {
      return {
          package_.quant_global(2U), package_.quant_global(3U),
          package_.quant_linear_activation_clipping(weight_name),
          package_.quant_global_flag(kQuantFlagDynamicLinearA8),
          package_.quant_global_flag(kQuantFlagGroupDynamicLinearA8),
          package_.quant_global_flag(kQuantFlagSingleRoundGroupAccum),
          package_.quant_global_flag(kQuantFlagFp32GroupAccum),
          package_.quant_global_flag(kQuantFlagMatrixCommonShiftAccum),
          package_.quant_global_flag(kQuantFlagDynamicLinearOutput),
      };
    }
    if (weight_name.rfind("model.layers.", 0U) != 0U) {
      fail("NPU quantized CPU reference encountered an unsupported Linear");
    }
    const std::size_t layer_start = std::string("model.layers.").size();
    const std::size_t layer_end = weight_name.find('.', layer_start);
    if (layer_end == std::string::npos) fail("invalid layer Linear name");
    const std::size_t layer = static_cast<std::size_t>(
        std::stoul(weight_name.substr(layer_start, layer_end - layer_start)));
    std::size_t input_column = 0U;
    std::size_t output_column = 0U;
    if (weight_name.find(".self_attn.q_proj.weight") != std::string::npos) {
      input_column = 1U; output_column = 2U;
    } else if (weight_name.find(".self_attn.k_proj.weight") != std::string::npos) {
      input_column = 1U; output_column = 3U;
    } else if (weight_name.find(".self_attn.v_proj.weight") != std::string::npos) {
      input_column = 1U; output_column = 4U;
    } else if (weight_name.find(".self_attn.o_proj.weight") != std::string::npos) {
      input_column = 9U; output_column = 10U;
    } else if (weight_name.find(".mlp.gate_proj.weight") != std::string::npos) {
      input_column = 12U; output_column = 13U;
    } else if (weight_name.find(".mlp.up_proj.weight") != std::string::npos) {
      input_column = 12U; output_column = 14U;
    } else if (weight_name.find(".mlp.down_proj.weight") != std::string::npos) {
      input_column = 18U; output_column = 19U;
    } else {
      fail("NPU quantized CPU reference encountered an unknown projection");
    }
    return {
        package_.quant_layer(layer, input_column),
        package_.quant_layer(layer, output_column),
        package_.quant_linear_activation_clipping(weight_name),
        package_.quant_layer_flag(layer, kQuantFlagDynamicLinearA8),
        package_.quant_layer_flag(
            layer, kQuantFlagGroupDynamicLinearA8),
        package_.quant_layer_flag(layer, kQuantFlagSingleRoundGroupAccum),
        package_.quant_layer_flag(layer, kQuantFlagFp32GroupAccum),
        package_.quant_layer_flag(layer, kQuantFlagMatrixCommonShiftAccum),
        package_.quant_layer_flag(layer, kQuantFlagDynamicLinearOutput),
    };
  }

  std::vector<float> execute_quantized_awq(
      const std::string &weight_name, const TensorView &weight,
      const TensorView &scale, const std::vector<float> &source,
      std::size_t rows, std::size_t group_size,
      std::size_t group_count, std::size_t bits) {
    const TensorView &zero = package_.tensor(weight_name + ":zero", kInt8);
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    if (bits != 4U || weight.rank != 2U || source.size() != rows * inner ||
        zero.rank != 2U || zero.shape[0] != group_count ||
        zero.shape[1] != columns || scale.rank != 2U ||
        scale.shape[0] != group_count || scale.shape[1] != columns) {
      fail("NPU quantized AWQ Linear dimensions do not match");
    }
    const QuantizedLinearContract contract =
        quantized_linear_contract(weight_name);
    const float input_scale = contract.input_scale;
    const float output_scale = contract.output_scale;
    // 最新硬件合同：静态 W-scale 保持 FP32 的全部有效位，先合并
    // group，再应用一次 token scale；不能动态重编码 A-scale×W-scale。
    const bool split_scale = contract.dynamic_activation_scale &&
        contract.matrix_common_shift_accumulation &&
        contract.dynamic_output_scale &&
        !contract.group_dynamic_activation_scale &&
        !contract.fp32_group_accumulation;
    std::vector<std::int8_t> activation(source.size());
    if (contract.dynamic_activation_scale &&
        contract.group_dynamic_activation_scale) {
      fail("Linear activation scale modes are mutually exclusive");
    }
    const std::size_t activation_scale_groups =
        contract.group_dynamic_activation_scale ? group_count : 1U;
    std::vector<double> activation_scales(
        rows * activation_scale_groups, input_scale);
    std::vector<float> activation_inverses(rows);
    for (std::size_t row = 0; row < rows; ++row) {
      if (contract.dynamic_activation_scale) {
        double maximum = 0.0;
        for (std::size_t item = 0; item < inner; ++item) {
          if (!std::isfinite(source[row * inner + item]))
            fail("non-finite Dynamic A8 input");
          maximum = std::max(
              maximum,
              std::fabs(static_cast<double>(source[row * inner + item])));
        }
        activation_scales[row * activation_scale_groups] = std::max(
            maximum * contract.activation_clipping_ratio / 127.0,
            std::ldexp(1.0, -24));
        // DYNAMIC_A8 在状态 RAM 发布 binary32 scale；编码和 M/E 都
        // 必须使用该舍入后的值，而不是宿主 double 临时值。
        if (split_scale) {
          volatile float clipped = static_cast<float>(maximum) *
              contract.activation_clipping_ratio;
          volatile float scaled = clipped * 0x1.020408p-7F;
          const bool floored = scaled < 0x1p-24F;
          const float published = floored ? 0x1p-24F : scaled;
          activation_scales[row] = published;
          activation_inverses[row] = floored
              ? 0x1p24F : npu_reciprocal_approx(published);
        }
      }
      if (contract.group_dynamic_activation_scale) {
        for (std::size_t group = 0; group < group_count; ++group) {
          const std::size_t first = group * group_size;
          const std::size_t stop = std::min(inner, first + group_size);
          double maximum = 0.0;
          for (std::size_t item = first; item < stop; ++item) {
            maximum = std::max(
                maximum,
                std::fabs(static_cast<double>(source[row * inner + item])));
          }
          activation_scales[row * activation_scale_groups + group] =
              std::max(maximum * contract.activation_clipping_ratio / 127.0,
                       std::ldexp(1.0, -24));
        }
      }
      for (std::size_t item = 0; item < inner; ++item) {
        const std::size_t group = item / group_size;
        const double activation_scale = activation_scales[
            row * activation_scale_groups +
            (contract.group_dynamic_activation_scale ? group : 0U)];
        volatile float scaled = split_scale
            ? source[row * inner + item] * activation_inverses[row] : 0.0F;
        activation[row * inner + item] = static_cast<std::int8_t>(std::max(
            -128.0, std::min(127.0, std::nearbyint(split_scale
                ? static_cast<double>(scaled)
                : static_cast<double>(source[row * inner + item]) /
                    activation_scale))));
      }
    }
    const CpuWeight &codes = cpu_weight(weight_name, weight, bits);
    const auto *weight_scales = reinterpret_cast<const float *>(scale.data);
    const auto *zero_points = reinterpret_cast<const std::int8_t *>(zero.data);
    std::vector<float> result(rows * columns);
    std::vector<WideInteger> dynamic_output_accumulators;
    std::vector<int> dynamic_output_shifts;
    if (contract.dynamic_output_scale) {
      dynamic_output_accumulators.resize(result.size());
      dynamic_output_shifts.resize(result.size());
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t output_signed = 0;
         output_signed < static_cast<std::int64_t>(result.size());
         ++output_signed) {
      const std::size_t output = static_cast<std::size_t>(output_signed);
      const std::size_t row = output / columns;
      const std::size_t column = output % columns;
      std::int64_t prior = 0;
      double fp32_prior = 0.0;
      double bias_value = 0.0;
      const std::string bias_name =
          weight_name.substr(0, weight_name.size() - 6U) + "bias";
      if (!a8_residual_active_ && package_.has_tensor(bias_name, kFloat16)) {
        const TensorView &bias = package_.tensor(bias_name, kFloat16);
        bias_value = float16_to_float(bias.data + column * 2U);
        if (contract.fp32_group_accumulation) {
          fp32_prior = bias_value;
        } else if (!contract.dynamic_output_scale) {
          prior = static_cast<std::int64_t>(std::nearbyint(
              bias_value / output_scale));
        }
      }
      std::vector<std::pair<std::int32_t, int>> fixed_points;
      int common_shift = 0;
      WideInteger wide_accumulator = 0;
      if (contract.single_round_group_accumulation &&
          contract.fp32_group_accumulation) {
        fail("Linear group accumulation modes are mutually exclusive");
      }
      if (contract.matrix_common_shift_accumulation &&
          !contract.single_round_group_accumulation) {
        fail("Matrix common-shift accumulation requires single-round mode");
      }
      if (contract.dynamic_output_scale &&
          (!contract.single_round_group_accumulation ||
           contract.fp32_group_accumulation)) {
        fail("Dynamic Matrix output requires integer single-round mode");
      }
      if (contract.single_round_group_accumulation) {
        fixed_points.reserve(group_count);
        for (std::size_t group = 0; group < group_count; ++group) {
          const auto fixed = matrix_fixed_point(
              (split_scale ? 1.0 : activation_scales[
                  row * activation_scale_groups +
                  (contract.group_dynamic_activation_scale ? group : 0U)]) *
              weight_scales[group * columns + column] /
              (contract.dynamic_output_scale ? 1.0 : output_scale));
          common_shift = std::max(common_shift, fixed.second);
          fixed_points.push_back(fixed);
        }
        if (contract.matrix_common_shift_accumulation && !split_scale) {
          common_shift = std::numeric_limits<int>::max();
          for (const auto &fixed : fixed_points) {
            common_shift = std::min(common_shift, fixed.second);
          }
          for (std::size_t group = 0; group < group_count; ++group) {
            const double real_multiplier =
                activation_scales[
                    row * activation_scale_groups +
                    (contract.group_dynamic_activation_scale ? group : 0U)] *
                weight_scales[group * columns + column] /
                (contract.dynamic_output_scale ? 1.0 : output_scale);
            const double rounded =
                std::nearbyint(std::ldexp(real_multiplier, common_shift));
            if (!std::isfinite(rounded) || rounded < 1.0 ||
                rounded > static_cast<double>(
                    std::numeric_limits<std::int32_t>::max())) {
              fail("Matrix common-shift multiplier is outside signed31");
            }
            fixed_points[group] = {
                static_cast<std::int32_t>(rounded), common_shift};
          }
        }
        if (split_scale) common_shift = 0;
        wide_accumulator = static_cast<WideInteger>(prior) *
            (static_cast<WideInteger>(1U) << common_shift);
      }
      for (std::size_t group = 0; group < group_count; ++group) {
        const std::size_t first = group * group_size;
        const std::size_t stop = std::min(inner, first + group_size);
        const std::int32_t zero_point =
            zero_points[group * columns + column];
        std::int32_t accumulator = 0;
        for (std::size_t item = first; item < stop; ++item) {
          accumulator += static_cast<std::int32_t>(
              activation[row * inner + item]) *
              (static_cast<std::int32_t>(codes.values[column * inner + item]) -
               zero_point);
        }
        if (contract.fp32_group_accumulation) {
          const double activation_scale = activation_scales[
              row * activation_scale_groups +
              (contract.group_dynamic_activation_scale ? group : 0U)];
          fp32_prior += static_cast<double>(accumulator) * activation_scale *
              weight_scales[group * columns + column];
          continue;
        }
        const auto fixed = contract.single_round_group_accumulation
            ? fixed_points[group]
            : matrix_fixed_point(
                  activation_scales[
                      row * activation_scale_groups +
                      (contract.group_dynamic_activation_scale ? group : 0U)] *
                  weight_scales[group * columns + column] /
                  (contract.dynamic_output_scale ? 1.0 : output_scale));
        if (contract.single_round_group_accumulation) {
          if (split_scale) {
            const int next_shift = group == 0U ? fixed.second
                : std::max(common_shift, fixed.second);
            const int prior_alignment = group == 0U ? 0 : next_shift - common_shift;
            const int product_alignment = next_shift - fixed.second;
            if (prior_alignment > 15 || product_alignment > 15)
              fail("Matrix group alignment exceeds RTL shift window");
            const WideInteger prior_aligned = wide_accumulator *
                (static_cast<WideInteger>(1U) << prior_alignment);
            const WideInteger term = static_cast<WideInteger>(accumulator) *
                fixed.first * (static_cast<WideInteger>(1U) << product_alignment);
            const auto within_i64 = [](WideInteger v) {
              return v >= std::numeric_limits<std::int64_t>::min() &&
                     v <= std::numeric_limits<std::int64_t>::max();
            };
            if (!within_i64(prior_aligned) || !within_i64(term) ||
                !within_i64(prior_aligned + term))
              fail("Matrix group accumulation exceeds RTL signed64 range");
            wide_accumulator = prior_aligned + term;
            common_shift = next_shift;
            continue;
          }
          const WideInteger product = static_cast<WideInteger>(accumulator) *
              static_cast<WideInteger>(fixed.first);
          if (contract.matrix_common_shift_accumulation && !split_scale) {
            wide_accumulator += product;
          } else {
            const int alignment_shift = common_shift - fixed.second;
            wide_accumulator += product *
                (static_cast<WideInteger>(1U) << alignment_shift);
          }
        } else {
          const std::int64_t scaled = round_shift_nearest_even(
              static_cast<std::int64_t>(accumulator) * fixed.first,
              fixed.second);
          prior = std::max<std::int64_t>(
              std::numeric_limits<std::int32_t>::min(),
              std::min<std::int64_t>(
                  std::numeric_limits<std::int32_t>::max(), prior + scaled));
        }
      }
      if (contract.single_round_group_accumulation) {
        if (contract.dynamic_output_scale) {
          dynamic_output_accumulators[output] = wide_accumulator;
          dynamic_output_shifts[output] = common_shift;
          continue;
        }
        prior = round_shift_nearest_even_wide(wide_accumulator, common_shift);
      }
      if (contract.fp32_group_accumulation) {
        result[output] = static_cast<float>(fp32_prior);
        continue;
      }
      const std::int64_t code = std::max<std::int64_t>(
          -32768, std::min<std::int64_t>(32767, prior));
      result[output] = static_cast<float>(code * output_scale);
    }
    if (contract.dynamic_output_scale) {
      for (std::size_t row = 0; row < rows; ++row) {
        int row_shift = 0;
        for (std::size_t column = 0; column < columns; ++column) {
          row_shift = std::max(
              row_shift, dynamic_output_shifts[row * columns + column]);
        }
        const auto token_fixed = split_scale
            ? matrix_fixed_point(activation_scales[row])
            : std::make_pair(std::int32_t{1}, 0);
        WideUnsigned maximum = 0;
        for (std::size_t column = 0; column < columns; ++column) {
          const std::size_t output = row * columns + column;
          const int alignment = row_shift - dynamic_output_shifts[output];
          if (split_scale && alignment > 15)
            fail("Matrix row alignment exceeds RTL shift window");
          const WideInteger raw_aligned = dynamic_output_accumulators[output] *
              (static_cast<WideInteger>(1U) << alignment);
          if (split_scale &&
              (raw_aligned < std::numeric_limits<std::int64_t>::min() ||
               raw_aligned > std::numeric_limits<std::int64_t>::max()))
            fail("Matrix row alignment exceeds RTL signed64 range");
          const WideInteger aligned = raw_aligned * token_fixed.first;
          const WideUnsigned magnitude = aligned < 0
              ? static_cast<WideUnsigned>(-(aligned + 1)) + 1U
              : static_cast<WideUnsigned>(aligned);
          maximum = std::max(maximum, magnitude);
          dynamic_output_accumulators[output] = aligned;
        }
        row_shift += token_fixed.second;
        int output_shift = split_scale ? 0 : 1;
        const int maximum_output_shift = split_scale ? 114 : 63;
        while (output_shift < maximum_output_shift &&
               maximum >
                   (static_cast<WideUnsigned>(32767U) << output_shift)) {
          ++output_shift;
        }
        if (output_shift == maximum_output_shift &&
            maximum_output_shift == 63 &&
            maximum > (static_cast<WideUnsigned>(32767U) << output_shift)) {
          fail("Dynamic Matrix output exceeds INT16 normalization range");
        }
        const float dynamic_scale = static_cast<float>(
            std::ldexp(1.0, output_shift - row_shift));
        for (std::size_t column = 0; column < columns; ++column) {
          const std::size_t output = row * columns + column;
          const std::int64_t rounded = round_shift_nearest_even_wide(
              dynamic_output_accumulators[output], output_shift);
          const std::int64_t code = std::max<std::int64_t>(
              -32768, std::min<std::int64_t>(32767, rounded));
          volatile float scaled = static_cast<float>(code) * dynamic_scale;
          float bias_value = 0.0F;
          const std::string bias_name =
              weight_name.substr(0, weight_name.size() - 6U) + "bias";
          if (!a8_residual_active_ && package_.has_tensor(bias_name, kFloat16)) {
            const TensorView &bias = package_.tensor(bias_name, kFloat16);
            bias_value = float16_to_float(bias.data + column * 2U);
          }
          result[output] = split_scale
              ? std::fma(static_cast<float>(code), dynamic_scale, bias_value)
              : scaled + bias_value;
        }
      }
    }
    return result;
  }

  struct Mqr4Artifact {
    std::vector<std::uint8_t> ddr;
    std::size_t bias_offset = 0U;
    std::size_t bias_bytes = 0U;
    std::size_t ones_offset = 0U;
    std::size_t source_offset = 0U;
    std::size_t weight_offset = 0U;
    std::size_t weight_bytes = 0U;
    std::size_t profile_bytes = 0U;
    std::size_t descriptor_offset = 0U;
    std::size_t columns = 0U;
    std::size_t inner = 0U;
    std::size_t groups = 0U;
    std::size_t tiles = 0U;
    bool bias_enabled = false;
    bool epilogue_constants_loaded = false;
    std::vector<std::size_t> tile_payload_offsets;
    std::vector<std::size_t> profile_tile_offsets;
    std::vector<std::size_t> profile_tile_bytes;
    std::vector<std::uint8_t> l1;
    npu_model_t model{};
    bool model_initialized = false;
  };

  static constexpr std::size_t kMqr4SourceL1 = 0x1000U;
  static constexpr std::size_t kMqr4CodesL1 = 0x6000U;
  static constexpr std::size_t kMqr4WeightL1 = 0x8000U;
  static constexpr std::size_t kMqr4StateL1 = 0x14000U;
  static constexpr std::size_t kMqr4SummaryL1 = 0x14100U;
  static constexpr std::size_t kMqr4WeightL1Alt = 0x20000U;
  static constexpr std::size_t kMqr4WideL1 = 0x60000U;
  static constexpr std::size_t kMqr4ShiftL1 = 0x74000U;
  static constexpr std::size_t kMqr4OutputL1 = 0x76000U;
  static constexpr std::size_t kMqr4OutputScaleL1 = 0x76100U;
  static constexpr std::size_t kMqr4WidenedL1 = 0x76200U;
  static constexpr std::size_t kMqr4OnesL1 = 0x76300U;
  static constexpr std::size_t kMqr4ZerosL1 = 0x76340U;
  static constexpr std::size_t kMqr4Fp32OutputL1 = 0x76400U;
  static constexpr std::size_t kMqr4OutputL1Alt = 0x76500U;
  static constexpr std::size_t kMqr4WidenedL1Alt = 0x76600U;
  static constexpr std::size_t kMqr4Fp32OutputL1Alt = 0x76800U;

  static std::size_t align64(std::size_t value) {
    if (value > std::numeric_limits<std::size_t>::max() - 63U) {
      fail("MQR4 artifact size overflows");
    }
    return (value + 63U) & ~std::size_t{63U};
  }

  Mqr4Artifact build_mqr4_artifact(
      const std::string &weight_name, const TensorView &weight,
      const TensorView &scale, std::size_t group_count) {
    const TensorView &zero = package_.tensor(weight_name + ":zero", kInt8);
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    const std::size_t tiles = (columns + 15U) / 16U;
    Mqr4Artifact artifact;
    artifact.columns = columns;
    artifact.inner = inner;
    artifact.groups = group_count;
    artifact.tiles = tiles;
    artifact.bias_bytes = columns * sizeof(float);
    artifact.bias_offset = 0U;
    artifact.ones_offset = align64(artifact.bias_bytes);
    artifact.source_offset = align64(artifact.ones_offset + 128U);
    artifact.weight_bytes = group_count * tiles * 1024U;
    artifact.weight_offset = align64(
        artifact.source_offset + inner * sizeof(float));
    std::size_t tile_payload_bytes = 0U;
    artifact.profile_bytes = 0U;
    for (std::size_t tile = 0U; tile < tiles; ++tile) {
      const std::size_t tile_columns = std::min<std::size_t>(
          16U, columns - tile * 16U);
      artifact.tile_payload_offsets.push_back(tile_payload_bytes);
      artifact.profile_tile_offsets.push_back(
          tile_payload_bytes + group_count * 1024U);
      artifact.profile_tile_bytes.push_back(
          NPU_MATRIX_MQR4_HEADER_BYTES +
          group_count * tile_columns * NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES);
      tile_payload_bytes = align64(
          tile_payload_bytes + group_count * 1024U +
              artifact.profile_tile_bytes.back());
      artifact.profile_bytes += artifact.profile_tile_bytes.back();
    }
    const std::string suffix = ".weight";
    std::string bias_name;
    if (weight_name.size() >= suffix.size() &&
        weight_name.compare(weight_name.size() - suffix.size(),
                            suffix.size(), suffix) == 0) {
      bias_name = weight_name.substr(0U, weight_name.size() - suffix.size()) +
          ".bias";
    }
    artifact.bias_enabled = !bias_name.empty() &&
        package_.has_tensor(bias_name, kFloat16);
    artifact.descriptor_offset = align64(
        artifact.weight_offset + tile_payload_bytes);
    const std::size_t descriptor_count = 2U + 2U * tiles;
    artifact.ddr.assign(
        artifact.descriptor_offset +
            descriptor_count * NPU_DRV_MQR4_DESC_BYTES,
        0U);
    const std::uint32_t one_bits = UINT32_C(0x3f800000);
    for (std::size_t lane = 0U; lane < 16U; ++lane) {
      std::memcpy(artifact.ddr.data() + artifact.ones_offset + lane * 4U,
                  &one_bits, sizeof(one_bits));
    }

    const auto put_u32 = [&artifact](std::size_t offset, std::uint32_t value) {
      std::memcpy(artifact.ddr.data() + offset, &value, sizeof(value));
    };
    const float clipping =
        quantized_linear_contract(weight_name).activation_clipping_ratio;
    std::uint32_t clipping_bits = 0U;
    std::memcpy(&clipping_bits, &clipping, sizeof(clipping_bits));
    for (std::size_t tile = 0U; tile < tiles; ++tile) {
      const std::size_t base = tile * 16U;
      const std::size_t tile_columns =
          std::min<std::size_t>(16U, columns - base);
      const std::size_t profile = artifact.weight_offset +
          artifact.profile_tile_offsets[tile];
      std::vector<std::pair<std::int32_t, int>> tile_fixed(
          group_count * tile_columns);
      int base_shift = 64;
      int maximum_shift = 0;
      for (std::size_t group = 0U; group < group_count; ++group) {
        for (std::size_t local_column = 0U;
             local_column < tile_columns; ++local_column) {
          const std::size_t column = base + local_column;
          const float weight_scale = load_scalar<float>(
              scale.data + (group * columns + column) * sizeof(float));
          const auto fixed = matrix_fixed_point(weight_scale);
          if ((static_cast<std::uint32_t>(fixed.first) &
               UINT32_C(0x4000007f)) != UINT32_C(0x40000000)) {
            fail("MQR4 compact profile requires normalized M24 scale");
          }
          tile_fixed[group * tile_columns + local_column] = fixed;
          base_shift = std::min(base_shift, fixed.second);
          maximum_shift = std::max(maximum_shift, fixed.second);
        }
      }
      if (maximum_shift - base_shift > 15) {
        fail("MQR4 compact profile shift span exceeds four bits");
      }
      put_u32(profile, NPU_MATRIX_MQR4_MAGIC);
      put_u32(profile + 4U, NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION);
      put_u32(profile + 8U, NPU_MATRIX_MQR4_GROUP_SIZE);
      put_u32(profile + 12U, static_cast<std::uint32_t>(group_count));
      put_u32(profile + 16U, static_cast<std::uint32_t>(columns));
      put_u32(profile + 20U, static_cast<std::uint32_t>(base_shift));
      put_u32(profile + 28U, NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES);
      for (std::size_t group = 0U; group < group_count; ++group) {
        for (std::size_t local_column = 0U;
             local_column < tile_columns; ++local_column) {
          const std::size_t column = base + local_column;
          const std::size_t entry = profile + NPU_MATRIX_MQR4_HEADER_BYTES +
              (group * tile_columns + local_column) *
                  NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES;
          const auto fixed =
              tile_fixed[group * tile_columns + local_column];
          const std::uint32_t packed =
              ((static_cast<std::uint32_t>(fixed.first) >> 7U) &
               UINT32_C(0x007fffff)) |
              ((static_cast<std::uint32_t>(
                    zero.data[group * columns + column]) & 0x0fU) << 24U) |
              (static_cast<std::uint32_t>(fixed.second - base_shift) << 28U);
          put_u32(entry, packed);
        }
        for (std::size_t local_inner = 0U;
             local_inner < NPU_MATRIX_MQR4_GROUP_SIZE; ++local_inner) {
          const std::size_t global_inner =
              group * NPU_MATRIX_MQR4_GROUP_SIZE + local_inner;
          for (std::size_t local_column = 0U;
               local_column < tile_columns; ++local_column) {
            const std::size_t column = base + local_column;
            const std::size_t offset = artifact.weight_offset +
                artifact.tile_payload_offsets[tile] + group * 1024U +
                (local_inner / 8U) * 64U + (local_inner % 8U) * 8U +
                local_column / 2U;
            const std::uint8_t nibble = static_cast<std::uint8_t>(
                packed_value(weight, global_inner, column, 4U)) & 0x0FU;
            if ((local_column & 1U) == 0U) {
              artifact.ddr[offset] = static_cast<std::uint8_t>(
                  (artifact.ddr[offset] & 0xF0U) | nibble);
            } else {
              artifact.ddr[offset] = static_cast<std::uint8_t>(
                  (artifact.ddr[offset] & 0x0FU) | (nibble << 4U));
            }
          }
        }
      }
    }
    if (artifact.bias_enabled) {
      const TensorView &bias = package_.tensor(bias_name, kFloat16);
      if (bias.rank != 1U || bias.shape[0] != columns ||
          bias.bytes != columns * 2U) {
        fail("MQR4 bias tensor has the wrong shape");
      }
      for (std::size_t column = 0U; column < columns; ++column) {
        const float value = float16_to_float(bias.data + column * 2U);
        std::memcpy(artifact.ddr.data() + artifact.bias_offset + column * 4U,
                    &value, sizeof(value));
      }
    }

    npu_drv_dynamic_a8_desc_fields_t dynamic_fields{};
    dynamic_fields.source_addr = kMqr4SourceL1;
    dynamic_fields.state_addr = kMqr4StateL1;
    dynamic_fields.destination_addr = kMqr4CodesL1;
    dynamic_fields.length = static_cast<std::uint32_t>(inner);
    dynamic_fields.source_dtype = NPU_DRV_DTYPE_INT32;
    npu_drv_dynamic_a8_descriptor_t dynamic_descriptor{};
    if (npu_drv_dynamic_a8_descriptor_encode(
            &dynamic_fields, &dynamic_descriptor) != NPU_DRV_OK)
      fail("cannot encode MQR4 v2 DYNAMIC_A8 for " + weight_name);
    std::memcpy(artifact.ddr.data() + artifact.descriptor_offset,
                dynamic_descriptor.bytes, sizeof(dynamic_descriptor.bytes));

    const auto encode_phase = [&](std::size_t descriptor_index,
                                  std::size_t tile, std::uint32_t phase,
                                  bool first, bool last) {
      const std::size_t base = tile * 16U;
      const std::size_t tile_columns =
          std::min<std::size_t>(16U, columns - base);
      const std::size_t weight_l1 = (tile & 1U) == 0U
          ? kMqr4WeightL1 : kMqr4WeightL1Alt;
      const std::size_t profile_l1 =
          weight_l1 + group_count * 1024U;
      npu_drv_mqr4_desc_fields_t fields{};
      fields.descriptor_version = NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE;
      fields.first_tile = first;
      fields.last_tile = last;
      fields.source_addr = kMqr4SourceL1;
      fields.weights_addr = weight_l1;
      fields.profile_addr = profile_l1;
      fields.output_addr = static_cast<std::uint32_t>(
          (tile & 1U) == 0U ? kMqr4OutputL1 : kMqr4OutputL1Alt);
      fields.activation_codes_addr = kMqr4CodesL1;
      fields.wide_accumulators_addr = static_cast<std::uint32_t>(
          kMqr4WideL1 + base * NPU_DRV_MQR4_COMPACT_WIDE_BYTES);
      fields.common_shifts_addr = static_cast<std::uint32_t>(
          kMqr4ShiftL1 + base);
      fields.output_scale_addr = kMqr4OutputScaleL1;
      fields.source_bytes = inner * sizeof(float);
      fields.weights_bytes = group_count * 1024U;
      fields.profile_bytes = artifact.profile_tile_bytes[tile];
      fields.output_bytes = 64U;
      fields.activation_codes_bytes = inner;
      fields.wide_accumulators_bytes =
          tile_columns * NPU_DRV_MQR4_COMPACT_WIDE_BYTES;
      fields.common_shifts_bytes = static_cast<std::uint32_t>(tile_columns);
      fields.output_scale_bytes = sizeof(float);
      fields.n = static_cast<std::uint32_t>(columns);
      fields.k = static_cast<std::uint32_t>(inner);
      fields.tile_column_base = static_cast<std::uint32_t>(base);
      fields.tile_columns = static_cast<std::uint32_t>(tile_columns);
      fields.phase = phase;
      fields.state_addr = kMqr4StateL1;
      fields.state_bytes = NPU_DRV_MQR4_STATE_BYTES;
      fields.summary_addr = kMqr4SummaryL1;
      fields.summary_bytes = static_cast<std::uint32_t>(
          tiles * NPU_DRV_MQR4_SUMMARY_BYTES);
      fields.summary_stride = NPU_DRV_MQR4_SUMMARY_BYTES;
      fields.total_tiles = static_cast<std::uint32_t>(tiles);
      npu_drv_mqr4_descriptor_t descriptor{};
      if (npu_drv_mqr4_descriptor_encode(&fields, &descriptor) != NPU_DRV_OK)
        fail("cannot encode staged MQR4 v2 descriptor for " + weight_name);
      std::memcpy(artifact.ddr.data() + artifact.descriptor_offset +
                      descriptor_index * NPU_DRV_MQR4_DESC_BYTES,
                  descriptor.bytes, sizeof(descriptor.bytes));
    };
    for (std::size_t tile = 0U; tile < tiles; ++tile)
      encode_phase(1U + tile, tile, NPU_DRV_MQR4_PHASE_ACCUM,
                   tile == 0U, tile + 1U == tiles);
    encode_phase(1U + tiles, 0U, NPU_DRV_MQR4_PHASE_REDUCE, true, true);
    for (std::size_t tile = 0U; tile < tiles; ++tile)
      encode_phase(2U + tiles + tile, tile, NPU_DRV_MQR4_PHASE_FINAL,
                   tile == 0U, tile + 1U == tiles);
    return artifact;
  }

  std::vector<float> execute_mqr4_awq(
      const std::string &weight_name, const TensorView &weight,
      const TensorView &scale, const std::vector<float> &source,
      std::size_t rows, std::size_t group_size,
      std::size_t group_count, std::size_t bits) {
    const TensorView &zero = package_.tensor(weight_name + ":zero", kInt8);
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    if (bits != 4U || group_size != NPU_MATRIX_MQR4_GROUP_SIZE ||
        inner % group_size != 0U || source.size() != rows * inner ||
        weight.rank != 2U || zero.rank != 2U ||
        zero.shape[0] != group_count || zero.shape[1] != columns ||
        scale.rank != 2U || scale.shape[0] != group_count ||
        scale.shape[1] != columns ||
        zero.bytes != group_count * columns ||
        scale.bytes != group_count * columns * sizeof(float) ||
        rows == 0U || rows > std::numeric_limits<std::uint32_t>::max()) {
      fail("MQR4 Linear dimensions do not match the package");
    }
    auto found = mqr4_artifacts_.find(weight_name);
    if (found == mqr4_artifacts_.end()) {
      found = mqr4_artifacts_.emplace(
          weight_name,
          build_mqr4_artifact(weight_name, weight, scale, group_count)).first;
      if (found->second.weight_bytes >
              std::numeric_limits<std::uint64_t>::max() -
                  mqr4_unique_weight_bytes_ ||
          found->second.profile_bytes >
              std::numeric_limits<std::uint64_t>::max() -
                  mqr4_unique_profile_bytes_) {
        fail("MQR4 unique payload byte count overflows");
      }
      mqr4_unique_weight_bytes_ += found->second.weight_bytes;
      mqr4_unique_profile_bytes_ += found->second.profile_bytes;
    }
    Mqr4Artifact &artifact = found->second;
    if (artifact.columns != columns || artifact.inner != inner) {
      fail("cached MQR4 artifact shape changed");
    }
    if (kMqr4SourceL1 + inner * sizeof(float) > kMqr4CodesL1 ||
        kMqr4CodesL1 + inner > kMqr4WeightL1 ||
        kMqr4WeightL1 + group_count * 1024U +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                group_count * 16U * NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES >
            kMqr4StateL1 ||
        kMqr4WeightL1Alt + group_count * 1024U +
                NPU_MATRIX_MQR4_HEADER_BYTES +
                group_count * 16U * NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES >
            kMqr4WideL1 ||
        kMqr4SummaryL1 + artifact.tiles * NPU_DRV_MQR4_SUMMARY_BYTES >
            kMqr4WideL1 ||
        kMqr4WideL1 + columns * NPU_DRV_MQR4_COMPACT_WIDE_BYTES >
            kMqr4ShiftL1 ||
        kMqr4ShiftL1 + columns > kMqr4OutputL1 ||
        kMqr4Fp32OutputL1Alt + 64U > NPU_REF_L1_BYTES) {
      fail("MQR4 v2 tile working set exceeds the target L1 layout");
    }
    if (!artifact.model_initialized) {
      artifact.l1.assign(NPU_REF_L1_BYTES, 0U);
      npu_config_t config{};
      npu_config_reference(&config);
      config.l1_bytes = NPU_REF_L1_BYTES;
      if (npu_model_init(
              &artifact.model, &config,
              artifact.l1.data(), artifact.l1.size(),
              artifact.ddr.data(), artifact.ddr.size()) !=
          NPU_STATUS_SUCCESS) {
        fail("cannot initialize the persistent MQR4 CModel");
      }
      artifact.model_initialized = true;
    }
    std::vector<float> result(rows * columns);
    enum class Mqr4Stage {
      kDma,
      kDynamicA8,
      kAccum,
      kReduce,
      kFinal,
      kFp32Mac,
    };
    enum class Mqr4DmaObject {
      kNone,
      kCombinedWeightProfile,
      kWeight,
      kProfile,
      kActivation,
      kWide,
      kShift,
      kOutput,
      kBias,
      kConstant,
    };
    const auto add_cycles = [](std::uint64_t cycles,
                               std::uint64_t *counter) {
      if (cycles > std::numeric_limits<std::uint64_t>::max() - *counter)
        *counter = std::numeric_limits<std::uint64_t>::max();
      else
        *counter += cycles;
    };
    const auto account_stage = [&](Mqr4Stage stage, std::uint64_t cycles) {
      std::uint64_t *counter = nullptr;
      switch (stage) {
        case Mqr4Stage::kDma:
          counter = &mqr4_cycle_breakdown_.dma_active_cycles;
          break;
        case Mqr4Stage::kDynamicA8:
          counter = &mqr4_cycle_breakdown_.dynamic_a8_active_cycles;
          break;
        case Mqr4Stage::kAccum:
          counter = &mqr4_cycle_breakdown_.accum_active_cycles;
          break;
        case Mqr4Stage::kReduce:
          counter = &mqr4_cycle_breakdown_.reduce_active_cycles;
          break;
        case Mqr4Stage::kFinal:
          counter = &mqr4_cycle_breakdown_.final_active_cycles;
          break;
        case Mqr4Stage::kFp32Mac:
          counter = &mqr4_cycle_breakdown_.fp32_mac_active_cycles;
          break;
      }
      add_cycles(cycles, counter);
    };
    const auto account_dma = [&](Mqr4DmaObject object, std::uint64_t bytes,
                                 bool source_ddr, bool destination_ddr) {
      if (object == Mqr4DmaObject::kNone)
        return;
      if (source_ddr)
        add_cycles(bytes, &mqr4_cycle_breakdown_.dma_ddr_read_bytes);
      if (destination_ddr)
        add_cycles(bytes, &mqr4_cycle_breakdown_.dma_ddr_write_bytes);
      if (!source_ddr && !destination_ddr)
        add_cycles(bytes, &mqr4_cycle_breakdown_.dma_l1_to_l1_bytes);
      std::uint64_t *counter = nullptr;
      switch (object) {
        case Mqr4DmaObject::kNone:
          return;
        case Mqr4DmaObject::kCombinedWeightProfile:
          return;
        case Mqr4DmaObject::kWeight:
          counter = &mqr4_cycle_breakdown_.dma_weight_bytes;
          break;
        case Mqr4DmaObject::kProfile:
          counter = &mqr4_cycle_breakdown_.dma_profile_bytes;
          break;
        case Mqr4DmaObject::kActivation:
          counter = &mqr4_cycle_breakdown_.dma_activation_bytes;
          break;
        case Mqr4DmaObject::kWide:
          counter = &mqr4_cycle_breakdown_.dma_wide_bytes;
          break;
        case Mqr4DmaObject::kShift:
          counter = &mqr4_cycle_breakdown_.dma_shift_bytes;
          break;
        case Mqr4DmaObject::kOutput:
          counter = &mqr4_cycle_breakdown_.dma_output_bytes;
          break;
        case Mqr4DmaObject::kBias:
          counter = &mqr4_cycle_breakdown_.dma_bias_bytes;
          break;
        case Mqr4DmaObject::kConstant:
          counter = &mqr4_cycle_breakdown_.dma_constant_bytes;
          break;
      }
      add_cycles(bytes, counter);
    };
    const auto submit_command = [&](npu_drv_opcode_t opcode,
                                    npu_drv_dtype_t dtype,
                                    const npu_drv_payload80_t &payload,
                                    bool functional_matrix,
                                    std::uint64_t expected_progress,
                                    Mqr4Stage stage) {
      npu_drv_cmd_fields_t command_fields{};
      npu_drv_cmd128_t command{};
      npu_task_result_t task_result{};
      command_fields.command_id = 1U;
      command_fields.opcode = opcode;
      command_fields.dtype = dtype;
      command_fields.header_flags = NPU_DRV_HEADER_ORDERED;
      command_fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
      command_fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
      command_fields.signal_event.id = NPU_DRV_EVENT_NONE;
      command_fields.payload = payload;
      if (npu_drv_cmd128_encode(&command_fields, &command) != NPU_DRV_OK)
        fail("cannot encode an MQR4 v2 command for " + weight_name);
      npu_status_t status = npu_model_submit_wire(
          &artifact.model, command.lo, command.hi);
      if (status == NPU_STATUS_SUCCESS) {
        if (functional_matrix) {
          status = npu_model_execute_mqr4_functional(
              &artifact.model, command_fields.command_id, &task_result);
        } else {
          status = npu_model_run(&artifact.model, UINT64_C(10000000));
          if (status == NPU_STATUS_SUCCESS)
            status = npu_model_query(
                &artifact.model, command_fields.command_id, 1, &task_result);
        }
      }
      if (status != NPU_STATUS_SUCCESS ||
          task_result.status != NPU_STATUS_SUCCESS ||
          task_result.progress != expected_progress) {
        fail("staged MQR4 v2 command failed with status " +
             std::to_string(static_cast<unsigned>(status)) +
             ", task status " +
             std::to_string(static_cast<unsigned>(task_result.status)) +
             ", progress " + std::to_string(task_result.progress) +
             "/" + std::to_string(expected_progress) +
             " while executing " + weight_name);
      }
      const std::uint64_t cycles =
          task_result.end_cycle - task_result.start_cycle;
      add_cycles(cycles, &mqr4_estimated_cycles_);
      account_stage(stage, cycles);
    };
    const auto submit_descriptor = [&](std::size_t descriptor_index,
                                       npu_drv_opcode_t opcode,
                                       bool functional_matrix,
                                       std::uint64_t expected_progress,
                                       Mqr4Stage stage) {
      npu_drv_payload80_t payload{};
      const std::uint64_t descriptor_addr = artifact.descriptor_offset +
          descriptor_index * NPU_DRV_MQR4_DESC_BYTES;
      if (npu_drv_external_desc_payload_encode(
              descriptor_addr, &payload) != NPU_DRV_OK)
        fail("cannot encode an MQR4 v2 descriptor pointer for " + weight_name);
      submit_command(opcode, NPU_DRV_DTYPE_INT32, payload,
                     functional_matrix, expected_progress, stage);
    };
    const auto encode_dma = [&](std::uint32_t source_addr, bool source_ddr,
                                std::uint32_t destination_addr,
                                bool destination_ddr,
                                npu_drv_dtype_t destination_dtype,
                                std::uint32_t count,
                                npu_drv_payload80_t *payload) {
      std::uint32_t source_ref = 0U;
      std::uint32_t destination_ref = 0U;
      *payload = {};
      if (npu_drv_aref_encode(source_ddr ? 1U : 0U, 0U, source_addr,
                              &source_ref) != NPU_DRV_OK ||
          npu_drv_aref_encode(destination_ddr ? 1U : 0U, 0U,
                              destination_addr,
                              &destination_ref) != NPU_DRV_OK ||
          npu_drv_payload_field_set(payload, 52U, 28U, source_ref) !=
              NPU_DRV_OK ||
          npu_drv_payload_field_set(payload, 24U, 28U, destination_ref) !=
              NPU_DRV_OK ||
          npu_drv_payload_field_set(payload, 4U, 20U, count) != NPU_DRV_OK ||
          npu_drv_payload_field_set(payload, 2U, 2U,
                                    destination_dtype) != NPU_DRV_OK) {
        fail("cannot encode an MQR4 v2 DMA command for " + weight_name);
      }
    };
    const auto submit_dma = [&](std::uint32_t source_addr, bool source_ddr,
                                std::uint32_t destination_addr,
                                bool destination_ddr,
                                npu_drv_dtype_t source_dtype,
                                npu_drv_dtype_t destination_dtype,
                                std::uint32_t count,
                                std::uint64_t expected_progress,
                                Mqr4DmaObject object) {
      npu_drv_payload80_t payload{};
      encode_dma(source_addr, source_ddr, destination_addr, destination_ddr,
                 destination_dtype, count, &payload);
      submit_command(NPU_DRV_OPCODE_DMA_COPY_1D, source_dtype, payload,
                     false, expected_progress, Mqr4Stage::kDma);
      account_dma(object, expected_progress, source_ddr, destination_ddr);
    };
    const auto encode_fp32_epilogue = [&](std::size_t tile,
                                           std::size_t tile_columns,
                                           npu_drv_payload80_t *payload) {
      const std::size_t widened_l1 = (tile & 1U) == 0U
          ? kMqr4WidenedL1 : kMqr4WidenedL1Alt;
      const std::size_t output_l1 = (tile & 1U) == 0U
          ? kMqr4Fp32OutputL1 : kMqr4Fp32OutputL1Alt;
      std::uint16_t widened_ref = 0U;
      std::uint16_t ones_ref = 0U;
      std::uint16_t scale_ref = 0U;
      std::uint16_t output_ref = 0U;
      *payload = {};
      if (npu_drv_lref_encode(widened_l1, 4U, 16U, &widened_ref) !=
              NPU_DRV_OK ||
          npu_drv_lref_encode(kMqr4OnesL1, 4U, 16U, &ones_ref) !=
              NPU_DRV_OK ||
          npu_drv_lref_encode(kMqr4OutputScaleL1, 4U, 16U, &scale_ref) !=
              NPU_DRV_OK ||
          npu_drv_lref_encode(output_l1, 4U, 16U, &output_ref) !=
              NPU_DRV_OK ||
          npu_drv_complex_fp32_mac_row_scaled_payload_encode(
              widened_ref, ones_ref, scale_ref, output_ref, 1U,
              static_cast<std::uint16_t>(tile_columns), 1U, 1U,
              payload) != NPU_DRV_OK) {
        fail("cannot encode the MQR4 FP32 bias epilogue for " + weight_name);
      }
    };
    struct Pending {
      std::uint16_t command_id;
      std::uint64_t expected_progress;
      Mqr4Stage stage;
      Mqr4DmaObject dma_object;
      bool source_ddr;
      bool destination_ddr;
    };
    const auto queue_pending = [&](std::array<Pending, 4> &pending,
                                   std::size_t &pending_count,
                                   std::uint16_t command_id,
                                   npu_drv_opcode_t opcode,
                                   npu_drv_dtype_t dtype,
                                   const npu_drv_payload80_t &payload,
                                   std::uint64_t expected_progress,
                                   Mqr4Stage stage,
                                   Mqr4DmaObject dma_object,
                                   bool source_ddr,
                                   bool destination_ddr) {
      npu_drv_cmd_fields_t fields{};
      npu_drv_cmd128_t command{};
      if (pending_count >= pending.size())
        fail("too many overlapped MQR4 commands for " + weight_name);
      fields.command_id = command_id;
      fields.opcode = opcode;
      fields.dtype = dtype;
      fields.wait_event[0].id = NPU_DRV_EVENT_NONE;
      fields.wait_event[1].id = NPU_DRV_EVENT_NONE;
      fields.signal_event.id = NPU_DRV_EVENT_NONE;
      fields.payload = payload;
      if (npu_drv_cmd128_encode(&fields, &command) != NPU_DRV_OK ||
          npu_model_submit_wire(&artifact.model, command.lo, command.hi) !=
              NPU_STATUS_SUCCESS) {
        fail("cannot queue an overlapped MQR4 command for " + weight_name);
      }
      pending[pending_count++] = {
          command_id, expected_progress, stage, dma_object,
          source_ddr, destination_ddr};
    };
    const auto run_pending = [&](const std::array<Pending, 4> &pending,
                                 std::size_t pending_count,
                                 const char *operation) {
      const std::uint64_t cycle_start = artifact.model.cycle;
      npu_status_t status = npu_model_run(
          &artifact.model, UINT64_C(10000000));
      for (std::size_t index = 0U;
           status == NPU_STATUS_SUCCESS && index < pending_count; ++index) {
        npu_task_result_t task_result{};
        status = npu_model_query(
            &artifact.model, pending[index].command_id, 1, &task_result);
        if (status == NPU_STATUS_SUCCESS &&
            (task_result.status != NPU_STATUS_SUCCESS ||
             task_result.progress != pending[index].expected_progress)) {
          status = task_result.status == NPU_STATUS_SUCCESS
              ? NPU_STATUS_BAD_DESC : task_result.status;
        }
        if (status == NPU_STATUS_SUCCESS) {
          account_stage(pending[index].stage,
                        task_result.end_cycle - task_result.start_cycle);
          account_dma(pending[index].dma_object,
                      pending[index].expected_progress,
                      pending[index].source_ddr,
                      pending[index].destination_ddr);
        }
      }
      if (status != NPU_STATUS_SUCCESS) {
        fail(std::string("overlapped MQR4 ") + operation +
             " failed with status " +
             std::to_string(static_cast<unsigned>(status)) +
             " while executing " + weight_name);
      }
      add_cycles(artifact.model.cycle - cycle_start, &mqr4_estimated_cycles_);
    };
    const auto submit_dynamic_with_first_payload = [&]() {
      std::array<Pending, 4> pending{};
      std::size_t pending_count = 0U;
      npu_drv_payload80_t dynamic_payload{};
      npu_drv_payload80_t dma_payload{};
      if (npu_drv_external_desc_payload_encode(
              artifact.descriptor_offset, &dynamic_payload) != NPU_DRV_OK) {
        fail("cannot encode overlapped Dynamic A8 descriptor for " +
             weight_name);
      }
      queue_pending(pending, pending_count, 1U,
                    NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8,
                    NPU_DRV_DTYPE_INT32, dynamic_payload, inner,
                    Mqr4Stage::kDynamicA8, Mqr4DmaObject::kNone,
                    false, false);
      const std::size_t payload_bytes = group_count * 1024U +
          artifact.profile_tile_bytes[0U];
      encode_dma(static_cast<std::uint32_t>(artifact.weight_offset +
                     artifact.tile_payload_offsets[0U]), true,
                 kMqr4WeightL1, false, NPU_DRV_DTYPE_INT8,
                 static_cast<std::uint32_t>(payload_bytes), &dma_payload);
      queue_pending(pending, pending_count, 2U,
                    NPU_DRV_OPCODE_DMA_COPY_1D, NPU_DRV_DTYPE_INT8,
                    dma_payload, payload_bytes, Mqr4Stage::kDma,
                    Mqr4DmaObject::kCombinedWeightProfile, true, false);
      run_pending(pending, pending_count, "Dynamic A8/first-payload");
      add_cycles(group_count * 1024U,
                 &mqr4_cycle_breakdown_.dma_weight_bytes);
      add_cycles(artifact.profile_tile_bytes[0U],
                 &mqr4_cycle_breakdown_.dma_profile_bytes);
    };
    const auto submit_accum_with_prefetch = [&](std::size_t tile) {
      std::array<Pending, 4> pending{};
      std::size_t pending_count = 0U;

      const std::size_t tile_columns = std::min<std::size_t>(
          16U, columns - tile * 16U);
      npu_drv_payload80_t matrix_payload{};
      if (npu_drv_external_desc_payload_encode(
              artifact.descriptor_offset +
                  (1U + tile) * NPU_DRV_MQR4_DESC_BYTES,
              &matrix_payload) != NPU_DRV_OK) {
        fail("cannot encode an overlapped MQR4 descriptor pointer for " +
             weight_name);
      }
      queue_pending(pending, pending_count, 1U,
                    NPU_DRV_OPCODE_MATRIX_MQR4_GEMM,
                    NPU_DRV_DTYPE_INT32, matrix_payload, tile_columns,
                    Mqr4Stage::kAccum, Mqr4DmaObject::kNone, false, false);
      add_cycles(((inner + 7U) / 8U) * tile_columns,
                 &mqr4_cycle_breakdown_.active_pe_slots);
      add_cycles(((inner + 7U) / 8U) * ((tile_columns + 7U) / 8U) * 8U,
                 &mqr4_cycle_breakdown_.available_pe_slots);

      if (tile + 1U < artifact.tiles) {
        const std::size_t next = tile + 1U;
        const std::uint32_t weight_l1 = static_cast<std::uint32_t>(
            (next & 1U) == 0U ? kMqr4WeightL1 : kMqr4WeightL1Alt);
        const std::uint32_t payload_l1 = weight_l1;
        npu_drv_payload80_t payload{};
        const std::size_t payload_bytes = group_count * 1024U +
            artifact.profile_tile_bytes[next];
        encode_dma(static_cast<std::uint32_t>(
                       artifact.weight_offset +
                       artifact.tile_payload_offsets[next]), true,
                   payload_l1, false, NPU_DRV_DTYPE_INT8,
                   static_cast<std::uint32_t>(payload_bytes), &payload);
        queue_pending(pending, pending_count, 2U,
                      NPU_DRV_OPCODE_DMA_COPY_1D, NPU_DRV_DTYPE_INT8,
                      payload, payload_bytes, Mqr4Stage::kDma,
                      Mqr4DmaObject::kCombinedWeightProfile, true, false);
      }
      run_pending(pending, pending_count, "ACCUM/prefetch");
      if (tile + 1U < artifact.tiles) {
        add_cycles(group_count * 1024U,
                   &mqr4_cycle_breakdown_.dma_weight_bytes);
        add_cycles(artifact.profile_tile_bytes[tile + 1U],
                   &mqr4_cycle_breakdown_.dma_profile_bytes);
      }
    };
    const auto encode_final = [&](std::size_t tile,
                                  npu_drv_payload80_t *payload) {
      if (npu_drv_external_desc_payload_encode(
              artifact.descriptor_offset +
                  (2U + artifact.tiles + tile) * NPU_DRV_MQR4_DESC_BYTES,
              payload) != NPU_DRV_OK) {
        fail("cannot encode overlapped MQR4 FINAL descriptor for " +
             weight_name);
      }
    };
    const auto encode_bias_or_zero = [&](std::size_t tile,
                                          std::size_t tile_columns,
                                          npu_drv_payload80_t *payload,
                                          bool *source_ddr,
                                          Mqr4DmaObject *object) {
      const std::uint32_t fp32_output_l1 = static_cast<std::uint32_t>(
          (tile & 1U) == 0U
              ? kMqr4Fp32OutputL1 : kMqr4Fp32OutputL1Alt);
      const bool apply_bias = artifact.bias_enabled && !a8_residual_active_;
      const std::uint32_t source_addr = apply_bias
          ? static_cast<std::uint32_t>(
                artifact.bias_offset + tile * 16U * sizeof(float))
          : static_cast<std::uint32_t>(kMqr4ZerosL1);
      *source_ddr = apply_bias;
      *object = apply_bias
          ? Mqr4DmaObject::kBias : Mqr4DmaObject::kConstant;
      encode_dma(source_addr, *source_ddr, fp32_output_l1, false,
                 NPU_DRV_DTYPE_INT32,
                 static_cast<std::uint32_t>(tile_columns), payload);
    };
    const auto submit_final_with_bias = [&](std::size_t tile,
                                             std::size_t tile_columns) {
      std::array<Pending, 4> pending{};
      std::size_t pending_count = 0U;
      npu_drv_payload80_t matrix_payload{};
      npu_drv_payload80_t bias_payload{};
      bool bias_source_ddr = false;
      Mqr4DmaObject bias_object = Mqr4DmaObject::kNone;
      encode_final(tile, &matrix_payload);
      queue_pending(pending, pending_count, 1U,
                    NPU_DRV_OPCODE_MATRIX_MQR4_GEMM,
                    NPU_DRV_DTYPE_INT32, matrix_payload, tile_columns,
                    Mqr4Stage::kFinal, Mqr4DmaObject::kNone, false, false);
      encode_bias_or_zero(tile, tile_columns, &bias_payload,
                          &bias_source_ddr, &bias_object);
      queue_pending(pending, pending_count, 2U,
                    NPU_DRV_OPCODE_DMA_COPY_1D, NPU_DRV_DTYPE_INT32,
                    bias_payload, tile_columns * sizeof(float),
                    Mqr4Stage::kDma, bias_object, bias_source_ddr, false);
      run_pending(pending, pending_count, "FINAL/bias");
    };
    const auto submit_widen_with_next_final = [&] (
        std::size_t tile, std::size_t tile_columns) {
      std::array<Pending, 4> pending{};
      std::size_t pending_count = 0U;
      const std::uint32_t output_l1 = static_cast<std::uint32_t>(
          (tile & 1U) == 0U ? kMqr4OutputL1 : kMqr4OutputL1Alt);
      const std::uint32_t widened_l1 = static_cast<std::uint32_t>(
          (tile & 1U) == 0U ? kMqr4WidenedL1 : kMqr4WidenedL1Alt);
      npu_drv_payload80_t widen_payload{};
      encode_dma(output_l1, false, widened_l1, false,
                 NPU_DRV_DTYPE_INT32,
                 static_cast<std::uint32_t>(tile_columns), &widen_payload);
      queue_pending(pending, pending_count, 1U,
                    NPU_DRV_OPCODE_DMA_COPY_1D, NPU_DRV_DTYPE_INT16,
                    widen_payload, tile_columns * sizeof(std::int32_t),
                    Mqr4Stage::kDma, Mqr4DmaObject::kOutput, false, false);
      if (tile + 1U < artifact.tiles) {
        const std::size_t next = tile + 1U;
        const std::size_t next_columns = std::min<std::size_t>(
            16U, columns - next * 16U);
        npu_drv_payload80_t final_payload{};
        encode_final(next, &final_payload);
        queue_pending(pending, pending_count, 2U,
                      NPU_DRV_OPCODE_MATRIX_MQR4_GEMM,
                      NPU_DRV_DTYPE_INT32, final_payload, next_columns,
                      Mqr4Stage::kFinal, Mqr4DmaObject::kNone, false, false);
      }
      run_pending(pending, pending_count, "widen/next-FINAL");
    };
    const auto submit_epilogue_wave = [&] (
        std::size_t tile, std::size_t tile_columns) {
      std::array<Pending, 4> pending{};
      std::size_t pending_count = 0U;
      npu_drv_payload80_t epilogue_payload{};
      encode_fp32_epilogue(tile, tile_columns, &epilogue_payload);
      queue_pending(pending, pending_count, 1U,
                    NPU_DRV_OPCODE_COMPLEX_FP32_MAC,
                    NPU_DRV_DTYPE_INT32, epilogue_payload, tile_columns,
                    Mqr4Stage::kFp32Mac, Mqr4DmaObject::kNone, false, false);
      if (tile + 1U < artifact.tiles) {
        const std::size_t next = tile + 1U;
        const std::size_t next_columns = std::min<std::size_t>(
            16U, columns - next * 16U);
        npu_drv_payload80_t bias_payload{};
        bool bias_source_ddr = false;
        Mqr4DmaObject bias_object = Mqr4DmaObject::kNone;
        encode_bias_or_zero(next, next_columns, &bias_payload,
                            &bias_source_ddr, &bias_object);
        queue_pending(pending, pending_count, 2U,
                      NPU_DRV_OPCODE_DMA_COPY_1D, NPU_DRV_DTYPE_INT32,
                      bias_payload, next_columns * sizeof(float),
                      Mqr4Stage::kDma, bias_object, bias_source_ddr, false);

        const std::uint32_t next_output_l1 = static_cast<std::uint32_t>(
            (next & 1U) == 0U ? kMqr4OutputL1 : kMqr4OutputL1Alt);
        const std::uint32_t next_widened_l1 = static_cast<std::uint32_t>(
            (next & 1U) == 0U ? kMqr4WidenedL1 : kMqr4WidenedL1Alt);
        npu_drv_payload80_t widen_payload{};
        encode_dma(next_output_l1, false, next_widened_l1, false,
                   NPU_DRV_DTYPE_INT32,
                   static_cast<std::uint32_t>(next_columns), &widen_payload);
        queue_pending(pending, pending_count, 3U,
                      NPU_DRV_OPCODE_DMA_COPY_1D, NPU_DRV_DTYPE_INT16,
                      widen_payload, next_columns * sizeof(std::int32_t),
                      Mqr4Stage::kDma, Mqr4DmaObject::kOutput, false, false);
      }
      if (tile + 2U < artifact.tiles) {
        const std::size_t following = tile + 2U;
        const std::size_t following_columns = std::min<std::size_t>(
            16U, columns - following * 16U);
        npu_drv_payload80_t final_payload{};
        encode_final(following, &final_payload);
        queue_pending(pending, pending_count, 4U,
                      NPU_DRV_OPCODE_MATRIX_MQR4_GEMM,
                      NPU_DRV_DTYPE_INT32, final_payload,
                      following_columns, Mqr4Stage::kFinal,
                      Mqr4DmaObject::kNone, false, false);
      }
      run_pending(pending, pending_count,
                  "epilogue/next-bias-widen/following-FINAL");
    };
    for (std::size_t row = 0U; row < rows; ++row) {
      std::memcpy(artifact.ddr.data() + artifact.source_offset,
                  source.data() + row * inner,
                  inner * sizeof(float));
      std::memset(artifact.l1.data() + kMqr4CodesL1, 0, inner);
      std::memset(artifact.l1.data() + kMqr4SummaryL1, 0,
                  artifact.tiles * NPU_DRV_MQR4_SUMMARY_BYTES);
      std::memset(artifact.l1.data() + kMqr4OutputScaleL1, 0, 16U);
      const float clipping =
          quantized_linear_contract(weight_name).activation_clipping_ratio;
      std::uint32_t clipping_bits = 0U;
      std::memcpy(&clipping_bits, &clipping, sizeof(clipping_bits));
      if (npu_drv_m4ts_state_init(
              static_cast<std::uint32_t>(artifact.tiles), clipping_bits,
              artifact.l1.data() + kMqr4StateL1) != NPU_DRV_OK) {
        fail("cannot initialize MQR4 v2 token state for " + weight_name);
      }
      if (!artifact.epilogue_constants_loaded) {
        submit_dma(static_cast<std::uint32_t>(artifact.ones_offset), true,
                   kMqr4OnesL1, false, NPU_DRV_DTYPE_INT32,
                   NPU_DRV_DTYPE_INT32, 32U, 128U,
                   Mqr4DmaObject::kConstant);
        artifact.epilogue_constants_loaded = true;
      }
      submit_dma(static_cast<std::uint32_t>(artifact.source_offset), true,
                 kMqr4SourceL1, false, NPU_DRV_DTYPE_INT32,
                 NPU_DRV_DTYPE_INT32, static_cast<std::uint32_t>(inner),
                 inner * sizeof(float), Mqr4DmaObject::kActivation);
      submit_dynamic_with_first_payload();
      for (std::size_t tile = 0U; tile < artifact.tiles; ++tile) {
        submit_accum_with_prefetch(tile);
      }
      submit_descriptor(1U + artifact.tiles,
                        NPU_DRV_OPCODE_MATRIX_MQR4_GEMM, true,
                        artifact.tiles, Mqr4Stage::kReduce);
      float stored_scale = 0.0F;
      std::memcpy(&stored_scale, artifact.l1.data() + kMqr4OutputScaleL1,
                  sizeof(stored_scale));
      if (!std::isfinite(stored_scale) || stored_scale <= 0.0F) {
        fail("MQR4 output scale artifact is invalid");
      }
      if (artifact.tiles != 0U) {
        const std::size_t first_columns = std::min<std::size_t>(16U, columns);
        submit_final_with_bias(0U, first_columns);
        submit_widen_with_next_final(0U, first_columns);
      }
      for (std::size_t tile = 0U; tile < artifact.tiles; ++tile) {
        const std::size_t base = tile * 16U;
        const std::size_t tile_columns =
            std::min<std::size_t>(16U, columns - base);
        submit_epilogue_wave(tile, tile_columns);
        const std::size_t fp32_output_l1 = (tile & 1U) == 0U
            ? kMqr4Fp32OutputL1 : kMqr4Fp32OutputL1Alt;
        for (std::size_t local = 0U; local < tile_columns; ++local) {
          const std::size_t column = base + local;
          std::memcpy(&result[row * columns + column],
                      artifact.l1.data() + fp32_output_l1 +
                          local * sizeof(float), sizeof(float));
        }
      }
    }
    return result;
  }

  struct HostQuantized {
    std::vector<std::int16_t> values;
    double scale;
    bool all_zero;
  };

  static std::int32_t float_word(float value) {
    std::int32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
  }

  static double maximum_host_abs(const float *source, std::size_t width) {
    double maximum = 0;
    for (std::size_t i = 0; i < width; ++i) {
      if (!std::isfinite(source[i])) fail("non-finite integer Host input");
      maximum = std::max(maximum, std::abs(static_cast<double>(source[i])));
    }
    return maximum;
  }

  static HostQuantized quantize_host(const float *source, std::size_t width, int limit = 32767) {
    const double maximum = maximum_host_abs(source, width);
    HostQuantized result{std::vector<std::int16_t>(width),
        maximum == 0 ? 1.0 : std::max(1e-30, maximum / limit), maximum == 0};
    for (std::size_t i = 0; i < width; ++i) {
      // Explicit nearest-even; independent of the process floating rounding mode.
      const double scaled = source[i] / result.scale;
      const double magnitude = std::abs(scaled), lower = std::floor(magnitude);
      const double fraction = magnitude - lower;
      const double rounded = lower + ((fraction > 0.5 || (fraction == 0.5 && std::fmod(lower, 2.0) != 0)) ? 1 : 0);
      result.values[i] = static_cast<std::int16_t>(std::copysign(std::min<double>(limit, rounded), scaled));
    }
    return result;
  }

  static std::pair<std::int32_t, std::int32_t> q31(double value) {
    if (!std::isfinite(value) || value < 0 || value >= 1)
      fail("unsupported integer Host rescaling multiplier");
    if (value == 0) return {0, 0};
    int shift;
    const double significand = std::frexp(value, &shift);
    auto multiplier = static_cast<std::int64_t>(std::floor(significand * 2147483648.0 + 0.5));
    if (multiplier == 2147483648LL) { multiplier /= 2; ++shift; }
    if (shift < -31) return {0, 0};
    if (shift > 0) fail("integer Host rescaling requires a positive shift");
    return {static_cast<std::int32_t>(multiplier), shift};
  }

  static std::pair<std::int32_t, std::int32_t> q31_general(double value) {
    if (!std::isfinite(value) || value < 0.0) {
      fail("invalid general fixed-point multiplier");
    }
    if (value == 0.0) return {0, 0};
    int shift = 0;
    const double significand = std::frexp(value, &shift);
    std::int64_t multiplier = static_cast<std::int64_t>(
        std::floor(significand * 2147483648.0 + 0.5));
    if (multiplier == INT64_C(2147483648)) {
      multiplier >>= 1;
      ++shift;
    }
    if (shift < -31) return {0, 0};
    if (shift > 30) fail("general fixed-point multiplier shift is too large");
    return {static_cast<std::int32_t>(multiplier), shift};
  }

  static std::int32_t quantized_code(float value, float scale,
                                     std::int32_t lower,
                                     std::int32_t upper) {
    if (!std::isfinite(value)) fail("non-finite static quantized input");
    return static_cast<std::int32_t>(std::max(
        static_cast<double>(lower), std::min(static_cast<double>(upper),
            std::nearbyint(static_cast<double>(value) / scale))));
  }

  static std::int64_t saturating_accumulate(std::int64_t accumulator,
                                            std::int64_t term) {
    return std::max<std::int64_t>(
        std::numeric_limits<std::int32_t>::min(),
        std::min<std::int64_t>(std::numeric_limits<std::int32_t>::max(),
                               accumulator + term));
  }

  static std::int32_t rounding_high_mul(std::int32_t left,
                                        std::int32_t right) {
    if (left == std::numeric_limits<std::int32_t>::min() &&
        right == std::numeric_limits<std::int32_t>::min()) {
      return std::numeric_limits<std::int32_t>::max();
    }
    const std::int64_t product = static_cast<std::int64_t>(left) * right;
    const std::int64_t nudge =
        product >= 0 ? (INT64_C(1) << 30) : 1 - (INT64_C(1) << 30);
    return static_cast<std::int32_t>((product + nudge) /
                                     (INT64_C(1) << 31));
  }

  static std::int32_t rounding_divide_by_power_of_two(
      std::int32_t value, std::int32_t exponent) {
    if (exponent < 0 || exponent > 31) {
      fail("fixed-point division exponent is invalid");
    }
    if (exponent == 0) return value;
    const std::uint32_t mask = (UINT32_C(1) << exponent) - 1U;
    const std::uint32_t remainder =
        static_cast<std::uint32_t>(value) & mask;
    const std::uint32_t threshold =
        (mask >> 1U) + (value < 0 ? 1U : 0U);
    return (value >> exponent) + (remainder > threshold ? 1 : 0);
  }

  static std::int32_t multiply_quantized(std::int32_t value,
                                         std::int32_t multiplier,
                                         std::int32_t shift) {
    if (shift < -31 || shift > 30) {
      fail("fixed-point multiplier shift is invalid");
    }
    if (shift > 0) {
      const std::int64_t shifted =
          static_cast<std::int64_t>(value) * (INT64_C(1) << shift);
      if (shifted < std::numeric_limits<std::int32_t>::min() ||
          shifted > std::numeric_limits<std::int32_t>::max()) {
        fail("fixed-point left shift overflows INT32");
      }
      value = static_cast<std::int32_t>(shifted);
      shift = 0;
    }
    return rounding_divide_by_power_of_two(
        rounding_high_mul(value, multiplier), std::max(-shift, 0));
  }

  static QParams multiply_params(double left_scale, double right_scale, double output_scale) {
    QParams params{};
    const auto multiplier = q31(left_scale * right_scale / output_scale);
    params[0] = 0x314c4d51; params[4] = multiplier.first; params[5] = multiplier.second;
    params[6] = -32768; params[7] = 32767;
    return params;
  }

  void execute_host(std::uint32_t kind, std::size_t width,
                    const std::vector<const std::int16_t *> &sources,
                    const std::vector<QParams> &parameters, void *output) {
    auto &program = package_.host_template(kind, width);
    if (sources.size() != program.inputs.size() || parameters.size() != program.segments.size())
      fail("integer Host kernel argument mismatch");
    std::vector<std::uint8_t> constants(program.constant_bytes, 0);
    for (const auto &patch : program.patches) {
      if (patch.offset >= constants.size()) fail("integer Host constant patch is out of bounds");
      constants[patch.offset] = patch.value;
    }
    for (std::size_t i = 0; i < parameters.size(); ++i)
      std::memcpy(constants.data() + program.segments[i].offset, parameters[i].data(), 64);
    std::array<std::int64_t, 2> input_shape{1, static_cast<std::int64_t>(width)};
    std::array<std::int64_t, 2> output_shape{1, static_cast<std::int64_t>(kind == 1 ? 1 : width)};
    std::vector<DLTensor> tensors(sources.size());
    std::vector<DLTensor *> pointers(sources.size());
    for (std::size_t i = 0; i < sources.size(); ++i) {
      const bool rms_gamma = (kind == 5U || kind == 8U) && i == 1U;
      tensors[i] = make_tensor(
          const_cast<std::int16_t *>(sources[i]),
          input_shape.data() + (rms_gamma ? 1 : 0),
          rms_gamma ? 1 : 2,
          16);
      pointers[i] = &tensors[i];
    }
    DLTensor out = make_tensor(output, output_shape.data(), 2, kind == 1 ? 32 : 16);
    DLTensor *out_ptr = &out;
    program.model.weights = constants.data();
    const int status = npu_tvm_runtime_invoke(&program.model, pointers.data(), pointers.size(), &out_ptr, 1);
    program.model.weights = nullptr;
    if (status != 0) fail("integer Host kernel " + std::to_string(kind) + " failed: " + std::to_string(status) +
                         (rtl_platform_ == nullptr ? std::string() : rtl_platform_->failure_detail()));
  }

  void execute_host_i8(std::uint32_t kind, std::size_t width,
                       const std::vector<const std::int8_t *> &sources,
                       const std::vector<QParams> &parameters,
                       std::int8_t *output) {
    auto &program = package_.host_template(kind, width);
    if (sources.size() != program.inputs.size() ||
        parameters.size() != program.segments.size() ||
        program.outputs.front().dtype != NPU_DRV_DTYPE_INT8) {
      fail("INT8 shared integer kernel argument mismatch");
    }
    std::vector<std::uint8_t> constants(program.constant_bytes, 0);
    for (const auto &patch : program.patches) {
      if (patch.offset >= constants.size()) {
        fail("INT8 shared integer kernel patch is out of bounds");
      }
      constants[patch.offset] = patch.value;
    }
    for (std::size_t index = 0; index < parameters.size(); ++index) {
      std::memcpy(
          constants.data() + program.segments[index].offset,
          parameters[index].data(), 64U);
    }
    std::array<std::int64_t, 2> shape{
        1, static_cast<std::int64_t>(width)};
    std::vector<DLTensor> tensors(sources.size());
    std::vector<DLTensor *> pointers(sources.size());
    for (std::size_t index = 0; index < sources.size(); ++index) {
      tensors[index] = make_tensor(
          const_cast<std::int8_t *>(sources[index]), shape.data(), 2, 8);
      pointers[index] = &tensors[index];
    }
    DLTensor result = make_tensor(output, shape.data(), 2, 8);
    DLTensor *result_pointer = &result;
    program.model.weights = constants.data();
    const int status = npu_tvm_runtime_invoke(
        &program.model, pointers.data(), pointers.size(), &result_pointer, 1);
    program.model.weights = nullptr;
    if (status != 0) {
      fail("INT8 shared integer kernel " + std::to_string(kind) +
           " failed: " + std::to_string(status));
    }
  }

  void execute_fp32_mac(std::size_t rows, std::size_t width,
                        const std::vector<std::int32_t> &matrix_output,
                        const float *weight_scales,
                        const std::vector<float> &activation_scales,
                        std::vector<float> &accumulator) {
    auto &program = package_.host_template(9, width, rows);
    if (matrix_output.size() != rows * width ||
        activation_scales.size() > rows || accumulator.size() != rows * width ||
        program.inputs.size() != 4U || program.outputs.size() != 1U) {
      fail("FP32 MAC Host kernel argument mismatch");
    }
    std::vector<std::int32_t> feature_scale(width);
    std::vector<std::int32_t> row_scale(rows * 4U, 0);
    std::vector<std::int32_t> accumulator_words(rows * width);
    std::vector<std::int32_t> output(rows * width);
    std::memcpy(feature_scale.data(), weight_scales,
                width * sizeof(std::int32_t));
    std::memcpy(accumulator_words.data(), accumulator.data(),
                accumulator_words.size() * sizeof(std::int32_t));
    for (std::size_t row = 0; row < activation_scales.size(); ++row) {
      row_scale[row * 4U] = float_word(activation_scales[row]);
    }
    for (std::size_t row = activation_scales.size(); row < rows; ++row) {
      row_scale[row * 4U] = float_word(1.0F);
    }

    std::array<std::int64_t, 2> matrix_shape{
        static_cast<std::int64_t>(rows), static_cast<std::int64_t>(width)};
    std::array<std::int64_t, 2> feature_shape{
        1, static_cast<std::int64_t>(width)};
    std::array<std::int64_t, 2> row_shape{
        static_cast<std::int64_t>(rows), 4};
    std::array<DLTensor, 4> tensors{
        make_tensor(const_cast<std::int32_t *>(matrix_output.data()),
                    matrix_shape.data(), 2, 32),
        make_tensor(feature_scale.data(), feature_shape.data(), 2, 32),
        make_tensor(row_scale.data(), row_shape.data(), 2, 32),
        make_tensor(accumulator_words.data(), matrix_shape.data(), 2, 32)};
    std::array<DLTensor *, 4> pointers{
        &tensors[0], &tensors[1], &tensors[2], &tensors[3]};
    DLTensor result = make_tensor(output.data(), matrix_shape.data(), 2, 32);
    DLTensor *result_pointer = &result;
    // The compiler emits an aligned requant-shift record even for FP32 MAC.
    // It is semantically neutral here, but the runtime ABI still requires a
    // valid constant image when weight_bytes is nonzero.
    std::vector<std::uint8_t> constants(program.constant_bytes, 0);
    for (const Patch patch : program.patches) {
      if (patch.offset >= constants.size()) {
        fail("FP32 MAC constant patch is outside the constant image");
      }
      constants[patch.offset] = patch.value;
    }
    program.model.weights = constants.data();
    const int status = npu_tvm_runtime_invoke(
        &program.model, pointers.data(), pointers.size(), &result_pointer, 1);
    program.model.weights = nullptr;
    if (status != 0) {
      fail("FP32 MAC NPU kernel [" + std::to_string(rows) + "x" +
           std::to_string(width) + "] failed: " + std::to_string(status) +
           (rtl_platform_ == nullptr ? std::string()
                                     : rtl_platform_->failure_detail()));
    }
    std::memcpy(accumulator.data(), output.data(),
                output.size() * sizeof(std::int32_t));
  }

  void quantize_source(const std::vector<float> &source,
                       std::size_t row_start, std::size_t active_rows,
                       std::size_t source_inner, std::size_t group_start,
                       std::size_t group_width, std::size_t template_rows,
                       std::size_t bits,
                       std::vector<std::uint8_t> &quantized,
                       std::vector<float> &scales) const {
    const std::size_t row_bytes =
        bits == 4U ? (group_width + 1U) / 2U : group_width;
    const float limit = bits == 4U ? 7.0F : 127.0F;
    scales.assign(active_rows, 1.0F);
    quantized.assign(template_rows * row_bytes, 0);
    for (std::size_t row = 0; row < active_rows; ++row) {
      float maximum = 0.0F;
      for (std::size_t item = 0; item < group_width; ++item) {
        maximum = std::max(
            maximum,
            std::fabs(source[(row_start + row) * source_inner +
                             group_start + item]));
      }
      scales[row] = maximum == 0.0F ? 1.0F : maximum / limit;
      for (std::size_t item = 0; item < group_width; ++item) {
        const float scaled =
            source[(row_start + row) * source_inner + group_start + item] /
            scales[row];
        const float rounded = std::nearbyint(scaled);
        const std::int8_t value = static_cast<std::int8_t>(
            std::max(-limit, std::min(limit, rounded)));
        if (bits == 4U) {
          quantized[row * row_bytes + item / 2U] |=
              static_cast<std::uint8_t>(value & 0x0F) << (4U * (item & 1U));
        } else {
          quantized[row * row_bytes + item] = static_cast<std::uint8_t>(value);
        }
      }
    }
  }

  static std::size_t direct_group_bytes(std::size_t inner,
                                        std::size_t columns,
                                        std::size_t bits) {
    const std::size_t groups = bits == 4U
        ? (inner + 15U) / 16U : (inner + 3U) / 4U;
    const std::size_t group_bytes = bits == 4U ? 128U : 64U;
    return ((columns + 15U) / 16U) * groups * group_bytes;
  }

  static std::size_t packed_weight_bytes(const TensorView &weight,
                                         std::size_t group_size,
                                         std::size_t bits) {
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    if (weight.kind != kDirectInt4 && weight.kind != kDirectInt8) {
      return ((inner + 15U) / 16U) * ((columns + 7U) / 8U) *
             (bits == 4U ? 64U : 128U);
    }
    if (group_size == 0U) {
      return 0U;
    }
    std::size_t bytes = 0;
    for (std::size_t start = 0; start < inner; start += group_size) {
      bytes += direct_group_bytes(
          std::min(group_size, inner - start), columns, bits);
    }
    return bytes;
  }

  std::int8_t packed_value(const TensorView &weight, std::size_t k,
                           std::size_t n, std::size_t bits) const {
    const std::uint8_t *packed = weight.data;
    const std::size_t columns = weight.shape[0];
    if (weight.kind == kDirectInt4 || weight.kind == kDirectInt8) {
      const std::size_t group_size = package_.config().quant_group_size;
      const std::size_t group_index = k / group_size;
      const std::size_t local_k = k % group_size;
      const std::size_t group_width = std::min(
          group_size, static_cast<std::size_t>(weight.shape[1]) -
                          group_index * group_size);
      const std::size_t group_offset = group_index *
          direct_group_bytes(group_size, columns, bits);
      const std::size_t groups = bits == 4U
          ? (group_width + 15U) / 16U : (group_width + 3U) / 4U;
      const std::size_t group_bytes = bits == 4U ? 128U : 64U;
      const std::size_t tile_bytes = groups * group_bytes;
      std::size_t offset;
      unsigned int shift = 0;
      if (bits == 4U) {
        offset = group_offset + (n / 16U) * tile_bytes +
                 (local_k / 16U) * 128U + (n % 16U) * 8U +
                 (local_k % 16U) / 2U;
        shift = static_cast<unsigned int>(4U * (local_k & 1U));
      } else {
        offset = group_offset + (n / 16U) * tile_bytes +
                 (local_k / 4U) * 64U + (local_k % 4U) * 16U + n % 16U;
      }
      if (bits == 4U) {
        const std::uint8_t nibble = (packed[offset] >> shift) & 0x0FU;
        return static_cast<std::int8_t>(
            nibble & 8U ? nibble | 0xF0U : nibble);
      }
      return static_cast<std::int8_t>(packed[offset]);
    }
    const std::size_t column_tiles = (columns + 7U) / 8U;
    const std::size_t scalar =
        (((k / 16U) * column_tiles + n / 8U) * 16U + k % 16U) * 8U + n % 8U;
    if (bits == 4U) {
      const std::uint8_t nibble =
          (packed[scalar / 2U] >> (4U * (scalar & 1U))) & 0x0FU;
      return static_cast<std::int8_t>(nibble & 8U ? nibble | 0xF0U : nibble);
    }
    return static_cast<std::int8_t>(packed[scalar]);
  }

  std::int8_t activation_value(const std::vector<std::uint8_t> &packed,
                               std::size_t row, std::size_t inner,
                               std::size_t item, std::size_t bits) const {
    if (bits == 4U) {
      const std::size_t row_bytes = (inner + 1U) / 2U;
      const std::uint8_t nibble =
          (packed[row * row_bytes + item / 2U] >> (4U * (item & 1U))) & 0x0FU;
      return static_cast<std::int8_t>(nibble & 8U ? nibble | 0xF0U : nibble);
    }
    return static_cast<std::int8_t>(packed[row * inner + item]);
  }

  struct CpuWeight {
    std::vector<std::int8_t> values;
  };

  const CpuWeight &cpu_weight(const std::string &name,
                              const TensorView &weight,
                              std::size_t bits) {
    const auto cached = cpu_weights_.find(name);
    if (cached != cpu_weights_.end()) {
      return cached->second;
    }
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    CpuWeight unpacked;
    unpacked.values.resize(columns * inner);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t column_signed = 0;
         column_signed < static_cast<std::int64_t>(columns);
         ++column_signed) {
      const std::size_t column = static_cast<std::size_t>(column_signed);
      for (std::size_t item = 0; item < inner; ++item) {
        unpacked.values[column * inner + item] =
            packed_value(weight, item, column, bits);
      }
    }
    auto inserted = cpu_weights_.emplace(name, std::move(unpacked));
    return inserted.first->second;
  }

  void execute_cpu(const std::string &weight_name,
                   const TensorView &weight,
                   const TensorView &scale,
                   const std::vector<std::uint8_t> &input,
                   const std::vector<float> &activation_scales,
                   std::size_t active_rows, std::vector<float> &result,
                   std::size_t result_row, std::size_t group_start,
                   std::size_t group_width, std::size_t group_index,
                   std::size_t bits) {
    const std::size_t columns = weight.shape[0];
    const std::size_t inner = weight.shape[1];
    const float *weight_scales = reinterpret_cast<const float *>(scale.data);
    const CpuWeight &unpacked = cpu_weight(weight_name, weight, bits);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t output_signed = 0;
         output_signed < static_cast<std::int64_t>(active_rows * columns);
         ++output_signed) {
      const std::size_t output = static_cast<std::size_t>(output_signed);
      const std::size_t row = output / columns;
      const std::size_t column = output % columns;
      const std::int8_t *weights = unpacked.values.data() +
          column * inner + group_start;
      std::int32_t accumulator = 0;
#ifdef _OPENMP
#pragma omp simd reduction(+ : accumulator)
#endif
      for (std::size_t item = 0; item < group_width; ++item) {
        accumulator +=
            static_cast<std::int32_t>(
                activation_value(input, row, group_width, item, bits)) *
            weights[item];
      }
      result[(result_row + row) * columns + column] +=
          static_cast<float>(accumulator) * activation_scales[row] *
          weight_scales[group_index * columns + column];
    }
  }

  void execute_npu(const std::string &weight_name, TemplateView &program,
                   const TensorView &weight,
                   const TensorView &scale,
                   const std::vector<std::uint8_t> &input,
                   const std::vector<float> &activation_scales,
                   std::size_t active_rows, std::vector<float> &result,
                   std::size_t result_row, std::size_t column_start,
                   std::size_t group_start, std::size_t group_index,
                   std::size_t bits) {
    std::vector<std::uint8_t> constants(program.constant_bytes, 0);
    const Segment segment = program.segments.front();
    if (segment.offset > constants.size() ||
        segment.bytes > constants.size() - segment.offset ||
        column_start > weight.shape[0] ||
        program.columns > weight.shape[0] - column_start) {
      fail("packed weight size does not match the NPU template");
    }
    const bool direct = !program.direct_panels.empty();
    const bool int4 = bits == 4U;
    const bool direct_weight =
        weight.kind == kDirectInt4 || weight.kind == kDirectInt8;
    const std::size_t expected_bytes = direct
        ? (int4
               ? ((program.inner + 15ULL) / 16ULL) *
                     ((program.columns + 15ULL) / 16ULL) * 128ULL
               : ((program.inner + 3ULL) / 4ULL) *
                     ((program.columns + 15ULL) / 16ULL) * 64ULL)
        : ((program.inner + 15ULL) / 16ULL) *
              ((program.columns + 7ULL) / 8ULL) * (int4 ? 64ULL : 128ULL);
    if (segment.bytes != expected_bytes) {
      fail("NPU weight segment does not match its execution layout");
    }
    const std::size_t configured_group = package_.config().quant_group_size;
    const std::size_t direct_groups = int4
        ? (program.inner + 15ULL) / 16ULL
        : (program.inner + 3ULL) / 4ULL;
    const std::size_t direct_tile_bytes =
        direct_groups * (int4 ? 128ULL : 64ULL);
    const bool direct_contiguous =
        direct && direct_weight && configured_group != 0U &&
        group_start % configured_group == 0U &&
        program.inner == std::min<std::size_t>(
            configured_group, weight.shape[1] - group_start) &&
        column_start % 16U == 0U && program.columns % 16U == 0U &&
        segment.bytes == (program.columns / 16U) * direct_tile_bytes;
    if (direct_contiguous) {
      const std::size_t source_offset =
          (group_start / configured_group) *
              direct_group_bytes(configured_group, weight.shape[0], bits) +
          (column_start / 16U) * direct_tile_bytes;
      if (source_offset > weight.bytes ||
          segment.bytes > weight.bytes - source_offset) {
        fail("Direct grouped weight range is outside the tensor");
      }
      std::memcpy(
          constants.data() + segment.offset,
          weight.data + source_offset,
          segment.bytes);
    } else if (!direct && column_start == 0 &&
        program.columns == weight.shape[0] &&
        segment.bytes == weight.bytes) {
      std::memcpy(constants.data() + segment.offset, weight.data, segment.bytes);
    } else {
      for (std::size_t k = 0; k < program.inner; ++k) {
        for (std::size_t n = 0; n < program.columns; ++n) {
          std::size_t scalar = 0;
          std::size_t offset = 0;
          unsigned int shift = 0;
          if (direct && int4) {
            const std::size_t groups = (program.inner + 15ULL) / 16ULL;
            offset = (n / 16ULL) * groups * 128ULL +
                     (k / 16ULL) * 128ULL + (n % 16ULL) * 8ULL +
                     (k % 16ULL) / 2ULL;
            shift = static_cast<unsigned int>(4ULL * (k & 1ULL));
          } else if (direct) {
            offset = ((n / 16ULL) * ((program.inner + 3ULL) / 4ULL) +
                      k / 4ULL) * 64ULL + (k % 4ULL) * 16ULL + n % 16ULL;
          } else {
            scalar = (((k / 16ULL) * ((program.columns + 7ULL) / 8ULL) +
                       n / 8ULL) * 16ULL + k % 16ULL) * 8ULL + n % 8ULL;
            offset = int4 ? scalar / 2ULL : scalar;
            shift = int4 ? static_cast<unsigned int>(4ULL * (scalar & 1ULL)) : 0U;
          }
          const std::uint8_t value = static_cast<std::uint8_t>(
              packed_value(weight, group_start + k, column_start + n, bits));
          if (int4) {
            constants[segment.offset + offset] |=
                static_cast<std::uint8_t>((value & 0x0FU) << shift);
          } else {
            constants[segment.offset + offset] = value;
          }
        }
      }
    }
    for (const Patch patch : program.patches) {
      if (patch.offset >= constants.size()) {
        fail("NPU constant patch is outside the constant image");
      }
      constants[patch.offset] = patch.value;
    }
    const auto &input_binding = program.inputs.front();
    const auto &output_binding = program.outputs.front();
    std::array<std::int64_t, 2> input_shape = {
        input_binding.shape[0], input_binding.shape[1]};
    std::array<std::int64_t, 2> output_shape = {
        output_binding.shape[0], output_binding.shape[1]};
    std::vector<std::int32_t> output(
        static_cast<std::size_t>(output_binding.shape[0]) *
        output_binding.shape[1]);
    DLTensor input_tensor =
        make_tensor(const_cast<std::uint8_t *>(input.data()),
                    input_shape.data(), 2,
                    static_cast<std::uint8_t>(bits));
    DLTensor output_tensor =
        make_tensor(output.data(), output_shape.data(), 2, 32);
    DLTensor *input_pointer = &input_tensor;
    DLTensor *output_pointer = &output_tensor;
    program.model.weights = constants.data();
    const int status = npu_tvm_runtime_invoke(
        &program.model, &input_pointer, 1, &output_pointer, 1);
    if (status != 0) {
      fail("NPU runtime invocation failed with status " +
           std::to_string(status) + " while executing " + weight_name +
           " [" + std::to_string(program.rows) + "x" +
           std::to_string(program.inner) + "x" +
           std::to_string(program.columns) + "]" +
           (rtl_platform_ == nullptr ? std::string()
                                     : rtl_platform_->failure_detail()));
    }
    const std::size_t columns = weight.shape[0];
    const float *weight_scales = reinterpret_cast<const float *>(scale.data) +
        group_index * columns + column_start;
    std::vector<float> accumulator(program.rows * program.columns, 0.0F);
    for (std::size_t row = 0; row < active_rows; ++row) {
      std::memcpy(
          accumulator.data() + row * program.columns,
          result.data() + (result_row + row) * columns + column_start,
          program.columns * sizeof(float));
    }
    const std::size_t fp32_rows = program.rows == 1U ? 1U : 16U;
    for (std::size_t fp32_row_start = 0; fp32_row_start < program.rows;
         fp32_row_start += fp32_rows) {
      const std::size_t chunk_rows =
          std::min(fp32_rows, program.rows - fp32_row_start);
      std::vector<std::int32_t> output_chunk(chunk_rows * program.columns);
      std::vector<float> accumulator_chunk(chunk_rows * program.columns);
      std::vector<float> scale_chunk;
      std::memcpy(output_chunk.data(),
                  output.data() + fp32_row_start * program.columns,
                  output_chunk.size() * sizeof(std::int32_t));
      std::memcpy(accumulator_chunk.data(),
                  accumulator.data() + fp32_row_start * program.columns,
                  accumulator_chunk.size() * sizeof(float));
      if (fp32_row_start < activation_scales.size()) {
        const std::size_t active_chunk_rows = std::min(
            chunk_rows, activation_scales.size() - fp32_row_start);
        scale_chunk.assign(
            activation_scales.begin() + fp32_row_start,
            activation_scales.begin() + fp32_row_start + active_chunk_rows);
      }
      execute_fp32_mac(chunk_rows, program.columns, output_chunk,
                       weight_scales, scale_chunk, accumulator_chunk);
      std::memcpy(accumulator.data() + fp32_row_start * program.columns,
                  accumulator_chunk.data(),
                  accumulator_chunk.size() * sizeof(float));
    }
    for (std::size_t row = 0; row < active_rows; ++row) {
      std::memcpy(
          result.data() + (result_row + row) * columns + column_start,
          accumulator.data() + row * program.columns,
          program.columns * sizeof(float));
    }
  }

  static DLTensor make_tensor(void *data, std::int64_t *shape,
                              std::int32_t rank, std::uint8_t bits) {
    DLTensor tensor{};
    tensor.data = data;
    tensor.device.device_type = kDLCPU;
    tensor.device.device_id = 0;
    tensor.ndim = rank;
    tensor.dtype.code = kDLInt;
    tensor.dtype.bits = bits;
    tensor.dtype.lanes = 1;
    tensor.shape = shape;
    return tensor;
  }

  Package &package_;
  std::unordered_map<std::string, CpuWeight> cpu_weights_;
  bool a8_residual_active_ = false;
  std::unordered_map<std::string, std::vector<float>> cpu_biases_;
  std::unordered_map<std::string, Mqr4Artifact> mqr4_artifacts_;
  std::unique_ptr<RtlSimPlatform> rtl_platform_;
  std::unique_ptr<HardwareFloatOps> hardware_float_ops_;
  bool use_npu_ = false;
  bool use_shared_integer_kernels_ = false;
  bool owns_platform_ = false;
  bool mqr4_cmodel_ = false;
  std::uint64_t mqr4_estimated_cycles_ = 0U;
  std::uint64_t mqr4_unique_weight_bytes_ = 0U;
  std::uint64_t mqr4_unique_profile_bytes_ = 0U;
  Mqr4CycleBreakdown mqr4_cycle_breakdown_{};
};

void rms_norm_in_place(std::vector<float> &values, std::size_t rows,
                       std::size_t width, const std::vector<float> &weight,
                       float epsilon) {
  if (values.size() != rows * width || weight.size() != width) {
    fail("RMSNorm dimensions are inconsistent");
  }
  for (std::size_t row = 0; row < rows; ++row) {
    double sum = 0.0;
    for (std::size_t item = 0; item < width; ++item) {
      const float value = values[row * width + item];
      sum += static_cast<double>(value) * value;
    }
    const float inverse =
        1.0F / std::sqrt(static_cast<float>(sum / width) + epsilon);
    for (std::size_t item = 0; item < width; ++item) {
      values[row * width + item] *= inverse * weight[item];
    }
  }
}

void add_in_place(std::vector<float> &destination,
                  const std::vector<float> &source) {
  if (destination.size() != source.size()) {
    fail("residual tensor dimensions are inconsistent");
  }
  for (std::size_t index = 0; index < destination.size(); ++index) {
    destination[index] += source[index];
  }
}

// Causality uses absolute cache positions. Masked values never enter MAX or
// SUM, including masked NaNs. All segments share one maximum and denominator.
void causal_softmax_in_place(std::vector<float> &scores, std::int64_t query_position,
                             std::size_t valid_length) {
  if (query_position < -1 || valid_length > scores.size()) fail("invalid causal Softmax bounds");
  const std::size_t visible = query_position < 0 ? 0 :
      std::min<std::uint64_t>(valid_length, static_cast<std::uint64_t>(query_position) + 1);
  std::fill(scores.begin() + visible, scores.end(), 0.0F);
  if (visible == 0) return;
  float maximum = kNegativeInfinity;
  for (std::size_t start = 0; start < visible; start += 256) {
    float partial_max = kNegativeInfinity;
    for (std::size_t i = start; i < std::min(visible, start + 256); ++i) {
      if (!std::isfinite(scores[i])) fail("non-finite unmasked Softmax input");
      partial_max = std::max(partial_max, scores[i]);
    }
    maximum = std::max(maximum, partial_max);
  }
  double total = 0;
  for (std::size_t start = 0; start < visible; start += 256) {
    double partial_sum = 0;
    for (std::size_t i = start; i < std::min(visible, start + 256); ++i) {
      scores[i] = std::exp(scores[i] - maximum);
      partial_sum += scores[i];
    }
    total += partial_sum;
  }
  for (std::size_t i = 0; i < visible; ++i) scores[i] = static_cast<float>(scores[i] / total);
}

struct LayerCache {
  std::vector<float> key;
  std::vector<float> value;
  std::size_t tokens = 0;
};

class ModelSession {
public:
  ModelSession(Package &package, LinearEngine &linear)
      : package_(package), linear_(linear),
        caches_(package.config().layer_count) {}

  std::vector<float> forward(const std::vector<std::uint32_t> &token_ids,
                             bool produce_logits = true) {
    if (token_ids.empty()) {
      fail("generation requires at least one token");
    }
    const Config &config = package_.config();
    const std::size_t rows = token_ids.size();
    std::vector<float> values = embedding(token_ids);
    const bool fp32_block_ops = linear_.quantized_cpu_reference() &&
        package_.quant_global_flag(kQuantFlagFp32BlockOps);
    if (linear_.quantized_cpu_reference() && !fp32_block_ops) {
      linear_.quantize_static(values, package_.quant_global(0U), 8);
      linear_.requantize_static(
          values, package_.quant_global(0U), package_.quant_layer(0U, 0U),
          8, 16);
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_EMBEDDING_DUMP", values, rows,
          config.hidden_size, 0U, package_.quant_layer(0U, 0U), 16);
    }
    const char *profile_setting = std::getenv("QWEN3_PROFILE_LAYERS");
    const bool profile_layers = profile_setting != nullptr &&
        profile_setting[0] != '\0' && profile_setting[0] != '0';
    // A real CModel token can take minutes.  This compact progress protocol
    // is independent of the detailed profile switch so a redirected run can
    // be observed without parsing partial response text.
    const char *progress_setting = std::getenv("QWEN_NPU_LAYER_PROGRESS");
    const bool report_progress = progress_setting != nullptr &&
        progress_setting[0] != '\0' && progress_setting[0] != '0';
    for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
      const auto layer_start = std::chrono::steady_clock::now();
      const std::uint64_t layer_cycle_start = linear_.rtl_cycles();
      const std::string prefix = "model.layers." + std::to_string(layer);
      if (report_progress) {
        std::cerr << "QWEN_NPU_LAYER_PROGRESS backend="
                  << linear_.profile_backend_name() << " layer=" << layer
                  << " state=start rows=" << rows << '\n' << std::flush;
      }
      std::vector<float> normalized = values;
      if (linear_.quantized_cpu_reference() && !fp32_block_ops) {
        const bool group_dynamic = package_.quant_layer_flag(
            layer, kQuantFlagGroupDynamicLinearA8);
        const float norm_int16_scale =
            package_.quant_layer(layer, 1U) * package_.quant_global(4U);
        linear_.rms_norm_static(
            normalized, rows, config.hidden_size,
            norm_weight(prefix + ".input_layernorm.weight"),
            package_.quant_layer(layer, 0U),
            norm_int16_scale,
            config.epsilon);
        if (!group_dynamic) {
          linear_.requantize_static(
              normalized, norm_int16_scale,
              package_.quant_layer(layer, 1U), 16, 8);
        }
        dump_quantized_checkpoint(
            "QWEN_NPU_QUANT_INPUT_NORM_DUMP", normalized, rows,
            config.hidden_size, layer,
            group_dynamic ? norm_int16_scale
                          : package_.quant_layer(layer, 1U),
            group_dynamic ? 16 : 8);
      } else if (fp32_block_ops) {
        if (linear_.hardware_float_reference())
          linear_.hardware_float_ops().rms_norm(normalized, rows,
              config.hidden_size, norm_weight(prefix + ".input_layernorm.weight"),
              config.epsilon);
        else rms_norm_in_place(
            normalized, rows, config.hidden_size,
            norm_weight(prefix + ".input_layernorm.weight"), config.epsilon);
      } else {
        linear_.rms_norm(normalized, rows, config.hidden_size,
                          norm_weight(prefix + ".input_layernorm.weight"),
                          config.epsilon);
      }
      dump_cpu_diagnostic_checkpoint(
          "input_norm", normalized, rows, config.hidden_size, layer);
      const auto input_norm_stop = std::chrono::steady_clock::now();
      const std::uint64_t input_norm_cycles = linear_.rtl_cycles();
      std::vector<float> attention_result = attention(normalized, rows, layer);
      dump_cpu_diagnostic_checkpoint(
          "attention_output", attention_result, rows, config.hidden_size,
          layer);
      const auto attention_stop = std::chrono::steady_clock::now();
      const std::uint64_t attention_cycles = linear_.rtl_cycles();
      if (linear_.quantized_cpu_reference() && !fp32_block_ops) {
        linear_.requantize_static(
            attention_result, package_.quant_layer(layer, 10U),
            package_.quant_layer(layer, 21U), 16, 16);
        linear_.residual_static(
            values, attention_result, config.hidden_size,
            package_.quant_layer(layer, 0U),
            package_.quant_layer(layer, 21U),
            package_.quant_layer(layer, 11U));
        dump_quantized_checkpoint(
            "QWEN_NPU_QUANT_ATTENTION_RESIDUAL_DUMP", values, rows,
            config.hidden_size, layer, package_.quant_layer(layer, 11U), 16);
      } else if (fp32_block_ops) {
        if (linear_.hardware_float_reference())
          linear_.hardware_float_ops().residual(values, attention_result);
        else add_in_place(values, attention_result);
      } else {
        linear_.residual(values, attention_result, config.hidden_size);
      }
      dump_cpu_diagnostic_checkpoint(
          "attention_residual", values, rows, config.hidden_size, layer);
      const auto attention_residual_stop = std::chrono::steady_clock::now();
      const std::uint64_t attention_residual_cycles = linear_.rtl_cycles();
      normalized = values;
      if (linear_.quantized_cpu_reference() && !fp32_block_ops) {
        const bool group_dynamic = package_.quant_layer_flag(
            layer, kQuantFlagGroupDynamicLinearA8);
        const float norm_int16_scale =
            package_.quant_layer(layer, 12U) * package_.quant_global(4U);
        linear_.rms_norm_static(
            normalized, rows, config.hidden_size,
            norm_weight(prefix + ".post_attention_layernorm.weight"),
            package_.quant_layer(layer, 11U),
            norm_int16_scale,
            config.epsilon);
        if (!group_dynamic) {
          linear_.requantize_static(
              normalized, norm_int16_scale,
              package_.quant_layer(layer, 12U), 16, 8);
        }
        dump_quantized_checkpoint(
            "QWEN_NPU_QUANT_POST_NORM_DUMP", normalized, rows,
            config.hidden_size, layer,
            group_dynamic ? norm_int16_scale
                          : package_.quant_layer(layer, 12U),
            group_dynamic ? 16 : 8);
      } else if (fp32_block_ops) {
        if (linear_.hardware_float_reference())
          linear_.hardware_float_ops().rms_norm(normalized, rows,
              config.hidden_size, norm_weight(prefix + ".post_attention_layernorm.weight"),
              config.epsilon);
        else rms_norm_in_place(
            normalized, rows, config.hidden_size,
            norm_weight(prefix + ".post_attention_layernorm.weight"),
            config.epsilon);
      } else {
        linear_.rms_norm(normalized, rows, config.hidden_size,
                          norm_weight(prefix + ".post_attention_layernorm.weight"),
                          config.epsilon);
      }
      dump_cpu_diagnostic_checkpoint(
          "post_attention_norm", normalized, rows, config.hidden_size,
          layer);
      const auto post_norm_stop = std::chrono::steady_clock::now();
      const std::uint64_t post_norm_cycles = linear_.rtl_cycles();
      std::vector<float> feed_forward_result =
          feed_forward(normalized, rows, layer);
      dump_cpu_diagnostic_checkpoint(
          "mlp_output", feed_forward_result, rows, config.hidden_size,
          layer);
      const auto feed_forward_stop = std::chrono::steady_clock::now();
      const std::uint64_t feed_forward_cycles = linear_.rtl_cycles();
      if (linear_.quantized_cpu_reference() && !fp32_block_ops) {
        linear_.requantize_static(
            feed_forward_result, package_.quant_layer(layer, 19U),
            package_.quant_layer(layer, 22U), 16, 16);
        linear_.residual_static(
            values, feed_forward_result, config.hidden_size,
            package_.quant_layer(layer, 11U),
            package_.quant_layer(layer, 22U),
            package_.quant_layer(layer, 20U));
        dump_quantized_checkpoint(
            "QWEN_NPU_QUANT_LAYER_DUMP", values, rows, config.hidden_size,
            layer, package_.quant_layer(layer, 20U), 16);
      } else if (fp32_block_ops) {
        if (linear_.hardware_float_reference())
          linear_.hardware_float_ops().residual(values, feed_forward_result);
        else add_in_place(values, feed_forward_result);
      } else {
        linear_.residual(values, feed_forward_result, config.hidden_size);
      }
      dump_cpu_diagnostic_checkpoint(
          "layer_output", values, rows, config.hidden_size, layer);
      const auto layer_stop = std::chrono::steady_clock::now();
      const std::uint64_t layer_cycles = linear_.rtl_cycles();
      if (report_progress) {
        const auto layer_milliseconds =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                layer_stop - layer_start)
                .count();
        std::cerr << "QWEN_NPU_LAYER_PROGRESS backend="
                  << linear_.profile_backend_name() << " layer=" << layer
                  << " state=done rows=" << rows
                  << " host_ms=" << layer_milliseconds
                  << " rtl_cycles=" << layer_cycles - layer_cycle_start
                  << '\n' << std::flush;
      }
      if (profile_layers) {
        const auto microseconds = [](auto start, auto stop) {
          return std::chrono::duration_cast<std::chrono::microseconds>(
              stop - start).count();
        };
        std::cerr
            << "QWEN3_LAYER_PROFILE backend="
            << linear_.profile_backend_name()
            << " layer=" << layer << " rows=" << rows
            << " total_us=" << microseconds(layer_start, layer_stop)
            << " input_norm_us="
            << microseconds(layer_start, input_norm_stop)
            << " attention_us="
            << microseconds(input_norm_stop, attention_stop)
            << " residual1_us="
            << microseconds(attention_stop, attention_residual_stop)
            << " post_norm_us="
            << microseconds(attention_residual_stop, post_norm_stop)
            << " mlp_us="
            << microseconds(post_norm_stop, feed_forward_stop)
            << " residual2_us="
            << microseconds(feed_forward_stop, layer_stop)
            << " rtl_cycles=" << layer_cycles - layer_cycle_start
            << " input_norm_rtl="
            << input_norm_cycles - layer_cycle_start
            << " attention_rtl=" << attention_cycles - input_norm_cycles
            << " residual1_rtl="
            << attention_residual_cycles - attention_cycles
            << " post_norm_rtl="
            << post_norm_cycles - attention_residual_cycles
            << " mlp_rtl=" << feed_forward_cycles - post_norm_cycles
            << " residual2_rtl=" << layer_cycles - feed_forward_cycles
            << '\n';
      }
    }
    if (linear_.quantized_cpu_reference() && !fp32_block_ops) {
      const bool group_dynamic = package_.quant_global_flag(
          kQuantFlagGroupDynamicLinearA8);
      const float norm_int16_scale =
          package_.quant_global(2U) * package_.quant_global(4U);
      linear_.rms_norm_static(
          values, rows, config.hidden_size, norm_weight("model.norm.weight"),
          package_.quant_global(1U),
          norm_int16_scale,
          config.epsilon);
      if (!group_dynamic) {
        linear_.requantize_static(
            values, norm_int16_scale,
            package_.quant_global(2U), 16, 8);
      }
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_FINAL_NORM_DUMP", values, rows,
          config.hidden_size, 0U,
          group_dynamic ? norm_int16_scale : package_.quant_global(2U),
          group_dynamic ? 16 : 8);
    } else if (fp32_block_ops) {
      if (linear_.hardware_float_reference())
        linear_.hardware_float_ops().rms_norm(values, rows,
            config.hidden_size, norm_weight("model.norm.weight"), config.epsilon);
      else rms_norm_in_place(
          values, rows, config.hidden_size, norm_weight("model.norm.weight"),
          config.epsilon);
    } else {
      linear_.rms_norm(values, rows, config.hidden_size,
                        norm_weight("model.norm.weight"), config.epsilon);
    }
    dump_cpu_diagnostic_checkpoint(
        "final_norm", values, rows, config.hidden_size, config.layer_count);
    position_ += rows;
    return produce_logits ? logits(values, rows) : std::vector<float>{};
  }

  std::size_t position() const { return position_; }

private:
  void dump_cpu_diagnostic_checkpoint(
      const char *stage, const std::vector<float> &values,
      std::size_t rows, std::size_t width, std::size_t layer) const {
    const char *directory = std::getenv("QWEN_CPU_DIAGNOSTIC_DIR");
    const char *hash_setting = std::getenv("QWEN_CPU_DIAGNOSTIC_HASH");
    const bool emit_hash = hash_setting != nullptr &&
        hash_setting[0] != '\0' && hash_setting[0] != '0';
    if ((directory == nullptr || directory[0] == '\0') && !emit_hash) return;
    if (rows == 0U || width == 0U || values.size() != rows * width) {
      fail("cannot dump an invalid CPU diagnostic checkpoint");
    }
    const float *source = values.data() + (rows - 1U) * width;
    const std::size_t bytes = width * sizeof(float);
    if (emit_hash) {
      const auto *payload = reinterpret_cast<const std::uint8_t *>(source);
      std::uint64_t hash = UINT64_C(14695981039346656037);
      for (std::size_t index = 0U; index < bytes; ++index) {
        hash ^= payload[index];
        hash *= UINT64_C(1099511628211);
      }
      std::cerr << "QWEN_CPU_DIAGNOSTIC_HASH stage=" << stage
                << " position=" << position_
                << " rows=" << rows
                << " width=" << width
                << " layer=" << layer
                << " fnv1a64=" << std::hex << std::setw(16)
                << std::setfill('0') << hash << std::dec
                << std::setfill(' ') << '\n' << std::flush;
    }
    if (directory == nullptr || directory[0] == '\0') return;
    std::ostringstream name;
    name << directory << '/' << stage << "_position" << position_
         << "_rows" << rows << "_layer" << layer << ".f32";
    const int descriptor = ::open(
        name.str().c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (descriptor < 0) {
      fail("cannot open CPU diagnostic checkpoint: " +
           std::string(std::strerror(errno)));
    }
    const std::uint8_t *payload =
        reinterpret_cast<const std::uint8_t *>(source);
    std::size_t written = 0U;
    while (written < bytes) {
      const ssize_t count =
          ::write(descriptor, payload + written, bytes - written);
      if (count <= 0) {
        const int saved_errno = errno;
        ::close(descriptor);
        fail("cannot write CPU diagnostic checkpoint: " +
             std::string(std::strerror(saved_errno)));
      }
      written += static_cast<std::size_t>(count);
    }
    if (::close(descriptor) != 0) {
      fail("cannot close CPU diagnostic checkpoint");
    }
  }

  static void dump_quantized_checkpoint(
      const char *environment_name, const std::vector<float> &values,
      std::size_t rows, std::size_t width, std::size_t layer, float scale,
      int bits) {
    const char *path = std::getenv(environment_name);
    if (path == nullptr || path[0] == '\0') return;
    if (rows == 0U || values.size() != rows * width || width == 0U ||
        !std::isfinite(scale) || scale <= 0.0F ||
        (bits != 8 && bits != 16)) {
      fail("cannot dump an invalid quantized layer checkpoint");
    }
    const int flags = O_WRONLY | O_CREAT | (layer == 0U ? O_TRUNC : 0);
    const int descriptor = ::open(path, flags, 0644);
    if (descriptor < 0) {
      fail("cannot open quantized layer checkpoint dump: " +
           std::string(std::strerror(errno)));
    }
    if (layer == 0U && ::ftruncate(descriptor, 0) != 0) {
      const int saved_errno = errno;
      ::close(descriptor);
      fail("cannot size quantized layer checkpoint dump: " +
           std::string(std::strerror(saved_errno)));
    }
    const std::size_t element_bytes = bits == 8 ? 1U : 2U;
    std::vector<std::uint8_t> payload(width * element_bytes);
    const std::size_t row_offset = (rows - 1U) * width;
    const double lower = bits == 8 ? -128.0 : -32768.0;
    const double upper = bits == 8 ? 127.0 : 32767.0;
    for (std::size_t index = 0; index < width; ++index) {
      const double rounded = std::nearbyint(
          static_cast<double>(values[row_offset + index]) / scale);
      const auto code = static_cast<std::int32_t>(std::max(
          lower, std::min(upper, rounded)));
      payload[index * element_bytes] =
          static_cast<std::uint8_t>(code & 0xff);
      if (bits == 16) {
        payload[index * element_bytes + 1U] =
            static_cast<std::uint8_t>((code >> 8U) & 0xff);
      }
    }
    std::size_t written = 0U;
    const off_t file_offset = static_cast<off_t>(layer * payload.size());
    while (written < payload.size()) {
      const ssize_t count = ::pwrite(
          descriptor, payload.data() + written, payload.size() - written,
          file_offset + static_cast<off_t>(written));
      if (count <= 0) {
        const int saved_errno = errno;
        ::close(descriptor);
        fail("cannot write quantized layer checkpoint dump: " +
             std::string(std::strerror(saved_errno)));
      }
      written += static_cast<std::size_t>(count);
    }
    if (::close(descriptor) != 0) {
      fail("cannot close quantized layer checkpoint dump");
    }
  }

  const std::vector<float> &weight(const std::string &name) {
    const auto iterator = float_weights_.find(name);
    if (iterator != float_weights_.end()) {
      return iterator->second;
    }
    auto inserted = float_weights_.emplace(
        name, float_tensor(package_.tensor(name)));
    return inserted.first->second;
  }

  const std::vector<float> &norm_weight(const std::string &name) {
    if (!linear_.quantized_cpu_reference()) return weight(name);
    const auto iterator = quantized_norm_weights_.find(name);
    if (iterator != quantized_norm_weights_.end()) return iterator->second;
    std::vector<float> values = float_tensor(package_.tensor(name));
    float maximum = 0.0F;
    for (const float value : values) maximum = std::max(maximum, std::fabs(value));
    const float scale = std::max(
        maximum / 32767.0F, std::ldexp(1.0F, -24));
    linear_.quantize_static(values, scale, 16);
    auto inserted = quantized_norm_weights_.emplace(name, std::move(values));
    return inserted.first->second;
  }

  std::vector<float> embedding(const std::vector<std::uint32_t> &tokens) const {
    const TensorView &table =
        package_.tensor("model.embed_tokens.weight");
    const bool compiled_int8 =
        linear_.quantized_cpu_reference() && table.kind == kInt8;
    if ((!compiled_int8 && table.kind != kBfloat16 && table.kind != kFloat16) ||
        table.rank != 2U || table.shape[0] != package_.config().vocab_size ||
        table.shape[1] != package_.config().hidden_size ||
        table.bytes != static_cast<std::size_t>(table.shape[0]) *
                           table.shape[1] * (compiled_int8 ? 1U : 2U)) {
      fail("embedding tensor has the wrong type or shape");
    }
    const std::size_t width = package_.config().hidden_size;
    const float compiled_scale =
        compiled_int8 ? package_.quant_global(0U) : 1.0F;
    std::vector<float> result(tokens.size() * width);
    for (std::size_t row = 0; row < tokens.size(); ++row) {
      if (tokens[row] >= package_.config().vocab_size) {
        fail("prompt token is outside the model vocabulary");
      }
      const std::uint8_t *source =
          table.data + (static_cast<std::size_t>(tokens[row]) * width) *
                           (compiled_int8 ? 1U : 2U);
      for (std::size_t item = 0; item < width; ++item) {
        result[row * width + item] = compiled_int8
            ? static_cast<float>(static_cast<std::int8_t>(source[item])) *
                  compiled_scale
            : table.kind == kBfloat16
                ? bfloat16_to_float(source + item * 2U)
                : float16_to_float(source + item * 2U);
      }
    }
    return result;
  }

  void head_norm_and_rope(std::vector<float> &values, std::size_t rows,
                          std::size_t heads,
                          const std::vector<float> &norm,
                          bool force_fp32) const {
    const Config &config = package_.config();
    const std::size_t dimension = config.head_dim;
    if (norm.size() != dimension) {
      fail("attention head norm has the wrong width");
    }
    if (!force_fp32 && linear_.rms_norm_rope(
            values, rows, heads, dimension, norm, config.epsilon,
            position_)) {
      return;
    }
    if (force_fp32 && linear_.hardware_float_reference()) {
      linear_.hardware_float_ops().rms_norm(
          values, rows * heads, dimension, norm, config.epsilon);
    } else if (force_fp32) {
      rms_norm_in_place(
          values, rows * heads, dimension, norm, config.epsilon);
    } else {
      linear_.rms_norm(values, rows * heads, dimension, norm, config.epsilon);
    }
    apply_rope(values, rows, heads, force_fp32);
  }

  void apply_rope(std::vector<float> &values, std::size_t rows,
                  std::size_t heads, bool force_fp32 = false) const {
    const Config &config = package_.config();
    const std::size_t dimension = config.head_dim;
    if (!force_fp32 &&
        linear_.rope(values, rows, heads, dimension, position_)) {
      return;
    }
    if (force_fp32 && linear_.hardware_float_reference()) {
      const auto &table = package_.tensor("rope.coefficients.fp32", kFloat32);
      if (table.rank != 2U || table.shape[1] != dimension ||
          position_ + rows > table.shape[0]) fail("static FP32 RoPE table capacity exceeded");
      for (std::size_t row = 0; row < rows; ++row) {
        const auto *coefficients = reinterpret_cast<const float *>(table.data) +
            (position_ + row) * dimension;
        for (std::size_t head = 0; head < heads; ++head) {
          float *vector = values.data() + (row * heads + head) * dimension;
          linear_.hardware_float_ops().rope_pair(vector, vector + dimension / 2U,
              coefficients, coefficients + dimension / 2U, dimension / 2U);
        }
      }
      return;
    }
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t head = 0; head < heads; ++head) {
        float *vector = values.data() + (row * heads + head) * dimension;
        for (std::size_t item = 0; item < dimension / 2U; ++item) {
          const double exponent = static_cast<double>(2U * item) / dimension;
          const double frequency = static_cast<double>(position_ + row) /
                                   std::pow(config.rope_theta, exponent);
          const float cosine = static_cast<float>(std::cos(frequency));
          const float sine = static_cast<float>(std::sin(frequency));
          const float first = vector[item];
          const float second = vector[item + dimension / 2U];
          vector[item] = first * cosine - second * sine;
          vector[item + dimension / 2U] = second * cosine + first * sine;
        }
      }
    }
  }

  std::vector<float> attention(const std::vector<float> &source,
                               std::size_t rows, std::size_t layer) {
    const Config &config = package_.config();
    const std::string prefix =
        "model.layers." + std::to_string(layer) + ".self_attn";
    std::vector<float> query =
        linear_.linear(source, rows, prefix + ".q_proj.weight");
    std::vector<float> key =
        linear_.linear(source, rows, prefix + ".k_proj.weight");
    std::vector<float> value =
        linear_.linear(source, rows, prefix + ".v_proj.weight");
    const std::size_t dimension = config.head_dim;
    const bool fp32_attention = linear_.quantized_cpu_reference() &&
        package_.quant_layer_flag(layer, kQuantFlagFp32Attention);
    if (linear_.quantized_cpu_reference() && !fp32_attention) {
      linear_.requantize_static(
          query, package_.quant_layer(layer, 2U),
          package_.quant_layer(layer, 5U), 16, 16);
      linear_.requantize_static(
          key, package_.quant_layer(layer, 3U),
          package_.quant_layer(layer, 6U), 16, 16);
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_Q_PRE_ROPE_DUMP", query, rows,
          config.head_count * dimension, layer,
          package_.quant_layer(layer, 5U), 16);
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_K_PRE_ROPE_DUMP", key, rows,
          config.kv_head_count * dimension, layer,
          package_.quant_layer(layer, 6U), 16);
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_V_PROJECTION_DUMP", value, rows,
          config.kv_head_count * dimension, layer,
          package_.quant_layer(layer, 4U), 16);
    }
    dump_cpu_diagnostic_checkpoint(
        "q_pre_rope", query, rows, config.head_count * dimension, layer);
    dump_cpu_diagnostic_checkpoint(
        "k_pre_rope", key, rows, config.kv_head_count * dimension, layer);
    dump_cpu_diagnostic_checkpoint(
        "v_projection", value, rows, config.kv_head_count * dimension,
        layer);
    if (config.has_qk_norm) {
      head_norm_and_rope(query, rows, config.head_count,
                         weight(prefix + ".q_norm.weight"), fp32_attention);
      head_norm_and_rope(key, rows, config.kv_head_count,
                         weight(prefix + ".k_norm.weight"), fp32_attention);
    } else {
      apply_rope(query, rows, config.head_count, fp32_attention);
      apply_rope(key, rows, config.kv_head_count, fp32_attention);
    }
    if (linear_.quantized_cpu_reference() && !fp32_attention) {
      linear_.quantize_static(query, package_.quant_layer(layer, 5U), 16);
      linear_.quantize_static(key, package_.quant_layer(layer, 6U), 16);
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_Q_POST_ROPE_DUMP", query, rows,
          config.head_count * dimension, layer,
          package_.quant_layer(layer, 5U), 16);
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_K_POST_ROPE_DUMP", key, rows,
          config.kv_head_count * dimension, layer,
          package_.quant_layer(layer, 6U), 16);
    }
    dump_cpu_diagnostic_checkpoint(
        "q_post_rope", query, rows, config.head_count * dimension, layer);
    dump_cpu_diagnostic_checkpoint(
        "k_post_rope", key, rows, config.kv_head_count * dimension, layer);
    LayerCache &cache = caches_[layer];
    const std::size_t old_tokens = cache.tokens;
    cache.key.insert(cache.key.end(), key.begin(), key.end());
    cache.value.insert(cache.value.end(), value.begin(), value.end());
    cache.tokens += rows;
    std::vector<float> context(rows * config.head_count * dimension, 0.0F);
    std::vector<float> scores(cache.tokens);
    const std::size_t repeats = config.head_count / config.kv_head_count;
    const float factor = 1.0F / std::sqrt(static_cast<float>(dimension));
    for (std::size_t row = 0; row < rows; ++row) {
      const std::size_t visible = old_tokens + row + 1U;
      for (std::size_t head = 0; head < config.head_count; ++head) {
        const std::size_t kv_head = head / repeats;
        const float *q =
            query.data() + (row * config.head_count + head) * dimension;
        for (std::size_t token = 0; token < visible; ++token) {
          const float *k = cache.key.data() +
                           (token * config.kv_head_count + kv_head) * dimension;
          if (linear_.quantized_cpu_reference() && !fp32_attention) {
            scores[token] = linear_.qk_score_static(
                q, k, dimension, package_.quant_layer(layer, 5U),
                package_.quant_layer(layer, 6U),
                package_.quant_layer(layer, 7U));
          } else if (linear_.hardware_float_reference()) {
            scores[token] = linear_.hardware_float_ops().dot(q, k, dimension, factor);
          } else {
            float dot = 0.0F;
            for (std::size_t item = 0; item < dimension; ++item) {
              dot += q[item] * k[item];
            }
            scores[token] = dot * factor;
          }
        }
        if (linear_.hardware_float_reference()) {
          if (dimension != 64U) fail("hardware online PV requires head_dim=64");
          float *destination = context.data() +
              (row * config.head_count + head) * dimension;
          linear_.hardware_float_ops().softmax_pv(destination, scores, cache.value,
              visible, config.kv_head_count * dimension, kv_head * dimension);
          continue;
        }
        if (linear_.quantized_cpu_reference() && !fp32_attention) {
          linear_.quantize_static(scores, package_.quant_layer(layer, 7U), 16);
        }
        if (linear_.quantized_cpu_reference() && !fp32_attention) {
          linear_.causal_softmax_static(
              scores, static_cast<std::int64_t>(old_tokens + row),
              cache.tokens, package_.quant_layer(layer, 7U),
              package_.quant_layer(layer, 8U));
        } else {
          linear_.causal_softmax(
              scores, static_cast<std::int64_t>(old_tokens + row),
              cache.tokens);
        }
        float *destination =
            context.data() + (row * config.head_count + head) * dimension;
        if (linear_.quantized_cpu_reference() && !fp32_attention) {
          const bool group_dynamic = package_.quant_layer_flag(
              layer, kQuantFlagGroupDynamicLinearA8);
          const float context_scale = group_dynamic
              ? package_.quant_layer(layer, 9U) * package_.quant_global(4U)
              : package_.quant_layer(layer, 9U);
          linear_.pv_context_static(
              destination, scores, cache.value, visible,
              config.kv_head_count * dimension, kv_head * dimension,
              dimension, package_.quant_layer(layer, 8U),
              package_.quant_layer(layer, 4U),
              context_scale, group_dynamic ? 16 : 8);
        } else {
          for (std::size_t token = 0; token < visible; ++token) {
            const float probability = scores[token];
            const float *v = cache.value.data() +
                             (token * config.kv_head_count + kv_head) * dimension;
            for (std::size_t item = 0; item < dimension; ++item) {
              destination[item] = std::fma(probability, v[item], destination[item]);
            }
          }
        }
      }
    }
    if (linear_.quantized_cpu_reference() && !fp32_attention) {
      const bool group_dynamic = package_.quant_layer_flag(
          layer, kQuantFlagGroupDynamicLinearA8);
      const float context_scale = group_dynamic
          ? package_.quant_layer(layer, 9U) * package_.quant_global(4U)
          : package_.quant_layer(layer, 9U);
      if (!group_dynamic) {
        linear_.quantize_static(context, context_scale, 8);
      }
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_ATTENTION_CONTEXT_DUMP", context, rows,
          config.head_count * dimension, layer, context_scale,
          group_dynamic ? 16 : 8);
    }
    dump_cpu_diagnostic_checkpoint(
        "attention_context", context, rows,
        config.head_count * dimension, layer);
    std::vector<float> output =
        linear_.linear(context, rows, prefix + ".o_proj.weight");
    if (linear_.quantized_cpu_reference()) {
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_O_PROJECTION_DUMP", output, rows,
          config.hidden_size, layer, package_.quant_layer(layer, 10U), 16);
    }
    dump_cpu_diagnostic_checkpoint(
        "o_projection", output, rows, config.hidden_size, layer);
    return output;
  }

  std::vector<float> feed_forward(const std::vector<float> &source,
                                  std::size_t rows, std::size_t layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".mlp";
    std::vector<float> gate =
        linear_.linear(source, rows, prefix + ".gate_proj.weight");
    std::vector<float> up =
        linear_.linear(source, rows, prefix + ".up_proj.weight");
    dump_cpu_diagnostic_checkpoint(
        "gate_projection", gate, rows,
        package_.config().intermediate_size, layer);
    dump_cpu_diagnostic_checkpoint(
        "up_projection", up, rows,
        package_.config().intermediate_size, layer);
    if (linear_.quantized_cpu_reference()) {
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_GATE_PROJECTION_DUMP", gate, rows,
          package_.config().intermediate_size, layer,
          package_.quant_layer(layer, 13U), 16);
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_UP_PROJECTION_DUMP", up, rows,
          package_.config().intermediate_size, layer,
          package_.quant_layer(layer, 14U), 16);
      const bool float_swiglu =
          package_.quant_layer_flag(layer, kQuantFlagFp32SwiGlu);
      if (float_swiglu && linear_.hardware_float_reference()) {
        linear_.hardware_float_ops().swiglu(gate, up);
      } else if (float_swiglu) {
        for (std::size_t index = 0; index < gate.size(); ++index) {
          const float x = gate[index];
          gate[index] =
              x / (1.0F + std::exp(-std::max(-80.0F,
                                             std::min(80.0F, x)))) *
              up[index];
        }
      } else {
        linear_.requantize_static(
            gate, package_.quant_layer(layer, 13U),
            package_.quant_layer(layer, 15U), 16, 8);
        linear_.requantize_static(
            up, package_.quant_layer(layer, 14U),
            package_.quant_layer(layer, 16U), 16, 8);
        linear_.swiglu_static(
            gate, up, package_.config().intermediate_size,
            package_.quant_layer(layer, 15U),
            package_.quant_layer(layer, 16U),
            package_.quant_layer(layer, 17U),
            package_.quant_layer(layer, 18U));
      }
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_SWIGLU_DUMP", gate, rows,
          package_.config().intermediate_size, layer,
          package_.quant_layer(layer, 18U), float_swiglu ? 16 : 8);
    } else {
      linear_.swiglu(gate, up, package_.config().intermediate_size);
    }
    dump_cpu_diagnostic_checkpoint(
        "swiglu", gate, rows, package_.config().intermediate_size, layer);
    std::vector<float> output =
        linear_.linear(gate, rows, prefix + ".down_proj.weight");
    if (linear_.quantized_cpu_reference()) {
      dump_quantized_checkpoint(
          "QWEN_NPU_QUANT_DOWN_PROJECTION_DUMP", output, rows,
          package_.config().hidden_size, layer,
          package_.quant_layer(layer, 19U), 16);
    }
    dump_cpu_diagnostic_checkpoint(
        "down_projection", output, rows, package_.config().hidden_size,
        layer);
    return output;
  }

  std::vector<float> logits(const std::vector<float> &values,
                            std::size_t rows) {
    const Config &config = package_.config();
    std::vector<float> last(values.end() - config.hidden_size, values.end());
    if (package_.lm_head_input_repeat() == 2U) {
      // CModel stages the same row for both W4 terms; a native export must
      // supply the repeated view with DMA, without CPU tensor arithmetic.
      last.insert(last.end(), values.end() - config.hidden_size, values.end());
    }
    std::vector<float> result;
    result.reserve(config.vocab_size);
    std::size_t chunk_index = 0;
    for (std::size_t start = 0; start < config.vocab_size;
         start += config.vocab_chunk, ++chunk_index) {
      const std::string name = "lm_head." + three_digits(chunk_index);
      std::vector<float> chunk = linear_.linear(last, 1, name);
      result.insert(result.end(), chunk.begin(), chunk.end());
    }
    if (linear_.quantized_cpu_reference()) {
      const bool fp32_group_accum =
          package_.quant_global_flag(kQuantFlagFp32GroupAccum);
      if (!fp32_group_accum) {
        const bool int16_logits =
            package_.quant_global_flag(kQuantFlagLmHeadInt16);
        linear_.quantize_static(
            result, package_.quant_global(3U), int16_logits ? 16 : 8);
        dump_quantized_checkpoint(
            "QWEN_NPU_QUANT_LOGITS_DUMP", result, 1U,
            config.vocab_size, 0U, package_.quant_global(3U),
            int16_logits ? 16 : 8);
      }
    }
    dump_cpu_diagnostic_checkpoint(
        "logits", result, 1U, config.vocab_size, config.layer_count);
    (void)rows;
    return result;
  }

  static std::string three_digits(std::size_t value) {
    if (value >= 1000) {
      fail("vocabulary chunk index is too large");
    }
    std::string result = std::to_string(value);
    result.insert(result.begin(), 3U - result.size(), '0');
    return result;
  }

  Package &package_;
  LinearEngine &linear_;
  std::vector<LayerCache> caches_;
  std::unordered_map<std::string, std::vector<float>> float_weights_;
  std::unordered_map<std::string, std::vector<float>> quantized_norm_weights_;
  std::size_t position_ = 0;
};

struct Message {
  std::string role;
  std::string content;
  std::optional<std::vector<std::uint32_t>> content_tokens;
};

class NativeChatRuntime final : public ChatRuntime {
public:
  explicit NativeChatRuntime(const RuntimeOptions &options)
      : options_(options), package_(options.package_path), tokenizer_(package_),
        linear_(package_, options.backend),
        session_(std::make_unique<ModelSession>(package_, linear_)),
        sampler_(options.seed) {
    if (options_.max_context_tokens == 0) {
      fail("context limit must be positive");
    }
    if (linear_.hardware_float_reference() && options_.max_context_tokens >
        package_.tensor("rope.coefficients.fp32", kFloat32).shape[0])
      fail("requested context exceeds compiled FP32 RoPE table capacity");
    if (options_.require_awq && !package_.config().awq_cpu_reference) {
      fail("Qwen2.5 chat requires an AWQ-derived package; dense/W4A4 fallback is disabled");
    }
    if (options_.require_awq && !options_.require_awq_float_reference &&
        package_.config().quantized_cpu_reference &&
        !linear_.hardware_float_reference()) {
      const char *legacy = std::getenv("QWEN_ALLOW_LEGACY_NUMERICS");
      if (legacy == nullptr || std::string(legacy) != "1")
        fail("legacy quantized package uses Host FP32 block numerics; "
             "export the hardware FP32 RoPE/Complex package before CPU/CModel validation");
    }
    if (options_.require_awq_float_reference && options_.backend != "cpu") {
      fail("AWQ floating reference packages require the CPU backend");
    }
    if (options_.require_awq_float_reference &&
        package_.config().quantized_cpu_reference) {
      fail("AWQ floating reference requires package marker 1; static quantized package supplied");
    }
    if (options_.backend == "cpu" && options_.require_awq &&
        !options_.require_awq_float_reference &&
        !package_.config().quantized_cpu_reference) {
      fail("Qwen2.5 CPU validation requires the synchronized NPU quantization contract; rebuild the package");
    }
    if (options_.backend == "cpu" && options_.require_awq &&
        !options_.require_awq_float_reference &&
        !package_.config().composition_bound_quant_reference) {
      fail("Qwen2.5 CPU validation requires a composition-bound quantized package; rebuild the package");
    }
    if (options_.do_sample && options_.backend == "rtl_sim") {
      fail("sampled RTL decoding requires the hardware token-selection path");
    }
    reset_messages();
  }

  std::string backend_name() const override {
    if (linear_.hardware_float_reference()) {
      std::string name = linear_.mqr4_cmodel()
          ? "CModel W4A8 + RTL Complex descriptor numerics + static FP32 RoPE"
          : "CPU W4A8 reference + RTL Complex descriptor numerics + static FP32 RoPE";
      if (package_.lm_head_input_repeat() == 2U)
        name += " + effective W8 LM Head (two W4 terms)";
      if (package_.activation_residual_passes() == 2U)
        name += " + two-pass A8 residual";
      return name;
    }
    if (linear_.mqr4_cmodel()) {
      return "MQR4 compact-v3 DYNAMIC_A8 + tiled ACCUM/REDUCE/FINAL + FP32_MAC Linear (interleaved DMA; three-engine epilogue wave)";
    }
    if (options_.backend == "cmodel") {
      return "driver/CModel NPU templates + C++ control";
    }
    if (options_.backend == "rtl_sim") {
      return "VCS RTL NPU + Host C++";
    }
    if (package_.config().quantized_cpu_reference) {
      return "CPU synchronized NPU quant graph + shared CModel kernels";
    }
    if (package_.config().awq_cpu_reference) {
      return "CPU AWQ W4 weights + floating operators";
    }
    return "C++ integer reference";
  }

  std::uint32_t linear_bits() const override {
    return package_.config().linear_bits;
  }

  std::string ask(const std::string &text,
                  const TokenCallback &on_token) override {
    if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
      fail("chat input must not be empty");
    }
    last_performance_.reset();
    const auto wall_start = std::chrono::steady_clock::now();
    const std::uint64_t cycle_start = linear_.rtl_cycles();
    const std::uint64_t eval_start = linear_.rtl_eval_nanoseconds();
    const LinearEngine::Mqr4CycleBreakdown mqr4_profile_start =
        linear_.mqr4_cycle_breakdown();
    messages_.push_back(Message{"user", text, std::nullopt});
    try {
      std::vector<std::uint32_t> prompt = trimmed_prompt();
      if (linear_.quantized_cpu_reference()) {
        const char *prefix_setting =
            std::getenv("QWEN_NPU_QUANT_PROMPT_PREFIX_TOKENS");
        if (prefix_setting != nullptr && prefix_setting[0] != '\0') {
          char *end = nullptr;
          errno = 0;
          const unsigned long limit = std::strtoul(prefix_setting, &end, 10);
          if (errno != 0 || end == prefix_setting || *end != '\0' ||
              limit == 0U || limit > prompt.size()) {
            fail("QWEN_NPU_QUANT_PROMPT_PREFIX_TOKENS is invalid");
          }
          prompt.resize(static_cast<std::size_t>(limit));
        }
      }
      if (!detail::cached_tokens_are_prefix(cached_tokens_, prompt)) {
        reset_session();
      }
      std::vector<std::uint32_t> uncached(
          prompt.begin() + static_cast<std::ptrdiff_t>(cached_tokens_.size()),
          prompt.end());
      if (uncached.empty()) {
        fail("chat prompt does not contain any uncached token");
      }
      std::vector<float> logits;
      if (linear_.quantized_cpu_reference()) {
        // The static instruction graph advances one prompt position at a
        // time and preserves the KV ring between programs.  Keep the fast
        // CPU oracle on that same state transition; earlier prompt logits do
        // not affect KV and can be skipped.
        const char *prefill_progress_setting =
            std::getenv("QWEN_NPU_PREFILL_PROGRESS");
        const bool report_prefill_progress =
            prefill_progress_setting != nullptr &&
            prefill_progress_setting[0] != '\0' &&
            prefill_progress_setting[0] != '0';
        if (report_prefill_progress && uncached.size() > 1U) {
          std::cerr << "QWEN_PREFILL_PROGRESS backend=cpu tokens=0/"
                    << uncached.size() << " state=start\n" << std::flush;
        }
        for (std::size_t index = 0; index < uncached.size(); ++index) {
          logits = session_->forward(
              {uncached[index]}, index + 1U == uncached.size());
          if (report_prefill_progress && uncached.size() > 1U &&
              (((index + 1U) % 4U) == 0U || index + 1U == uncached.size())) {
            std::cerr << "QWEN_PREFILL_PROGRESS backend=cpu tokens="
                      << index + 1U << '/' << uncached.size()
                      << (index + 1U == uncached.size()
                              ? " state=done\n" : " state=running\n")
                      << std::flush;
          }
        }
      } else {
        logits = session_->forward(uncached);
      }
      cached_tokens_.insert(cached_tokens_.end(), uncached.begin(),
                            uncached.end());
      std::string rendered;
      std::string pending_utf8;
      std::vector<std::uint32_t> generated;
      generated.reserve(options_.max_new_tokens);
      const std::vector<std::uint32_t> teacher_force_ids =
          requested_teacher_force_ids();
      const std::size_t requested_generation = teacher_force_ids.empty()
          ? options_.max_new_tokens
          : std::min(options_.max_new_tokens, teacher_force_ids.size());
      const std::size_t generation_limit = detail::context_generation_budget(
          options_.max_context_tokens, prompt.size(), requested_generation);
      std::size_t generated_tokens = 0;
      bool stopped_on_terminal = false;
      auto token_wall_start = wall_start;
      const std::uint32_t think_start = package_.config().has_thinking_tokens
          ? package_.token_id("<think>") : 0U;
      const std::uint32_t think_end = package_.config().has_thinking_tokens
          ? package_.token_id("</think>") : 0U;
      const auto is_special_token = [this, think_start, think_end](std::uint32_t tok) -> bool {
        if (tok < package_.vocab().size() && package_.vocab()[tok].special) {
          return true;
        }
        const auto &cfg = package_.config();
        if (tok == cfg.im_start || tok == cfg.im_end ||
            tok == cfg.stop_ids[0] || tok == cfg.stop_ids[1]) {
          return true;
        }
        if (cfg.has_thinking_tokens && (tok == think_start || tok == think_end)) {
          return true;
        }
        return false;
      };
      for (std::size_t index = 0; index < generation_limit; ++index) {
        trace_logit_topk(logits, index, cached_tokens_.size());
        const std::uint32_t token = !teacher_force_ids.empty()
            ? teacher_force_ids[index]
            : options_.do_sample
                  ? sampler_.select(logits, generated, options_, is_special_token)
                  : linear_.argmax(logits);
        if (token >= logits.size()) {
          fail("teacher-forced token ID exceeds vocabulary");
        }
        if (std::getenv("QWEN_CHAT_TOKEN_TRACE") != nullptr) {
          std::cerr << "QWEN_CHAT_TOKEN_TRACE index=" << index
                    << " token_id=" << token << '\n';
        }
        const bool terminal = detail::generation_token_is_terminal(
                token, package_.config().stop_ids[0],
                package_.config().stop_ids[1], package_.config().im_end,
                think_start, think_end, options_.enable_thinking,
                package_.config().has_thinking_tokens);
        const auto token_wall_stop = std::chrono::steady_clock::now();
        const char *metric_setting = std::getenv("QWEN_CHAT_TOKEN_METRIC");
        if (metric_setting != nullptr && metric_setting[0] != '\0' &&
            metric_setting[0] != '0') {
          const double token_wall_seconds = std::chrono::duration<double>(
              token_wall_stop - token_wall_start).count();
          std::cerr << "QWEN_CHAT_TOKEN_METRIC index=" << index
                    << " token_id=" << token
                    << " terminal=" << (terminal ? 1 : 0)
                    << " context_tokens=" << cached_tokens_.size()
                    << " kv_tokens=" << session_->position()
                    << " wall_seconds=" << std::fixed << std::setprecision(9)
                    << token_wall_seconds << std::defaultfloat
                    << '\n' << std::flush;
        }
        if (terminal) {
          stopped_on_terminal = true;
          break;
        }
        const std::string piece = tokenizer_.decode_token(token);
        generated.push_back(token);
        ++generated_tokens;
        rendered += piece;
        if (on_token && !piece.empty()) {
          pending_utf8 += piece;
          const std::size_t complete =
              detail::complete_utf8_prefix(pending_utf8);
          if (complete != 0U) {
            on_token(std::string_view(pending_utf8).substr(0U, complete));
            pending_utf8.erase(0U, complete);
          }
        }
        if (index + 1U < generation_limit) {
          token_wall_start = std::chrono::steady_clock::now();
          logits = session_->forward({token});
          cached_tokens_.push_back(token);
        }
      }
      if (on_token && !pending_utf8.empty()) {
        if (stopped_on_terminal) {
          fail("model output ended with incomplete UTF-8");
        }
        // Stopping at max_new_tokens or context limit can split a multibyte
        // UTF-8 BPE sequence; flush replacement text instead of aborting the
        // multi-turn session and discarding KV state.
        on_token("\xEF\xBF\xBD");
        pending_utf8.clear();
      }
      messages_.push_back(
          Message{"assistant", rendered, std::move(generated)});
      if (options_.backend == "rtl_sim") {
        const auto wall_stop = std::chrono::steady_clock::now();
        const std::uint64_t cycles = linear_.rtl_cycles() - cycle_start;
        const std::uint64_t eval_nanoseconds =
            linear_.rtl_eval_nanoseconds() - eval_start;
        const double wall_seconds =
            std::chrono::duration<double>(wall_stop - wall_start).count();
        const double eval_seconds =
            static_cast<double>(eval_nanoseconds) / 1.0e9;
        PerformanceReport report;
        report.rtl_cycles = cycles;
        report.host_measured_seconds = std::max(0.0, wall_seconds - eval_seconds);
        report.estimated_cpu_seconds =
            report.host_measured_seconds * kTargetCpuSlowdown;
        report.estimated_npu_seconds =
            static_cast<double>(cycles) / kRtlClockHz;
        report.estimated_total_seconds =
            report.estimated_cpu_seconds + report.estimated_npu_seconds;
        report.generated_tokens = generated_tokens;
        last_performance_ = report;
      }
      const char *mqr4_profile_setting =
          std::getenv("QWEN_MQR4_TOKEN_PROFILE");
      if (linear_.mqr4_cmodel() && mqr4_profile_setting != nullptr &&
          mqr4_profile_setting[0] != '\0' &&
          mqr4_profile_setting[0] != '0') {
        const LinearEngine::Mqr4CycleBreakdown finish =
            linear_.mqr4_cycle_breakdown();
        const auto delta = [](std::uint64_t end, std::uint64_t start) {
          return end >= start ? end - start : 0U;
        };
        const std::uint64_t program_cycles = delta(
            finish.program_cycles, mqr4_profile_start.program_cycles);
        const std::uint64_t active_pe_slots = delta(
            finish.active_pe_slots, mqr4_profile_start.active_pe_slots);
        const std::uint64_t available_pe_slots = delta(
            finish.available_pe_slots,
            mqr4_profile_start.available_pe_slots);
        const double local_slot_utilization =
            available_pe_slots == 0U ? 0.0 :
            100.0 * static_cast<double>(active_pe_slots) /
                static_cast<double>(available_pe_slots);
        const double global_slot_utilization =
            program_cycles == 0U ? 0.0 :
            100.0 * static_cast<double>(active_pe_slots) /
                (static_cast<double>(program_cycles) * NPU_REF_MATRIX_PHYSICAL_PES);
        std::cerr
            << "QWEN_MQR4_TOKEN_PROFILE program_cycles=" << program_cycles
            << " dma_active="
            << delta(finish.dma_active_cycles,
                     mqr4_profile_start.dma_active_cycles)
            << " dynamic_a8_active="
            << delta(finish.dynamic_a8_active_cycles,
                     mqr4_profile_start.dynamic_a8_active_cycles)
            << " accum_active="
            << delta(finish.accum_active_cycles,
                     mqr4_profile_start.accum_active_cycles)
            << " reduce_active="
            << delta(finish.reduce_active_cycles,
                     mqr4_profile_start.reduce_active_cycles)
            << " final_active="
            << delta(finish.final_active_cycles,
                     mqr4_profile_start.final_active_cycles)
            << " fp32_mac_active="
            << delta(finish.fp32_mac_active_cycles,
                     mqr4_profile_start.fp32_mac_active_cycles)
            << " ddr_read_bytes="
            << delta(finish.dma_ddr_read_bytes,
                     mqr4_profile_start.dma_ddr_read_bytes)
            << " ddr_write_bytes="
            << delta(finish.dma_ddr_write_bytes,
                     mqr4_profile_start.dma_ddr_write_bytes)
            << " l1_to_l1_bytes="
            << delta(finish.dma_l1_to_l1_bytes,
                     mqr4_profile_start.dma_l1_to_l1_bytes)
            << " weight_bytes="
            << delta(finish.dma_weight_bytes,
                     mqr4_profile_start.dma_weight_bytes)
            << " profile_bytes="
            << delta(finish.dma_profile_bytes,
                     mqr4_profile_start.dma_profile_bytes)
            << " activation_bytes="
            << delta(finish.dma_activation_bytes,
                     mqr4_profile_start.dma_activation_bytes)
            << " wide_bytes="
            << delta(finish.dma_wide_bytes,
                     mqr4_profile_start.dma_wide_bytes)
            << " shift_bytes="
            << delta(finish.dma_shift_bytes,
                     mqr4_profile_start.dma_shift_bytes)
            << " output_bytes="
            << delta(finish.dma_output_bytes,
                     mqr4_profile_start.dma_output_bytes)
            << " bias_bytes="
            << delta(finish.dma_bias_bytes,
                     mqr4_profile_start.dma_bias_bytes)
            << " constant_bytes="
            << delta(finish.dma_constant_bytes,
                     mqr4_profile_start.dma_constant_bytes)
            << " unique_weight_bytes="
            << delta(finish.unique_weight_bytes,
                     mqr4_profile_start.unique_weight_bytes)
            << " unique_profile_bytes="
            << delta(finish.unique_profile_bytes,
                     mqr4_profile_start.unique_profile_bytes)
            << " active_pe_slots=" << active_pe_slots
            << " available_pe_slots=" << available_pe_slots
            << " local_slot_utilization=" << std::fixed
            << std::setprecision(4) << local_slot_utilization << "%"
            << " global_slot_utilization=" << global_slot_utilization
            << "%" << std::defaultfloat
            << " profile_scope=matrix_dma_only complex_cycles_modeled=0"
            << " hardware_complex=" << (linear_.hardware_float_reference() ? 1 : 0)
            << '\n' << std::flush;
      }
      return rendered;
    } catch (...) {
      if (!messages_.empty() && messages_.back().role == "user") {
        messages_.pop_back();
      }
      // A failed forward may already have appended part of the prompt to the
      // per-layer KV cache. Rebuild on the next request instead of attempting
      // to roll back partially updated cache state.
      reset_session();
      throw;
    }
  }

  void clear() override {
    reset_messages();
    reset_session();
    sampler_.reset(options_.seed);
    last_performance_.reset();
  }

  std::optional<PerformanceReport> last_performance() const override {
    return last_performance_;
  }

private:
  void reset_session() {
    session_ = std::make_unique<ModelSession>(package_, linear_);
    cached_tokens_.clear();
  }

  void reset_messages() {
    messages_.clear();
    if (!options_.system_prompt.empty()) {
      messages_.push_back(
          Message{"system", options_.system_prompt, std::nullopt});
    } else if (!package_.config().has_qk_norm) {
      // Qwen2.5's official tokenizer chat template injects this system
      // message when callers provide only a user turn.  The package runtime
      // must reproduce that default or every position, KV entry and logit
      // differs from the Transformers reference before quantization begins.
      messages_.push_back(Message{
          "system", std::string(kQwen25DefaultSystemPrompt), std::nullopt});
    }
  }

  void append_text(std::vector<std::uint32_t> &tokens,
                   const std::string &text) const {
    std::vector<std::uint32_t> encoded = tokenizer_.encode(text);
    tokens.insert(tokens.end(), encoded.begin(), encoded.end());
  }

  void append_chat_content(std::vector<std::uint32_t> &tokens,
                           const std::string &text) const {
    if (!package_.config().has_thinking_tokens) {
      append_text(tokens, text);
      return;
    }
    static constexpr std::string_view start = "<think>";
    static constexpr std::string_view stop = "</think>";
    std::size_t cursor = 0;
    while (cursor < text.size()) {
      const std::size_t start_position = text.find(start, cursor);
      const std::size_t stop_position = text.find(stop, cursor);
      const std::size_t position = std::min(start_position, stop_position);
      if (position == std::string::npos) {
        append_text(tokens, text.substr(cursor));
        return;
      }
      append_text(tokens, text.substr(cursor, position - cursor));
      const std::string_view token =
          position == start_position ? start : stop;
      tokens.push_back(package_.token_id(token));
      cursor = position + token.size();
    }
  }

  std::vector<std::uint32_t> prompt_tokens() const {
    std::vector<std::uint32_t> result;
    for (const Message &message : messages_) {
      result.push_back(package_.config().im_start);
      append_text(result, message.role + "\n");
      if (message.content_tokens.has_value()) {
        result.insert(result.end(), message.content_tokens->begin(),
                      message.content_tokens->end());
      } else {
        append_chat_content(result, message.content);
      }
      result.push_back(package_.config().im_end);
      append_text(result, "\n");
    }
    result.push_back(package_.config().im_start);
    append_text(result, "assistant\n");
    if (package_.config().has_thinking_tokens && !options_.enable_thinking) {
      result.push_back(package_.token_id("<think>"));
      append_text(result, "\n\n");
      result.push_back(package_.token_id("</think>"));
      append_text(result, "\n\n");
    }
    return result;
  }

  std::vector<std::uint32_t> trimmed_prompt() {
    for (;;) {
      std::vector<std::uint32_t> result = prompt_tokens();
      // 为至少一个响应 token 留出空间，生成循环继续遵守同一总容量。
      if (result.size() < options_.max_context_tokens) {
        return result;
      }
      const std::size_t first_turn =
          !messages_.empty() && messages_.front().role == "system" ? 1U : 0U;
      if (messages_.size() < first_turn + 3U) {
        fail("current input exceeds the configured context limit");
      }
      messages_.erase(
          messages_.begin() + static_cast<std::ptrdiff_t>(first_turn),
          messages_.begin() + static_cast<std::ptrdiff_t>(first_turn + 2U));
    }
  }

  RuntimeOptions options_;
  Package package_;
  Tokenizer tokenizer_;
  LinearEngine linear_;
  std::unique_ptr<ModelSession> session_;
  LogitSampler sampler_;
  std::vector<std::uint32_t> cached_tokens_;
  std::vector<Message> messages_;
  std::optional<PerformanceReport> last_performance_;
};

} // namespace

std::unique_ptr<ChatRuntime>
create_chat_runtime(const RuntimeOptions &options) {
  return std::make_unique<NativeChatRuntime>(options);
}

} // namespace qwen3
