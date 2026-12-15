#ifndef QWEN3_CHAT_RUNTIME_HPP
#define QWEN3_CHAT_RUNTIME_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace qwen3 {

namespace detail {

inline std::size_t complete_utf8_prefix(std::string_view value) {
  std::size_t offset = 0;
  while (offset < value.size()) {
    const auto first = static_cast<unsigned char>(value[offset]);
    std::size_t bytes = 0;
    if (first < 0x80U) {
      bytes = 1;
    } else if (first >= 0xc2U && first <= 0xdfU) {
      bytes = 2;
    } else if (first >= 0xe0U && first <= 0xefU) {
      bytes = 3;
    } else if (first >= 0xf0U && first <= 0xf4U) {
      bytes = 4;
    } else {
      return offset;
    }
    if (value.size() - offset < bytes) {
      break;
    }
    for (std::size_t index = 1; index < bytes; ++index) {
      const auto continuation =
          static_cast<unsigned char>(value[offset + index]);
      if ((continuation & 0xc0U) != 0x80U) {
        return offset;
      }
    }
    if ((bytes == 3U && first == 0xe0U &&
         static_cast<unsigned char>(value[offset + 1U]) < 0xa0U) ||
        (bytes == 3U && first == 0xedU &&
         static_cast<unsigned char>(value[offset + 1U]) >= 0xa0U) ||
        (bytes == 4U && first == 0xf0U &&
         static_cast<unsigned char>(value[offset + 1U]) < 0x90U) ||
        (bytes == 4U && first == 0xf4U &&
         static_cast<unsigned char>(value[offset + 1U]) >= 0x90U)) {
      return offset;
    }
    offset += bytes;
  }
  return offset;
}

inline bool cached_tokens_are_prefix(
    const std::vector<std::uint32_t> &cached,
    const std::vector<std::uint32_t> &prompt) {
  return cached.size() <= prompt.size() &&
         std::equal(cached.begin(), cached.end(), prompt.begin());
}

// 上下文容量包含输入和新生成的 token；先比较再相减，避免无符号下溢。
inline std::size_t context_generation_budget(std::size_t capacity,
                                             std::size_t prompt_tokens,
                                             std::size_t requested_tokens) {
  return prompt_tokens >= capacity ? 0U :
      std::min(requested_tokens, capacity - prompt_tokens);
}

inline bool generation_token_is_terminal(std::uint32_t token,
                                         std::uint32_t stop0,
                                         std::uint32_t stop1,
                                         std::uint32_t im_end,
                                         std::uint32_t think_start,
                                         std::uint32_t think_end,
                                         bool enable_thinking,
                                         bool has_thinking_tokens = true) {
  return token == im_end || token == stop0 || token == stop1 ||
         (has_thinking_tokens && !enable_thinking &&
          (token == think_start || token == think_end));
}

inline void apply_repetition_penalty(
    std::vector<float> &logits,
    const std::vector<std::uint32_t> &recent_tokens,
    double repetition_penalty,
    std::size_t repetition_penalty_window = 64,
    const std::function<bool(std::uint32_t)> &is_special_token = {}) {
  if (repetition_penalty == 1.0 || recent_tokens.empty()) {
    return;
  }
  const std::size_t start =
      (repetition_penalty_window > 0U &&
       recent_tokens.size() > repetition_penalty_window)
          ? (recent_tokens.size() - repetition_penalty_window)
          : 0U;
  std::unordered_set<std::uint32_t> seen;
  seen.reserve(recent_tokens.size() - start);
  const float penalty = static_cast<float>(repetition_penalty);
  for (std::size_t index = start; index < recent_tokens.size(); ++index) {
    const std::uint32_t token = recent_tokens[index];
    if (token >= logits.size()) {
      continue;
    }
    if (is_special_token && is_special_token(token)) {
      continue;
    }
    if (!seen.insert(token).second) {
      continue;
    }
    float &value = logits[token];
    value = value < 0.0F ? value * penalty : value / penalty;
  }
}

} // namespace detail

struct RuntimeOptions {
  std::string package_path;
  std::string backend = "cmodel";
  std::string model_label = "Qwen3";
  std::string system_prompt;
  std::size_t max_new_tokens = 8;
  std::size_t max_context_tokens = 64;
  double temperature = 1.0;
  double top_p = 1.0;
  std::size_t top_k = 0;
  double repetition_penalty = 1.0;
  std::size_t repetition_penalty_window = 64;
  std::uint64_t seed = 42;
  bool do_sample = false;
  bool enable_thinking = false;
  bool require_awq_float_reference = false;
#if defined(QWEN25_REQUIRE_AWQ)
  // The Qwen2.5 binary must remain AWQ-only outside its Makefile wrapper.
  bool require_awq = true;
#else
  bool require_awq = false;
#endif
};

struct PerformanceReport {
  std::uint64_t rtl_cycles = 0;
  double host_measured_seconds = 0.0;
  double estimated_cpu_seconds = 0.0;
  double estimated_npu_seconds = 0.0;
  double estimated_total_seconds = 0.0;
  std::size_t generated_tokens = 0;
};

class ChatRuntime {
public:
  using TokenCallback = std::function<void(std::string_view)>;

  virtual ~ChatRuntime() = default;
  virtual std::string backend_name() const = 0;
  virtual std::uint32_t linear_bits() const = 0;
  virtual std::string ask(const std::string &text,
                          const TokenCallback &on_token = {}) = 0;
  virtual void clear() = 0;
  virtual std::optional<PerformanceReport> last_performance() const {
    return std::nullopt;
  }
};

std::unique_ptr<ChatRuntime> create_chat_runtime(const RuntimeOptions &options);

} // namespace qwen3

#endif
