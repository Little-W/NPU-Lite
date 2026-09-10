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
#include <vector>

namespace qwen3 {

namespace detail {

inline bool cached_tokens_are_prefix(
    const std::vector<std::uint32_t> &cached,
    const std::vector<std::uint32_t> &prompt) {
  return cached.size() <= prompt.size() &&
         std::equal(cached.begin(), cached.end(), prompt.begin());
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
  std::uint64_t seed = 42;
  bool do_sample = false;
  bool enable_thinking = false;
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
