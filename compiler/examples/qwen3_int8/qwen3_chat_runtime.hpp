#ifndef QWEN3_CHAT_RUNTIME_HPP
#define QWEN3_CHAT_RUNTIME_HPP

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace qwen3 {

struct RuntimeOptions {
  std::string package_path;
  std::string backend = "cmodel";
  std::string system_prompt;
  std::size_t max_new_tokens = 8;
  std::size_t max_context_tokens = 64;
  bool enable_thinking = false;
};

class ChatRuntime {
public:
  using TokenCallback = std::function<void(std::string_view)>;

  virtual ~ChatRuntime() = default;
  virtual std::string backend_name() const = 0;
  virtual std::string ask(const std::string &text,
                          const TokenCallback &on_token = {}) = 0;
  virtual void clear() = 0;
};

std::unique_ptr<ChatRuntime> create_chat_runtime(const RuntimeOptions &options);

} // namespace qwen3

#endif
