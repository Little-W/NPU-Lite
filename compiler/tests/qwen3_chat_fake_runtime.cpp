#include "qwen3_chat_runtime.hpp"

#include <memory>
#include <string>

namespace qwen3 {
namespace {

class FakeRuntime final : public ChatRuntime {
public:
  std::string backend_name() const override { return "native-test"; }
  std::string ask(const std::string &text,
                  const TokenCallback &on_token) override {
    const std::string prefix = "回声：";
    if (on_token) {
      on_token(prefix);
      on_token(text);
    }
    return prefix + text;
  }
  void clear() override {}
};

} // namespace

std::unique_ptr<ChatRuntime> create_chat_runtime(const RuntimeOptions &) {
  return std::make_unique<FakeRuntime>();
}

} // namespace qwen3
