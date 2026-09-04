#include "qwen3_chat_runtime.hpp"

#include <memory>
#include <string>

namespace qwen3 {
namespace {

class FakeRuntime final : public ChatRuntime {
public:
  std::string backend_name() const override { return "native-test"; }
  std::string ask(const std::string &text) override { return "回声：" + text; }
  void clear() override {}
};

} // namespace

std::unique_ptr<ChatRuntime> create_chat_runtime(const RuntimeOptions &) {
  return std::make_unique<FakeRuntime>();
}

} // namespace qwen3
