#include "qwen3_chat_runtime.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qwen3 {
namespace {

class FakeRuntime final : public ChatRuntime {
public:
  explicit FakeRuntime(bool report_performance)
      : report_performance_(report_performance) {}

  std::string backend_name() const override { return "native-test"; }
  std::uint32_t linear_bits() const override { return 8U; }
  std::string ask(const std::string &text,
                  const TokenCallback &on_token) override {
    const std::string prefix = history_.empty() ? "回声：" : "续聊：";
    const std::string reply = history_.empty()
                                  ? prefix + text
                                  : prefix + history_.back() + " -> " + text;
    if (on_token) {
      on_token(reply);
    }
    history_.push_back(text);
    if (report_performance_) {
      performance_ = PerformanceReport{1000U, 0.002, 1.0, 0.00001,
                                       1.00001, 1U};
    }
    return reply;
  }
  void clear() override {
    history_.clear();
    performance_.reset();
  }
  std::optional<PerformanceReport> last_performance() const override {
    return performance_;
  }

private:
  bool report_performance_ = false;
  std::vector<std::string> history_;
  std::optional<PerformanceReport> performance_;
};

} // namespace

std::unique_ptr<ChatRuntime> create_chat_runtime(const RuntimeOptions &options) {
  return std::make_unique<FakeRuntime>(options.backend == "rtl_sim");
}

} // namespace qwen3
