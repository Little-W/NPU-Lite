#include "qwen3_chat_runtime.hpp"

#include <charconv>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

std::string require_value(int argc, char **argv, int *index) {
  if (*index + 1 >= argc) {
    fail(std::string("missing value after ") + argv[*index]);
  }
  ++*index;
  return argv[*index];
}

std::size_t parse_size(std::string_view encoded, const std::string &name) {
  std::size_t value = 0;
  const auto result =
      std::from_chars(encoded.data(), encoded.data() + encoded.size(), value);
  if (result.ec != std::errc() ||
      result.ptr != encoded.data() + encoded.size()) {
    fail("invalid numeric value for " + name);
  }
  return value;
}

void print_usage(std::ostream &stream, const char *program) {
  stream << "用法: " << program << " [选项]\n"
         << "  --package PATH             离线生成的 Qwen NPU 部署包\n"
         << "  --model-label TEXT         终端显示的模型名称\n"
         << "  --backend cmodel|cpu|rtl_sim\n"
         << "                             量化线性层执行后端\n"
         << "  --max-new-tokens N         每轮最多生成 token 数\n"
         << "  --max-context-tokens N     聊天模板最大上下文 token 数\n"
         << "  --system-prompt TEXT       可选 system 消息\n"
         << "  --enable-thinking          启用 Qwen thinking 模板\n"
         << "  --require-awq              拒绝非 AWQ 派生部署包\n"
         << "终端命令: /help, /clear, /exit\n";
}

qwen3::RuntimeOptions parse_options(int argc, char **argv) {
  qwen3::RuntimeOptions options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      print_usage(std::cout, argv[0]);
      std::exit(0);
    }
    if (argument == "--package") {
      options.package_path = require_value(argc, argv, &index);
    } else if (argument == "--model-label") {
      options.model_label = require_value(argc, argv, &index);
    } else if (argument == "--backend") {
      options.backend = require_value(argc, argv, &index);
    } else if (argument == "--max-new-tokens") {
      options.max_new_tokens =
          parse_size(require_value(argc, argv, &index), argument);
    } else if (argument == "--max-context-tokens") {
      options.max_context_tokens =
          parse_size(require_value(argc, argv, &index), argument);
    } else if (argument == "--system-prompt") {
      options.system_prompt = require_value(argc, argv, &index);
    } else if (argument == "--enable-thinking") {
      options.enable_thinking = true;
    } else if (argument == "--require-awq") {
      options.require_awq = true;
    } else {
      fail("unknown option: " + argument);
    }
  }
  if (options.package_path.empty()) {
    fail("--package is required");
  }
  if (options.model_label.empty()) {
    fail("--model-label must not be empty");
  }
  if (options.backend != "cmodel" && options.backend != "cpu" &&
      options.backend != "rtl_sim") {
    fail("--backend must be cmodel, cpu, or rtl_sim");
  }
  if (options.max_new_tokens < 1 || options.max_new_tokens > 4096) {
    fail("--max-new-tokens must be in 1..4096");
  }
  if (options.max_context_tokens < 1 || options.max_context_tokens > 4096) {
    fail("--max-context-tokens must be in 1..4096");
  }
  return options;
}

void print_terminal_help() {
  std::cout << "/clear  清除聊天历史\n"
            << "/help   显示终端命令\n"
            << "/exit   退出\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    const qwen3::RuntimeOptions options = parse_options(argc, argv);
    std::unique_ptr<qwen3::ChatRuntime> runtime =
        qwen3::create_chat_runtime(options);
    const std::uint32_t linear_bits = runtime->linear_bits();
    std::cout << options.model_label
              << (linear_bits == 4U ? " INT4" : " INT8")
              << " 终端对话已就绪（" << runtime->backend_name()
              << "，纯 C++ Runtime）。\n"
              << "输入 /help 查看命令。\n";
    std::string input;
    for (;;) {
      std::cout << "你> " << std::flush;
      if (!std::getline(std::cin, input)) {
        std::cout << '\n';
        break;
      }
      if (input == "/exit") {
        break;
      }
      if (input == "/help") {
        print_terminal_help();
        continue;
      }
      if (input == "/clear") {
        runtime->clear();
        std::cout << "聊天历史已清除。\n";
        continue;
      }
      if (input.empty()) {
        continue;
      }
      std::cout << "Qwen> " << std::flush;
      const std::string reply = runtime->ask(
          input, [](std::string_view token) {
            std::cout << token << std::flush;
          });
      if (reply.empty()) {
        std::cout << "(空响应)";
      }
      std::cout << '\n';
      const auto performance = runtime->last_performance();
      if (performance.has_value()) {
        const double tokens_per_second =
            performance->estimated_total_seconds > 0.0
                ? static_cast<double>(performance->generated_tokens) /
                      performance->estimated_total_seconds
                : 0.0;
        std::cout << std::fixed << std::setprecision(6)
                  << "[rtl_sim] NPU: " << performance->rtl_cycles
                  << " cycles, 100 MHz = "
                  << performance->estimated_npu_seconds << " s; "
                  << "CPU: host " << performance->host_measured_seconds
                  << " s x 500 = " << performance->estimated_cpu_seconds
                  << " s; estimated total = "
                  << performance->estimated_total_seconds << " s, "
                  << tokens_per_second << " token/s\n";
      }
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "qwen3_chat: " << error.what() << '\n';
    return 1;
  }
}
