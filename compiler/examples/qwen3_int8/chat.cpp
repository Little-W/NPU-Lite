#include "qwen3_chat_runtime.hpp"

#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

constexpr std::size_t kMaximumContextTokens = 32768U;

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

double parse_double(const std::string &encoded, const std::string &name) {
  char *end = nullptr;
  errno = 0;
  const double value = std::strtod(encoded.c_str(), &end);
  if (errno != 0 || end == encoded.c_str() || *end != '\0' ||
      !std::isfinite(value)) {
    fail("invalid numeric value for " + name);
  }
  return value;
}

void print_usage(std::ostream &stream, const char *program) {
  stream << "用法: " << program << " [选项]\n"
         << "  --package PATH             离线生成的 Qwen NPU 部署包\n"
         << "  --model-label TEXT         终端显示的模型名称\n"
         << "  --backend cmodel|cpu|rtl_sim\n"
         << "                             cpu 为 NPU 量化图逐算子参考，cmodel 为指令/周期模型\n"
         << "  --max-new-tokens N         每轮最多生成 token 数\n"
         << "  --max-context-tokens N     聊天模板最大上下文 token 数\n"
         << "  --do-sample                启用 temperature/top-k/top-p 采样\n"
         << "  --greedy                   强制使用确定性 argmax\n"
         << "  --temperature F            采样温度，必须大于 0\n"
         << "  --top-k N                  仅在最高 N 个 token 中采样，0 表示不限\n"
         << "  --top-p F                  nucleus 累积概率阈值，范围 (0,1]\n"
         << "  --repetition-penalty F     已出现 token 的标准重复惩罚，至少为 1\n"
         << "  --seed N                   采样随机种子\n"
         << "  --system-prompt TEXT       可选 system 消息\n"
         << "  --enable-thinking          启用 Qwen thinking 模板\n"
         << "  --require-awq              拒绝非 AWQ 派生部署包\n"
         << "  --require-awq-float-reference\n"
         << "                             要求 AWQ 权重与浮点算子参考包\n"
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
    } else if (argument == "--do-sample") {
      options.do_sample = true;
    } else if (argument == "--greedy") {
      options.do_sample = false;
    } else if (argument == "--temperature") {
      options.temperature =
          parse_double(require_value(argc, argv, &index), argument);
    } else if (argument == "--top-k") {
      options.top_k = parse_size(require_value(argc, argv, &index), argument);
    } else if (argument == "--top-p") {
      options.top_p = parse_double(require_value(argc, argv, &index), argument);
    } else if (argument == "--repetition-penalty") {
      options.repetition_penalty =
          parse_double(require_value(argc, argv, &index), argument);
    } else if (argument == "--repetition-penalty-window") {
      options.repetition_penalty_window =
          parse_size(require_value(argc, argv, &index), argument);
    } else if (argument == "--seed") {
      options.seed = parse_size(require_value(argc, argv, &index), argument);
    } else if (argument == "--system-prompt") {
      options.system_prompt = require_value(argc, argv, &index);
    } else if (argument == "--enable-thinking") {
      options.enable_thinking = true;
    } else if (argument == "--require-awq") {
      options.require_awq = true;
    } else if (argument == "--require-awq-float-reference") {
      options.require_awq = true;
      options.require_awq_float_reference = true;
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
  if (options.max_context_tokens < 1 ||
      options.max_context_tokens > kMaximumContextTokens) {
    fail("--max-context-tokens must be in 1..32768");
  }
  if (!(options.temperature > 0.0)) {
    fail("--temperature must be greater than zero");
  }
  if (!(options.top_p > 0.0 && options.top_p <= 1.0)) {
    fail("--top-p must be in (0, 1]");
  }
  if (options.top_k > 4096) {
    fail("--top-k must be in 0..4096");
  }
  if (options.repetition_penalty < 1.0) {
    fail("--repetition-penalty must be at least 1");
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
              << "，本机 Runtime）。\n"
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
