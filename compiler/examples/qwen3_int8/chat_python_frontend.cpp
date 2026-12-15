#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kMaximumFrameBytes = 16U * 1024U * 1024U;

struct Frame {
  std::string type;
  std::string payload;
};

struct Options {
  std::string python = "python";
  std::string worker = "compiler/examples/qwen3_int8/chat_python_worker.py";
  std::string model = "Qwen/Qwen3-0.6B";
  std::string tokenizer;
  std::string model_label = "Qwen3";
  std::string device = "cuda";
  std::string max_new_tokens = "8";
  std::string max_context_tokens = "64";
  std::string temperature = "1.0";
  std::string top_p = "1.0";
  std::string top_k = "0";
  std::string repetition_penalty = "1.0";
  std::string repetition_penalty_window = "64";
  std::string seed = "42";
  std::string system_prompt;
  bool local_files_only = false;
  bool enable_thinking = false;
  bool do_sample = false;
#if defined(QWEN25_REQUIRE_AWQ)
  bool require_awq = true;
#else
  bool require_awq = false;
#endif
};

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

std::string system_error(const std::string &operation) {
  return operation + ": " + std::strerror(errno);
}

void write_all(int descriptor, std::string_view data) {
  while (!data.empty()) {
    const ssize_t count = ::write(descriptor, data.data(), data.size());
    if (count < 0) {
      if (errno == EINTR) {
        continue;
      }
      fail(system_error("write to Qwen worker failed"));
    }
    if (count == 0) {
      fail("write to Qwen worker returned zero bytes");
    }
    data.remove_prefix(static_cast<std::size_t>(count));
  }
}

bool read_line(int descriptor, std::string *line) {
  line->clear();
  for (;;) {
    char value = 0;
    const ssize_t count = ::read(descriptor, &value, 1);
    if (count < 0) {
      if (errno == EINTR) {
        continue;
      }
      fail(system_error("read from Qwen worker failed"));
    }
    if (count == 0) {
      return !line->empty();
    }
    if (value == '\n') {
      return true;
    }
    if (line->size() >= 127) {
      fail("Qwen worker sent an oversized frame header");
    }
    line->push_back(value);
  }
}

std::string read_exact(int descriptor, std::size_t byte_count) {
  std::string result(byte_count, '\0');
  std::size_t offset = 0;
  while (offset < byte_count) {
    const ssize_t count =
        ::read(descriptor, result.data() + offset, byte_count - offset);
    if (count < 0) {
      if (errno == EINTR) {
        continue;
      }
      fail(system_error("read from Qwen worker failed"));
    }
    if (count == 0) {
      fail("Qwen worker closed a partial frame");
    }
    offset += static_cast<std::size_t>(count);
  }
  return result;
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

void write_frame(int descriptor, const std::string &type,
                 const std::string &payload = {}) {
  if (payload.size() > kMaximumFrameBytes) {
    fail("terminal input is too large");
  }
  const std::string header = type + " " + std::to_string(payload.size()) + "\n";
  write_all(descriptor, header);
  write_all(descriptor, payload);
  write_all(descriptor, "\n");
}

Frame read_frame(int descriptor) {
  std::string header;
  if (!read_line(descriptor, &header)) {
    fail("Qwen worker exited before returning a response");
  }
  const std::size_t separator = header.find(' ');
  if (separator == std::string::npos ||
      header.find(' ', separator + 1) != std::string::npos) {
    fail("Qwen worker sent an invalid frame header");
  }
  const std::string type = header.substr(0, separator);
  const std::size_t byte_count = parse_size(
      std::string_view(header).substr(separator + 1), "frame length");
  if (byte_count > kMaximumFrameBytes) {
    fail("Qwen worker sent an oversized frame");
  }
  std::string payload = read_exact(descriptor, byte_count);
  if (read_exact(descriptor, 1) != "\n") {
    fail("Qwen worker frame has no trailing newline");
  }
  return Frame{type, std::move(payload)};
}

std::string require_value(int argc, char **argv, int *index) {
  if (*index + 1 >= argc) {
    fail(std::string("missing value after ") + argv[*index]);
  }
  ++*index;
  return argv[*index];
}

void print_usage(std::ostream &stream, const char *program) {
  stream << "用法: " << program << " [选项]\n"
         << "  --model PATH_OR_ID          模型目录或 Hugging Face ID\n"
         << "  --tokenizer PATH_OR_ID      可独立指定 tokenizer 目录或 ID\n"
         << "  --model-label TEXT          终端显示的模型名称\n"
         << "  --device cpu|cuda           Python reference 执行设备\n"
         << "  --max-new-tokens N          每轮最多生成 token 数\n"
         << "  --max-context-tokens N      聊天模板最大上下文 token 数\n"
         << "  --do-sample                 启用 temperature/top-k/top-p 采样\n"
         << "  --greedy                    强制使用确定性 argmax\n"
         << "  --temperature F             采样温度\n"
         << "  --top-k N                   最高候选数量，0 表示不限\n"
         << "  --top-p F                   nucleus 累积概率阈值\n"
         << "  --repetition-penalty F      已出现 token 的重复惩罚\n"
         << "  --seed N                    采样随机种子\n"
         << "  --system-prompt TEXT        可选 system 消息\n"
         << "  --local-files-only          禁止下载模型\n"
         << "  --enable-thinking           启用 Qwen thinking 模板\n"
         << "  --require-awq               拒绝 dense 模型回退\n"
         << "  --python PATH               Python 解释器\n"
         << "  --worker PATH               Python worker 文件\n"
         << "终端命令: /help, /clear, /exit\n";
}

Options parse_options(int argc, char **argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      print_usage(std::cout, argv[0]);
      std::exit(0);
    } else if (argument == "--python") {
      options.python = require_value(argc, argv, &index);
    } else if (argument == "--worker") {
      options.worker = require_value(argc, argv, &index);
    } else if (argument == "--model") {
      options.model = require_value(argc, argv, &index);
    } else if (argument == "--tokenizer") {
      options.tokenizer = require_value(argc, argv, &index);
    } else if (argument == "--model-label") {
      options.model_label = require_value(argc, argv, &index);
    } else if (argument == "--device") {
      options.device = require_value(argc, argv, &index);
    } else if (argument == "--max-new-tokens") {
      options.max_new_tokens = require_value(argc, argv, &index);
    } else if (argument == "--max-context-tokens") {
      options.max_context_tokens = require_value(argc, argv, &index);
    } else if (argument == "--do-sample") {
      options.do_sample = true;
    } else if (argument == "--greedy") {
      options.do_sample = false;
    } else if (argument == "--temperature") {
      options.temperature = require_value(argc, argv, &index);
    } else if (argument == "--top-k") {
      options.top_k = require_value(argc, argv, &index);
    } else if (argument == "--top-p") {
      options.top_p = require_value(argc, argv, &index);
    } else if (argument == "--repetition-penalty") {
      options.repetition_penalty = require_value(argc, argv, &index);
    } else if (argument == "--repetition-penalty-window") {
      options.repetition_penalty_window = require_value(argc, argv, &index);
    } else if (argument == "--seed") {
      options.seed = require_value(argc, argv, &index);
    } else if (argument == "--system-prompt") {
      options.system_prompt = require_value(argc, argv, &index);
    } else if (argument == "--local-files-only") {
      options.local_files_only = true;
    } else if (argument == "--enable-thinking") {
      options.enable_thinking = true;
    } else if (argument == "--require-awq") {
      options.require_awq = true;
    } else {
      fail("unknown option: " + argument);
    }
  }
  const std::size_t new_tokens =
      parse_size(options.max_new_tokens, "--max-new-tokens");
  const std::size_t context_tokens =
      parse_size(options.max_context_tokens, "--max-context-tokens");
  if (new_tokens < 1 || new_tokens > 4096) {
    fail("--max-new-tokens must be in 1..4096");
  }
  if (context_tokens < 1 || context_tokens > 4096) {
    fail("--max-context-tokens must be in 1..4096");
  }
  if (options.model_label.empty()) {
    fail("--model-label must not be empty");
  }
  if (options.device != "cpu" && options.device != "cuda") {
    fail("--device must be cpu or cuda");
  }
  return options;
}

std::vector<std::string> worker_arguments(const Options &options) {
  std::vector<std::string> result = {
      options.python,
      "-s",
      options.worker,
      "--model",
      options.model,
      "--device",
      options.device,
      "--max-new-tokens",
      options.max_new_tokens,
      "--max-context-tokens",
      options.max_context_tokens,
      "--temperature",
      options.temperature,
      "--top-k",
      options.top_k,
      "--top-p",
      options.top_p,
      "--repetition-penalty",
      options.repetition_penalty,
      "--repetition-penalty-window",
      options.repetition_penalty_window,
      "--seed",
      options.seed,
  };
  if (options.do_sample) {
    result.emplace_back("--do-sample");
  }
  if (!options.system_prompt.empty()) {
    result.emplace_back("--system-prompt");
    result.push_back(options.system_prompt);
  }
  if (!options.tokenizer.empty()) {
    result.emplace_back("--tokenizer");
    result.push_back(options.tokenizer);
  }
  if (options.local_files_only) {
    result.emplace_back("--local-files-only");
  }
  if (options.enable_thinking) {
    result.emplace_back("--enable-thinking");
  }
  if (options.require_awq) {
    result.emplace_back("--require-awq");
  }
  return result;
}

class WorkerProcess {
public:
  explicit WorkerProcess(const Options &options) {
    int parent_to_child[2] = {-1, -1};
    int child_to_parent[2] = {-1, -1};
    if (::pipe(parent_to_child) != 0) {
      fail(system_error("cannot create worker input pipe"));
    }
    if (::pipe(child_to_parent) != 0) {
      ::close(parent_to_child[0]);
      ::close(parent_to_child[1]);
      fail(system_error("cannot create worker output pipe"));
    }
    pid_ = ::fork();
    if (pid_ < 0) {
      const std::string message = system_error("cannot start Qwen worker");
      ::close(parent_to_child[0]);
      ::close(parent_to_child[1]);
      ::close(child_to_parent[0]);
      ::close(child_to_parent[1]);
      fail(message);
    }
    if (pid_ == 0) {
      ::dup2(parent_to_child[0], STDIN_FILENO);
      ::dup2(child_to_parent[1], STDOUT_FILENO);
      ::close(parent_to_child[0]);
      ::close(parent_to_child[1]);
      ::close(child_to_parent[0]);
      ::close(child_to_parent[1]);
      std::vector<std::string> arguments = worker_arguments(options);
      std::vector<char *> pointers;
      pointers.reserve(arguments.size() + 1);
      for (std::string &argument : arguments) {
        pointers.push_back(argument.data());
      }
      pointers.push_back(nullptr);
      ::execvp(pointers[0], pointers.data());
      std::cerr << system_error("cannot execute Qwen worker") << '\n';
      ::_exit(127);
    }
    ::close(parent_to_child[0]);
    ::close(child_to_parent[1]);
    input_ = parent_to_child[1];
    output_ = child_to_parent[0];
  }

  WorkerProcess(const WorkerProcess &) = delete;
  WorkerProcess &operator=(const WorkerProcess &) = delete;

  ~WorkerProcess() { close_process(); }

  void send(const std::string &type, const std::string &payload = {}) const {
    write_frame(input_, type, payload);
  }

  Frame receive() const { return read_frame(output_); }

  void close_process() noexcept {
    if (input_ >= 0) {
      ::close(input_);
      input_ = -1;
    }
    if (output_ >= 0) {
      ::close(output_);
      output_ = -1;
    }
    if (pid_ > 0) {
      int status = 0;
      while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {
      }
      pid_ = -1;
    }
  }

private:
  pid_t pid_ = -1;
  mutable int input_ = -1;
  mutable int output_ = -1;
};

void expect_empty_ack(WorkerProcess &worker, const std::string &expected) {
  const Frame frame = worker.receive();
  if (frame.type == "ERROR") {
    fail("Qwen worker error: " + frame.payload);
  }
  if (frame.type != expected || !frame.payload.empty()) {
    fail("Qwen worker returned " + frame.type + " instead of " + expected);
  }
}

void print_help() {
  std::cout << "输入任意文字开始对话。\n"
            << "  /clear  清除聊天历史\n"
            << "  /help   显示此帮助\n"
            << "  /exit   退出\n";
}

int chat(const Options &options) {
  WorkerProcess worker(options);
  const Frame ready = worker.receive();
  if (ready.type == "ERROR") {
    fail("Qwen worker initialization failed: " + ready.payload);
  }
  if (ready.type != "READY") {
    fail("Qwen worker did not send READY");
  }
  std::cout << options.model_label << " Python 参考对话已就绪（"
            << (options.device == "cuda" ? "CUDA" : "CPU") << "）\n";
  print_help();

  std::string input;
  for (;;) {
    std::cout << "你> " << std::flush;
    if (!std::getline(std::cin, input)) {
      std::cout << '\n';
      worker.send("QUIT");
      expect_empty_ack(worker, "BYE");
      break;
    }
    if (input == "/exit" || input == "/quit") {
      worker.send("QUIT");
      expect_empty_ack(worker, "BYE");
      break;
    }
    if (input == "/help") {
      print_help();
      continue;
    }
    if (input == "/clear") {
      worker.send("CLEAR");
      expect_empty_ack(worker, "CLEARED");
      std::cout << "聊天历史已清除。\n";
      continue;
    }
    if (input.empty()) {
      continue;
    }

    worker.send("CHAT", input);
    std::cout << "Qwen> " << std::flush;
    std::string displayed;
    for (;;) {
      const Frame frame = worker.receive();
      if (frame.type == "TOKEN") {
        std::cout << frame.payload << std::flush;
        displayed += frame.payload;
        continue;
      }
      if (frame.type == "DONE") {
        if (frame.payload.compare(0, displayed.size(), displayed) == 0) {
          std::cout << frame.payload.substr(displayed.size());
        } else if (frame.payload != displayed) {
          std::cout << "\nQwen> " << frame.payload;
        }
        if (frame.payload.empty()) {
          std::cout << "(空响应)";
        }
        std::cout << '\n';
        break;
      }
      if (frame.type == "ERROR") {
        std::cout << "\n[错误] " << frame.payload << '\n';
        break;
      }
      fail("Qwen worker returned unexpected frame " + frame.type);
    }
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  std::signal(SIGPIPE, SIG_IGN);
  try {
    return chat(parse_options(argc, argv));
  } catch (const std::exception &error) {
    std::cerr << "Qwen Python terminal chat failed: " << error.what() << '\n';
    return 1;
  }
}
