#include "qwen3_rtl_sim_protocol.hpp"

#ifdef __cplusplus
#define _Static_assert static_assert
#endif
#include "npu_driver.h"
#include "npu_tvm_runtime.h"
#ifdef __cplusplus
#undef _Static_assert
#endif

#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kArenaBytes = 32U * 1024U * 1024U;
constexpr std::uint32_t kDefaultTaskPollLimit = 1000000U;
constexpr std::uint32_t kControlPollLimit = 100000000U;
constexpr std::uint32_t kCtlArg0 = 0x020020U;
constexpr std::uint32_t kCtlArg1 = 0x020028U;
constexpr std::uint32_t kCtlStart = 0x020030U;
constexpr std::uint32_t kCtlStatus = 0x020038U;
constexpr std::uint32_t kCtlResult = 0x020040U;

class RtlPlatform;
RtlPlatform *g_platform = nullptr;
std::string g_last_error;

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

bool transfer_all(int descriptor, void *data, std::size_t bytes, bool write) {
  std::uint8_t *cursor = static_cast<std::uint8_t *>(data);
  while (bytes != 0U) {
    const ssize_t count =
        write ? ::send(descriptor, cursor, bytes, MSG_NOSIGNAL)
              : ::recv(descriptor, cursor, bytes, 0);
    if (count > 0) {
      cursor += count;
      bytes -= static_cast<std::size_t>(count);
    } else if (count < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

class RtlPlatform {
public:
  RtlPlatform()
      : trace_enabled_(std::getenv("QWEN3_RTL_SIM_TRACE") != nullptr) {
    try {
      start_simulator();

      npu_drv_platform_ops_t operations{};
      operations.context = this;
      operations.mmio_read64 = callback_mmio_read64;
      operations.mmio_write64 = callback_mmio_write64;
      operations.submit_fixed_burst = callback_submit_fixed_burst;
      operations.submit_response = callback_submit_response;
      operations.control_request = callback_control_request;
      operations.write_barrier = callback_barrier;
      operations.read_barrier = callback_barrier;
      operations.cache_clean = callback_cache_clean;
      operations.cache_invalidate = callback_cache_invalidate;
      operations.relax = callback_relax;
      if (npu_drv_init(&driver_, &operations) != NPU_DRV_OK) {
        fail("cannot initialize the VCS RTL simulation driver");
      }

      npu_tvm_runtime_platform_t runtime{};
      runtime.driver = &driver_;
      runtime.context = this;
      runtime.arena_alloc = callback_arena_alloc;
      runtime.arena_free = callback_arena_free;
      runtime.lock = callback_lock;
      runtime.unlock = callback_unlock;
      runtime.task_poll_limit = task_poll_limit();
      runtime.fence_max_cycles = 1000000U;
      if (npu_tvm_runtime_register_platform(&runtime) != NPU_DRV_OK) {
        fail("cannot register the VCS RTL simulation runtime platform");
      }
      registered_ = true;
    } catch (...) {
      stop_simulator();
      throw;
    }
  }

  ~RtlPlatform() {
    if (registered_) {
      npu_tvm_runtime_unregister_platform();
    }
    stop_simulator();
  }

  RtlPlatform(const RtlPlatform &) = delete;
  RtlPlatform &operator=(const RtlPlatform &) = delete;

  std::uint64_t cycles() const { return cycles_; }
  std::uint64_t simulation_nanoseconds() const {
    return simulation_nanoseconds_;
  }
  std::uint64_t memory_reads() const { return memory_reads_; }
  std::uint64_t memory_writes() const { return memory_writes_; }
  std::uint64_t exchanges() const { return exchanges_; }
  std::uint64_t last_query() const { return last_query_; }
  std::uint64_t last_query_argument() const { return last_query_argument_; }
  std::uint64_t last_query_snapshot() const { return debug_snapshot_; }
  std::uint64_t last_task_error() const { return last_task_error_; }
  std::uint64_t last_submit_error() const { return last_submit_error_; }
  bool protocol_error() const { return (debug_snapshot_ & (1U << 18U)) != 0U; }
  std::uint64_t profile(std::uint32_t selector) {
    qwen3::rtl_sim::Request request;
    request.operation = static_cast<std::uint32_t>(qwen3::rtl_sim::Operation::kProfile);
    request.address = selector;
    return exchange(request).value;
  }

private:
  static unsigned int simulation_threads() {
    const char *encoded = std::getenv("QWEN3_RTL_SIM_THREADS");
    if (encoded == nullptr || encoded[0] == '\0') {
      return 0U;
    }
    unsigned int value = 0U;
    for (const char *digit = encoded; *digit != '\0'; ++digit) {
      if (*digit < '0' || *digit > '9' || value > 1024U) {
        fail("QWEN3_RTL_SIM_THREADS must be an integer in 0..1024");
      }
      value = value * 10U + static_cast<unsigned int>(*digit - '0');
    }
    if (value > 1024U) {
      fail("QWEN3_RTL_SIM_THREADS must be an integer in 0..1024");
    }
    return value;
  }

  static std::uint32_t task_poll_limit() {
    const char *encoded = std::getenv("QWEN3_RTL_SIM_TASK_POLL_LIMIT");
    if (encoded == nullptr || encoded[0] == '\0') {
      return kDefaultTaskPollLimit;
    }
    char *end = nullptr;
    const unsigned long value = std::strtoul(encoded, &end, 10);
    if (end == encoded || *end != '\0' || value == 0U ||
        value > 100000000U) {
      fail("QWEN3_RTL_SIM_TASK_POLL_LIMIT must be in 1..100000000");
    }
    return static_cast<std::uint32_t>(value);
  }

  static std::string default_simulator_path() {
    char executable[4096];
    const ssize_t count =
        ::readlink("/proc/self/exe", executable, sizeof(executable) - 1U);
    if (count <= 0) {
      fail("cannot locate the qwen3_chat executable");
    }
    executable[count] = '\0';
    std::string path(executable);
    const std::size_t separator = path.find_last_of('/');
    if (separator == std::string::npos) {
      fail("qwen3_chat executable path has no parent directory");
    }
    return path.substr(0, separator + 1U) +
           (simulation_threads() == 0U ? "qwen3_rtl_simv" : "qwen3_rtl_simv_fgp");
  }

  static std::string simulator_path() {
    const char *configured = std::getenv("QWEN3_RTL_SIMV");
    const std::string requested =
        configured == nullptr || configured[0] == '\0'
            ? default_simulator_path()
            : configured;
    char resolved[4096];
    if (::realpath(requested.c_str(), resolved) == nullptr ||
        ::access(resolved, X_OK) != 0) {
      fail("cannot locate an executable VCS RTL simulator at " + requested);
    }
    return resolved;
  }

  static std::string parent_directory(const std::string &path) {
    const std::size_t separator = path.find_last_of('/');
    if (separator == std::string::npos) {
      fail("VCS RTL simulator path has no parent directory");
    }
    return separator == 0U ? "/" : path.substr(0, separator);
  }

  static std::string child_exit_description(int status) {
    if (WIFEXITED(status)) {
      return "exit status " + std::to_string(WEXITSTATUS(status));
    }
    if (WIFSIGNALED(status)) {
      return "signal " + std::to_string(WTERMSIG(status));
    }
    return "unknown status";
  }

  void start_simulator() {
    const unsigned int threads = simulation_threads();
    // Explicit socket/core allocation avoids rejecting an otherwise idle host
    // because the preceding model import briefly loaded every core.
    const std::string thread_option =
        "-fgp=single_socket_mode,num_cores:" + std::to_string(threads + 1U);
    const std::string simulator = simulator_path();
    const std::string directory_template =
        parent_directory(simulator) + "/rtl_sim_runtime_XXXXXX";
    std::vector<char> mutable_template(directory_template.begin(),
                                       directory_template.end());
    mutable_template.push_back('\0');
    char *directory = ::mkdtemp(mutable_template.data());
    if (directory == nullptr) {
      fail("cannot create the VCS RTL simulation workspace");
    }
    temporary_directory_ = directory;
    socket_path_ = temporary_directory_ + "/control.sock";
    memory_path_ = temporary_directory_ + "/memory.bin";

    memory_fd_ = ::open(memory_path_.c_str(),
                        O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (memory_fd_ < 0 || ::ftruncate(memory_fd_, kArenaBytes) != 0) {
      fail("cannot create the shared VCS DMA arena");
    }
    void *mapping = ::mmap(nullptr, kArenaBytes, PROT_READ | PROT_WRITE,
                           MAP_SHARED, memory_fd_, 0);
    if (mapping == MAP_FAILED) {
      fail("cannot map the shared VCS DMA arena");
    }
    arena_ = static_cast<std::uint8_t *>(mapping);
    std::memset(arena_, 0, kArenaBytes);

    server_socket_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (server_socket_ < 0) {
      fail("cannot create the VCS RTL simulation control socket");
    }
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (socket_path_.size() >= sizeof(address.sun_path)) {
      fail("VCS RTL simulation control socket path is too long");
    }
    std::strcpy(address.sun_path, socket_path_.c_str());
    if (::bind(server_socket_, reinterpret_cast<sockaddr *>(&address),
               sizeof(address)) != 0 ||
        ::listen(server_socket_, 1) != 0) {
      fail("cannot listen on the VCS RTL simulation control socket");
    }

    const char *configured_container =
        std::getenv("QWEN3_RTL_SIM_LXC_CONTAINER");
    const std::string container =
        configured_container == nullptr || configured_container[0] == '\0'
            ? "almalinux8"
            : configured_container;
    const char *configured_user = std::getenv("QWEN3_RTL_SIM_LXC_USER");
    const std::string user =
        configured_user == nullptr || configured_user[0] == '\0'
            ? "yusen"
            : configured_user;
    const std::string socket_environment =
        "QWEN3_RTL_SIM_SOCKET=" + socket_path_;
    const std::string memory_environment =
        "QWEN3_RTL_SIM_MEMORY=" + memory_path_;
    terminal_state_valid_ =
        ::isatty(STDIN_FILENO) != 0 &&
        ::tcgetattr(STDIN_FILENO, &terminal_state_) == 0;
    child_pid_ = ::fork();
    if (child_pid_ < 0) {
      fail("cannot start the VCS RTL simulator process");
    }
    if (child_pid_ == 0) {
      ::close(server_socket_);
      (void)::chdir(temporary_directory_.c_str());
      const int null_fd = ::open("/dev/null", O_RDWR);
      if (null_fd < 0 || ::dup2(null_fd, STDIN_FILENO) < 0) {
        _exit(127);
      }
      if (std::getenv("QWEN3_RTL_SIM_VERBOSE") == nullptr &&
          (::dup2(null_fd, STDOUT_FILENO) < 0 ||
           ::dup2(null_fd, STDERR_FILENO) < 0)) {
        _exit(127);
      }
      if (null_fd > STDERR_FILENO) {
        ::close(null_fd);
      }
      ::execl("/usr/bin/sudo", "sudo", "/usr/bin/lxc-attach", "-n",
              container.c_str(), "--clear-env", "--set-var",
              socket_environment.c_str(), "--set-var",
              memory_environment.c_str(), "--", "/usr/sbin/runuser", "-u",
              user.c_str(), "--", simulator.c_str(), "+vcs+lic+wait",
              "+vcs+initreg+0", threads == 0U ? nullptr : thread_option.c_str(),
              static_cast<char *>(nullptr));
      _exit(127);
    }

    pollfd descriptor{};
    descriptor.fd = server_socket_;
    descriptor.events = POLLIN;
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    while (Clock::now() < deadline) {
      const int poll_result = ::poll(&descriptor, 1, 100);
      if (poll_result > 0 && (descriptor.revents & POLLIN) != 0) {
        break;
      }
      if (poll_result < 0 && errno != EINTR) {
        fail("cannot wait for the VCS RTL simulation control connection");
      }
      int status = 0;
      const pid_t result = ::waitpid(child_pid_, &status, WNOHANG);
      if (result == child_pid_) {
        child_pid_ = -1;
        fail("VCS RTL simulator exited before connecting (" +
             child_exit_description(status) + ")");
      }
      if (result < 0 && errno != EINTR) {
        fail("cannot monitor the VCS RTL simulator process");
      }
    }
    if ((descriptor.revents & POLLIN) == 0) {
      fail("VCS RTL simulator did not connect within 60 seconds");
    }
    control_socket_ =
        ::accept4(server_socket_, nullptr, nullptr, SOCK_CLOEXEC);
    if (control_socket_ < 0) {
      fail("cannot accept the VCS RTL simulation control connection");
    }
    restore_terminal();
  }

  void restore_terminal() noexcept {
    if (terminal_state_valid_) {
      (void)::tcsetattr(STDIN_FILENO, TCSANOW, &terminal_state_);
    }
  }

  void stop_simulator() noexcept {
    if (control_socket_ >= 0) {
      try {
        qwen3::rtl_sim::Request request;
        request.operation = static_cast<std::uint32_t>(
            qwen3::rtl_sim::Operation::kExit);
        (void)exchange(request);
      } catch (...) {
      }
      ::close(control_socket_);
      control_socket_ = -1;
    }
    if (server_socket_ >= 0) {
      ::close(server_socket_);
      server_socket_ = -1;
    }
    if (child_pid_ > 0) {
      int status = 0;
      pid_t result = 0;
      for (unsigned int attempt = 0; attempt < 100U && result == 0;
           ++attempt) {
        do {
          result = ::waitpid(child_pid_, &status, WNOHANG);
        } while (result < 0 && errno == EINTR);
        if (result == 0) {
          (void)::usleep(10000U);
        }
      }
      if (result == 0) {
        (void)::kill(child_pid_, SIGTERM);
        do {
          result = ::waitpid(child_pid_, &status, 0);
        } while (result < 0 && errno == EINTR);
      }
      child_pid_ = -1;
    }
    if (arena_ != nullptr) {
      ::munmap(arena_, kArenaBytes);
      arena_ = nullptr;
    }
    if (memory_fd_ >= 0) {
      ::close(memory_fd_);
      memory_fd_ = -1;
    }
    if (!socket_path_.empty()) {
      (void)::unlink(socket_path_.c_str());
    }
    if (!memory_path_.empty()) {
      (void)::unlink(memory_path_.c_str());
    }
    if (!temporary_directory_.empty()) {
      const std::string ucli_key = temporary_directory_ + "/ucli.key";
      (void)::unlink(ucli_key.c_str());
      (void)::rmdir(temporary_directory_.c_str());
    }
    restore_terminal();
  }

  qwen3::rtl_sim::Response exchange(qwen3::rtl_sim::Request &request) {
    if (control_socket_ < 0) {
      fail("VCS RTL simulation control channel is closed");
    }
    const auto start = Clock::now();
    qwen3::rtl_sim::Response response;
    ++exchanges_;
    const bool transferred =
        transfer_all(control_socket_, &request, sizeof(request), true) &&
        transfer_all(control_socket_, &response, sizeof(response), false);
    simulation_nanoseconds_ += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
            .count());
    if (!transferred || response.magic != qwen3::rtl_sim::kProtocolMagic) {
      fail("VCS RTL simulation control channel failed");
    }
    if (trace_enabled_) {
      std::fprintf(
          stderr,
          "rtl_sim op=%u addr=0x%llx value=0x%llx beats=%u "
          "status=%d result=0x%llx cycles=%llu snapshot=0x%llx\n",
          request.operation,
          static_cast<unsigned long long>(request.address),
          static_cast<unsigned long long>(request.value), request.beat_count,
          response.status, static_cast<unsigned long long>(response.value),
          static_cast<unsigned long long>(response.cycles),
          static_cast<unsigned long long>(response.debug_snapshot));
    }
    cycles_ = response.cycles;
    memory_reads_ = response.memory_reads;
    memory_writes_ = response.memory_writes;
    debug_snapshot_ = response.debug_snapshot;
    if (response.status != 0) {
      fail("VCS RTL AXI transaction failed: operation=" +
           std::to_string(request.operation) +
           ", address=" + std::to_string(request.address) +
           ", value=" + std::to_string(request.value) +
           ", response_status=" + std::to_string(response.status) +
           ", debug_snapshot=" +
           std::to_string(response.debug_snapshot));
    }
    return response;
  }

  std::uint64_t read64(std::uint32_t address) {
    qwen3::rtl_sim::Request request;
    request.operation =
        static_cast<std::uint32_t>(qwen3::rtl_sim::Operation::kRead64);
    request.address = address;
    return exchange(request).value;
  }

  void write64(std::uint32_t address, std::uint64_t value) {
    qwen3::rtl_sim::Request request;
    request.operation =
        static_cast<std::uint32_t>(qwen3::rtl_sim::Operation::kWrite64);
    request.address = address;
    request.value = value;
    request.strobe = NPU_DRV_FULL_WSTRB;
    (void)exchange(request);
  }

  void submit_fixed_burst(std::uint32_t address,
                          const std::uint64_t *beats,
                          std::size_t beat_count) {
    if (beats == nullptr || beat_count < 2U ||
        beat_count > qwen3::rtl_sim::kMaxBurstBeats ||
        (beat_count & 1U) != 0U) {
      fail("invalid VCS RTL command burst");
    }
    qwen3::rtl_sim::Request request;
    request.operation = static_cast<std::uint32_t>(
        qwen3::rtl_sim::Operation::kFixedBurst);
    request.address = address;
    request.beat_count = static_cast<std::uint32_t>(beat_count);
    std::memcpy(request.beats, beats, beat_count * sizeof(*beats));
    (void)exchange(request);
  }

  void tick() {
    qwen3::rtl_sim::Request request;
    request.operation =
        static_cast<std::uint32_t>(qwen3::rtl_sim::Operation::kTick);
    (void)exchange(request);
  }

  void control_request(std::uint8_t operation, std::uint64_t argument0,
                       std::uint64_t argument1, std::uint64_t *result) {
    if (result == nullptr || operation < NPU_DRV_CTL_WAIT ||
        operation > NPU_DRV_CTL_FENCE) {
      fail("invalid VCS RTL control request");
    }
    const char *batch_control = std::getenv("QWEN3_RTL_SIM_BATCH_CONTROL");
    if (batch_control == nullptr || std::strcmp(batch_control, "0") != 0) {
      qwen3::rtl_sim::Request request;
      request.operation = static_cast<std::uint32_t>(
          qwen3::rtl_sim::Operation::kControl);
      request.address = operation;
      request.value = argument0;
      request.beat_count = 2;
      request.beats[0] = argument1;
      request.beats[1] = kControlPollLimit;
      *result = exchange(request).value;
      record_query(operation, argument0, argument1, *result);
      return;
    }
    write64(kCtlArg0, argument0);
    write64(kCtlArg1, argument1);
    write64(kCtlStart, operation);
    for (std::uint32_t poll = 0; poll < kControlPollLimit; ++poll) {
      const std::uint64_t status = read64(kCtlStatus);
      if ((status & 2U) != 0U) {
        if (((status >> 8U) & 0xffU) != 0U) {
          fail("VCS RTL control request returned a failure status");
        }
        *result = read64(kCtlResult);
        record_query(operation, argument0, argument1, *result);
        return;
      }
      tick();
    }
    fail("VCS RTL control request timed out");
  }

  void record_query(std::uint8_t operation, std::uint64_t argument0,
                    std::uint64_t argument1, std::uint64_t result) {
    if (operation == NPU_DRV_CTL_QUERY) {
      last_query_ = result;
      last_query_argument_ = argument0 | (argument1 << 32U);
      if (argument1 == NPU_DRV_QUERY_STATUS &&
          (result & 0x0fU) == NPU_DRV_TASK_TERMINAL &&
          ((result >> 4U) & 0xffU) != 0U) {
        last_task_error_ = result;
      }
    }
  }

  static RtlPlatform &instance(void *context) {
    if (context == nullptr) {
      fail("VCS RTL platform context is null");
    }
    return *static_cast<RtlPlatform *>(context);
  }

  template <typename Function> static int guard(Function function) {
    try {
      function();
      return 0;
    } catch (const std::exception &error) {
      if (g_last_error.empty()) {
        g_last_error = error.what();
      }
      return -1;
    }
  }

  static int callback_mmio_read64(void *context, std::uint32_t offset,
                                  std::uint64_t *value) {
    return guard([&]() {
      if (value == nullptr) {
        fail("VCS RTL MMIO read destination is null");
      }
      *value = instance(context).read64(offset);
    });
  }

  static int callback_mmio_write64(void *context, std::uint32_t offset,
                                   std::uint64_t value,
                                   std::uint8_t strobe) {
    return guard([&]() {
      if (strobe != NPU_DRV_FULL_WSTRB) {
        fail("VCS RTL MMIO write requires a full strobe");
      }
      instance(context).write64(offset, value);
    });
  }

  static int callback_submit_fixed_burst(void *context,
                                         std::uint32_t offset,
                                         const std::uint64_t *beats,
                                         std::size_t beat_count) {
    return guard([&]() {
      instance(context).submit_fixed_burst(offset, beats, beat_count);
    });
  }

  static int callback_submit_response(void *context, std::uint64_t *value) {
    const int result =
        callback_mmio_read64(context, NPU_DRV_CMD_RSP_FIFO, value);
    if (result == 0 && value != nullptr && ((*value >> 12U) & 0xffU) != 0U) {
      instance(context).last_submit_error_ = *value;
    }
    return result;
  }

  static int callback_control_request(void *context, std::uint8_t operation,
                                      std::uint64_t argument0,
                                      std::uint64_t argument1,
                                      std::uint64_t *result) {
    return guard([&]() {
      instance(context).control_request(operation, argument0, argument1,
                                        result);
    });
  }

  static void callback_barrier(void *) {}
  static void callback_cache_clean(void *, const void *, std::size_t) {}
  static void callback_cache_invalidate(void *, void *, std::size_t) {}

  static void callback_relax(void *context) {
    try {
      instance(context).tick();
    } catch (const std::exception &error) {
      if (g_last_error.empty()) {
        g_last_error = error.what();
      }
    }
  }

  static int callback_arena_alloc(void *context, std::size_t minimum_bytes,
                                  std::size_t alignment,
                                  npu_tvm_dma_arena_t *arena) {
    return guard([&]() {
      RtlPlatform &platform = instance(context);
      if (arena == nullptr || platform.arena_in_use_ || minimum_bytes == 0U ||
          minimum_bytes > kArenaBytes ||
          alignment != NPU_TVM_RUNTIME_ARENA_ALIGNMENT) {
        fail("VCS RTL DMA arena allocation request is invalid");
      }
      platform.arena_in_use_ = true;
      arena->cpu_address = platform.arena_;
      arena->physical_address = 0U;
      arena->bytes = kArenaBytes;
      arena->allocation = &platform;
    });
  }

  static void callback_arena_free(void *context,
                                  npu_tvm_dma_arena_t *arena) {
    try {
      RtlPlatform &platform = instance(context);
      if (arena != nullptr && arena->allocation == &platform) {
        platform.arena_in_use_ = false;
      }
    } catch (const std::exception &error) {
      if (g_last_error.empty()) {
        g_last_error = error.what();
      }
    }
  }

  static int callback_lock(void *context) {
    return guard([&]() {
      RtlPlatform &platform = instance(context);
      if (platform.locked_) {
        fail("VCS RTL runtime lock is already held");
      }
      platform.locked_ = true;
    });
  }

  static void callback_unlock(void *context) {
    try {
      instance(context).locked_ = false;
    } catch (const std::exception &error) {
      if (g_last_error.empty()) {
        g_last_error = error.what();
      }
    }
  }

  std::string temporary_directory_;
  std::string socket_path_;
  std::string memory_path_;
  int server_socket_ = -1;
  int control_socket_ = -1;
  int memory_fd_ = -1;
  pid_t child_pid_ = -1;
  std::uint8_t *arena_ = nullptr;
  npu_driver_t driver_{};
  std::uint64_t cycles_ = 0;
  std::uint64_t simulation_nanoseconds_ = 0;
  std::uint64_t exchanges_ = 0;
  std::uint64_t memory_reads_ = 0;
  std::uint64_t memory_writes_ = 0;
  std::uint64_t debug_snapshot_ = 0;
  std::uint64_t last_query_ = 0;
  std::uint64_t last_query_argument_ = 0;
  std::uint64_t last_task_error_ = 0;
  std::uint64_t last_submit_error_ = 0;
  bool arena_in_use_ = false;
  bool locked_ = false;
  bool registered_ = false;
  bool trace_enabled_ = false;
  bool terminal_state_valid_ = false;
  termios terminal_state_{};
};

} // namespace

extern "C" int qwen3_rtl_sim_platform_init() {
  try {
    if (g_platform != nullptr) {
      fail("VCS RTL simulation platform is already initialized");
    }
    g_last_error.clear();
    g_platform = new RtlPlatform();
    return 0;
  } catch (const std::exception &error) {
    g_last_error = error.what();
    delete g_platform;
    g_platform = nullptr;
    return -1;
  }
}

extern "C" void qwen3_rtl_sim_platform_shutdown() {
  delete g_platform;
  g_platform = nullptr;
}

extern "C" std::uint64_t qwen3_rtl_sim_cycles() {
  return g_platform == nullptr ? 0U : g_platform->cycles();
}

extern "C" std::uint64_t qwen3_rtl_sim_eval_nanoseconds() {
  return g_platform == nullptr ? 0U : g_platform->simulation_nanoseconds();
}

extern "C" std::uint64_t qwen3_rtl_sim_memory_reads() {
  return g_platform == nullptr ? 0U : g_platform->memory_reads();
}

extern "C" std::uint64_t qwen3_rtl_sim_memory_writes() {
  return g_platform == nullptr ? 0U : g_platform->memory_writes();
}

extern "C" std::uint64_t qwen3_rtl_sim_exchanges() {
  return g_platform == nullptr ? 0U : g_platform->exchanges();
}

extern "C" std::uint64_t qwen3_rtl_sim_profile(std::uint32_t selector) {
  try {
    return g_platform == nullptr ? 0U : g_platform->profile(selector);
  } catch (const std::exception &error) {
    g_last_error = error.what();
    return 0U;
  }
}

extern "C" std::uint64_t qwen3_rtl_sim_last_query() {
  return g_platform == nullptr ? 0U : g_platform->last_query();
}

extern "C" std::uint64_t qwen3_rtl_sim_last_query_argument() {
  return g_platform == nullptr ? 0U : g_platform->last_query_argument();
}

extern "C" std::uint64_t qwen3_rtl_sim_last_query_snapshot() {
  return g_platform == nullptr ? 0U : g_platform->last_query_snapshot();
}

extern "C" std::uint64_t qwen3_rtl_sim_last_task_error() {
  return g_platform == nullptr ? 0U : g_platform->last_task_error();
}

extern "C" std::uint64_t qwen3_rtl_sim_last_submit_error() {
  return g_platform == nullptr ? 0U : g_platform->last_submit_error();
}

extern "C" int qwen3_rtl_sim_protocol_error() {
  return g_platform != nullptr && g_platform->protocol_error() ? 1 : 0;
}

extern "C" const char *qwen3_rtl_sim_last_error() {
  return g_last_error.c_str();
}
