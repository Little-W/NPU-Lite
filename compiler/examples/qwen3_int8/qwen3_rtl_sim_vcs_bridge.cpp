#include "qwen3_rtl_sim_protocol.hpp"

#include <svdpi.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

constexpr std::size_t kArenaBytes = 32U * 1024U * 1024U;

int g_socket = -1;
int g_memory_fd = -1;
std::uint8_t *g_memory = nullptr;
qwen3::rtl_sim::Request g_request{};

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

bool valid_word(std::uint64_t address) {
  return (address & 7U) == 0U && address <= kArenaBytes - 8U;
}

} // namespace

extern "C" int qwen3_vcs_bridge_init() {
  const char *socket_path = std::getenv("QWEN3_RTL_SIM_SOCKET");
  const char *memory_path = std::getenv("QWEN3_RTL_SIM_MEMORY");
  if (socket_path == nullptr || memory_path == nullptr) {
    return -1;
  }
  g_memory_fd = ::open(memory_path, O_RDWR | O_CLOEXEC);
  if (g_memory_fd < 0) {
    return -1;
  }
  void *mapping = ::mmap(nullptr, kArenaBytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED, g_memory_fd, 0);
  if (mapping == MAP_FAILED) {
    ::close(g_memory_fd);
    g_memory_fd = -1;
    return -1;
  }
  g_memory = static_cast<std::uint8_t *>(mapping);

  g_socket = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (g_socket < 0) {
    return -1;
  }
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  if (std::strlen(socket_path) >= sizeof(address.sun_path)) {
    return -1;
  }
  std::strcpy(address.sun_path, socket_path);
  if (::connect(g_socket, reinterpret_cast<sockaddr *>(&address),
                sizeof(address)) != 0) {
    return -1;
  }
  return 0;
}

extern "C" int qwen3_vcs_bridge_next(unsigned int *operation,
                                      unsigned long long *address,
                                      unsigned long long *value,
                                      unsigned int *beat_count,
                                      unsigned char *strobe) {
  if (g_socket < 0 || operation == nullptr || address == nullptr ||
      value == nullptr || beat_count == nullptr || strobe == nullptr ||
      !transfer_all(g_socket, &g_request, sizeof(g_request), false) ||
      g_request.magic != qwen3::rtl_sim::kProtocolMagic ||
      g_request.beat_count > qwen3::rtl_sim::kMaxBurstBeats) {
    return -1;
  }
  *operation = g_request.operation;
  *address = g_request.address;
  *value = g_request.value;
  *beat_count = g_request.beat_count;
  *strobe = g_request.strobe;
  return 0;
}

extern "C" unsigned long long qwen3_vcs_bridge_beat(unsigned int index) {
  return index < g_request.beat_count ? g_request.beats[index] : 0U;
}

extern "C" int qwen3_vcs_bridge_complete(int status,
                                          unsigned long long value,
                                          unsigned long long cycles,
                                          unsigned long long memory_reads,
                                          unsigned long long memory_writes,
                                          unsigned long long debug_snapshot) {
  qwen3::rtl_sim::Response response;
  response.status = status;
  response.value = value;
  response.cycles = cycles;
  response.memory_reads = memory_reads;
  response.memory_writes = memory_writes;
  response.debug_snapshot = debug_snapshot;
  return transfer_all(g_socket, &response, sizeof(response), true) ? 0 : -1;
}

extern "C" unsigned long long qwen3_rtl_dpi_read64(
    unsigned long long address) {
  std::uint64_t value = 0;
  if (g_memory != nullptr && valid_word(address)) {
    std::memcpy(&value, g_memory + address, sizeof(value));
  }
  return value;
}

extern "C" void qwen3_rtl_dpi_write64(unsigned long long address,
                                       unsigned long long value,
                                       unsigned char strobe) {
  if (g_memory == nullptr || !valid_word(address)) {
    return;
  }
  for (unsigned int index = 0; index < 8U; ++index) {
    if ((strobe & (1U << index)) != 0U) {
      g_memory[address + index] =
          static_cast<std::uint8_t>(value >> (index * 8U));
    }
  }
}

extern "C" void qwen3_vcs_bridge_finish() {
  if (g_memory != nullptr) {
    ::munmap(g_memory, kArenaBytes);
    g_memory = nullptr;
  }
  if (g_memory_fd >= 0) {
    ::close(g_memory_fd);
    g_memory_fd = -1;
  }
  if (g_socket >= 0) {
    ::close(g_socket);
    g_socket = -1;
  }
}
