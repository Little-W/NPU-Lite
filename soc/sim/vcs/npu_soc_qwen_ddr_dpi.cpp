#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace {

const std::uint8_t *package_data;
std::size_t package_bytes;
std::once_flag package_once;
std::mutex overlay_mutex;
std::unordered_map<std::uint64_t, std::uint64_t> ddr_overlay;
std::atomic<std::uint64_t> ddr_reads{0};
std::string uart_transcript;
std::mutex uart_mutex;
const auto host_start = std::chrono::steady_clock::now();

void map_package()
{
    const char *path = std::getenv("NPU_SOC_QWEN_PACKAGE");
    if (path == nullptr || *path == '\0') {
        throw std::runtime_error("NPU_SOC_QWEN_PACKAGE is not set");
    }
    const int descriptor = ::open(path, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) {
        throw std::runtime_error("cannot open Qwen package");
    }
    struct stat status {};
    if (::fstat(descriptor, &status) != 0 || status.st_size <= 0) {
        ::close(descriptor);
        throw std::runtime_error("cannot inspect Qwen package");
    }
    package_bytes = static_cast<std::size_t>(status.st_size);
    void *mapping = ::mmap(nullptr, package_bytes, PROT_READ, MAP_PRIVATE,
                           descriptor, 0);
    ::close(descriptor);
    if (mapping == MAP_FAILED) {
        throw std::runtime_error("cannot mmap Qwen package");
    }
    package_data = static_cast<const std::uint8_t *>(mapping);
    ddr_overlay.reserve(1U << 20U);
}

void ensure_package()
{
    try {
        std::call_once(package_once, map_package);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "VCS_SOC_QWEN_CHAT_SETUP_FAIL %s\n",
                     error.what());
        std::fflush(stderr);
        std::abort();
    }
}

bool transcript_ends_with(const char *marker)
{
    const std::size_t marker_bytes = std::strlen(marker);
    return uart_transcript.size() >= marker_bytes &&
           uart_transcript.compare(uart_transcript.size() - marker_bytes,
                                   marker_bytes, marker) == 0;
}

}  // namespace

extern "C" unsigned long long npu_soc_ddr_read_word(
    unsigned long long byte_offset)
{
    ensure_package();
    ddr_reads.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(overlay_mutex);
        const auto stored = ddr_overlay.find(byte_offset);
        if (stored != ddr_overlay.end()) {
            return stored->second;
        }
    }
    std::uint64_t value = 0;
    if (byte_offset < package_bytes) {
        const std::size_t remaining = package_bytes - byte_offset;
        std::memcpy(&value, package_data + byte_offset,
                    remaining < sizeof(value) ? remaining : sizeof(value));
    }
    return value;
}

extern "C" void npu_soc_ddr_write_word(unsigned long long byte_offset,
                                          unsigned long long data)
{
    ensure_package();
    std::lock_guard<std::mutex> lock(overlay_mutex);
    ddr_overlay[byte_offset] = data;
}

extern "C" unsigned long long npu_soc_ddr_read_count()
{
    return ddr_reads.load(std::memory_order_relaxed);
}

extern "C" unsigned long long npu_soc_host_milliseconds()
{
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - host_start).count());
}

extern "C" int npu_soc_uart_byte(unsigned int value)
{
    const char character = static_cast<char>(value & 0xffU);
    std::lock_guard<std::mutex> lock(uart_mutex);
    uart_transcript.push_back(character);
    std::fputc(static_cast<unsigned char>(character), stdout);
    if (character == '\n') {
        std::fflush(stdout);
    }
    if (transcript_ends_with("SOC_QWEN_CHAT_PASS\n")) {
        return 1;
    }
    if (uart_transcript.find("SOC_QWEN_CHAT_FAIL:") != std::string::npos) {
        return -1;
    }
    return 0;
}

__attribute__((destructor)) static void unmap_package()
{
    if (package_data != nullptr) {
        ::munmap(const_cast<std::uint8_t *>(package_data), package_bytes);
        package_data = nullptr;
    }
}
