#include "Vtb_npu_rv64_soc_chat.h"
#include "verilated.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unordered_map>
#include <unistd.h>

#ifndef NPU_SOC_VERILATOR_THREADS
#define NPU_SOC_VERILATOR_THREADS 1
#endif

namespace {

constexpr std::uint64_t kDefaultMaxCycles = 1000000000000ULL;
constexpr std::uint64_t kDefaultProgressCycles = 10000000ULL;
constexpr std::uint64_t kUartBitCycles = 8;
const std::uint8_t *package_data;
std::size_t package_bytes;
std::uint64_t ddr_reads;
std::unordered_map<std::uint64_t, std::uint64_t> ddr_overlay;

class UartDecoder {
public:
    void observe(std::uint64_t cycle, bool level)
    {
        if (state_ == State::Idle) {
            if (previous_ && !level) {
                state_ = State::Data;
                next_sample_ = cycle + kUartBitCycles + kUartBitCycles / 2;
                bit_ = 0;
                value_ = 0;
            }
        } else if (cycle >= next_sample_) {
            if (state_ == State::Data) {
                if (level) value_ |= 1u << bit_;
                ++bit_;
                next_sample_ += kUartBitCycles;
                if (bit_ == 8) state_ = State::Stop;
            } else {
                if (!level) framing_error_ = true;
                const char character = static_cast<char>(value_);
                transcript_.push_back(character);
                std::cout.put(character);
                if (character == '\n') std::cout.flush();
                state_ = State::Idle;
            }
        }
        previous_ = level;
    }

    bool passed() const
    {
        return transcript_.find("SOC_QWEN_CHAT_PASS\n") != std::string::npos;
    }

    bool failed() const
    {
        return framing_error_ ||
            transcript_.find("SOC_QWEN_CHAT_FAIL:") != std::string::npos;
    }

    std::uint64_t token_count() const
    {
        const std::string marker = "SOC_QWEN_CHAT_PERF:tokens=";
        const auto position = transcript_.find(marker);
        if (position == std::string::npos) return 0;
        const char *begin = transcript_.c_str() + position + marker.size();
        return std::strtoull(begin, nullptr, 10);
    }

    const std::string &transcript() const { return transcript_; }

private:
    enum class State { Idle, Data, Stop };
    State state_ = State::Idle;
    bool previous_ = true;
    bool framing_error_ = false;
    std::uint64_t next_sample_ = 0;
    unsigned int bit_ = 0;
    unsigned int value_ = 0;
    std::string transcript_;
};

void map_package()
{
    const char *path = std::getenv("NPU_SOC_QWEN_PACKAGE");
    if (path == nullptr || *path == '\0') {
        throw std::runtime_error("NPU_SOC_QWEN_PACKAGE is not set");
    }
    const int descriptor = ::open(path, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) throw std::runtime_error("cannot open Qwen package");
    struct stat status {};
    if (::fstat(descriptor, &status) != 0 || status.st_size <= 0) {
        ::close(descriptor);
        throw std::runtime_error("cannot inspect Qwen package");
    }
    package_bytes = static_cast<std::size_t>(status.st_size);
    void *mapping = ::mmap(nullptr, package_bytes, PROT_READ, MAP_PRIVATE,
                           descriptor, 0);
    ::close(descriptor);
    if (mapping == MAP_FAILED) throw std::runtime_error("cannot mmap Qwen package");
    package_data = static_cast<const std::uint8_t *>(mapping);
}

std::uint64_t max_cycles_from_environment()
{
    const char *raw = std::getenv("NPU_SOC_MAX_CYCLES");
    if (raw == nullptr || *raw == '\0') return kDefaultMaxCycles;
    char *end = nullptr;
    const auto value = std::strtoull(raw, &end, 0);
    return end != raw && *end == '\0' && value != 0 ? value : kDefaultMaxCycles;
}

std::uint64_t progress_cycles_from_environment()
{
    const char *raw = std::getenv("NPU_SOC_PROGRESS_CYCLES");
    if (raw == nullptr || *raw == '\0') return kDefaultProgressCycles;
    char *end = nullptr;
    const auto value = std::strtoull(raw, &end, 0);
    return end != raw && *end == '\0' ? value : kDefaultProgressCycles;
}

}  // namespace

extern "C" unsigned long long npu_soc_ddr_read_word(
    unsigned long long byte_offset)
{
    ++ddr_reads;
    const auto stored = ddr_overlay.find(byte_offset);
    if (stored != ddr_overlay.end()) return stored->second;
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
    ddr_overlay[byte_offset] = data;
}

int main(int argc, char **argv)
{
    try {
        map_package();
    } catch (const std::exception &error) {
        std::cerr << "VERILATOR_SOC_QWEN_CHAT_SETUP_FAIL "
                  << error.what() << '\n';
        return 1;
    }

    VerilatedContext context;
    context.commandArgs(argc, argv);
    context.threads(NPU_SOC_VERILATOR_THREADS);
    Vtb_npu_rv64_soc_chat top{&context};
    UartDecoder uart;
    const std::uint64_t max_cycles = max_cycles_from_environment();
    const std::uint64_t progress_cycles = progress_cycles_from_environment();
    const auto wall_start = std::chrono::steady_clock::now();
    const auto advance_half_cycle = [&]() {
        for (unsigned int ns = 0; ns < 5; ++ns) {
            context.timeInc(1000);
            top.eval();
        }
    };

    top.clk_i = 0;
    top.reset_n_i = 0;
    top.eval();
    for (std::uint64_t cycle = 0; cycle < max_cycles; ++cycle) {
        top.clk_i = 0;
        if (cycle == 100) top.reset_n_i = 1;
        top.eval();
        advance_half_cycle();
        top.clk_i = 1;
        top.eval();
        advance_half_cycle();
        if (top.reset_n_i) uart.observe(cycle, top.uart0_txd_o != 0);
        if (progress_cycles != 0 && cycle != 0 &&
            cycle % progress_cycles == 0) {
            const double wall_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall_start).count();
            std::cout << std::fixed << std::setprecision(3)
                      << "VERILATOR_SOC_QWEN_CHAT_PROGRESS sim_cycles=" << cycle
                      << " host_wall_seconds=" << wall_seconds
                      << " accepted=" << top.npu_command_accept_count_o
                      << " dma_done=" << top.npu_dma_done_count_o
                      << " matrix_done=" << top.npu_matrix_done_count_o
                      << " complex_done=" << top.npu_complex_done_count_o
                      << " pc=0x" << std::hex << top.cpu_if_pc_o << std::dec
                      << '\n' << std::flush;
        }
        if (uart.passed()) {
            const double wall_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall_start).count();
            const auto tokens = uart.token_count();
            std::cout << std::fixed << std::setprecision(6)
                      << "VERILATOR_SOC_QWEN_CHAT_PASS sim_cycles=" << cycle
                      << " host_wall_seconds=" << wall_seconds
                      << " host_token_per_s="
                      << (wall_seconds == 0.0 ? 0.0 : tokens / wall_seconds)
                      << " ddr_reads=" << ddr_reads
                      << " accepted=" << top.npu_command_accept_count_o
                      << " dma_done=" << top.npu_dma_done_count_o
                      << " matrix_done=" << top.npu_matrix_done_count_o
                      << " complex_done=" << top.npu_complex_done_count_o << '\n';
            top.final();
            ::munmap(const_cast<std::uint8_t *>(package_data), package_bytes);
            return 0;
        }
        if (uart.failed()) {
            std::cerr << "VERILATOR_SOC_QWEN_CHAT_FAIL cycles=" << cycle
                      << " transcript=" << uart.transcript() << '\n';
            top.final();
            ::munmap(const_cast<std::uint8_t *>(package_data), package_bytes);
            return 1;
        }
        if (context.gotFinish()) break;
    }
    std::cerr << "VERILATOR_SOC_QWEN_CHAT_TIMEOUT ddr_reads=" << ddr_reads
              << " accepted=" << top.npu_command_accept_count_o
              << " dma_done=" << top.npu_dma_done_count_o
              << " matrix_done=" << top.npu_matrix_done_count_o
              << " complex_done=" << top.npu_complex_done_count_o
              << " pc=0x" << std::hex << top.cpu_if_pc_o
              << " mcause=0x" << top.cpu_mcause_o << '\n';
    top.final();
    ::munmap(const_cast<std::uint8_t *>(package_data), package_bytes);
    return 2;
}
