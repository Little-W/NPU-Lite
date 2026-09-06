#include "Vtb_npu_rv64_soc_llm.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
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

constexpr std::uint64_t kDefaultMaxCycles = 10000000;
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
                transcript_.push_back(static_cast<char>(value_));
                state_ = State::Idle;
            }
        }
        previous_ = level;
    }

    bool passed() const
    {
        return transcript_.find("SOC_QWEN_PACKAGE_PASS\n") != std::string::npos;
    }

    bool failed() const
    {
        return framing_error_ ||
            transcript_.find("SOC_QWEN_PACKAGE_FAIL:") != std::string::npos;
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
        std::cerr << "VERILATOR_SOC_QWEN_SETUP_FAIL " << error.what() << '\n';
        return 1;
    }

    VerilatedContext context;
    context.commandArgs(argc, argv);
    context.threads(NPU_SOC_VERILATOR_THREADS);
    Vtb_npu_rv64_soc_llm top{&context};
    UartDecoder uart;
    const std::uint64_t max_cycles = max_cycles_from_environment();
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
        if (uart.passed()) {
            if (top.npu_command_accept_count_o != 4 ||
                top.npu_dma_done_count_o != 3 ||
                top.npu_matrix_done_count_o != 1) {
                std::cerr << "VERILATOR_SOC_QWEN_PROTOCOL_FAIL"
                          << " accepted="
                          << static_cast<unsigned int>(
                                 top.npu_command_accept_count_o)
                          << " dma_done="
                          << static_cast<unsigned int>(
                                 top.npu_dma_done_count_o)
                          << " matrix_done="
                          << static_cast<unsigned int>(
                                 top.npu_matrix_done_count_o)
                          << '\n';
                top.final();
                ::munmap(const_cast<std::uint8_t *>(package_data),
                         package_bytes);
                return 1;
            }
            std::cout << uart.transcript();
            std::cout << "VERILATOR_SOC_QWEN_PACKAGE_PASS cycles=" << cycle
                      << " ddr_reads=" << ddr_reads
                      << " accepted=4 dma_done=3 matrix_done=1\n";
            top.final();
            ::munmap(const_cast<std::uint8_t *>(package_data), package_bytes);
            return 0;
        }
        if (uart.failed()) {
            std::cerr << "VERILATOR_SOC_QWEN_PACKAGE_FAIL cycles=" << cycle
                      << " transcript=" << uart.transcript() << '\n';
            top.final();
            return 1;
        }
        if (context.gotFinish()) break;
    }
    std::cerr << "VERILATOR_SOC_QWEN_PACKAGE_TIMEOUT transcript="
              << uart.transcript() << " ddr_reads=" << ddr_reads
              << " pc=0x" << std::hex << top.cpu_if_pc_o
              << " mcause=0x" << top.cpu_mcause_o << '\n';
    top.final();
    return 2;
}
