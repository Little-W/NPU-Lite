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

#ifdef NPU_SOC_QWEN25_STAGED
constexpr const char *kPackageEnvironment = "NPU_SOC_QWEN25_PACKAGE";
constexpr const char *kPassMarker = "SOC_QWEN25_STAGED_PASS\n";
constexpr const char *kFailMarker = "SOC_QWEN25_STAGED_FAIL";
constexpr const char *kLogPrefix = "VERILATOR_SOC_QWEN25_STAGED";
#else
constexpr const char *kPackageEnvironment = "NPU_SOC_QWEN_PACKAGE";
constexpr const char *kPassMarker = "SOC_QWEN_CHAT_PASS\n";
constexpr const char *kFailMarker = "SOC_QWEN_CHAT_FAIL:";
constexpr const char *kLogPrefix = "VERILATOR_SOC_QWEN_CHAT";
#endif

constexpr std::uint64_t kDefaultMaxCycles = 1000000000000ULL;
constexpr std::uint64_t kDefaultProgressCycles = 10000000ULL;
constexpr std::uint64_t kUartBitCycles = 8;
const std::uint8_t *package_data;
std::size_t package_bytes;
std::uint64_t ddr_reads;
std::uint64_t ddr_writes;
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
                line_.push_back(character);
                std::cout.put(character);
                if (character == '\n') {
                    completed_line_ = line_;
                    line_.clear();
                    line_ready_ = true;
                    std::cout.flush();
                }
                state_ = State::Idle;
            }
        }
        previous_ = level;
    }

    bool passed() const
    {
        return transcript_.find(kPassMarker) != std::string::npos;
    }

    bool failed() const
    {
        if (framing_error_) return true;
        const auto marker = transcript_.find(kFailMarker);
        return marker != std::string::npos &&
            transcript_.find('\n', marker) != std::string::npos;
    }

    std::uint64_t token_count() const
    {
#ifdef NPU_SOC_QWEN25_STAGED
        return passed() ? 1 : 0;
#else
        const std::string marker = "SOC_QWEN_CHAT_PERF:tokens=";
        const auto position = transcript_.find(marker);
        if (position == std::string::npos) return 0;
        const char *begin = transcript_.c_str() + position + marker.size();
        return std::strtoull(begin, nullptr, 10);
#endif
    }

    const std::string &transcript() const { return transcript_; }

    bool take_line(std::string *line)
    {
        if (!line_ready_) return false;
        *line = completed_line_;
        completed_line_.clear();
        line_ready_ = false;
        return true;
    }

private:
    enum class State { Idle, Data, Stop };
    State state_ = State::Idle;
    bool previous_ = true;
    bool framing_error_ = false;
    std::uint64_t next_sample_ = 0;
    unsigned int bit_ = 0;
    unsigned int value_ = 0;
    std::string transcript_;
    std::string line_;
    std::string completed_line_;
    bool line_ready_ = false;
};

struct ProfileCounters {
    std::uint64_t sim_cycles = 0;
    std::uint64_t ddr_reads = 0;
    std::uint64_t ddr_writes = 0;
    std::uint64_t commands = 0;
    std::uint64_t dma_done = 0;
    std::uint64_t matrix_done = 0;
    std::uint64_t complex_done = 0;
    std::uint64_t dma_active = 0;
    std::uint64_t matrix_active = 0;
    std::uint64_t complex_active = 0;
    std::uint64_t any_active = 0;
    std::uint64_t session_active = 0;
    std::uint64_t axi_read_requests = 0;
    std::uint64_t axi_read_beats = 0;
    std::uint64_t axi_write_requests = 0;
    std::uint64_t axi_write_beats = 0;
    std::uint64_t pe_issues = 0;
    std::uint64_t matrix_compute_window_cycles = 0;
    std::uint64_t matrix_active_step_cycles = 0;
    std::uint64_t matrix_active_pe_slots = 0;
    std::uint64_t matrix_available_pe_slots = 0;
    std::uint64_t dma_matrix_overlap_cycles = 0;
    std::uint64_t panel_stalls = 0;
    std::uint64_t matrix_l1_stalls = 0;
    std::uint64_t complex_l1_stalls = 0;
    std::uint64_t dma_l1_stalls = 0;
    std::uint64_t cpu_instructions = 0;
};

void map_package()
{
    const char *path = std::getenv(kPackageEnvironment);
    if (path == nullptr || *path == '\0') {
        throw std::runtime_error(std::string(kPackageEnvironment) + " is not set");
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
    ++ddr_writes;
    ddr_overlay[byte_offset] = data;
}

int main(int argc, char **argv)
{
    try {
        map_package();
    } catch (const std::exception &error) {
        std::cerr << kLogPrefix << "_SETUP_FAIL "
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
    ProfileCounters profile_previous;
    bool profile_started = false;
    std::string previous_profile_line;
    const auto profile_snapshot = [&](std::uint64_t cycle) {
        return ProfileCounters{
            cycle, ddr_reads, ddr_writes,
            top.npu_command_accept_count_o,
            top.npu_dma_done_count_o,
            top.npu_matrix_done_count_o,
            top.npu_complex_done_count_o,
            top.npu_dma_active_cycle_count_o,
            top.npu_matrix_active_cycle_count_o,
            top.npu_complex_active_cycle_count_o,
            top.npu_any_active_cycle_count_o,
            top.npu_session_active_cycle_count_o,
            top.npu_axi_read_request_count_o,
            top.npu_axi_read_beat_count_o,
            top.npu_axi_write_request_count_o,
            top.npu_axi_write_beat_count_o,
            top.npu_matrix_pe_issue_count_o,
            top.npu_matrix_compute_window_cycle_count_o,
            top.npu_matrix_active_step_cycle_count_o,
            top.npu_matrix_active_pe_slot_count_o,
            top.npu_matrix_available_pe_slot_count_o,
            top.npu_dma_matrix_overlap_cycle_count_o,
            top.npu_matrix_panel_stall_cycle_count_o,
            top.npu_matrix_l1_stall_count_o,
            top.npu_complex_l1_stall_count_o,
            top.npu_dma_l1_stall_count_o,
            top.cpu_instret_o};
    };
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
        std::string uart_line;
        if (uart.take_line(&uart_line)) {
            const std::string begin_marker = "SOC_QWEN_PROFILE_BEGIN:";
            const std::string layer_marker = "SOC_QWEN_LAYER_PROFILE:";
            if (uart_line.compare(0, begin_marker.size(), begin_marker) == 0) {
                profile_previous = profile_snapshot(cycle);
                profile_started = true;
                previous_profile_line.clear();
            } else if (profile_started &&
                       uart_line.compare(0, layer_marker.size(), layer_marker) == 0) {
                const ProfileCounters current = profile_snapshot(cycle);
                if (uart_line == previous_profile_line) {
                    // The imported UART can mirror a completed line.  Advance
                    // the baseline so UART transmission is not charged to the
                    // following layer, but emit only one profiling record.
                    profile_previous = current;
                    continue;
                }
                previous_profile_line = uart_line;
                const auto delta = [](std::uint64_t current_value,
                                      std::uint64_t previous_value) {
                    return current_value - previous_value;
                };
                const std::uint64_t all_read_words =
                    delta(current.ddr_reads, profile_previous.ddr_reads);
                const std::uint64_t npu_read_beats =
                    delta(current.axi_read_beats,
                          profile_previous.axi_read_beats);
                const std::uint64_t all_write_words =
                    delta(current.ddr_writes, profile_previous.ddr_writes);
                const std::uint64_t npu_write_beats =
                    delta(current.axi_write_beats,
                          profile_previous.axi_write_beats);
                std::cout
                    << "VERILATOR_SOC_QWEN_LAYER_COUNTERS "
                    << uart_line.substr(layer_marker.size(),
                                        uart_line.size() - layer_marker.size() - 1U)
                    << " interval_cycles="
                    << delta(current.sim_cycles, profile_previous.sim_cycles)
                    << " commands="
                    << delta(current.commands, profile_previous.commands)
                    << " dma_done="
                    << delta(current.dma_done, profile_previous.dma_done)
                    << " matrix_done="
                    << delta(current.matrix_done, profile_previous.matrix_done)
                    << " complex_done="
                    << delta(current.complex_done, profile_previous.complex_done)
                    << " dma_active="
                    << delta(current.dma_active, profile_previous.dma_active)
                    << " matrix_active="
                    << delta(current.matrix_active, profile_previous.matrix_active)
                    << " complex_active="
                    << delta(current.complex_active,
                             profile_previous.complex_active)
                    << " npu_any_active="
                    << delta(current.any_active, profile_previous.any_active)
                    << " npu_session_active="
                    << delta(current.session_active,
                             profile_previous.session_active)
                    << " npu_axi_ar="
                    << delta(current.axi_read_requests,
                             profile_previous.axi_read_requests)
                    << " npu_axi_read_bytes=" << npu_read_beats * 8U
                    << " npu_axi_aw="
                    << delta(current.axi_write_requests,
                             profile_previous.axi_write_requests)
                    << " npu_axi_write_bytes=" << npu_write_beats * 8U
                    << " cpu_ddr_read_bytes="
                    << (all_read_words >= npu_read_beats
                            ? (all_read_words - npu_read_beats) * 8U : 0U)
                    << " cpu_ddr_write_bytes="
                    << (all_write_words >= npu_write_beats
                            ? (all_write_words - npu_write_beats) * 8U : 0U)
                    << " pe_issues="
                    << delta(current.pe_issues, profile_previous.pe_issues)
                    << " matrix_compute_window_cycles="
                    << delta(current.matrix_compute_window_cycles,
                             profile_previous.matrix_compute_window_cycles)
                    << " matrix_active_step_cycles="
                    << delta(current.matrix_active_step_cycles,
                             profile_previous.matrix_active_step_cycles)
                    << " matrix_active_pe_slots="
                    << delta(current.matrix_active_pe_slots,
                             profile_previous.matrix_active_pe_slots)
                    << " matrix_available_pe_slots="
                    << delta(current.matrix_available_pe_slots,
                             profile_previous.matrix_available_pe_slots)
                    << " dma_matrix_overlap_cycles="
                    << delta(current.dma_matrix_overlap_cycles,
                             profile_previous.dma_matrix_overlap_cycles)
                    << " panel_stalls="
                    << delta(current.panel_stalls,
                             profile_previous.panel_stalls)
                    << " matrix_l1_stalls="
                    << delta(current.matrix_l1_stalls,
                             profile_previous.matrix_l1_stalls)
                    << " complex_l1_stalls="
                    << delta(current.complex_l1_stalls,
                             profile_previous.complex_l1_stalls)
                    << " dma_l1_stalls="
                    << delta(current.dma_l1_stalls,
                             profile_previous.dma_l1_stalls)
                    << " cpu_instructions="
                    << delta(current.cpu_instructions,
                             profile_previous.cpu_instructions)
                    << '\n' << std::flush;
                profile_previous = current;
            }
        }
        if (progress_cycles != 0 && cycle != 0 &&
            cycle % progress_cycles == 0) {
            const double wall_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall_start).count();
            std::cout << std::fixed << std::setprecision(3)
                      << kLogPrefix << "_PROGRESS sim_cycles=" << cycle
                      << " host_wall_seconds=" << wall_seconds
                      << " accepted=" << top.npu_command_accept_count_o
                      << " dma_done=" << top.npu_dma_done_count_o
                      << " matrix_done=" << top.npu_matrix_done_count_o
                      << " complex_done=" << top.npu_complex_done_count_o
                      << " dma_active="
                      << top.npu_dma_active_cycle_count_o
                      << " matrix_active="
                      << top.npu_matrix_active_cycle_count_o
                      << " complex_active="
                      << top.npu_complex_active_cycle_count_o
                      << " npu_any_active="
                      << top.npu_any_active_cycle_count_o
                      << " npu_session_active="
                      << top.npu_session_active_cycle_count_o
                      << " axi_read_requests="
                      << top.npu_axi_read_request_count_o
                      << " axi_read_beats="
                      << top.npu_axi_read_beat_count_o
                      << " dma_l1_stalls="
                      << top.npu_dma_l1_stall_count_o
                      << " matrix_l1_stalls="
                      << top.npu_matrix_l1_stall_count_o
                      << " pe_issues=" << top.npu_matrix_pe_issue_count_o
                      << " matrix_compute_window_cycles="
                      << top.npu_matrix_compute_window_cycle_count_o
                      << " matrix_active_step_cycles="
                      << top.npu_matrix_active_step_cycle_count_o
                      << " matrix_active_pe_slots="
                      << top.npu_matrix_active_pe_slot_count_o
                      << " matrix_available_pe_slots="
                      << top.npu_matrix_available_pe_slot_count_o
                      << " dma_matrix_overlap_cycles="
                      << top.npu_dma_matrix_overlap_cycle_count_o
                      << " cpu_instructions=" << top.cpu_instret_o
                      << " program_submitted=" << top.npu_program_submitted_o
                      << " program_completed=" << top.npu_program_completed_o
                      << " program_state=" << unsigned(top.npu_program_state_o)
                      << " program_outstanding="
                      << unsigned(top.npu_program_outstanding_o)
                      << " task_occupancy=" << unsigned(top.npu_task_occupancy_o)
                      << " completion=" << unsigned(top.npu_completion_valid_o)
                      << "/" << unsigned(top.npu_completion_ready_o)
                      << " ack=" << unsigned(top.npu_task_ack_valid_o)
                      << "/" << unsigned(top.npu_task_ack_ready_o)
                      << " ack_id=" << top.npu_task_ack_id_o
                      << " completion_id=" << top.npu_completion_id_o
                      << " pc=0x" << std::hex << top.cpu_if_pc_o << std::dec
                      << '\n' << std::flush;
        }
        if (uart.passed()) {
            const double wall_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall_start).count();
            const auto tokens = uart.token_count();
            std::cout << std::fixed << std::setprecision(6)
                      << kLogPrefix << "_PASS sim_cycles=" << cycle
                      << " host_wall_seconds=" << wall_seconds
                      << " host_token_per_s="
                      << (wall_seconds == 0.0 ? 0.0 : tokens / wall_seconds)
                      << " ddr_reads=" << ddr_reads
                      << " accepted=" << top.npu_command_accept_count_o
                      << " dma_done=" << top.npu_dma_done_count_o
                      << " matrix_done=" << top.npu_matrix_done_count_o
                      << " complex_done=" << top.npu_complex_done_count_o
                      << " axi_read_requests="
                      << top.npu_axi_read_request_count_o
                      << " axi_read_beats="
                      << top.npu_axi_read_beat_count_o
                      << " dma_active="
                      << top.npu_dma_active_cycle_count_o
                      << " matrix_active="
                      << top.npu_matrix_active_cycle_count_o
                      << " matrix_compute_window_cycles="
                      << top.npu_matrix_compute_window_cycle_count_o
                      << " matrix_active_step_cycles="
                      << top.npu_matrix_active_step_cycle_count_o
                      << " matrix_active_pe_slots="
                      << top.npu_matrix_active_pe_slot_count_o
                      << " matrix_available_pe_slots="
                      << top.npu_matrix_available_pe_slot_count_o
                      << " dma_matrix_overlap_cycles="
                      << top.npu_dma_matrix_overlap_cycle_count_o
                      << " npu_any_active="
                      << top.npu_any_active_cycle_count_o
                      << " npu_session_active="
                      << top.npu_session_active_cycle_count_o << '\n';
            top.final();
            ::munmap(const_cast<std::uint8_t *>(package_data), package_bytes);
            return 0;
        }
        if (uart.failed()) {
            std::cerr << kLogPrefix << "_FAIL cycles=" << cycle
                      << " transcript=" << uart.transcript() << '\n';
            top.final();
            ::munmap(const_cast<std::uint8_t *>(package_data), package_bytes);
            return 1;
        }
        if (context.gotFinish()) break;
    }
    std::cerr << kLogPrefix << "_TIMEOUT ddr_reads=" << ddr_reads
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
