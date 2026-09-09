#include "Vtb_npu_rv64_soc_lfm2_static.h"
#include "verilated.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#ifndef NPU_SOC_VERILATOR_THREADS
#define NPU_SOC_VERILATOR_THREADS 1
#endif

namespace {

constexpr std::uint64_t kDefaultMaxCycles = 5000000;
constexpr std::uint64_t kDefaultProgressCycles = 500000;
// lfm2_decode uses the shared BSP uart_init(..., 115200) with a 100 MHz
// SYSTEM_CLOCK, unlike the Qwen test firmware that programs a divisor of 7.
constexpr std::uint64_t kUartBitCycles = 100000000ULL / 115200ULL;
constexpr char kMapFormat[] = "lfm2_soc_ddr_map_v1";

struct Segment {
    std::string name;
    std::uint64_t address;
    std::size_t bytes;
    std::uint8_t *data = nullptr;
};

struct Span {
    std::string name;
    std::uint64_t address;
    std::uint64_t bytes;
};

class SparseLfmDdr {
public:
    SparseLfmDdr() = default;
    SparseLfmDdr(const SparseLfmDdr &) = delete;
    SparseLfmDdr &operator=(const SparseLfmDdr &) = delete;

    ~SparseLfmDdr()
    {
        for (const Segment &segment : segments_) {
            if (segment.data != nullptr) {
                ::munmap(segment.data, segment.bytes);
            }
        }
    }

    void load_from_environment()
    {
        const char *raw_path = std::getenv("NPU_SOC_LFM2_DDR_MAP");
        if (raw_path == nullptr || *raw_path == '\0') {
            throw std::runtime_error("NPU_SOC_LFM2_DDR_MAP is not set");
        }
        const int descriptor = ::open(raw_path, O_RDONLY | O_CLOEXEC);
        if (descriptor < 0) {
            throw std::runtime_error("cannot open LFM2 DDR map");
        }
        struct stat status {};
        if (::fstat(descriptor, &status) != 0 || status.st_size <= 0) {
            ::close(descriptor);
            throw std::runtime_error("cannot inspect LFM2 DDR map");
        }
        std::string text(static_cast<std::size_t>(status.st_size), '\0');
        std::size_t cursor = 0;
        while (cursor < text.size()) {
            const ssize_t read_bytes = ::read(
                descriptor, text.data() + cursor, text.size() - cursor);
            if (read_bytes <= 0) {
                ::close(descriptor);
                throw std::runtime_error("cannot read LFM2 DDR map");
            }
            cursor += static_cast<std::size_t>(read_bytes);
        }
        ::close(descriptor);
        parse_map(text);
        validate_map();
    }

    std::uint64_t read_word(std::uint64_t byte_offset)
    {
        account_word_coverage(byte_offset, unmapped_read_bytes_);
        {
            std::lock_guard<std::mutex> lock(overlay_mutex_);
            const auto stored = overlay_.find(byte_offset);
            if (stored != overlay_.end()) {
                return stored->second;
            }
        }
        reads_.fetch_add(1, std::memory_order_relaxed);
        std::uint64_t value = 0;
        for (unsigned int byte = 0; byte < sizeof(value); ++byte) {
            const std::uint64_t physical = base_ + byte_offset + byte;
            const std::uint8_t value_byte = read_immutable_byte(physical);
            value |= static_cast<std::uint64_t>(value_byte) << (byte * 8);
        }
        return value;
    }

    void write_word(std::uint64_t byte_offset, std::uint64_t value)
    {
        account_word_coverage(byte_offset, unmapped_write_bytes_);
        writes_.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        overlay_[byte_offset] = value;
    }

    std::uint64_t reads() const
    {
        return reads_.load(std::memory_order_relaxed);
    }
    std::uint64_t writes() const
    {
        return writes_.load(std::memory_order_relaxed);
    }
    std::uint64_t unmapped_read_bytes() const
    {
        return unmapped_read_bytes_.load(std::memory_order_relaxed);
    }
    std::uint64_t unmapped_write_bytes() const
    {
        return unmapped_write_bytes_.load(std::memory_order_relaxed);
    }
    std::uint64_t state_init_command_count() const
    {
        return state_init_command_count_;
    }
    std::uint64_t state_init_dma_fill_commands() const
    {
        return state_init_dma_fill_commands_;
    }
    std::uint64_t token_command_count() const { return token_command_count_; }

private:
    static std::vector<std::string> split_tabs(const std::string &line)
    {
        std::vector<std::string> fields;
        std::size_t begin = 0;
        for (;;) {
            const std::size_t tab = line.find('\t', begin);
            fields.push_back(line.substr(begin, tab - begin));
            if (tab == std::string::npos) break;
            begin = tab + 1;
        }
        return fields;
    }

    static std::uint64_t parse_u64(const std::string &text,
                                   const char *field_name)
    {
        if (text.empty()) {
            throw std::runtime_error(std::string("empty ") + field_name);
        }
        std::size_t consumed = 0;
        try {
            const std::uint64_t value = std::stoull(text, &consumed, 0);
            if (consumed != text.size()) {
                throw std::runtime_error("trailing input");
            }
            return value;
        } catch (const std::exception &) {
            throw std::runtime_error(std::string("invalid ") + field_name +
                                     ": " + text);
        }
    }

    void parse_map(const std::string &text)
    {
        bool format_seen = false;
        std::size_t cursor = 0;
        while (cursor < text.size()) {
            const std::size_t end = text.find('\n', cursor);
            const std::string line = text.substr(
                cursor, end == std::string::npos ? std::string::npos : end - cursor);
            cursor = end == std::string::npos ? text.size() : end + 1;
            if (line.empty() || line[0] == '#') continue;
            const std::vector<std::string> fields = split_tabs(line);
            if (fields.empty()) continue;
            if (fields[0] == "format") {
                if (fields.size() != 2 || fields[1] != kMapFormat || format_seen) {
                    throw std::runtime_error("invalid LFM2 DDR map format record");
                }
                format_seen = true;
            } else if (fields[0] == "m_axi_base") {
                if (fields.size() != 2 || base_seen_) {
                    throw std::runtime_error("invalid m_axi_base record");
                }
                base_ = parse_u64(fields[1], "m_axi_base");
                base_seen_ = true;
            } else if (fields[0] == "m_axi_limit") {
                if (fields.size() != 2 || limit_seen_) {
                    throw std::runtime_error("invalid m_axi_limit record");
                }
                limit_ = parse_u64(fields[1], "m_axi_limit");
                limit_seen_ = true;
            } else if (fields[0] == "token_command_count") {
                if (fields.size() != 2 || token_command_count_ != 0) {
                    throw std::runtime_error("invalid token_command_count record");
                }
                token_command_count_ = parse_u64(fields[1], "token_command_count");
            } else if (fields[0] == "state_init_command_count") {
                if (fields.size() != 2 || state_init_command_count_ != 0) {
                    throw std::runtime_error("invalid state_init_command_count record");
                }
                state_init_command_count_ =
                    parse_u64(fields[1], "state_init_command_count");
            } else if (fields[0] == "state_init_dma_fill_commands") {
                if (fields.size() != 2 || state_init_dma_fill_commands_ != 0) {
                    throw std::runtime_error(
                        "invalid state_init_dma_fill_commands record");
                }
                state_init_dma_fill_commands_ =
                    parse_u64(fields[1], "state_init_dma_fill_commands");
            } else if (fields[0] == "required_mapped_bytes") {
                if (fields.size() != 2 || required_mapped_bytes_ != 0) {
                    throw std::runtime_error("invalid required_mapped_bytes record");
                }
                required_mapped_bytes_ =
                    parse_u64(fields[1], "required_mapped_bytes");
            } else if (fields[0] == "segment") {
                if (fields.size() != 5) {
                    throw std::runtime_error("invalid segment record");
                }
                map_segment(fields[1], parse_u64(fields[2], "segment address"),
                            parse_u64(fields[3], "segment bytes"), fields[4]);
            } else if (fields[0] == "zero") {
                if (fields.size() != 4) {
                    throw std::runtime_error("invalid zero record");
                }
                zero_spans_.push_back(Span{fields[1],
                    parse_u64(fields[2], "zero address"),
                    parse_u64(fields[3], "zero bytes")});
            } else {
                throw std::runtime_error("unknown LFM2 DDR map record");
            }
        }
        if (!format_seen) {
            throw std::runtime_error("missing LFM2 DDR map format");
        }
    }

    void map_segment(const std::string &name, std::uint64_t address,
                     std::uint64_t bytes, const std::string &path)
    {
        if (bytes == 0 || bytes > static_cast<std::uint64_t>(SIZE_MAX)) {
            throw std::runtime_error("invalid segment byte count");
        }
        const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor < 0) {
            throw std::runtime_error("cannot open LFM2 segment: " + name);
        }
        struct stat status {};
        if (::fstat(descriptor, &status) != 0 ||
            status.st_size < static_cast<off_t>(bytes) ||
            (name != "package" &&
             status.st_size != static_cast<off_t>(bytes))) {
            ::close(descriptor);
            throw std::runtime_error("LFM2 segment size mismatch: " + name);
        }
        void *mapping = ::mmap(nullptr, static_cast<std::size_t>(bytes),
                               PROT_READ, MAP_PRIVATE, descriptor, 0);
        ::close(descriptor);
        if (mapping == MAP_FAILED) {
            throw std::runtime_error("cannot mmap LFM2 segment: " + name);
        }
        segments_.push_back(Segment{name, address, static_cast<std::size_t>(bytes),
                                    static_cast<std::uint8_t *>(mapping)});
    }

    void validate_map()
    {
        if (!base_seen_ || !limit_seen_ || (base_ & 7) != 0 ||
            (limit_ & 7) != 0 || base_ >= limit_ || token_command_count_ == 0 ||
            state_init_command_count_ == 0 ||
            state_init_dma_fill_commands_ != state_init_command_count_ ||
            required_mapped_bytes_ == 0 ||
            required_mapped_bytes_ > limit_ - base_ + 1) {
            throw std::runtime_error("incomplete or invalid LFM2 DDR map metadata");
        }
        std::vector<Span> all_spans;
        all_spans.reserve(segments_.size() + zero_spans_.size());
        for (const Segment &segment : segments_) {
            all_spans.push_back(Span{segment.name, segment.address, segment.bytes});
        }
        all_spans.insert(all_spans.end(), zero_spans_.begin(), zero_spans_.end());
        std::sort(all_spans.begin(), all_spans.end(),
                  [](const Span &left, const Span &right) {
                      return left.address < right.address;
                  });
        std::uint64_t previous_end = base_;
        bool command_seen = false;
        bool state_seen = false;
        bool input_seen = false;
        bool weight_seen = false;
        bool kv_seen = false;
        bool tokenizer_seen = false;
        bool package_seen = false;
        for (const Span &span : all_spans) {
            if ((span.address & 7) != 0 || span.bytes == 0 ||
                span.address < base_ || span.address > limit_ ||
                span.bytes - 1 > limit_ - span.address ||
                span.address < previous_end) {
                throw std::runtime_error("invalid or overlapping LFM2 DDR span");
            }
            previous_end = span.address + span.bytes;
            command_seen = command_seen || span.name == "command";
            state_seen = state_seen || span.name == "l1_state_init_program";
            input_seen = input_seen || span.name == "regions.input";
            weight_seen = weight_seen || span.name == "regions.weight";
            kv_seen = kv_seen || span.name == "regions.kv";
            tokenizer_seen = tokenizer_seen || span.name == "tokenizer";
            package_seen = package_seen ||
                           (span.name == "package" && span.address == base_ &&
                            span.bytes >= required_mapped_bytes_);
        }
        if (!package_seen &&
            (!command_seen || !state_seen || !input_seen || !weight_seen ||
             !kv_seen || !tokenizer_seen)) {
            throw std::runtime_error("LFM2 DDR map misses a required artifact");
        }
    }

    bool mapped_physical_byte(std::uint64_t physical) const
    {
        for (const Segment &segment : segments_) {
            const std::uint64_t end = segment.address + segment.bytes;
            if (physical >= segment.address && physical < end) return true;
        }
        for (const Span &zero : zero_spans_) {
            const std::uint64_t end = zero.address + zero.bytes;
            if (physical >= zero.address && physical < end) return true;
        }
        return false;
    }

    void account_word_coverage(
        std::uint64_t byte_offset, std::atomic<std::uint64_t> &unmapped_bytes) const
    {
        for (unsigned int byte = 0; byte < sizeof(std::uint64_t); ++byte) {
            if (byte_offset > UINT64_MAX - byte ||
                byte_offset + byte > limit_ - base_ ||
                !mapped_physical_byte(base_ + byte_offset + byte)) {
                unmapped_bytes.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    std::uint8_t read_immutable_byte(std::uint64_t physical) const
    {
        for (const Segment &segment : segments_) {
            const std::uint64_t end = segment.address + segment.bytes;
            if (physical >= segment.address && physical < end) {
                return segment.data[static_cast<std::size_t>(physical - segment.address)];
            }
        }
        return 0;
    }

    std::uint64_t base_ = 0;
    std::uint64_t limit_ = 0;
    bool base_seen_ = false;
    bool limit_seen_ = false;
    std::uint64_t token_command_count_ = 0;
    std::uint64_t state_init_command_count_ = 0;
    std::uint64_t state_init_dma_fill_commands_ = 0;
    std::uint64_t required_mapped_bytes_ = 0;
    std::vector<Segment> segments_;
    std::vector<Span> zero_spans_;
    std::unordered_map<std::uint64_t, std::uint64_t> overlay_;
    std::mutex overlay_mutex_;
    std::atomic<std::uint64_t> reads_{0};
    std::atomic<std::uint64_t> writes_{0};
    std::atomic<std::uint64_t> unmapped_read_bytes_{0};
    std::atomic<std::uint64_t> unmapped_write_bytes_{0};
};

SparseLfmDdr ddr;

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

    bool start_seen() const
    {
        return transcript_.find("SOC_LFM2_STATIC_DECODE_START\n") !=
               std::string::npos;
    }

    bool failed() const
    {
        return framing_error_ ||
               transcript_.find("SOC_LFM2_DECODE_FAIL") != std::string::npos;
    }

    /*
     * The bare-metal program prints this only after the decode program has
     * completed, its Argmax result has been read through the L1 host window,
     * and the generated token stream has emitted one token.  Keep this
     * distinct from the bounded smoke's START marker: the latter only proves
     * that RV64 reached the application.
     */
    bool full_token_pass_seen() const
    {
        return transcript_.find("SOC_LFM2_STATIC_DECODE_PASS tokens=1") !=
               std::string::npos;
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

std::uint64_t unsigned_environment(const char *name, std::uint64_t fallback)
{
    const char *raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return fallback;
    char *end = nullptr;
    const auto value = std::strtoull(raw, &end, 0);
    return end != raw && *end == '\0' && value != 0 ? value : fallback;
}

}  // namespace

extern "C" unsigned long long npu_soc_ddr_read_word(
    unsigned long long byte_offset)
{
    return ddr.read_word(byte_offset);
}

extern "C" void npu_soc_ddr_write_word(unsigned long long byte_offset,
                                         unsigned long long data)
{
    ddr.write_word(byte_offset, data);
}

int main(int argc, char **argv)
{
    try {
        ddr.load_from_environment();
    } catch (const std::exception &error) {
        std::cerr << "VERILATOR_SOC_LFM2_STATIC_SMOKE_SETUP_FAIL "
                  << error.what() << '\n';
        return 1;
    }

    VerilatedContext context;
    context.commandArgs(argc, argv);
    context.threads(NPU_SOC_VERILATOR_THREADS);
    Vtb_npu_rv64_soc_lfm2_static top{&context};
    UartDecoder uart;
    const std::uint64_t max_cycles = unsigned_environment(
        "NPU_SOC_MAX_CYCLES", kDefaultMaxCycles);
    const std::uint64_t progress_cycles = unsigned_environment(
        "NPU_SOC_PROGRESS_CYCLES", kDefaultProgressCycles);
    const bool full_token_mode = unsigned_environment(
        "NPU_SOC_LFM2_FULL_TOKEN", 0) != 0;
    bool state_init_done_seen = false;
    bool decode_program_started_seen = false;
    bool decode_program_done_seen = false;
    const auto wall_start = std::chrono::steady_clock::now();

    const auto wall_seconds = [&]() {
        const auto elapsed = std::chrono::steady_clock::now() - wall_start;
        return std::chrono::duration<double>(elapsed).count();
    };

    const auto mif_telemetry = [&]() {
        std::ostringstream output;
        output << " mif_ar=" << top.npu_mif_ar_accept_count_o
               << " mif_r_beats=" << top.npu_mif_r_beat_count_o
               << " mif_ar_stall=" << top.npu_mif_ar_stall_cycle_count_o
               << " mif_first_r_wait="
               << top.npu_mif_first_r_wait_cycle_count_o
               << " mif_r_gaps=" << top.npu_mif_r_gap_cycle_count_o
               << " mif_r_backpressure="
               << top.npu_mif_r_backpressure_cycle_count_o
               << " mif_active=" << top.npu_mif_active_cycle_count_o
               << " mif_inter_request_idle="
               << top.npu_mif_inter_request_idle_cycle_count_o
               << " mif_dma_requests=" << top.npu_mif_dma_request_count_o
               << " mif_program_requests="
               << top.npu_mif_program_request_count_o
               << " mif_dma_owner_active="
               << top.npu_mif_dma_owner_active_cycle_count_o
               << " mif_program_owner_active="
               << top.npu_mif_program_owner_active_cycle_count_o
               << " mif_dma_wait=" << top.npu_mif_dma_wait_cycle_count_o
               << " mif_program_wait="
               << top.npu_mif_program_wait_cycle_count_o
               << " mif_outstanding="
               << static_cast<unsigned int>(top.npu_mif_outstanding_o)
               << " mif_owner_program="
               << static_cast<unsigned int>(top.npu_mif_owner_program_o)
               << " matrix_pe_issue=" << top.npu_matrix_pe_issue_count_o
               << " vector_pe_issue=" << top.npu_vector_pe_issue_count_o
               << " matrix_pe_wait="
               << top.npu_matrix_pe_wait_cycle_count_o
               << " vector_pe_wait="
               << top.npu_vector_pe_wait_cycle_count_o
               << " pe_conflict=" << top.npu_pe_conflict_cycle_count_o
               << " pe_idle=" << top.npu_pe_idle_cycle_count_o;
        return output.str();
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

        if (top.reset_n_i) {
            uart.observe(cycle, top.uart0_txd_o != 0);
        }
        if (top.npu_program_error_o || uart.failed() ||
            ddr.unmapped_read_bytes() != 0 || ddr.unmapped_write_bytes() != 0) {
            std::cerr << "VERILATOR_SOC_LFM2_STATIC_SMOKE_FAIL cycles="
                      << cycle << " reason="
                      << (top.npu_program_error_o ? "program" :
                          uart.failed() ? "uart" : "unmapped-ddr")
                      << " accepted=" << top.npu_command_accept_count_o
                      << " dma_done=" << top.npu_dma_done_count_o
                      << " program_error_status=0x" << std::hex
                      << static_cast<unsigned int>(top.npu_program_error_status_o)
                      << std::dec
                      << " busy=" << static_cast<unsigned int>(top.npu_program_busy_o)
                      << " submitted=" << top.npu_program_submitted_count_o
                      << " completed=" << top.npu_program_completed_count_o
                      << " unmapped_ddr_read_bytes=" << ddr.unmapped_read_bytes()
                      << " unmapped_ddr_write_bytes=" << ddr.unmapped_write_bytes()
                      << mif_telemetry()
                      << " pc=0x" << std::hex << top.cpu_if_pc_o
                      << " mcause=0x" << top.cpu_mcause_o << std::dec
                      << " transcript=" << uart.transcript() << '\n';
            top.final();
            return 1;
        }
        if (uart.start_seen() && top.npu_program_done_o &&
            top.npu_program_submitted_count_o == ddr.state_init_command_count() &&
            top.npu_program_completed_count_o == ddr.state_init_command_count() &&
            top.npu_dma_done_count_o >= ddr.state_init_dma_fill_commands()) {
            state_init_done_seen = true;
        }
        if (state_init_done_seen && top.npu_program_busy_o &&
            top.npu_program_submitted_count_o != 0) {
            decode_program_started_seen = true;
        }
        if (decode_program_started_seen && top.npu_program_done_o &&
            !top.npu_program_busy_o &&
            top.npu_program_submitted_count_o == ddr.token_command_count() &&
            top.npu_program_completed_count_o == ddr.token_command_count()) {
            decode_program_done_seen = true;
        }
        if (!full_token_mode && state_init_done_seen && top.npu_program_busy_o &&
            top.npu_program_submitted_count_o >= 1 &&
            top.npu_command_accept_count_o >= ddr.state_init_command_count() + 1) {
            std::cout << "VERILATOR_SOC_LFM2_STATIC_SMOKE_PASS cycles=" << cycle
                      << " state_init_commands=" << ddr.state_init_command_count()
                      << " state_init_dma_done=" << top.npu_dma_done_count_o
                      << " decode_command_accepted=1"
                      << " token_program_commands=" << ddr.token_command_count()
                      << " ddr_reads=" << ddr.reads()
                      << " ddr_writes=" << ddr.writes()
                      << " unmapped_ddr_read_bytes=" << ddr.unmapped_read_bytes()
                      << " unmapped_ddr_write_bytes=" << ddr.unmapped_write_bytes()
                      << " host_wall_seconds=" << wall_seconds()
                      << mif_telemetry()
                      << '\n';
            std::cout.flush();
            top.final();
            return 0;
        }
        if (full_token_mode && decode_program_done_seen &&
            uart.full_token_pass_seen()) {
            std::cout << "VERILATOR_SOC_LFM2_STATIC_FULL_PASS cycles=" << cycle
                      << " token_program_commands=" << ddr.token_command_count()
                      << " accepted=" << top.npu_command_accept_count_o
                      << " submitted=" << top.npu_program_submitted_count_o
                      << " completed=" << top.npu_program_completed_count_o
                      << " dma_done=" << top.npu_dma_done_count_o
                      << " ddr_reads=" << ddr.reads()
                      << " ddr_writes=" << ddr.writes()
                      << " unmapped_ddr_read_bytes=" << ddr.unmapped_read_bytes()
                      << " unmapped_ddr_write_bytes=" << ddr.unmapped_write_bytes()
                      << " host_wall_seconds=" << wall_seconds()
                      << mif_telemetry()
                      << '\n';
            std::cout.flush();
            top.final();
            return 0;
        }
        if (progress_cycles != 0 && cycle != 0 && cycle % progress_cycles == 0) {
            std::cout << (full_token_mode
                              ? "VERILATOR_SOC_LFM2_STATIC_FULL_PROGRESS cycles="
                              : "VERILATOR_SOC_LFM2_STATIC_SMOKE_PROGRESS cycles=")
                      << cycle << " accepted=" << top.npu_command_accept_count_o
                      << " dma_done=" << top.npu_dma_done_count_o
                      << " busy=" << static_cast<unsigned int>(top.npu_program_busy_o)
                      << " submitted=" << top.npu_program_submitted_count_o
                      << " completed=" << top.npu_program_completed_count_o
                      << " state_init_done=" << state_init_done_seen
                      << " decode_started=" << decode_program_started_seen
                      << " decode_done=" << decode_program_done_seen
                      << " ddr_reads=" << ddr.reads()
                      << " unmapped_ddr_read_bytes=" << ddr.unmapped_read_bytes()
                      << " unmapped_ddr_write_bytes=" << ddr.unmapped_write_bytes()
                      << mif_telemetry()
                      << " pc=0x" << std::hex << top.cpu_if_pc_o << std::dec
                      << " host_wall_seconds=" << wall_seconds()
                      << '\n';
            std::cout.flush();
        }
        if (context.gotFinish()) break;
    }
    std::cerr << "VERILATOR_SOC_LFM2_STATIC_SMOKE_TIMEOUT"
              << " state_init_done_seen=" << state_init_done_seen
              << " full_token_mode=" << full_token_mode
              << " decode_program_started_seen=" << decode_program_started_seen
              << " decode_program_done_seen=" << decode_program_done_seen
              << " accepted=" << top.npu_command_accept_count_o
              << " dma_done=" << top.npu_dma_done_count_o
              << " busy=" << static_cast<unsigned int>(top.npu_program_busy_o)
              << " submitted=" << top.npu_program_submitted_count_o
              << " completed=" << top.npu_program_completed_count_o
              << " ddr_reads=" << ddr.reads()
              << " unmapped_ddr_read_bytes=" << ddr.unmapped_read_bytes()
              << " unmapped_ddr_write_bytes=" << ddr.unmapped_write_bytes()
              << mif_telemetry()
              << " pc=0x" << std::hex << top.cpu_if_pc_o
              << " mcause=0x" << top.cpu_mcause_o << std::dec
              << " host_wall_seconds=" << wall_seconds()
              << " transcript=" << uart.transcript() << '\n';
    top.final();
    return 2;
}
