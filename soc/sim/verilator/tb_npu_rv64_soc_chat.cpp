#include "Vtb_npu_rv64_soc_chat.h"
#include "verilated.h"
#include "npu_soc_sim_clock.h"
#include "npu_soc_uart_token_text.h"

#include <chrono>
#include <array>
#include <deque>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>
#include <unistd.h>

#ifndef NPU_SOC_VERILATOR_THREADS
#define NPU_SOC_VERILATOR_THREADS 1
#endif

namespace {

#ifdef NPU_SOC_QWEN25_INTERACTIVE
constexpr const char *kPackageEnvironment =
    "NPU_SOC_QWEN25_INTERACTIVE_PACKAGE";
constexpr const char *kPassMarker = "SOC_QWEN25_CHAT_EXIT\n";
constexpr const char *kFailMarker = "SOC_QWEN25_CHAT_FAIL";
constexpr const char *kLogPrefix = "VERILATOR_SOC_QWEN25_CHAT";
#elif defined(NPU_SOC_QWEN25_MQR4_SMOKE)
constexpr const char *kPackageEnvironment = "NPU_SOC_QWEN25_MQR4_PACKAGE";
constexpr const char *kPassMarker = "SOC_QWEN25_MQR4_PASS ";
constexpr const char *kFailMarker = "SOC_QWEN25_MQR4_FAIL";
constexpr const char *kLogPrefix = "VERILATOR_SOC_QWEN25_MQR4";
#elif defined(NPU_SOC_QWEN25_FULL)
constexpr const char *kPackageEnvironment = "NPU_SOC_QWEN25_FULL_PACKAGE";
constexpr const char *kPassMarker = "SOC_QWEN25_FULL_PASS ";
constexpr const char *kFailMarker = "SOC_QWEN25_FULL_FAIL";
constexpr const char *kLogPrefix = "VERILATOR_SOC_QWEN25_FULL";
#elif defined(NPU_SOC_QWEN25_STAGED)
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
// 与固件 uart_init(..., 12500000) 相同；200 MHz 下是 16 拍，100 MHz 下是 8 拍。
// RX 解码和模拟 TX 共用此分频，禁止仅改变 RTL 时钟后仍按旧 8 拍采样。
constexpr std::uint64_t kUartBaud = 12500000ULL;
constexpr std::uint64_t kUartBitCycles = npu_soc_sim::clock_hz / kUartBaud;
static_assert(kUartBitCycles >= 2 && npu_soc_sim::clock_hz % kUartBaud == 0,
              "UART simulation baud must divide the configured SoC clock");
constexpr std::array<unsigned int, 6> kDmaSpaceTelemetryOpcodes = {
    0x20U, 0x23U, 0x24U, 0x25U, 0x28U, 0x29U};
const std::uint8_t *package_data;
std::size_t package_bytes;
std::uint64_t ddr_reads;
std::uint64_t ddr_writes;
std::uint64_t package_kv_first;
std::uint64_t package_kv_stop;
std::unordered_map<std::uint64_t, std::uint64_t> ddr_overlay;

struct DdrBurstCounters {
    std::uint64_t read_requests = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t write_requests = 0;
    std::uint64_t write_bytes = 0;
    std::uint64_t kv_read_requests = 0;
    std::uint64_t kv_read_bytes = 0;
    std::uint64_t kv_write_requests = 0;
    std::uint64_t kv_write_bytes = 0;
};

DdrBurstCounters ddr_bursts;

std::uint32_t load_le32(const std::uint8_t *source)
{
    return std::uint32_t(source[0]) | (std::uint32_t(source[1]) << 8U) |
           (std::uint32_t(source[2]) << 16U) |
           (std::uint32_t(source[3]) << 24U);
}

std::uint64_t load_le64(const std::uint8_t *source)
{
    std::uint64_t value = 0;
    for (unsigned int index = 0; index < 8; ++index) {
        value |= std::uint64_t(source[index]) << (index * 8U);
    }
    return value;
}

bool validate_q25ful2_graph()
{
    constexpr std::uint32_t kReusableFlag = 1U << 2;
    constexpr std::uint32_t kKvRingFlag = 1U << 1;
    constexpr std::uint32_t kOnlineFlag = 1U << 3;
    constexpr std::uint32_t kDescriptorContextPatched = 1U << 0;
    constexpr std::uint32_t kDescriptorKvRing = 1U << 1;
    constexpr std::uint32_t kDescriptorOnline = 1U << 2;
    constexpr std::uint64_t kContextPatchMagic = 0x00c025a7ULL;
    constexpr std::uint64_t kContextLoopMagic = 0x00c025b0ULL;
    constexpr std::uint64_t kContextMetaField = 53ULL;
    constexpr std::uint64_t kOnlineSoftmaxField = 49ULL;
    constexpr std::uint64_t kInt16DtypeCode = 3ULL;
    const std::uint32_t flags = load_le32(package_data + 64);
    if ((flags & (kReusableFlag | kKvRingFlag | kOnlineFlag)) !=
        (kReusableFlag | kKvRingFlag | kOnlineFlag)) {
        return false;
    }
    const std::uint64_t total = load_le64(package_data + 72);
    const std::uint64_t descriptor_offset = load_le64(package_data + 80);
    const std::uint64_t command_offset = load_le64(package_data + 88);
    if (total != package_bytes || descriptor_offset > total ||
        total - descriptor_offset < 256U || command_offset > total) {
        return false;
    }
    const std::uint8_t *descriptor = package_data + descriptor_offset;
    if (std::memcmp(descriptor, "Q25CTX2\0", 8) != 0 ||
        load_le32(descriptor + 8) != 2U || load_le32(descriptor + 12) != 256U) {
        return false;
    }
    const std::uint32_t descriptor_flags = load_le32(descriptor + 16);
    if ((descriptor_flags & (kDescriptorContextPatched | kDescriptorKvRing |
                             kDescriptorOnline)) !=
        (kDescriptorContextPatched | kDescriptorKvRing | kDescriptorOnline)) {
        return false;
    }
    const std::uint32_t command_count = load_le32(descriptor + 52);
    const std::uint64_t descriptor_command_offset = load_le64(descriptor + 64);
    const std::uint64_t descriptor_command_bytes = load_le64(descriptor + 72);
    if (command_count == 0U || descriptor_command_offset != command_offset ||
        descriptor_command_bytes != std::uint64_t(command_count) * 16U ||
        descriptor_command_offset > total ||
        descriptor_command_bytes > total - descriptor_command_offset) {
        return false;
    }
    std::uint32_t patch_count = 0U;
    std::uint32_t online_count = 0U;
    std::uint64_t command_index = 0U;
    std::uint64_t loop_end_index = UINT64_MAX;
    for (std::uint64_t offset = descriptor_command_offset;
         offset < descriptor_command_offset + descriptor_command_bytes;
         offset += 16U, ++command_index) {
        const std::uint8_t *command = package_data + offset;
        const std::uint64_t low = load_le64(command);
        const std::uint64_t high = load_le64(command + 8U);
        const std::uint64_t field = (high >> 58U) & 0x3fU;
        if (field == kOnlineSoftmaxField) {
            ++online_count;
        } else if (field == kContextMetaField) {
            const std::uint64_t marker = (high >> 16U) & 0xffU;
            if (marker == 1U) {
                if (((low >> 48U) & 0xffffU) == 0U ||
                    ((low >> 32U) & 0xffffU) != 0U ||
                    (high & 0x3fffU) != 0U ||
                    ((high >> 24U) & 0xffffffU) != 0U) {
                    return false;
                }
            } else if (marker == 2U) {
                const std::uint64_t encoded_wrap_log2 = (low >> 32U) & 0xffU;
                if ((low & 0xffffffU) != kContextPatchMagic ||
                    ((low >> 24U) & 0xffU) != 0U ||
                    ((high >> 24U) & 0xffffffU) != 0U ||
                    (high & 0x3U) > 2U ||
                    (encoded_wrap_log2 & 0x7fU) > 18U ||
                    ((encoded_wrap_log2 & 0x80U) != 0U &&
                     loop_end_index == UINT64_MAX) ||
                    (((low >> 48U) == 0U) && (high & 0x3U) != 2U)) {
                    return false;
                }
                if ((high & 0x3U) == 2U) {
                    if (command_index + 1U >= command_count) return false;
                    const std::uint8_t *next = package_data + offset + 16U;
                    const std::uint64_t next_low = load_le64(next);
                    const std::uint64_t next_high = load_le64(next + 8U);
                    if (((next_high >> 58U) & 0x3fU) != kOnlineSoftmaxField ||
                        ((next_high >> 16U) & 0x3U) != kInt16DtypeCode ||
                        (next_low & 0x1U) == 0U) {
                        return false;
                    }
                }
                ++patch_count;
            } else if (marker == 3U) {
                const std::uint64_t body_commands = (low >> 48U) & 0xffffU;
                const std::uint64_t chunk_log2 = (low >> 32U) & 0xffU;
                if (loop_end_index != UINT64_MAX ||
                    (low & 0xffffffU) != kContextLoopMagic ||
                    body_commands == 0U || chunk_log2 == 0U ||
                    chunk_log2 > 18U || ((low >> 24U) & 0xffU) != 0U ||
                    (high & 0xffffU) != 0U ||
                    ((high >> 24U) & 0xffffffU) != 0U ||
                    command_index + 2U >= command_count ||
                    body_commands > command_count - command_index - 2U) {
                    return false;
                }
                loop_end_index = command_index + body_commands + 1U;
            } else if (marker == 4U) {
                if (loop_end_index != command_index ||
                    (low & 0xffffffU) != kContextLoopMagic ||
                    (low >> 24U) != 0U || (high & 0xffffU) != 0U ||
                    ((high >> 24U) & 0xffffffU) != 0U) {
                    return false;
                }
                loop_end_index = UINT64_MAX;
            } else {
                return false;
            }
        }
    }
    return loop_end_index == UINT64_MAX && patch_count != 0U &&
           online_count != 0U;
}

std::uint64_t overlap_bytes(std::uint64_t first, std::uint64_t bytes,
                            std::uint64_t region_first,
                            std::uint64_t region_stop)
{
    const std::uint64_t stop = first > UINT64_MAX - bytes
        ? UINT64_MAX : first + bytes;
    const std::uint64_t overlap_first = first > region_first ? first : region_first;
    const std::uint64_t overlap_stop = stop < region_stop ? stop : region_stop;
    return overlap_first < overlap_stop ? overlap_stop - overlap_first : 0;
}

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
                accept_character(cycle, character);
                state_ = State::Idle;
            }
        }
        previous_ = level;
    }

    bool passed() const
    {
        const auto marker = transcript_.find(kPassMarker);
#ifdef NPU_SOC_QWEN25_MQR4_SMOKE
        return marker != std::string::npos &&
            transcript_.find('\n', marker) != std::string::npos;
#else
        return marker != std::string::npos;
#endif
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
#if defined(NPU_SOC_QWEN25_MQR4_SMOKE) || \
    defined(NPU_SOC_QWEN25_INTERACTIVE)
        return 0;
#elif defined(NPU_SOC_QWEN25_FULL)
        const std::string marker = "SOC_QWEN25_FULL_PASS generated_tokens=";
        const auto position = transcript_.find(marker);
        return position == std::string::npos ? 0 :
            std::strtoull(transcript_.c_str() + position + marker.size(), nullptr, 10);
#elif defined(NPU_SOC_QWEN25_STAGED)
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

    struct ControlEvent {
        std::string payload;
        std::uint64_t visible_complete_cycle = 0;
        std::uint64_t control_start_cycle = 0;
        std::uint64_t control_complete_cycle = 0;
    };

    void begin_token_text(const ControlEvent &event)
    {
        text_capture_.begin(event.payload, event.control_complete_cycle + kUartBitCycles / 2);
    }
    bool take_token_text(npu_soc_sim::UartTokenTextFrame *frame)
    {
        return text_capture_.take(frame);
    }

    bool take_control(ControlEvent *event)
    {
        if (!control_ready_) return false;
        *event = control_event_;
        control_event_ = ControlEvent{};
        control_ready_ = false;
        return true;
    }

private:
    enum class ControlState { None, Escape, Osc };
    enum class State { Idle, Data, Stop };

    void accept_visible(std::uint64_t cycle, char character)
    {
        last_visible_cycle_ = cycle;
        visible_since_control_ = true;
        transcript_.push_back(character);
        const auto completed = protocol_lines_.push(character);
        if (completed) {
            completed_line_ = *completed;
            line_ready_ = true;
            std::cout << completed_line_ << std::flush;
        }
    }

    void accept_character(std::uint64_t cycle, char character)
    {
        // RX在stop中点采样；文字完成时间补到整个stop bit结束。
        if (text_capture_.consume(cycle + kUartBitCycles / 2,
                                  static_cast<std::uint8_t>(character))) return;
        if (control_state_ == ControlState::None) {
            if (character == '\033') {
                control_state_ = ControlState::Escape;
                control_start_cycle_ = cycle;
                control_visible_cycle_ =
                    visible_since_control_ ? last_visible_cycle_ : cycle;
                control_payload_.clear();
                return;
            }
            accept_visible(cycle, character);
            return;
        }
        if (control_state_ == ControlState::Escape) {
            if (character == ']') {
                control_state_ = ControlState::Osc;
                return;
            }
            accept_visible(control_start_cycle_, '\033');
            control_state_ = ControlState::None;
            accept_visible(cycle, character);
            return;
        }
        if (character == '\a') {
            control_event_ = {
                control_payload_, control_visible_cycle_,
                control_start_cycle_, cycle,
            };
            control_ready_ = true;
            control_state_ = ControlState::None;
            visible_since_control_ = false;
            return;
        }
        if (control_payload_.size() >= 255U) {
            framing_error_ = true;
            control_state_ = ControlState::None;
            return;
        }
        control_payload_.push_back(character);
    }

    npu_soc_sim::UartTokenTextCapture text_capture_;
    State state_ = State::Idle;
    ControlState control_state_ = ControlState::None;
    bool previous_ = true;
    bool framing_error_ = false;
    std::uint64_t next_sample_ = 0;
    unsigned int bit_ = 0;
    unsigned int value_ = 0;
    std::string transcript_;
    npu_soc_sim::UartProtocolLineBuffer protocol_lines_;
    std::string completed_line_;
    bool line_ready_ = false;
    bool control_ready_ = false;
    bool visible_since_control_ = false;
    std::uint64_t last_visible_cycle_ = 0;
    std::uint64_t control_start_cycle_ = 0;
    std::uint64_t control_visible_cycle_ = 0;
    std::string control_payload_;
    ControlEvent control_event_;
};

#ifdef NPU_SOC_QWEN25_INTERACTIVE
class UartEncoder {
public:
    void enqueue(const std::string &payload)
    {
        for (unsigned char value : payload) bytes_.push_back(value);
    }

    bool next_level()
    {
        if (cycles_left_ == 0U) advance_symbol();
        const bool level = symbol_level_;
        if (cycles_left_ != 0U) --cycles_left_;
        return level;
    }

private:
    void advance_symbol()
    {
        if (!active_) {
            if (bytes_.empty()) {
                symbol_level_ = true;
                return;
            }
            value_ = bytes_.front();
            bytes_.pop_front();
            active_ = true;
            symbol_ = 0U;
        }
        if (symbol_ == 0U) {
            symbol_level_ = false;
        } else if (symbol_ <= 8U) {
            symbol_level_ = ((value_ >> (symbol_ - 1U)) & 1U) != 0U;
        } else {
            symbol_level_ = true;
        }
        cycles_left_ = kUartBitCycles;
        ++symbol_;
        if (symbol_ == 10U) active_ = false;
    }

    std::deque<std::uint8_t> bytes_;
    std::uint8_t value_ = 0;
    unsigned int symbol_ = 0;
    unsigned int cycles_left_ = 0;
    bool active_ = false;
    bool symbol_level_ = true;
};

class InteractiveHostBridge {
public:
    explicit InteractiveHostBridge(UartEncoder *uart) : uart_(uart) {}

    bool handle_line(const std::string &line)
    {
        if (line.compare(0, ready_prefix_.size(), ready_prefix_) == 0) {
            if (command_active_) return true;
            std::string command;
            if (!std::getline(std::cin, command)) command = "X";
            accept_host_command(command);
            return true;
        }
        if (line.compare(0, input_prefix_.size(), input_prefix_) == 0) {
            const auto position = line.find("index=");
            if (!command_active_ || position == std::string::npos) {
                throw std::runtime_error("unexpected UART input-ready marker");
            }
            const auto index = std::strtoul(
                line.c_str() + position + 6U, nullptr, 10);
            if (index < next_token_) return true;
            if (index != next_token_ || next_token_ >= tokens_.size()) {
                throw std::runtime_error("UART input-ready index is out of order");
            }
            uart_->enqueue(std::to_string(tokens_[next_token_++]) + "\n");
            return true;
        }
        if (line.compare(0, turn_end_prefix_.size(), turn_end_prefix_) == 0 ||
            line == "SOC_QWEN25_CHAT_CLEARED\n") {
            command_active_ = false;
            tokens_.clear();
            next_token_ = 0U;
            return true;
        }
        return false;
    }

private:
    void accept_host_command(const std::string &command)
    {
        std::istringstream stream(command);
        char kind = 0;
        stream >> kind;
        if (kind == 'C' || kind == 'X') {
            std::string trailing;
            if (stream >> trailing) {
                throw std::runtime_error("clear/exit command has trailing data");
            }
            command_active_ = true;
            uart_->enqueue(std::string(1, kind) + "\n");
            return;
        }
        std::uint64_t maximum_new_tokens = 0;
        std::uint64_t token_count = 0;
        if (kind != 'T' || !(stream >> maximum_new_tokens >> token_count) ||
            maximum_new_tokens == 0 || maximum_new_tokens > 4096 ||
            token_count == 0 || token_count > 262144) {
            throw std::runtime_error("invalid host chat command header");
        }
        tokens_.clear();
        tokens_.reserve(static_cast<std::size_t>(token_count));
        for (std::uint64_t index = 0; index < token_count; ++index) {
            std::uint64_t token = 0;
            if (!(stream >> token) || token > UINT32_MAX) {
                throw std::runtime_error("invalid host chat token list");
            }
            tokens_.push_back(static_cast<std::uint32_t>(token));
        }
        std::string trailing;
        if (stream >> trailing) {
            throw std::runtime_error("host chat command has trailing data");
        }
        next_token_ = 0U;
        command_active_ = true;
        uart_->enqueue("T " + std::to_string(token_count) + " " +
                       std::to_string(maximum_new_tokens) + "\n");
    }

    UartEncoder *uart_;
    std::vector<std::uint32_t> tokens_;
    std::size_t next_token_ = 0;
    bool command_active_ = false;
    const std::string ready_prefix_ = "SOC_QWEN25_CHAT_READY ";
    const std::string input_prefix_ = "SOC_QWEN25_CHAT_INPUT_READY ";
    const std::string turn_end_prefix_ = "SOC_QWEN25_CHAT_TURN_END ";
};
#endif

struct TextTokenEvent {
    unsigned int turn = 0;
    unsigned int index = 0;
    unsigned int token = 0;
    unsigned int expected = 0;
    unsigned int compare_mode = 0;
    unsigned int overlapped = 0;
    unsigned int text_bytes = 0;
    unsigned int context_length = 0;
    std::uint64_t program_cycles = 0;
    std::uint64_t text_complete_cycle = 0;
    std::uint64_t interval_cycles = 0;
    bool emitted = false;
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
    std::uint64_t matrix_complex_overlap_cycles = 0;
    std::uint64_t any_active = 0;
    std::uint64_t session_active = 0;
    std::uint64_t axi_read_requests = 0;
    std::uint64_t axi_read_beats = 0;
    std::uint64_t axi_write_requests = 0;
    std::uint64_t axi_write_beats = 0;
    std::uint64_t axi_read_write_overlap_cycles = 0;
    std::uint64_t soc_ddr_read_beats = 0;
    std::uint64_t soc_ddr_write_beats = 0;
    std::uint64_t soc_ddr_read_write_overlap_cycles = 0;
    std::uint64_t mif_ar_accepts = 0;
    std::uint64_t mif_r_beats = 0;
    std::uint64_t mif_ar_stalls = 0;
    std::uint64_t mif_first_r_wait = 0;
    std::uint64_t mif_r_gaps = 0;
    std::uint64_t mif_r_backpressure = 0;
    std::uint64_t mif_active = 0;
    std::uint64_t mif_inter_request_idle = 0;
    std::uint64_t mif_dma_requests = 0;
    std::uint64_t mif_program_requests = 0;
    std::uint64_t mif_dma_owner_active = 0;
    std::uint64_t mif_program_owner_active = 0;
    std::uint64_t mif_dma_wait = 0;
    std::uint64_t mif_program_wait = 0;
    std::uint64_t mif_dma_valid_idle = 0;
    std::uint64_t mif_program_valid_idle = 0;
    std::uint64_t mif_no_request_idle = 0;
    std::uint8_t program_rsp_ready = 0;
    std::uint8_t program_rsp_valid = 0;
    std::uint8_t control_rsp_ready = 0;
    std::uint8_t control_rsp_valid = 0;
    std::uint8_t descriptor_rsp_ready = 0;
    std::uint8_t descriptor_rsp_valid = 0;
    std::uint8_t program_fetch_state = 0;
    std::uint16_t program_buffer_count = 0;
    std::uint16_t program_skip_remaining = 0;
    std::uint32_t program_fast_skip_target = 0;
    std::uint8_t program_error_status = 0;
    std::uint64_t program_error_addr = 0;
    std::uint64_t program_cursor = 0;
    std::uint32_t program_fetched = 0;
    std::uint32_t program_processed = 0;
    std::uint8_t program_fetch_beats_remaining = 0;
    std::uint16_t program_mif_responses_remaining = 0;
    std::uint16_t control_mif_responses_remaining = 0;
    std::uint16_t descriptor_mif_responses_remaining = 0;
    std::uint8_t control_mif_state = 0;
    std::uint8_t descriptor_mif_state = 0;
    std::uint8_t mif_response_count = 0;
    std::uint16_t axi_read_beats_remaining = 0;
    std::uint8_t axi_read_count = 0;
    std::uint8_t axi_read_issued = 0;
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
    std::uint64_t last_guard_key = UINT64_MAX;
};

struct AcceptanceSnapshot {
    ProfileCounters profile;
    DdrBurstCounters bursts;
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
#ifdef NPU_SOC_QWEN25_MQR4_SMOKE
    static constexpr char kMqr4Magic[8] = {'Q', '2', '5', 'M', '4', 'S', '1', '\0'};
    constexpr std::uint64_t kPackageBase = UINT64_C(0x0000001000000000);
    if (package_bytes < 256 ||
        std::memcmp(package_data, kMqr4Magic, sizeof(kMqr4Magic)) != 0 ||
        load_le32(package_data + 8) != 1 ||
        load_le32(package_data + 12) != 256 ||
        load_le64(package_data + 52) != kPackageBase ||
        load_le64(package_data + 60) != package_bytes) {
        throw std::runtime_error("package is not a loadable Q25M4S1 image");
    }
#endif
#if defined(NPU_SOC_QWEN25_FULL) || defined(NPU_SOC_QWEN25_INTERACTIVE)
    static constexpr char kFullMagic[8] = {'Q', '2', '5', 'F', 'U', 'L', '1', '\0'};
    static constexpr char kReusableMagic[8] = {'Q', '2', '5', 'F', 'U', 'L', '2', '\0'};
    static constexpr char kStagedMagic[8] = {'Q', '2', '5', 'S', 'T', 'G', '1', '\0'};
    if (package_bytes < 256) throw std::runtime_error("Q25FUL1 header is truncated");
    if (std::memcmp(package_data, kStagedMagic, sizeof(kStagedMagic)) == 0) {
        throw std::runtime_error("Q25STG1 activation replay is forbidden");
    }
    const bool reusable = std::memcmp(package_data, kReusableMagic,
                                       sizeof(kReusableMagic)) == 0;
    const bool positional = std::memcmp(package_data, kFullMagic,
                                         sizeof(kFullMagic)) == 0;
    if ((!positional && !reusable) ||
        load_le32(package_data + 8) != (reusable ? 2u : 1u) ||
        load_le32(package_data + 12) != 256) {
        throw std::runtime_error("package is not Q25FUL1/Q25FUL2");
    }
    const std::uint64_t declared_bytes = load_le64(package_data + 72);
    const std::uint64_t kv_offset = load_le64(package_data + 128);
    const std::uint64_t position_count = load_le32(package_data + 20);
    const std::uint64_t kv_capacity = load_le32(package_data + 28);
    const std::uint64_t kv_stride = load_le32(package_data + 52);
    if (declared_bytes != package_bytes || kv_offset >= declared_bytes ||
        position_count == 0 || position_count > 262144 ||
        kv_capacity == 0 || kv_capacity > 262144 || kv_stride == 0 ||
        kv_capacity > (UINT64_MAX / kv_stride) ||
        kv_capacity * kv_stride > declared_bytes - kv_offset) {
        throw std::runtime_error("Q25FUL1/Q25FUL2 DDR or KV bounds are invalid");
    }
    if (reusable && !validate_q25ful2_graph()) {
        throw std::runtime_error(
            "Q25FUL2 does not contain a valid reusable command graph");
    }
    constexpr std::uint64_t kPackageBase = UINT64_C(0x0000001000000000);
    package_kv_first = kPackageBase + kv_offset;
    package_kv_stop = kPackageBase + declared_bytes;
#endif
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

/* Guard telemetry is useful when debugging the reusable Q25FUL2 command
 * graph, but printing and flushing one line for every loaded guard turns the
 * host-side simulator into an I/O benchmark.  Keep the hot path quiet by
 * default; set NPU_SOC_TRACE_PROGRAM_GUARDS=1 when a guard trace is needed. */
bool trace_program_guards_from_environment()
{
    const char *raw = std::getenv("NPU_SOC_TRACE_PROGRAM_GUARDS");
    return raw != nullptr && (*raw == '1' || *raw == 'y' || *raw == 'Y' ||
                              *raw == 't' || *raw == 'T');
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
#ifdef NPU_SOC_QWEN25_INTERACTIVE
    UartEncoder uart_input;
    InteractiveHostBridge interactive_bridge{&uart_input};
#endif
    const std::uint64_t max_cycles = max_cycles_from_environment();
    const std::uint64_t progress_cycles = progress_cycles_from_environment();
    const bool trace_program_guards = trace_program_guards_from_environment();
    const auto wall_start = std::chrono::steady_clock::now();
    ProfileCounters profile_previous;
    bool profile_started = false;
    std::string previous_profile_line;
    AcceptanceSnapshot full_phase_previous;
    AcceptanceSnapshot full_turn_begin;
    std::array<std::uint64_t, 53> group_requant_state_cycles{};
    std::array<std::uint64_t, 4> group_requant_phase_cycles{};
    std::array<std::uint64_t, 256> complex_opcode_cycles{};
    std::uint64_t npu_irq_high_cycles = 0;
    std::uint64_t plic_irq_high_cycles = 0;
    std::uint64_t external_irq_trap_entries = 0;
    bool external_irq_trap_assert_previous = false;
    std::array<std::uint64_t, 8> mif_no_request_engine_mask_cycles{};
    std::array<std::uint64_t, 256> mif_no_request_complex_opcode_cycles{};
    std::array<std::uint64_t, 32> mif_no_request_dma_state_cycles{};
    std::array<std::uint64_t, 256> mif_no_request_dma_opcode_cycles{};
    std::array<std::array<std::uint64_t, 4>, 256>
        mif_no_request_dma_opcode_space_cycles{};
    std::array<std::uint64_t, 4> mif_no_request_dma_space_cycles{};
    std::uint64_t dma_l1_l1_copy_active_cycles = 0;
    std::uint64_t dma_l1_l1_copy_no_request_cycles = 0;
    std::uint64_t last_mif_no_request_cycles = 0;
    const auto group_requant_state_range_cycles = [&](unsigned int first,
                                              unsigned int last) {
        std::uint64_t total = 0;
        for (unsigned int state = first; state <= last; ++state)
            total += group_requant_state_cycles[state];
        return total;
    };
    bool full_turn_started = false;
    std::string previous_full_control_line;
    std::array<std::uint64_t, 4> full_text_previous_cycle{};
    std::array<unsigned int, 4> full_text_next_index{};
    std::vector<TextTokenEvent> full_text_events;
    std::string previous_full_text_control;
    npu_soc_sim::UartTokenTextTimeline interactive_text_timeline;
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
            top.npu_matrix_complex_overlap_cycle_count_o,
            top.npu_any_active_cycle_count_o,
            top.npu_session_active_cycle_count_o,
            top.npu_axi_read_request_count_o,
            top.npu_axi_read_beat_count_o,
            top.npu_axi_write_request_count_o,
            top.npu_axi_write_beat_count_o,
            top.npu_axi_read_write_overlap_cycle_count_o,
            top.soc_ddr_read_beat_count_o,
            top.soc_ddr_write_beat_count_o,
            top.soc_ddr_read_write_overlap_cycle_count_o,
            top.npu_mif_ar_accept_count_o,
            top.npu_mif_r_beat_count_o,
            top.npu_mif_ar_stall_cycle_count_o,
            top.npu_mif_first_r_wait_cycle_count_o,
            top.npu_mif_r_gap_cycle_count_o,
            top.npu_mif_r_backpressure_cycle_count_o,
            top.npu_mif_active_cycle_count_o,
            top.npu_mif_inter_request_idle_cycle_count_o,
            top.npu_mif_dma_request_count_o,
            top.npu_mif_program_request_count_o,
            top.npu_mif_dma_owner_active_cycle_count_o,
            top.npu_mif_program_owner_active_cycle_count_o,
            top.npu_mif_dma_wait_cycle_count_o,
            top.npu_mif_program_wait_cycle_count_o,
            top.npu_mif_dma_valid_idle_cycle_count_o,
            top.npu_mif_program_valid_idle_cycle_count_o,
            top.npu_mif_no_request_idle_cycle_count_o,
            top.npu_program_rsp_ready_o,
            top.npu_program_rsp_valid_o,
            top.npu_control_rsp_ready_o,
            top.npu_control_rsp_valid_o,
            top.npu_descriptor_rsp_ready_o,
            top.npu_descriptor_rsp_valid_o,
            top.npu_program_fetch_state_o,
            top.npu_program_buffer_count_o,
            top.npu_program_skip_remaining_o,
            top.npu_program_fast_skip_target_o,
            top.npu_program_error_status_o,
            top.npu_program_error_addr_o,
            top.npu_program_cursor_o,
            top.npu_program_fetched_o,
            top.npu_program_processed_o,
            top.npu_program_fetch_beats_remaining_o,
            top.npu_program_mif_responses_remaining_o,
            top.npu_control_mif_responses_remaining_o,
            top.npu_descriptor_mif_responses_remaining_o,
            top.npu_control_mif_state_o,
            top.npu_descriptor_mif_state_o,
            top.npu_mif_response_count_o,
            top.npu_axi_read_beats_remaining_o,
            top.npu_axi_read_count_o,
            top.npu_axi_read_issued_o,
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
    const auto acceptance_snapshot = [&](std::uint64_t cycle) {
        return AcceptanceSnapshot{profile_snapshot(cycle), ddr_bursts};
    };
    const auto print_acceptance_delta = [&](const char *kind,
                                            const std::string &marker,
                                            const AcceptanceSnapshot &first,
                                            const AcceptanceSnapshot &last) {
        const auto delta = [](std::uint64_t current, std::uint64_t previous) {
            return current - previous;
        };
        const auto &a = first.profile;
        const auto &b = last.profile;
        const auto &da = first.bursts;
        const auto &db = last.bursts;
        const std::uint64_t active_slots =
            delta(b.matrix_active_pe_slots, a.matrix_active_pe_slots);
        const std::uint64_t available_slots =
            delta(b.matrix_available_pe_slots, a.matrix_available_pe_slots);
        std::cout << "VERILATOR_SOC_QWEN25_FULL_" << kind << ' '
                  << marker.substr(0, marker.empty() ? 0 : marker.size() - 1U)
                  << " interval_sim_cycles=" << delta(b.sim_cycles, a.sim_cycles)
                  << " ddr_read_requests="
                  << delta(db.read_requests, da.read_requests)
                  << " ddr_read_bytes=" << delta(db.read_bytes, da.read_bytes)
                  << " ddr_write_requests="
                  << delta(db.write_requests, da.write_requests)
                  << " ddr_write_bytes=" << delta(db.write_bytes, da.write_bytes)
                  << " kv_read_requests="
                  << delta(db.kv_read_requests, da.kv_read_requests)
                  << " kv_read_bytes=" << delta(db.kv_read_bytes, da.kv_read_bytes)
                  << " kv_write_requests="
                  << delta(db.kv_write_requests, da.kv_write_requests)
                  << " kv_write_bytes=" << delta(db.kv_write_bytes, da.kv_write_bytes)
                  << " commands=" << delta(b.commands, a.commands)
                  << " dma_done=" << delta(b.dma_done, a.dma_done)
                  << " matrix_done=" << delta(b.matrix_done, a.matrix_done)
                  << " complex_done=" << delta(b.complex_done, a.complex_done)
                  << " pe_active_slots=" << active_slots
                  << " pe_available_slots=" << available_slots
                  << " pe_util_ppm="
                  << (available_slots == 0 ? 0 :
                      (active_slots * UINT64_C(1000000)) / available_slots)
                  << " cpu_instructions="
                  << delta(b.cpu_instructions, a.cpu_instructions)
                  << " mif_r_beats="
                  << delta(b.mif_r_beats, a.mif_r_beats)
                  << " mif_first_r_wait="
                  << delta(b.mif_first_r_wait, a.mif_first_r_wait)
                  << " mif_r_gaps="
                  << delta(b.mif_r_gaps, a.mif_r_gaps)
                  << " mif_r_backpressure="
                  << delta(b.mif_r_backpressure, a.mif_r_backpressure)
                  << " mif_dma_requests="
                  << delta(b.mif_dma_requests, a.mif_dma_requests)
                  << " mif_program_requests="
                  << delta(b.mif_program_requests, a.mif_program_requests)
                  << " mif_dma_owner_active="
                  << delta(b.mif_dma_owner_active, a.mif_dma_owner_active)
                  << " mif_program_owner_active="
                  << delta(b.mif_program_owner_active, a.mif_program_owner_active)
                  << " mif_dma_wait="
                  << delta(b.mif_dma_wait, a.mif_dma_wait)
                  << " mif_program_wait="
                  << delta(b.mif_program_wait, a.mif_program_wait)
                  << " mif_dma_valid_idle="
                  << delta(b.mif_dma_valid_idle, a.mif_dma_valid_idle)
                  << " mif_program_valid_idle="
                  << delta(b.mif_program_valid_idle, a.mif_program_valid_idle)
                  << " mif_no_request_idle="
                  << delta(b.mif_no_request_idle, a.mif_no_request_idle)
                  << " program_rsp_ready=" << unsigned(b.program_rsp_ready)
                  << " program_rsp_valid=" << unsigned(b.program_rsp_valid)
                  << " control_rsp_ready=" << unsigned(b.control_rsp_ready)
                  << " control_rsp_valid=" << unsigned(b.control_rsp_valid)
                  << " descriptor_rsp_ready=" << unsigned(b.descriptor_rsp_ready)
                  << " descriptor_rsp_valid=" << unsigned(b.descriptor_rsp_valid)
                  << " program_fetch_state=" << unsigned(b.program_fetch_state)
                  << " program_error_status=" << unsigned(b.program_error_status)
                  << " program_error_addr=0x" << std::hex << b.program_error_addr
                  << " program_cursor=0x" << b.program_cursor << std::dec
                  << " program_fetched=" << b.program_fetched
                  << " program_processed=" << b.program_processed
                  << " program_fetch_beats_remaining="
                  << unsigned(b.program_fetch_beats_remaining)
                  << " program_mif_responses_remaining="
                  << b.program_mif_responses_remaining
                  << " control_mif_responses_remaining="
                  << b.control_mif_responses_remaining
                  << " descriptor_mif_responses_remaining="
                  << b.descriptor_mif_responses_remaining
                  << " control_mif_state=" << unsigned(b.control_mif_state)
                  << " descriptor_mif_state=" << unsigned(b.descriptor_mif_state)
                  << " mif_response_count=" << unsigned(b.mif_response_count)
                  << " axi_read_beats_remaining="
                  << b.axi_read_beats_remaining
                  << " axi_read_count=" << unsigned(b.axi_read_count)
                  << " axi_read_issued=" << unsigned(b.axi_read_issued)
                  << '\n' << std::flush;
    };
    const auto advance_half_cycle = [&]() {
        npu_soc_sim::advance_half_cycle(context, top);
    };
    const auto emit_text_events = [&](unsigned int turn) {
        for (auto &event : full_text_events) {
            if (event.turn != turn || event.emitted) continue;
            std::cout << "SOC_QWEN25_FULL_TOKEN turn=" << event.turn
                      << " index=" << event.index
                      << " token_id=" << event.token
                      << " expected=" << event.expected
                      << " compare_mode=" << event.compare_mode
                      << " overlapped_with_npu=" << event.overlapped << '\n'
                      << "SOC_QWEN25_FULL_TOKEN_PERF turn=" << event.turn
                      << " index=" << event.index
                      << " context_length=" << event.context_length
                      << " program_cycles=" << event.program_cycles << '\n'
                      << "VERILATOR_SOC_QWEN25_FULL_TEXT_TOKEN turn="
                      << event.turn << " index=" << event.index
                      << " token_id=" << event.token
                      << " text_bytes=" << event.text_bytes
                      << " text_complete_cycle=" << event.text_complete_cycle
                      << " interval_cycles=" << event.interval_cycles << '\n';
            event.emitted = true;
        }
        std::cout.flush();
    };

    std::uint64_t last_guard_key = UINT64_MAX;

    top.clk_i = 0;
    top.reset_n_i = 0;
    top.uart0_rxd_i = 1;
    top.eval();
    for (std::uint64_t cycle = 0; cycle < max_cycles; ++cycle) {
        top.clk_i = 0;
        if (cycle == 100) top.reset_n_i = 1;
#ifdef NPU_SOC_QWEN25_INTERACTIVE
        top.uart0_rxd_i = uart_input.next_level();
#else
        top.uart0_rxd_i = 1;
#endif
        top.eval();
        advance_half_cycle();
        if (top.npu_group_requant_state_o != 0U && top.npu_group_requant_state_o != 52U) {
            if (top.npu_group_requant_state_o < group_requant_state_cycles.size())
                ++group_requant_state_cycles[top.npu_group_requant_state_o];
            if (top.npu_group_requant_phase_o < group_requant_phase_cycles.size())
                ++group_requant_phase_cycles[top.npu_group_requant_phase_o];
        }
        if (top.npu_complex_active_o)
            ++complex_opcode_cycles[top.npu_complex_opcode_o];
        // DMA address-space encoding is 0=L1 and 1=DDR. Keep this predicate
        // aligned with mif_no_request_dma_space_cycles[0], which records the
        // L1->L1 bucket. The previous 1/1 comparison accidentally counted
        // DDR->DDR copies, a route the generated NPU programs do not use.
        if (top.npu_dma_active_o && top.npu_dma_ctrl_opcode_o == 0x20U &&
            top.npu_dma_src_space_o == 0U && top.npu_dma_dst_space_o == 0U)
            ++dma_l1_l1_copy_active_cycles;
        top.clk_i = 1;
        top.eval();
        advance_half_cycle();
        const std::uint64_t no_request_cycles =
            top.npu_mif_no_request_idle_cycle_count_o;
        if (no_request_cycles > last_mif_no_request_cycles) {
            const std::uint64_t idle_delta =
                no_request_cycles - last_mif_no_request_cycles;
            const unsigned int engine_mask =
                (top.npu_dma_active_o ? 1U : 0U) |
                (top.npu_matrix_active_o ? 2U : 0U) |
                (top.npu_complex_active_o ? 4U : 0U);
            mif_no_request_engine_mask_cycles[engine_mask] += idle_delta;
            if ((engine_mask & 4U) != 0U)
                mif_no_request_complex_opcode_cycles[
                    top.npu_complex_opcode_o] += idle_delta;
            if ((engine_mask & 1U) != 0U) {
                const unsigned int dma_state =
                    unsigned(top.npu_dma_ctrl_state_o);
                const unsigned int src_space =
                    unsigned(top.npu_dma_src_space_o);
                const unsigned int dst_space =
                    unsigned(top.npu_dma_dst_space_o);
                if (dma_state < mif_no_request_dma_state_cycles.size())
                    mif_no_request_dma_state_cycles[dma_state] += idle_delta;
                const unsigned int dma_opcode =
                    unsigned(top.npu_dma_ctrl_opcode_o);
                mif_no_request_dma_opcode_cycles[dma_opcode] += idle_delta;
                if (src_space < 2U && dst_space < 2U) {
                    const unsigned int dma_space = src_space * 2U + dst_space;
                    mif_no_request_dma_space_cycles[dma_space] += idle_delta;
                    mif_no_request_dma_opcode_space_cycles[dma_opcode][dma_space]
                        += idle_delta;
                }
                if (unsigned(top.npu_dma_ctrl_opcode_o) == 0x20U &&
                    src_space == 0U && dst_space == 0U)
                    dma_l1_l1_copy_no_request_cycles += idle_delta;
            }
        }
        last_mif_no_request_cycles = no_request_cycles;
        if (top.npu_program_error_status_o != 0U) {
            std::cerr << kLogPrefix << "_PROGRAM_DIAG status="
                      << unsigned(top.npu_program_error_status_o)
                      << " error_addr=0x" << std::hex
                      << top.npu_program_error_addr_o
                      << " cursor=0x" << top.npu_program_cursor_o
                      << std::dec << " fetched=" << top.npu_program_fetched_o
                      << " processed=" << top.npu_program_processed_o
                      << " fetch_state="
                      << unsigned(top.npu_program_fetch_state_o)
                      << " fetch_beats="
                      << unsigned(top.npu_program_fetch_beats_remaining_o)
                      << " position=" << top.npu_program_position_o
                      << " valid_tokens=" << top.npu_program_valid_tokens_o
                      << " loaded_guard="
                      << unsigned(top.npu_program_loaded_guard_o)
                      << " guard_take="
                      << unsigned(top.npu_program_loaded_guard_take_o)
                      << " guard_skip="
                      << top.npu_program_loaded_guard_skip_o
                      << " guard_compare="
                      << top.npu_program_loaded_guard_compare_o
                      << " patch_pending="
                      << unsigned(top.npu_program_patch_pending_o)
                      << " patch_target="
                      << unsigned(top.npu_program_patch_target_o)
                      << " patch_length_invalid="
                      << unsigned(top.npu_program_patch_length_invalid_o)
                      << " buffer_count="
                      << top.npu_program_buffer_count_o
                      << " skip_remaining="
                      << top.npu_program_skip_remaining_o
                      << " fast_skip_target="
                      << top.npu_program_fast_skip_target_o
                      << '\n' << std::flush;
            return 2;
        }
        if (trace_program_guards && top.npu_program_loaded_guard_o) {
            const std::uint64_t guard_key =
                (std::uint64_t(top.npu_program_processed_o) << 32U) |
                std::uint64_t(top.npu_program_loaded_guard_compare_o);
            if (guard_key != last_guard_key) {
                std::cout << kLogPrefix << "_PROGRAM_GUARD processed="
                          << top.npu_program_processed_o
                          << " position=" << top.npu_program_position_o
                          << " valid_tokens=" << top.npu_program_valid_tokens_o
                          << " take="
                          << unsigned(top.npu_program_loaded_guard_take_o)
                          << " skip=" << top.npu_program_loaded_guard_skip_o
                          << " compare="
                          << top.npu_program_loaded_guard_compare_o
                          << " state=" << unsigned(top.npu_program_state_o)
                          << " buffer_count="
                          << top.npu_program_buffer_count_o
                          << " fetch_state="
                          << unsigned(top.npu_program_fetch_state_o)
                          << " fast_skip_target="
                          << top.npu_program_fast_skip_target_o << '\n'
                          << std::flush;
                last_guard_key = guard_key;
            }
        } else {
            last_guard_key = UINT64_MAX;
        }
        if (top.npu_irq_signal_o) ++npu_irq_high_cycles;
        if (top.plic_irq_valid_o) ++plic_irq_high_cycles;
        const bool external_irq_trap_assert =
            top.cpu_clint_trap_assert_o && top.plic_irq_valid_o;
        if (external_irq_trap_assert && !external_irq_trap_assert_previous)
            ++external_irq_trap_entries;
        external_irq_trap_assert_previous = external_irq_trap_assert;
        if (top.npu_axi_ar_handshake_o) {
            const std::uint64_t bytes =
                (std::uint64_t(top.npu_axi_arlen_o) + 1U) << top.npu_axi_arsize_o;
            const std::uint64_t kv_bytes = overlap_bytes(
                top.npu_axi_araddr_o, bytes, package_kv_first, package_kv_stop);
            ddr_bursts.read_requests++;
            ddr_bursts.read_bytes += bytes;
            if (kv_bytes != 0) {
                ddr_bursts.kv_read_requests++;
                ddr_bursts.kv_read_bytes += kv_bytes;
            }
        }
        if (top.npu_axi_aw_handshake_o) {
            const std::uint64_t bytes =
                (std::uint64_t(top.npu_axi_awlen_o) + 1U) << top.npu_axi_awsize_o;
            const std::uint64_t kv_bytes = overlap_bytes(
                top.npu_axi_awaddr_o, bytes, package_kv_first, package_kv_stop);
            ddr_bursts.write_requests++;
            ddr_bursts.write_bytes += bytes;
            if (kv_bytes != 0) {
                ddr_bursts.kv_write_requests++;
                ddr_bursts.kv_write_bytes += kv_bytes;
            }
        }
        if (top.reset_n_i) uart.observe(cycle, top.uart0_txd_o != 0);
#ifdef NPU_SOC_QWEN25_INTERACTIVE
        try {
            UartDecoder::ControlEvent text_control;
            if (uart.take_control(&text_control)) uart.begin_token_text(text_control);
            npu_soc_sim::UartTokenTextFrame text_frame;
            if (uart.take_token_text(&text_frame)) {
                const auto row = interactive_text_timeline.accept(text_frame);
                if (row) std::cout << *row << std::flush;
            }
        } catch (const std::exception &error) {
            std::cerr << kLogPrefix << "_PROTOCOL_FAIL " << error.what() << '\n';
            top.final();
            return 1;
        }
#endif
#ifdef NPU_SOC_QWEN25_FULL
        UartDecoder::ControlEvent control;
        if (uart.take_control(&control)) {
            // The imported UART path may mirror a completed transmission.
            // Ignore an immediately repeated telemetry record just as the
            // existing line-level profiler ignores mirrored control lines.
            if (control.payload == previous_full_text_control) continue;
            previous_full_text_control = control.payload;
            TextTokenEvent event;
            unsigned long long program_cycles = 0;
            const int fields = std::sscanf(
                control.payload.c_str(),
                "777;Q25;%u;%u;%u;%u;%u;%u;%u;%u;%llu",
                &event.turn, &event.index, &event.token, &event.expected,
                &event.compare_mode, &event.overlapped, &event.text_bytes,
                &event.context_length, &program_cycles);
            if (fields != 9 || event.turn == 0U || event.turn > 3U ||
                event.index != full_text_next_index[event.turn] ||
                full_text_previous_cycle[event.turn] == 0U ||
                (event.text_bytes != 0U
                     ? control.visible_complete_cycle
                     : control.control_start_cycle) <
                    full_text_previous_cycle[event.turn]) {
                std::cerr << kLogPrefix
                          << "_PROTOCOL_FAIL invalid UART text-token control payload="
                          << control.payload << '\n';
                top.final();
                return 1;
            }
            event.program_cycles = program_cycles;
            event.text_complete_cycle = event.text_bytes != 0U
                ? control.visible_complete_cycle : control.control_start_cycle;
            event.interval_cycles = event.text_complete_cycle -
                                    full_text_previous_cycle[event.turn];
            full_text_previous_cycle[event.turn] = event.text_complete_cycle;
            ++full_text_next_index[event.turn];
            full_text_events.push_back(event);
        }
#endif
        std::string uart_line;
        if (uart.take_line(&uart_line)) {
#ifdef NPU_SOC_QWEN25_INTERACTIVE
            try {
                interactive_text_timeline.observe_line(uart_line, cycle + kUartBitCycles / 2);
                (void)interactive_bridge.handle_line(uart_line);
            } catch (const std::exception &error) {
                std::cerr << kLogPrefix << "_PROTOCOL_FAIL "
                          << error.what() << '\n';
                top.final();
                return 1;
            }
#endif
#ifdef NPU_SOC_QWEN25_FULL
            const std::string turn_begin = "SOC_QWEN25_FULL_TURN_BEGIN ";
            const std::string phase_end = "SOC_QWEN25_FULL_PHASE_END ";
            const std::string turn_end = "SOC_QWEN25_FULL_TURN_END ";
            const bool is_control =
                uart_line.compare(0, turn_begin.size(), turn_begin) == 0 ||
                uart_line.compare(0, phase_end.size(), phase_end) == 0 ||
                uart_line.compare(0, turn_end.size(), turn_end) == 0;
            if (is_control && uart_line != previous_full_control_line) {
                previous_full_control_line = uart_line;
                const AcceptanceSnapshot current = acceptance_snapshot(cycle);
                if (uart_line.compare(0, turn_begin.size(), turn_begin) == 0) {
                    full_phase_previous = current;
                    full_turn_begin = current;
                    full_turn_started = true;
                    const auto turn_position = uart_line.find("turn=");
                    const unsigned int turn = turn_position == std::string::npos
                        ? 0U : static_cast<unsigned int>(std::strtoul(
                            uart_line.c_str() + turn_position + 5U, nullptr, 10));
                    if (turn == 0U || turn > 3U) {
                        std::cerr << kLogPrefix
                                  << "_PROTOCOL_FAIL invalid turn begin\n";
                        top.final();
                        return 1;
                    }
                    full_text_previous_cycle[turn] = cycle;
                    full_text_next_index[turn] = 0U;
                } else if (uart_line.compare(0, phase_end.size(), phase_end) == 0) {
                    if (!full_turn_started) {
                        std::cerr << kLogPrefix
                                  << "_PROTOCOL_FAIL phase before turn\n";
                        top.final();
                        return 1;
                    }
                    print_acceptance_delta("PHASE_COUNTERS", uart_line,
                                           full_phase_previous, current);
                    if (uart_line.find(" phase=decode ") != std::string::npos) {
                        const auto turn_position = uart_line.find("turn=");
                        if (turn_position == std::string::npos) {
                            std::cerr << kLogPrefix
                                      << "_PROTOCOL_FAIL decode phase lacks turn\n";
                            top.final();
                            return 1;
                        }
                        const unsigned int turn = static_cast<unsigned int>(
                            std::strtoul(
                                uart_line.c_str() + turn_position + 5U,
                                nullptr, 10));
                        emit_text_events(turn);
                    }
                    full_phase_previous = current;
                } else {
                    if (!full_turn_started) {
                        std::cerr << kLogPrefix
                                  << "_PROTOCOL_FAIL end before turn\n";
                        top.final();
                        return 1;
                    }
                    print_acceptance_delta("TURN_COUNTERS", uart_line,
                                           full_turn_begin, current);
                    full_turn_started = false;
                }
            }
#endif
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
                    << " matrix_complex_overlap_cycles="
                    << delta(current.matrix_complex_overlap_cycles,
                             profile_previous.matrix_complex_overlap_cycles)
                    << " npu_any_active="
                    << delta(current.any_active, profile_previous.any_active)
                    << " npu_session_active="
                    << delta(current.session_active,
                             profile_previous.session_active)
                    << " npu_axi_ar="
                    << delta(current.axi_read_requests,
                             profile_previous.axi_read_requests)
                    << " npu_axi_read_bytes=" << npu_read_beats * top.npu_axi_data_bytes_o
                    << " npu_axi_aw="
                    << delta(current.axi_write_requests,
                             profile_previous.axi_write_requests)
                    << " npu_axi_write_bytes=" << npu_write_beats * top.npu_axi_data_bytes_o
                    << " npu_axi_read_write_overlap_cycles="
                    << delta(current.axi_read_write_overlap_cycles,
                             profile_previous.axi_read_write_overlap_cycles)
                    << " soc_ddr_read_beats="
                    << delta(current.soc_ddr_read_beats,
                             profile_previous.soc_ddr_read_beats)
                    << " soc_ddr_write_beats="
                    << delta(current.soc_ddr_write_beats,
                             profile_previous.soc_ddr_write_beats)
                    << " soc_ddr_read_bytes="
                    << delta(current.soc_ddr_read_beats,
                             profile_previous.soc_ddr_read_beats) * top.soc_ddr_data_bytes_o
                    << " soc_ddr_write_bytes="
                    << delta(current.soc_ddr_write_beats,
                             profile_previous.soc_ddr_write_beats) * top.soc_ddr_data_bytes_o
                    << " soc_ddr_read_write_overlap_cycles="
                    << delta(current.soc_ddr_read_write_overlap_cycles,
                             profile_previous.soc_ddr_read_write_overlap_cycles)
                    << " cpu_ddr_read_bytes="
                    << (all_read_words >= npu_read_beats * (top.npu_axi_data_bytes_o/8U)
                            ? (all_read_words - npu_read_beats * (top.npu_axi_data_bytes_o/8U)) * 8U : 0U)
                    << " cpu_ddr_write_bytes="
                    << (all_write_words >= npu_write_beats * (top.npu_axi_data_bytes_o/8U)
                            ? (all_write_words - npu_write_beats * (top.npu_axi_data_bytes_o/8U)) * 8U : 0U)
                    << " pe_issues="
                    << delta(current.pe_issues, profile_previous.pe_issues)
                    << " matrix_perf_contract=3 matrix_compute_window_cycles="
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
        // 大阵列仿真的墙钟速度较慢，常规百万拍窗口前保留三个启动检查点。
        // 仍只进入遥测日志，不向实际UART文字流注入进度消息。
        const bool startup_progress = cycle < progress_cycles &&
            (cycle == 10000 || cycle == 100000 || cycle == 500000);
        if (progress_cycles != 0 && cycle != 0 &&
            (startup_progress || cycle % progress_cycles == 0)) {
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
                      << " matrix_complex_overlap_cycles="
                      << top.npu_matrix_complex_overlap_cycle_count_o
                      << " complex_requant="
                      << top.npu_complex_requant_cycle_count_o
                      << " complex_fp32_requant="
                      << top.npu_complex_fp32_requant_cycle_count_o
                      << " complex_norm="
                      << top.npu_complex_norm_cycle_count_o
                      << " complex_dynamic_a8="
                      << top.npu_complex_dynamic_a8_cycle_count_o
                      << " complex_fp32_scale="
                      << top.npu_complex_fp32_scale_cycle_count_o
                      << " complex_fp32_add=" << complex_opcode_cycles[0x89]
                      << " complex_fp32_sum=" << complex_opcode_cycles[0x8a]
                      << " complex_fp32_mac=" << complex_opcode_cycles[0x8b]
                      << " complex_fp32_reduce_mac="
                      << complex_opcode_cycles[0x8e]
                      << " complex_mixed_fma=" << complex_opcode_cycles[0x8f]
                      << " complex_online_softmax_pv="
                      << complex_opcode_cycles[0x90]
                      << " complex_dynamic_a8_opcode="
                      << complex_opcode_cycles[0x91]
                      << " complex_fp32_mul_scale_opcode="
                      << complex_opcode_cycles[0x92]
                      << " complex_other="
                      << top.npu_complex_other_cycle_count_o
                      << " complex_act=" << complex_opcode_cycles[0x80]
                      << " complex_softmax=" << complex_opcode_cycles[0x81]
                      << " complex_rope=" << complex_opcode_cycles[0x83]
                      << " complex_f2i=" << complex_opcode_cycles[0x85]
                      << " complex_add_rescale=" << complex_opcode_cycles[0x86]
                      << " complex_mul_rescale=" << complex_opcode_cycles[0x87]
                      << " complex_argmax=" << complex_opcode_cycles[0x8d]
                      << " npu_any_active="
                      << top.npu_any_active_cycle_count_o
                      << " npu_session_active="
                      << top.npu_session_active_cycle_count_o
                      << " axi_read_requests="
                      << top.npu_axi_read_request_count_o
                      << " axi_read_beats="
                      << top.npu_axi_read_beat_count_o
                      << " axi_write_requests="
                      << top.npu_axi_write_request_count_o
                      << " axi_write_beats="
                      << top.npu_axi_write_beat_count_o
                      << " axi_read_write_overlap_cycles="
                      << top.npu_axi_read_write_overlap_cycle_count_o
                      << " soc_ddr_read_beats="
                      << top.soc_ddr_read_beat_count_o
                      << " soc_ddr_write_beats="
                      << top.soc_ddr_write_beat_count_o
                      << " soc_ddr_read_write_overlap_cycles="
                      << top.soc_ddr_read_write_overlap_cycle_count_o
                      << " soc_ddr_read_bytes="
                      << top.soc_ddr_read_beat_count_o * top.soc_ddr_data_bytes_o
                      << " soc_ddr_write_bytes="
                      << top.soc_ddr_write_beat_count_o * top.soc_ddr_data_bytes_o
                      << " mif_ar=" << top.npu_mif_ar_accept_count_o
                      << " mif_r_beats=" << top.npu_mif_r_beat_count_o
                      << " mif_ar_stall="
                      << top.npu_mif_ar_stall_cycle_count_o
                      << " mif_first_r_wait="
                      << top.npu_mif_first_r_wait_cycle_count_o
                      << " mif_r_gaps=" << top.npu_mif_r_gap_cycle_count_o
                      << " mif_r_backpressure="
                      << top.npu_mif_r_backpressure_cycle_count_o
                      << " mif_active=" << top.npu_mif_active_cycle_count_o
                      << " mif_inter_request_idle="
                      << top.npu_mif_inter_request_idle_cycle_count_o
                      << " mif_dma_requests="
                      << top.npu_mif_dma_request_count_o
                      << " mif_program_requests="
                      << top.npu_mif_program_request_count_o
                      << " mif_dma_owner_active="
                      << top.npu_mif_dma_owner_active_cycle_count_o
                      << " mif_program_owner_active="
                      << top.npu_mif_program_owner_active_cycle_count_o
                      << " mif_dma_wait="
                      << top.npu_mif_dma_wait_cycle_count_o
                      << " mif_program_wait="
                      << top.npu_mif_program_wait_cycle_count_o
                      << " mif_dma_valid_idle="
                      << top.npu_mif_dma_valid_idle_cycle_count_o
                      << " mif_program_valid_idle="
                      << top.npu_mif_program_valid_idle_cycle_count_o
                      << " mif_no_request_idle="
                      << top.npu_mif_no_request_idle_cycle_count_o
                      << " mif_no_req_mask0="
                      << mif_no_request_engine_mask_cycles[0]
                      << " mif_no_req_mask1="
                      << mif_no_request_engine_mask_cycles[1]
                      << " mif_no_req_mask2="
                      << mif_no_request_engine_mask_cycles[2]
                      << " mif_no_req_mask3="
                      << mif_no_request_engine_mask_cycles[3]
                      << " mif_no_req_mask4="
                      << mif_no_request_engine_mask_cycles[4]
                      << " mif_no_req_mask5="
                      << mif_no_request_engine_mask_cycles[5]
                      << " mif_no_req_mask6="
                      << mif_no_request_engine_mask_cycles[6]
                      << " mif_no_req_mask7="
                      << mif_no_request_engine_mask_cycles[7]
                      << " program_rsp_ready=" << unsigned(top.npu_program_rsp_ready_o)
                      << " program_rsp_valid=" << unsigned(top.npu_program_rsp_valid_o)
                      << " control_rsp_ready=" << unsigned(top.npu_control_rsp_ready_o)
                      << " control_rsp_valid=" << unsigned(top.npu_control_rsp_valid_o)
                      << " descriptor_rsp_ready=" << unsigned(top.npu_descriptor_rsp_ready_o)
                      << " descriptor_rsp_valid=" << unsigned(top.npu_descriptor_rsp_valid_o)
                      << " program_fetch_state=" << unsigned(top.npu_program_fetch_state_o)
                      << " program_error_status="
                      << unsigned(top.npu_program_error_status_o)
                      << " program_error_addr=0x" << std::hex
                      << top.npu_program_error_addr_o
                      << " program_cursor=0x" << top.npu_program_cursor_o
                      << std::dec << " program_fetched="
                      << top.npu_program_fetched_o
                      << " program_processed="
                      << top.npu_program_processed_o
                      << " program_fetch_beats_remaining="
                      << unsigned(top.npu_program_fetch_beats_remaining_o)
                      << " program_mif_responses_remaining="
                      << top.npu_program_mif_responses_remaining_o
                      << " control_mif_responses_remaining="
                      << top.npu_control_mif_responses_remaining_o
                      << " descriptor_mif_responses_remaining="
                      << top.npu_descriptor_mif_responses_remaining_o
                      << " control_mif_state=" << unsigned(top.npu_control_mif_state_o)
                      << " descriptor_mif_state=" << unsigned(top.npu_descriptor_mif_state_o)
                      << " mif_response_count=" << unsigned(top.npu_mif_response_count_o)
                      << " axi_read_beats_remaining="
                      << top.npu_axi_read_beats_remaining_o
                      << " axi_read_count=" << unsigned(top.npu_axi_read_count_o)
                      << " axi_read_issued=" << unsigned(top.npu_axi_read_issued_o)
                      << " panel_stalls="
                      << top.npu_matrix_panel_stall_cycle_count_o
                      << " dma_l1_stalls="
                      << top.npu_dma_l1_stall_count_o
                      << " matrix_l1_stalls="
                      << top.npu_matrix_l1_stall_count_o
                      << " complex_l1_stalls="
                      << top.npu_complex_l1_stall_count_o
                      << " pe_issues=" << top.npu_matrix_pe_issue_count_o
                      << " matrix_perf_contract=3 matrix_compute_window_cycles="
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
                      << " group_requant_state=" << unsigned(top.npu_group_requant_state_o)
                      << " group_requant_phase=" << unsigned(top.npu_group_requant_phase_o)
                      << " group_requant_accum_cycles=" << group_requant_phase_cycles[1]
                      << " group_requant_reduce_cycles=" << group_requant_phase_cycles[2]
                      << " group_requant_final_cycles=" << group_requant_phase_cycles[3]
                      << " group_requant_profile_cycles="
                      << (group_requant_state_cycles[5] + group_requant_state_cycles[7] +
                          group_requant_state_cycles[8])
                      << " group_requant_activation_cycles="
                      << (group_requant_state_cycles[9] + group_requant_state_cycles[15])
                      << " group_requant_direct_wait_cycles=" << group_requant_state_cycles[11]
                      << " group_requant_accum_epilogue_cycles="
                      << (group_requant_state_cycles[14] +
                          group_requant_state_range_cycles(16, 24))
                      << " group_requant_reduce_datapath_cycles="
                      << group_requant_state_range_cycles(25, 39)
                      << " group_requant_final_datapath_cycles="
                      << group_requant_state_range_cycles(40, 51)
                      << " npu_irq=" << unsigned(top.npu_irq_signal_o)
                      << " plic_irq=" << unsigned(top.plic_irq_valid_o)
                      << " npu_irq_mask=" << unsigned(top.npu_irq_mask_o)
                      << " npu_irq_status=" << unsigned(top.npu_irq_status_o)
                      << " npu_irq_high_cycles=" << npu_irq_high_cycles
                      << " plic_irq_high_cycles=" << plic_irq_high_cycles
                      << " external_irq_trap_entries="
                      << external_irq_trap_entries
                      << " dma_ctrl_state="
                      << unsigned(top.npu_dma_ctrl_state_o)
                      << " dma_ctrl_opcode="
                      << unsigned(top.npu_dma_ctrl_opcode_o)
                      << " dma_ctrl_src_space="
                      << unsigned(top.npu_dma_src_space_o)
                      << " dma_ctrl_dst_space="
                      << unsigned(top.npu_dma_dst_space_o)
                      << " mcause=0x" << std::hex << top.cpu_mcause_o
                      << std::dec
                      << " pc=0x" << std::hex << top.cpu_if_pc_o << std::dec;
            std::cout << " dma_no_req_l1_l1="
                      << mif_no_request_dma_space_cycles[0]
                      << " dma_no_req_l1_ddr="
                      << mif_no_request_dma_space_cycles[1]
                      << " dma_no_req_ddr_l1="
                      << mif_no_request_dma_space_cycles[2]
                      << " dma_no_req_ddr_ddr="
                      << mif_no_request_dma_space_cycles[3]
                      << " dma_l1_l1_copy_active_cycles="
                      << dma_l1_l1_copy_active_cycles
                      << " dma_l1_l1_copy_no_request_cycles="
                      << dma_l1_l1_copy_no_request_cycles;
            for (unsigned int state = 0;
                 state < mif_no_request_dma_state_cycles.size(); ++state) {
                if (mif_no_request_dma_state_cycles[state] != 0)
                    std::cout << " dma_no_req_state" << state << '='
                              << mif_no_request_dma_state_cycles[state];
            }
            for (unsigned int opcode = 0;
                 opcode < mif_no_request_complex_opcode_cycles.size(); ++opcode) {
                if (mif_no_request_complex_opcode_cycles[opcode] != 0)
                    std::cout << " mif_no_req_complex_opcode" << opcode << '='
                              << mif_no_request_complex_opcode_cycles[opcode];
            }
            for (unsigned int opcode = 0;
                 opcode < mif_no_request_dma_opcode_cycles.size(); ++opcode) {
                if (mif_no_request_dma_opcode_cycles[opcode] != 0)
                    std::cout << " dma_no_req_opcode" << opcode << '='
                              << mif_no_request_dma_opcode_cycles[opcode];
            }
            for (const unsigned int opcode : kDmaSpaceTelemetryOpcodes) {
                for (unsigned int space = 0; space < 4; ++space) {
                    const std::uint64_t cycles =
                        mif_no_request_dma_opcode_space_cycles[opcode][space];
                    if (cycles != 0)
                        std::cout << " dma_no_req_op" << opcode
                                  << "_space" << space << '=' << cycles;
                }
            }
            std::cout << '\n' << std::flush;
        }
        if (uart.passed()) {
            const double wall_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall_start).count();
#ifndef NPU_SOC_QWEN25_MQR4_SMOKE
            const auto tokens = uart.token_count();
#endif
            std::cout << std::fixed << std::setprecision(6)
                      << kLogPrefix << "_PASS sim_cycles=" << cycle
                      << " host_wall_seconds=" << wall_seconds
#ifdef NPU_SOC_QWEN25_MQR4_SMOKE
                      << " host_linear_per_s="
                      << (wall_seconds == 0.0 ? 0.0 : 1.0 / wall_seconds)
#else
                      << " host_token_per_s="
                      << (wall_seconds == 0.0 ? 0.0 : tokens / wall_seconds)
#endif
                      << " group_requant_accum_cycles=" << group_requant_phase_cycles[1]
                      << " group_requant_reduce_cycles=" << group_requant_phase_cycles[2]
                      << " group_requant_final_cycles=" << group_requant_phase_cycles[3]
                      << " group_requant_profile_cycles="
                      << (group_requant_state_cycles[5] + group_requant_state_cycles[7] +
                          group_requant_state_cycles[8])
                      << " group_requant_activation_cycles="
                      << (group_requant_state_cycles[9] + group_requant_state_cycles[15])
                      << " group_requant_direct_wait_cycles=" << group_requant_state_cycles[11]
                      << " group_requant_accum_epilogue_cycles="
                      << (group_requant_state_cycles[14] +
                          group_requant_state_range_cycles(16, 24))
                      << " group_requant_reduce_datapath_cycles="
                      << group_requant_state_range_cycles(25, 39)
                      << " group_requant_final_datapath_cycles="
                      << group_requant_state_range_cycles(40, 51)
                      << " group_requant_scale_mul_cycles="
                      << (group_requant_state_cycles[17] + group_requant_state_cycles[18] +
                          group_requant_state_cycles[30] + group_requant_state_cycles[31] +
                          group_requant_state_cycles[44] + group_requant_state_cycles[45])
                      << " dma_active_cycles="
                      << top.npu_dma_active_cycle_count_o
                      << " matrix_active_cycles="
                      << top.npu_matrix_active_cycle_count_o
                      << " complex_active_cycles="
                      << top.npu_complex_active_cycle_count_o
                      << " matrix_complex_overlap_cycles="
                      << top.npu_matrix_complex_overlap_cycle_count_o
                      << " npu_any_active_cycles="
                      << top.npu_any_active_cycle_count_o
                      << " complex_act=" << complex_opcode_cycles[0x80]
                      << " complex_softmax=" << complex_opcode_cycles[0x81]
                      << " complex_rope=" << complex_opcode_cycles[0x83]
                      << " complex_f2i=" << complex_opcode_cycles[0x85]
                      << " complex_add_rescale=" << complex_opcode_cycles[0x86]
                      << " complex_mul_rescale=" << complex_opcode_cycles[0x87]
                      << " complex_argmax=" << complex_opcode_cycles[0x8d]
                      << " ddr_reads=" << ddr_reads
                      << " ddr_read_requests=" << ddr_bursts.read_requests
                      << " ddr_read_bytes=" << ddr_bursts.read_bytes
                      << " ddr_write_requests=" << ddr_bursts.write_requests
                      << " ddr_write_bytes=" << ddr_bursts.write_bytes
                      << " soc_ddr_read_beats="
                      << top.soc_ddr_read_beat_count_o
                      << " soc_ddr_write_beats="
                      << top.soc_ddr_write_beat_count_o
                      << " soc_ddr_read_bytes="
                      << top.soc_ddr_read_beat_count_o * top.soc_ddr_data_bytes_o
                      << " soc_ddr_write_bytes="
                      << top.soc_ddr_write_beat_count_o * top.soc_ddr_data_bytes_o
                      << " soc_ddr_read_write_overlap_cycles="
                      << top.soc_ddr_read_write_overlap_cycle_count_o
                      << " kv_read_requests=" << ddr_bursts.kv_read_requests
                      << " kv_read_bytes=" << ddr_bursts.kv_read_bytes
                      << " kv_write_requests=" << ddr_bursts.kv_write_requests
                      << " kv_write_bytes=" << ddr_bursts.kv_write_bytes
                      << " accepted=" << top.npu_command_accept_count_o
                      << " dma_done=" << top.npu_dma_done_count_o
                      << " matrix_done=" << top.npu_matrix_done_count_o
                      << " complex_done=" << top.npu_complex_done_count_o
                      << " axi_read_requests="
                      << top.npu_axi_read_request_count_o
                      << " axi_read_beats="
                      << top.npu_axi_read_beat_count_o
                      << " axi_write_requests="
                      << top.npu_axi_write_request_count_o
                      << " axi_write_beats="
                      << top.npu_axi_write_beat_count_o
                      << " axi_read_write_overlap_cycles="
                      << top.npu_axi_read_write_overlap_cycle_count_o
                      << " mif_ar=" << top.npu_mif_ar_accept_count_o
                      << " mif_r_beats=" << top.npu_mif_r_beat_count_o
                      << " mif_ar_stall="
                      << top.npu_mif_ar_stall_cycle_count_o
                      << " mif_first_r_wait="
                      << top.npu_mif_first_r_wait_cycle_count_o
                      << " mif_r_gaps=" << top.npu_mif_r_gap_cycle_count_o
                      << " mif_r_backpressure="
                      << top.npu_mif_r_backpressure_cycle_count_o
                      << " mif_active=" << top.npu_mif_active_cycle_count_o
                      << " mif_inter_request_idle="
                      << top.npu_mif_inter_request_idle_cycle_count_o
                      << " mif_dma_requests="
                      << top.npu_mif_dma_request_count_o
                      << " mif_program_requests="
                      << top.npu_mif_program_request_count_o
                      << " mif_dma_owner_active="
                      << top.npu_mif_dma_owner_active_cycle_count_o
                      << " mif_program_owner_active="
                      << top.npu_mif_program_owner_active_cycle_count_o
                      << " mif_dma_wait="
                      << top.npu_mif_dma_wait_cycle_count_o
                      << " mif_program_wait="
                      << top.npu_mif_program_wait_cycle_count_o
                      << " mif_dma_valid_idle="
                      << top.npu_mif_dma_valid_idle_cycle_count_o
                      << " mif_program_valid_idle="
                      << top.npu_mif_program_valid_idle_cycle_count_o
                      << " mif_no_request_idle="
                      << top.npu_mif_no_request_idle_cycle_count_o
                      << " program_rsp_ready=" << unsigned(top.npu_program_rsp_ready_o)
                      << " program_rsp_valid=" << unsigned(top.npu_program_rsp_valid_o)
                      << " control_rsp_ready=" << unsigned(top.npu_control_rsp_ready_o)
                      << " control_rsp_valid=" << unsigned(top.npu_control_rsp_valid_o)
                      << " descriptor_rsp_ready=" << unsigned(top.npu_descriptor_rsp_ready_o)
                      << " descriptor_rsp_valid=" << unsigned(top.npu_descriptor_rsp_valid_o)
                      << " program_fetch_state=" << unsigned(top.npu_program_fetch_state_o)
                      << " program_error_status="
                      << unsigned(top.npu_program_error_status_o)
                      << " program_error_addr=0x" << std::hex
                      << top.npu_program_error_addr_o
                      << " program_cursor=0x" << top.npu_program_cursor_o
                      << std::dec << " program_fetched="
                      << top.npu_program_fetched_o
                      << " program_processed="
                      << top.npu_program_processed_o
                      << " program_fetch_beats_remaining="
                      << unsigned(top.npu_program_fetch_beats_remaining_o)
                      << " program_mif_responses_remaining="
                      << top.npu_program_mif_responses_remaining_o
                      << " control_mif_responses_remaining="
                      << top.npu_control_mif_responses_remaining_o
                      << " descriptor_mif_responses_remaining="
                      << top.npu_descriptor_mif_responses_remaining_o
                      << " control_mif_state=" << unsigned(top.npu_control_mif_state_o)
                      << " descriptor_mif_state=" << unsigned(top.npu_descriptor_mif_state_o)
                      << " mif_response_count=" << unsigned(top.npu_mif_response_count_o)
                      << " axi_read_beats_remaining="
                      << top.npu_axi_read_beats_remaining_o
                      << " axi_read_count=" << unsigned(top.npu_axi_read_count_o)
                      << " axi_read_issued=" << unsigned(top.npu_axi_read_issued_o)
                      << " dma_active="
                      << top.npu_dma_active_cycle_count_o
                      << " matrix_active="
                      << top.npu_matrix_active_cycle_count_o
                      << " matrix_complex_overlap_cycles="
                      << top.npu_matrix_complex_overlap_cycle_count_o
                      << " matrix_perf_contract=3 matrix_compute_window_cycles="
                      << top.npu_matrix_compute_window_cycle_count_o
                      << " matrix_active_step_cycles="
                      << top.npu_matrix_active_step_cycle_count_o
                      << " matrix_active_pe_slots="
                      << top.npu_matrix_active_pe_slot_count_o
                      << " matrix_available_pe_slots="
                      << top.npu_matrix_available_pe_slot_count_o
                      << " dma_matrix_overlap_cycles="
                      << top.npu_dma_matrix_overlap_cycle_count_o
                      << " panel_stalls="
                      << top.npu_matrix_panel_stall_cycle_count_o
                      << " dma_l1_stalls="
                      << top.npu_dma_l1_stall_count_o
                      << " matrix_l1_stalls="
                      << top.npu_matrix_l1_stall_count_o
                      << " complex_l1_stalls="
                      << top.npu_complex_l1_stall_count_o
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
                      << " transcript=" << uart.transcript()
                      << " npu_irq_high_cycles=" << npu_irq_high_cycles
                      << " plic_irq_high_cycles=" << plic_irq_high_cycles
                      << " external_irq_trap_entries="
                      << external_irq_trap_entries
                      << " mcause=0x" << std::hex << top.cpu_mcause_o
                      << std::dec << '\n';
            top.final();
            ::munmap(const_cast<std::uint8_t *>(package_data), package_bytes);
            return 1;
        }
        if (context.gotFinish()) break;
    }
    std::cerr << kLogPrefix
              << (context.gotFinish() ? "_RTL_FINISH_WITHOUT_CHAT_RESULT" : "_TIMEOUT")
              << " ddr_reads=" << ddr_reads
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
