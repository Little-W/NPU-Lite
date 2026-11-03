#ifndef NPU_SOC_UART_TOKEN_TEXT_H
#define NPU_SOC_UART_TOKEN_TEXT_H
#include <array>
#include <charconv>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace npu_soc_sim {
// UART 控制行逐字节到达，但宿主遥测也写 stdout。只发布完整行，避免进度记录
// 插入 TURN_END/READY 的字段中。token 文字帧仍按自身长度即时输出，不经过此缓冲。
class UartProtocolLineBuffer {
public:
    std::optional<std::string> push(char byte) {
        pending_.push_back(byte);
        if (byte != '\n') return std::nullopt;
        std::string completed;
        completed.swap(pending_);
        return completed;
    }
private:
    std::string pending_;
};

struct UartTokenTextFrame {
    std::uint32_t turn{}, index{}, token{}, context{}, overlapped{}, count{};
    std::uint64_t program_cycles{}, complete_cycle{};
    std::string bytes;
};

// OSC头声明长度，紧接其后的原始UART字节只作为数据，不解析ESC、BEL或换行。
class UartTokenTextCapture {
public:
    static std::uint64_t number(std::string_view field) {
        std::uint64_t value{};
        const auto result = std::from_chars(field.data(), field.data() + field.size(), value);
        if (field.empty() || result.ec != std::errc{} || result.ptr != field.data() + field.size())
            throw std::runtime_error("invalid UART text integer");
        return value;
    }
    void begin(std::string_view payload, std::uint64_t cycle) {
        constexpr std::string_view prefix = "777;Q25T;";
        if (remaining_ || ready_ || payload.substr(0, prefix.size()) != prefix)
            throw std::runtime_error("invalid or overlapping UART text header");
        payload.remove_prefix(prefix.size());
        std::array<std::uint64_t, 7> fields{};
        for (std::size_t i = 0; i < fields.size(); ++i) {
            const auto split = payload.find(';');
            if ((i + 1 == fields.size()) != (split == std::string_view::npos))
                throw std::runtime_error("invalid UART text field count");
            fields[i] = number(payload.substr(0, split));
            if (split != std::string_view::npos) payload.remove_prefix(split + 1);
        }
        for (auto i : {0, 1, 2, 3, 5, 6})
            if (fields[i] > UINT32_MAX) throw std::runtime_error("UART text integer overflow");
        if (!fields[0] || fields[5] > 1 || fields[6] > 4096)
            throw std::runtime_error("UART text value out of range");
        frame_ = {std::uint32_t(fields[0]), std::uint32_t(fields[1]),
            std::uint32_t(fields[2]), std::uint32_t(fields[3]),
            std::uint32_t(fields[5]), std::uint32_t(fields[6]), fields[4], cycle, {}};
        remaining_ = frame_.count;
        ready_ = remaining_ == 0;
    }
    bool consume(std::uint64_t cycle, std::uint8_t byte) {
        if (!remaining_) return false;
        frame_.bytes.push_back(static_cast<char>(byte));
        frame_.complete_cycle = cycle;
        ready_ = --remaining_ == 0;
        return true;
    }
    bool take(UartTokenTextFrame *frame) {
        if (!ready_) return false;
        *frame = frame_;
        ready_ = false;
        return true;
    }
private:
    UartTokenTextFrame frame_{};
    std::uint32_t remaining_{};
    bool ready_{};
};

class UartTokenTextTimeline {
public:
    void observe_line(const std::string &line, std::uint64_t cycle) {
        constexpr std::string_view prefix = "SOC_QWEN25_CHAT_TURN_BEGIN turn=";
        if (line == "SOC_QWEN25_CHAT_CLEARED\n") states_.clear();
        if (line.compare(0, prefix.size(), prefix) != 0) return;
        const std::string_view suffix(line.data() + prefix.size(), line.size() - prefix.size());
        const auto turn = UartTokenTextCapture::number(suffix.substr(0, suffix.find(' ')));
        if (turn == 0 || turn > UINT32_MAX) throw std::runtime_error("invalid UART turn");
        // 镜像TURN_BEGIN不能重置已经开始的时间线。
        states_.try_emplace(std::uint32_t(turn), State{cycle, cycle, 0, {}});
    }
    std::optional<std::string> accept(const UartTokenTextFrame &frame) {
        auto position = states_.find(frame.turn);
        if (position == states_.end()) throw std::runtime_error("UART text before turn begin");
        auto &state = position->second;
        if (state.next && frame.index == state.next - 1 && frame.token == state.last.token &&
            frame.context == state.last.context && frame.program_cycles == state.last.program_cycles &&
            frame.overlapped == state.last.overlapped && frame.bytes == state.last.bytes)
            return std::nullopt;
        if (frame.index != state.next || frame.complete_cycle < state.previous ||
            frame.bytes.size() != frame.count)
            throw std::runtime_error("non-contiguous UART text frame");
        const auto complete = frame.count ? frame.complete_cycle : state.previous;
        std::ostringstream output;
        output << "SOC_QWEN25_CHAT_TOKEN turn=" << frame.turn << " index=" << frame.index
            << " token=" << frame.token << " context=" << frame.context
            << " program_cycles=" << frame.program_cycles
            << " overlapped_with_npu=" << frame.overlapped << " uart_text=1 text_bytes="
            << frame.count << " text_hex=";
        constexpr char hex[] = "0123456789abcdef";
        for (unsigned char byte : frame.bytes) output << hex[byte >> 4] << hex[byte & 15];
        output << " text_complete_cycle=" << complete
            << " text_interval_cycles=" << complete - state.previous
            << " text_elapsed_cycles=" << complete - state.start
            << " serial_complete_cycle=" << frame.complete_cycle << '\n';
        state.previous = complete;
        state.last = frame;
        ++state.next;
        return output.str();
    }
private:
    struct State { std::uint64_t start, previous; std::uint32_t next; UartTokenTextFrame last; };
    std::unordered_map<std::uint32_t, State> states_;
};
} // namespace npu_soc_sim
#endif
