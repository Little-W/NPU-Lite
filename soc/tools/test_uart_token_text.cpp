#include "../sim/verilator/npu_soc_uart_token_text.h"
#include <cassert>
#include <iostream>

using namespace npu_soc_sim;
int main() {
    // 在控制行的每个字节之间插入遥测，宿主仍须读到一条完整 TURN_END。
    const std::string end = "SOC_QWEN25_CHAT_TURN_END turn=1 generated_tokens=58 "
        "stopped_on_eos=1 retained_context=103 wall_cycles=2230973283\n";
    for (std::size_t split=0; split<end.size(); ++split) {
        UartProtocolLineBuffer lines;
        std::ostringstream output;
        for (std::size_t i=0; i<end.size(); ++i) {
            if (i==split) output << "VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=2231000000\n";
            if (auto completed=lines.push(end[i])) output << *completed;
        }
        assert(output.str()=="VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=2231000000\n"+end);
        // 同一缓冲继续接收第二轮，不能残留上轮字节。
        for (char byte : std::string("SOC_QWEN25_CHAT_READY position_count=32768\n")) {
            if (auto completed=lines.push(byte)) assert(*completed=="SOC_QWEN25_CHAT_READY position_count=32768\n");
        }
    }
    UartTokenTextCapture capture;
    UartTokenTextTimeline timeline;
    timeline.observe_line("SOC_QWEN25_CHAT_TURN_BEGIN turn=9 input_tokens=30\n", 100);
    auto send = [&](unsigned index, std::string bytes, std::uint64_t at) {
        capture.begin("777;Q25T;9;" + std::to_string(index) + ";12;31;42;1;" +
                      std::to_string(bytes.size()), at);
        for (unsigned char byte : bytes) assert(capture.consume(++at, byte));
        UartTokenTextFrame frame;
        assert(capture.take(&frame));
        assert(!capture.take(&frame));
        assert(frame.bytes == bytes);
        return frame;
    };
    auto frame = send(0, "\xe6", 200);
    auto row = timeline.accept(frame);
    assert(row && row->find("text_hex=e6 ") != std::string::npos);
    assert(row->find("text_elapsed_cycles=101") != std::string::npos);
    assert(!timeline.accept(frame));
    timeline.observe_line("SOC_QWEN25_CHAT_TURN_BEGIN turn=9 input_tokens=30\n", 210);
    row = timeline.accept(send(1, "\x82\xa8", 300));
    assert(row && row->find("text_interval_cycles=101") != std::string::npos);
    row = timeline.accept(send(2, std::string("\033\a\0\n", 4), 400));
    assert(row && row->find("text_hex=1b07000a ") != std::string::npos);
    row = timeline.accept(send(3, "", 500));
    assert(row && row->find("text_complete_cycle=404") != std::string::npos);
    assert(row->find("serial_complete_cycle=500") != std::string::npos);
    bool rejected = false;
    try { timeline.accept(send(8, "x", 600)); } catch (...) { rejected = true; }
    assert(rejected);
    for (const auto *bad : {"777;Q25T;1", "777;Q25T;1;0;0;0;0;0;4097",
                           "777;Q25T;1;0;0;0;0;2;0", "777;Q25T;1;0;0;0;0;0;-1",
                           "777;Q25T;1;0;0;0;0;0;0;9"}) {
        rejected = false;
        try { capture.begin(bad, 900); } catch (...) { rejected = true; }
        assert(rejected);
    }
    timeline.observe_line("SOC_QWEN25_CHAT_CLEARED\n", 1000);
    timeline.observe_line("SOC_QWEN25_CHAT_TURN_BEGIN turn=9 input_tokens=30\n", 1100);
    assert(timeline.accept(send(0, "A", 1200)));
    std::cout << "UART_TOKEN_TEXT_CAPTURE_TIMELINE_PASS\n";
}
