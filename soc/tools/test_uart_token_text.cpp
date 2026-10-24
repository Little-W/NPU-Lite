#include "../sim/verilator/npu_soc_uart_token_text.h"
#include <cassert>
#include <iostream>

using namespace npu_soc_sim;
int main() {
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
