#include "Vtb_npu_rv64_soc.h"
#include "verilated.h"
#include "npu_soc_sim_clock.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#ifndef NPU_SOC_VERILATOR_THREADS
#define NPU_SOC_VERILATOR_THREADS 1
#endif

namespace {

constexpr std::uint64_t kDefaultMaxCycles = 2000000;
constexpr std::uint64_t kUartBitCycles = 8;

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
                if (level) {
                    value_ |= static_cast<unsigned int>(1u << bit_);
                }
                ++bit_;
                next_sample_ += kUartBitCycles;
                if (bit_ == 8) {
                    state_ = State::Stop;
                }
            } else {
                if (!level) {
                    framing_error_ = true;
                }
                transcript_.push_back(static_cast<char>(value_));
                state_ = State::Idle;
            }
        }
        previous_ = level;
    }

    bool passed() const
    {
        return transcript_.find("SOC_NPU_SMOKE_PASS\n") != std::string::npos;
    }

    bool failed() const
    {
        const auto failure = transcript_.find("SOC_NPU_SMOKE_FAIL:");
        return framing_error_ ||
               (failure != std::string::npos &&
                transcript_.find('\n', failure) != std::string::npos);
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

std::uint64_t max_cycles_from_environment()
{
    const char *raw = std::getenv("NPU_SOC_MAX_CYCLES");
    if (raw == nullptr || *raw == '\0') {
        return kDefaultMaxCycles;
    }
    char *end = nullptr;
    const auto value = std::strtoull(raw, &end, 0);
    return end != raw && *end == '\0' && value != 0
        ? value : kDefaultMaxCycles;
}

}  // namespace

int main(int argc, char **argv)
{
    VerilatedContext context;
    context.commandArgs(argc, argv);
    context.threads(NPU_SOC_VERILATOR_THREADS);
    Vtb_npu_rv64_soc top{&context};
    UartDecoder uart;
    const std::uint64_t max_cycles = max_cycles_from_environment();
    const auto advance_half_cycle = [&]() {
        npu_soc_sim::advance_half_cycle(context, top);
    };

    top.clk_i = 0;
    top.reset_n_i = 0;
    top.eval();
    for (std::uint64_t cycle = 0; cycle < max_cycles; ++cycle) {
        top.clk_i = 0;
        if (cycle == 100) {
            top.reset_n_i = 1;
        }
        top.eval();
        advance_half_cycle();
        top.clk_i = 1;
        top.eval();
        advance_half_cycle();
        if (top.reset_n_i) {
            uart.observe(cycle, top.uart0_txd_o != 0);
        }
        if (uart.passed()) {
            // Four model commands, one DMA fence and three event-rearm
            // commands belong to the generated persistent-session entry.
            if (top.npu_command_accept_count_o != 8 ||
                top.npu_dma_done_count_o != 4 ||
                top.npu_matrix_done_count_o != 1) {
                std::cerr << "\nVERILATOR_SOC_SMOKE_PROTOCOL_FAIL"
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
                return 1;
            }
            if (top.ddr_model_enabled_o &&
                (!top.npu_ddr_read_count_o || !top.npu_ddr_write_count_o)) {
                std::cerr << "VERILATOR_SOC_SMOKE_DDR_NOT_EXERCISED\n";
                top.final();
                return 1;
            }
            if(top.npu_native_dma_task_count_o<3) {
                std::cerr << "VERILATOR_SOC_NATIVE_DMA_COVERAGE_FAIL tasks="
                          << unsigned(top.npu_native_dma_task_count_o) << '\n';
                top.final();return 1;
            }
            std::cout << "VERILATOR_SOC_SMOKE_PASS cycles=" << cycle
                      << " accepted=8 dma_done=4 matrix_done=1"
                      << " native_dma_tasks=" << unsigned(top.npu_native_dma_task_count_o)
                      << " ddr_timing=" << unsigned(top.ddr_model_enabled_o)
                      << " ddr_read_transactions=" << top.npu_ddr_read_count_o
                      << " ddr_write_transactions=" << top.npu_ddr_write_count_o
                      << " clock_hz=" << npu_soc_sim::clock_hz << '\n';
            top.final();
            return 0;
        }
        if (uart.failed()) {
            std::cerr << "\nVERILATOR_SOC_SMOKE_FAIL cycles=" << cycle
                      << " transcript=" << uart.transcript() << '\n';
            top.final();
            return 1;
        }
        if (context.gotFinish()) {
            break;
        }
    }
    std::cerr << "\nVERILATOR_SOC_SMOKE_TIMEOUT transcript="
              << uart.transcript()
              << " accept=" << static_cast<unsigned int>(top.npu_accept_new_cmd_o)
              << " idle=" << static_cast<unsigned int>(top.npu_core_idle_o)
              << " wdt=" << static_cast<unsigned int>(top.npu_wdt_reset_req_o)
              << " npu_irq=" << static_cast<unsigned int>(top.npu_irq_o)
              << " if_pc=0x" << std::hex << top.cpu_if_pc_o
              << " dispatch_pc=0x" << top.cpu_dispatch_pc_o
              << " if_inst=0x" << top.cpu_if_inst_o
              << " if_valid=" << std::dec
              << static_cast<unsigned int>(top.cpu_if_inst_valid_o)
              << " x10=0x" << std::hex << top.cpu_x10_o
              << " x1=0x" << top.cpu_x1_o
              << " x2=0x" << top.cpu_x2_o
              << " x14=0x" << top.cpu_x14_o
              << " x15=0x" << top.cpu_x15_o
              << " x16=0x" << top.cpu_x16_o
              << " mtvec=0x" << top.cpu_mtvec_o
              << " mepc=0x" << top.cpu_mepc_o
              << " mcause=0x" << top.cpu_mcause_o
              << " ctrl_stall=0x" << static_cast<unsigned int>(top.cpu_ctrl_stall_o)
              << " dispatch_stall="
              << static_cast<unsigned int>(top.cpu_dispatch_stall_o)
              << " irs_stall=" << static_cast<unsigned int>(top.cpu_irs_stall_o)
              << " axi_state=0x" << static_cast<unsigned int>(top.cpu_axi_state_o)
              << '\n';
    top.final();
    return 2;
}
