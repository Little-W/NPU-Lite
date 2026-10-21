`timescale 1ns/1ps

`ifndef NPU_SOC_AXI_DATA_WIDTH
`define NPU_SOC_AXI_DATA_WIDTH 256
`endif
`ifndef NPU_SOC_SYSTEM_DATA_WIDTH
`define NPU_SOC_SYSTEM_DATA_WIDTH 256
`endif
module tb_npu_rv64_soc_chat_vcs #(
    parameter int NPU_AXI_DATA_WIDTH=`NPU_SOC_AXI_DATA_WIDTH,
    parameter int SYSTEM_AXI_DATA_WIDTH=`NPU_SOC_SYSTEM_DATA_WIDTH
);
    localparam longint unsigned DEFAULT_MAX_CYCLES = 64'd1000000000000;
    localparam longint unsigned DEFAULT_PROGRESS_CYCLES = 64'd1000000;
    localparam longint unsigned UART_BIT_CYCLES = 64'd8;

    import "DPI-C" function longint unsigned npu_soc_ddr_read_count();
    import "DPI-C" function longint unsigned npu_soc_host_milliseconds();
    import "DPI-C" function int npu_soc_uart_byte(input int unsigned value);

    logic clk;
    logic reset_n;
    logic uart_txd;
    logic npu_accept_new_cmd;
    logic npu_core_idle;
    logic npu_wdt_reset_req;
    logic npu_irq;

    longint unsigned cycle_count;
    longint unsigned max_cycles;
    longint unsigned progress_cycles;
    longint unsigned next_progress_cycle;
    longint unsigned command_accept_count;
    longint unsigned dma_done_count;
    longint unsigned matrix_done_count;
    longint unsigned complex_done_count;

    typedef enum logic [1:0] {
        UART_IDLE,
        UART_DATA,
        UART_STOP
    } uart_state_t;
    uart_state_t uart_state;
    logic uart_previous;
    longint unsigned uart_next_sample;
    int unsigned uart_bit;
    int unsigned uart_value;
    int uart_status;

    npu_rv64_soc_top #(
        .NPU_AXI_DATA_WIDTH(NPU_AXI_DATA_WIDTH),.SYSTEM_AXI_DATA_WIDTH(SYSTEM_AXI_DATA_WIDTH),
        .ENABLE_NPU_AXI(1'b1),
        .ENABLE_DDR_SIM(1'b1),
        .DDR_SIM_ENABLE_TIMING(1'b1),
        .DDR_SIM_T_CCD(1),
        .INIT_ITCM(1'b1),
        .ITCM_INIT_FILE(
            "soc/sw/apps/qwen3_chat/build/qwen3_chat_itcm.mem"),
        .INIT_DTCM(1'b1),
        .DTCM_INIT_FILE(
            "soc/sw/apps/qwen3_chat/build/qwen3_chat_dtcm.mem")
    ) u_dut (
        .clk_i(clk),
        .reset_n_i(reset_n),
        .low_speed_clk_i(clk),
        .uart0_rxd_i(1'b1),
        .uart0_txd_o(uart_txd),
        .npu_accept_new_cmd_o(npu_accept_new_cmd),
        .npu_core_idle_o(npu_core_idle),
        .npu_wdt_reset_req_o(npu_wdt_reset_req),
        .npu_irq_o(npu_irq)
    );

    initial begin
        $display("SOC_DDR_MODEL enabled=1 timing=1 banks=8 row_bytes=8192 t_rcd=6 t_cl=6 t_rp=6 t_ccd=1");
    end

    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    initial begin
        reset_n = 1'b0;
        repeat (100) @(posedge clk);
        #1 reset_n = 1'b1;
    end

    initial begin
        max_cycles = DEFAULT_MAX_CYCLES;
        progress_cycles = DEFAULT_PROGRESS_CYCLES;
        void'($value$plusargs("NPU_SOC_MAX_CYCLES=%d", max_cycles));
        void'($value$plusargs(
            "NPU_SOC_PROGRESS_CYCLES=%d", progress_cycles));
        next_progress_cycle = progress_cycles;
        cycle_count = 0;
        command_accept_count = 0;
        dma_done_count = 0;
        matrix_done_count = 0;
        complex_done_count = 0;
        uart_state = UART_IDLE;
        uart_previous = 1'b1;
        uart_next_sample = 0;
        uart_bit = 0;
        uart_value = 0;
        uart_status = 0;
    end

    always @(posedge clk) begin
        if (!reset_n) begin
            cycle_count = 0;
            next_progress_cycle = progress_cycles;
            command_accept_count = 0;
            dma_done_count = 0;
            matrix_done_count = 0;
            complex_done_count = 0;
            uart_state = UART_IDLE;
            uart_previous = 1'b1;
            uart_next_sample = 0;
            uart_bit = 0;
            uart_value = 0;
        end else begin
            cycle_count = cycle_count + 1;
            if (u_dut.u_npu.cmd_accepted)
                command_accept_count = command_accept_count + 1;
            if (u_dut.u_npu.dma_done_valid && u_dut.u_npu.dma_done_ready)
                dma_done_count = dma_done_count + 1;
            if (u_dut.u_npu.matrix_done_valid &&
                u_dut.u_npu.matrix_done_ready)
                matrix_done_count = matrix_done_count + 1;
            if (u_dut.u_npu.complex_done_valid &&
                u_dut.u_npu.complex_done_ready)
                complex_done_count = complex_done_count + 1;

            if (progress_cycles != 0 &&
                cycle_count >= next_progress_cycle) begin
                $display(
                    "VCS_SOC_QWEN_CHAT_PROGRESS sim_cycles=%0d host_wall_ms=%0d accepted=%0d dma_done=%0d matrix_done=%0d complex_done=%0d ddr_reads=%0d pc=0x%016h",
                    cycle_count, npu_soc_host_milliseconds(),
                    command_accept_count, dma_done_count,
                    matrix_done_count, complex_done_count,
                    npu_soc_ddr_read_count(),
                    u_dut.u_soc.u_core.u_ifu.u_ifu_ifetch.pc_o);
                next_progress_cycle = next_progress_cycle + progress_cycles;
            end

            if (cycle_count >= max_cycles) begin
                $display(
                    "VCS_SOC_QWEN_CHAT_TIMEOUT sim_cycles=%0d host_wall_ms=%0d accepted=%0d dma_done=%0d matrix_done=%0d complex_done=%0d ddr_reads=%0d pc=0x%016h mcause=0x%016h",
                    cycle_count, npu_soc_host_milliseconds(),
                    command_accept_count, dma_done_count,
                    matrix_done_count, complex_done_count,
                    npu_soc_ddr_read_count(),
                    u_dut.u_soc.u_core.u_ifu.u_ifu_ifetch.pc_o,
                    u_dut.u_soc.u_core.u_csr.mcause);
                $finish;
            end

            case (uart_state)
                UART_IDLE: begin
                    if (uart_previous && !uart_txd) begin
                        uart_state = UART_DATA;
                        uart_next_sample = cycle_count + UART_BIT_CYCLES +
                            UART_BIT_CYCLES / 2;
                        uart_bit = 0;
                        uart_value = 0;
                    end
                end
                UART_DATA: begin
                    if (cycle_count >= uart_next_sample) begin
                        if (uart_txd)
                            uart_value = uart_value | (1 << uart_bit);
                        uart_bit = uart_bit + 1;
                        uart_next_sample =
                            uart_next_sample + UART_BIT_CYCLES;
                        if (uart_bit == 8)
                            uart_state = UART_STOP;
                    end
                end
                default: begin
                    if (cycle_count >= uart_next_sample) begin
                        if (!uart_txd) begin
                            $fatal(1,
                                "VCS_SOC_QWEN_CHAT_UART_FRAMING_ERROR cycle=%0d",
                                cycle_count);
                        end
                        uart_status = npu_soc_uart_byte(uart_value);
                        uart_state = UART_IDLE;
                        if (uart_status > 0) begin
                            $display(
                                "VCS_SOC_QWEN_CHAT_PASS sim_cycles=%0d host_wall_ms=%0d accepted=%0d dma_done=%0d matrix_done=%0d complex_done=%0d ddr_reads=%0d",
                                cycle_count, npu_soc_host_milliseconds(),
                                command_accept_count, dma_done_count,
                                matrix_done_count, complex_done_count,
                                npu_soc_ddr_read_count());
                            $finish;
                        end else if (uart_status < 0) begin
                            $fatal(1,
                                "VCS_SOC_QWEN_CHAT_FIRMWARE_FAIL cycle=%0d",
                                cycle_count);
                        end
                    end
                end
            endcase
            uart_previous = uart_txd;
        end
    end
endmodule
