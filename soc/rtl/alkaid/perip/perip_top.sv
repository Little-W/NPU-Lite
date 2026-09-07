`include "defines.svh"

// APB 外设顶层
// 每个外设都由独立参数控制生成关闭外设时，本模块仍对该 APB 槽位提供固定
// PREADY、PRDATA、PSLVERR 和引脚默认值，使地址译码和中断向量保持确定，且
// 综合会删除未启用外设的全部功能逻辑GPIO 复用选择集中在文件末尾，方便
// 软件寄存器控制与 PWM、UART、I2C、SPI 专用功能共存
module perip_top #(
    parameter APB_DEV_COUNT        = 9,
    parameter APB_SLAVE_ADDR_WIDTH = 12,
    parameter BUS_DATA_WIDTH       = 32,
    parameter bit ENABLE_PERIP_TIMER = `ENABLE_PERIP_TIMER,
    parameter bit ENABLE_PERIP_SPI   = `ENABLE_PERIP_SPI,
    parameter bit ENABLE_PERIP_I2C0  = `ENABLE_PERIP_I2C0,
    parameter bit ENABLE_PERIP_I2C1  = `ENABLE_PERIP_I2C1,
    parameter bit ENABLE_PERIP_UART0 = `ENABLE_PERIP_UART0,
    parameter bit ENABLE_PERIP_UART1 = `ENABLE_PERIP_UART1,
    parameter bit ENABLE_PERIP_GPIO0 = `ENABLE_PERIP_GPIO0,
    parameter bit ENABLE_PERIP_GPIO1 = `ENABLE_PERIP_GPIO1
) (
    input  wire                            HCLK,
    input  wire                            HRESETn,
    input  wire [APB_SLAVE_ADDR_WIDTH-1:0] PADDR,
    input  wire [                    31:0] PWDATA,
    input  wire                            PWRITE,
    input  wire [       APB_DEV_COUNT-1:0] PSEL,
    input  wire                            PENABLE,
    output wire [                    31:0] PRDATA [APB_DEV_COUNT],
    output wire [       APB_DEV_COUNT-1:0] PREADY,
    output wire [       APB_DEV_COUNT-1:0] PSLVERR,

    input  wire [31:0] external_slot8_prdata_i,
    input  wire        external_slot8_pready_i,
    input  wire        external_slot8_pslverr_i,

    // UART0 使用独立的接收、发送和事件端口，不参与 GPIO 复用选择
    input  wire uart0_rxd_i,
    output wire uart0_txd_o,
    output wire uart0_event_o,

    // uart1_event_o、spi_events_o 和 i2c*_interrupt_o 将各外设事件送到 SoC 顶层，
    // 以便顶层构造中断输入向量
    output wire uart1_event_o,
    output wire spi_events_o,
    output wire i2c0_interrupt_o,
    output wire i2c1_interrupt_o,

    // GPIO0 同时提供软件可编程引脚和多个专用外设复用功能
    input  wire [31:0] gpio0_in_i,
    output wire [31:0] gpio0_out_o,
    output wire [31:0] gpio0_dir_o,

    output wire        gpio0_interrupt_o,
    // GPIO1 仅提供独立的软件可编程输入、输出、方向和中断端口
    input  wire [31:0] gpio1_in_i,
    output wire [31:0] gpio1_out_o,
    output wire [31:0] gpio1_dir_o,

    output wire gpio1_interrupt_o,

    // 定时器接收时钟门控测试使能和低速时钟，并输出四路外设事件
    input  wire       dft_cg_enable_i,
    input  wire       low_speed_clk_i,
    output wire [3:0] timer_events_o
);
    // 以下信号组保存 GPIO 同步输入、复用选择、PWM、SPI、I2C 和 UART 的内部引脚值
    wire [31:0] gpio0_in_sync;
    wire [31:0] gpio1_in_sync;
    wire [31:0] gpio0_iof;
    wire [31:0] gpio1_iof;
    wire [31:0] gpio0_out;
    wire [31:0] gpio0_dir;
    wire [31:0] gpio1_out;
    wire [31:0] gpio1_dir;
    wire [ 3:0] pwm_ch0;
    wire [ 3:0] pwm_ch1;
    wire [ 3:0] pwm_ch2;
    wire [ 3:0] pwm_ch3;
    wire        spi_clk;
    wire        spi_csn0;
    wire        spi_csn1;
    wire        spi_csn2;
    wire        spi_csn3;
    wire        spi_sdo0;
    wire        spi_sdo1;
    wire        spi_sdo2;
    wire        spi_sdo3;
    wire        spi_oe0;
    wire        spi_oe1;
    wire        spi_oe2;
    wire        spi_oe3;
    wire        spi_sdi0;
    wire        spi_sdi1;
    wire        spi_sdi2;
    wire        spi_sdi3;

    wire        scl0_pad_o;
    wire        scl0_padoen_o;
    wire        sda0_pad_o;
    wire        sda0_padoen_o;
    wire        scl1_pad_o;
    wire        scl1_padoen_o;
    wire        sda1_pad_o;
    wire        sda1_padoen_o;

    wire        uart1_rxd;
    wire        uart1_txd;

    wire        i2c0_scl;
    wire        i2c0_sda;
    wire        i2c1_scl;
    wire        i2c1_sda;

    // 定时器实例（PSEL[0]）
    // 定时器关闭时以空闲从端代替，避免 APB 访问永久等待
    generate
        if (ENABLE_PERIP_TIMER) begin : gen_timer
            apb_adv_timer #(
                .APB_ADDR_WIDTH(APB_SLAVE_ADDR_WIDTH)
            ) timer_inst (
                .HCLK           (HCLK),
                .HRESETn        (HRESETn),
                .PADDR          (PADDR),
                .PWDATA         (PWDATA),
                .PWRITE         (PWRITE),
                .PSEL           (PSEL[0]),
                .PENABLE        (PENABLE),
                .PRDATA         (PRDATA[0]),
                .PREADY         (PREADY[0]),
                .PSLVERR        (PSLVERR[0]),
                .dft_cg_enable_i(dft_cg_enable_i),
                .low_speed_clk_i(low_speed_clk_i),
                .ext_sig_i      (gpio0_in_sync),
                .events_o       (timer_events_o),
                .ch_0_o         (pwm_ch0),
                .ch_1_o         (pwm_ch1),
                .ch_2_o         (pwm_ch2),
                .ch_3_o         (pwm_ch3)
            );
        end else begin : gen_no_timer
            assign PRDATA[0]       = 32'h0;
            assign PREADY[0]       = 1'b1;
            assign PSLVERR[0]      = 1'b0;
            assign timer_events_o  = 4'h0;
            assign pwm_ch0         = 4'h0;
            assign pwm_ch1         = 4'h0;
            assign pwm_ch2         = 4'h0;
            assign pwm_ch3         = 4'h0;
        end
    endgenerate

    // SPI 实例（PSEL[1]）
    // SPI 关闭时片选保持高电平，防止外部器件被错误选中
    generate
        if (ENABLE_PERIP_SPI) begin : gen_spi
            apb_spi_master #(
                .APB_ADDR_WIDTH(APB_SLAVE_ADDR_WIDTH)
            ) spi_inst (
                .HCLK    (HCLK),
                .HRESETn (HRESETn),
                .PADDR   (PADDR),
                .PWDATA  (PWDATA),
                .PWRITE  (PWRITE),
                .PSEL    (PSEL[1]),
                .PENABLE (PENABLE),
                .PRDATA  (PRDATA[1]),
                .PREADY  (PREADY[1]),
                .PSLVERR (PSLVERR[1]),
                .events_o(spi_events_o),
                .spi_clk (spi_clk),
                .spi_csn0(spi_csn0),
                .spi_csn1(spi_csn1),
                .spi_csn2(spi_csn2),
                .spi_csn3(spi_csn3),
                .spi_sdo0(spi_sdo0),
                .spi_sdo1(spi_sdo1),
                .spi_sdo2(spi_sdo2),
                .spi_sdo3(spi_sdo3),
                .spi_oe0 (spi_oe0),
                .spi_oe1 (spi_oe1),
                .spi_oe2 (spi_oe2),
                .spi_oe3 (spi_oe3),
                .spi_sdi0(spi_sdi0),
                .spi_sdi1(spi_sdi1),
                .spi_sdi2(spi_sdi2),
                .spi_sdi3(spi_sdi3)
            );
        end else begin : gen_no_spi
            assign PRDATA[1]    = 32'h0;
            assign PREADY[1]    = 1'b1;
            assign PSLVERR[1]   = 1'b0;
            assign spi_events_o = 1'b0;
            assign spi_clk      = 1'b0;
            assign spi_csn0     = 1'b1;
            assign spi_csn1     = 1'b1;
            assign spi_csn2     = 1'b1;
            assign spi_csn3     = 1'b1;
            assign spi_sdo0     = 1'b0;
            assign spi_sdo1     = 1'b0;
            assign spi_sdo2     = 1'b0;
            assign spi_sdo3     = 1'b0;
            assign spi_oe0      = 1'b0;
            assign spi_oe1      = 1'b0;
            assign spi_oe2      = 1'b0;
            assign spi_oe3      = 1'b0;
        end
    endgenerate

    // I2C0 实例（PSEL[2]）
    // I2C 关闭时 SCL/SDA 输出高且输出使能无效，保留开漏总线空闲状态
    generate
        if (ENABLE_PERIP_I2C0) begin : gen_i2c0
            apb_i2c #(
                .APB_ADDR_WIDTH(APB_SLAVE_ADDR_WIDTH)
            ) i2c0_inst (
                .HCLK        (HCLK),
                .HRESETn     (HRESETn),
                .PADDR       (PADDR),
                .PWDATA      (PWDATA),
                .PWRITE      (PWRITE),
                .PSEL        (PSEL[2]),
                .PENABLE     (PENABLE),
                .PRDATA      (PRDATA[2]),
                .PREADY      (PREADY[2]),
                .PSLVERR     (PSLVERR[2]),
                .interrupt_o (i2c0_interrupt_o),
                .scl_pad_i   (i2c0_scl),
                .scl_pad_o   (scl0_pad_o),
                .scl_padoen_o(scl0_padoen_o),
                .sda_pad_i   (i2c0_sda),
                .sda_pad_o   (sda0_pad_o),
                .sda_padoen_o(sda0_padoen_o)
            );
        end else begin : gen_no_i2c0
            assign PRDATA[2]        = 32'h0;
            assign PREADY[2]        = 1'b1;
            assign PSLVERR[2]       = 1'b0;
            assign i2c0_interrupt_o = 1'b0;
            assign scl0_pad_o       = 1'b1;
            assign sda0_pad_o       = 1'b1;
            assign scl0_padoen_o    = 1'b1;
            assign sda0_padoen_o    = 1'b1;
        end
    endgenerate

    // I2C1 实例（PSEL[3]）
    // 第二个 I2C 与 I2C0 独立生成，便于按板级需求节省面积
    generate
        if (ENABLE_PERIP_I2C1) begin : gen_i2c1
            apb_i2c #(
                .APB_ADDR_WIDTH(APB_SLAVE_ADDR_WIDTH)
            ) i2c1_inst (
                .HCLK        (HCLK),
                .HRESETn     (HRESETn),
                .PADDR       (PADDR),
                .PWDATA      (PWDATA),
                .PWRITE      (PWRITE),
                .PSEL        (PSEL[3]),
                .PENABLE     (PENABLE),
                .PRDATA      (PRDATA[3]),
                .PREADY      (PREADY[3]),
                .PSLVERR     (PSLVERR[3]),
                .interrupt_o (i2c1_interrupt_o),
                .scl_pad_i   (i2c1_scl),
                .scl_pad_o   (scl1_pad_o),
                .scl_padoen_o(scl1_padoen_o),
                .sda_pad_i   (i2c1_sda),
                .sda_pad_o   (sda1_pad_o),
                .sda_padoen_o(sda1_padoen_o)
            );
        end else begin : gen_no_i2c1
            assign PRDATA[3]        = 32'h0;
            assign PREADY[3]        = 1'b1;
            assign PSLVERR[3]       = 1'b0;
            assign i2c1_interrupt_o = 1'b0;
            assign scl1_pad_o       = 1'b1;
            assign sda1_pad_o       = 1'b1;
            assign scl1_padoen_o    = 1'b1;
            assign sda1_padoen_o    = 1'b1;
        end
    endgenerate

    // UART0 实例（PSEL[4]）
    // UART 关闭时 TX 维持空闲高电平，APB 槽位仍立即应答
    generate
        if (ENABLE_PERIP_UART0) begin : gen_uart0
            apb_uart_sv #(
                .APB_ADDR_WIDTH(APB_SLAVE_ADDR_WIDTH)
            ) uart0_inst (
                .CLK    (HCLK),
                .RSTN   (HRESETn),
                .PADDR  (PADDR),
                .PWDATA (PWDATA),
                .PWRITE (PWRITE),
                .PSEL   (PSEL[4]),
                .PENABLE(PENABLE),
                .PRDATA (PRDATA[4]),
                .PREADY (PREADY[4]),
                .PSLVERR(PSLVERR[4]),
                .rx_i   (uart0_rxd_i),
                .tx_o   (uart0_txd_o),
                .event_o(uart0_event_o)
            );
        end else begin : gen_no_uart0
            assign PRDATA[4]      = 32'h0;
            assign PREADY[4]      = 1'b1;
            assign PSLVERR[4]     = 1'b0;
            assign uart0_txd_o    = 1'b1;
            assign uart0_event_o  = 1'b0;
        end
    endgenerate

    // UART1 实例（PSEL[5]）
    // UART1 复用到 GPIO0 的固定引脚，关闭时由普通 GPIO 接管
    generate
        if (ENABLE_PERIP_UART1) begin : gen_uart1
            apb_uart_sv #(
                .APB_ADDR_WIDTH(APB_SLAVE_ADDR_WIDTH)
            ) uart1_inst (
                .CLK    (HCLK),
                .RSTN   (HRESETn),
                .PADDR  (PADDR),
                .PWDATA (PWDATA),
                .PWRITE (PWRITE),
                .PSEL   (PSEL[5]),
                .PENABLE(PENABLE),
                .PRDATA (PRDATA[5]),
                .PREADY (PREADY[5]),
                .PSLVERR(PSLVERR[5]),
                .rx_i   (uart1_rxd),
                .tx_o   (uart1_txd),
                .event_o(uart1_event_o)
            );
        end else begin : gen_no_uart1
            assign PRDATA[5]      = 32'h0;
            assign PREADY[5]      = 1'b1;
            assign PSLVERR[5]     = 1'b0;
            assign uart1_txd      = 1'b1;
            assign uart1_event_o  = 1'b0;
        end
    endgenerate

    // GPIO0 实例（PSEL[6]）
    // GPIO0 既提供通用引脚，也承载大多数专用外设复用信号
    generate
        if (ENABLE_PERIP_GPIO0) begin : gen_gpio0
            apb_gpio #(
                .APB_ADDR_WIDTH(APB_SLAVE_ADDR_WIDTH)
            ) gpio0_inst (
                .HCLK        (HCLK),
                .HRESETn     (HRESETn),
                .PADDR       (PADDR),
                .PWDATA      (PWDATA),
                .PWRITE      (PWRITE),
                .PSEL        (PSEL[6]),
                .PENABLE     (PENABLE),
                .PRDATA      (PRDATA[6]),
                .PREADY      (PREADY[6]),
                .PSLVERR     (PSLVERR[6]),
                .gpio_in     (gpio0_in_i),
                .gpio_in_sync(gpio0_in_sync),
                .gpio_out    (gpio0_out),
                .gpio_dir    (gpio0_dir),
                .gpio_padcfg (),
                .gpio_iof    (gpio0_iof),
                .interrupt   (gpio0_interrupt_o)
            );
        end else begin : gen_no_gpio0
            assign PRDATA[6]         = 32'h0;
            assign PREADY[6]         = 1'b1;
            assign PSLVERR[6]        = 1'b0;
            assign gpio0_in_sync     = gpio0_in_i;
            assign gpio0_iof         = 32'h0;
            assign gpio0_out         = 32'h0;
            assign gpio0_dir         = 32'h0;
            assign gpio0_interrupt_o = 1'b0;
        end
    endgenerate

    // GPIO1 实例（PSEL[7]）
    // GPIO1 不参与专用复用，但保持独立开关以减少不用端口的逻辑
    generate
        if (ENABLE_PERIP_GPIO1) begin : gen_gpio1
            apb_gpio #(
                .APB_ADDR_WIDTH(APB_SLAVE_ADDR_WIDTH)
            ) gpio1_inst (
                .HCLK        (HCLK),
                .HRESETn     (HRESETn),
                .PADDR       (PADDR),
                .PWDATA      (PWDATA),
                .PWRITE      (PWRITE),
                .PSEL        (PSEL[7]),
                .PENABLE     (PENABLE),
                .PRDATA      (PRDATA[7]),
                .PREADY      (PREADY[7]),
                .PSLVERR     (PSLVERR[7]),
                .gpio_in     (gpio1_in_i),
                .gpio_in_sync(gpio1_in_sync),
                .gpio_out    (gpio1_out),
                .gpio_dir    (gpio1_dir),
                .gpio_padcfg (),
                .gpio_iof    (gpio1_iof),
                .interrupt   (gpio1_interrupt_o)
            );
        end else begin : gen_no_gpio1
            assign PRDATA[7]         = 32'h0;
            assign PREADY[7]         = 1'b1;
            assign PSLVERR[7]        = 1'b0;
            assign gpio1_in_sync     = gpio1_in_i;
            assign gpio1_iof         = 32'h0;
            assign gpio1_out         = 32'h0;
            assign gpio1_dir         = 32'h0;
            assign gpio1_interrupt_o = 1'b0;
        end
    endgenerate

    // APB slot 8 is owned by the SoC-level general DMA.  Keeping the DMA
    // outside this pin-oriented block leaves its AXI master beside the fabric.
    assign PRDATA[8] = external_slot8_prdata_i;
    assign PREADY[8] = external_slot8_pready_i;
    assign PSLVERR[8] = external_slot8_pslverr_i;

    // 引脚复用逻辑：iof=1 时选择专用外设，否则使用软件写入的 GPIO 数据
    // GPIO0[0:30] 承载 PWM、串口、I2C 和 SPI；GPIO0[31] 始终为普通 GPIO
    // GPIO0[0-3]：定时器通道 CH0-3 的 PWM 输出
    assign gpio0_out_o[0]  = gpio0_iof[0] ? pwm_ch0[0] : gpio0_out[0];
    assign gpio0_out_o[1]  = gpio0_iof[1] ? pwm_ch0[1] : gpio0_out[1];
    assign gpio0_out_o[2]  = gpio0_iof[2] ? pwm_ch0[2] : gpio0_out[2];
    assign gpio0_out_o[3]  = gpio0_iof[3] ? pwm_ch0[3] : gpio0_out[3];

    // GPIO0[4-7]：定时器通道 CH1
    assign gpio0_out_o[4]  = gpio0_iof[4] ? pwm_ch1[0] : gpio0_out[4];
    assign gpio0_out_o[5]  = gpio0_iof[5] ? pwm_ch1[1] : gpio0_out[5];
    assign gpio0_out_o[6]  = gpio0_iof[6] ? pwm_ch1[2] : gpio0_out[6];
    assign gpio0_out_o[7]  = gpio0_iof[7] ? pwm_ch1[3] : gpio0_out[7];

    // GPIO0[8-11]：定时器通道 CH2
    assign gpio0_out_o[8]  = gpio0_iof[8] ? pwm_ch2[0] : gpio0_out[8];
    assign gpio0_out_o[9]  = gpio0_iof[9] ? pwm_ch2[1] : gpio0_out[9];
    assign gpio0_out_o[10] = gpio0_iof[10] ? pwm_ch2[2] : gpio0_out[10];
    assign gpio0_out_o[11] = gpio0_iof[11] ? pwm_ch2[3] : gpio0_out[11];

    // GPIO0[12-15]：定时器通道 CH3
    assign gpio0_out_o[12] = gpio0_iof[12] ? pwm_ch3[0] : gpio0_out[12];
    assign gpio0_out_o[13] = gpio0_iof[13] ? pwm_ch3[1] : gpio0_out[13];
    assign gpio0_out_o[14] = gpio0_iof[14] ? pwm_ch3[2] : gpio0_out[14];
    assign gpio0_out_o[15] = gpio0_iof[15] ? pwm_ch3[3] : gpio0_out[15];

    // GPIO0[16] 在复用启用时只作为 UART1 接收输入，因此输出固定为零并关闭输出方向
    assign gpio0_out_o[16] = gpio0_iof[16] ? 1'b0 : gpio0_out[16];
    // GPIO0[17] 在复用启用时输出 UART1 发送数据，否则输出软件写入的 GPIO 值
    assign gpio0_out_o[17] = gpio0_iof[17] ? uart1_txd : gpio0_out[17];

    // GPIO0[18:19] 在复用启用时分别承载第一路 I2C 的时钟和数据开漏输出
    assign gpio0_out_o[18] = gpio0_iof[18] ? scl0_pad_o : gpio0_out[18];
    assign gpio0_out_o[19] = gpio0_iof[19] ? sda0_pad_o : gpio0_out[19];

    // GPIO0[20:21] 在复用启用时分别承载第二路 I2C 的时钟和数据开漏输出
    assign gpio0_out_o[20] = gpio0_iof[20] ? scl1_pad_o : gpio0_out[20];
    assign gpio0_out_o[21] = gpio0_iof[21] ? sda1_pad_o : gpio0_out[21];

    // GPIO0[22:30] 在复用启用时承载 SPI 时钟、四路片选和四路串行数据输出；GPIO0[31] 保持普通 GPIO
    assign gpio0_out_o[22] = gpio0_iof[22] ? spi_clk : gpio0_out[22];
    assign gpio0_out_o[23] = gpio0_iof[23] ? spi_csn0 : gpio0_out[23];
    assign gpio0_out_o[24] = gpio0_iof[24] ? spi_csn1 : gpio0_out[24];
    assign gpio0_out_o[25] = gpio0_iof[25] ? spi_csn2 : gpio0_out[25];
    assign gpio0_out_o[26] = gpio0_iof[26] ? spi_csn3 : gpio0_out[26];
    assign gpio0_out_o[27] = gpio0_iof[27] ? spi_sdo0 : gpio0_out[27];
    assign gpio0_out_o[28] = gpio0_iof[28] ? spi_sdo1 : gpio0_out[28];
    assign gpio0_out_o[29] = gpio0_iof[29] ? spi_sdo2 : gpio0_out[29];
    assign gpio0_out_o[30] = gpio0_iof[30] ? spi_sdo3 : gpio0_out[30];
    assign gpio0_out_o[31] = gpio0_out[31];  // GPIO0[31] 没有专用复用功能，始终输出软件写入值

    // 当 gpio0_iof 位为一时，以下方向信号改由专用外设决定；否则沿用软件写入的 gpio0_dir
    assign gpio0_dir_o[0]  = gpio0_iof[0] ? 1'b1 : gpio0_dir[0];  // PWM 通道零输出时必须驱动引脚
    assign gpio0_dir_o[1]  = gpio0_iof[1] ? 1'b1 : gpio0_dir[1];
    assign gpio0_dir_o[2]  = gpio0_iof[2] ? 1'b1 : gpio0_dir[2];
    assign gpio0_dir_o[3]  = gpio0_iof[3] ? 1'b1 : gpio0_dir[3];
    assign gpio0_dir_o[4]  = gpio0_iof[4] ? 1'b1 : gpio0_dir[4];  // PWM 通道一输出时必须驱动引脚
    assign gpio0_dir_o[5]  = gpio0_iof[5] ? 1'b1 : gpio0_dir[5];
    assign gpio0_dir_o[6]  = gpio0_iof[6] ? 1'b1 : gpio0_dir[6];
    assign gpio0_dir_o[7]  = gpio0_iof[7] ? 1'b1 : gpio0_dir[7];
    assign gpio0_dir_o[8]  = gpio0_iof[8] ? 1'b1 : gpio0_dir[8];  // PWM 通道二输出时必须驱动引脚
    assign gpio0_dir_o[9]  = gpio0_iof[9] ? 1'b1 : gpio0_dir[9];
    assign gpio0_dir_o[10] = gpio0_iof[10] ? 1'b1 : gpio0_dir[10];
    assign gpio0_dir_o[11] = gpio0_iof[11] ? 1'b1 : gpio0_dir[11];
    assign gpio0_dir_o[12] = gpio0_iof[12] ? 1'b1 : gpio0_dir[12];  // PWM 通道三输出时必须驱动引脚
    assign gpio0_dir_o[13] = gpio0_iof[13] ? 1'b1 : gpio0_dir[13];
    assign gpio0_dir_o[14] = gpio0_iof[14] ? 1'b1 : gpio0_dir[14];
    assign gpio0_dir_o[15] = gpio0_iof[15] ? 1'b1 : gpio0_dir[15];
    assign gpio0_dir_o[16] = gpio0_iof[16] ? 1'b0 : gpio0_dir[16];  // UART1 接收引脚在复用时保持输入方向
    assign gpio0_dir_o[17] = gpio0_iof[17] ? 1'b1 : gpio0_dir[17];  // UART1 发送引脚在复用时保持输出方向
    assign gpio0_dir_o[18] = gpio0_iof[18] ? ~scl0_padoen_o : gpio0_dir[18];  // 第一 I2C 时钟方向遵循开漏输出使能
    assign gpio0_dir_o[19] = gpio0_iof[19] ? ~sda0_padoen_o : gpio0_dir[19];  // 第一 I2C 数据方向遵循开漏输出使能
    assign gpio0_dir_o[20] = gpio0_iof[20] ? ~scl1_padoen_o : gpio0_dir[20];  // 第二 I2C 时钟方向遵循开漏输出使能
    assign gpio0_dir_o[21] = gpio0_iof[21] ? ~sda1_padoen_o : gpio0_dir[21];  // 第二 I2C 数据方向遵循开漏输出使能
    assign gpio0_dir_o[22] = gpio0_iof[22] ? 1'b1 : gpio0_dir[22];  // SPI 时钟在复用时必须由 SPI 外设驱动
    assign gpio0_dir_o[23] = gpio0_iof[23] ? 1'b1 : gpio0_dir[23];
    assign gpio0_dir_o[24] = gpio0_iof[24] ? 1'b1 : gpio0_dir[24];
    assign gpio0_dir_o[25] = gpio0_iof[25] ? 1'b1 : gpio0_dir[25];
    assign gpio0_dir_o[26] = gpio0_iof[26] ? 1'b1 : gpio0_dir[26];
    assign gpio0_dir_o[27] = gpio0_iof[27] ? spi_oe0 : gpio0_dir[27];
    assign gpio0_dir_o[28] = gpio0_iof[28] ? spi_oe1 : gpio0_dir[28];
    assign gpio0_dir_o[29] = gpio0_iof[29] ? spi_oe2 : gpio0_dir[29];
    assign gpio0_dir_o[30] = gpio0_iof[30] ? spi_oe3 : gpio0_dir[30];
    assign gpio0_dir_o[31] = gpio0_dir[31];

    // 以下连接将已同步的 GPIO0 输入送入对应专用外设，避免外设直接使用异步引脚电平
    assign uart1_rxd       = gpio0_in_sync[16];
    assign i2c0_scl        = gpio0_in_sync[18];
    assign i2c0_sda        = gpio0_in_sync[19];
    assign i2c1_scl        = gpio0_in_sync[20];
    assign i2c1_sda        = gpio0_in_sync[21];
    assign spi_sdi0        = gpio0_in_sync[27];
    assign spi_sdi1        = gpio0_in_sync[28];
    assign spi_sdi2        = gpio0_in_sync[29];
    assign spi_sdi3        = gpio0_in_sync[30];

    assign gpio1_out_o     = gpio1_out;
    assign gpio1_dir_o     = gpio1_dir;

endmodule
