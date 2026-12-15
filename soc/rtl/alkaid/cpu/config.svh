// CPU XLEN配置，可通过仿真参数 +define+XLEN=32/64 覆盖
`ifndef XLEN
`define XLEN 64
`endif

`define IS_RV64 (`XLEN == 64)
`define IS_RV32 (`XLEN == 32)

// 处理器流水配置默认保持既有五级实现，支持三级、四级和五级
`ifndef PIPELINE_STAGES
`define PIPELINE_STAGES 5
`endif
`ifndef PIPELINE_TARGET_CLK_MHZ
`define PIPELINE_TARGET_CLK_MHZ 200
`endif

`ifndef ENABLE_ZBA
`define ENABLE_ZBA 1
`endif
`ifdef ALKAID_ENABLE_ZBA
`define HAS_ZBA 1
`else
`define HAS_ZBA (`ENABLE_ZBA)
`endif
`define HAS_ZBA_RV64 (`IS_RV64 && `HAS_ZBA)

`ifndef ENABLE_ZBB
`define ENABLE_ZBB 1
`endif
`ifdef ALKAID_ENABLE_ZBB
`define HAS_ZBB 1
`else
`define HAS_ZBB (`ENABLE_ZBB)
`endif
`define HAS_ZBB_RV64 (`IS_RV64 && `HAS_ZBB)

`ifndef ENABLE_ZBS
`define ENABLE_ZBS 1
`endif
`ifdef ALKAID_ENABLE_ZBS
`define HAS_ZBS 1
`else
`define HAS_ZBS (`ENABLE_ZBS)
`endif

`ifndef ENABLE_ZBC
`define ENABLE_ZBC 1
`endif
`ifdef ALKAID_ENABLE_ZBC
`define HAS_ZBC 1
`else
`define HAS_ZBC (`ENABLE_ZBC)
`endif

`ifndef ENABLE_C
`define ENABLE_C 0
`endif
`ifdef ALKAID_ENABLE_C
`define HAS_C 1
`else
`define HAS_C (`ENABLE_C)
`endif

`ifndef ENABLE_A
`define ENABLE_A 0
`endif
`ifdef ALKAID_ENABLE_A
`define HAS_A 1
`else
`define HAS_A (`ENABLE_A)
`endif
`define HAS_A_RV64 (`IS_RV64 && `HAS_A)

`ifndef ENABLE_MISALIGNED_DATA
`define ENABLE_MISALIGNED_DATA 1
`endif
`ifdef ALKAID_ENABLE_MISALIGNED_DATA
`define HAS_MISALIGNED_DATA 1
`else
`define HAS_MISALIGNED_DATA (`ENABLE_MISALIGNED_DATA)
`endif

`ifndef ENABLE_LSU_HOT_CACHE
`define ENABLE_LSU_HOT_CACHE 1
`endif
`ifndef LSU_HOT_CACHE_DEPTH
`define LSU_HOT_CACHE_DEPTH 64
`endif
`ifndef LSU_HOT_CACHE_WAYS
`define LSU_HOT_CACHE_WAYS 1
`endif

// ENABLE_CSR_READ_PREDECODE 控制 CSR 读地址的预译码
// 该功能与分支预测、缓存和流水级配置独立，启用前需确认额外逻辑满足目标时序和面积限制
`ifndef ENABLE_CSR_READ_PREDECODE
`define ENABLE_CSR_READ_PREDECODE 1
`endif

// 以下参数控制 crossbar 两侧的 AXI4-Full 乒乓 FIFO，与 LSU 热缓存独立。
// 每个值都是准确 FIFO 深度：0 为直通，1/2 为一项/两项注册 FIFO。每个
// 启用的边界同时包含 AW、W、B、AR 和 R 五个通道；CPU 集成默认直通关闭缓冲。
`ifndef AXI_PINGPONG_MASTER_STAGES
`define AXI_PINGPONG_MASTER_STAGES 0
`endif
`ifndef AXI_PINGPONG_SLAVE_STAGES
`define AXI_PINGPONG_SLAVE_STAGES 0
`endif
// External NPU ports are optional and require the RV64 physical-address fabric.
`ifndef ENABLE_NPU_AXI
`define ENABLE_NPU_AXI 1
`endif

`ifndef ENABLE_ICACHE
`define ENABLE_ICACHE 0
`endif
`ifndef ICACHE_ENTRIES
`define ICACHE_ENTRIES 2048
`endif
`ifndef ICACHE_WAYS
`define ICACHE_WAYS 2
`endif
`ifndef ICACHE_OUTSTANDING_DEPTH
`define ICACHE_OUTSTANDING_DEPTH 4
`endif
`ifndef ICACHE_PREFETCH
`define ICACHE_PREFETCH 0
`endif
`ifndef ENABLE_DCACHE
`define ENABLE_DCACHE 0
`endif
`ifndef DCACHE_ENTRIES
`define DCACHE_ENTRIES 4096
`endif
`ifndef DCACHE_WAYS
`define DCACHE_WAYS 2
`endif
`ifndef DCACHE_OUTSTANDING_DEPTH
`define DCACHE_OUTSTANDING_DEPTH 4
`endif
`ifndef DCACHE_PREFETCH
`define DCACHE_PREFETCH 1
`endif

`ifndef BPU_BHT_ENTRIES
`define BPU_BHT_ENTRIES 32
`endif
`ifndef ENABLE_BPU_LOOP_PRED
`define ENABLE_BPU_LOOP_PRED 1
`endif
`ifndef BPU_LOOP_ENTRIES
`define BPU_LOOP_ENTRIES 8
`endif
`ifndef BPU_LOOP_TAG_WIDTH
`define BPU_LOOP_TAG_WIDTH 10
`endif
`ifndef BPU_LOOP_COUNT_WIDTH
`define BPU_LOOP_COUNT_WIDTH 5
`endif
`ifndef ENABLE_BPU_CORR_PRED
`define ENABLE_BPU_CORR_PRED 1
`endif
`ifndef BPU_CORR_HISTORY_ENTRIES
`define BPU_CORR_HISTORY_ENTRIES 32
`endif
`ifndef BPU_CORR_HISTORY_BITS
`define BPU_CORR_HISTORY_BITS 2
`endif
`ifndef BPU_CORR_PHT_ENTRIES
`define BPU_CORR_PHT_ENTRIES 128
`endif
`ifndef BPU_JALR_ENTRIES
`define BPU_JALR_ENTRIES 8
`endif
`ifndef BPU_RAS_DEPTH
`define BPU_RAS_DEPTH 2
`endif
`ifndef ENABLE_BPU_ENHANCED
`define ENABLE_BPU_ENHANCED 0
`endif
`ifndef ENABLE_BPU_TAGE
`define ENABLE_BPU_TAGE 0
`endif
`ifndef BPU_BTB_SETS
`define BPU_BTB_SETS 128
`endif
`ifndef BPU_GSHARE_ENTRIES
`define BPU_GSHARE_ENTRIES 256
`endif
`ifndef BPU_GHR_BITS
`define BPU_GHR_BITS 2
`endif
`ifndef BPU_ENH_RAS_DEPTH
`define BPU_ENH_RAS_DEPTH 2
`endif
`ifndef BPU_TAGE_TABLES
`define BPU_TAGE_TABLES 4
`endif
`ifndef BPU_TAGE_ENTRIES
`define BPU_TAGE_ENTRIES 128
`endif
`ifndef BPU_TAGE_TAG_WIDTH
`define BPU_TAGE_TAG_WIDTH 7
`endif
`ifndef BPU_TAGE_HIST0
`define BPU_TAGE_HIST0 4
`endif
`ifndef BPU_TAGE_HIST1
`define BPU_TAGE_HIST1 8
`endif
`ifndef BPU_TAGE_HIST2
`define BPU_TAGE_HIST2 12
`endif
`ifndef BPU_TAGE_HIST3
`define BPU_TAGE_HIST3 16
`endif

`ifndef ENABLE_PERIP_TIMER
`define ENABLE_PERIP_TIMER 0
`endif
`ifndef ENABLE_PERIP_SPI
`define ENABLE_PERIP_SPI 0
`endif
`ifndef ENABLE_PERIP_I2C0
`define ENABLE_PERIP_I2C0 0
`endif
`ifndef ENABLE_PERIP_I2C1
`define ENABLE_PERIP_I2C1 0
`endif
`ifndef ENABLE_PERIP_UART0
`define ENABLE_PERIP_UART0 1
`endif
`ifndef ENABLE_PERIP_UART1
`define ENABLE_PERIP_UART1 0
`endif
`ifndef ENABLE_PERIP_GPIO0
`define ENABLE_PERIP_GPIO0 1
`endif
`ifndef ENABLE_PERIP_GPIO1
`define ENABLE_PERIP_GPIO1 0
`endif

// 内存和地址配置
`ifndef ITCM_ADDR_WIDTH
`define ITCM_ADDR_WIDTH 17  // ITCM地址宽度，17位对应128KB
`endif
`ifndef DTCM_ADDR_WIDTH
`ifdef JYD_PLATFORM
`define DTCM_ADDR_WIDTH 18  // JYD DRAM 地址范围为0x8010_0000--0x8013_FFFF
`else
`define DTCM_ADDR_WIDTH 16  // DTCM地址宽度，16位对应64KB
`endif
`endif

`ifndef ALKAID_ADDR_WIDTH
// The physical AXI address must be as wide as the architectural integer
// address in the default configurations.  Keeping RV64 on a 32-bit fabric
// silently discarded the high half of load/store and DMA addresses before
// address decode.  Integrations that intentionally implement a narrower
// physical-address space may still override ALKAID_ADDR_WIDTH explicitly.
`define ALKAID_ADDR_WIDTH `XLEN
`endif

// 内存地址规划
`define ITCM_BASE_ADDR `ALKAID_ADDR_WIDTH'h8000_0000         // ITCM基地址
`define ITCM_SIZE (1 << `ITCM_ADDR_WIDTH)
`define DTCM_BASE_ADDR `ALKAID_ADDR_WIDTH'h8010_0000 // DTCM基地址
`define DTCM_SIZE (1 << `DTCM_ADDR_WIDTH)

// 集成 SoC 由现有 ITCM 镜像启动，保留原有固件地址。
`define PC_RESET_BOOTROM `ALKAID_ADDR_WIDTH'h0001_0000
`define PC_RESET_ITCM `ITCM_BASE_ADDR
`define PC_RESET_ADDR `PC_RESET_ITCM

`ifndef ENABLE_JTAG_DM
`define ENABLE_JTAG_DM 0
`endif

// APB地址配置
`define APB_ADDR_WIDTH 20  // APB地址宽度，20位
`ifndef APB_BASE_ADDR
`ifdef JYD_PLATFORM
`define APB_BASE_ADDR 32'h8020_0000          // JYD平台外设基地址
`else
`define APB_BASE_ADDR 32'h8400_0000          // APB基地址
`endif
`endif
`define APB_SIZE (1 << `APB_ADDR_WIDTH)      // APB大小
`define APB_SLAVE_ADDR_WIDTH 20 // APB从设备地址宽度

// CLINT地址配置
`define CLINT_ADDR_WIDTH 16  // CLINT地址宽度，16位
`define CLINT_BASE_ADDR 32'h0200_0000        // CLINT基地址
`define CLINT_SIZE (1 << `CLINT_ADDR_WIDTH)  // CLINT大小：64KB

// PLIC地址配置
`define PLIC_ADDR_WIDTH 16   // PLIC地址宽度，16位
`define PLIC_BASE_ADDR 32'h0C00_0000         // PLIC基地址
`define PLIC_SIZE (1 << `PLIC_ADDR_WIDTH)    // PLIC大小：64KB

// DEBUG模块地址配置
`define DM_ADDR_WIDTH 12     // DM地址宽度，12位
`define DM_BASE_ADDR 32'h0000_0000           // DM基地址
`define DM_SIZE (1 << `DM_ADDR_WIDTH)        // DM大小：4KB (0x0000_0000 -- 0x0000_0FFF)
`define DM_HALT_ADDR `DM_BASE_ADDR + 32'h0000_0800 // DM HALT寄存器地址

// 内存初始化控制
`ifndef INIT_ITCM
`define INIT_ITCM 0       // 控制ITCM是否初始化，1表示初始化，0表示不初始化
`endif
`ifndef ITCM_INIT_FILE
`define ITCM_INIT_FILE "main_itcm.mem" // ITCM初始化文件路径
`endif

`ifndef INIT_DTCM
`define INIT_DTCM 0       // 控制DTCM是否初始化，1表示初始化，0表示不初始化
`endif
`ifndef DTCM_INIT_FILE
`define DTCM_INIT_FILE "main_dtcm.mem" // DTCM初始化文件路径
`endif
`ifndef DTCM_REGISTER_RDATA
`define DTCM_REGISTER_RDATA 0 // 控制DTCM读数据是否增加一级寄存器
`endif

// 总线宽度定义
`define BUS_DATA_WIDTH `XLEN
`define BUS_ADDR_WIDTH `ALKAID_ADDR_WIDTH
`define BUS_ID_WIDTH 2

`define INST_DATA_WIDTH 32
`define INST_ADDR_WIDTH `ALKAID_ADDR_WIDTH

// 寄存器配置
`define REG_ADDR_WIDTH 5
`define REG_DATA_WIDTH `XLEN
`define DOUBLE_REG_WIDTH 64
`define REG_NUM 32
`define COMMIT_ID_WIDTH 2

// APB 外设地址空间定义（顺序：定时器、SPI、I2C0、I2C1、UART0、UART1、GPIO0、GPIO1）
`define APB_DEV7_ADDR_LOW  20'h00000 // 定时器地址空间起始地址
`define APB_DEV7_ADDR_HIGH 20'h00FFF // 定时器地址空间结束地址，大小为 4KB

`define APB_DEV2_ADDR_LOW  20'h01000 // SPI
`define APB_DEV2_ADDR_HIGH 20'h01FFF // SPI，4KB地址空间

`define APB_DEV3_ADDR_LOW  20'h02000 // I2C0
`define APB_DEV3_ADDR_HIGH 20'h02FFF // I2C0，4KB地址空间

`define APB_DEV4_ADDR_LOW  20'h03000 // I2C1
`define APB_DEV4_ADDR_HIGH 20'h03FFF // I2C1，4KB地址空间

`define APB_DEV0_ADDR_LOW  20'h04000 // UART0
`define APB_DEV0_ADDR_HIGH 20'h04FFF // UART0，4KB地址空间

`define APB_DEV1_ADDR_LOW  20'h05000 // UART1
`define APB_DEV1_ADDR_HIGH 20'h05FFF // UART1，4KB地址空间

`define APB_DEV5_ADDR_LOW  20'h06000 // GPIO0
`define APB_DEV5_ADDR_HIGH 20'h06FFF // GPIO0，4KB地址空间

`define APB_DEV6_ADDR_LOW  20'h07000 // GPIO1
`define APB_DEV6_ADDR_HIGH 20'h07FFF // GPIO1，4KB地址空间

`define APB_DEV8_ADDR_LOW  20'h08000 // 通用 DMA
`define APB_DEV8_ADDR_HIGH 20'h08FFF // 通用 DMA，4KB地址空间

`define APB_DEV_COUNT 9    // 外设数量

`define FPGA_SOURCE 1 // FPGA源代码标志
