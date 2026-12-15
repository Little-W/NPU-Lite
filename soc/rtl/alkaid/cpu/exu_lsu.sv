/*         
 The MIT License (MIT)

 Copyright © 2025 Yusen Wang @yusen.w@qq.com
                                                                         
 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:
                                                                         
 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.
                                                                         
 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
 */

`include "defines.svh"

// LSU 负责发起访存请求、格式化读写数据、处理非对齐访问和提交读响应
// 读响应携带 commit_id，外部总线延迟变化时仍能保持处理器的提交顺序
// 热缓存是可选的读访问加速结构，关闭时直接使用普通访存数据通路
module exu_lsu #(
    // AXI接口参数
    parameter     C_M_AXI_ID_WIDTH       = 2,
    parameter     C_M_AXI_ADDR_WIDTH     = 32,
    parameter     C_M_AXI_DATA_WIDTH     = 32,
    parameter     C_M_AXI_AWUSER_WIDTH   = 1,
    parameter     C_M_AXI_ARUSER_WIDTH   = 1,
    parameter     C_M_AXI_WUSER_WIDTH    = 1,
    parameter     C_M_AXI_RUSER_WIDTH    = 1,
    parameter     C_M_AXI_BUSER_WIDTH    = 1,
    parameter bit ENABLE_RV64            = 1'b0,
    parameter bit ENABLE_A               = 1'b0,
    parameter bit ENABLE_MISALIGNED_DATA = 1'b0,
    parameter bit ENABLE_LSU_HOT_CACHE   = 1'b0,
    parameter int LSU_HOT_CACHE_DEPTH    = 2,
    parameter int LSU_HOT_CACHE_WAYS     = 1,
    // P3 在 HDU 中保存传输编号与 rd 地址的对应关系
    // 此配置保留全部访存队列和并发能力，只删除重复保存的 rd 地址和传输编号
    parameter bit COMPACT_STAGE3_WADDR   = 1'b0,
    // PIPELINE_STAGES 选择流水级数，并保留原有位置参数顺序
    parameter int PIPELINE_STAGES        = 5,
    parameter bit ENABLE_BPU_ENHANCED    = 1'b0,
    // 仅当上游明确保证 M1 为固定一拍直通 DTCM 时，AR 握手可预告下一拍完成。
    // 缓存或 ping-pong 插入可变响应延迟，必须关闭该路径。
    parameter bit ENABLE_DTCM_LOAD_LOOKAHEAD = 1'b0
) (
    input wire clk,   // 时钟输入
    input wire rst_n,

    input wire                     req_mem_i,
    input wire                     mem_op_lb_i,
    input wire                     mem_op_lh_i,
    input wire                     mem_op_lw_i,
    input wire                     mem_op_lbu_i,
    input wire                     mem_op_lhu_i,
    input wire                     mem_op_lwu_i,
    input wire                     mem_op_ld_i,
    input wire                     mem_op_load_i,
    input wire                     mem_op_store_i,
    input wire                     mem_op_sb_i,
    input wire                     mem_op_sh_i,
    input wire                     mem_op_sw_i,
    input wire                     mem_op_sd_i,
    input wire                     mem_op_amo_i,
    input wire [`AMO_OP_WIDTH-1:0] mem_amo_op_i,
    input wire                     mem_op_amo_d_i,
    input wire [              4:0] rd_addr_i,

    // 写数据和地址输入
    input wire [C_M_AXI_ADDR_WIDTH-1:0] mem_addr_i,
    input wire [   `REG_DATA_WIDTH-1:0] mem_wdata_i,

    input wire [C_M_AXI_DATA_WIDTH/8-1:0] mem_wmask_i,

    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,
    // P3 分配有效位独立于可复用的提交编号数值，并随每条延迟读取路径传递
    input wire                        stage3_ticket_valid_i,

    // 中断信号
    input wire int_assert_i,

    // 访存阻塞指示输出
    output wire mem_stall_o,

    // 指示当前是否有未完成的传输事务
    output wire mem_busy_o,

    input wire lsu_hot_cache_hit_i,
    input wire lsu_hot_cache_way_i,
    input wire [C_M_AXI_DATA_WIDTH-1:0] dtcm_early_rdata_i,
    output wire lsu_early_dtcm_ready_o,
    output wire lsu_hot_cache_ready_o,
    output wire lsu_hot_cache_meta_valid_o,
    output wire [C_M_AXI_ADDR_WIDTH-1:0] lsu_hot_cache_meta_addr_o,
    output wire lsu_hot_cache_meta_way_o,
    output wire lsu_hot_cache_meta_clear_o,
    // 为发射级冲突检查保存每个互斥存储事件的地址和类别
    // 本接口输出紧凑的字地址
    // 发射级可直接比较活动请求、FIFO 请求、拆分请求和填充请求，无需重建完整 AXI 地址
    output wire lsu_hot_cache_meta_live_store_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(
C_M_AXI_DATA_WIDTH/8
)-1:0] lsu_hot_cache_meta_live_store_beat_o,
    output wire lsu_hot_cache_meta_queued_store_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(
C_M_AXI_DATA_WIDTH/8
)-1:0] lsu_hot_cache_meta_queued_store_beat_o,
    output wire lsu_hot_cache_meta_split_store_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(
C_M_AXI_DATA_WIDTH/8
)-1:0] lsu_hot_cache_meta_split_store_beat_o,
    output wire lsu_hot_cache_meta_fill_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(C_M_AXI_DATA_WIDTH/8)-1:0] lsu_hot_cache_meta_fill_beat_o,
    // This is an early, index-only cancellation notice for dispatch.  It
    // never updates the hot-cache directory or data array: those remain
    // qualified by the confirmed AXI AW handshake above.
    output wire lsu_hot_cache_meta_store_pending_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(C_M_AXI_DATA_WIDTH/8)-1:0]
        lsu_hot_cache_meta_store_pending_beat_o,
    // 预握手热缓存全清与填充取消通知（与 write_addr_fire 完全解耦）
    output wire lsu_hot_cache_meta_full_clear_o,
    output wire lsu_hot_cache_meta_fill_preflight_o,

    // 寄存器写回接口
    output wire [ `REG_DATA_WIDTH-1:0] reg_wdata_o,
    output wire                        reg_we_o,
    output wire                        reg_hot_we_o,
    // 两种互斥 LSU 完成类别分别保存目的寄存器、commit_id 和有效状态
    // 待处理状态来自寄存响应或 AMO 状态，在普通响应到达前已经稳定
    // 热缓存状态直接来自当前已确认可立即完成的热读请求字段
    output wire [ `REG_ADDR_WIDTH-1:0] reg_pending_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] pending_commit_id_o,
    output wire                        pending_ticket_valid_o,
    output wire [ `REG_ADDR_WIDTH-1:0] reg_hot_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] hot_commit_id_o,
    output wire                        hot_ticket_valid_o,
    output wire                        reg_dtcm_bypass_lookahead_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] reg_dtcm_bypass_lookahead_commit_id_o,
    output wire [ `REG_ADDR_WIDTH-1:0] reg_waddr_o,

    output wire [`COMMIT_ID_WIDTH-1:0] commit_id_o,

    // AXI4-Full master interface
    // 写地址通道
    output wire [C_M_AXI_ID_WIDTH-1:0] M_AXI_AWID,
    output wire [C_M_AXI_ADDR_WIDTH-1:0] M_AXI_AWADDR,
    output wire [7:0] M_AXI_AWLEN,
    output wire [2:0] M_AXI_AWSIZE,
    output wire [1:0] M_AXI_AWBURST,
    output wire M_AXI_AWLOCK,
    output wire [3:0] M_AXI_AWCACHE,
    output wire [                   2:0] M_AXI_AWPROT,
    output wire [3:0] M_AXI_AWQOS,
    output wire                          M_AXI_AWVALID,
    input  wire                          M_AXI_AWREADY,

    // 写数据通道
    output wire [  C_M_AXI_DATA_WIDTH-1:0] M_AXI_WDATA,
    output wire [C_M_AXI_DATA_WIDTH/8-1:0] M_AXI_WSTRB,
    output wire                            M_AXI_WLAST,
    output wire                            M_AXI_WVALID,
    input  wire                            M_AXI_WREADY,

    // 写响应通道
    input  wire [C_M_AXI_ID_WIDTH-1:0] M_AXI_BID,
    input  wire [1:0]                  M_AXI_BRESP,
    input  wire                        M_AXI_BVALID,
    output wire       M_AXI_BREADY,

    // 读地址通道
    output wire [C_M_AXI_ID_WIDTH-1:0] M_AXI_ARID,
    output wire [C_M_AXI_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [7:0] M_AXI_ARLEN,
    output wire [2:0] M_AXI_ARSIZE,
    output wire [1:0] M_AXI_ARBURST,
    output wire M_AXI_ARLOCK,
    output wire [3:0] M_AXI_ARCACHE,
    output wire [                   2:0] M_AXI_ARPROT,
    output wire [3:0] M_AXI_ARQOS,
    output wire                          M_AXI_ARVALID,
    input  wire                          M_AXI_ARREADY,

    // 读数据通道
    input  wire [C_M_AXI_ID_WIDTH-1:0]   M_AXI_RID,
    input  wire [C_M_AXI_DATA_WIDTH-1:0] M_AXI_RDATA,
    input  wire [                   1:0] M_AXI_RRESP,
    input  wire                          M_AXI_RLAST,
    input  wire                          M_AXI_RVALID,
    output wire                          M_AXI_RREADY
);
    // 内部信号定义
    localparam int BUS_BYTES = C_M_AXI_DATA_WIDTH / 8;
    localparam int BUS_BYTE_IDX_WIDTH = $clog2(BUS_BYTES);
    // The LSU currently issues naturally aligned single-beat transfers.  It
    // still emits complete AXI4 attributes so lock/ID semantics can be used
    // by the interconnect without a protocol shim.
    assign M_AXI_AWID    = {C_M_AXI_ID_WIDTH{1'b1}};
    assign M_AXI_AWLEN   = 8'd0;
    assign M_AXI_AWSIZE  = BUS_BYTE_IDX_WIDTH[2:0];
    assign M_AXI_AWBURST = 2'b01;
    logic atomic_lock_active;
    assign M_AXI_AWLOCK  = atomic_lock_active;
    assign M_AXI_AWCACHE = 4'b0000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_WLAST   = 1'b1;
    assign M_AXI_ARID    = {C_M_AXI_ID_WIDTH{1'b1}};
    assign M_AXI_ARLEN   = 8'd0;
    assign M_AXI_ARSIZE  = BUS_BYTE_IDX_WIDTH[2:0];
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = atomic_lock_active;
    assign M_AXI_ARCACHE = 4'b0000;
    assign M_AXI_ARQOS   = 4'b0000;
    localparam logic [2:0] LOAD_TYPE_LB = 3'd0;
    localparam logic [2:0] LOAD_TYPE_LH = 3'd1;
    localparam logic [2:0] LOAD_TYPE_LW = 3'd2;
    localparam logic [2:0] LOAD_TYPE_LBU = 3'd3;
    localparam logic [2:0] LOAD_TYPE_LHU = 3'd4;
    localparam logic [2:0] LOAD_TYPE_LWU = 3'd5;
    localparam logic [2:0] LOAD_TYPE_LD = 3'd6;
    localparam logic [1:0] MEM_SIZE_BYTE = 2'd0;
    localparam logic [1:0] MEM_SIZE_HALF = 2'd1;
    localparam logic [1:0] MEM_SIZE_WORD = 2'd2;
    localparam logic [1:0] MEM_SIZE_DWORD = 2'd3;
    localparam int HOT_CACHE_DEPTH_REQ = (LSU_HOT_CACHE_DEPTH < 1) ? 1 : LSU_HOT_CACHE_DEPTH;
    localparam int HOT_CACHE_DEPTH =
        (HOT_CACHE_DEPTH_REQ <= 1)  ? 1  :
        (HOT_CACHE_DEPTH_REQ <= 2)  ? 2  :
        (HOT_CACHE_DEPTH_REQ <= 4)  ? 4  :
        (HOT_CACHE_DEPTH_REQ <= 8)  ? 8  :
        (HOT_CACHE_DEPTH_REQ <= 16)  ? 16  :
        (HOT_CACHE_DEPTH_REQ <= 32)  ? 32  :
        (HOT_CACHE_DEPTH_REQ <= 64)  ? 64  : 128;
    localparam int HOT_CACHE_WAYS_REQ = (LSU_HOT_CACHE_WAYS < 2) ? 1 : 2;
    localparam int HOT_CACHE_WAYS = (HOT_CACHE_DEPTH <= 1) ? 1 : HOT_CACHE_WAYS_REQ;
    localparam int HOT_CACHE_SETS = HOT_CACHE_DEPTH / HOT_CACHE_WAYS;
    localparam int HOT_CACHE_INDEX_BITS = (HOT_CACHE_SETS <= 1) ? 0 : $clog2(HOT_CACHE_SETS);
    localparam int HOT_CACHE_IDX_WIDTH = (HOT_CACHE_INDEX_BITS == 0) ? 1 : HOT_CACHE_INDEX_BITS;
    localparam int HOT_CACHE_ENTRY_BITS = (HOT_CACHE_DEPTH <= 1) ? 0 : $clog2(HOT_CACHE_DEPTH);
    localparam int HOT_CACHE_ENTRY_WIDTH = (HOT_CACHE_ENTRY_BITS == 0) ? 1 : HOT_CACHE_ENTRY_BITS;
    localparam int HOT_CACHE_BEAT_ADDR_WIDTH = C_M_AXI_ADDR_WIDTH - BUS_BYTE_IDX_WIDTH;
    localparam int HOT_CACHE_TAG_WIDTH =
        `DTCM_ADDR_WIDTH - BUS_BYTE_IDX_WIDTH - HOT_CACHE_INDEX_BITS;
    localparam int HOT_CACHE_OFFSET_BEAT_WIDTH = `DTCM_ADDR_WIDTH - BUS_BYTE_IDX_WIDTH;
    localparam int HOT_CACHE_DTCM_TAG_WIDTH = C_M_AXI_ADDR_WIDTH - `DTCM_ADDR_WIDTH;
    localparam logic [C_M_AXI_ADDR_WIDTH-1:0] HOT_CACHE_DTCM_BASE = C_M_AXI_ADDR_WIDTH'(`DTCM_BASE_ADDR);
    localparam logic [HOT_CACHE_DTCM_TAG_WIDTH-1:0] HOT_CACHE_DTCM_TAG =
        HOT_CACHE_DTCM_BASE[C_M_AXI_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH];
    // 5 级 RV32 非寄存 DTCM 性能配置启用发射级 DTCM 提前读，替代有损热缓存数据阵列
    localparam bit USE_EARLY_DTCM_READ =
        ENABLE_LSU_HOT_CACHE && !ENABLE_RV64 && (PIPELINE_STAGES == 5) && (`DTCM_REGISTER_RDATA == 0);

    // 地址低位决定字节选择和非对齐处理；完整地址保留给 AXI 请求端口
    logic [BUS_BYTE_IDX_WIDTH-1:0] mem_addr_index;
    logic                          valid_op;  // 有效操作信号（无中断且有内存请求）
    logic                          rv64_mem_op_lwu;
    logic                          rv64_mem_op_ld;
    logic                          rv64_mem_op_sd;
    logic [   `REG_DATA_WIDTH-1:0] normal_store_data_bus;

    // RV64 专有读写类型在 RV32 配置固定为零，避免未使用宽数据判断进入逻辑
    // RV64 数据宽度相关的读写类型单独生成，RV32 不保留这些扩展控制位
    generate
        if (ENABLE_RV64) begin : gen_rv64_mem_ops
            assign rv64_mem_op_lwu = mem_op_lwu_i;
            assign rv64_mem_op_ld  = mem_op_ld_i;
            assign rv64_mem_op_sd  = mem_op_sd_i;
        end else begin : gen_rv32_mem_ops
            assign rv64_mem_op_lwu = 1'b0;
            assign rv64_mem_op_ld  = 1'b0;
            assign rv64_mem_op_sd  = 1'b0;
        end
    endgenerate

    logic [2:0] mem_load_type_i;
    assign mem_load_type_i =
        mem_op_lb_i ? LOAD_TYPE_LB :
        mem_op_lh_i ? LOAD_TYPE_LH :
        mem_op_lbu_i ? LOAD_TYPE_LBU :
        mem_op_lhu_i ? LOAD_TYPE_LHU :
        rv64_mem_op_lwu ? LOAD_TYPE_LWU :
        rv64_mem_op_ld ? LOAD_TYPE_LD :
        LOAD_TYPE_LW;
    logic [1:0] mem_store_size_i;
    assign mem_store_size_i =
        rv64_mem_op_sd ? MEM_SIZE_DWORD :
        mem_op_sw_i ? MEM_SIZE_WORD :
        mem_op_sh_i ? MEM_SIZE_HALF :
        MEM_SIZE_BYTE;
    // 原子操作独占普通请求入口，避免同一周期产生相互冲突的总线命令
    logic atomic_req;
    // 原子请求仅在启用 A 扩展时进入专用处理状态，普通配置固定为非原子访问
    generate
        if (ENABLE_A) begin : gen_a_req_gate
            assign atomic_req = req_mem_i && mem_op_amo_i;
        end else begin : gen_no_a_req_gate
            assign atomic_req = 1'b0;
        end
    endgenerate
    logic normal_req_mem;
    assign normal_req_mem = req_mem_i && !atomic_req;

    // 明确声明下方请求和响应逻辑使用的内部信号，避免依赖隐式网络
    logic                            read_req_valid;
    logic                            write_req_valid;

    // 跨自然字访问分成两次总线操作，第二次信息完整保存以等待第一次结束
    logic                            split_second_valid;
    logic                            split_second_is_store;
    logic [                     2:0] split_second_load_type;
    logic [                     1:0] split_second_store_size;
    logic [     `REG_ADDR_WIDTH-1:0] split_second_rd_addr;
    logic [  C_M_AXI_ADDR_WIDTH-1:0] split_second_mem_addr;
    logic                            split_second_hit_dtcm;
    logic [     `REG_DATA_WIDTH-1:0] split_second_mem_wdata;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] split_second_mem_wmask;
    logic [    `COMMIT_ID_WIDTH-1:0] split_second_commit_id;
    logic                            split_second_ticket_valid;
    logic [                     1:0] split_second_orig_index;

    logic                            split_read_hold_valid;
    logic [                    31:0] split_read_hold_data;

    // 输入请求FIFO相关参数和信号
    localparam INPUT_FIFO_DEPTH = 2;
    localparam INPUT_FIFO_PTR_WIDTH = $clog2(INPUT_FIFO_DEPTH);
    localparam INPUT_FIFO_CNT_WIDTH = $clog2(INPUT_FIFO_DEPTH + 1);
    localparam [INPUT_FIFO_CNT_WIDTH-1:0] INPUT_FIFO_COUNT_ONE = 1;
    localparam [INPUT_FIFO_CNT_WIDTH-1:0] INPUT_FIFO_COUNT_PRE_FULL = INPUT_FIFO_DEPTH - 1;

    // 输入请求FIFO计数器和状态（深度为二的移位头队列，slot0 恒为队头以消除读指针选择器）
    logic [INPUT_FIFO_CNT_WIDTH-1:0] input_fifo_count;
    logic input_fifo_empty;
    logic input_fifo_full;

    // 深度为二的请求队列使用显式寄存器，避免 Vivado 将浅数组推导为 LUTRAM
    logic [2:0] input_fifo0_load_type;
    logic [2:0] input_fifo1_load_type;
    logic [1:0] input_fifo0_store_size;
    logic [1:0] input_fifo1_store_size;
    logic input_fifo0_is_store;
    logic input_fifo1_is_store;
    logic [4:0] input_fifo0_rd_addr;
    logic [4:0] input_fifo1_rd_addr;
    logic [C_M_AXI_ADDR_WIDTH-1:0] input_fifo0_mem_addr;
    logic [C_M_AXI_ADDR_WIDTH-1:0] input_fifo1_mem_addr;
    // 这些字段用于向发射级报告热缓存地址冲突和访问类别
    // 输入 FIFO 同时保存紧凑地址和访问类别
    // 请求出队时无需从完整 AXI 地址重新判断类别
    logic input_fifo0_hot_cacheable;
    logic input_fifo1_hot_cacheable;
    logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] input_fifo0_hot_beat;
    logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] input_fifo1_hot_beat;
    logic input_fifo0_hot_mask_full;
    logic input_fifo1_hot_mask_full;
    logic input_fifo0_hot_mask_any;
    logic input_fifo1_hot_mask_any;
    logic input_fifo0_hot_split_word_first;
    logic input_fifo1_hot_split_word_first;
    logic [`REG_DATA_WIDTH-1:0] input_fifo0_mem_wdata;
    logic [`REG_DATA_WIDTH-1:0] input_fifo1_mem_wdata;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] input_fifo0_mem_wmask;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] input_fifo1_mem_wmask;
    logic [`COMMIT_ID_WIDTH-1:0] input_fifo0_commit_id;
    logic [`COMMIT_ID_WIDTH-1:0] input_fifo1_commit_id;
    logic input_fifo0_ticket_valid;
    logic input_fifo1_ticket_valid;

    // 输入FIFO状态信号
    logic input_fifo_wr_en;
    logic input_fifo_rd_en;
    logic input_fifo_wr_allow;  // 允许写入
    logic input_fifo_rd_allow;  // 允许读取
    logic [                     1:0] input_fifo_op;        // FIFO操作码：00-无操作，01-只弹出，10-只推入，11-同时推入弹出

    // 输入FIFO保护机制
    assign input_fifo_wr_allow = !input_fifo_full;
    assign input_fifo_rd_allow = !input_fifo_empty;

    // 输入源选择 - 如果FIFO非空则使用FIFO输出，否则使用直接输入
    logic effective_from_split_second;
    // 拆分访问路径保存首拍属性和第二拍请求，确保两次传输作为一条架构访存完成
    generate
        if (ENABLE_MISALIGNED_DATA) begin : gen_misaligned_split_second_gate
            assign effective_from_split_second = split_second_valid;
        end else begin : gen_no_misaligned_split_second_gate
            assign effective_from_split_second = 1'b0;
        end
    endgenerate

    logic effective_req_mem_i;
    assign effective_req_mem_i =
        effective_from_split_second ? 1'b1 :
        (input_fifo_empty ? normal_req_mem : 1'b1);
    // 移位头队列直接输出 slot0，节省一级读指针 LUT 选择器
    logic [2:0] input_fifo_load_type_rd;
    assign input_fifo_load_type_rd = input_fifo0_load_type;
    logic [1:0] input_fifo_store_size_rd;
    assign input_fifo_store_size_rd = input_fifo0_store_size;
    logic input_fifo_is_store_rd;
    assign input_fifo_is_store_rd = input_fifo0_is_store;
    logic [4:0] input_fifo_rd_addr_rd;
    assign input_fifo_rd_addr_rd = input_fifo0_rd_addr;
    logic [C_M_AXI_ADDR_WIDTH-1:0] input_fifo_mem_addr_rd;
    assign input_fifo_mem_addr_rd = input_fifo0_mem_addr;
    logic [`REG_DATA_WIDTH-1:0] input_fifo_mem_wdata_rd;
    assign input_fifo_mem_wdata_rd = input_fifo0_mem_wdata;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] input_fifo_mem_wmask_rd;
    assign input_fifo_mem_wmask_rd = input_fifo0_mem_wmask;
    logic [`COMMIT_ID_WIDTH-1:0] input_fifo_commit_id_rd;
    assign input_fifo_commit_id_rd = input_fifo0_commit_id;
    logic input_fifo_ticket_valid_rd;
    assign input_fifo_ticket_valid_rd = input_fifo0_ticket_valid;
    logic [2:0] effective_load_type_i;
    assign effective_load_type_i =
        effective_from_split_second ? split_second_load_type :
        (input_fifo_empty ? mem_load_type_i : input_fifo_load_type_rd);
    logic [1:0] effective_store_size_i;
    assign effective_store_size_i =
        effective_from_split_second ? split_second_store_size :
        (input_fifo_empty ? mem_store_size_i : input_fifo_store_size_rd);
    logic effective_mem_op_load_i;
    assign effective_mem_op_load_i =
        effective_from_split_second ? !split_second_is_store :
        (input_fifo_empty ? mem_op_load_i : !input_fifo_is_store_rd);
    logic effective_mem_op_store_i;
    assign effective_mem_op_store_i =
        effective_from_split_second ? split_second_is_store :
        (input_fifo_empty ? mem_op_store_i : input_fifo_is_store_rd);
    logic [4:0] effective_rd_addr_i;
    assign effective_rd_addr_i = COMPACT_STAGE3_WADDR ? `ZeroReg :
        (effective_from_split_second ? split_second_rd_addr :
         (input_fifo_empty ? rd_addr_i : input_fifo_rd_addr_rd));
    logic [C_M_AXI_ADDR_WIDTH-1:0] effective_mem_addr_i;
    assign effective_mem_addr_i =
        effective_from_split_second ? split_second_mem_addr :
        (input_fifo_empty ? mem_addr_i : input_fifo_mem_addr_rd);
    logic [`REG_DATA_WIDTH-1:0] effective_mem_wdata_i;
    assign effective_mem_wdata_i =
        effective_from_split_second ? split_second_mem_wdata :
        (input_fifo_empty ? mem_wdata_i : input_fifo_mem_wdata_rd);
    logic [C_M_AXI_DATA_WIDTH/8-1:0] effective_mem_wmask_i;
    assign effective_mem_wmask_i =
        effective_from_split_second ? split_second_mem_wmask :
        (input_fifo_empty ? mem_wmask_i : input_fifo_mem_wmask_rd);
    logic [`COMMIT_ID_WIDTH-1:0] effective_commit_id_i;
    assign effective_commit_id_i =
        effective_from_split_second ? split_second_commit_id :
        (input_fifo_empty ? commit_id_i : input_fifo_commit_id_rd);
    logic effective_ticket_valid_i;
    assign effective_ticket_valid_i =
        effective_from_split_second ? split_second_ticket_valid :
        (input_fifo_empty ? stage3_ticket_valid_i :
                            input_fifo_ticket_valid_rd);

    // 输入FIFO控制逻辑 - 简化为普通请求处理
    logic normal_awvalid;
    logic normal_wvalid;
    logic normal_arvalid;
    logic normal_bready;
    logic normal_rready;
    logic lsu_hot_cache_hit;
    logic [C_M_AXI_DATA_WIDTH-1:0] lsu_hot_cache_rdata;

    logic effective_request_accepted;
    assign effective_request_accepted =
        (normal_arvalid && M_AXI_ARREADY) ||
        (effective_req_mem_i && !int_assert_i && effective_mem_op_load_i && lsu_hot_cache_hit) ||
        (normal_awvalid && M_AXI_AWREADY);
    logic input_request_accepted;
    assign input_request_accepted = !effective_from_split_second && effective_request_accepted;

    // MEM 请求出现时先写入输入 FIFO；若 FIFO 为空且本拍已被 AXI 接受，则同拍弹出
    // 这样当前请求仍可直通，同时避免 FIFO 写入使能经过 AXI ready、IFU 和 BRU 组成的长控制路径
    logic should_push_input_fifo;
    assign should_push_input_fifo = normal_req_mem && !int_assert_i && input_fifo_wr_allow;

    // 输入FIFO写入使能
    assign input_fifo_wr_en = should_push_input_fifo;

    // 输入FIFO读取使能 - input_request_accepted 为高时必有队头可弹或空队直通推入
    assign input_fifo_rd_en = input_request_accepted;

    // 输入FIFO操作码生成
    assign input_fifo_op    = {input_fifo_wr_en, input_fifo_rd_en};

    // 基本信号计算 - 使用effective信号
    assign mem_addr_index   = effective_mem_addr_i[BUS_BYTE_IDX_WIDTH-1:0];
    assign valid_op         = effective_req_mem_i && !int_assert_i;

    // 直接使用输入的load和store信号 - 使用effective信号
    logic is_load_op;
    assign is_load_op = effective_mem_op_load_i;
    logic is_store_op;
    assign is_store_op = effective_mem_op_store_i;

    // FIFO相关参数定义
    localparam FIFO_DEPTH = 2;
    localparam FIFO_PTR_WIDTH = $clog2(FIFO_DEPTH);
    localparam FIFO_CNT_WIDTH = $clog2(FIFO_DEPTH + 1);

    // 读FIFO计数器和状态
    logic [FIFO_PTR_WIDTH-1:0] read_fifo_wr_ptr;
    logic [FIFO_PTR_WIDTH-1:0] read_fifo_rd_ptr;
    logic [FIFO_CNT_WIDTH-1:0] read_fifo_count;
    // 热缓存查询只需知道读 FIFO 是否为空，不需使用完整计数
    // 性能配置寄存该条件，使计数比较器不位于当前周期读旁路之前
    // 基础配置继续直接比较 FIFO 计数
    logic read_fifo_empty_q;
    logic  [            1:0] read_fifo_op;    // FIFO操作码：00-无操作，01-只弹出，10-只推入，11-同时推入弹出

    // 写FIFO计数器和状态
    logic [FIFO_PTR_WIDTH-1:0] write_fifo_wr_ptr;
    logic [FIFO_PTR_WIDTH-1:0] write_fifo_rd_ptr;
    logic [FIFO_CNT_WIDTH-1:0] write_fifo_count;
    logic write_fifo_empty_q;
    logic  [            1:0] write_fifo_op;   // FIFO操作码：00-无操作，01-只弹出，10-只推入，11-同时推入弹出

    // 读写响应跟踪同样使用深度为二的显式寄存器，避免推导为 LUTRAM
    logic [2:0] read_fifo0_load_type;
    logic [2:0] read_fifo1_load_type;
    logic [4:0] read_fifo0_rd_addr;
    logic [4:0] read_fifo1_rd_addr;
    logic [BUS_BYTE_IDX_WIDTH-1:0] read_fifo0_mem_addr_index;
    logic [BUS_BYTE_IDX_WIDTH-1:0] read_fifo1_mem_addr_index;
    // 读写保序冲突采用低 8 位字地址保守比较（1 KB 别名窗口，0 CARRY4），消除 30 位全宽比较器关键路径
    localparam int ORDER_CONFLICT_TAG_WIDTH = 8;
    logic [ORDER_CONFLICT_TAG_WIDTH-1:0] read_fifo0_word_addr;
    logic [ORDER_CONFLICT_TAG_WIDTH-1:0] read_fifo1_word_addr;
    logic [`COMMIT_ID_WIDTH-1:0] read_fifo0_commit_id;
    logic [`COMMIT_ID_WIDTH-1:0] read_fifo1_commit_id;
    logic read_fifo0_ticket_valid;
    logic read_fifo1_ticket_valid;
    logic curr_split_first;
    logic curr_split_second;
    logic [1:0] curr_split_index;

    logic [`REG_DATA_WIDTH-1:0] write_fifo0_data;
    logic [`REG_DATA_WIDTH-1:0] write_fifo1_data;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] write_fifo0_strb;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] write_fifo1_strb;

    // 读写FIFO状态信号
    logic read_fifo_empty;
    logic read_fifo_full;
    logic write_fifo_empty;
    // 热缓存完成判断只检查写 FIFO 是否为空
    // 本块单独保存该状态，避免热缓存、普通写请求、AXI 写通道和访存 stall 共用同一高扇出触发器输出
    // 仅启用热缓存时生成该副本，两个状态位使用相同更新规则
    logic write_fifo_empty_for_hot_cache;
    logic write_fifo_full;
    logic read_fifo_wr_allow;  // 允许写入
    logic read_fifo_rd_allow;  // 允许读取
    logic write_fifo_wr_allow;  // 允许写入
    logic write_fifo_rd_allow;  // 允许读取
    logic axi_rready;
    logic axi_bready;
    localparam int WRITE_RESP_DEPTH = 4;
    localparam int WRITE_RESP_CNT_WIDTH = $clog2(WRITE_RESP_DEPTH + 1);
    localparam int WRITE_RESP_PTR_WIDTH =
        (WRITE_RESP_DEPTH > 1) ? $clog2(WRITE_RESP_DEPTH) : 1;
    localparam int WRITE_RESP_ADDR_WIDTH = ORDER_CONFLICT_TAG_WIDTH;
    logic [WRITE_RESP_CNT_WIDTH-1:0] write_resp_count;
    logic [WRITE_RESP_PTR_WIDTH-1:0] write_resp_wr_ptr;
    logic [WRITE_RESP_PTR_WIDTH-1:0] write_resp_rd_ptr;
    logic [WRITE_RESP_DEPTH-1:0] write_resp_addr_valid;
    logic [WRITE_RESP_ADDR_WIDTH-1:0]
        write_resp_word_addr [0:WRITE_RESP_DEPTH-1];
    logic write_resp_pending;
    assign write_resp_pending = |write_resp_count;
    logic write_resp_full;
    assign write_resp_full = (write_resp_count == WRITE_RESP_DEPTH[WRITE_RESP_CNT_WIDTH-1:0]);
    logic write_addr_fire;
    logic write_data_fire;
    logic write_resp_fire;
    logic write_addr_allow;
    logic read_after_write_clear;
    logic  read_after_write_word_conflict;
    logic  write_data_sent_before_addr;
    logic normal_read_response;
    logic queued_read_response;
    logic atomic_stall;
    logic atomic_busy;
    logic amo_idle_ff;
    logic amo_idle_next;

    // FIFO状态计算 - 使用计数器
    logic read_fifo_empty_from_count;
    assign read_fifo_empty_from_count = (read_fifo_count == {FIFO_CNT_WIDTH{1'b0}});
    assign read_fifo_full = (read_fifo_count == FIFO_DEPTH[FIFO_CNT_WIDTH-1:0]);
    logic write_fifo_empty_from_count;
    assign write_fifo_empty_from_count = (write_fifo_count == {FIFO_CNT_WIDTH{1'b0}});
    assign write_fifo_full = (write_fifo_count == FIFO_DEPTH[FIFO_CNT_WIDTH-1:0]);

    generate
        if (ENABLE_LSU_HOT_CACHE) begin : gen_registered_fifo_empty
            logic write_fifo_empty_for_hot_cache_q;

            assign read_fifo_empty                = read_fifo_empty_q;
            assign write_fifo_empty               = write_fifo_empty_q;
            assign write_fifo_empty_for_hot_cache = write_fifo_empty_for_hot_cache_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    read_fifo_empty_q                <= 1'b1;
                    write_fifo_empty_q               <= 1'b1;
                    write_fifo_empty_for_hot_cache_q <= 1'b1;
                end else begin
                    case (read_fifo_op)
                        2'b10: read_fifo_empty_q <= 1'b0;
                        2'b01:
                        read_fifo_empty_q <=
                            (read_fifo_count == {{(FIFO_CNT_WIDTH-1){1'b0}}, 1'b1});
                        default: read_fifo_empty_q <= read_fifo_empty_q;
                    endcase
                    case (write_fifo_op)
                        2'b10: write_fifo_empty_q <= 1'b0;
                        2'b01:
                        write_fifo_empty_q <=
                            (write_fifo_count == {{(FIFO_CNT_WIDTH-1){1'b0}}, 1'b1});
                        default: write_fifo_empty_q <= write_fifo_empty_q;
                    endcase
                    case (write_fifo_op)
                        2'b10: write_fifo_empty_for_hot_cache_q <= 1'b0;
                        2'b01:
                        write_fifo_empty_for_hot_cache_q <=
                            (write_fifo_count == {{(FIFO_CNT_WIDTH-1){1'b0}}, 1'b1});
                        default:
                        write_fifo_empty_for_hot_cache_q <= write_fifo_empty_for_hot_cache_q;
                    endcase
                end
            end
        end else begin : gen_count_fifo_empty
            assign read_fifo_empty                = read_fifo_empty_from_count;
            assign write_fifo_empty               = write_fifo_empty_from_count;
            assign write_fifo_empty_for_hot_cache = write_fifo_empty_from_count;
        end
    endgenerate

    // FIFO保护机制
    assign read_fifo_wr_allow  = !read_fifo_full;
    assign read_fifo_rd_allow  = !read_fifo_empty;
    assign write_fifo_wr_allow = !write_fifo_full;
    assign write_fifo_rd_allow = !write_fifo_empty;

    // 从FIFO中获取当前处理的请求信息 - 使用effective信号
    logic [BUS_BYTE_IDX_WIDTH-1:0] curr_mem_addr_index;
    assign curr_mem_addr_index =
        read_fifo_rd_ptr ? read_fifo1_mem_addr_index : read_fifo0_mem_addr_index;
    logic [2:0] curr_load_type;
    assign curr_load_type = read_fifo_rd_ptr ? read_fifo1_load_type : read_fifo0_load_type;
    logic [`REG_ADDR_WIDTH-1:0] curr_rd_addr;
    assign curr_rd_addr =
        read_fifo_rd_ptr ? read_fifo1_rd_addr : read_fifo0_rd_addr;
    logic [`COMMIT_ID_WIDTH-1:0] curr_commit_id;
    assign curr_commit_id =
        read_fifo_rd_ptr ? read_fifo1_commit_id : read_fifo0_commit_id;
    logic curr_ticket_valid;
    assign curr_ticket_valid = read_fifo_rd_ptr ? read_fifo1_ticket_valid : read_fifo0_ticket_valid;
    logic [ORDER_CONFLICT_TAG_WIDTH-1:0] effective_word_addr;
    assign effective_word_addr =
        effective_mem_addr_i[BUS_BYTE_IDX_WIDTH + ORDER_CONFLICT_TAG_WIDTH - 1 : BUS_BYTE_IDX_WIDTH];
    // AXI read and write channels may progress independently, while accesses
    // to one aligned word must retain architectural order.  Do not bypass
    // same-cycle RVALID into store_after_read_conflict, which breaks the
    // AXI R -> interconnect -> AW/W combinational turnaround path.
    logic read_head_remains;
    assign read_head_remains = !read_fifo_empty;
    logic read_second_remains;
    assign read_second_remains =
        (read_fifo_count == FIFO_DEPTH[FIFO_CNT_WIDTH-1:0]);
    // 按 FIFO 物理槽位直接并行比较，消除 8-bit 读指针多路选择并按 3-bit 分块压缩比较级数
    logic read_entry0_remains;
    logic read_entry1_remains;
    assign read_entry0_remains = read_fifo_rd_ptr ? read_second_remains : read_head_remains;
    assign read_entry1_remains = read_fifo_rd_ptr ? read_head_remains : read_second_remains;

    logic store_after_read_conflict;
    generate
        if (ORDER_CONFLICT_TAG_WIDTH == 8) begin : gen_sar_cmp8_balanced
            logic sar_rf0_eq_lo;
            logic sar_rf0_eq_mid;
            logic sar_rf0_eq_hi;
            logic sar_rf1_eq_lo;
            logic sar_rf1_eq_mid;
            logic sar_rf1_eq_hi;

            assign sar_rf0_eq_lo  = (read_fifo0_word_addr[2:0] == effective_word_addr[2:0]);
            assign sar_rf0_eq_mid = (read_fifo0_word_addr[5:3] == effective_word_addr[5:3]);
            assign sar_rf0_eq_hi  = read_entry0_remains &&
                                    (read_fifo0_word_addr[7:6] == effective_word_addr[7:6]);

            assign sar_rf1_eq_lo  = (read_fifo1_word_addr[2:0] == effective_word_addr[2:0]);
            assign sar_rf1_eq_mid = (read_fifo1_word_addr[5:3] == effective_word_addr[5:3]);
            assign sar_rf1_eq_hi  = read_entry1_remains &&
                                    (read_fifo1_word_addr[7:6] == effective_word_addr[7:6]);

            assign store_after_read_conflict =
                (sar_rf0_eq_lo && sar_rf0_eq_mid && sar_rf0_eq_hi) ||
                (sar_rf1_eq_lo && sar_rf1_eq_mid && sar_rf1_eq_hi);
        end else begin : gen_sar_cmp_generic
            assign store_after_read_conflict =
                (read_entry0_remains && (read_fifo0_word_addr == effective_word_addr)) ||
                (read_entry1_remains && (read_fifo1_word_addr == effective_word_addr));
        end
    endgenerate

    logic split_req;
    logic split_load_req;
    logic split_store_req;
    logic [`REG_DATA_WIDTH-1:0] effective_mem_wdata_bus;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] effective_mem_wmask_bus;
    logic [`REG_DATA_WIDTH-1:0] split_store_second_data;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] split_second_wstrb_full;
    logic [C_M_AXI_ADDR_WIDTH-1:0] split_next_addr;
    logic read_issue_split_first;
    logic read_issue_split_second;
    logic [1:0] read_issue_split_index;
    logic [`REG_DATA_WIDTH-1:0] split_load_result;
    logic split_pending_busy;
    // 热缓存只需知道拆分访问是否仍未完成
    // 本块单独保存该状态，避免将两个拆分有效位同时接入热缓存控制
    // 该状态的更新结果与拆分状态机一致，也用于热缓存命中后的发射控制
    logic split_pending_busy_for_hot_cache;
    // 仅拆分后的第二次响应跨寄存位置；普通非拆分读取保持原有响应拍完成
    logic split_load_valid_q;
    logic [31:0] split_load_first_data_q;
    // RV32 字拆分最多需要对齐响应的低三个字节，偏移 1、2、3 分别需要 8、16、24 位
    // 不保存未使用的高字节可以让 Vivado 删除无效寄存器位
    logic [23:0] split_load_second_data_q;
    logic [1:0] split_load_index_q;
    logic [2:0] split_load_type_q;
    logic [`REG_ADDR_WIDTH-1:0] split_load_rd_addr_q;
    logic [`COMMIT_ID_WIDTH-1:0] split_load_commit_id_q;
    logic split_load_ticket_valid_q;
    logic split_load_capture;

    generate
        if (ENABLE_MISALIGNED_DATA) begin : gen_misaligned_split_path
            function automatic [31:0] assemble_split_word32(
                input [1:0] idx, input [31:0] first_word, input [31:0] second_word);
                begin
                    unique case (idx)
                        2'd1: assemble_split_word32 = {second_word[7:0], first_word[31:8]};
                        2'd2: assemble_split_word32 = {second_word[15:0], first_word[31:16]};
                        2'd3: assemble_split_word32 = {second_word[23:0], first_word[31:24]};
                        default: assemble_split_word32 = first_word;
                    endcase
                end
            endfunction

            function automatic [`REG_DATA_WIDTH-1:0] align_store_rv32(
                input [`REG_DATA_WIDTH-1:0] data_i, input [1:0] idx_i);
                begin
                    unique case (idx_i)
                        2'd1: align_store_rv32 = data_i << 5'd8;
                        2'd2: align_store_rv32 = data_i << 5'd16;
                        2'd3: align_store_rv32 = data_i << 5'd24;
                        default: align_store_rv32 = data_i;
                    endcase
                end
            endfunction

            logic effective_load_half;
            assign effective_load_half =
                (effective_load_type_i == LOAD_TYPE_LH) ||
                (effective_load_type_i == LOAD_TYPE_LHU);
            logic effective_load_word;
            assign effective_load_word = effective_load_type_i == LOAD_TYPE_LW;
            logic effective_store_half;
            assign effective_store_half = effective_store_size_i == MEM_SIZE_HALF;
            logic effective_store_word;
            assign effective_store_word = effective_store_size_i == MEM_SIZE_WORD;
            logic split_rv32_supported;
            assign split_rv32_supported = !ENABLE_RV64;
            logic split_load_half_cross;
            assign split_load_half_cross = effective_load_half && (mem_addr_index[1:0] == 2'd3);
            logic split_load_word_cross;
            assign split_load_word_cross = effective_load_word && (mem_addr_index[1:0] != 2'd0);
            logic split_store_half_cross;
            assign split_store_half_cross = effective_store_half && (mem_addr_index[1:0] == 2'd3);
            logic split_store_word_cross;
            assign split_store_word_cross = effective_store_word && (mem_addr_index[1:0] != 2'd0);
            logic split_first_accepted;
            logic split_second_accepted;
            assign split_second_accepted = effective_from_split_second && effective_request_accepted;
            logic [1:0] split_addr_index2;
            assign split_addr_index2 = mem_addr_index[1:0];
            logic [31:0] split_store_word;
            assign split_store_word = effective_mem_wdata_i[31:0];
            logic [31:0] split_store_second_data32;
            logic [3:0] split_first_wstrb4;
            logic [3:0] split_second_wstrb4;
            logic [C_M_AXI_DATA_WIDTH/8-1:0] split_first_wstrb_full;
            logic [31:0] split_word_result32;
            logic [15:0] split_half_result16;
            logic [`REG_DATA_WIDTH-1:0] split_lh_result;
            logic [`REG_DATA_WIDTH-1:0] split_lhu_result;
            logic signed [31:0] split_lw_signed;
            logic [`REG_DATA_WIDTH-1:0] split_lw_result;
            logic split_second_valid_q;
            logic split_second_is_store_q;
            logic [2:0] split_second_load_type_q;
            logic [1:0] split_second_store_size_q;
            logic [`REG_ADDR_WIDTH-1:0] split_second_rd_addr_q;
            logic [C_M_AXI_ADDR_WIDTH-1:0] split_second_mem_addr_q;
            logic split_second_hit_dtcm_q;
            logic [`REG_DATA_WIDTH-1:0] split_second_mem_wdata_q;
            logic [C_M_AXI_DATA_WIDTH/8-1:0] split_second_mem_wmask_q;
            logic [`COMMIT_ID_WIDTH-1:0] split_second_commit_id_q;
            logic split_second_ticket_valid_q;
            logic [1:0] split_second_orig_index_q;
            logic split_read_hold_valid_q;
            logic [31:0] split_read_hold_data_q;
            logic split_pending_busy_for_hot_cache_q;
            logic split_second_valid_next;
            assign split_second_valid_next = split_second_accepted ? 1'b0 :
                                           split_first_accepted ? 1'b1 :
                                                                  split_second_valid_q;
            logic split_read_hold_valid_next;
            assign split_read_hold_valid_next =
                (queued_read_response && curr_split_first) ? 1'b1 :
                (queued_read_response && curr_split_second) ? 1'b0 :
                                                               split_read_hold_valid_q;

            // 读取和存储的拆分条件分别计算
            // effective_access_* 选择器若在最终 is_store 判断前使用，会让 load_type 错误影响存储掩码和热缓存地址事件
            assign split_load_req =
                !effective_from_split_second && split_rv32_supported &&
                valid_op && is_load_op &&
                (split_load_half_cross || split_load_word_cross);
            assign split_store_req =
                !effective_from_split_second && split_rv32_supported &&
                valid_op && is_store_op &&
                (split_store_half_cross || split_store_word_cross);
            assign split_req = split_load_req || split_store_req;
            assign split_first_accepted = split_req && effective_request_accepted;
            assign split_next_addr = {effective_mem_addr_i[C_M_AXI_ADDR_WIDTH-1:2] + 1'b1, 2'b00};

            // 组合块按原访问宽度和地址低位构造第二次写数据及两次传输的字节掩码
            // 首拍写数据与 align_store_rv32(normal_store_data_bus) 完全一致，直接复用以省去重复移位器与 32 位选择器
            always_comb begin
                unique case (split_addr_index2)
                    2'd1: begin
                        split_store_second_data32 = {24'b0, split_store_word[31:24]};
                        split_first_wstrb4        = 4'b1110;
                        split_second_wstrb4       = 4'b0001;
                    end
                    2'd2: begin
                        split_store_second_data32 = {16'b0, split_store_word[31:16]};
                        split_first_wstrb4        = 4'b1100;
                        split_second_wstrb4       = 4'b0011;
                    end
                    default: begin
                        split_first_wstrb4       = 4'b1000;
                        if (effective_store_half) begin
                            split_store_second_data32 = {24'b0, split_store_word[15:8]};
                            split_second_wstrb4       = 4'b0001;
                        end else begin
                            split_store_second_data32 = {8'b0, split_store_word[31:8]};
                            split_second_wstrb4       = 4'b0111;
                        end
                    end
                endcase
            end

            assign split_first_wstrb_full  = (C_M_AXI_DATA_WIDTH/8)'(split_first_wstrb4);
            assign split_second_wstrb_full = (C_M_AXI_DATA_WIDTH/8)'(split_second_wstrb4);
            assign split_store_second_data = `REG_DATA_WIDTH'(split_store_second_data32);

            if (ENABLE_RV64) begin : gen_rv64_store_data
                assign normal_store_data_bus = effective_mem_wdata_i;
            end else begin : gen_rv32_store_data
                assign normal_store_data_bus = align_store_rv32(
                    effective_mem_wdata_i, mem_addr_index[1:0]
                );
            end

            assign effective_mem_wdata_bus = normal_store_data_bus;
            assign effective_mem_wmask_bus =
                split_store_req ? split_first_wstrb_full : effective_mem_wmask_i;

            assign split_word_result32 = assemble_split_word32(
                split_load_index_q, split_load_first_data_q, {8'b0, split_load_second_data_q}
            );
            assign split_half_result16 = {
                split_load_second_data_q[7:0], split_load_first_data_q[31:24]
            };
            assign split_lh_result = {
                {(`REG_DATA_WIDTH - 16) {split_half_result16[15]}}, split_half_result16
            };
            assign split_lhu_result = {{(`REG_DATA_WIDTH - 16) {1'b0}}, split_half_result16};
            assign split_lw_signed = split_word_result32;
            assign split_lw_result = `REG_DATA_WIDTH'($signed(split_lw_signed));

            assign split_load_result =
                (split_load_type_q == LOAD_TYPE_LH) ? split_lh_result :
                (split_load_type_q == LOAD_TYPE_LHU) ? split_lhu_result :
                split_lw_result;

            assign read_issue_split_first = split_load_req;
            assign read_issue_split_second = effective_from_split_second && is_load_op;
            assign read_issue_split_index =
                effective_from_split_second ? split_second_orig_index : mem_addr_index[1:0];
            assign split_pending_busy = split_second_valid || split_read_hold_valid;
            assign split_pending_busy_for_hot_cache = split_pending_busy_for_hot_cache_q;
            assign split_second_valid = split_second_valid_q;
            assign split_second_is_store = split_second_is_store_q;
            assign split_second_load_type = split_second_load_type_q;
            assign split_second_store_size = split_second_store_size_q;
            assign split_second_rd_addr = split_second_rd_addr_q;
            assign split_second_mem_addr = split_second_mem_addr_q;
            assign split_second_hit_dtcm = split_second_hit_dtcm_q;
            assign split_second_mem_wdata = split_second_mem_wdata_q;
            assign split_second_mem_wmask = split_second_mem_wmask_q;
            assign split_second_commit_id = split_second_commit_id_q;
            assign split_second_ticket_valid = split_second_ticket_valid_q;
            assign split_second_orig_index = split_second_orig_index_q;
            assign split_read_hold_valid = split_read_hold_valid_q;
            assign split_read_hold_data = split_read_hold_data_q;

            // 拆分状态机记录第二拍是否待发，异常或复位时清除未完成访问
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    split_second_valid_q <= 1'b0;
                end else if (split_second_accepted) begin
                    split_second_valid_q <= 1'b0;
                end else if (split_first_accepted) begin
                    split_second_valid_q <= 1'b1;
                end
            end

            // 该状态副本使用第二次请求和两段读响应计算出的下一状态
            // 时钟沿后的值与 split_pending_busy 相同，因此不改变热缓存命中条件
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    split_pending_busy_for_hot_cache_q <= 1'b0;
                end else begin
                    split_pending_busy_for_hot_cache_q <=
                        split_second_valid_next || split_read_hold_valid_next;
                end
            end

            // 没有待处理的拆分请求时，根据当前有效请求提前计算第二次传输所需的操作类型、地址、数据和字节掩码
            // split_second_valid_q 仍为低，因此这些字段与 split_first_accepted 置位时保存的内容一致
            // 有效位为高后，这些字段保持到第二次传输被 AXI 接收
            // AXI 接收状态只更新一个有效位，不进入各宽数据字段的 CE 或复位输入
            always_ff @(posedge clk) begin
                if (!split_second_valid_q) begin
                    split_second_is_store_q     <= is_store_op;
                    split_second_load_type_q    <= effective_load_type_i;
                    split_second_store_size_q   <= effective_store_size_i;
                    split_second_rd_addr_q      <= effective_rd_addr_i;
                    split_second_mem_addr_q     <= split_next_addr;
                    // 预译码拆分第二拍是否命中 DTCM，避免发射周期经 3:1 地址选择器后再做高位比较
                    split_second_hit_dtcm_q     <=
                        (split_next_addr[C_M_AXI_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                         HOT_CACHE_DTCM_TAG);
                    split_second_mem_wdata_q    <= split_store_second_data;
                    split_second_mem_wmask_q    <= split_second_wstrb_full;
                    split_second_commit_id_q    <= effective_commit_id_i;
                    split_second_ticket_valid_q <= effective_ticket_valid_i;
                    split_second_orig_index_q   <= mem_addr_index[1:0];
                end
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    split_read_hold_valid_q <= 1'b0;
                end else if (queued_read_response && curr_split_first) begin
                    split_read_hold_valid_q <= 1'b1;
                end else if (queued_read_response && curr_split_second) begin
                    split_read_hold_valid_q <= 1'b0;
                end
            end

            // 拆分响应数据只有在有效位为高时才会使用，因此数据寄存器和索引寄存器不需要异步复位
            // 这样可以避免在同一组寄存器中混用置位和复位控制
            always_ff @(posedge clk) begin
                if (queued_read_response && curr_split_first) begin
                    split_read_hold_data_q <= M_AXI_RDATA[31:0];
                end
            end
        end else begin : gen_no_misaligned_split_req
            assign split_req                        = 1'b0;
            assign split_load_req                   = 1'b0;
            assign split_store_req                  = 1'b0;
            assign normal_store_data_bus            = effective_mem_wdata_i;
            assign effective_mem_wdata_bus          = effective_mem_wdata_i;
            assign effective_mem_wmask_bus          = effective_mem_wmask_i;
            assign split_store_second_data          = {`REG_DATA_WIDTH{1'b0}};
            assign split_second_wstrb_full          = {(C_M_AXI_DATA_WIDTH / 8) {1'b0}};
            assign split_next_addr                  = {C_M_AXI_ADDR_WIDTH{1'b0}};
            assign read_issue_split_first           = 1'b0;
            assign read_issue_split_second          = 1'b0;
            assign read_issue_split_index           = 2'b00;
            assign split_load_result                = {`REG_DATA_WIDTH{1'b0}};
            assign split_pending_busy               = 1'b0;
            assign split_pending_busy_for_hot_cache = 1'b0;
            assign split_second_valid               = 1'b0;
            assign split_second_is_store            = 1'b0;
            assign split_second_load_type           = LOAD_TYPE_LW;
            assign split_second_store_size          = MEM_SIZE_BYTE;
            assign split_second_rd_addr             = {`REG_ADDR_WIDTH{1'b0}};
            assign split_second_mem_addr            = {C_M_AXI_ADDR_WIDTH{1'b0}};
            assign split_second_hit_dtcm            = 1'b0;
            assign split_second_mem_wdata           = {`REG_DATA_WIDTH{1'b0}};
            assign split_second_mem_wmask           = {(C_M_AXI_DATA_WIDTH / 8) {1'b0}};
            assign split_second_commit_id           = {`COMMIT_ID_WIDTH{1'b0}};
            assign split_second_ticket_valid        = 1'b0;
            assign split_second_orig_index          = 2'b00;
            assign split_read_hold_valid            = 1'b0;
            assign split_read_hold_data             = 32'b0;
        end
    endgenerate

    assign split_load_capture = normal_read_response && read_fifo_rd_allow && curr_split_second;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            split_load_valid_q        <= 1'b0;
            split_load_ticket_valid_q <= 1'b0;
        end else begin
            // split_load_valid_q 为高时，RREADY 和新的 AR 发起均被阻塞，因此该拆分读状态独占普通 LSU 写回端口
            split_load_valid_q <= split_load_capture;
            if (split_load_capture) begin
                split_load_ticket_valid_q <= curr_ticket_valid;
            end
        end
    end

    // 拆分读完成时锁存两段响应、地址低位和目的信息，下一拍组合完整装载结果
    always_ff @(posedge clk) begin
        if (split_load_capture) begin
            split_load_first_data_q  <= split_read_hold_data;
            split_load_second_data_q <= M_AXI_RDATA[23:0];
            split_load_index_q       <= curr_split_index;
            split_load_type_q        <= curr_load_type;
            split_load_rd_addr_q     <= curr_rd_addr;
            split_load_commit_id_q   <= curr_commit_id;
        end
    end

    // 生成请求有效信号
    assign read_req_valid = valid_op && is_load_op;
    assign write_req_valid = valid_op && is_store_op;
    assign write_addr_allow = !write_fifo_full && !write_resp_full;
    // Keep read-after-write ordering only for outstanding stores to the same
    // naturally aligned bus word.  AXI B responses share one ID and retire
    // the recorded AW addresses in issue order.
    // 按 3-bit 分块并行比较 4 项在途写地址（与 store_after_read_conflict 对齐），将 RAW 冲突树压缩至 3 级 LUT
    generate
        if ((ORDER_CONFLICT_TAG_WIDTH == 8) && (WRITE_RESP_DEPTH == 4)) begin : gen_raw_cmp8_balanced
            logic [3:0] raw_entry_hit;
            genvar raw_idx;
            for (raw_idx = 0; raw_idx < 4; raw_idx = raw_idx + 1) begin : gen_raw_entry
                logic raw_eq_lo;
                logic raw_eq_mid;
                logic raw_eq_hi;

                assign raw_eq_lo  = (write_resp_word_addr[raw_idx][2:0] == effective_word_addr[2:0]);
                assign raw_eq_mid = (write_resp_word_addr[raw_idx][5:3] == effective_word_addr[5:3]);
                assign raw_eq_hi  = write_resp_addr_valid[raw_idx] &&
                                    (write_resp_word_addr[raw_idx][7:6] == effective_word_addr[7:6]);
                assign raw_entry_hit[raw_idx] = raw_eq_lo && raw_eq_mid && raw_eq_hi;
            end
            assign read_after_write_word_conflict = |raw_entry_hit;
        end else begin : gen_raw_cmp_generic
            integer write_resp_addr_index;
            always_comb begin
                read_after_write_word_conflict = 1'b0;
                for (write_resp_addr_index = 0;
                     write_resp_addr_index < WRITE_RESP_DEPTH;
                     write_resp_addr_index = write_resp_addr_index + 1) begin
                    if (write_resp_addr_valid[write_resp_addr_index] &&
                        (write_resp_word_addr[write_resp_addr_index] ==
                         effective_word_addr)) begin
                        read_after_write_word_conflict = 1'b1;
                    end
                end
            end
        end
    endgenerate
    assign read_after_write_clear = !read_after_write_word_conflict;
    // 访存阻塞信号 - 简化为32位指令处理
    assign mem_stall_o = (normal_req_mem && !int_assert_i && input_fifo_full) || atomic_stall;
    assign mem_busy_o = write_req_valid || !write_fifo_empty ||
	                         write_resp_pending || atomic_busy ||
	                         split_req || split_pending_busy ||
                             split_load_valid_q;

    // 在由固定延迟完成有效位控制的 DTCM 提前读取逻辑前，先声明读取 FIFO 控制信号
    logic read_fifo_wr_en;
    logic read_fifo_rd_en;

    // 直通 DTCM 在 AR 握手后一拍返回；提前登记完成所有权，避免相关指令
    // 再等待一个 RVALID 可见周期。该常量参数由 SoC 的实际 M1 拓扑限定。
    // 预译码当前有效访存是否命中 DTCM（拆分第二拍与 FIFO 队首复用已寄存标志）
    // 按 <=6 位分块比较 DTCM 高位标签，使 16 位比较器在首级仅占 3 个并列 LUT6，便于与控制位合并
    logic live_hit_dtcm_c0;
    logic live_hit_dtcm_c1;
    logic live_hit_dtcm_c2;
    logic live_hit_dtcm;
    generate
        if ((HOT_CACHE_DTCM_TAG_WIDTH > 12) && (HOT_CACHE_DTCM_TAG_WIDTH <= 18)) begin : gen_live_hit_dtcm_split3
            assign live_hit_dtcm_c0 =
                (mem_addr_i[`DTCM_ADDR_WIDTH + 5 : `DTCM_ADDR_WIDTH] == HOT_CACHE_DTCM_TAG[5:0]);
            assign live_hit_dtcm_c1 =
                (mem_addr_i[`DTCM_ADDR_WIDTH + 11 : `DTCM_ADDR_WIDTH + 6] == HOT_CACHE_DTCM_TAG[11:6]);
            assign live_hit_dtcm_c2 =
                (mem_addr_i[C_M_AXI_ADDR_WIDTH - 1 : `DTCM_ADDR_WIDTH + 12] ==
                 HOT_CACHE_DTCM_TAG[HOT_CACHE_DTCM_TAG_WIDTH - 1 : 12]);
        end else begin : gen_live_hit_dtcm_generic
            assign live_hit_dtcm_c0 =
                (mem_addr_i[C_M_AXI_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] == HOT_CACHE_DTCM_TAG);
            assign live_hit_dtcm_c1 = 1'b1;
            assign live_hit_dtcm_c2 = 1'b1;
        end
    endgenerate
    assign live_hit_dtcm = live_hit_dtcm_c0 && live_hit_dtcm_c1 && live_hit_dtcm_c2;
    logic effective_hit_dtcm;
    assign effective_hit_dtcm =
        effective_from_split_second ? split_second_hit_dtcm :
        (input_fifo_empty ? live_hit_dtcm : input_fifo0_hot_cacheable);

    logic dtcm_read_issue;
    assign dtcm_read_issue =
        ENABLE_DTCM_LOAD_LOOKAHEAD &&
        effective_ticket_valid_i &&
        normal_arvalid && M_AXI_ARREADY &&
        effective_hit_dtcm &&
        !read_issue_split_first &&
        !read_issue_split_second &&
        (read_fifo_empty ||
         ((read_fifo_count == {{(FIFO_CNT_WIDTH-1){1'b0}}, 1'b1}) &&
          normal_read_response));
    assign reg_dtcm_bypass_lookahead_valid_o     = dtcm_read_issue;
    assign reg_dtcm_bypass_lookahead_commit_id_o = effective_commit_id_i;

    // 写请求FIFO操作
    logic write_fifo_wr_en;
    logic write_fifo_data_wr_en;
    logic write_fifo_rd_en;

    // 读控制信号逻辑
    assign axi_rready = 1'b1;  // 始终保持读数据通道ready

    // 读 FIFO 写入使能：地址握手成功但数据未同时到达时，保存待返回的读请求
    assign normal_read_response = M_AXI_RVALID & normal_rready;
    assign queued_read_response = normal_read_response & read_fifo_rd_allow;
    assign read_fifo_wr_en = (normal_arvalid & M_AXI_ARREADY) &
                             (~(M_AXI_RVALID | read_fifo_full) | read_fifo_rd_allow) &
                             read_fifo_wr_allow;

    // 读 FIFO 读取使能：等待中的数据到达并完成握手时，释放队首请求
    assign read_fifo_rd_en = queued_read_response;

    // 写数据先于写地址完成握手时记录当前请求，避免在写地址等待期间重复发送相同数据
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_data_sent_before_addr <= 1'b0;
        end else if (write_addr_fire) begin
            write_data_sent_before_addr <= 1'b0;
        end else if (write_fifo_empty && write_data_fire) begin
            write_data_sent_before_addr <= 1'b1;
        end
    end

    // FIFO 为空且 AW、W 同拍握手时仍走直通；否则地址握手后缓存尚未发送的写数据
    // WVALID 不能等待 AWREADY，否则部分 AXI 从设备的 AW FIFO 满后会形成
    // AWVALID=1/WVALID=0/AWREADY=0 的死锁
    assign write_fifo_wr_en = write_addr_fire &
	                              !write_data_sent_before_addr &
	                              (!write_fifo_empty || !write_data_fire) &
	                              write_fifo_wr_allow;
    assign write_fifo_data_wr_en = write_fifo_wr_en;

    // 写 FIFO 读取使能：FIFO 非空且写数据握手完成时，释放最早的写请求
    assign write_fifo_rd_en = write_fifo_rd_allow & normal_wvalid & M_AXI_WREADY;

    // FIFO操作码生成，使用位拼接整理
    assign read_fifo_op = {read_fifo_wr_en, read_fifo_rd_en};
    assign write_fifo_op = {write_fifo_wr_en, write_fifo_rd_en};
    assign write_addr_fire = normal_awvalid && M_AXI_AWREADY;
    assign write_data_fire = normal_wvalid && M_AXI_WREADY;
    assign write_resp_fire = M_AXI_BVALID && normal_bready;

    // 热缓存将近期可缓存地址的标签和数据分开保存，命中时只改变读数据选择
    // 该表只在参数启用时生成，普通访存不携带热缓存的标签、索引或数据状态
    generate
        if (USE_EARLY_DTCM_READ) begin : gen_lsu_early_dtcm_read
            // 预寄存浅层读队列/拆分写回/原子空闲联合标志，不引入输入或写队列关键路径，
            // 将下游全部 8 个空闲触发器压缩至 6 个（单级 LUT6）
            logic read_fifo_empty_next;
            logic early_dtcm_r_amo_idle_q;

            always_comb begin
                case (read_fifo_op)
                    2'b10:   read_fifo_empty_next = 1'b0;
                    2'b01:   read_fifo_empty_next =
                                 (read_fifo_count == {{(FIFO_CNT_WIDTH-1){1'b0}}, 1'b1});
                    default: read_fifo_empty_next = read_fifo_empty;
                endcase
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    early_dtcm_r_amo_idle_q <= 1'b1;
                end else begin
                    early_dtcm_r_amo_idle_q <=
                        read_fifo_empty_next && !split_load_capture && amo_idle_next;
                end
            end

            // 发射级已于上一拍直接读取 DTCM（含同拍写旁路），本拍零气泡完成装载
            // 仅 4 个纯触发器空闲标志（单级 LUT4），避免 atomic_req 提前串联拉深热读路径
            logic hot_cache_idle_ff;
            assign hot_cache_idle_ff =
                early_dtcm_r_amo_idle_q &&
                input_fifo_empty &&
                write_fifo_empty_for_hot_cache &&
                !split_pending_busy_for_hot_cache;

            logic hot_cache_can_serve;
            assign hot_cache_can_serve = hot_cache_idle_ff && !atomic_req;

            logic hot_load_dispatch_hit;
            assign hot_load_dispatch_hit =
                hot_cache_idle_ff && lsu_hot_cache_hit_i && !int_assert_i && !atomic_req;

            // 跟踪在途外部（非 DTCM）写事务，避免与路由器外部 AXI 写通路并发
            // write_addr_fire 仅在 normal_awvalid (!amo_bus_active) 时置位，直接复用预译码的 effective_hit_dtcm
            logic ext_write_pending_q;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    ext_write_pending_q <= 1'b0;
                end else if (write_addr_fire && !effective_hit_dtcm) begin
                    ext_write_pending_q <= 1'b1;
                end else if (!write_resp_pending ||
                             (write_resp_fire &&
                              (write_resp_count == {{(WRITE_RESP_CNT_WIDTH-1){1'b0}}, 1'b1}))) begin
                    ext_write_pending_q <= 1'b0;
                end
            end

            // 当前 EX 指令不占用 DTCM 读口、不发外部 AXI 且无拆分/原子事务时允许下一条 DTCM 装载提前读
            // 全部 6 个空闲触发器合并于单级 LUT6，配合原始控制位构造 <=3 级平衡阻塞树
            logic early_dtcm_idle_ff;
            assign early_dtcm_idle_ff =
                early_dtcm_r_amo_idle_q &&
                input_fifo_empty &&
                write_fifo_empty_for_hot_cache &&
                !split_pending_busy_for_hot_cache &&
                !ext_write_pending_q &&
                !write_data_sent_before_addr;

            logic ex_live_req_valid;
            assign ex_live_req_valid = req_mem_i && !int_assert_i;

            // 将非热读装载与非对齐拆分条件预合为 2 级浅树，使 live_hit_dtcm 与 6-FF 空闲位直入末级 LUT6
            logic ex_split_or_nonhot_load_block;
            if (ENABLE_MISALIGNED_DATA) begin : gen_early_dtcm_split_block
                // 与 mem_load_type_i / mem_store_size_i 编码优先级严格等价，直接映射为单级 LUT6 与 LUT5
                logic live_split_load_cross;
                assign live_split_load_cross =
                    (!mem_op_lb_i && (mem_op_lh_i || (!mem_op_lbu_i && mem_op_lhu_i)) &&
                     (&mem_addr_i[1:0])) ||
                    (!mem_op_lb_i && !mem_op_lh_i && !mem_op_lbu_i && !mem_op_lhu_i &&
                     (|mem_addr_i[1:0]));

                logic live_split_store_hit;
                assign live_split_store_hit =
                    mem_op_store_i &&
                    ((mem_op_sw_i && (|mem_addr_i[1:0])) ||
                     (!mem_op_sw_i && mem_op_sh_i && (&mem_addr_i[1:0])));

                assign ex_split_or_nonhot_load_block =
                    (mem_op_load_i && (!lsu_hot_cache_hit_i || live_split_load_cross)) ||
                    live_split_store_hit;
            end else begin : gen_no_early_dtcm_split_block
                assign ex_split_or_nonhot_load_block =
                    mem_op_load_i && !lsu_hot_cache_hit_i;
            end

            assign lsu_early_dtcm_ready_o =
                early_dtcm_idle_ff &&
                !atomic_req &&
                !(ex_live_req_valid &&
                  (ex_split_or_nonhot_load_block || (mem_op_store_i && !live_hit_dtcm)));
            assign lsu_hot_cache_hit                       = hot_load_dispatch_hit;
            assign lsu_hot_cache_rdata                     = dtcm_early_rdata_i;
            assign lsu_hot_cache_ready_o                   = hot_cache_can_serve;
            assign lsu_hot_cache_meta_valid_o              = 1'b0;
            assign lsu_hot_cache_meta_addr_o               = {C_M_AXI_ADDR_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_way_o                = 1'b0;
            assign lsu_hot_cache_meta_clear_o              = 1'b0;
            assign lsu_hot_cache_meta_live_store_valid_o   = 1'b0;
            assign lsu_hot_cache_meta_live_store_beat_o    = {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_queued_store_valid_o = 1'b0;
            assign lsu_hot_cache_meta_queued_store_beat_o  = {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_split_store_valid_o  = 1'b0;
            assign lsu_hot_cache_meta_split_store_beat_o   = {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_fill_valid_o         = 1'b0;
            assign lsu_hot_cache_meta_fill_beat_o          = {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_store_pending_valid_o = 1'b0;
            assign lsu_hot_cache_meta_store_pending_beat_o =
                {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_full_clear_o         = 1'b0;
            assign lsu_hot_cache_meta_fill_preflight_o     = 1'b0;
        end else if (ENABLE_LSU_HOT_CACHE) begin : gen_lsu_hot_cache
            assign lsu_early_dtcm_ready_o = 1'b0;
            logic read_fifo0_hot_cacheable;
            logic read_fifo1_hot_cacheable;
            logic [HOT_CACHE_IDX_WIDTH-1:0] read_fifo0_hot_idx;
            logic [HOT_CACHE_IDX_WIDTH-1:0] read_fifo1_hot_idx;
            logic [HOT_CACHE_TAG_WIDTH-1:0] read_fifo0_hot_tag;
            logic [HOT_CACHE_TAG_WIDTH-1:0] read_fifo1_hot_tag;
            logic read_fifo0_hot_way;
            logic read_fifo1_hot_way;
            logic read_fifo0_hot_stale;
            logic read_fifo1_hot_stale;
            logic [C_M_AXI_DATA_WIDTH-1:0] hot_data_rdata;

            logic hot_meta_valid_raw;
            logic hot_meta_clear_raw;
            logic hot_meta_store_raw;
            logic [C_M_AXI_ADDR_WIDTH-1:0] hot_meta_addr_raw;
            logic hot_meta_way_raw;
            logic hot_meta_live_store_valid_raw;
            logic hot_meta_queued_store_valid_raw;
            logic hot_meta_split_store_valid_raw;
            logic hot_meta_fill_valid_raw;
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] hot_meta_live_store_beat_raw;
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] hot_meta_queued_store_beat_raw;
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] hot_meta_split_store_beat_raw;
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] hot_meta_fill_beat_raw;
            logic hot_req_cacheable;
            assign hot_req_cacheable = effective_hit_dtcm;
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] hot_req_beat;
            assign hot_req_beat =
                effective_mem_addr_i[`DTCM_ADDR_WIDTH-1:BUS_BYTE_IDX_WIDTH];
            // 当前存储请求、输入 FIFO 队首请求和拆分请求分别生成热缓存表地址
            // 通用有效地址选择器继续用于 AXI 地址和拆分地址计算
            // 若在此复用宽数据选择器，input_fifo_empty 会经过宽数据逻辑后返回发射冲突控制
            // input_fifo_count 表示当前输入 FIFO 状态，排队地址和拆分地址已保存在寄存器中
            logic store_meta_live_owner;
            assign store_meta_live_owner = input_fifo_count == {INPUT_FIFO_CNT_WIDTH{1'b0}};
            logic live_store_hot_cacheable;
            assign live_store_hot_cacheable = live_hit_dtcm;
            logic queued_store_hot_cacheable;
            assign queued_store_hot_cacheable =
                input_fifo0_hot_cacheable;
            logic split_store_hot_cacheable;
            assign split_store_hot_cacheable = split_second_hit_dtcm;
            logic store_meta_cacheable;
            assign store_meta_cacheable =
                effective_from_split_second ? split_store_hot_cacheable :
                (store_meta_live_owner ? live_store_hot_cacheable :
                                         queued_store_hot_cacheable);
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] live_store_meta_beat;
            assign live_store_meta_beat =
                mem_addr_i[`DTCM_ADDR_WIDTH-1:BUS_BYTE_IDX_WIDTH];
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] queued_store_meta_beat;
            assign queued_store_meta_beat =
                input_fifo0_hot_beat;
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] split_store_meta_beat;
            assign split_store_meta_beat =
                split_second_mem_addr[
                    `DTCM_ADDR_WIDTH-1:BUS_BYTE_IDX_WIDTH];
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] store_meta_beat;
            assign store_meta_beat =
                effective_from_split_second ? split_store_meta_beat :
                (store_meta_live_owner ? live_store_meta_beat :
                                         queued_store_meta_beat);
            logic [HOT_CACHE_IDX_WIDTH-1:0] hot_req_idx;
            logic [HOT_CACHE_TAG_WIDTH-1:0] hot_req_tag;
            logic [HOT_CACHE_IDX_WIDTH-1:0] store_meta_idx;
            logic [HOT_CACHE_TAG_WIDTH-1:0] store_meta_tag;
            logic hot_req_way;
            assign hot_req_way = (HOT_CACHE_WAYS == 2) ? lsu_hot_cache_way_i : 1'b0;
            logic hot_req_alloc_way;
            logic store_meta_alloc_way;
            logic [HOT_CACHE_ENTRY_WIDTH-1:0] hot_req_entry;

            // 单项热缓存不需要索引位，多项热缓存从对齐地址提取组号和标签
            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_hot_single_entry_index
                assign hot_req_idx    = {HOT_CACHE_IDX_WIDTH{1'b0}};
                assign hot_req_tag    = hot_req_beat;
                assign store_meta_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                assign store_meta_tag = store_meta_beat;
            end else begin : gen_hot_multi_entry_index
                assign hot_req_idx = hot_req_beat[HOT_CACHE_INDEX_BITS-1:0];
                assign hot_req_tag =
                    hot_req_beat[HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
                assign store_meta_idx = store_meta_beat[HOT_CACHE_INDEX_BITS-1:0];
                assign store_meta_tag =
                    store_meta_beat[
                        HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
            end

            // 单路直接命中无需替换选择；双路配置再维护受害路状态
            if (HOT_CACHE_WAYS == 1) begin : gen_hot_direct_entry
                assign hot_req_entry = hot_req_idx;
            end else if (HOT_CACHE_INDEX_BITS == 0) begin : gen_hot_two_way_single_set_entry
                assign hot_req_entry = hot_req_way;
            end else begin : gen_hot_two_way_multi_set_entry
                assign hot_req_entry = {hot_req_way, hot_req_idx};
            end

            logic hot_cache_idle_ff;
            assign hot_cache_idle_ff =
                input_fifo_empty &&
                read_fifo_empty &&
                write_fifo_empty_for_hot_cache &&
                amo_idle_ff &&
                !split_pending_busy_for_hot_cache &&
                !split_load_valid_q;

            logic hot_cache_can_serve;
            assign hot_cache_can_serve = hot_cache_idle_ff && !atomic_req;

            // 发射模块提供已寄存的热读命中有效位，该有效位已包含读请求的立即完成条件
            // 本块不能从当前活动请求重新生成该信号
            // 否则热缓存完成、发射唤醒和下一次 AGU 请求会形成反馈控制路径，异常取消也可能脱离请求有效条件
            // LSU 本地队列、原子和拆分状态仍决定该命中有效位能否立即完成或须回退为普通读取
            logic hot_load_dispatch_hit;
            assign hot_load_dispatch_hit =
                hot_cache_idle_ff && lsu_hot_cache_hit_i && !int_assert_i && !atomic_req;
            logic curr_hot_cacheable;
            assign curr_hot_cacheable =
                read_fifo_rd_ptr ? read_fifo1_hot_cacheable : read_fifo0_hot_cacheable;
            logic [HOT_CACHE_IDX_WIDTH-1:0] curr_hot_idx;
            assign curr_hot_idx =
                read_fifo_rd_ptr ? read_fifo1_hot_idx : read_fifo0_hot_idx;
            logic [HOT_CACHE_TAG_WIDTH-1:0] curr_hot_tag;
            assign curr_hot_tag =
                read_fifo_rd_ptr ? read_fifo1_hot_tag : read_fifo0_hot_tag;
            logic curr_hot_way;
            assign curr_hot_way = read_fifo_rd_ptr ? read_fifo1_hot_way : read_fifo0_hot_way;
            logic curr_hot_stale;
            assign curr_hot_stale =
                read_fifo_rd_ptr ? read_fifo1_hot_stale : read_fifo0_hot_stale;
            logic hot_meta_store_matches_current_read;
            assign hot_meta_store_matches_current_read =
                hot_meta_store_raw &&
                (curr_hot_idx == store_meta_idx);
            // 每个有效存储都有非空的原始掩码，RV32 中只有字存储具备完整原始掩码，且只有未对齐访问的前半段需要按分配结果清除
            // 将该例外与输入请求一起捕获，不在出队时从读类型和存储尺寸选择器重建 split_req
            // 这样读拆分分类不会进入回送发射模块的存储地址事件
            logic hot_store_split_second;
            assign hot_store_split_second = effective_from_split_second && split_second_is_store;
            logic live_store_mask_full;
            assign live_store_mask_full = &mem_wmask_i;
            logic live_store_mask_any;
            assign live_store_mask_any = |mem_wmask_i;
            logic queued_store_mask_full;
            assign queued_store_mask_full =
                input_fifo0_hot_mask_full;
            logic queued_store_mask_any;
            assign queued_store_mask_any =
                input_fifo0_hot_mask_any;
            logic live_store_split_word_first;
            assign live_store_split_word_first =
                ENABLE_MISALIGNED_DATA && !ENABLE_RV64 &&
                live_store_mask_full && (|mem_addr_i[1:0]);
            logic queued_store_split_word_first;
            assign queued_store_split_word_first =
                input_fifo0_hot_split_word_first;
            logic store_split_word_first;
            assign store_split_word_first =
                store_meta_live_owner ? live_store_split_word_first :
                                        queued_store_split_word_first;
            logic nonsplit_store_mask_full;
            assign nonsplit_store_mask_full =
                store_meta_live_owner ? live_store_mask_full :
                                        queued_store_mask_full;
            logic nonsplit_store_mask_any;
            assign nonsplit_store_mask_any =
                store_meta_live_owner ? live_store_mask_any :
                                        queued_store_mask_any;
            logic hot_store_nonsplit_full;
            assign hot_store_nonsplit_full = !store_split_word_first && nonsplit_store_mask_full;
            logic hot_store_nonsplit_any;
            assign hot_store_nonsplit_any = nonsplit_store_mask_any;

            // A store that is waiting behind an older same-word read cannot
            // issue AW this cycle, but its index is already stable.  Export a
            // narrow cancellation notice so dispatch cannot retain a stale
            // same-index hot-read result while the real store event waits for
            // its handshake.  This is deliberately separate from the cache
            // mutation event: all data/tag changes still use write_addr_fire.
            logic hot_store_collision_preflight;
            assign hot_store_collision_preflight =
                write_req_valid && write_addr_allow && store_meta_cacheable &&
                !(atomic_req || atomic_busy) &&
                (effective_from_split_second ? hot_store_split_second :
                                              hot_store_nonsplit_any);

            // 预握手热缓存条件（不依赖 write_addr_fire），用于将 AWREADY 推至单级晚选 LUT3
            logic hot_atomic_active;
            assign hot_atomic_active = atomic_req || atomic_busy;
            logic hot_store_nonsplit_cacheable;
            assign hot_store_nonsplit_cacheable =
                !effective_from_split_second &&
                (store_meta_live_owner ? live_store_hot_cacheable :
                                         queued_store_hot_cacheable);
            logic hot_store_split_preflight;
            assign hot_store_split_preflight =
                hot_store_split_second && split_store_hot_cacheable && !hot_atomic_active;
            logic hot_store_alloc_preflight;
            assign hot_store_alloc_preflight =
                hot_store_nonsplit_cacheable && hot_store_nonsplit_full && !hot_atomic_active;
            logic hot_store_clear_preflight;
            assign hot_store_clear_preflight =
                hot_store_split_preflight ||
                (hot_store_nonsplit_cacheable &&
                 hot_store_nonsplit_any &&
                 !hot_store_nonsplit_full &&
                 !hot_atomic_active);
            logic hot_fill_candidate;
            assign hot_fill_candidate =
                queued_read_response && curr_hot_cacheable && !curr_hot_stale && !hot_atomic_active;
            logic hot_mem_wr_en_on_aw;
            assign hot_mem_wr_en_on_aw =
                hot_store_alloc_preflight || (hot_fill_candidate && !hot_store_clear_preflight);

            // 从已经寄存的地址和类别状态显式形成拆分第二路普通请求
            // 该请求覆盖活动、排队和拆分首段存储，其写回编号和掩码归约在窄选择前完成
            logic hot_store_split_second_req;
            assign hot_store_split_second_req =
                write_addr_fire && hot_store_split_preflight;
            logic hot_store_nonsplit_req;
            assign hot_store_nonsplit_req =
                write_addr_fire && hot_store_nonsplit_cacheable && !hot_atomic_active;
            logic hot_store_clear_req;
            assign hot_store_clear_req =
                write_addr_fire && hot_store_clear_preflight;
            logic hot_store_alloc_req;
            assign hot_store_alloc_req =
                write_addr_fire && hot_store_alloc_preflight;
            logic hot_store_meta_req;
            assign hot_store_meta_req =
                hot_store_split_second_req ||
                (hot_store_nonsplit_req && hot_store_nonsplit_any);
            // read_fifo*_hot_cacheable 只标记可填入热缓存的非拆分读取响应
            // 较晚完成的同组存储会使未完成读取的返回数据失效，该返回数据只能完成原读取，不能再次写入热缓存。
            logic hot_fill_req;
            assign hot_fill_req =
                queued_read_response && curr_hot_cacheable && !curr_hot_stale &&
                !hot_meta_store_matches_current_read;
            logic hot_wr_store;
            assign hot_wr_store = hot_store_alloc_req;
            logic hot_wr_fill;
            assign hot_wr_fill = hot_fill_candidate && !hot_store_clear_req && !hot_wr_store;
            logic hot_wr_en;
            assign hot_wr_en =
                write_addr_fire ? hot_mem_wr_en_on_aw : hot_fill_candidate;
            logic [HOT_CACHE_IDX_WIDTH-1:0] hot_wr_idx;
            assign hot_wr_idx =
                hot_wr_store ? store_meta_idx : curr_hot_idx;
            logic [HOT_CACHE_TAG_WIDTH-1:0] hot_wr_tag;
            assign hot_wr_tag =
                hot_wr_store ? store_meta_tag : curr_hot_tag;
            logic hot_wr_way;
            assign hot_wr_way = hot_wr_store ? store_meta_alloc_way : curr_hot_way;
            logic [HOT_CACHE_ENTRY_WIDTH-1:0] hot_wr_entry;
            logic [C_M_AXI_DATA_WIDTH-1:0] hot_wr_data;
            assign hot_wr_data =
                hot_wr_store ? effective_mem_wdata_bus : M_AXI_RDATA;
            logic hot_mem_wr_en;
            // write_addr_fire 仅作为末级 2:1 选择器进入分布式 RAM 写使能，消除经元数据事件链回环的 3 级 LUT
            assign hot_mem_wr_en =
                write_addr_fire ? hot_mem_wr_en_on_aw : hot_fill_candidate;
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] hot_wr_beat;

            // 单路热缓存没有替换状态，单独生成该实例；用常量保护每次写入会让 Vivado 先推断再删除整组寄存器
            // 只有双路配置需要生成替换状态
            // 双路热缓存只在真实填充时翻转替换位，读取不会更新有效位和标签状态
            if (HOT_CACHE_WAYS == 2) begin : gen_hot_victim_way
                logic [HOT_CACHE_SETS-1:0] hot_victim_way;

                assign hot_req_alloc_way    = hot_victim_way[hot_req_idx];
                assign store_meta_alloc_way = hot_victim_way[store_meta_idx];

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        hot_victim_way <= {HOT_CACHE_SETS{1'b0}};
                    end else if (hot_mem_wr_en) begin
                        hot_victim_way[hot_wr_idx] <= ~hot_wr_way;
                    end else if (hot_load_dispatch_hit) begin
                        hot_victim_way[hot_req_idx] <= ~hot_req_way;
                    end
                end
            end else begin : gen_hot_direct_victim_way
                assign hot_req_alloc_way    = 1'b0;
                assign store_meta_alloc_way = 1'b0;
            end

            if (HOT_CACHE_WAYS == 1) begin : gen_hot_wr_direct_entry
                assign hot_wr_entry = hot_wr_idx;
            end else if (HOT_CACHE_INDEX_BITS == 0) begin : gen_hot_wr_two_way_single_set_entry
                assign hot_wr_entry = hot_wr_way;
            end else begin : gen_hot_wr_two_way_multi_set_entry
                assign hot_wr_entry = {hot_wr_way, hot_wr_idx};
            end

            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_hot_wr_single_beat
                assign hot_wr_beat = hot_wr_tag;
            end else begin : gen_hot_wr_multi_beat
                assign hot_wr_beat = {hot_wr_tag, hot_wr_idx[HOT_CACHE_INDEX_BITS-1:0]};
            end

            assign lsu_hot_cache_hit = hot_load_dispatch_hit;
            assign lsu_hot_cache_rdata = hot_data_rdata;
            assign lsu_hot_cache_ready_o = hot_cache_can_serve;
            // 根据存储和填充类别生成热缓存更新事件。数据阵列和发射模块在
            // 同一个 AXI 握手周期接收相同的地址、路号和有效状态。
            assign hot_meta_valid_raw =
                hot_store_meta_req ||
                (hot_fill_req && !(atomic_req || atomic_busy));
            assign hot_meta_addr_raw =
                hot_store_meta_req ?
                {HOT_CACHE_DTCM_TAG, store_meta_beat,
                 {BUS_BYTE_IDX_WIDTH{1'b0}}} :
                {HOT_CACHE_DTCM_TAG, hot_wr_beat, {BUS_BYTE_IDX_WIDTH{1'b0}}};
            assign hot_meta_way_raw = hot_store_clear_req ? 1'b0 : hot_wr_way;
            assign hot_meta_clear_raw = atomic_req || atomic_busy || hot_store_clear_req;
            assign hot_meta_store_raw = hot_store_meta_req;
            // 当前周期的存储变化优先产生唯一的热缓存地址事件，并抑制同周期的填充数据写入。
            assign hot_meta_live_store_valid_raw =
                hot_store_nonsplit_req && store_meta_live_owner &&
                hot_store_nonsplit_any;
            assign hot_meta_live_store_beat_raw = live_store_meta_beat;
            assign hot_meta_queued_store_valid_raw =
                hot_store_nonsplit_req && !store_meta_live_owner &&
                hot_store_nonsplit_any;
            assign hot_meta_queued_store_beat_raw = queued_store_meta_beat;
            assign hot_meta_split_store_valid_raw = hot_store_split_second_req;
            assign hot_meta_split_store_beat_raw = split_store_meta_beat;
            assign hot_meta_fill_valid_raw =
                !hot_store_meta_req && hot_fill_req &&
                !(atomic_req || atomic_busy);
            // 热缓存填充地址计算不使用 hot_wr_beat，填充直接使用已经寄存的响应 FIFO 标签和索引。
            // 热缓存填充地址计算不使用 hot_wr_beat，数据 RAM 写地址仍由存储和填充优先级选择器决定
            // 填充直接使用已经寄存的响应 FIFO 标签和索引
            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_meta_fill_single_beat
                assign hot_meta_fill_beat_raw = curr_hot_tag;
            end else begin : gen_meta_fill_multi_beat
                assign hot_meta_fill_beat_raw = {
                    curr_hot_tag, curr_hot_idx[HOT_CACHE_INDEX_BITS-1:0]
                };
            end

            assign lsu_hot_cache_meta_valid_o              = hot_meta_valid_raw;
            assign lsu_hot_cache_meta_addr_o               = hot_meta_addr_raw;
            assign lsu_hot_cache_meta_way_o                = hot_meta_way_raw;
            assign lsu_hot_cache_meta_clear_o              = hot_meta_clear_raw;
            assign lsu_hot_cache_meta_live_store_valid_o   = hot_meta_live_store_valid_raw;
            assign lsu_hot_cache_meta_live_store_beat_o    = hot_meta_live_store_beat_raw;
            assign lsu_hot_cache_meta_queued_store_valid_o = hot_meta_queued_store_valid_raw;
            assign lsu_hot_cache_meta_queued_store_beat_o  = hot_meta_queued_store_beat_raw;
            assign lsu_hot_cache_meta_split_store_valid_o  = hot_meta_split_store_valid_raw;
            assign lsu_hot_cache_meta_split_store_beat_o   = hot_meta_split_store_beat_raw;
            assign lsu_hot_cache_meta_fill_valid_o         = hot_meta_fill_valid_raw;
            assign lsu_hot_cache_meta_fill_beat_o          = hot_meta_fill_beat_raw;
            assign lsu_hot_cache_meta_store_pending_valid_o =
                hot_store_collision_preflight;
            assign lsu_hot_cache_meta_store_pending_beat_o = store_meta_beat;
            assign lsu_hot_cache_meta_full_clear_o      = hot_atomic_active;
            assign lsu_hot_cache_meta_fill_preflight_o  = hot_fill_candidate;

            always_ff @(posedge clk) begin
                if (read_fifo_wr_en && !read_fifo_wr_ptr) begin
                    read_fifo0_hot_cacheable <= hot_req_cacheable &&
                                                !split_req &&
                                                !effective_from_split_second;
                    read_fifo0_hot_idx <= hot_req_idx;
                    read_fifo0_hot_tag <= hot_req_tag;
                    read_fifo0_hot_way <= hot_req_alloc_way;
                end
                if (read_fifo_wr_en && read_fifo_wr_ptr) begin
                    read_fifo1_hot_cacheable <= hot_req_cacheable &&
                                                !split_req &&
                                                !effective_from_split_second;
                    read_fifo1_hot_idx <= hot_req_idx;
                    read_fifo1_hot_tag <= hot_req_tag;
                    read_fifo1_hot_way <= hot_req_alloc_way;
                end
            end

            // 每个读取 FIFO 项记录其发出后是否发生过同组存储，原子操作会使全部未完成读取失效。
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    read_fifo0_hot_stale <= 1'b0;
                    read_fifo1_hot_stale <= 1'b0;
                end else begin
                    if (read_fifo_wr_en && !read_fifo_wr_ptr) begin
                        read_fifo0_hot_stale <= 1'b0;
                    end
                    if (read_fifo_wr_en && read_fifo_wr_ptr) begin
                        read_fifo1_hot_stale <= 1'b0;
                    end
                    if (hot_meta_store_raw) begin
                        if (read_fifo0_hot_cacheable &&
                            (read_fifo0_hot_idx == store_meta_idx)) begin
                            read_fifo0_hot_stale <= 1'b1;
                        end
                        if (read_fifo1_hot_cacheable &&
                            (read_fifo1_hot_idx == store_meta_idx)) begin
                            read_fifo1_hot_stale <= 1'b1;
                        end
                    end
                    if (hot_meta_clear_raw && !hot_meta_valid_raw) begin
                        read_fifo0_hot_stale <= 1'b1;
                        read_fifo1_hot_stale <= 1'b1;
                    end
                end
            end


            // 整字统一分布式 RAM（全字共享同一写使能 hot_mem_wr_en，合并后可减少 RAM64M 碎片）
            logic [C_M_AXI_DATA_WIDTH-1:0] hot_data_mem [0:HOT_CACHE_DEPTH-1];

            assign hot_data_rdata = hot_data_mem[hot_req_entry];

            always_ff @(posedge clk) begin
                if (hot_mem_wr_en) begin
                    hot_data_mem[hot_wr_entry] <= hot_wr_data;
                end
            end
        end else begin : gen_no_lsu_hot_cache
            assign lsu_early_dtcm_ready_o                  = 1'b0;
            assign lsu_hot_cache_hit                       = 1'b0;
            assign lsu_hot_cache_rdata                     = {C_M_AXI_DATA_WIDTH{1'b0}};
            assign lsu_hot_cache_ready_o                   = 1'b0;
            assign lsu_hot_cache_meta_valid_o              = 1'b0;
            assign lsu_hot_cache_meta_addr_o               = {C_M_AXI_ADDR_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_way_o                = 1'b0;
            assign lsu_hot_cache_meta_clear_o              = 1'b0;
            assign lsu_hot_cache_meta_live_store_valid_o   = 1'b0;
            assign lsu_hot_cache_meta_live_store_beat_o    = {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_queued_store_valid_o = 1'b0;
            assign lsu_hot_cache_meta_queued_store_beat_o  = {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_split_store_valid_o  = 1'b0;
            assign lsu_hot_cache_meta_split_store_beat_o   = {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_fill_valid_o         = 1'b0;
            assign lsu_hot_cache_meta_fill_beat_o          = {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_store_pending_valid_o = 1'b0;
            assign lsu_hot_cache_meta_store_pending_beat_o =
                {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            assign lsu_hot_cache_meta_full_clear_o      = 1'b0;
            assign lsu_hot_cache_meta_fill_preflight_o  = 1'b0;
        end
    endgenerate

    // 普通 AXI 数据和热缓存数据各自在本地完成格式化
    // 选择结果前，两条数据路径不经过对方的数据选择器
    // RV32 浅层读数据格式化器：符号位直接从原始 4 字节 MSB 并行选出，与字节对齐移位并行执行以压缩 LUT 深度
    function automatic [`REG_DATA_WIDTH-1:0] format_rv32_shallow_load(
        input logic [31:0] data_i, input logic [1:0] index_i, input logic [2:0] load_type_i);
        logic [31:0] aligned_word;
        logic        is_lb;
        logic        is_lh;
        logic        is_byte;
        logic        is_word;
        logic        sign_en;
        logic [1:0]  sign_byte_sel;
        logic        raw_sign_bit;
        logic        sign_bit;
        logic [31:0] formatted32;
        begin
            unique case (index_i)
                2'd0:    aligned_word = data_i;
                2'd1:    aligned_word = {8'b0,  data_i[31:8]};
                2'd2:    aligned_word = {16'b0, data_i[31:16]};
                default: aligned_word = {24'b0, data_i[31:24]};
            endcase
            is_lb         = (load_type_i == LOAD_TYPE_LB);
            is_lh         = (load_type_i == LOAD_TYPE_LH);
            is_byte       = is_lb || (load_type_i == LOAD_TYPE_LBU);
            is_word       = (load_type_i == LOAD_TYPE_LW);
            sign_en       = is_lb || (is_lh && (index_i != 2'd3));
            sign_byte_sel = is_lb ? index_i : (index_i + 2'd1);
            unique case (sign_byte_sel)
                2'd0:    raw_sign_bit = data_i[7];
                2'd1:    raw_sign_bit = data_i[15];
                2'd2:    raw_sign_bit = data_i[23];
                default: raw_sign_bit = data_i[31];
            endcase
            sign_bit = sign_en && raw_sign_bit;
            formatted32 = {
                is_word ? aligned_word[31:16] : {16{sign_bit}},
                is_byte ? {8{sign_bit}}       : aligned_word[15:8],
                aligned_word[7:0]
            };
            format_rv32_shallow_load = `REG_DATA_WIDTH'($signed(formatted32));
        end
    endfunction

    function automatic [63:0] format_rv64_shallow_load(
        input logic [63:0] data_i, input logic [2:0] index_i, input logic [2:0] load_type_i);
        logic [63:0] lane_data;
        begin
            // 小型 case 选择的常量移位可推断与显式切片相同的浅层选择结构，无需可变移位器
            unique case (index_i)
                3'd0: lane_data = data_i;
                3'd1: lane_data = data_i >> 6'd8;
                3'd2: lane_data = data_i >> 6'd16;
                3'd3: lane_data = data_i >> 6'd24;
                3'd4: lane_data = data_i >> 6'd32;
                3'd5: lane_data = data_i >> 6'd40;
                3'd6: lane_data = data_i >> 6'd48;
                default: lane_data = data_i >> 6'd56;
            endcase
            unique case (load_type_i)
                LOAD_TYPE_LB: format_rv64_shallow_load = {{56{lane_data[7]}}, lane_data[7:0]};
                LOAD_TYPE_LH: format_rv64_shallow_load = {{48{lane_data[15]}}, lane_data[15:0]};
                LOAD_TYPE_LW: format_rv64_shallow_load = {{32{lane_data[31]}}, lane_data[31:0]};
                LOAD_TYPE_LBU: format_rv64_shallow_load = {56'b0, lane_data[7:0]};
                LOAD_TYPE_LHU: format_rv64_shallow_load = {48'b0, lane_data[15:0]};
                LOAD_TYPE_LWU: format_rv64_shallow_load = {32'b0, lane_data[31:0]};
                LOAD_TYPE_LD: format_rv64_shallow_load = lane_data;
                default: format_rv64_shallow_load = 64'b0;
            endcase
        end
    endfunction

    logic [`REG_DATA_WIDTH-1:0] normal_load_data;
    logic [`REG_DATA_WIDTH-1:0] hot_load_data;
    generate
        if (ENABLE_RV64) begin : gen_rv64_shallow_load_data
            assign normal_load_data = format_rv64_shallow_load(
                M_AXI_RDATA[63:0], curr_mem_addr_index, curr_load_type
            );
            assign hot_load_data = format_rv64_shallow_load(
                lsu_hot_cache_rdata[63:0], mem_addr_index, effective_load_type_i
            );
        end else begin : gen_rv32_shallow_load_data
            assign normal_load_data = format_rv32_shallow_load(
                M_AXI_RDATA[31:0], curr_mem_addr_index[1:0], curr_load_type
            );
            assign hot_load_data = format_rv32_shallow_load(
                lsu_hot_cache_rdata[31:0], mem_addr_index[1:0], effective_load_type_i
            );
        end
    endgenerate

    logic normal_nonsplit_load_response;
    assign normal_nonsplit_load_response =
        normal_read_response && !curr_split_first && !curr_split_second;
    logic reg_write_valid_set;
    assign reg_write_valid_set =
        normal_nonsplit_load_response || split_load_valid_q ||
        lsu_hot_cache_hit;
    logic reg_write_valid_nxt;
    assign reg_write_valid_nxt = reg_write_valid_set;
    // 热缓存命中源在本地决定是否产生零延迟结果
    // 下游寄存器的目的寄存器和 commit_id 路径因此独立于 AXI 返回结果
    assign reg_hot_we_o       = lsu_hot_cache_hit;
    assign reg_hot_waddr_o    = effective_rd_addr_i;
    assign hot_commit_id_o    = effective_commit_id_i;
    assign hot_ticket_valid_o = lsu_hot_cache_hit && effective_ticket_valid_i;

    logic [`REG_ADDR_WIDTH-1:0] pending_wb_rd_addr;
    assign pending_wb_rd_addr =
        split_load_valid_q ? split_load_rd_addr_q : curr_rd_addr;
    logic [`COMMIT_ID_WIDTH-1:0] pending_wb_commit_id;
    assign pending_wb_commit_id =
        split_load_valid_q ? split_load_commit_id_q : curr_commit_id;
    logic pending_wb_ticket_valid;
    assign pending_wb_ticket_valid =
        split_load_valid_q ? split_load_ticket_valid_q : curr_ticket_valid;
    logic [`REG_ADDR_WIDTH-1:0] wb_rd_addr;
    assign wb_rd_addr =
        lsu_hot_cache_hit ? effective_rd_addr_i : pending_wb_rd_addr;
    logic [`COMMIT_ID_WIDTH-1:0] wb_commit_id;
    assign wb_commit_id =
        lsu_hot_cache_hit ? effective_commit_id_i : pending_wb_commit_id;

    // 将热缓存与拆分加载结果前置并行选择，使晚到的 AXI 读数据仅经过单级 2:1 多路选择器
    logic                       alt_non_amo_wdata_sel;
    logic [`REG_DATA_WIDTH-1:0] alt_non_amo_wdata;
    logic [`REG_DATA_WIDTH-1:0] current_reg_wdata;
    assign alt_non_amo_wdata_sel = lsu_hot_cache_hit || split_load_valid_q;
    assign alt_non_amo_wdata     = lsu_hot_cache_hit ? hot_load_data : split_load_result;
    assign current_reg_wdata     = alt_non_amo_wdata_sel ? alt_non_amo_wdata : normal_load_data;

    // 从FIFO获取或直接使用的写数据 - 使用effective信号
    logic [`REG_DATA_WIDTH-1:0] write_fifo_data_rd;
    assign write_fifo_data_rd =
        write_fifo_rd_ptr ? write_fifo1_data : write_fifo0_data;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] write_fifo_strb_rd;
    assign write_fifo_strb_rd =
        write_fifo_rd_ptr ? write_fifo1_strb : write_fifo0_strb;
    logic [`REG_DATA_WIDTH-1:0] mem_wdata_out;
    assign mem_wdata_out =
        !write_fifo_empty ? write_fifo_data_rd : effective_mem_wdata_bus;
    logic [C_M_AXI_DATA_WIDTH/8-1:0] mem_wmask_out;
    assign mem_wmask_out =
        !write_fifo_empty ? write_fifo_strb_rd : effective_mem_wmask_bus;

    // 将 M_AXI_ARREADY 与 M_AXI_AWREADY 共同因子化到 input_fifo0_ce 末级单 LUT5，压缩关键路径
    logic input_fifo0_pop_needed;
    logic input_fifo0_ce_base;
    logic input_fifo0_ce_ar_qual;
    logic input_fifo0_ce_aw_qual;
    logic input_fifo0_ce;

    assign input_fifo0_pop_needed = !effective_from_split_second &&
                                    (input_fifo_full || input_fifo_wr_en);
    assign input_fifo0_ce_base =
        (input_fifo_wr_en && input_fifo_empty) ||
        (input_fifo0_pop_needed && read_req_valid && lsu_hot_cache_hit);
    assign input_fifo0_ce_ar_qual = input_fifo0_pop_needed && normal_arvalid;
    assign input_fifo0_ce_aw_qual = input_fifo0_pop_needed && normal_awvalid;
    assign input_fifo0_ce = input_fifo0_ce_base ||
                            (input_fifo0_ce_ar_qual && M_AXI_ARREADY) ||
                            (input_fifo0_ce_aw_qual && M_AXI_AWREADY);

    // 输入 FIFO 采用 2 项移位头寄存器结构：slot0 始终保存队头，满队弹出时由 slot1 前移
    // 当 input_fifo0_ce 有效时，input_fifo_full 唯一决定数据来源（满队必移位、非满必载新请求）
    always_ff @(posedge clk) begin
        if (input_fifo0_ce) begin
            if (input_fifo_full) begin
                input_fifo0_load_type            <= input_fifo1_load_type;
                input_fifo0_store_size           <= input_fifo1_store_size;
                input_fifo0_is_store             <= input_fifo1_is_store;
                input_fifo0_rd_addr              <= input_fifo1_rd_addr;
                input_fifo0_mem_addr             <= input_fifo1_mem_addr;
                input_fifo0_hot_cacheable        <= input_fifo1_hot_cacheable;
                input_fifo0_hot_beat             <= input_fifo1_hot_beat;
                input_fifo0_hot_mask_full        <= input_fifo1_hot_mask_full;
                input_fifo0_hot_mask_any         <= input_fifo1_hot_mask_any;
                input_fifo0_hot_split_word_first <= input_fifo1_hot_split_word_first;
                input_fifo0_mem_wdata            <= input_fifo1_mem_wdata;
                input_fifo0_mem_wmask            <= input_fifo1_mem_wmask;
                input_fifo0_commit_id            <= input_fifo1_commit_id;
                input_fifo0_ticket_valid         <= input_fifo1_ticket_valid;
            end else begin
                input_fifo0_load_type            <= mem_load_type_i;
                input_fifo0_store_size           <= mem_store_size_i;
                input_fifo0_is_store             <= mem_op_store_i;
                input_fifo0_rd_addr              <= COMPACT_STAGE3_WADDR ? `ZeroReg : rd_addr_i;
                input_fifo0_mem_addr             <= mem_addr_i;
                input_fifo0_hot_cacheable        <= live_hit_dtcm;
                input_fifo0_hot_beat             <= mem_addr_i[`DTCM_ADDR_WIDTH-1:BUS_BYTE_IDX_WIDTH];
                input_fifo0_hot_mask_full        <= &mem_wmask_i;
                input_fifo0_hot_mask_any         <= |mem_wmask_i;
                input_fifo0_hot_split_word_first <=
                    ENABLE_MISALIGNED_DATA && !ENABLE_RV64 &&
                    (&mem_wmask_i) && (|mem_addr_i[1:0]);
                input_fifo0_mem_wdata            <= mem_wdata_i;
                input_fifo0_mem_wmask            <= mem_wmask_i;
                input_fifo0_commit_id            <= commit_id_i;
                input_fifo0_ticket_valid         <= stage3_ticket_valid_i;
            end
        end

        if (input_fifo_wr_en && !input_fifo_empty) begin
            input_fifo1_load_type            <= mem_load_type_i;
            input_fifo1_store_size           <= mem_store_size_i;
            input_fifo1_is_store             <= mem_op_store_i;
            input_fifo1_rd_addr              <= COMPACT_STAGE3_WADDR ? `ZeroReg : rd_addr_i;
            input_fifo1_mem_addr             <= mem_addr_i;
            input_fifo1_hot_cacheable        <= live_hit_dtcm;
            input_fifo1_hot_beat             <= mem_addr_i[`DTCM_ADDR_WIDTH-1:BUS_BYTE_IDX_WIDTH];
            input_fifo1_hot_mask_full        <= &mem_wmask_i;
            input_fifo1_hot_mask_any         <= |mem_wmask_i;
            input_fifo1_hot_split_word_first <=
                ENABLE_MISALIGNED_DATA && !ENABLE_RV64 &&
                (&mem_wmask_i) && (|mem_addr_i[1:0]);
            input_fifo1_mem_wdata            <= mem_wdata_i;
            input_fifo1_mem_wmask            <= mem_wmask_i;
            input_fifo1_commit_id            <= commit_id_i;
            input_fifo1_ticket_valid         <= stage3_ticket_valid_i;
        end
    end

    // 输入请求 FIFO 状态机仅维护计数与空/满标志，无需读写指针
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            input_fifo_count <= {INPUT_FIFO_CNT_WIDTH{1'b0}};
            input_fifo_empty <= 1'b1;
            input_fifo_full  <= 1'b0;
        end else begin
            case (input_fifo_op)
                2'b10: begin  // 只推入
                    if (input_fifo_wr_allow) begin
                        input_fifo_count <= input_fifo_count + 1'b1;
                        input_fifo_empty <= 1'b0;
                        input_fifo_full  <= (input_fifo_count == INPUT_FIFO_COUNT_PRE_FULL);
                    end
                end
                2'b01: begin  // 只弹出
                    if (input_fifo_rd_allow) begin
                        input_fifo_count <= input_fifo_count - 1'b1;
                        input_fifo_empty <= (input_fifo_count == INPUT_FIFO_COUNT_ONE);
                        input_fifo_full  <= 1'b0;
                    end
                end
                default: begin
                    // 保持当前状态（含同时推入弹出时计数不变）
                end
            endcase
        end
    end

    // 读响应 FIFO 随 AR 接收写入读类型、目的寄存器、地址低位和提交编号，用于以后把 R 数据恢复为正确的数据类型
    // 每个 FIFO 项的这四个字段与对应的 R 数据严格配对
    always_ff @(posedge clk) begin
        if (read_fifo_wr_en) begin
            if (read_fifo_wr_ptr) begin
                read_fifo1_load_type      <= effective_load_type_i;
                read_fifo1_rd_addr        <= effective_rd_addr_i;
                read_fifo1_mem_addr_index <= mem_addr_index;
                read_fifo1_word_addr      <= effective_word_addr;
                read_fifo1_commit_id      <= effective_commit_id_i;
                read_fifo1_ticket_valid   <= effective_ticket_valid_i;
            end else begin
                read_fifo0_load_type      <= effective_load_type_i;
                read_fifo0_rd_addr        <= effective_rd_addr_i;
                read_fifo0_mem_addr_index <= mem_addr_index;
                read_fifo0_word_addr      <= effective_word_addr;
                read_fifo0_commit_id      <= effective_commit_id_i;
                read_fifo0_ticket_valid   <= effective_ticket_valid_i;
            end
        end
    end

    // B responses share one AXI ID and therefore retire stored AW addresses
    // in order.  Maintain the address table alongside the response count.
    // 写响应跟踪表：仅控制指针与有效位做异步复位，地址数据位免复位以减少异步复位布线与 LUT 开销
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_resp_wr_ptr     <= {WRITE_RESP_PTR_WIDTH{1'b0}};
            write_resp_rd_ptr     <= {WRITE_RESP_PTR_WIDTH{1'b0}};
            write_resp_addr_valid <= {WRITE_RESP_DEPTH{1'b0}};
        end else begin
            if (write_addr_fire) begin
                write_resp_addr_valid[write_resp_wr_ptr] <= 1'b1;
                write_resp_wr_ptr <= write_resp_wr_ptr + 1'b1;
            end
            if (write_resp_fire && (write_resp_pending || write_addr_fire)) begin
                write_resp_addr_valid[write_resp_rd_ptr] <= 1'b0;
                write_resp_rd_ptr <= write_resp_rd_ptr + 1'b1;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (write_addr_fire) begin
            write_resp_word_addr[write_resp_wr_ptr] <= effective_word_addr;
        end
    end

    generate
        if (ENABLE_MISALIGNED_DATA) begin : gen_misaligned_read_fifo_split_meta
            logic       read_fifo0_split_first;
            logic       read_fifo1_split_first;
            logic       read_fifo0_split_second;
            logic       read_fifo1_split_second;
            logic [1:0] read_fifo0_split_index;
            logic [1:0] read_fifo1_split_index;

            always_ff @(posedge clk) begin
                if (read_fifo_wr_en) begin
                    if (read_fifo_wr_ptr) begin
                        read_fifo1_split_first  <= read_issue_split_first;
                        read_fifo1_split_second <= read_issue_split_second;
                        read_fifo1_split_index  <= read_issue_split_index;
                    end else begin
                        read_fifo0_split_first  <= read_issue_split_first;
                        read_fifo0_split_second <= read_issue_split_second;
                        read_fifo0_split_index  <= read_issue_split_index;
                    end
                end
            end

            assign curr_split_first =
                read_fifo_rd_ptr ? read_fifo1_split_first : read_fifo0_split_first;
            assign curr_split_second =
                read_fifo_rd_ptr ? read_fifo1_split_second : read_fifo0_split_second;
            assign curr_split_index =
                read_fifo_rd_ptr ? read_fifo1_split_index : read_fifo0_split_index;
        end else begin : gen_no_misaligned_read_fifo_split_meta
            assign curr_split_first  = 1'b0;
            assign curr_split_second = 1'b0;
            assign curr_split_index  = 2'b00;
        end
    endgenerate

    // 读响应 FIFO 保存读类型及其对应的返回状态
    // 读响应 FIFO 的计数器与读指针跟随 R 通道握手，防止响应顺序丢失
    // 读队列状态仅由 AR 入队和 R 出队改变，保证相同地址上的返回次序可追踪
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            read_fifo_wr_ptr <= {FIFO_PTR_WIDTH{1'b0}};
            read_fifo_rd_ptr <= {FIFO_PTR_WIDTH{1'b0}};
            read_fifo_count  <= {FIFO_CNT_WIDTH{1'b0}};
        end else begin
            case (read_fifo_op)
                2'b10: begin  // 只推入
                    if (read_fifo_wr_allow) begin
                        read_fifo_wr_ptr <= read_fifo_wr_ptr + 1'b1;
                        read_fifo_count  <= read_fifo_count + 1'b1;
                    end
                end
                2'b01: begin  // 只弹出
                    if (read_fifo_rd_allow) begin
                        read_fifo_rd_ptr <= read_fifo_rd_ptr + 1'b1;
                        read_fifo_count  <= read_fifo_count - 1'b1;
                    end
                end
                2'b11: begin  // 同时推入弹出
                    read_fifo_wr_ptr <= read_fifo_wr_ptr + 1'b1;
                    read_fifo_rd_ptr <= read_fifo_rd_ptr + 1'b1;
                    // 计数器不变
                end
                default: begin
                    // 保持当前状态
                end
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (write_fifo_data_wr_en) begin
            if (write_fifo_wr_ptr) begin
                write_fifo1_data <= effective_mem_wdata_bus;
                write_fifo1_strb <= effective_mem_wmask_bus;
            end else begin
                write_fifo0_data <= effective_mem_wdata_bus;
                write_fifo0_strb <= effective_mem_wmask_bus;
            end
        end
    end

    // 写数据通道 FIFO
    // 写数据 FIFO 控制状态跟随 AW/W 配对进度，避免写数据早于对应地址被消费
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_fifo_wr_ptr <= {FIFO_PTR_WIDTH{1'b0}};
            write_fifo_rd_ptr <= {FIFO_PTR_WIDTH{1'b0}};
            write_fifo_count  <= {FIFO_CNT_WIDTH{1'b0}};
        end else begin
            case (write_fifo_op)
                2'b10: begin  // 只推入
                    if (write_fifo_wr_allow) begin
                        write_fifo_wr_ptr <= write_fifo_wr_ptr + 1'b1;
                        write_fifo_count  <= write_fifo_count + 1'b1;
                    end
                end
                2'b01: begin  // 只弹出
                    if (write_fifo_rd_allow) begin
                        write_fifo_rd_ptr <= write_fifo_rd_ptr + 1'b1;
                        write_fifo_count  <= write_fifo_count - 1'b1;
                    end
                end
                2'b11: begin  // 同时推入弹出
                    write_fifo_wr_ptr <= write_fifo_wr_ptr + 1'b1;
                    write_fifo_rd_ptr <= write_fifo_rd_ptr + 1'b1;
                    // 计数器不变
                end
                default: begin
                    // 保持当前状态
                end
            endcase
        end
    end

    // 写响应计数器记录尚未收到 B 响应的事务，存储提交前必须等待该计数清空
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_resp_count <= {WRITE_RESP_CNT_WIDTH{1'b0}};
        end else begin
            unique case ({
                write_addr_fire, write_resp_fire
            })
                2'b10: begin
                    if (!write_resp_full) begin
                        write_resp_count <= write_resp_count + {{(WRITE_RESP_CNT_WIDTH-1){1'b0}}, 1'b1};
                    end
                end
                2'b01: begin
                    if (write_resp_pending) begin
                        write_resp_count <= write_resp_count - {{(WRITE_RESP_CNT_WIDTH-1){1'b0}}, 1'b1};
                    end
                end
                default: begin
                    write_resp_count <= write_resp_count;
                end
            endcase
        end
    end

    // 原子访存使用独立状态机串行执行读改写序列，不与普通 AXI 请求共享活动状态
    generate
        if (ENABLE_A) begin : gen_atomic_path
            localparam logic [2:0] AMO_IDLE = 3'd0;
            localparam logic [2:0] AMO_AR = 3'd1;
            localparam logic [2:0] AMO_R = 3'd2;
            localparam logic [2:0] AMO_AW = 3'd3;
            localparam logic [2:0] AMO_B = 3'd4;
            localparam logic [2:0] AMO_DONE = 3'd5;

            logic [2:0] amo_state;
            logic       amo_idle_q;
            logic       amo_bus_active_q;
            logic [`AMO_OP_WIDTH-1:0] amo_op;
            logic amo_reg_we;
            logic amo_aw_done;
            logic amo_w_done;
            logic [C_M_AXI_ADDR_WIDTH-1:0] amo_addr;
            logic [`REG_DATA_WIDTH-1:0] amo_rs2_data;
            logic [`REG_DATA_WIDTH-1:0] amo_store_data;
            logic [`REG_DATA_WIDTH-1:0] amo_result_data;
            logic [C_M_AXI_DATA_WIDTH/8-1:0] amo_wmask;
            logic [`REG_ADDR_WIDTH-1:0] amo_rd_addr;
            logic [`COMMIT_ID_WIDTH-1:0] amo_commit_id;
            logic amo_ticket_valid;
            logic reservation_valid;
            logic [C_M_AXI_ADDR_WIDTH-1:0] reservation_addr;

            logic normal_path_idle;
            assign normal_path_idle =
	            input_fifo_empty && read_fifo_empty && write_fifo_empty &&
	            !write_resp_pending && !split_pending_busy &&
                !split_load_valid_q;
            logic amo_idle_accept;
            assign amo_idle_accept =
                atomic_req && !int_assert_i && normal_path_idle && amo_idle_q;
            logic amo_sc_success;
            assign amo_sc_success = reservation_valid && (reservation_addr == mem_addr_i);
            logic amo_req_sc;
            assign amo_req_sc = mem_amo_op_i == `AMO_OP_SC;
            logic amo_has_read_phase;
            assign amo_has_read_phase = mem_amo_op_i == `AMO_OP_LR || !amo_req_sc;
            logic amo_read_fire;
            assign amo_read_fire = (amo_state == AMO_AR) && M_AXI_ARREADY;
            logic amo_resp_fire;
            assign amo_resp_fire = (amo_state == AMO_R) && M_AXI_RVALID;
            logic amo_aw_fire;
            assign amo_aw_fire = (amo_state == AMO_AW) && !amo_aw_done && M_AXI_AWREADY;
            logic amo_w_fire;
            assign amo_w_fire = (amo_state == AMO_AW) && !amo_w_done && M_AXI_WREADY;
            logic amo_b_fire;
            assign amo_b_fire = (amo_state == AMO_B) && M_AXI_BVALID;
            logic amo_bus_active;
            assign amo_bus_active = amo_bus_active_q;
            // AMOs own the native AXI exclusive-access indication throughout
            // their read-modify-write sequence.  This reaches the RAM and any
            // future coherency/exclusive monitor without a Lite shim.
            assign atomic_lock_active = amo_bus_active;
            logic amo_d;
            logic amo_lr;
            assign amo_lr = amo_op == `AMO_OP_LR;
            // 三级流水线在原子访存开始后才给出有效的提交编号，因此完成阶段必须优先使用该编号。
            logic amo_stage3_ticket_available;
            assign amo_stage3_ticket_available =
                COMPACT_STAGE3_WADDR && !amo_idle_q &&
                stage3_ticket_valid_i;
            logic [`COMMIT_ID_WIDTH-1:0] amo_completion_commit_id;
            assign amo_completion_commit_id =
                (!amo_ticket_valid && amo_stage3_ticket_available) ?
                commit_id_i : amo_commit_id;
            logic amo_completion_ticket_valid;
            assign amo_completion_ticket_valid = amo_ticket_valid || amo_stage3_ticket_available;

            assign amo_idle_ff = amo_idle_q;
            assign amo_idle_next = (amo_idle_q && !amo_idle_accept) || (amo_state == AMO_DONE);
            assign atomic_busy = !amo_idle_q || atomic_req;
            assign atomic_stall =
                (atomic_req && !int_assert_i && amo_idle_q) ||
                amo_bus_active_q;

            // 双字原子操作仅在 RV64 保存高半部分，RV32 不生成这些寄存器
            if (ENABLE_RV64) begin : gen_amo_d_hold
                logic amo_d_q;
                assign amo_d = amo_d_q;

                // 原子操作启动时锁存操作数和地址，后续各总线阶段都使用这些寄存器
                always_ff @(posedge clk) begin
                    if (amo_idle_accept) begin
                        amo_d_q <= mem_op_amo_d_i;
                    end
                end
            end else begin : gen_no_amo_d_hold
                assign amo_d = 1'b0;
            end

            logic [31:0] amo_old_w;
            if (ENABLE_RV64) begin : gen_rv64_amo_word_select
                assign amo_old_w = amo_addr[2] ? M_AXI_RDATA[63:32] : M_AXI_RDATA[31:0];
            end else begin : gen_rv32_amo_word_select
                assign amo_old_w = M_AXI_RDATA[31:0];
            end

            logic [31:0] amo_rs2_w;
            assign amo_rs2_w = amo_rs2_data[31:0];

            function automatic [31:0] amo_calc32;
                input [`AMO_OP_WIDTH-1:0] op_i;
                input [31:0] old_i;
                input [31:0] rs2_i;
                logic old_lt_u;
                logic old_lt_s;
                begin
                    old_lt_u = old_i < rs2_i;
                    old_lt_s = (old_i[31] ^ rs2_i[31]) ? old_i[31] : old_lt_u;
                    unique case (op_i)
                        `AMO_OP_SWAP: amo_calc32 = rs2_i;
                        `AMO_OP_ADD:  amo_calc32 = old_i + rs2_i;
                        `AMO_OP_XOR:  amo_calc32 = old_i ^ rs2_i;
                        `AMO_OP_AND:  amo_calc32 = old_i & rs2_i;
                        `AMO_OP_OR:   amo_calc32 = old_i | rs2_i;
                        `AMO_OP_MIN:  amo_calc32 = old_lt_s ? old_i : rs2_i;
                        `AMO_OP_MAX:  amo_calc32 = old_lt_s ? rs2_i : old_i;
                        `AMO_OP_MINU: amo_calc32 = old_lt_u ? old_i : rs2_i;
                        `AMO_OP_MAXU: amo_calc32 = old_lt_u ? rs2_i : old_i;
                        default:      amo_calc32 = rs2_i;
                    endcase
                end
            endfunction

            function automatic [`REG_DATA_WIDTH-1:0] amo_calc_xlen;
                input [`AMO_OP_WIDTH-1:0] op_i;
                input [`REG_DATA_WIDTH-1:0] old_i;
                input [`REG_DATA_WIDTH-1:0] rs2_i;
                logic old_lt_u;
                logic old_lt_s;
                begin
                    old_lt_u = old_i < rs2_i;
                    old_lt_s = (old_i[`REG_DATA_WIDTH-1] ^ rs2_i[`REG_DATA_WIDTH-1]) ?
                               old_i[`REG_DATA_WIDTH-1] : old_lt_u;
                    unique case (op_i)
                        `AMO_OP_SWAP: amo_calc_xlen = rs2_i;
                        `AMO_OP_ADD:  amo_calc_xlen = old_i + rs2_i;
                        `AMO_OP_XOR:  amo_calc_xlen = old_i ^ rs2_i;
                        `AMO_OP_AND:  amo_calc_xlen = old_i & rs2_i;
                        `AMO_OP_OR:   amo_calc_xlen = old_i | rs2_i;
                        `AMO_OP_MIN:  amo_calc_xlen = old_lt_s ? old_i : rs2_i;
                        `AMO_OP_MAX:  amo_calc_xlen = old_lt_s ? rs2_i : old_i;
                        `AMO_OP_MINU: amo_calc_xlen = old_lt_u ? old_i : rs2_i;
                        `AMO_OP_MAXU: amo_calc_xlen = old_lt_u ? rs2_i : old_i;
                        default:      amo_calc_xlen = rs2_i;
                    endcase
                end
            endfunction

            logic [               31:0] amo_new_w;
            assign amo_new_w = amo_calc32(amo_op, amo_old_w, amo_rs2_w);

            logic [`REG_DATA_WIDTH-1:0] amo_old_word_result;
            logic [`REG_DATA_WIDTH-1:0] amo_old_value;
            logic [`REG_DATA_WIDTH-1:0] amo_new_xlen;
            logic [`REG_DATA_WIDTH-1:0] amo_new_store_value;
            if (ENABLE_RV64) begin : gen_rv64_amo_values
                logic [63:0] amo_old_d;
                assign amo_old_d = M_AXI_RDATA[63:0];
                assign amo_old_word_result = {{32{amo_old_w[31]}}, amo_old_w};
                assign amo_old_value       = amo_d ? amo_old_d : amo_old_word_result;
                assign amo_new_xlen        = amo_calc_xlen(amo_op, amo_old_d, amo_rs2_data);
                assign amo_new_store_value = amo_d ? amo_new_xlen : {2{amo_new_w}};
            end else begin : gen_rv32_amo_values
                assign amo_old_word_result = amo_old_w;
                assign amo_old_value       = amo_old_word_result;
                assign amo_new_xlen        = amo_new_w;
                assign amo_new_store_value = amo_new_w;
            end

            // LR 成功响应建立保留标志，后续 SC 依据该标志判断是否允许写入
            always_ff @(posedge clk) begin
                if (amo_idle_accept) begin
                    amo_op           <= mem_amo_op_i;
                    amo_reg_we       <= (rd_addr_i != `ZeroReg);
                    amo_addr         <= mem_addr_i;
                    amo_rs2_data     <= mem_wdata_i;
                    amo_store_data   <= mem_wdata_i;
                    amo_wmask        <= mem_wmask_i;
                    amo_rd_addr      <= COMPACT_STAGE3_WADDR ? `ZeroReg : rd_addr_i;
                    amo_commit_id    <= commit_id_i;
                    amo_ticket_valid <= stage3_ticket_valid_i;
                    if (amo_req_sc) begin
                        amo_result_data <= {{(`REG_DATA_WIDTH - 1) {1'b0}}, !amo_sc_success};
                    end
                end else begin
                    if (!amo_ticket_valid && amo_stage3_ticket_available) begin
                        // 保存三级流水线延后给出的提交编号，供原子访存完成和写回检查使用。
                        amo_commit_id    <= commit_id_i;
                        amo_ticket_valid <= 1'b1;
                    end
                    if (amo_resp_fire) begin
                        amo_result_data <= amo_old_value;
                        if (!amo_lr) begin
                            amo_store_data <= amo_new_store_value;
                        end
                    end
                end
            end

            always_ff @(posedge clk) begin
                if (amo_resp_fire && amo_lr) begin
                    reservation_addr <= amo_addr;
                end
            end

            // 原子状态机依次推进空闲、读、写地址、写数据和写响应阶段
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    amo_state         <= AMO_IDLE;
                    amo_idle_q        <= 1'b1;
                    amo_bus_active_q  <= 1'b0;
                    amo_aw_done       <= 1'b0;
                    amo_w_done        <= 1'b0;
                    reservation_valid <= 1'b0;
                end else if (int_assert_i && amo_idle_q) begin
                    reservation_valid <= 1'b0;
                end else begin
                    unique case (amo_state)
                        AMO_IDLE: begin
                            amo_aw_done <= 1'b0;
                            amo_w_done  <= 1'b0;
                            if (amo_idle_accept) begin
                                amo_idle_q <= 1'b0;
                                if (amo_req_sc) begin
                                    reservation_valid <= 1'b0;
                                    amo_state         <= amo_sc_success ? AMO_AW : AMO_DONE;
                                    amo_bus_active_q  <= amo_sc_success;
                                end else begin
                                    amo_state        <= amo_has_read_phase ? AMO_AR : AMO_DONE;
                                    amo_bus_active_q <= amo_has_read_phase;
                                end
                            end
                        end
                        AMO_AR: begin
                            if (amo_read_fire) begin
                                amo_state <= AMO_R;
                            end
                        end
                        AMO_R: begin
                            if (amo_resp_fire) begin
                                if (amo_lr) begin
                                    reservation_valid <= 1'b1;
                                    amo_state         <= AMO_DONE;
                                    amo_bus_active_q  <= 1'b0;
                                end else begin
                                    reservation_valid <= 1'b0;
                                    amo_state         <= AMO_AW;
                                end
                            end
                        end
                        AMO_AW: begin
                            if (amo_aw_fire) begin
                                amo_aw_done <= 1'b1;
                            end
                            if (amo_w_fire) begin
                                amo_w_done <= 1'b1;
                            end
                            if ((amo_aw_done || amo_aw_fire) && (amo_w_done || amo_w_fire)) begin
                                amo_state   <= AMO_B;
                                amo_aw_done <= 1'b0;
                                amo_w_done  <= 1'b0;
                            end
                        end
                        AMO_B: begin
                            if (amo_b_fire) begin
                                amo_state        <= AMO_DONE;
                                amo_bus_active_q <= 1'b0;
                            end
                        end
                        AMO_DONE: begin
                            amo_state        <= AMO_IDLE;
                            amo_idle_q       <= 1'b1;
                            amo_bus_active_q <= 1'b0;
                        end
                        default: begin
                            amo_state        <= AMO_IDLE;
                            amo_idle_q       <= 1'b1;
                            amo_bus_active_q <= 1'b0;
                        end
                    endcase
                end
            end

            // AXI接口信号赋值
            // 写控制信号逻辑
            assign axi_bready = 1'b1;  // 始终准备接收写响应

            // 写地址通道使用 effective 信号；write_fifo_full 为真时使新的地址请求处于 stall
            assign normal_awvalid = write_req_valid && write_addr_allow &&
                                    !store_after_read_conflict && !amo_bus_active;
            assign normal_wvalid  = (((write_req_valid && write_addr_allow &&
                                       !store_after_read_conflict &&
                                       write_fifo_empty &&
                                       !write_data_sent_before_addr) ||
                                      !write_fifo_empty) && !amo_bus_active);
            assign normal_arvalid = read_req_valid && !read_fifo_full &&
	                                    read_after_write_clear && !lsu_hot_cache_hit &&
	                                    !amo_bus_active && !split_load_valid_q &&
                                        (effective_from_split_second ||
                                         !split_pending_busy);
            assign normal_bready = axi_bready && !amo_bus_active;
            assign normal_rready = axi_rready && !amo_bus_active && !split_load_valid_q;

            logic amo_arvalid;
            assign amo_arvalid = (amo_state == AMO_AR);
            logic amo_awvalid;
            assign amo_awvalid = (amo_state == AMO_AW) && !amo_aw_done;
            logic amo_wvalid;
            assign amo_wvalid = (amo_state == AMO_AW) && !amo_w_done;
            logic amo_bready;
            assign amo_bready = (amo_state == AMO_B);
            logic amo_rready;
            assign amo_rready = (amo_state == AMO_R);

            assign M_AXI_AWADDR = amo_bus_active ? amo_addr : effective_mem_addr_i;
            assign M_AXI_AWPROT = 3'h0;
            assign M_AXI_AWVALID = amo_awvalid || normal_awvalid;

            // 写数据通道
            assign M_AXI_WDATA = amo_bus_active ? amo_store_data : mem_wdata_out;
            assign M_AXI_WSTRB = amo_bus_active ? amo_wmask : mem_wmask_out;
            assign M_AXI_WVALID = amo_wvalid || normal_wvalid;

            // 写响应通道
            assign M_AXI_BREADY = amo_bready || normal_bready;

            // 读地址通道使用 effective 信号；read_fifo_full 为真时使新的地址请求处于 stall
            assign M_AXI_ARADDR = amo_bus_active ? amo_addr : effective_mem_addr_i;
            assign M_AXI_ARPROT = 3'h0;
            assign M_AXI_ARVALID = amo_arvalid || normal_arvalid;

            // 读数据通道
            assign M_AXI_RREADY = amo_rready || normal_rready;

            // 寄存器写回信号 - 预合非 AXI 写回数据，使 normal_load_data 仅经单级 2:1 选择输出
            logic                       amo_done_sel;
            logic                       use_alt_reg_wdata;
            logic [`REG_DATA_WIDTH-1:0] alt_reg_wdata;
            assign amo_done_sel      = (amo_state == AMO_DONE);
            assign use_alt_reg_wdata = amo_done_sel || alt_non_amo_wdata_sel;
            assign alt_reg_wdata     = amo_done_sel ? amo_result_data : alt_non_amo_wdata;
            assign reg_we_o          = amo_done_sel ? amo_reg_we : reg_write_valid_nxt;
            assign reg_wdata_o       = use_alt_reg_wdata ? alt_reg_wdata : normal_load_data;
            assign reg_pending_waddr_o = (amo_state == AMO_DONE) ? amo_rd_addr : pending_wb_rd_addr;
            assign pending_commit_id_o =
		        (amo_state == AMO_DONE) ? amo_completion_commit_id : pending_wb_commit_id;
            assign pending_ticket_valid_o =
                    (amo_state == AMO_DONE) ? amo_completion_ticket_valid :
		                                  pending_wb_ticket_valid;
            assign reg_waddr_o = (amo_state == AMO_DONE) ? amo_rd_addr : wb_rd_addr;
            assign commit_id_o = (amo_state == AMO_DONE) ? amo_completion_commit_id : wb_commit_id;
        end else begin : gen_no_atomic_path
            assign atomic_lock_active = 1'b0;
            assign amo_idle_ff = 1'b1;
            assign amo_idle_next = 1'b1;
            assign atomic_busy = 1'b0;
            assign atomic_stall = 1'b0;

            assign axi_bready = 1'b1;

            assign normal_awvalid = write_req_valid && write_addr_allow &&
                                    !store_after_read_conflict;
            assign normal_wvalid  = (write_req_valid && write_addr_allow &&
                                     !store_after_read_conflict &&
                                     write_fifo_empty &&
                                     !write_data_sent_before_addr) ||
                                    !write_fifo_empty;
            assign normal_arvalid = read_req_valid && !read_fifo_full &&
	                                read_after_write_clear && !lsu_hot_cache_hit &&
                                    !split_load_valid_q &&
                                    (effective_from_split_second ||
                                     !split_pending_busy);
            assign normal_bready = axi_bready;
            assign normal_rready = axi_rready && !split_load_valid_q;

            assign M_AXI_AWADDR = effective_mem_addr_i;
            assign M_AXI_AWPROT = 3'h0;
            assign M_AXI_AWVALID = normal_awvalid;

            assign M_AXI_WDATA = mem_wdata_out;
            assign M_AXI_WSTRB = mem_wmask_out;
            assign M_AXI_WVALID = normal_wvalid;

            assign M_AXI_BREADY = normal_bready;

            assign M_AXI_ARADDR = effective_mem_addr_i;
            assign M_AXI_ARPROT = 3'h0;
            assign M_AXI_ARVALID = normal_arvalid;

            assign M_AXI_RREADY = normal_rready;

            assign reg_we_o = reg_write_valid_nxt;
            assign reg_wdata_o = current_reg_wdata;
            assign reg_pending_waddr_o = pending_wb_rd_addr;
            assign pending_commit_id_o = pending_wb_commit_id;
            assign pending_ticket_valid_o = pending_wb_ticket_valid;
            assign reg_waddr_o = wb_rd_addr;
            assign commit_id_o = wb_commit_id;
        end
    endgenerate


endmodule
