`include "defines.svh"

// AXI4-Full 到 APB 的单事务桥
// 写地址与写数据可以按 AXI-Lite 规则独立到达，桥在二者齐备后启动 APB 两拍访问
// 读写共享 APB 主状态机，因此一类 APB 访问完成后才允许另一类访问开始
// 状态寄存器保持 PSEL、PENABLE 和 PADDR 稳定，避免外设选择和返回数据跨越多个组合层级
// 地址高位选择九个固定 APB 外设窗口
module axi2apb #(
    parameter integer C_S_AXI_ID_WIDTH   = 2,
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 20,
    parameter integer C_APB_ADDR_WIDTH   = 20
) (
    // 原生 AXI4-Full 从端。APB 本身是单拍寄存器总线，因此本桥将每个
    // AW/AR 描述符序列化到 APB；ID、lock 与缓存属性不会被降级丢弃。
    input  wire                                S_AXI_ACLK,
    input  wire                                S_AXI_ARESETN,
    input  wire [C_S_AXI_ID_WIDTH-1 : 0] S_AXI_AWID,
    input  wire [    C_S_AXI_ADDR_WIDTH-1 : 0] S_AXI_AWADDR,
    input  wire [                       7 : 0] S_AXI_AWLEN,
    input  wire [                       2 : 0] S_AXI_AWSIZE,
    input  wire [                       1 : 0] S_AXI_AWBURST,
    input  wire                                S_AXI_AWLOCK,
    input  wire [                       3 : 0] S_AXI_AWCACHE,
    input  wire [                       2 : 0] S_AXI_AWPROT,
    input  wire [                       3 : 0] S_AXI_AWQOS,
    input  wire                                S_AXI_AWVALID,
    output wire                                S_AXI_AWREADY,
    input  wire [    C_S_AXI_DATA_WIDTH-1 : 0] S_AXI_WDATA,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1 : 0] S_AXI_WSTRB,
    input  wire                                S_AXI_WLAST,
    input  wire                                S_AXI_WVALID,
    output wire                                S_AXI_WREADY,
    output wire [C_S_AXI_ID_WIDTH-1 : 0] S_AXI_BID,
    output wire [                       1 : 0] S_AXI_BRESP,
    output wire                                S_AXI_BVALID,
    input  wire                                S_AXI_BREADY,
    input  wire [C_S_AXI_ID_WIDTH-1 : 0] S_AXI_ARID,
    input  wire [    C_S_AXI_ADDR_WIDTH-1 : 0] S_AXI_ARADDR,
    input  wire [                       7 : 0] S_AXI_ARLEN,
    input  wire [                       2 : 0] S_AXI_ARSIZE,
    input  wire [                       1 : 0] S_AXI_ARBURST,
    input  wire                                S_AXI_ARLOCK,
    input  wire [                       3 : 0] S_AXI_ARCACHE,
    input  wire [                       2 : 0] S_AXI_ARPROT,
    input  wire [                       3 : 0] S_AXI_ARQOS,
    input  wire                                S_AXI_ARVALID,
    output wire                                S_AXI_ARREADY,
    output wire [C_S_AXI_ID_WIDTH-1 : 0] S_AXI_RID,
    output wire [    C_S_AXI_DATA_WIDTH-1 : 0] S_AXI_RDATA,
    output wire [                       1 : 0] S_AXI_RRESP,
    output wire                                S_AXI_RLAST,
    output wire                                S_AXI_RVALID,
    input  wire                                S_AXI_RREADY,

    // APB 主端：数组形式的 PRDATA/PREADY/PSLVERR 对应多个外设槽位
    output wire                          PCLK,
    output wire                          PRESETn,
    output wire [    `APB_DEV_COUNT-1:0] PSEL,
    output wire                          PENABLE,
    output wire [  C_APB_ADDR_WIDTH-1:0] PADDR,
    output wire                          PWRITE,
    output wire [                  31:0] PWDATA,
    input  wire [                  31:0] PRDATA [`APB_DEV_COUNT],
    input  wire [    `APB_DEV_COUNT-1:0] PREADY,
    input  wire [    `APB_DEV_COUNT-1:0] PSLVERR
);

    // PCLK 和 PRESETn 直接继承 AXI-Lite 时钟与复位，使桥和 APB 外设处于同一时钟域
    assign PCLK    = S_AXI_ACLK;
    assign PRESETn = S_AXI_ARESETN;

    // APB 先进入建立阶段，再在访问阶段等待目标外设的 PREADY
    typedef enum logic [1:0] {
        IDLE   = 2'b00,
        SETUP  = 2'b01,
        ACCESS = 2'b10
    } apb_state_t;

    // 写状态机分别记录 AW、W 的到达，并在 B 通道完成后释放资源
    typedef enum logic [2:0] {
        WRITE_IDLE = 3'b000,
        WRITE_ADDR = 3'b001,
        WRITE_DATA = 3'b010,
        WRITE_RESP = 3'b011,
        WRITE_WAIT = 3'b100
    } write_state_t;

    // 读状态机保存 AR 地址，APB 返回后把数据扩展到 AXI 数据宽度
    typedef enum logic [2:0] {
        READ_IDLE = 3'b000,
        READ_ADDR = 3'b001,
        READ_DATA = 3'b010,
        READ_RESP = 3'b011,
        READ_WAIT = 3'b100
    } read_state_t;

    // apb_state、write_state 和 read_state 分别保存共享 APB、AXI 写、AXI 读控制状态
    apb_state_t                            apb_state;
    write_state_t                          write_state;
    read_state_t                           read_state;

    // 以下寄存器保存已握手的地址、写数据、读数据和 APB 选择结果，防止输入总线变化影响在途事务
    reg           [  C_APB_ADDR_WIDTH-1:0] awaddr_reg;
    reg           [  C_APB_ADDR_WIDTH-1:0] araddr_reg;
    reg           [C_S_AXI_ID_WIDTH-1:0] awid_reg;
    reg           [C_S_AXI_ID_WIDTH-1:0] arid_reg;
    reg           [  C_APB_ADDR_WIDTH-1:0] paddr_reg;
    reg           [                  31:0] wdata_reg;
    reg           [C_S_AXI_DATA_WIDTH-1:0] rdata_reg;
    reg                                    write_reg;
    reg           [                   1:0] resp_reg;
    reg           [    `APB_DEV_COUNT-1:0] dev_sel_write;
    reg           [    `APB_DEV_COUNT-1:0] dev_sel_read;

    // 以下寄存器驱动 AXI-Lite ready、valid 和响应码，并在对应主端握手完成后更新
    reg                                    awready_reg;
    reg                                    wready_reg;
    reg           [                   1:0] bresp_reg;
    reg                                    bvalid_reg;
    reg                                    arready_reg;
    reg           [                   1:0] rresp_reg;
    reg                                    rvalid_reg;


    // 以下寄存器在 SETUP 和 ACCESS 状态保持 APB 控制信号稳定，满足 APB 两拍访问要求
    reg                                    penable_reg;
    reg           [    `APB_DEV_COUNT-1:0] psel_reg;
    reg                                    pwrite_reg;

    // apb_start_* 请求共享 APB 状态机启动访问；axi_write 与 axi_read 指出当前获准的事务类型
    reg                                    apb_start_write;
    reg                                    apb_start_read;
    wire                                   apb_start;
    reg                                    axi_write;
    reg                                    axi_read;
    wire                                   apb_read_done;
    wire                                   apb_write_done;

    assign apb_start = apb_start_write | apb_start_read;

    // AXI-Lite 和 APB 输出均由已寄存的事务状态驱动，减少地址译码和外设返回信号的组合扇入
    assign S_AXI_AWREADY = awready_reg;
    assign S_AXI_WREADY  = wready_reg;
    assign S_AXI_BID     = awid_reg;
    assign S_AXI_BRESP   = bresp_reg;
    assign S_AXI_BVALID  = bvalid_reg | apb_write_done;
    assign S_AXI_ARREADY = arready_reg;
    assign S_AXI_RID     = arid_reg;
    assign S_AXI_RDATA   = rdata_reg;
    assign S_AXI_RRESP   = rresp_reg;
    assign S_AXI_RVALID  = rvalid_reg;
    assign S_AXI_RLAST   = rvalid_reg;

    assign PSEL          = psel_reg;
    assign PENABLE       = penable_reg;
    assign PADDR         = paddr_reg;
    assign PWRITE        = pwrite_reg;
    assign PWDATA        = wdata_reg;

    // Capture transaction IDs at address acceptance.  The existing APB state
    // machine may stall for many cycles, so reconstructing IDs from live AXI
    // address inputs would be incorrect with outstanding commands.
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            awid_reg <= '0;
            arid_reg <= '0;
        end else begin
            if (S_AXI_AWVALID && S_AXI_AWREADY) awid_reg <= S_AXI_AWID;
            if (S_AXI_ARVALID && S_AXI_ARREADY) arid_reg <= S_AXI_ARID;
        end
    end
    // 地址译码只产生独热 PSEL；未命中窗口返回全零，外层可据此报告错误
    function [`APB_DEV_COUNT-1:0] addr_decode;
        input [C_APB_ADDR_WIDTH-1:0] addr;
        reg [3:0] dev_idx;
        begin
            addr_decode = 0;
            // 地址位 [15:12] 选择 APB 外设编号；每个编号对应一个 4 KiB 的软件可见窗口
            // 初始零值也定义了地址位含 X/Z 时的安全行为：不选择任何外设
            dev_idx = addr[15:12];
            case (dev_idx)
                4'd0: addr_decode[0] = 1'b1;  // 编号零选择定时器 APB 槽位
                4'd1: addr_decode[1] = 1'b1;  // 编号一选择 SPI APB 槽位
                4'd2: addr_decode[2] = 1'b1;  // 编号二选择第一路 I2C APB 槽位
                4'd3: addr_decode[3] = 1'b1;  // 编号三选择第二路 I2C APB 槽位
                4'd4: addr_decode[4] = 1'b1;  // 编号四选择第一路 UART APB 槽位
                4'd5: addr_decode[5] = 1'b1;  // 编号五选择第二路 UART APB 槽位
                4'd6: addr_decode[6] = 1'b1;  // 编号六选择第一组 GPIO APB 槽位
                4'd7: addr_decode[7] = 1'b1;  // 编号七选择第二组 GPIO APB 槽位
                4'd8: addr_decode[8] = 1'b1;  // 编号八选择通用 DMA APB 槽位
                default: addr_decode = '0;
            endcase
        end
    endfunction

    // 此组合块分别对已保存的 AW 与 AR 地址译码，使读写请求可在等待 APB 时保持各自选择结果
    always @(*) begin
        dev_sel_write = addr_decode(awaddr_reg);
        dev_sel_read  = addr_decode(araddr_reg);
    end

    // 读数据选择只在当前 PSEL 对应外设中取值，临时变量避免组合块写寄存器
    reg [31:0] rdata_mux;
    always @(*) begin
        rdata_mux = 0;
        for (int i = 0; i < `APB_DEV_COUNT; i++) begin
            if (psel_reg[i]) rdata_mux = PRDATA[i];
        end
    end

    // apb_ready 只观察当前读或写事务选中的外设 PREADY，未选中外设不会提前结束访问
    wire apb_ready;
    assign apb_ready = pwrite_reg ? (|(PREADY & dev_sel_write)) : (|(PREADY & dev_sel_read));

    // 宽 AXI 数据总线访问 32 位 APB 时，按地址低位提取对应的写字
    function automatic [31:0] select_apb_wdata(
        input [C_S_AXI_DATA_WIDTH-1:0] data,
        input [C_APB_ADDR_WIDTH-1:0] addr
    );
        integer byte_offset;
        integer bit_offset;
        begin
            byte_offset = int'($unsigned(addr)) % (C_S_AXI_DATA_WIDTH / 8);
            bit_offset = (byte_offset & 32'hffff_fffc) * 8;
            select_apb_wdata = data[bit_offset+:32];
        end
    endfunction

    // APB 读出的 32 位数据按相同字节偏移回填到 AXI 读数据总线
    function automatic [C_S_AXI_DATA_WIDTH-1:0] align_apb_rdata(
        input [31:0] data,
        input [C_APB_ADDR_WIDTH-1:0] addr
    );
        integer byte_offset;
        integer bit_offset;
        begin
            byte_offset = int'($unsigned(addr)) % (C_S_AXI_DATA_WIDTH / 8);
            bit_offset = (byte_offset & 32'hffff_fffc) * 8;
            align_apb_rdata = {C_S_AXI_DATA_WIDTH{1'b0}};
            align_apb_rdata[bit_offset+:32] = data;
        end
    endfunction

    // apb_slverr 只汇总当前选中外设的错误响应，并在 APB ACCESS 完成时转换为 AXI 响应码
    wire apb_slverr;
    assign apb_slverr     = pwrite_reg ? (|(PSLVERR & dev_sel_write)) : (|(PSLVERR & dev_sel_read));

    assign apb_read_done  = (apb_state == ACCESS) && (!pwrite_reg) && apb_ready;
    assign apb_write_done = (apb_state == ACCESS) && (pwrite_reg) && apb_ready;

    // 写状态机：AW/W 可分开保存；APB 访问完成后等待 BREADY 再接收下一笔
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            write_state <= WRITE_IDLE;
            awready_reg <= 1'b0;
            wready_reg  <= 1'b0;
            bvalid_reg  <= 1'b0;
            bresp_reg   <= 2'b00;  // OKAY
            axi_write   <= 1'b0;
            apb_start_write <= 1'b0;
            wdata_reg   <= 0;
            awaddr_reg  <= 0;
        end else begin

            case (write_state)
                WRITE_IDLE: begin
                    awready_reg <= 1'b1;
                    wready_reg  <= 1'b1;
                    axi_write   <= 1'b0;  // 写状态机空闲时，不向共享 APB 申请写访问
                    apb_start_write <= 1'b0; // 空闲状态不会重复启动已完成的写访问

                    if (S_AXI_AWVALID && S_AXI_AWREADY) begin
                        awaddr_reg  <= S_AXI_AWADDR[C_APB_ADDR_WIDTH-1:0];  // 保存已经握手的写地址
                        awready_reg <= 1'b0;

                        if (S_AXI_WVALID) begin
                            wdata_reg  <= select_apb_wdata(S_AXI_WDATA, S_AXI_AWADDR[C_APB_ADDR_WIDTH-1:0]);
                            wready_reg <= 1'b0;
                            if (apb_state == IDLE && read_state == READ_IDLE) begin
                                write_state    <= WRITE_RESP;
                                axi_write      <= 1'b1;
                                apb_start_write<= 1'b1;
                            end else begin
                                write_state    <= WRITE_WAIT;
                                axi_write      <= 1'b1;
                                apb_start_write<= 1'b0;
                            end
                        end else begin
                            write_state <= WRITE_DATA;
                        end
                    end
                end

                WRITE_DATA: begin
                    if (S_AXI_WVALID) begin
                        wdata_reg  <= select_apb_wdata(S_AXI_WDATA, awaddr_reg);
                        wready_reg <= 1'b0;
                        if (apb_state == IDLE && read_state == READ_IDLE) begin
                            write_state    <= WRITE_RESP;
                            axi_write      <= 1'b1;
                            apb_start_write<= 1'b1;
                        end else begin
                            write_state    <= WRITE_WAIT;
                            axi_write      <= 1'b1;
                            apb_start_write<= 1'b0;
                        end
                    end
                end

                WRITE_WAIT: begin
                    if (apb_state == IDLE) begin
                        write_state    <= WRITE_RESP;
                        apb_start_write<= 1'b1;
                    end else begin
                        apb_start_write<= 1'b0;
                    end
                end

                WRITE_RESP: begin
                    apb_start_write<= 1'b0;

                    if (apb_write_done) begin
                        bvalid_reg <= 1'b1;
                        bresp_reg  <= apb_slverr ? 2'b10 : 2'b00;  // APB 报错时返回 SLVERR，否则返回 OKAY
                    end

                    if (S_AXI_BREADY && S_AXI_BVALID) begin
                        bvalid_reg  <= 1'b0;
                        write_state <= WRITE_IDLE;
                        awready_reg <= 1'b1;
                        wready_reg  <= 1'b1;
                        axi_write   <= 1'b0;  // B 响应被接收后，写请求不再占用 APB
                        apb_start_write<= 1'b0; // 写事务完成后禁止再次启动同一 APB 访问
                    end
                end

                default: write_state <= WRITE_IDLE;
            endcase
        end
    end

    // 读状态机：AR 接收后独占 APB，数据和错误码在 ACCESS 完成时锁存
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            read_state  <= READ_IDLE;
            arready_reg <= 1'b0;
            rvalid_reg  <= 1'b0;
            rresp_reg   <= 2'b00;  // OKAY
            rdata_reg   <= 0;
            araddr_reg  <= 0;
            axi_read    <= 1'b0;  // 复位后没有读事务占用共享 APB
            apb_start_read <= 1'b0;
        end else begin
            case (read_state)
                READ_IDLE: begin
                    arready_reg <= 1'b1;
                    axi_read    <= 1'b0;  // 读状态机空闲时，不向共享 APB 申请读访问
                    apb_start_read <= 1'b0; // 空闲状态不会重复启动已完成的读访问

                    if (S_AXI_ARVALID && S_AXI_ARREADY) begin
                        araddr_reg  <= S_AXI_ARADDR[C_APB_ADDR_WIDTH-1:0];  // 保存已经握手的读地址
                        arready_reg <= 1'b0;
                        if (apb_state == IDLE && write_state == WRITE_IDLE &&
                         !(S_AXI_AWVALID && S_AXI_AWREADY)) begin
                            read_state     <= READ_DATA;
                            axi_read       <= 1'b1;  // 标记共享 APB 的下次访问属于读事务
                            apb_start_read <= 1'b1;
                        end else begin
                            read_state     <= READ_WAIT;
                            axi_read       <= 1'b1;  // 等待 APB 空闲期间仍保留当前读请求的方向
                            apb_start_read <= 1'b0;
                        end
                    end
                end

                READ_WAIT: begin
                    if (apb_state == IDLE && write_state == WRITE_IDLE) begin
                        read_state     <= READ_DATA;
                        apb_start_read <= 1'b1;
                    end else begin
                        apb_start_read <= 1'b0;
                    end
                end

                READ_DATA: begin
                    apb_start_read <= 1'b0;
                    rvalid_reg <= 1'b0;
                    if (apb_read_done) begin
                        rvalid_reg <= 1'b1;
                        rresp_reg  <= apb_slverr ? 2'b10 : 2'b00;  // APB 报错时返回 SLVERR，否则返回 OKAY
                        rdata_reg  <= align_apb_rdata(rdata_mux, araddr_reg);  // 将 32 位 APB 数据放入 AXI 地址指定的数据字节位置
                        read_state <= READ_RESP;
                    end
                end

                READ_RESP: begin
                    if (S_AXI_RREADY && S_AXI_RVALID) begin
                        rvalid_reg  <= 1'b0;
                        read_state  <= READ_IDLE;
                        arready_reg <= 1'b1;
                        axi_read    <= 1'b0;  // R 响应被接收后，读请求不再占用 APB
                        apb_start_read <= 1'b0; // 读事务完成后禁止再次启动同一 APB 访问
                    end
                end

                default: read_state <= READ_IDLE;
            endcase
        end
    end

    // APB 状态机集中驱动 PSEL、PENABLE 和 PWRITE，确保符合 APB 两拍规范
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            apb_state   <= IDLE;
            psel_reg    <= 0;
            penable_reg <= 1'b0;
            pwrite_reg  <= 1'b0;
            paddr_reg   <= 0;
        end else begin
            case (apb_state)
                IDLE: begin
                    penable_reg <= 1'b0;
                    psel_reg    <= 0;

                    if (apb_start) begin
                        apb_state  <= SETUP;
                        psel_reg   <= axi_write ? dev_sel_write : (axi_read ? dev_sel_read : 0);
                        paddr_reg  <= axi_write ? awaddr_reg : araddr_reg;
                        pwrite_reg <= axi_write;
                    end
                end

                SETUP: begin
                    apb_state   <= ACCESS;
                    penable_reg <= 1'b1;
                end

                ACCESS: begin
                    if (apb_ready) begin
                        apb_state   <= IDLE;
                        penable_reg <= 1'b0;
                        psel_reg    <= 0;
                    end
                end

                default: apb_state <= IDLE;
            endcase
        end
    end

endmodule
