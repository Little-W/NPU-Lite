`include "defines.svh"

// PLIC 管理外部中断的优先级、使能和待处理状态，并输出选中的中断源
module plic #(
    parameter logic [`PLIC_AXI_ADDR_WIDTH-1:0] PLIC_INT_VECTABLE_ADDR = `PLIC_INT_VECTABLE_ADDR,
    parameter logic [`PLIC_AXI_ADDR_WIDTH-1:0] PLIC_INT_OBJS_ADDR     = `PLIC_INT_OBJS_ADDR
) (
    input  wire                            clk,
    input  wire                            rst_n,

    // 写端口
    input  wire [`PLIC_AXI_ADDR_WIDTH-1:0] waddr,       // 写地址
    input  wire [`PLIC_AXI_DATA_WIDTH-1:0] wdata,       // 写数据
    input  wire [                     3:0] wstrb,       // 写字节使能
    input  wire                            wen,         // 写使能

    // 读端口
    input  wire [`PLIC_AXI_ADDR_WIDTH-1:0] raddr,       // 读地址
    output wire [`PLIC_AXI_DATA_WIDTH-1:0] rdata,       // 读数据

    // 外部中断源输入
    input  wire [   `PLIC_NUM_SOURCES-1:0] irq_sources,

    // 输出最高优先级中断有效信号
    output wire                            irq_valid    // 有效中断输出
);

    localparam [`PLIC_AXI_ADDR_WIDTH-1:0] PLIC_INT_PRI_BASE = `PLIC_INT_PRI_ADDR;

    localparam integer ID_WIDTH    = $clog2(`PLIC_NUM_SOURCES);
    localparam integer TABLE_DEPTH = 1 << ID_WIDTH;

    // int_en 控制对应中断源是否参与仲裁
    reg  [`PLIC_NUM_SOURCES-1:0] int_en;

    // int_pri 为每个中断源保存 8 位优先级
    reg  [                  7:0] int_pri  [`PLIC_NUM_SOURCES-1:0];

    // vectable / objtable 无复位以推导分布式 RAM（LUTRAM），由 init 位图保证复位后读出为 0
    reg  [                 31:0] vectable [0:TABLE_DEPTH-1];
    reg  [                 31:0] objtable [0:TABLE_DEPTH-1];
    reg  [`PLIC_NUM_SOURCES-1:0] vec_init_q;
    reg  [`PLIC_NUM_SOURCES-1:0] obj_init_q;

    // 当前选中中断源的入口地址、处理参数、编号及有效标志
    reg  [                 31:0] mvec;
    reg  [                 31:0] marg;
    reg  [         ID_WIDTH-1:0] irq_id;
    reg                          irq_valid_q;

    assign irq_valid = irq_valid_q;

    integer i;

    wire [`PLIC_NUM_SOURCES-1:0] valid_mask;
    wire [         ID_WIDTH-1:0] arbiter_max_id;
    wire                         arbiter_max_valid;

    plic_priority_arbiter #(
        .PLIC_NUM_SOURCES(`PLIC_NUM_SOURCES)
    ) u_plic_priority_arbiter (
        .clk               (clk),
        .rst_n             (rst_n),
        .pri_in            (int_pri),
        .valid_in          (valid_mask),
        .find_max_id_out   (arbiter_max_id),
        .find_max_valid_out(arbiter_max_valid)
    );

    // 外部中断输入打拍，避免异步毛刺直接进入优先级仲裁树
    reg [`PLIC_NUM_SOURCES-1:0] irq_sources_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            irq_sources_r <= {`PLIC_NUM_SOURCES{1'b0}};
        else
            irq_sources_r <= irq_sources;
    end

    assign valid_mask = irq_sources_r & int_en;

    wire [31:0] vec_irq_rdata = vec_init_q[arbiter_max_id] ? vectable[arbiter_max_id] : 32'd0;
    wire [31:0] obj_irq_rdata = obj_init_q[arbiter_max_id] ? objtable[arbiter_max_id] : 32'd0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            irq_id      <= {ID_WIDTH{1'b0}};
            irq_valid_q <= 1'b0;
            mvec        <= 32'd0;
            marg        <= 32'd0;
        end else begin
            irq_id      <= arbiter_max_id;
            irq_valid_q <= arbiter_max_valid;
            if (arbiter_max_valid) begin
                mvec <= vec_irq_rdata;
                marg <= obj_irq_rdata;
            end
        end
    end

    // 地址区段译码（按字地址偏移译码，消除 32 位算术与 11:1 字节重排多路器）
    wire w_is_pri = (waddr[`PLIC_AXI_ADDR_WIDTH-1:4] == PLIC_INT_PRI_BASE[15:4]) &&
                    (waddr[3:0] < `PLIC_NUM_SOURCES);
    wire w_is_vec = (waddr[`PLIC_AXI_ADDR_WIDTH-1:6] == PLIC_INT_VECTABLE_ADDR[15:6]) &&
                    (waddr[5:2] < `PLIC_NUM_SOURCES);
    wire w_is_obj = (waddr[`PLIC_AXI_ADDR_WIDTH-1:6] == PLIC_INT_OBJS_ADDR[15:6]) &&
                    (waddr[5:2] < `PLIC_NUM_SOURCES);

    wire [ID_WIDTH-1:0] w_tbl_idx = waddr[2 +: ID_WIDTH];

    // 写控制寄存器与有效位图
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            int_en     <= {`PLIC_NUM_SOURCES{1'b0}};
            vec_init_q <= {`PLIC_NUM_SOURCES{1'b0}};
            obj_init_q <= {`PLIC_NUM_SOURCES{1'b0}};
            for (i = 0; i < `PLIC_NUM_SOURCES; i = i + 1) begin
                int_pri[i] <= 8'd0;
            end
        end else if (wen) begin
            if (waddr == `PLIC_INT_EN_ADDR) begin
                for (i = 0; i < `PLIC_NUM_SOURCES; i = i + 1) begin
                    if (wstrb[i/8] && (i < 32)) begin
                        int_en[i] <= wdata[i];
                    end
                end
            end else if (w_is_pri) begin
                for (i = 0; i < 4; i = i + 1) begin
                    if (wstrb[i] && ({waddr[3:2], i[1:0]} < `PLIC_NUM_SOURCES)) begin
                        int_pri[{waddr[3:2], i[1:0]}] <= wdata[i*8 +: 8];
                    end
                end
            end else if (w_is_vec) begin
                vec_init_q[w_tbl_idx] <= 1'b1;
            end else if (w_is_obj) begin
                obj_init_q[w_tbl_idx] <= 1'b1;
            end
        end
    end

    // vectable / objtable 无复位同步写，便于综合工具推导为分布式 LUTRAM
    always @(posedge clk) begin
        if (wen && w_is_vec) begin
            vectable[w_tbl_idx] <= wdata;
        end
        if (wen && w_is_obj) begin
            objtable[w_tbl_idx] <= wdata;
        end
    end

    // 读操作
    wire r_is_pri = (raddr[`PLIC_AXI_ADDR_WIDTH-1:4] == PLIC_INT_PRI_BASE[15:4]) &&
                    (raddr[3:0] < `PLIC_NUM_SOURCES);
    wire r_is_vec = (raddr[`PLIC_AXI_ADDR_WIDTH-1:6] == PLIC_INT_VECTABLE_ADDR[15:6]) &&
                    (raddr[5:2] < `PLIC_NUM_SOURCES);
    wire r_is_obj = (raddr[`PLIC_AXI_ADDR_WIDTH-1:6] == PLIC_INT_OBJS_ADDR[15:6]) &&
                    (raddr[5:2] < `PLIC_NUM_SOURCES);
    wire [ID_WIDTH-1:0] r_tbl_idx = raddr[2 +: ID_WIDTH];

    reg [`PLIC_AXI_DATA_WIDTH-1:0] rdata_r;
    always @(*) begin
        rdata_r = 32'd0;
        if (raddr == `PLIC_INT_EN_ADDR) begin
            rdata_r = {{(32 - `PLIC_NUM_SOURCES){1'b0}}, int_en};
        end else if (r_is_pri) begin
            for (i = 0; i < 4; i = i + 1) begin
                if ({raddr[3:2], i[1:0]} < `PLIC_NUM_SOURCES) begin
                    rdata_r[i*8 +: 8] = int_pri[{raddr[3:2], i[1:0]}];
                end
            end
        end else if (raddr == `PLIC_INT_VECTABLE_ADDR) begin
            rdata_r = {{(32 - ID_WIDTH){1'b0}}, irq_id};
        end else if (raddr == `PLIC_INT_MVEC_ADDR) begin
            rdata_r = mvec;
        end else if (raddr == `PLIC_INT_MARG_ADDR) begin
            rdata_r = marg;
        end else if (r_is_vec) begin
            rdata_r = vec_init_q[r_tbl_idx] ? vectable[r_tbl_idx] : 32'd0;
        end else if (r_is_obj) begin
            rdata_r = obj_init_q[r_tbl_idx] ? objtable[r_tbl_idx] : 32'd0;
        end
    end

    assign rdata = rdata_r;

endmodule
