// 将数据 DMA、程序取指和外部描述符读取汇聚到 AXI MIF 请求通路。
// 两级仲裁的优先级、突发窗口和响应归属保持与原 SoC 顶层一致。
module npu_mif_request_arbiter #(
    parameter int unsigned READ_OUTSTANDING = 8,
  parameter int unsigned DATA_W = 64,
    parameter int unsigned DMA_WINDOW_WHILE_PROGRAM_WAITS = 4
) (
    input  logic        clk_i,
    input  logic        reset_n,

    input  logic        dma_req_valid_i,
    output logic        dma_req_ready_o,
    input  logic        dma_req_write_i,
    input  logic [47:0] dma_req_addr_i,
    input  logic [DATA_W-1:0] dma_req_wdata_i,
    input  logic [DATA_W/8-1:0]  dma_req_wstrb_i,
    input  logic [7:0]  dma_req_burst_len_i,
    output logic        dma_rsp_valid_o,
    input  logic        dma_rsp_ready_i,
    output logic [DATA_W-1:0] dma_rsp_rdata_o,
    output logic [2:0]  dma_rsp_status_o,

    input  logic        program_req_valid_i,
    output logic        program_req_ready_o,
    input  logic        program_req_write_i,
    input  logic [47:0] program_req_addr_i,
    input  logic [DATA_W-1:0] program_req_wdata_i,
    input  logic [DATA_W/8-1:0]  program_req_wstrb_i,
    input  logic [7:0]  program_req_burst_len_i,
    output logic        program_rsp_valid_o,
    input  logic        program_rsp_ready_i,
    output logic [DATA_W-1:0] program_rsp_rdata_o,
    output logic [2:0]  program_rsp_status_o,

    input  logic        descriptor_req_valid_i,
    output logic        descriptor_req_ready_o,
    input  logic        descriptor_req_write_i,
    input  logic [47:0] descriptor_req_addr_i,
    input  logic [DATA_W-1:0] descriptor_req_wdata_i,
    input  logic [DATA_W/8-1:0]  descriptor_req_wstrb_i,
    input  logic [7:0]  descriptor_req_burst_len_i,
    output logic        descriptor_rsp_valid_o,
    input  logic        descriptor_rsp_ready_i,
    output logic [DATA_W-1:0] descriptor_rsp_rdata_o,
    output logic [2:0]  descriptor_rsp_status_o,

    output logic        mif_req_valid_o,
    input  logic        mif_req_ready_i,
    output logic        mif_req_write_o,
    output logic [47:0] mif_req_addr_o,
    output logic [DATA_W-1:0] mif_req_wdata_o,
    output logic [DATA_W/8-1:0]  mif_req_wstrb_o,
    output logic [7:0]  mif_req_burst_len_o,
    input  logic        mif_rsp_valid_i,
    output logic        mif_rsp_ready_o,
    input  logic [DATA_W-1:0] mif_rsp_rdata_i,
    input  logic [2:0]  mif_rsp_status_i,

    // 活动脉冲用于 SoC 看门狗进度监测，覆盖 MIF 请求和响应握手。
    output logic        activity_o
);

    logic        control_req_valid;
    logic        control_req_ready;
    logic        control_req_write;
    logic [47:0] control_req_addr;
    logic [DATA_W-1:0] control_req_wdata;
    logic [DATA_W/8-1:0]  control_req_wstrb;
    logic [7:0]  control_req_burst_len;
    logic        control_rsp_valid;
    logic        control_rsp_ready;
    logic [DATA_W-1:0] control_rsp_rdata;
    logic [2:0]  control_rsp_status;

    // 第一级：DMA 与程序流共享窗口式仲裁，保持两者响应独立。
    npu_mif_arbiter #(
        .READ_OUTSTANDING(READ_OUTSTANDING), .DATA_W(DATA_W),
        .DMA_WINDOW_WHILE_CLIENT1_WAITS(DMA_WINDOW_WHILE_PROGRAM_WAITS)
    ) u_control_mif_arbiter (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .client0_req_valid_i(dma_req_valid_i),
        .client0_req_ready_o(dma_req_ready_o),
        .client0_req_write_i(dma_req_write_i),
        .client0_req_addr_i(dma_req_addr_i),
        .client0_req_wdata_i(dma_req_wdata_i),
        .client0_req_wstrb_i(dma_req_wstrb_i),
        .client0_req_burst_len_i(dma_req_burst_len_i),
        .client0_rsp_valid_o(dma_rsp_valid_o),
        .client0_rsp_ready_i(dma_rsp_ready_i),
        .client0_rsp_rdata_o(dma_rsp_rdata_o),
        .client0_rsp_status_o(dma_rsp_status_o),
        .client1_req_valid_i(program_req_valid_i),
        .client1_req_ready_o(program_req_ready_o),
        .client1_req_write_i(program_req_write_i),
        .client1_req_addr_i(program_req_addr_i),
        .client1_req_wdata_i(program_req_wdata_i),
        .client1_req_wstrb_i(program_req_wstrb_i),
        .client1_req_burst_len_i(program_req_burst_len_i),
        .client1_rsp_valid_o(program_rsp_valid_o),
        .client1_rsp_ready_i(program_rsp_ready_i),
        .client1_rsp_rdata_o(program_rsp_rdata_o),
        .client1_rsp_status_o(program_rsp_status_o),
        .mif_req_valid_o(control_req_valid),
        .mif_req_ready_i(control_req_ready),
        .mif_req_write_o(control_req_write),
        .mif_req_addr_o(control_req_addr),
        .mif_req_wdata_o(control_req_wdata),
        .mif_req_wstrb_o(control_req_wstrb),
        .mif_req_burst_len_o(control_req_burst_len),
        .mif_rsp_valid_i(control_rsp_valid),
        .mif_rsp_ready_o(control_rsp_ready),
        .mif_rsp_rdata_i(control_rsp_rdata),
        .mif_rsp_status_i(control_rsp_status)
    );

    // 第二级：描述符读取与 DMA/程序流共用外存接口。
    npu_mif_arbiter #(.DATA_W(DATA_W)) u_descriptor_mif_arbiter (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .client0_req_valid_i(control_req_valid),
        .client0_req_ready_o(control_req_ready),
        .client0_req_write_i(control_req_write),
        .client0_req_addr_i(control_req_addr),
        .client0_req_wdata_i(control_req_wdata),
        .client0_req_wstrb_i(control_req_wstrb),
        .client0_req_burst_len_i(control_req_burst_len),
        .client0_rsp_valid_o(control_rsp_valid),
        .client0_rsp_ready_i(control_rsp_ready),
        .client0_rsp_rdata_o(control_rsp_rdata),
        .client0_rsp_status_o(control_rsp_status),
        .client1_req_valid_i(descriptor_req_valid_i),
        .client1_req_ready_o(descriptor_req_ready_o),
        .client1_req_write_i(descriptor_req_write_i),
        .client1_req_addr_i(descriptor_req_addr_i),
        .client1_req_wdata_i(descriptor_req_wdata_i),
        .client1_req_wstrb_i(descriptor_req_wstrb_i),
        .client1_req_burst_len_i(descriptor_req_burst_len_i),
        .client1_rsp_valid_o(descriptor_rsp_valid_o),
        .client1_rsp_ready_i(descriptor_rsp_ready_i),
        .client1_rsp_rdata_o(descriptor_rsp_rdata_o),
        .client1_rsp_status_o(descriptor_rsp_status_o),
        .mif_req_valid_o(mif_req_valid_o),
        .mif_req_ready_i(mif_req_ready_i),
        .mif_req_write_o(mif_req_write_o),
        .mif_req_addr_o(mif_req_addr_o),
        .mif_req_wdata_o(mif_req_wdata_o),
        .mif_req_wstrb_o(mif_req_wstrb_o),
        .mif_req_burst_len_o(mif_req_burst_len_o),
        .mif_rsp_valid_i(mif_rsp_valid_i),
        .mif_rsp_ready_o(mif_rsp_ready_o),
        .mif_rsp_rdata_i(mif_rsp_rdata_i),
        .mif_rsp_status_i(mif_rsp_status_i)
    );

    assign activity_o = (mif_req_valid_o && mif_req_ready_i) ||
                        (mif_rsp_valid_i && mif_rsp_ready_o);

endmodule
