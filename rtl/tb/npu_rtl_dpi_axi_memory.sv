`timescale 1ns/1ps

module npu_rtl_dpi_axi_memory #(
    parameter int unsigned AXI_ID_W = 8,
    parameter int unsigned AXI_ADDR_W = 40,
    parameter longint unsigned MEM_BYTES = 32 * 1024 * 1024,
    parameter int unsigned EXTERNAL_LATENCY_CYCLES = 5
) (
    input  logic                       clk_i,
    input  logic                       reset_n,
    input  logic                       backpressure_enable_i,

    input  logic [AXI_ID_W-1:0]        s_axi_awid_i,
    input  logic [AXI_ADDR_W-1:0]      s_axi_awaddr_i,
    input  logic [7:0]                 s_axi_awlen_i,
    input  logic [2:0]                 s_axi_awsize_i,
    input  logic [1:0]                 s_axi_awburst_i,
    input  logic                       s_axi_awlock_i,
    input  logic [3:0]                 s_axi_awcache_i,
    input  logic [2:0]                 s_axi_awprot_i,
    input  logic [3:0]                 s_axi_awqos_i,
    input  logic                       s_axi_awvalid_i,
    output logic                       s_axi_awready_o,

    input  logic [63:0]                s_axi_wdata_i,
    input  logic [7:0]                 s_axi_wstrb_i,
    input  logic                       s_axi_wlast_i,
    input  logic                       s_axi_wvalid_i,
    output logic                       s_axi_wready_o,

    output logic [AXI_ID_W-1:0]        s_axi_bid_o,
    output logic [1:0]                 s_axi_bresp_o,
    output logic                       s_axi_bvalid_o,
    input  logic                       s_axi_bready_i,

    input  logic [AXI_ID_W-1:0]        s_axi_arid_i,
    input  logic [AXI_ADDR_W-1:0]      s_axi_araddr_i,
    input  logic [7:0]                 s_axi_arlen_i,
    input  logic [2:0]                 s_axi_arsize_i,
    input  logic [1:0]                 s_axi_arburst_i,
    input  logic                       s_axi_arlock_i,
    input  logic [3:0]                 s_axi_arcache_i,
    input  logic [2:0]                 s_axi_arprot_i,
    input  logic [3:0]                 s_axi_arqos_i,
    input  logic                       s_axi_arvalid_i,
    output logic                       s_axi_arready_o,

    output logic [AXI_ID_W-1:0]        s_axi_rid_o,
    output logic [63:0]                s_axi_rdata_o,
    output logic [1:0]                 s_axi_rresp_o,
    output logic                       s_axi_rlast_o,
    output logic                       s_axi_rvalid_o,
    input  logic                       s_axi_rready_i,

    output logic [63:0]                read_handshake_count_o,
    output logic [63:0]                write_handshake_count_o,
    output logic                       protocol_error_o
);

    import "DPI-C" function longint unsigned qwen3_rtl_dpi_read64(
        input longint unsigned address
    );
    import "DPI-C" function void qwen3_rtl_dpi_write64(
        input longint unsigned address,
        input longint unsigned value,
        input byte unsigned strobe
    );

    localparam logic [1:0] AXI_RESP_OKAY = 2'b00;
    localparam logic [1:0] AXI_RESP_SLVERR = 2'b10;
    localparam logic [1:0] AXI_BURST_INCR = 2'b01;
    localparam int unsigned DELAY_W =
        $clog2(EXTERNAL_LATENCY_CYCLES + 3);

    logic [63:0] cycle_count_q;
    logic aw_hold_valid_q;
    logic [AXI_ID_W-1:0] aw_hold_id_q;
    logic [AXI_ADDR_W-1:0] aw_hold_addr_q;
    logic aw_hold_error_q;
    logic w_hold_valid_q;
    logic [63:0] w_hold_data_q;
    logic [7:0] w_hold_strb_q;
    logic w_hold_error_q;
    logic write_pending_q;
    logic [DELAY_W-1:0] write_delay_q;
    logic read_pending_q;
    logic [DELAY_W-1:0] read_delay_q;
    logic [AXI_ID_W-1:0] read_id_q;
    logic [AXI_ADDR_W-1:0] read_addr_q;
    logic read_error_q;
    logic [8:0] read_beats_remaining_q;
    logic [AXI_ADDR_W:0] read_end_addr;
    logic aw_gate;
    logic w_gate;
    logic ar_gate;
    logic aw_format_error;
    logic w_format_error;
    logic ar_format_error;

    assign aw_gate = !backpressure_enable_i || (cycle_count_q[1:0] != 2'b00);
    assign w_gate = !backpressure_enable_i || (cycle_count_q[2:0] != 3'b001);
    assign ar_gate = !backpressure_enable_i || (cycle_count_q[1:0] != 2'b10);

    assign aw_format_error =
        (s_axi_awlen_i != 8'd0) ||
        (s_axi_awsize_i != 3'd3) ||
        (s_axi_awburst_i != AXI_BURST_INCR) ||
        s_axi_awlock_i ||
        (s_axi_awaddr_i[2:0] != 3'd0) ||
        ({1'b0, s_axi_awaddr_i} > (AXI_ADDR_W + 1)'(MEM_BYTES - 8));
    assign w_format_error = !s_axi_wlast_i;
    assign read_end_addr =
        {1'b0, s_axi_araddr_i} +
        ((AXI_ADDR_W + 1)'(s_axi_arlen_i) << 3) +
        (AXI_ADDR_W + 1)'(7);
    assign ar_format_error =
        (s_axi_arsize_i != 3'd3) ||
        (s_axi_arburst_i != AXI_BURST_INCR) ||
        s_axi_arlock_i ||
        (s_axi_araddr_i[2:0] != 3'd0) ||
        (s_axi_arlen_i > 8'd15) ||
        (read_end_addr > (AXI_ADDR_W + 1)'(MEM_BYTES - 1)) ||
        ({1'b0, s_axi_araddr_i[11:0]} +
         ({5'd0, s_axi_arlen_i} << 3) + 13'd7 > 13'd4095);

    assign s_axi_awready_o =
        reset_n && !aw_hold_valid_q && !write_pending_q &&
        !s_axi_bvalid_o && aw_gate;
    assign s_axi_wready_o =
        reset_n && !w_hold_valid_q && !write_pending_q &&
        !s_axi_bvalid_o && w_gate;
    assign s_axi_arready_o =
        reset_n && !read_pending_q && !s_axi_rvalid_o && ar_gate;

    always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n) begin
            cycle_count_q <= 64'd0;
            aw_hold_valid_q <= 1'b0;
            aw_hold_id_q <= '0;
            aw_hold_addr_q <= '0;
            aw_hold_error_q <= 1'b0;
            w_hold_valid_q <= 1'b0;
            w_hold_data_q <= 64'd0;
            w_hold_strb_q <= 8'd0;
            w_hold_error_q <= 1'b0;
            write_pending_q <= 1'b0;
            write_delay_q <= '0;
            read_pending_q <= 1'b0;
            read_delay_q <= '0;
            read_id_q <= '0;
            read_addr_q <= '0;
            read_error_q <= 1'b0;
            read_beats_remaining_q <= 9'd0;
            s_axi_bid_o <= '0;
            s_axi_bresp_o <= AXI_RESP_OKAY;
            s_axi_bvalid_o <= 1'b0;
            s_axi_rid_o <= '0;
            s_axi_rdata_o <= 64'd0;
            s_axi_rresp_o <= AXI_RESP_OKAY;
            s_axi_rlast_o <= 1'b1;
            s_axi_rvalid_o <= 1'b0;
            read_handshake_count_o <= 64'd0;
            write_handshake_count_o <= 64'd0;
            protocol_error_o <= 1'b0;
        end else begin
            cycle_count_q <= cycle_count_q + 1'b1;

            if (s_axi_bvalid_o && s_axi_bready_i)
                s_axi_bvalid_o <= 1'b0;
            if (s_axi_rvalid_o && s_axi_rready_i) begin
                s_axi_rvalid_o <= 1'b0;
                read_handshake_count_o <= read_handshake_count_o + 1'b1;
                if (read_beats_remaining_q > 9'd1) begin
                    read_beats_remaining_q <= read_beats_remaining_q - 1'b1;
                    read_addr_q <= read_addr_q + AXI_ADDR_W'(8);
                    read_delay_q <= '0;
                    read_pending_q <= 1'b1;
                end else begin
                    read_beats_remaining_q <= 9'd0;
                end
            end

            if (s_axi_awvalid_i && s_axi_awready_o) begin
                aw_hold_valid_q <= 1'b1;
                aw_hold_id_q <= s_axi_awid_i;
                aw_hold_addr_q <= s_axi_awaddr_i;
                aw_hold_error_q <= aw_format_error;
            end
            if (s_axi_wvalid_i && s_axi_wready_o) begin
                w_hold_valid_q <= 1'b1;
                w_hold_data_q <= s_axi_wdata_i;
                w_hold_strb_q <= s_axi_wstrb_i;
                w_hold_error_q <= w_format_error;
            end

            if (
                aw_hold_valid_q && w_hold_valid_q &&
                !write_pending_q && !s_axi_bvalid_o
            ) begin
                s_axi_bid_o <= aw_hold_id_q;
                s_axi_bresp_o <=
                    (aw_hold_error_q || w_hold_error_q) ?
                    AXI_RESP_SLVERR : AXI_RESP_OKAY;
                write_pending_q <= 1'b1;
                write_delay_q <= DELAY_W'(EXTERNAL_LATENCY_CYCLES);
                if (aw_hold_error_q || w_hold_error_q) begin
                    protocol_error_o <= 1'b1;
                end else begin
                    qwen3_rtl_dpi_write64(
                        64'(aw_hold_addr_q),
                        w_hold_data_q,
                        w_hold_strb_q
                    );
                    write_handshake_count_o <= write_handshake_count_o + 1'b1;
                end
                aw_hold_valid_q <= 1'b0;
                w_hold_valid_q <= 1'b0;
            end


            if (write_pending_q && !s_axi_bvalid_o) begin
                if (write_delay_q != '0) begin
                    write_delay_q <= write_delay_q - 1'b1;
                end else begin
                    s_axi_bvalid_o <= 1'b1;
                    write_pending_q <= 1'b0;
                end
            end

            if (s_axi_arvalid_i && s_axi_arready_o) begin
                read_pending_q <= 1'b1;
                read_delay_q <= DELAY_W'(
                    EXTERNAL_LATENCY_CYCLES +
                    (backpressure_enable_i ? 2 : 0)
                );
                read_id_q <= s_axi_arid_i;
                read_addr_q <= s_axi_araddr_i;
                read_error_q <= ar_format_error;
                read_beats_remaining_q <=
                    {1'b0, s_axi_arlen_i} + 9'd1;
            end

            if (read_pending_q && !s_axi_rvalid_o) begin
                if (read_delay_q != '0) begin
                    read_delay_q <= read_delay_q - 1'b1;
                end else begin
                    s_axi_rid_o <= read_id_q;
                    s_axi_rdata_o <= read_error_q ?
                        64'd0 : qwen3_rtl_dpi_read64(64'(read_addr_q));
                    s_axi_rresp_o <= read_error_q ?
                        AXI_RESP_SLVERR : AXI_RESP_OKAY;
                    s_axi_rlast_o <=
                        read_beats_remaining_q == 9'd1;
                    s_axi_rvalid_o <= 1'b1;
                    read_pending_q <= 1'b0;
                    if (read_error_q)
                        protocol_error_o <= 1'b1;
                end
            end
        end
    end

    logic unused_axi_attributes;
    assign unused_axi_attributes = ^{
        s_axi_awcache_i,
        s_axi_awprot_i,
        s_axi_awqos_i,
        s_axi_arcache_i,
        s_axi_arprot_i,
        s_axi_arqos_i
    };

endmodule
