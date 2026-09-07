`timescale 1ns/1ps

// Small software-controlled memory-to-memory DMA for the RV64 SoC.
//
// The engine deliberately keeps only one read and one write outstanding.  It
// moves the widest naturally aligned item supported by both addresses, so the
// common aligned path transfers eight bytes per AXI read/write pair while
// still accepting arbitrary byte addresses and lengths.
module apb_soc_dma #(
    parameter int ADDR_WIDTH = 64,
    parameter int ID_WIDTH = 2
) (
    input  logic                  clk_i,
    input  logic                  reset_n_i,

    input  logic [11:0]           paddr_i,
    input  logic [31:0]           pwdata_i,
    input  logic                  pwrite_i,
    input  logic                  psel_i,
    input  logic                  penable_i,
    output logic [31:0]           prdata_o,
    output logic                  pready_o,
    output logic                  pslverr_o,
    output logic                  irq_o,

    output logic [ID_WIDTH-1:0]   m_axi_awid_o,
    output logic [ADDR_WIDTH-1:0] m_axi_awaddr_o,
    output logic [7:0]            m_axi_awlen_o,
    output logic [2:0]            m_axi_awsize_o,
    output logic [1:0]            m_axi_awburst_o,
    output logic                  m_axi_awlock_o,
    output logic [3:0]            m_axi_awcache_o,
    output logic [2:0]            m_axi_awprot_o,
    output logic [3:0]            m_axi_awqos_o,
    output logic                  m_axi_awvalid_o,
    input  logic                  m_axi_awready_i,
    output logic [63:0]           m_axi_wdata_o,
    output logic [7:0]            m_axi_wstrb_o,
    output logic                  m_axi_wlast_o,
    output logic                  m_axi_wvalid_o,
    input  logic                  m_axi_wready_i,
    input  logic [ID_WIDTH-1:0]   m_axi_bid_i,
    input  logic [1:0]            m_axi_bresp_i,
    input  logic                  m_axi_bvalid_i,
    output logic                  m_axi_bready_o,
    output logic [ID_WIDTH-1:0]   m_axi_arid_o,
    output logic [ADDR_WIDTH-1:0] m_axi_araddr_o,
    output logic [7:0]            m_axi_arlen_o,
    output logic [2:0]            m_axi_arsize_o,
    output logic [1:0]            m_axi_arburst_o,
    output logic                  m_axi_arlock_o,
    output logic [3:0]            m_axi_arcache_o,
    output logic [2:0]            m_axi_arprot_o,
    output logic [3:0]            m_axi_arqos_o,
    output logic                  m_axi_arvalid_o,
    input  logic                  m_axi_arready_i,
    input  logic [ID_WIDTH-1:0]   m_axi_rid_i,
    input  logic [63:0]           m_axi_rdata_i,
    input  logic [1:0]            m_axi_rresp_i,
    input  logic                  m_axi_rlast_i,
    input  logic                  m_axi_rvalid_i,
    output logic                  m_axi_rready_o
);

    localparam logic [7:0] REG_CONTROL     = 8'h00;
    localparam logic [7:0] REG_STATUS      = 8'h04;
    localparam logic [7:0] REG_SOURCE_LO   = 8'h08;
    localparam logic [7:0] REG_SOURCE_HI   = 8'h0c;
    localparam logic [7:0] REG_DEST_LO     = 8'h10;
    localparam logic [7:0] REG_DEST_HI     = 8'h14;
    localparam logic [7:0] REG_LENGTH      = 8'h18;
    localparam logic [7:0] REG_TRANSFERRED = 8'h1c;
    localparam logic [7:0] REG_ERROR       = 8'h20;
    localparam logic [7:0] REG_FILL_VALUE  = 8'h24;

    localparam logic [31:0] ERROR_NONE       = 32'd0;
    localparam logic [31:0] ERROR_READ_RESP  = 32'd1;
    localparam logic [31:0] ERROR_WRITE_RESP = 32'd2;

    typedef enum logic [2:0] {
        DMA_IDLE,
        DMA_READ_ADDRESS,
        DMA_READ_DATA,
        DMA_WRITE_ADDRESS_DATA,
        DMA_WRITE_RESPONSE
    } dma_state_t;

    dma_state_t state_q;
    logic [ADDR_WIDTH-1:0] source_q;
    logic [ADDR_WIDTH-1:0] destination_q;
    logic [31:0] length_q;
    logic [ADDR_WIDTH-1:0] current_source_q;
    logic [ADDR_WIDTH-1:0] current_destination_q;
    logic [31:0] remaining_q;
    logic [31:0] transferred_q;
    logic [63:0] read_data_q;
    logic [31:0] error_code_q;
    logic busy_q;
    logic done_q;
    logic error_q;
    logic irq_enable_q;
    logic fill_mode_q;
    logic [7:0] fill_value_q;
    logic aw_sent_q;
    logic w_sent_q;

    logic [3:0] chunk_bytes;
    logic [ADDR_WIDTH-1:0] chunk_bytes_addr;
    logic [31:0] chunk_bytes_count;
    logic [2:0] chunk_size;
    logic [7:0] base_strobe;
    logic apb_write;
    logic start_write;

    assign apb_write = psel_i && penable_i && pwrite_i;
    assign start_write = apb_write && paddr_i[7:0] == REG_CONTROL &&
                         pwdata_i[0];
    assign pready_o = 1'b1;
    assign pslverr_o = 1'b0;
    assign irq_o = irq_enable_q && (done_q || error_q);
    assign chunk_bytes_addr = {{(ADDR_WIDTH-4){1'b0}}, chunk_bytes};
    assign chunk_bytes_count = {28'd0, chunk_bytes};

    always_comb begin
        if (remaining_q >= 8 &&
            (fill_mode_q || current_source_q[2:0] == 3'd0) &&
            current_destination_q[2:0] == 3'd0) begin
            chunk_bytes = 4'd8;
            chunk_size = 3'd3;
            base_strobe = 8'hff;
        end else if (remaining_q >= 4 &&
                     (fill_mode_q || current_source_q[1:0] == 2'd0) &&
                     current_destination_q[1:0] == 2'd0) begin
            chunk_bytes = 4'd4;
            chunk_size = 3'd2;
            base_strobe = 8'h0f;
        end else if (remaining_q >= 2 &&
                     (fill_mode_q || current_source_q[0] == 1'b0) &&
                     current_destination_q[0] == 1'b0) begin
            chunk_bytes = 4'd2;
            chunk_size = 3'd1;
            base_strobe = 8'h03;
        end else begin
            chunk_bytes = 4'd1;
            chunk_size = 3'd0;
            base_strobe = 8'h01;
        end
    end

    always_comb begin
        unique case (paddr_i[7:0])
            REG_CONTROL: prdata_o = {
                29'd0, fill_mode_q, irq_enable_q, 1'b0
            };
            REG_STATUS: prdata_o = {
                28'd0, irq_o, error_q, done_q, busy_q
            };
            REG_SOURCE_LO: prdata_o = source_q[31:0];
            REG_SOURCE_HI: prdata_o = source_q[63:32];
            REG_DEST_LO: prdata_o = destination_q[31:0];
            REG_DEST_HI: prdata_o = destination_q[63:32];
            REG_LENGTH: prdata_o = length_q;
            REG_TRANSFERRED: prdata_o = transferred_q;
            REG_ERROR: prdata_o = error_code_q;
            REG_FILL_VALUE: prdata_o = {24'd0, fill_value_q};
            default: prdata_o = 32'd0;
        endcase
    end

    always_comb begin
        m_axi_awid_o = {ID_WIDTH{1'b1}};
        m_axi_awaddr_o = current_destination_q;
        m_axi_awlen_o = 8'd0;
        m_axi_awsize_o = chunk_size;
        m_axi_awburst_o = 2'b01;
        m_axi_awlock_o = 1'b0;
        m_axi_awcache_o = 4'b0011;
        m_axi_awprot_o = 3'b000;
        m_axi_awqos_o = 4'd0;
        m_axi_awvalid_o = state_q == DMA_WRITE_ADDRESS_DATA && !aw_sent_q;
        m_axi_wdata_o = read_data_q <<
            {current_destination_q[2:0], 3'b000};
        m_axi_wstrb_o = base_strobe << current_destination_q[2:0];
        m_axi_wlast_o = 1'b1;
        m_axi_wvalid_o = state_q == DMA_WRITE_ADDRESS_DATA && !w_sent_q;
        m_axi_bready_o = state_q == DMA_WRITE_RESPONSE;

        m_axi_arid_o = {ID_WIDTH{1'b1}};
        m_axi_araddr_o = current_source_q;
        m_axi_arlen_o = 8'd0;
        m_axi_arsize_o = chunk_size;
        m_axi_arburst_o = 2'b01;
        m_axi_arlock_o = 1'b0;
        m_axi_arcache_o = 4'b0011;
        m_axi_arprot_o = 3'b000;
        m_axi_arqos_o = 4'd0;
        m_axi_arvalid_o = state_q == DMA_READ_ADDRESS;
        m_axi_rready_o = state_q == DMA_READ_DATA;
    end

    always_ff @(posedge clk_i or negedge reset_n_i) begin
        if (!reset_n_i) begin
            state_q <= DMA_IDLE;
            source_q <= '0;
            destination_q <= '0;
            length_q <= 32'd0;
            current_source_q <= '0;
            current_destination_q <= '0;
            remaining_q <= 32'd0;
            transferred_q <= 32'd0;
            read_data_q <= 64'd0;
            error_code_q <= ERROR_NONE;
            busy_q <= 1'b0;
            done_q <= 1'b0;
            error_q <= 1'b0;
            irq_enable_q <= 1'b0;
            fill_mode_q <= 1'b0;
            fill_value_q <= 8'd0;
            aw_sent_q <= 1'b0;
            w_sent_q <= 1'b0;
        end else begin
            if (apb_write && paddr_i[7:0] == REG_CONTROL)
                irq_enable_q <= pwdata_i[1];
            if (apb_write && paddr_i[7:0] == REG_STATUS) begin
                if (pwdata_i[1]) done_q <= 1'b0;
                if (pwdata_i[2]) begin
                    error_q <= 1'b0;
                    error_code_q <= ERROR_NONE;
                end
            end
            if (!busy_q && apb_write) begin
                unique case (paddr_i[7:0])
                    REG_SOURCE_LO: source_q[31:0] <= pwdata_i;
                    REG_SOURCE_HI: source_q[63:32] <= pwdata_i;
                    REG_DEST_LO: destination_q[31:0] <= pwdata_i;
                    REG_DEST_HI: destination_q[63:32] <= pwdata_i;
                    REG_LENGTH: length_q <= pwdata_i;
                    REG_FILL_VALUE: fill_value_q <= pwdata_i[7:0];
                    default: begin end
                endcase
            end

            unique case (state_q)
                DMA_IDLE: begin
                        aw_sent_q <= 1'b0;
                        w_sent_q <= 1'b0;
                        if (start_write) begin
                            fill_mode_q <= pwdata_i[2];
                            current_source_q <= source_q;
                            current_destination_q <= destination_q;
                            remaining_q <= length_q;
                            transferred_q <= 32'd0;
                            error_code_q <= ERROR_NONE;
                            error_q <= 1'b0;
                            if (length_q == 0) begin
                                busy_q <= 1'b0;
                                done_q <= 1'b1;
                            end else begin
                                busy_q <= 1'b1;
                                done_q <= 1'b0;
                                if (pwdata_i[2]) begin
                                    read_data_q <= {8{fill_value_q}};
                                    state_q <= DMA_WRITE_ADDRESS_DATA;
                                end else begin
                                    state_q <= DMA_READ_ADDRESS;
                                end
                            end
                        end
                end
                DMA_READ_ADDRESS: begin
                        if (m_axi_arvalid_o && m_axi_arready_i)
                            state_q <= DMA_READ_DATA;
                end
                DMA_READ_DATA: begin
                        if (m_axi_rvalid_i && m_axi_rready_o) begin
                            if (m_axi_rresp_i != 2'b00 || !m_axi_rlast_i ||
                                m_axi_rid_i != {ID_WIDTH{1'b1}}) begin
                                state_q <= DMA_IDLE;
                                busy_q <= 1'b0;
                                error_q <= 1'b1;
                                error_code_q <= ERROR_READ_RESP;
                            end else begin
                                read_data_q <= m_axi_rdata_i >>
                                    {current_source_q[2:0], 3'b000};
                                aw_sent_q <= 1'b0;
                                w_sent_q <= 1'b0;
                                state_q <= DMA_WRITE_ADDRESS_DATA;
                            end
                        end
                end
                DMA_WRITE_ADDRESS_DATA: begin
                        if (m_axi_awvalid_o && m_axi_awready_i)
                            aw_sent_q <= 1'b1;
                        if (m_axi_wvalid_o && m_axi_wready_i)
                            w_sent_q <= 1'b1;
                        if ((aw_sent_q ||
                             (m_axi_awvalid_o && m_axi_awready_i)) &&
                            (w_sent_q ||
                             (m_axi_wvalid_o && m_axi_wready_i))) begin
                            state_q <= DMA_WRITE_RESPONSE;
                        end
                end
                DMA_WRITE_RESPONSE: begin
                        if (m_axi_bvalid_i && m_axi_bready_o) begin
                            aw_sent_q <= 1'b0;
                            w_sent_q <= 1'b0;
                            if (m_axi_bresp_i != 2'b00 ||
                                m_axi_bid_i != {ID_WIDTH{1'b1}}) begin
                                state_q <= DMA_IDLE;
                                busy_q <= 1'b0;
                                error_q <= 1'b1;
                                error_code_q <= ERROR_WRITE_RESP;
                            end else if (remaining_q == chunk_bytes_count) begin
                                state_q <= DMA_IDLE;
                                if (!fill_mode_q)
                                    current_source_q <=
                                        current_source_q + chunk_bytes_addr;
                                current_destination_q <=
                                    current_destination_q + chunk_bytes_addr;
                                remaining_q <= 32'd0;
                                transferred_q <=
                                    transferred_q + chunk_bytes_count;
                                busy_q <= 1'b0;
                                done_q <= 1'b1;
                            end else begin
                                if (!fill_mode_q)
                                    current_source_q <=
                                        current_source_q + chunk_bytes_addr;
                                current_destination_q <=
                                    current_destination_q + chunk_bytes_addr;
                                remaining_q <=
                                    remaining_q - chunk_bytes_count;
                                transferred_q <=
                                    transferred_q + chunk_bytes_count;
                                state_q <= fill_mode_q
                                    ? DMA_WRITE_ADDRESS_DATA
                                    : DMA_READ_ADDRESS;
                            end
                        end
                end
                default: state_q <= DMA_IDLE;
            endcase
        end
    end

endmodule
