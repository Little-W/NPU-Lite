`timescale 1ns/1ps

// Software-controlled memory DMA for the RV64 SoC.
//
// Aligned traffic is grouped into at most sixteen 64-bit AXI beats. One
// synchronous simple-dual-port RAM holds a complete read burst before it is
// written, so read and write backpressure cannot lose data. Misaligned heads
// and tails retain the 1/2/4/8-byte transfer path.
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

    localparam logic [11:0] REG_CONTROL     = 12'h000;
    localparam logic [11:0] REG_STATUS      = 12'h004;
    localparam logic [11:0] REG_SOURCE_LO   = 12'h008;
    localparam logic [11:0] REG_SOURCE_HI   = 12'h00c;
    localparam logic [11:0] REG_DEST_LO     = 12'h010;
    localparam logic [11:0] REG_DEST_HI     = 12'h014;
    localparam logic [11:0] REG_LENGTH      = 12'h018;
    localparam logic [11:0] REG_TRANSFERRED = 12'h01c;
    localparam logic [11:0] REG_ERROR       = 12'h020;
    localparam logic [11:0] REG_FILL_VALUE  = 12'h024;

    localparam logic [31:0] ERROR_NONE       = 32'd0;
    localparam logic [31:0] ERROR_READ_RESP  = 32'd1;
    localparam logic [31:0] ERROR_WRITE_RESP = 32'd2;
    localparam int unsigned MAX_BURST_BEATS  = 16;

    typedef enum logic [2:0] {
        DMA_IDLE,
        DMA_PREPARE,
        DMA_READ_ADDRESS,
        DMA_READ_DATA,
        DMA_WRITE_ADDRESS,
        DMA_WRITE_DATA,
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
    logic [31:0] error_code_q;
    logic busy_q;
    logic done_q;
    logic error_q;
    logic irq_enable_q;
    logic fill_mode_q;
    logic [7:0] fill_value_q;

    logic [2:0] beat_size_q;
    logic [4:0] burst_beats_q;
    logic [8:0] transfer_bytes_q;
    logic [4:0] read_index_q;
    logic [4:0] write_index_q;

    logic [2:0] planned_beat_size;
    logic [3:0] planned_beat_bytes;
    logic [4:0] planned_burst_beats;
    logic [8:0] planned_transfer_bytes;
    logic [9:0] source_boundary_beats;
    logic [9:0] destination_boundary_beats;
    logic [31:0] remaining_full_beats;
    logic [7:0] base_strobe;
    logic apb_write;
    logic start_write;
    logic read_beat_accept;
    logic write_beat_accept;
    logic expected_read_last;
    logic buffer_write_valid;
    logic [3:0] buffer_write_addr;
    logic [63:0] buffer_write_data;
    logic buffer_read_valid;
    logic [3:0] buffer_read_addr;
    logic [63:0] buffer_read_data;

    assign apb_write = psel_i && penable_i && pwrite_i;
    assign start_write = apb_write && paddr_i == REG_CONTROL &&
                         pwdata_i[0];
    assign pready_o = 1'b1;
    assign pslverr_o = 1'b0;
    assign irq_o = irq_enable_q && (done_q || error_q);

    assign remaining_full_beats = remaining_q >> 3;
    assign source_boundary_beats = 10'(
        (13'h1000 - {1'b0, current_source_q[11:0]}) >> 3);
    assign destination_boundary_beats = 10'(
        (13'h1000 - {1'b0, current_destination_q[11:0]}) >> 3);

    always_comb begin
        if (remaining_q >= 8 &&
            (fill_mode_q || current_source_q[2:0] == 3'd0) &&
            current_destination_q[2:0] == 3'd0) begin
            planned_beat_bytes = 4'd8;
            planned_beat_size = 3'd3;
            base_strobe = 8'hff;
        end else if (remaining_q >= 4 &&
                     (fill_mode_q || current_source_q[1:0] == 2'd0) &&
                     current_destination_q[1:0] == 2'd0) begin
            planned_beat_bytes = 4'd4;
            planned_beat_size = 3'd2;
            base_strobe = 8'h0f;
        end else if (remaining_q >= 2 &&
                     (fill_mode_q || current_source_q[0] == 1'b0) &&
                     current_destination_q[0] == 1'b0) begin
            planned_beat_bytes = 4'd2;
            planned_beat_size = 3'd1;
            base_strobe = 8'h03;
        end else begin
            planned_beat_bytes = 4'd1;
            planned_beat_size = 3'd0;
            base_strobe = 8'h01;
        end

        planned_burst_beats = 5'd1;
        if (planned_beat_size == 3'd3) begin
            planned_burst_beats = 5'(MAX_BURST_BEATS);
            if (remaining_full_beats < MAX_BURST_BEATS)
                planned_burst_beats = remaining_full_beats[4:0];
            if (!fill_mode_q &&
                source_boundary_beats < 10'(planned_burst_beats))
                planned_burst_beats = source_boundary_beats[4:0];
            if (destination_boundary_beats < 10'(planned_burst_beats))
                planned_burst_beats = destination_boundary_beats[4:0];
        end
        planned_transfer_bytes =
            9'(planned_beat_bytes) * 9'(planned_burst_beats);
    end

    always_comb begin
        unique case (paddr_i)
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

    assign read_beat_accept =
        state_q == DMA_READ_DATA && m_axi_rvalid_i && m_axi_rready_o;
    assign write_beat_accept =
        state_q == DMA_WRITE_DATA && m_axi_wvalid_o && m_axi_wready_i;
    assign expected_read_last = read_index_q + 5'd1 == burst_beats_q;
    assign buffer_write_valid = read_beat_accept;
    assign buffer_write_addr = read_index_q[3:0];
    assign buffer_write_data = m_axi_rdata_i >>
        {current_source_q[2:0], 3'b000};
    assign buffer_read_valid =
        state_q == DMA_WRITE_ADDRESS ||
        (write_beat_accept && write_index_q + 5'd1 < burst_beats_q);
    assign buffer_read_addr = state_q == DMA_WRITE_ADDRESS
        ? 4'd0 : write_index_q[3:0] + 4'd1;

    soc_dma_burst_buffer #(
        .DATA_WIDTH(64),
        .DEPTH(MAX_BURST_BEATS)
    ) u_burst_buffer (
        .clk_i(clk_i),
        .write_valid_i(buffer_write_valid),
        .write_addr_i(buffer_write_addr),
        .write_data_i(buffer_write_data),
        .read_valid_i(buffer_read_valid),
        .read_addr_i(buffer_read_addr),
        .read_data_o(buffer_read_data)
    );

    always_comb begin
        m_axi_awid_o = {ID_WIDTH{1'b1}};
        m_axi_awaddr_o = current_destination_q;
        m_axi_awlen_o = 8'(burst_beats_q - 5'd1);
        m_axi_awsize_o = beat_size_q;
        m_axi_awburst_o = 2'b01;
        m_axi_awlock_o = 1'b0;
        m_axi_awcache_o = 4'b0011;
        m_axi_awprot_o = 3'b000;
        m_axi_awqos_o = 4'd0;
        m_axi_awvalid_o = state_q == DMA_WRITE_ADDRESS;
        m_axi_wdata_o = (fill_mode_q ? {8{fill_value_q}} :
                         buffer_read_data) <<
            {current_destination_q[2:0], 3'b000};
        m_axi_wstrb_o = base_strobe << current_destination_q[2:0];
        m_axi_wlast_o = write_index_q + 5'd1 == burst_beats_q;
        m_axi_wvalid_o = state_q == DMA_WRITE_DATA;
        m_axi_bready_o = state_q == DMA_WRITE_RESPONSE;

        m_axi_arid_o = {ID_WIDTH{1'b1}};
        m_axi_araddr_o = current_source_q;
        m_axi_arlen_o = 8'(burst_beats_q - 5'd1);
        m_axi_arsize_o = beat_size_q;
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
            error_code_q <= ERROR_NONE;
            busy_q <= 1'b0;
            done_q <= 1'b0;
            error_q <= 1'b0;
            irq_enable_q <= 1'b0;
            fill_mode_q <= 1'b0;
            fill_value_q <= 8'd0;
            beat_size_q <= 3'd0;
            burst_beats_q <= 5'd1;
            transfer_bytes_q <= 9'd1;
            read_index_q <= 5'd0;
            write_index_q <= 5'd0;
        end else begin
            if (apb_write && paddr_i == REG_CONTROL)
                irq_enable_q <= pwdata_i[1];
            if (apb_write && paddr_i == REG_STATUS) begin
                if (pwdata_i[1]) done_q <= 1'b0;
                if (pwdata_i[2]) begin
                    error_q <= 1'b0;
                    error_code_q <= ERROR_NONE;
                end
            end
            if (!busy_q && apb_write) begin
                unique case (paddr_i)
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
                    if (start_write) begin
                        fill_mode_q <= pwdata_i[2];
                        current_source_q <= source_q;
                        current_destination_q <= destination_q;
                        remaining_q <= length_q;
                        transferred_q <= 32'd0;
                        error_code_q <= ERROR_NONE;
                        error_q <= 1'b0;
                        read_index_q <= 5'd0;
                        write_index_q <= 5'd0;
                        if (length_q == 0) begin
                            busy_q <= 1'b0;
                            done_q <= 1'b1;
                        end else begin
                            busy_q <= 1'b1;
                            done_q <= 1'b0;
                            state_q <= DMA_PREPARE;
                        end
                    end
                end

                DMA_PREPARE: begin
                    beat_size_q <= planned_beat_size;
                    burst_beats_q <= planned_burst_beats;
                    transfer_bytes_q <= planned_transfer_bytes;
                    read_index_q <= 5'd0;
                    write_index_q <= 5'd0;
                    state_q <= fill_mode_q
                        ? DMA_WRITE_ADDRESS : DMA_READ_ADDRESS;
                end

                DMA_READ_ADDRESS: begin
                    if (m_axi_arvalid_o && m_axi_arready_i)
                        state_q <= DMA_READ_DATA;
                end

                DMA_READ_DATA: begin
                    if (read_beat_accept) begin
                        if (m_axi_rresp_i != 2'b00 ||
                            m_axi_rid_i != {ID_WIDTH{1'b1}} ||
                            m_axi_rlast_i != expected_read_last) begin
                            state_q <= DMA_IDLE;
                            busy_q <= 1'b0;
                            error_q <= 1'b1;
                            error_code_q <= ERROR_READ_RESP;
                        end else if (expected_read_last) begin
                            write_index_q <= 5'd0;
                            state_q <= DMA_WRITE_ADDRESS;
                        end else begin
                            read_index_q <= read_index_q + 5'd1;
                        end
                    end
                end

                DMA_WRITE_ADDRESS: begin
                    if (m_axi_awvalid_o && m_axi_awready_i)
                        state_q <= DMA_WRITE_DATA;
                end

                DMA_WRITE_DATA: begin
                    if (write_beat_accept) begin
                        if (m_axi_wlast_o)
                            state_q <= DMA_WRITE_RESPONSE;
                        else
                            write_index_q <= write_index_q + 5'd1;
                    end
                end

                DMA_WRITE_RESPONSE: begin
                    if (m_axi_bvalid_i && m_axi_bready_o) begin
                        if (m_axi_bresp_i != 2'b00 ||
                            m_axi_bid_i != {ID_WIDTH{1'b1}}) begin
                            state_q <= DMA_IDLE;
                            busy_q <= 1'b0;
                            error_q <= 1'b1;
                            error_code_q <= ERROR_WRITE_RESP;
                        end else if (remaining_q == 32'(transfer_bytes_q)) begin
                            state_q <= DMA_IDLE;
                            if (!fill_mode_q)
                                current_source_q <= current_source_q +
                                    ADDR_WIDTH'(transfer_bytes_q);
                            current_destination_q <= current_destination_q +
                                ADDR_WIDTH'(transfer_bytes_q);
                            remaining_q <= 32'd0;
                            transferred_q <= transferred_q +
                                32'(transfer_bytes_q);
                            busy_q <= 1'b0;
                            done_q <= 1'b1;
                        end else begin
                            if (!fill_mode_q)
                                current_source_q <= current_source_q +
                                    ADDR_WIDTH'(transfer_bytes_q);
                            current_destination_q <= current_destination_q +
                                ADDR_WIDTH'(transfer_bytes_q);
                            remaining_q <= remaining_q -
                                32'(transfer_bytes_q);
                            transferred_q <= transferred_q +
                                32'(transfer_bytes_q);
                            state_q <= DMA_PREPARE;
                        end
                    end
                end

                default: state_q <= DMA_IDLE;
            endcase
        end
    end

endmodule
