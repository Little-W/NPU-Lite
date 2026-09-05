`timescale 1ns/1ps

// CPU-to-NPU AXI4 write adapter.
//
// Ordinary writes pass through with every AXI attribute unchanged.  Four
// reserved, correctly formatted single-beat MMIO writes stage and submit one
// 128-bit NPU command for CPUs that cannot generate a two-beat FIXED burst.
module npu_soc_write_adapter #(
    parameter int unsigned ADDR_WIDTH = 64,
    parameter int unsigned ID_WIDTH = 8,
    parameter logic [ADDR_WIDTH-1:0] ALIAS_WORD0_ADDR =
        ADDR_WIDTH'(64'h0000_0000_9002_0080),
    parameter logic [ADDR_WIDTH-1:0] ALIAS_WORD1_ADDR =
        ADDR_WIDTH'(64'h0000_0000_9002_0088),
    parameter logic [ADDR_WIDTH-1:0] ALIAS_SUBMIT_ADDR =
        ADDR_WIDTH'(64'h0000_0000_9002_0090),
    parameter logic [ADDR_WIDTH-1:0] ALIAS_CLEAR_ADDR =
        ADDR_WIDTH'(64'h0000_0000_9002_0098),
    parameter logic [ADDR_WIDTH-1:0] CMD_FIFO_ADDR =
        ADDR_WIDTH'(64'h0000_0000_9002_0000)
) (
    input  logic                      clk_i,
    input  logic                      reset_n_i,

    input  logic [ID_WIDTH-1:0]       s_axi_awid_i,
    input  logic [ADDR_WIDTH-1:0]     s_axi_awaddr_i,
    input  logic [7:0]                s_axi_awlen_i,
    input  logic [2:0]                s_axi_awsize_i,
    input  logic [1:0]                s_axi_awburst_i,
    input  logic                      s_axi_awlock_i,
    input  logic [3:0]                s_axi_awcache_i,
    input  logic [2:0]                s_axi_awprot_i,
    input  logic [3:0]                s_axi_awqos_i,
    input  logic                      s_axi_awvalid_i,
    output logic                      s_axi_awready_o,

    input  logic [63:0]               s_axi_wdata_i,
    input  logic [7:0]                s_axi_wstrb_i,
    input  logic                      s_axi_wlast_i,
    input  logic                      s_axi_wvalid_i,
    output logic                      s_axi_wready_o,

    output logic [ID_WIDTH-1:0]       s_axi_bid_o,
    output logic [1:0]                s_axi_bresp_o,
    output logic                      s_axi_bvalid_o,
    input  logic                      s_axi_bready_i,

    output logic [ID_WIDTH-1:0]       m_axi_awid_o,
    output logic [ADDR_WIDTH-1:0]     m_axi_awaddr_o,
    output logic [7:0]                m_axi_awlen_o,
    output logic [2:0]                m_axi_awsize_o,
    output logic [1:0]                m_axi_awburst_o,
    output logic                      m_axi_awlock_o,
    output logic [3:0]                m_axi_awcache_o,
    output logic [2:0]                m_axi_awprot_o,
    output logic [3:0]                m_axi_awqos_o,
    output logic                      m_axi_awvalid_o,
    input  logic                      m_axi_awready_i,

    output logic [63:0]               m_axi_wdata_o,
    output logic [7:0]                m_axi_wstrb_o,
    output logic                      m_axi_wlast_o,
    output logic                      m_axi_wvalid_o,
    input  logic                      m_axi_wready_i,

    input  logic [ID_WIDTH-1:0]       m_axi_bid_i,
    input  logic [1:0]                m_axi_bresp_i,
    input  logic                      m_axi_bvalid_i,
    output logic                      m_axi_bready_o
);

    localparam logic [1:0] AXI_RESP_OKAY = 2'b00;
    localparam logic [1:0] AXI_RESP_SLVERR = 2'b10;
    localparam logic [1:0] AXI_BURST_FIXED = 2'b00;
    localparam logic [1:0] AXI_BURST_INCR = 2'b01;

    logic                      aw_hold_valid_q;
    logic [ID_WIDTH-1:0]       aw_hold_id_q;
    logic [ADDR_WIDTH-1:0]     aw_hold_addr_q;
    logic [7:0]                aw_hold_len_q;
    logic [2:0]                aw_hold_size_q;
    logic [1:0]                aw_hold_burst_q;
    logic                      aw_hold_lock_q;
    logic [3:0]                aw_hold_cache_q;
    logic [2:0]                aw_hold_prot_q;
    logic [3:0]                aw_hold_qos_q;

    logic                      w_hold_valid_q;
    logic [63:0]               w_hold_data_q;
    logic [7:0]                w_hold_strb_q;
    logic                      w_hold_last_q;

    logic [63:0]               command_word0_q;
    logic [63:0]               command_word1_q;
    logic [15:0]               command_byte_valid_q;

    logic                      tx_active_q;
    logic                      tx_submit_q;
    logic                      tx_aw_done_q;
    logic                      tx_w_done_q;
    logic                      tx_submit_beat_q;
    logic [8:0]                tx_pass_beats_left_q;

    logic                      b_valid_q;
    logic [ID_WIDTH-1:0]       b_id_q;
    logic [1:0]                b_resp_q;

    logic alias_address_w;
    logic alias_format_w;
    logic captured_request_w;
    logic submit_encoding_valid_w;
    logic clear_encoding_valid_w;
    logic upstream_w_take_w;
    logic downstream_w_take_w;

    initial begin
        if ((ALIAS_WORD0_ADDR == ALIAS_WORD1_ADDR) ||
            (ALIAS_WORD0_ADDR == ALIAS_SUBMIT_ADDR) ||
            (ALIAS_WORD0_ADDR == ALIAS_CLEAR_ADDR) ||
            (ALIAS_WORD1_ADDR == ALIAS_SUBMIT_ADDR) ||
            (ALIAS_WORD1_ADDR == ALIAS_CLEAR_ADDR) ||
            (ALIAS_SUBMIT_ADDR == ALIAS_CLEAR_ADDR)) begin
            $error("NPU command alias addresses must be unique");
        end
    end

    always_comb begin
        alias_address_w =
            (aw_hold_addr_q == ALIAS_WORD0_ADDR) ||
            (aw_hold_addr_q == ALIAS_WORD1_ADDR) ||
            (aw_hold_addr_q == ALIAS_SUBMIT_ADDR) ||
            (aw_hold_addr_q == ALIAS_CLEAR_ADDR);
        alias_format_w =
            (aw_hold_len_q == 8'd0) &&
            (aw_hold_size_q == 3'd3) &&
            (aw_hold_burst_q == AXI_BURST_INCR) &&
            !aw_hold_lock_q &&
            w_hold_last_q;
        captured_request_w =
            aw_hold_valid_q && w_hold_valid_q &&
            !tx_active_q && !b_valid_q;
        submit_encoding_valid_w =
            w_hold_strb_q[0] && (w_hold_data_q == 64'd1);
        clear_encoding_valid_w =
            w_hold_strb_q[0] && (w_hold_data_q == 64'd1);
        upstream_w_take_w = s_axi_wvalid_i && s_axi_wready_o;
        downstream_w_take_w = m_axi_wvalid_o && m_axi_wready_i;
    end

    assign s_axi_awready_o =
        reset_n_i && !tx_active_q && !b_valid_q && !aw_hold_valid_q;
    assign s_axi_wready_o =
        reset_n_i && !b_valid_q &&
        ((!tx_active_q && !w_hold_valid_q) ||
         (tx_active_q && !tx_submit_q && !tx_w_done_q &&
          (!w_hold_valid_q ||
           (m_axi_wready_i && (tx_pass_beats_left_q > 9'd1)))));

    assign s_axi_bid_o = b_id_q;
    assign s_axi_bresp_o = b_resp_q;
    assign s_axi_bvalid_o = b_valid_q;

    assign m_axi_awid_o = aw_hold_id_q;
    assign m_axi_awaddr_o = tx_submit_q ? CMD_FIFO_ADDR : aw_hold_addr_q;
    assign m_axi_awlen_o = tx_submit_q ? 8'd1 : aw_hold_len_q;
    assign m_axi_awsize_o = tx_submit_q ? 3'd3 : aw_hold_size_q;
    assign m_axi_awburst_o =
        tx_submit_q ? AXI_BURST_FIXED : aw_hold_burst_q;
    assign m_axi_awlock_o = tx_submit_q ? 1'b0 : aw_hold_lock_q;
    assign m_axi_awcache_o = aw_hold_cache_q;
    assign m_axi_awprot_o = aw_hold_prot_q;
    assign m_axi_awqos_o = aw_hold_qos_q;
    assign m_axi_awvalid_o = tx_active_q && !tx_aw_done_q;

    assign m_axi_wdata_o = tx_submit_q ?
        (tx_submit_beat_q ? command_word1_q : command_word0_q) :
        w_hold_data_q;
    assign m_axi_wstrb_o = tx_submit_q ? 8'hff : w_hold_strb_q;
    assign m_axi_wlast_o = tx_submit_q ? tx_submit_beat_q : w_hold_last_q;
    assign m_axi_wvalid_o =
        tx_active_q && !tx_w_done_q &&
        (tx_submit_q || w_hold_valid_q);

    assign m_axi_bready_o =
        tx_active_q && tx_aw_done_q && tx_w_done_q && !b_valid_q;

    always_ff @(posedge clk_i or negedge reset_n_i) begin
        if (!reset_n_i) begin
            aw_hold_valid_q <= 1'b0;
            aw_hold_id_q <= '0;
            aw_hold_addr_q <= '0;
            aw_hold_len_q <= '0;
            aw_hold_size_q <= '0;
            aw_hold_burst_q <= '0;
            aw_hold_lock_q <= 1'b0;
            aw_hold_cache_q <= '0;
            aw_hold_prot_q <= '0;
            aw_hold_qos_q <= '0;
            w_hold_valid_q <= 1'b0;
            w_hold_data_q <= '0;
            w_hold_strb_q <= '0;
            w_hold_last_q <= 1'b0;
            command_word0_q <= '0;
            command_word1_q <= '0;
            command_byte_valid_q <= '0;
            tx_active_q <= 1'b0;
            tx_submit_q <= 1'b0;
            tx_aw_done_q <= 1'b0;
            tx_w_done_q <= 1'b0;
            tx_submit_beat_q <= 1'b0;
            tx_pass_beats_left_q <= '0;
            b_valid_q <= 1'b0;
            b_id_q <= '0;
            b_resp_q <= AXI_RESP_OKAY;
        end else begin
            if (b_valid_q && s_axi_bready_i) begin
                b_valid_q <= 1'b0;
            end

            if (s_axi_awvalid_i && s_axi_awready_o) begin
                aw_hold_valid_q <= 1'b1;
                aw_hold_id_q <= s_axi_awid_i;
                aw_hold_addr_q <= s_axi_awaddr_i;
                aw_hold_len_q <= s_axi_awlen_i;
                aw_hold_size_q <= s_axi_awsize_i;
                aw_hold_burst_q <= s_axi_awburst_i;
                aw_hold_lock_q <= s_axi_awlock_i;
                aw_hold_cache_q <= s_axi_awcache_i;
                aw_hold_prot_q <= s_axi_awprot_i;
                aw_hold_qos_q <= s_axi_awqos_i;
            end

            if (upstream_w_take_w) begin
                w_hold_valid_q <= 1'b1;
                w_hold_data_q <= s_axi_wdata_i;
                w_hold_strb_q <= s_axi_wstrb_i;
                w_hold_last_q <= s_axi_wlast_i;
            end

            if (captured_request_w) begin
                aw_hold_valid_q <= 1'b0;
                if (alias_address_w && alias_format_w) begin
                    w_hold_valid_q <= 1'b0;
                    unique case (aw_hold_addr_q)
                        ALIAS_WORD0_ADDR: begin
                            for (int byte_index = 0;
                                 byte_index < 8; byte_index++) begin
                                if (w_hold_strb_q[byte_index]) begin
                                    command_word0_q[byte_index*8 +: 8] <=
                                        w_hold_data_q[byte_index*8 +: 8];
                                    command_byte_valid_q[byte_index] <= 1'b1;
                                end
                            end
                            b_valid_q <= 1'b1;
                            b_id_q <= aw_hold_id_q;
                            b_resp_q <= AXI_RESP_OKAY;
                        end

                        ALIAS_WORD1_ADDR: begin
                            for (int byte_index = 0;
                                 byte_index < 8; byte_index++) begin
                                if (w_hold_strb_q[byte_index]) begin
                                    command_word1_q[byte_index*8 +: 8] <=
                                        w_hold_data_q[byte_index*8 +: 8];
                                    command_byte_valid_q[byte_index + 8] <= 1'b1;
                                end
                            end
                            b_valid_q <= 1'b1;
                            b_id_q <= aw_hold_id_q;
                            b_resp_q <= AXI_RESP_OKAY;
                        end

                        ALIAS_SUBMIT_ADDR: begin
                            if (submit_encoding_valid_w &&
                                (&command_byte_valid_q)) begin
                                tx_active_q <= 1'b1;
                                tx_submit_q <= 1'b1;
                                tx_aw_done_q <= 1'b0;
                                tx_w_done_q <= 1'b0;
                                tx_submit_beat_q <= 1'b0;
                                tx_pass_beats_left_q <= '0;
                            end else begin
                                b_valid_q <= 1'b1;
                                b_id_q <= aw_hold_id_q;
                                b_resp_q <= AXI_RESP_SLVERR;
                            end
                        end

                        default: begin
                            if (clear_encoding_valid_w) begin
                                command_byte_valid_q <= '0;
                                b_resp_q <= AXI_RESP_OKAY;
                            end else begin
                                b_resp_q <= AXI_RESP_SLVERR;
                            end
                            b_valid_q <= 1'b1;
                            b_id_q <= aw_hold_id_q;
                        end
                    endcase
                end else begin
                    tx_active_q <= 1'b1;
                    tx_submit_q <= 1'b0;
                    tx_aw_done_q <= 1'b0;
                    tx_w_done_q <= 1'b0;
                    tx_submit_beat_q <= 1'b0;
                    tx_pass_beats_left_q <=
                        {1'b0, aw_hold_len_q} + 9'd1;
                end
            end

            if (m_axi_awvalid_o && m_axi_awready_i) begin
                tx_aw_done_q <= 1'b1;
            end

            if (downstream_w_take_w) begin
                if (tx_submit_q) begin
                    if (tx_submit_beat_q) begin
                        tx_w_done_q <= 1'b1;
                    end else begin
                        tx_submit_beat_q <= 1'b1;
                    end
                end else if (tx_pass_beats_left_q == 9'd1) begin
                    tx_pass_beats_left_q <= '0;
                    tx_w_done_q <= 1'b1;
                    w_hold_valid_q <= 1'b0;
                end else begin
                    tx_pass_beats_left_q <= tx_pass_beats_left_q - 9'd1;
                    if (!upstream_w_take_w) begin
                        w_hold_valid_q <= 1'b0;
                    end
                end
            end

            if (m_axi_bvalid_i && m_axi_bready_o) begin
                tx_active_q <= 1'b0;
                b_valid_q <= 1'b1;
                b_id_q <= m_axi_bid_i;
                b_resp_q <= m_axi_bresp_i;
                if (tx_submit_q && (m_axi_bresp_i == AXI_RESP_OKAY)) begin
                    command_byte_valid_q <= '0;
                end
            end
        end
    end

endmodule
