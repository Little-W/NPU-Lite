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

// ICache 控制器包含地址处理、两个 FIFO、命中选择、失效扫描和替换状态
// 数据 BRAM 与标签有效位 BRAM 由缓存顶层直接实例化
module axi_lite_ro_cache_ctrl #(
    parameter int CACHE_WAYS = 1,
    parameter int CACHE_ENTRIES = 64,
    parameter int OUTSTANDING_DEPTH = 2,
    parameter int C_AXI_DATA_WIDTH = 32,
    parameter int C_AXI_ADDR_WIDTH = 32,
    parameter int CACHE_ADDR_WIDTH = 18,
    parameter logic [C_AXI_ADDR_WIDTH-1:0] CACHE_BASE_ADDR = '0
) (
    input wire clk,
    input wire rst_n,
    input wire invalidate_i,

    input  wire [C_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire [2:0] S_AXI_ARPROT,
    input  wire S_AXI_ARVALID,
    output wire S_AXI_ARREADY,
    output wire [C_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0] S_AXI_RRESP,
    output wire S_AXI_RVALID,
    input  wire S_AXI_RREADY,

    output wire [C_AXI_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [2:0] M_AXI_ARPROT,
    output wire M_AXI_ARVALID,
    input  wire M_AXI_ARREADY,
    input  wire [C_AXI_DATA_WIDTH-1:0] M_AXI_RDATA,
    input  wire [1:0] M_AXI_RRESP,
    input  wire M_AXI_RVALID,
    output wire M_AXI_RREADY,

    output wire cache_read_enable_o,
    output wire [$clog2(CACHE_ENTRIES/CACHE_WAYS)-1:0] cache_read_index_o,
    input  wire [CACHE_WAYS*C_AXI_DATA_WIDTH-1:0] cache_read_data_i,
    input  wire [CACHE_WAYS*(CACHE_ADDR_WIDTH-$clog2(C_AXI_DATA_WIDTH/8)-$clog2(CACHE_ENTRIES/CACHE_WAYS))-1:0] cache_read_tags_i,
    input  wire [CACHE_WAYS-1:0] cache_read_valids_i,
    output wire tag_clear_enable_o,
    output wire [$clog2(CACHE_ENTRIES/CACHE_WAYS)-1:0] tag_clear_index_o,
    output wire cache_fill_enable_o,
    output wire [$clog2(CACHE_ENTRIES/CACHE_WAYS)-1:0] cache_fill_index_o,
    output wire [(CACHE_ADDR_WIDTH-$clog2(C_AXI_DATA_WIDTH/8)-$clog2(CACHE_ENTRIES/CACHE_WAYS))-1:0] cache_fill_tag_o,
    output wire [((CACHE_WAYS > 1) ? $clog2(CACHE_WAYS) : 1)-1:0] cache_fill_way_o
);
    localparam int BYTE_LANES = C_AXI_DATA_WIDTH / 8;
    localparam int BYTE_BITS = $clog2(BYTE_LANES);
    localparam int SET_COUNT = CACHE_ENTRIES / CACHE_WAYS;
    localparam int INDEX_WIDTH = $clog2(SET_COUNT);
    localparam int TAG_WIDTH = CACHE_ADDR_WIDTH - BYTE_BITS - INDEX_WIDTH;
    localparam int WAY_INDEX_WIDTH =
        (CACHE_WAYS > 1) ? $clog2(CACHE_WAYS) : 1;
    localparam int RESPONSE_INDEX_WIDTH =
        (OUTSTANDING_DEPTH > 1) ? $clog2(OUTSTANDING_DEPTH) : 1;
    localparam int AR_WIDTH = C_AXI_ADDR_WIDTH + 3;

    wire [AR_WIDTH-1:0] request_in = {S_AXI_ARADDR, S_AXI_ARPROT};
    logic [AR_WIDTH-1:0] request_q;
    logic request_valid_q;
    wire request_valid = request_valid_q || S_AXI_ARVALID;
    wire [AR_WIDTH-1:0] request_head =
        request_valid_q ? request_q : request_in;
    wire [C_AXI_ADDR_WIDTH-1:0] request_addr =
        request_head[AR_WIDTH-1:3];
    wire request_cacheable =
        request_addr[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH] ==
        CACHE_BASE_ADDR[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH];
    wire [INDEX_WIDTH-1:0] request_index =
        request_addr[BYTE_BITS+INDEX_WIDTH-1:BYTE_BITS];
    wire [TAG_WIDTH-1:0] request_tag =
        request_addr[CACHE_ADDR_WIDTH-1:BYTE_BITS+INDEX_WIDTH];
    assign S_AXI_ARREADY = !request_valid_q;
    wire request_push = S_AXI_ARVALID && S_AXI_ARREADY;

    logic tag_clear_active_q;
    logic tag_clear_guard_q;
    logic [INDEX_WIDTH-1:0] tag_clear_index_q;
    wire cache_operational = !tag_clear_active_q && !tag_clear_guard_q &&
                             !invalidate_i;
    assign tag_clear_enable_o = tag_clear_active_q;
    assign tag_clear_index_o = tag_clear_index_q;

    // 两路配置使用独立 BRAM 保存每组下一次被替换的路编号
    (* ram_style = "block" *)
    logic replacement_way_mem_q [0:SET_COUNT-1];
    logic probe_pending_q;
    logic [AR_WIDTH-1:0] probe_ar_q;
    logic probe_addr_cacheable_q;
    logic probe_fill_allowed_q;
    logic [INDEX_WIDTH-1:0] probe_index_q;
    logic [TAG_WIDTH-1:0] probe_tag_q;
    logic probe_replacement_way_q;
    logic [RESPONSE_INDEX_WIDTH-1:0] probe_response_index_q;
    logic probe_response_is_head_q;
    // Tag/valid are captured at request issue, while the corresponding data
    // word returns from the synchronous data BRAM one clock later.
    logic [CACHE_WAYS-1:0] probe_tag_match_q;
    logic [CACHE_WAYS-1:0] probe_read_valids_q;
    logic probe_hit;
    logic [WAY_INDEX_WIDTH-1:0] probe_hit_way;
    logic [WAY_INDEX_WIDTH-1:0] probe_fill_way;
    logic probe_invalid_found;
    logic [CACHE_WAYS-1:0] probe_hit_vec;
    logic [C_AXI_DATA_WIDTH-1:0] probe_hit_data;
    always_comb begin
        probe_hit = 1'b0;
        probe_hit_way = '0;
        probe_fill_way = (CACHE_WAYS == 1) ? '0 :
            WAY_INDEX_WIDTH'(probe_replacement_way_q);
        probe_invalid_found = 1'b0;
        probe_hit_vec = '0;
        probe_hit_data = cache_read_data_i[0 +: C_AXI_DATA_WIDTH];
        for (int way = 0; way < CACHE_WAYS; way = way + 1) begin
            if (!probe_invalid_found && !probe_read_valids_q[way]) begin
                probe_fill_way = WAY_INDEX_WIDTH'(way);
                probe_invalid_found = 1'b1;
            end
            if (probe_fill_allowed_q &&
                probe_read_valids_q[way] && probe_tag_match_q[way]) begin
                probe_hit_vec[way] = 1'b1;
                probe_hit_way = WAY_INDEX_WIDTH'(way);
                probe_hit_data =
                    cache_read_data_i[way*C_AXI_DATA_WIDTH +:
                                      C_AXI_DATA_WIDTH];
            end
        end
        probe_hit = |probe_hit_vec;
    end

    wire miss_fifo_empty;
    wire miss_fifo_enqueue_ready;
    wire miss_fifo_response_valid;
    wire miss_head_cacheable;
    wire [INDEX_WIDTH-1:0] miss_head_index;
    wire [TAG_WIDTH-1:0] miss_head_tag;
    wire [WAY_INDEX_WIDTH-1:0] miss_head_way;
    wire miss_head_invalidated;
    wire [RESPONSE_INDEX_WIDTH-1:0] miss_head_response_index;
    wire miss_response;

    wire response_allocate_ready;
    wire [RESPONSE_INDEX_WIDTH-1:0] response_allocate_index;
    wire response_allocate_is_head;
    wire response_head_valid;
    wire response_head_allocated;
    wire [RESPONSE_INDEX_WIDTH-1:0] response_head_index;
    wire [C_AXI_DATA_WIDTH-1:0] response_head_data;
    wire [1:0] response_head_resp;
    logic hit_deferred_valid_q;
    logic [RESPONSE_INDEX_WIDTH-1:0] hit_deferred_index_q;
    logic [C_AXI_DATA_WIDTH-1:0] hit_deferred_data_q;

    wire miss_start = probe_pending_q && !probe_hit &&
                      miss_fifo_enqueue_ready;
    wire probe_complete = probe_pending_q &&
                          (probe_hit || miss_fifo_enqueue_ready);
    wire probe_ready = !probe_pending_q || probe_complete;
    wire request_accept = request_valid && probe_ready &&
                          response_allocate_ready &&
                          !hit_deferred_valid_q;
    wire request_pop = request_accept;

    axi_lite_cache_outstanding_fifo #(
        .DEPTH               (OUTSTANDING_DEPTH),
        .AR_WIDTH            (AR_WIDTH),
        .INDEX_WIDTH         (INDEX_WIDTH),
        .TAG_WIDTH           (TAG_WIDTH),
        .WAY_INDEX_WIDTH     (WAY_INDEX_WIDTH),
        .RESPONSE_INDEX_WIDTH(RESPONSE_INDEX_WIDTH)
    ) u_miss_fifo (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .invalidate_i              (invalidate_i),
        .enqueue_valid_i           (miss_start),
        .enqueue_ready_o           (miss_fifo_enqueue_ready),
        .enqueue_ar_i              (probe_ar_q),
        .enqueue_cacheable_i       (probe_fill_allowed_q),
        .enqueue_index_i           (probe_index_q),
        .enqueue_tag_i             (probe_tag_q),
        .enqueue_way_i             (probe_fill_way),
        .enqueue_response_index_i  (probe_response_index_q),
        .empty_o                   (miss_fifo_empty),
        .issue_ar_o                ({M_AXI_ARADDR, M_AXI_ARPROT}),
        .issue_valid_o             (M_AXI_ARVALID),
        .issue_ready_i             (M_AXI_ARREADY),
        .response_valid_o          (miss_fifo_response_valid),
        .response_pop_i            (miss_response),
        .response_ar_o             (),
        .response_cacheable_o      (miss_head_cacheable),
        .response_index_o          (miss_head_index),
        .response_tag_o            (miss_head_tag),
        .response_way_o            (miss_head_way),
        .response_invalidated_o    (miss_head_invalidated),
        .response_index_id_o       (miss_head_response_index)
    );

    assign cache_fill_enable_o = miss_response && miss_head_cacheable &&
                                 !miss_head_invalidated &&
                                 cache_operational &&
                                 (M_AXI_RRESP == 2'b00);
    assign cache_fill_index_o = miss_head_index;
    assign cache_fill_tag_o = miss_head_tag;
    assign cache_fill_way_o = miss_head_way;

    wire hit_direct_valid = probe_pending_q && probe_hit &&
                            !response_head_valid &&
                            probe_response_is_head_q;
    wire miss_direct_valid = M_AXI_RVALID && miss_fifo_response_valid &&
                             response_head_allocated &&
                             !response_head_valid &&
                             (miss_head_response_index ==
                              response_head_index);
    wire response_pop = S_AXI_RVALID && S_AXI_RREADY;
    wire hit_direct_pop = hit_direct_valid && S_AXI_RREADY;
    wire miss_direct_pop = miss_direct_valid && S_AXI_RREADY;
    wire hit_capture = probe_pending_q && probe_hit && !hit_direct_pop;
    assign M_AXI_RREADY = miss_fifo_response_valid;
    assign miss_response = M_AXI_RVALID && M_AXI_RREADY;
    wire miss_response_capture = miss_response && !miss_direct_pop;
    wire hit_collision = hit_capture && miss_response_capture;
    wire hit_deferred_write = hit_deferred_valid_q &&
                              !miss_response_capture;
    wire hit_current_write = hit_capture && !miss_response_capture &&
                             !hit_deferred_valid_q;
    wire response_hit_write_valid = hit_deferred_write ||
                                    hit_current_write;
    wire [RESPONSE_INDEX_WIDTH-1:0] response_hit_write_index =
        hit_deferred_valid_q ? hit_deferred_index_q :
        probe_response_index_q;
    wire [C_AXI_DATA_WIDTH-1:0] response_hit_write_data =
        hit_deferred_valid_q ? hit_deferred_data_q : probe_hit_data;

    axi_lite_cache_response_fifo #(
        .DEPTH      (OUTSTANDING_DEPTH),
        .DATA_WIDTH (C_AXI_DATA_WIDTH),
        .INDEX_WIDTH(RESPONSE_INDEX_WIDTH)
    ) u_response_fifo (
        .clk                (clk),
        .rst_n              (rst_n),
        .allocate_valid_i   (request_accept),
        .allocate_ready_o   (response_allocate_ready),
        .allocate_index_o   (response_allocate_index),
        .allocate_is_head_o (response_allocate_is_head),
        .hit_write_valid_i  (response_hit_write_valid),
        .hit_write_index_i  (response_hit_write_index),
        .hit_write_data_i   (response_hit_write_data),
        .hit_write_resp_i   (2'b00),
        .miss_write_valid_i (miss_response_capture),
        .miss_write_index_i (miss_head_response_index),
        .miss_write_data_i  (M_AXI_RDATA),
        .miss_write_resp_i  (M_AXI_RRESP),
        .head_valid_o       (response_head_valid),
        .head_allocated_o   (response_head_allocated),
        .head_index_o       (response_head_index),
        .head_data_o        (response_head_data),
        .head_resp_o        (response_head_resp),
        .head_pop_i         (response_pop)
    );

    assign cache_read_enable_o = 1'b1;
    assign cache_read_index_o = request_index;
    assign S_AXI_RDATA = response_head_valid ? response_head_data :
                         hit_direct_valid ? probe_hit_data : M_AXI_RDATA;
    assign S_AXI_RRESP = response_head_valid ? response_head_resp :
                         miss_direct_valid ? M_AXI_RRESP : 2'b00;
    assign S_AXI_RVALID = response_head_valid || hit_direct_valid ||
                          miss_direct_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hit_deferred_valid_q <= 1'b0;
            hit_deferred_index_q <= '0;
            hit_deferred_data_q <= '0;
        end else begin
            if (hit_deferred_write) begin
                hit_deferred_valid_q <= 1'b0;
            end
            if (hit_collision) begin
                hit_deferred_valid_q <= 1'b1;
                hit_deferred_index_q <= probe_response_index_q;
                hit_deferred_data_q <= probe_hit_data;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tag_clear_active_q <= 1'b1;
            tag_clear_guard_q <= 1'b1;
            tag_clear_index_q <= '0;
        end else if (invalidate_i) begin
            tag_clear_active_q <= 1'b1;
            tag_clear_guard_q <= 1'b1;
            tag_clear_index_q <= '0;
        end else begin
            tag_clear_guard_q <= tag_clear_active_q;
            if (tag_clear_active_q) begin
                if (&tag_clear_index_q) begin
                    tag_clear_active_q <= 1'b0;
                    tag_clear_index_q <= '0;
                end else begin
                    tag_clear_index_q <= tag_clear_index_q + INDEX_WIDTH'(1);
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            probe_pending_q <= 1'b0;
            probe_ar_q <= '0;
            probe_addr_cacheable_q <= 1'b0;
            probe_fill_allowed_q <= 1'b0;
            probe_index_q <= '0;
            probe_tag_q <= '0;
            probe_replacement_way_q <= 1'b0;
            probe_response_index_q <= '0;
            probe_response_is_head_q <= 1'b0;
            probe_tag_match_q <= '0;
            probe_read_valids_q <= '0;
        end else begin
            if (invalidate_i) begin
                probe_fill_allowed_q <= 1'b0;
            end
            unique case ({request_accept, probe_complete})
                2'b10: probe_pending_q <= 1'b1;
                2'b01: probe_pending_q <= 1'b0;
                default: begin
                end
            endcase
            if (request_accept) begin
                probe_ar_q <= request_head;
                probe_addr_cacheable_q <= request_cacheable;
                probe_fill_allowed_q <= request_cacheable &&
                                        cache_operational;
                probe_index_q <= request_index;
                probe_tag_q <= request_tag;
                probe_replacement_way_q <= replacement_way_mem_q[request_index];
                probe_response_index_q <= response_allocate_index;
                probe_response_is_head_q <= response_allocate_is_head;
                for (int way = 0; way < CACHE_WAYS; way = way + 1) begin
                    probe_tag_match_q[way] <=
                        cache_read_tags_i[way*TAG_WIDTH +: TAG_WIDTH] ==
                        request_tag;
                end
                probe_read_valids_q <= cache_read_valids_i;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            request_q <= '0;
            request_valid_q <= 1'b0;
        end else begin
            if (request_valid_q && request_pop) begin
                request_valid_q <= 1'b0;
            end else if (request_push && !request_pop) begin
                request_q <= request_in;
                request_valid_q <= 1'b1;
            end
        end
    end

    wire replacement_write = (CACHE_WAYS == 2) &&
                             ((probe_pending_q && probe_hit) ||
                              cache_fill_enable_o);
    wire [INDEX_WIDTH-1:0] replacement_write_index =
        cache_fill_enable_o ? miss_head_index : probe_index_q;
    wire [WAY_INDEX_WIDTH-1:0] replacement_access_way =
        cache_fill_enable_o ? miss_head_way : probe_hit_way;
    always_ff @(posedge clk) begin
        if (replacement_write) begin
            replacement_way_mem_q[replacement_write_index] <=
                replacement_access_way[0] ^ 1'b1;
        end
    end

`ifdef ALKAID_CACHE_STATS
    longint unsigned cache_stats_request_count;
    longint unsigned cache_stats_hit_count;
    longint unsigned cache_stats_miss_count;
    longint unsigned cache_stats_bypass_count;
    longint unsigned cache_stats_replacement_count;
    longint unsigned cache_stats_seq1_miss_count;
    longint unsigned cache_stats_chain_count;
    logic cache_stats_prev_miss_valid_q;
    logic [C_AXI_ADDR_WIDTH-1:0] cache_stats_prev_miss_addr_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cache_stats_request_count <= '0;
            cache_stats_hit_count <= '0;
            cache_stats_miss_count <= '0;
            cache_stats_bypass_count <= '0;
            cache_stats_replacement_count <= '0;
            cache_stats_seq1_miss_count <= '0;
            cache_stats_chain_count <= '0;
            cache_stats_prev_miss_valid_q <= 1'b0;
            cache_stats_prev_miss_addr_q <= '0;
        end else if (probe_complete) begin
            if (probe_addr_cacheable_q) begin
                cache_stats_request_count <= cache_stats_request_count + 1;
                if (probe_hit) begin
                    cache_stats_hit_count <= cache_stats_hit_count + 1;
                end else begin
                    cache_stats_miss_count <= cache_stats_miss_count + 1;
                    if (!probe_invalid_found) begin
                        cache_stats_replacement_count <=
                            cache_stats_replacement_count + 1;
                    end
                    if (cache_stats_prev_miss_valid_q &&
                        (probe_ar_q[AR_WIDTH-1:3] ==
                         cache_stats_prev_miss_addr_q +
                         C_AXI_ADDR_WIDTH'(BYTE_LANES))) begin
                        cache_stats_seq1_miss_count <=
                            cache_stats_seq1_miss_count + 1;
                    end
                    cache_stats_prev_miss_valid_q <= 1'b1;
                    cache_stats_prev_miss_addr_q <= probe_ar_q[AR_WIDTH-1:3];
                end
            end else begin
                cache_stats_bypass_count <= cache_stats_bypass_count + 1;
            end
            if (miss_start && !miss_fifo_empty) begin
                cache_stats_chain_count <= cache_stats_chain_count + 1;
            end
        end
    end

    final begin
        $display("CACHE_STATS: ways=%0d entries=%0d requests=%0d hits=%0d miss=%0d bypass=%0d replace=%0d seq1=%0d chain=%0d",
                 CACHE_WAYS, CACHE_ENTRIES,
                 cache_stats_request_count, cache_stats_hit_count,
                 cache_stats_miss_count, cache_stats_bypass_count,
                 cache_stats_replacement_count,
                 cache_stats_seq1_miss_count,
                 cache_stats_chain_count);
    end
`endif

`ifndef SYNTHESIS
    initial begin
        if (((CACHE_WAYS != 1) && (CACHE_WAYS != 2)) ||
            C_AXI_DATA_WIDTH < 8 ||
            (C_AXI_DATA_WIDTH & (C_AXI_DATA_WIDTH - 1)) != 0 ||
            CACHE_ENTRIES < 2 ||
            ((CACHE_ENTRIES & (CACHE_ENTRIES - 1)) != 0) ||
            CACHE_ENTRIES > 8192 ||
            CACHE_ENTRIES < (2 * CACHE_WAYS) ||
            (CACHE_ENTRIES % CACHE_WAYS) != 0 ||
            OUTSTANDING_DEPTH < 1 || OUTSTANDING_DEPTH > 4 ||
            CACHE_ADDR_WIDTH >= C_AXI_ADDR_WIDTH || TAG_WIDTH < 1) begin
            $fatal(1, "Unsupported read-cache geometry");
        end
    end

    always_ff @(posedge clk) begin
        if (rst_n) begin
            assert (!(miss_response && !miss_fifo_response_valid));
        end
    end
`endif
endmodule
