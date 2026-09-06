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

// DCache 控制器包含读写地址处理、两个 FIFO、命中选择、失效扫描和替换状态
// 数据 BRAM 与标签有效位 BRAM 由缓存顶层直接实例化
module axi_lite_rw_cache_ctrl #(
    parameter int CACHE_WAYS = 1,
    parameter int CACHE_ENTRIES = 64,
    parameter int OUTSTANDING_DEPTH = 2,
    parameter bit ENABLE_PREFETCH = 1'b0,
    parameter int C_AXI_DATA_WIDTH = 32,
    parameter int C_AXI_ADDR_WIDTH = 32,
    parameter int CACHE_ADDR_WIDTH = 18,
    parameter logic [C_AXI_ADDR_WIDTH-1:0] CACHE_BASE_ADDR = '0
) (
    input wire clk,
    input wire rst_n,
    input wire invalidate_i,

    input  wire [C_AXI_ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input  wire [2:0] S_AXI_AWPROT,
    input  wire S_AXI_AWVALID,
    output wire S_AXI_AWREADY,
    input  wire [C_AXI_DATA_WIDTH-1:0] S_AXI_WDATA,
    input  wire [(C_AXI_DATA_WIDTH/8)-1:0] S_AXI_WSTRB,
    input  wire S_AXI_WVALID,
    output wire S_AXI_WREADY,
    output wire [1:0] S_AXI_BRESP,
    output wire S_AXI_BVALID,
    input  wire S_AXI_BREADY,
    input  wire [C_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire [2:0] S_AXI_ARPROT,
    input  wire S_AXI_ARVALID,
    output wire S_AXI_ARREADY,
    output wire [C_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0] S_AXI_RRESP,
    output wire S_AXI_RVALID,
    input  wire S_AXI_RREADY,

    output wire [C_AXI_ADDR_WIDTH-1:0] M_AXI_AWADDR,
    output wire [2:0] M_AXI_AWPROT,
    output wire M_AXI_AWVALID,
    input  wire M_AXI_AWREADY,
    output wire [C_AXI_DATA_WIDTH-1:0] M_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] M_AXI_WSTRB,
    output wire M_AXI_WVALID,
    input  wire M_AXI_WREADY,
    input  wire [1:0] M_AXI_BRESP,
    input  wire M_AXI_BVALID,
    output wire M_AXI_BREADY,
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
    output wire write_probe_enable_o,
    output wire [$clog2(CACHE_ENTRIES/CACHE_WAYS)-1:0] write_probe_index_o,
    input  wire [CACHE_WAYS*(CACHE_ADDR_WIDTH-$clog2(C_AXI_DATA_WIDTH/8)-$clog2(CACHE_ENTRIES/CACHE_WAYS))-1:0] write_probe_tags_i,
    input  wire [CACHE_WAYS-1:0] write_probe_valids_i,
    output wire tag_clear_enable_o,
    output wire [$clog2(CACHE_ENTRIES/CACHE_WAYS)-1:0] tag_clear_index_o,
    output wire tag_write_enable_o,
    output wire [$clog2(CACHE_ENTRIES/CACHE_WAYS)-1:0] tag_write_index_o,
    output wire [(CACHE_ADDR_WIDTH-$clog2(C_AXI_DATA_WIDTH/8)-$clog2(CACHE_ENTRIES/CACHE_WAYS))-1:0] tag_write_tag_o,
    output wire [((CACHE_WAYS > 1) ? $clog2(CACHE_WAYS) : 1)-1:0] tag_write_way_o,
    output wire data_write_enable_o,
    output wire [$clog2(CACHE_ENTRIES/CACHE_WAYS)-1:0] data_write_index_o,
    output wire [((CACHE_WAYS > 1) ? $clog2(CACHE_WAYS) : 1)-1:0] data_write_way_o,
    output wire [C_AXI_DATA_WIDTH-1:0] data_write_data_o,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] data_write_strb_o
);
    localparam int BYTE_LANES = C_AXI_DATA_WIDTH / 8;
    localparam int BYTE_BITS = $clog2(BYTE_LANES);
    localparam int SET_COUNT = CACHE_ENTRIES / CACHE_WAYS;
    localparam int INDEX_WIDTH = $clog2(SET_COUNT);
    localparam int TAG_WIDTH = CACHE_ADDR_WIDTH - BYTE_BITS - INDEX_WIDTH;
    localparam int AR_WIDTH = C_AXI_ADDR_WIDTH + 3;
    localparam int REQUEST_PTR_WIDTH =
        (OUTSTANDING_DEPTH > 1) ? $clog2(OUTSTANDING_DEPTH) : 1;
    localparam int REQUEST_COUNT_WIDTH = $clog2(OUTSTANDING_DEPTH + 1);
    localparam int WAY_INDEX_WIDTH =
        (CACHE_WAYS > 1) ? $clog2(CACHE_WAYS) : 1;
    localparam int RESPONSE_INDEX_WIDTH =
        (OUTSTANDING_DEPTH > 1) ? $clog2(OUTSTANDING_DEPTH) : 1;

    function automatic [REQUEST_PTR_WIDTH-1:0] next_request_ptr(
        input logic [REQUEST_PTR_WIDTH-1:0] ptr
    );
        if ((OUTSTANDING_DEPTH == 1) ||
            (ptr == REQUEST_PTR_WIDTH'(OUTSTANDING_DEPTH - 1))) begin
            next_request_ptr = '0;
        end else begin
            next_request_ptr = ptr + REQUEST_PTR_WIDTH'(1);
        end
    endfunction

    logic tag_clear_active_q;
    logic tag_clear_guard_q;
    logic [INDEX_WIDTH-1:0] tag_clear_index_q;
    wire cache_operational = !tag_clear_active_q && !tag_clear_guard_q &&
                             !invalidate_i;
    assign tag_clear_enable_o = tag_clear_active_q;
    assign tag_clear_index_o = tag_clear_index_q;

    wire [AR_WIDTH-1:0] request_in = {S_AXI_ARADDR, S_AXI_ARPROT};
    logic [AR_WIDTH-1:0] request_fifo_q [0:OUTSTANDING_DEPTH-1];
    logic [REQUEST_PTR_WIDTH-1:0] request_read_ptr_q;
    logic [REQUEST_PTR_WIDTH-1:0] request_write_ptr_q;
    logic [REQUEST_COUNT_WIDTH-1:0] request_count_q;
    wire request_valid = (request_count_q != '0) || S_AXI_ARVALID;
    wire [AR_WIDTH-1:0] request_head = (request_count_q != '0) ?
        request_fifo_q[request_read_ptr_q] : request_in;
    wire [C_AXI_ADDR_WIDTH-1:0] request_addr =
        request_head[AR_WIDTH-1:3];
    wire request_cacheable =
        request_addr[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH] ==
        CACHE_BASE_ADDR[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH];
    wire [INDEX_WIDTH-1:0] request_index =
        request_addr[BYTE_BITS+INDEX_WIDTH-1:BYTE_BITS];
    wire [TAG_WIDTH-1:0] request_tag =
        request_addr[CACHE_ADDR_WIDTH-1:BYTE_BITS+INDEX_WIDTH];
    assign S_AXI_ARREADY = request_count_q !=
                           REQUEST_COUNT_WIDTH'(OUTSTANDING_DEPTH);
    wire request_push = S_AXI_ARVALID && S_AXI_ARREADY;

    logic [C_AXI_ADDR_WIDTH-1:0] aw_addr_q;
    logic [2:0] aw_prot_q;
    logic [C_AXI_DATA_WIDTH-1:0] w_data_q;
    logic [BYTE_LANES-1:0] w_strb_q;
    logic aw_info_valid_q;
    logic w_info_valid_q;
    logic aw_issued_q;
    logic w_issued_q;
    logic write_cache_checked_q;
    logic write_cache_update_allowed_q;
    logic [WAY_INDEX_WIDTH-1:0] write_cache_way_q;
    logic write_probe_pending_q;
    logic write_probe_allowed_q;
    logic write_commit_pending_q;

    wire [C_AXI_ADDR_WIDTH-1:0] write_addr = aw_addr_q;
    wire write_cacheable =
        write_addr[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH] ==
        CACHE_BASE_ADDR[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH];
    wire [INDEX_WIDTH-1:0] write_index =
        write_addr[BYTE_BITS+INDEX_WIDTH-1:BYTE_BITS];
    wire [TAG_WIDTH-1:0] write_tag =
        write_addr[CACHE_ADDR_WIDTH-1:BYTE_BITS+INDEX_WIDTH];

    assign S_AXI_AWREADY = !aw_info_valid_q;
    assign S_AXI_WREADY = !w_info_valid_q;
    wire aw_push = S_AXI_AWVALID && S_AXI_AWREADY;
    wire w_push = S_AXI_WVALID && S_AXI_WREADY;
    assign M_AXI_AWADDR = aw_addr_q;
    assign M_AXI_AWPROT = aw_prot_q;
    assign M_AXI_AWVALID = aw_info_valid_q && !aw_issued_q;
    assign M_AXI_WDATA = w_data_q;
    assign M_AXI_WSTRB = w_strb_q;
    assign M_AXI_WVALID = w_info_valid_q && !w_issued_q;
    wire aw_issue = M_AXI_AWVALID && M_AXI_AWREADY;
    wire w_issue = M_AXI_WVALID && M_AXI_WREADY;
    wire write_probe_request = aw_info_valid_q && w_info_valid_q &&
                               !write_cache_checked_q &&
                               !write_probe_pending_q;

    logic write_response_valid_q;
    logic [1:0] write_response_resp_q;
    assign S_AXI_BRESP = write_response_resp_q;
    assign S_AXI_BVALID = write_response_valid_q;
    assign M_AXI_BREADY = !write_response_valid_q &&
                          !write_commit_pending_q &&
                          (write_cache_checked_q || write_probe_pending_q) &&
                          aw_issued_q && w_issued_q;
    wire write_response = M_AXI_BVALID && M_AXI_BREADY;
    wire write_response_pop = S_AXI_BVALID && S_AXI_BREADY;

    logic replacement_way_q [0:SET_COUNT-1];
    logic read_probe_pending_q;
    logic [AR_WIDTH-1:0] read_probe_ar_q;
    logic read_probe_addr_cacheable_q;
    logic read_probe_fill_allowed_q;
    logic [INDEX_WIDTH-1:0] read_probe_index_q;
    logic [TAG_WIDTH-1:0] read_probe_tag_q;
    logic [RESPONSE_INDEX_WIDTH-1:0] read_probe_response_index_q;
    logic read_probe_response_is_head_q;
    // Capture the asynchronous LUT-RAM tag result together with the request;
    // data arrives from the BRAM on the following clock edge.
    logic [CACHE_WAYS-1:0] read_probe_tag_match_q;
    logic [CACHE_WAYS-1:0] read_probe_valids_q;
    logic read_probe_hit;
    logic [WAY_INDEX_WIDTH-1:0] read_probe_hit_way;
    logic [WAY_INDEX_WIDTH-1:0] read_probe_fill_way;
    logic read_probe_invalid_found;
    logic [CACHE_WAYS-1:0] read_probe_hit_vec;
    logic [C_AXI_DATA_WIDTH-1:0] read_probe_hit_data;
    always_comb begin
        read_probe_hit = 1'b0;
        read_probe_hit_way = '0;
        read_probe_fill_way = (CACHE_WAYS == 1) ? '0 :
            WAY_INDEX_WIDTH'(replacement_way_q[read_probe_index_q]);
        read_probe_invalid_found = 1'b0;
        read_probe_hit_vec = '0;
        read_probe_hit_data = cache_read_data_i[0 +: C_AXI_DATA_WIDTH];
        for (int way = 0; way < CACHE_WAYS; way = way + 1) begin
            if (!read_probe_invalid_found &&
                !read_probe_valids_q[way]) begin
                read_probe_fill_way = WAY_INDEX_WIDTH'(way);
                read_probe_invalid_found = 1'b1;
            end
            if (read_probe_fill_allowed_q &&
                read_probe_valids_q[way] && read_probe_tag_match_q[way]) begin
                read_probe_hit_vec[way] = 1'b1;
                read_probe_hit_way = WAY_INDEX_WIDTH'(way);
                read_probe_hit_data =
                    cache_read_data_i[way*C_AXI_DATA_WIDTH +:
                                      C_AXI_DATA_WIDTH];
            end
        end
        read_probe_hit = |read_probe_hit_vec;
    end

    logic write_hit;
    logic [WAY_INDEX_WIDTH-1:0] write_hit_way;
    logic [WAY_INDEX_WIDTH-1:0] write_fill_way;
    logic write_invalid_found;
    always_comb begin
        write_hit = 1'b0;
        write_hit_way = '0;
        write_fill_way = (CACHE_WAYS == 1) ? '0 :
            WAY_INDEX_WIDTH'(replacement_way_q[write_index]);
        write_invalid_found = 1'b0;
        for (int way = 0; way < CACHE_WAYS; way = way + 1) begin
            if (!write_invalid_found && !write_probe_valids_i[way]) begin
                write_fill_way = WAY_INDEX_WIDTH'(way);
                write_invalid_found = 1'b1;
            end
            if (write_probe_pending_q && write_probe_allowed_q &&
                write_probe_valids_i[way] &&
                (write_probe_tags_i[way*TAG_WIDTH +: TAG_WIDTH] ==
                 write_tag)) begin
                write_hit = 1'b1;
                write_hit_way = WAY_INDEX_WIDTH'(way);
            end
        end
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
    wire [AR_WIDTH-1:0] miss_head_ar;
    wire miss_response;

    // A prefetch is deliberately kept outside the demand response FIFO.
    // It is a single, low-priority AXI read: demand AR traffic wins every
    // cycle, while its R beat is consumed and used only to fill the cache.
    logic prefetch_pending_q;
    logic prefetch_issued_q;
    logic prefetch_invalidated_q;
    logic [AR_WIDTH-1:0] prefetch_ar_q;
    logic [INDEX_WIDTH-1:0] prefetch_index_q;
    logic [TAG_WIDTH-1:0] prefetch_tag_q;
    logic [WAY_INDEX_WIDTH-1:0] prefetch_way_q;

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

    logic cache_fill_pending_q;
    logic cache_fill_invalidated_q;
    logic [INDEX_WIDTH-1:0] cache_fill_index_q;
    logic [TAG_WIDTH-1:0] cache_fill_tag_q;
    logic [WAY_INDEX_WIDTH-1:0] cache_fill_way_q;
    logic [C_AXI_DATA_WIDTH-1:0] cache_fill_data_q;

    logic write_commit_update_q;
    logic [INDEX_WIDTH-1:0] write_commit_index_q;
    logic [TAG_WIDTH-1:0] write_commit_tag_q;
    logic [WAY_INDEX_WIDTH-1:0] write_commit_way_q;
    logic [C_AXI_DATA_WIDTH-1:0] write_commit_data_q;
    logic [BYTE_LANES-1:0] write_commit_strb_q;

    wire read_miss_start = read_probe_pending_q && !read_probe_hit &&
                           miss_fifo_enqueue_ready;
    wire read_probe_complete = read_probe_pending_q &&
                               (read_probe_hit ||
                                miss_fifo_enqueue_ready);
    wire read_probe_ready = !read_probe_pending_q || read_probe_complete;
    wire cache_port_ready = !cache_fill_pending_q &&
                            !write_commit_pending_q;
    wire write_probe_start = write_probe_request && cache_port_ready;
    wire request_control_ready = cache_port_ready;
    wire read_accept = request_valid && request_control_ready &&
                       read_probe_ready && response_allocate_ready &&
                       !hit_deferred_valid_q;
    wire request_pop = read_accept;

    wire [AR_WIDTH-1:0] miss_issue_ar;
    wire miss_issue_valid;
    wire miss_issue_ready;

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
        .enqueue_valid_i           (read_miss_start),
        .enqueue_ready_o           (miss_fifo_enqueue_ready),
        .enqueue_ar_i              (read_probe_ar_q),
        .enqueue_cacheable_i       (read_probe_fill_allowed_q),
        .enqueue_index_i           (read_probe_index_q),
        .enqueue_tag_i             (read_probe_tag_q),
        .enqueue_way_i             (read_probe_fill_way),
        .enqueue_response_index_i  (read_probe_response_index_q),
        .empty_o                   (miss_fifo_empty),
        .issue_ar_o                (miss_issue_ar),
        .issue_valid_o             (miss_issue_valid),
        .issue_ready_i             (miss_issue_ready),
        .response_valid_o          (miss_fifo_response_valid),
        .response_pop_i            (miss_response),
        .response_ar_o             (miss_head_ar),
        .response_cacheable_o      (miss_head_cacheable),
        .response_index_o          (miss_head_index),
        .response_tag_o            (miss_head_tag),
        .response_way_o            (miss_head_way),
        .response_invalidated_o    (miss_head_invalidated),
        .response_index_id_o       (miss_head_response_index)
    );

    // Never let speculative traffic displace a demand address handshake.
    // Wait until the previous fill has committed so a prefetch cannot contend
    // for the single cache write port with the miss that generated it.  The
    // demand FIFO must also be empty: AXI R responses follow AR order, so a
    // prefetched read may not be inserted ahead of an older demand response.
    wire prefetch_arvalid = ENABLE_PREFETCH && prefetch_pending_q &&
                            !prefetch_issued_q && !miss_issue_valid &&
                            miss_fifo_empty && !cache_fill_pending_q &&
                            cache_operational;
    wire prefetch_issue = prefetch_arvalid && M_AXI_ARREADY;
    assign M_AXI_ARVALID = miss_issue_valid || prefetch_arvalid;
    assign {M_AXI_ARADDR, M_AXI_ARPROT} = miss_issue_valid ? miss_issue_ar :
                                                  prefetch_ar_q;
    assign miss_issue_ready = M_AXI_ARREADY && !prefetch_arvalid;

    wire [C_AXI_ADDR_WIDTH-1:0] prefetch_candidate_addr =
        miss_head_ar[AR_WIDTH-1:3] + C_AXI_ADDR_WIDTH'(BYTE_LANES);
    wire prefetch_candidate_cacheable =
        prefetch_candidate_addr[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH] ==
        CACHE_BASE_ADDR[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH];
    wire [INDEX_WIDTH-1:0] prefetch_candidate_index =
        prefetch_candidate_addr[BYTE_BITS+INDEX_WIDTH-1:BYTE_BITS];
    wire [TAG_WIDTH-1:0] prefetch_candidate_tag =
        prefetch_candidate_addr[CACHE_ADDR_WIDTH-1:BYTE_BITS+INDEX_WIDTH];
    wire aw_prefetch_conflict = aw_push &&
        (S_AXI_AWADDR[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH] ==
         CACHE_BASE_ADDR[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH]) &&
        (S_AXI_AWADDR[BYTE_BITS+INDEX_WIDTH-1:BYTE_BITS] ==
         prefetch_index_q) &&
        (S_AXI_AWADDR[CACHE_ADDR_WIDTH-1:BYTE_BITS+INDEX_WIDTH] ==
         prefetch_tag_q);

    wire cache_fill_response = miss_response && miss_head_cacheable &&
                               (M_AXI_RRESP == 2'b00);
    wire prefetch_response = M_AXI_RVALID && prefetch_issued_q;
    wire prefetch_fill_response = prefetch_response && !prefetch_invalidated_q &&
                                  !aw_prefetch_conflict &&
                                  (M_AXI_RRESP == 2'b00);
    wire aw_cache_fill_conflict = aw_push &&
        (S_AXI_AWADDR[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH] ==
         CACHE_BASE_ADDR[C_AXI_ADDR_WIDTH-1:CACHE_ADDR_WIDTH]) &&
        (S_AXI_AWADDR[BYTE_BITS+INDEX_WIDTH-1:BYTE_BITS] ==
         cache_fill_index_q) &&
        (S_AXI_AWADDR[C_AXI_ADDR_WIDTH-1:BYTE_BITS+INDEX_WIDTH] ==
         cache_fill_tag_q);
    wire cache_fill = cache_fill_pending_q && !aw_cache_fill_conflict &&
                      !cache_fill_invalidated_q && cache_operational;

    wire write_commit_ready = write_commit_pending_q &&
                              !cache_fill_pending_q;
    wire write_commit = write_commit_ready && cache_operational;
    wire cache_update_commit = write_commit && write_commit_update_q;
    assign tag_write_enable_o = cache_fill || cache_update_commit;
    assign tag_write_index_o = cache_fill ? cache_fill_index_q :
                               write_commit_index_q;
    assign tag_write_tag_o = cache_fill ? cache_fill_tag_q :
                             write_commit_tag_q;
    assign tag_write_way_o = cache_fill ? cache_fill_way_q :
                             write_commit_way_q;
    assign data_write_enable_o = tag_write_enable_o;
    assign data_write_index_o = tag_write_index_o;
    assign data_write_way_o = tag_write_way_o;
    assign data_write_data_o = cache_fill ? cache_fill_data_q :
                               write_commit_data_q;
    assign data_write_strb_o = cache_fill ? {BYTE_LANES{1'b1}} :
                               write_commit_strb_q;

    wire hit_direct_valid = read_probe_pending_q && read_probe_hit &&
                            !response_head_valid &&
                            read_probe_response_is_head_q;
    wire miss_direct_valid = M_AXI_RVALID && miss_fifo_response_valid &&
                             !prefetch_issued_q &&
                             response_head_allocated &&
                             !response_head_valid &&
                             (miss_head_response_index ==
                              response_head_index);
    wire response_pop = S_AXI_RVALID && S_AXI_RREADY;
    wire hit_direct_pop = hit_direct_valid && S_AXI_RREADY;
    wire miss_direct_pop = miss_direct_valid && S_AXI_RREADY;
    wire hit_capture = read_probe_pending_q && read_probe_hit &&
                       !hit_direct_pop;
    assign M_AXI_RREADY = prefetch_issued_q ? 1'b1 :
                                             miss_fifo_response_valid;
    assign miss_response = M_AXI_RVALID && M_AXI_RREADY &&
                         !prefetch_issued_q;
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
        read_probe_response_index_q;
    wire [C_AXI_DATA_WIDTH-1:0] response_hit_write_data =
        hit_deferred_valid_q ? hit_deferred_data_q :
                               read_probe_hit_data;

    axi_lite_cache_response_fifo #(
        .DEPTH      (OUTSTANDING_DEPTH),
        .DATA_WIDTH (C_AXI_DATA_WIDTH),
        .INDEX_WIDTH(RESPONSE_INDEX_WIDTH)
    ) u_response_fifo (
        .clk                (clk),
        .rst_n              (rst_n),
        .allocate_valid_i   (read_accept),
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
    assign write_probe_enable_o = write_probe_start;
    assign write_probe_index_o = write_index;
    assign S_AXI_RDATA = response_head_valid ? response_head_data :
                         hit_direct_valid ? read_probe_hit_data : M_AXI_RDATA;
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
                hit_deferred_index_q <= read_probe_response_index_q;
                hit_deferred_data_q <= read_probe_hit_data;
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
            request_read_ptr_q <= '0;
            request_write_ptr_q <= '0;
            request_count_q <= '0;
        end else begin
            unique case ({request_push, request_pop})
                2'b10: request_count_q <= request_count_q +
                                            REQUEST_COUNT_WIDTH'(1);
                2'b01: request_count_q <= request_count_q -
                                            REQUEST_COUNT_WIDTH'(1);
                default: begin
                end
            endcase
            if (request_push &&
                !((request_count_q == '0) && request_pop)) begin
                request_fifo_q[request_write_ptr_q] <= request_in;
                request_write_ptr_q <=
                    next_request_ptr(request_write_ptr_q);
            end
            if (request_pop && (request_count_q != '0)) begin
                request_read_ptr_q <= next_request_ptr(request_read_ptr_q);
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            read_probe_pending_q <= 1'b0;
            read_probe_ar_q <= '0;
            read_probe_addr_cacheable_q <= 1'b0;
            read_probe_fill_allowed_q <= 1'b0;
            read_probe_index_q <= '0;
            read_probe_tag_q <= '0;
            read_probe_response_index_q <= '0;
            read_probe_response_is_head_q <= 1'b0;
            read_probe_tag_match_q <= '0;
            read_probe_valids_q <= '0;
        end else begin
            if (invalidate_i) begin
                read_probe_fill_allowed_q <= 1'b0;
            end
            unique case ({read_accept, read_probe_complete})
                2'b10: read_probe_pending_q <= 1'b1;
                2'b01: read_probe_pending_q <= 1'b0;
                default: begin
                end
            endcase
            if (read_accept) begin
                read_probe_ar_q <= request_head;
                read_probe_addr_cacheable_q <= request_cacheable;
                read_probe_fill_allowed_q <= request_cacheable &&
                                             cache_operational;
                read_probe_index_q <= request_index;
                read_probe_tag_q <= request_tag;
                read_probe_response_index_q <= response_allocate_index;
                read_probe_response_is_head_q <=
                    response_allocate_is_head;
                for (int way = 0; way < CACHE_WAYS; way = way + 1) begin
                    read_probe_tag_match_q[way] <=
                        cache_read_tags_i[way*TAG_WIDTH +: TAG_WIDTH] ==
                        request_tag;
                end
                read_probe_valids_q <= cache_read_valids_i;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_probe_pending_q <= 1'b0;
            write_probe_allowed_q <= 1'b0;
        end else begin
            if (write_probe_pending_q) begin
                write_probe_pending_q <= 1'b0;
            end
            if (invalidate_i) begin
                write_probe_allowed_q <= 1'b0;
            end
            if (write_probe_start) begin
                write_probe_pending_q <= 1'b1;
                write_probe_allowed_q <= write_cacheable &&
                                         cache_operational;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cache_fill_pending_q <= 1'b0;
            cache_fill_invalidated_q <= 1'b0;
            cache_fill_index_q <= '0;
            cache_fill_tag_q <= '0;
            cache_fill_way_q <= '0;
            cache_fill_data_q <= '0;
        end else if (cache_fill_response || prefetch_fill_response) begin
            cache_fill_pending_q <= 1'b1;
            cache_fill_invalidated_q <= cache_fill_response ?
                (miss_head_invalidated || invalidate_i || !cache_operational) :
                (invalidate_i || !cache_operational);
            cache_fill_index_q <= cache_fill_response ? miss_head_index :
                                                        prefetch_index_q;
            cache_fill_tag_q <= cache_fill_response ? miss_head_tag :
                                                      prefetch_tag_q;
            cache_fill_way_q <= cache_fill_response ? miss_head_way :
                                                      prefetch_way_q;
            cache_fill_data_q <= M_AXI_RDATA;
        end else if (cache_fill_pending_q) begin
            cache_fill_pending_q <= 1'b0;
            cache_fill_invalidated_q <= 1'b0;
        end
    end

    // A demand miss trains a one-word next-line prefetch.  There is no
    // response-FIFO allocation for this transaction and demand addresses
    // always outrank it at the AXI AR mux.  The current 8K working set does
    // not encounter replacements; way zero therefore gives deterministic
    // behaviour without extending the demand tag/read path.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prefetch_pending_q <= 1'b0;
            prefetch_issued_q <= 1'b0;
            prefetch_invalidated_q <= 1'b0;
            prefetch_ar_q <= '0;
            prefetch_index_q <= '0;
            prefetch_tag_q <= '0;
            prefetch_way_q <= '0;
        end else begin
            if (invalidate_i) begin
                prefetch_pending_q <= 1'b0;
            end
            if (prefetch_issue) begin
                prefetch_pending_q <= 1'b0;
                prefetch_issued_q <= 1'b1;
                prefetch_invalidated_q <= 1'b0;
            end
            if (prefetch_response) begin
                prefetch_issued_q <= 1'b0;
                prefetch_invalidated_q <= 1'b0;
            end
            if (aw_prefetch_conflict) begin
                prefetch_invalidated_q <= 1'b1;
            end
            if (cache_fill_response && ENABLE_PREFETCH &&
                !prefetch_pending_q && !prefetch_issued_q &&
                !aw_info_valid_q && !w_info_valid_q &&
                !write_commit_pending_q && prefetch_candidate_cacheable &&
                cache_operational) begin
                prefetch_pending_q <= 1'b1;
                prefetch_invalidated_q <= 1'b0;
                prefetch_ar_q <= {prefetch_candidate_addr,
                                  miss_head_ar[2:0]};
                prefetch_index_q <= prefetch_candidate_index;
                prefetch_tag_q <= prefetch_candidate_tag;
                prefetch_way_q <= '0;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_response_valid_q <= 1'b0;
            write_response_resp_q <= 2'b00;
        end else begin
            if (write_response_pop) begin
                write_response_valid_q <= 1'b0;
            end
            if (write_response) begin
                write_response_valid_q <= 1'b1;
                write_response_resp_q <= M_AXI_BRESP;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_commit_pending_q <= 1'b0;
            write_commit_update_q <= 1'b0;
            write_commit_index_q <= '0;
            write_commit_tag_q <= '0;
            write_commit_way_q <= '0;
            write_commit_data_q <= '0;
            write_commit_strb_q <= '0;
        end else begin
            if (write_commit_ready) begin
                write_commit_pending_q <= 1'b0;
            end
            if (write_response && (M_AXI_BRESP == 2'b00) &&
                write_cacheable && cache_operational) begin
                write_commit_pending_q <= 1'b1;
                write_commit_update_q <= write_probe_pending_q ?
                    (cache_operational && ((&w_strb_q) || write_hit)) :
                    write_cache_update_allowed_q;
                write_commit_index_q <= write_index;
                write_commit_tag_q <= write_tag;
                write_commit_way_q <= write_probe_pending_q ?
                    (write_hit ? write_hit_way : write_fill_way) :
                    write_cache_way_q;
                write_commit_data_q <= w_data_q;
                write_commit_strb_q <= w_strb_q;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aw_info_valid_q <= 1'b0;
            w_info_valid_q <= 1'b0;
            aw_issued_q <= 1'b0;
            w_issued_q <= 1'b0;
            write_cache_checked_q <= 1'b0;
            write_cache_update_allowed_q <= 1'b0;
            write_cache_way_q <= '0;
            aw_addr_q <= '0;
            aw_prot_q <= '0;
            w_data_q <= '0;
            w_strb_q <= '0;
        end else begin
            if (write_response) begin
                aw_info_valid_q <= 1'b0;
                w_info_valid_q <= 1'b0;
                aw_issued_q <= 1'b0;
                w_issued_q <= 1'b0;
                write_cache_checked_q <= 1'b0;
                write_cache_update_allowed_q <= 1'b0;
            end else begin
                if (aw_issue) begin
                    aw_issued_q <= 1'b1;
                end
                if (w_issue) begin
                    w_issued_q <= 1'b1;
                end
                if (write_probe_pending_q) begin
                    write_cache_checked_q <= 1'b1;
                    write_cache_update_allowed_q <= cache_operational &&
                                                    ((&w_strb_q) ||
                                                     write_hit);
                    write_cache_way_q <= write_hit ?
                                         write_hit_way : write_fill_way;
                end
            end
            if (aw_push) begin
                aw_info_valid_q <= 1'b1;
                aw_addr_q <= S_AXI_AWADDR;
                aw_prot_q <= S_AXI_AWPROT;
            end
            if (w_push) begin
                w_info_valid_q <= 1'b1;
                w_data_q <= S_AXI_WDATA;
                w_strb_q <= S_AXI_WSTRB;
            end
        end
    end

    wire replacement_write = (CACHE_WAYS == 2) &&
        ((read_probe_pending_q && read_probe_hit) || cache_fill ||
         cache_update_commit);
    wire [INDEX_WIDTH-1:0] replacement_write_index = cache_fill ?
        cache_fill_index_q : cache_update_commit ?
        write_commit_index_q : read_probe_index_q;
    wire [WAY_INDEX_WIDTH-1:0] replacement_access_way = cache_fill ?
        cache_fill_way_q : cache_update_commit ?
        write_commit_way_q : read_probe_hit_way;
    always_ff @(posedge clk) begin
        if (replacement_write) begin
            replacement_way_q[replacement_write_index] <=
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
            cache_stats_prev_miss_valid_q <= 1'b0;
            cache_stats_prev_miss_addr_q <= '0;
        end else if (read_probe_complete) begin
            if (read_probe_addr_cacheable_q) begin
                cache_stats_request_count <= cache_stats_request_count + 1;
                if (read_probe_hit) begin
                    cache_stats_hit_count <= cache_stats_hit_count + 1;
                end else begin
                    cache_stats_miss_count <= cache_stats_miss_count + 1;
                    if (!read_probe_invalid_found) begin
                        cache_stats_replacement_count <=
                            cache_stats_replacement_count + 1;
                    end
                    if (cache_stats_prev_miss_valid_q &&
                        (read_probe_ar_q[AR_WIDTH-1:3] ==
                         cache_stats_prev_miss_addr_q +
                         C_AXI_ADDR_WIDTH'(BYTE_LANES))) begin
                        cache_stats_seq1_miss_count <=
                            cache_stats_seq1_miss_count + 1;
                    end
                    cache_stats_prev_miss_valid_q <= 1'b1;
                    cache_stats_prev_miss_addr_q <=
                        read_probe_ar_q[AR_WIDTH-1:3];
                end
            end else begin
                cache_stats_bypass_count <= cache_stats_bypass_count + 1;
            end
        end
    end

    final begin
        $display("CACHE_RW_STATS: entries=%0d ways=%0d requests=%0d hits=%0d miss=%0d bypass=%0d replace=%0d seq1=%0d",
                 CACHE_ENTRIES, CACHE_WAYS, cache_stats_request_count,
                 cache_stats_hit_count, cache_stats_miss_count,
                 cache_stats_bypass_count, cache_stats_replacement_count,
                 cache_stats_seq1_miss_count);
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
            $fatal(1, "Unsupported read-write cache geometry");
        end
    end

    always_ff @(posedge clk) begin
        if (rst_n) begin
            assert (!(write_response && (!aw_issued_q || !w_issued_q)));
            assert (!(miss_response && !miss_fifo_response_valid));
        end
    end
`endif
endmodule
