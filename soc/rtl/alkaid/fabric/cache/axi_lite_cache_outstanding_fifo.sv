// 未命中 FIFO 使用标准环形队列结构
// 写指针接收新请求，发出指针控制 AXI AR，读指针按 AXI R 返回顺序释放条目
module axi_lite_cache_outstanding_fifo #(
    parameter int DEPTH = 2,
    parameter int AR_WIDTH = 35,
    parameter int INDEX_WIDTH = 6,
    parameter int TAG_WIDTH = 10,
    parameter int WAY_INDEX_WIDTH = 1,
    parameter int RESPONSE_INDEX_WIDTH = 1
) (
    input wire clk,
    input wire rst_n,
    input wire invalidate_i,

    input  wire                            enqueue_valid_i,
    output wire                            enqueue_ready_o,
    input  wire [AR_WIDTH-1:0]             enqueue_ar_i,
    input  wire                            enqueue_cacheable_i,
    input  wire [INDEX_WIDTH-1:0]          enqueue_index_i,
    input  wire [TAG_WIDTH-1:0]            enqueue_tag_i,
    input  wire [WAY_INDEX_WIDTH-1:0]      enqueue_way_i,
    input  wire [RESPONSE_INDEX_WIDTH-1:0] enqueue_response_index_i,

    output wire                            empty_o,
    output wire [AR_WIDTH-1:0]             issue_ar_o,
    output wire                            issue_valid_o,
    input  wire                            issue_ready_i,

    output wire                            response_valid_o,
    input  wire                            response_pop_i,
    output wire [AR_WIDTH-1:0]             response_ar_o,
    output wire                            response_cacheable_o,
    output wire [INDEX_WIDTH-1:0]          response_index_o,
    output wire [TAG_WIDTH-1:0]            response_tag_o,
    output wire [WAY_INDEX_WIDTH-1:0]      response_way_o,
    output wire                            response_invalidated_o,
    output wire [RESPONSE_INDEX_WIDTH-1:0] response_index_id_o
);
    localparam int PTR_WIDTH = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam int COUNT_WIDTH = $clog2(DEPTH + 1);

    logic [AR_WIDTH-1:0] ar_q [0:DEPTH-1];
    logic cacheable_q [0:DEPTH-1];
    logic [INDEX_WIDTH-1:0] index_q [0:DEPTH-1];
    logic [TAG_WIDTH-1:0] tag_q [0:DEPTH-1];
    logic [WAY_INDEX_WIDTH-1:0] way_q [0:DEPTH-1];
    logic invalidated_q [0:DEPTH-1];
    logic [RESPONSE_INDEX_WIDTH-1:0] response_index_q [0:DEPTH-1];

    logic [PTR_WIDTH-1:0] read_ptr_q;
    logic [PTR_WIDTH-1:0] write_ptr_q;
    logic [PTR_WIDTH-1:0] issue_ptr_q;
    logic [COUNT_WIDTH-1:0] count_q;
    logic [COUNT_WIDTH-1:0] issued_count_q;
    // `issued_count_q < count_q` identifies stored entries that have not yet
    // crossed the AR handshake.  Keep the same fact as a local state bit so
    // the wide count comparator is not on the AR address/arbitration cone.
    // This does not add a request stage: the empty-FIFO direct-issue path
    // below is retained.
    logic issue_pending_q;

    function automatic [PTR_WIDTH-1:0] next_ptr(
        input logic [PTR_WIDTH-1:0] ptr
    );
        if ((DEPTH == 1) || (ptr == PTR_WIDTH'(DEPTH - 1))) begin
            next_ptr = '0;
        end else begin
            next_ptr = ptr + PTR_WIDTH'(1);
        end
    endfunction

    assign empty_o = count_q == '0;
    assign enqueue_ready_o = (count_q != COUNT_WIDTH'(DEPTH)) ||
                             response_pop_i;
    wire enqueue_fire = enqueue_valid_i && enqueue_ready_o;

    wire stored_request_ready = issue_pending_q;
    wire direct_issue_ready = enqueue_valid_i && enqueue_ready_o;
    assign issue_valid_o = stored_request_ready || direct_issue_ready;
    assign issue_ar_o = stored_request_ready ? ar_q[issue_ptr_q] :
                                              enqueue_ar_i;
    wire issue_fire = issue_valid_o && issue_ready_i;

    assign response_valid_o = issued_count_q != '0;
    assign response_ar_o = ar_q[read_ptr_q];
    assign response_cacheable_o = cacheable_q[read_ptr_q];
    assign response_index_o = index_q[read_ptr_q];
    assign response_tag_o = tag_q[read_ptr_q];
    assign response_way_o = way_q[read_ptr_q];
    assign response_invalidated_o = invalidated_q[read_ptr_q];
    assign response_index_id_o = response_index_q[read_ptr_q];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            read_ptr_q <= '0;
            write_ptr_q <= '0;
            issue_ptr_q <= '0;
            count_q <= '0;
            issued_count_q <= '0;
            issue_pending_q <= 1'b0;
            for (int entry = 0; entry < DEPTH; entry = entry + 1) begin
                invalidated_q[entry] <= 1'b0;
            end
        end else begin
            unique case ({enqueue_fire, response_pop_i})
                2'b10: count_q <= count_q + COUNT_WIDTH'(1);
                2'b01: count_q <= count_q - COUNT_WIDTH'(1);
                default: begin
                end
            endcase
            unique case ({issue_fire, response_pop_i})
                2'b10: issued_count_q <= issued_count_q + COUNT_WIDTH'(1);
                2'b01: issued_count_q <= issued_count_q - COUNT_WIDTH'(1);
                default: begin
                end
            endcase
            // A stored request appears when enqueue succeeds but its direct
            // AR transfer does not.  An issued stored request disappears
            // unless the same cycle enqueues its replacement.  The two
            // counters above retain exact outstanding-response accounting.
            unique case ({enqueue_fire, issue_fire})
                2'b10: issue_pending_q <= 1'b1;
                2'b01: issue_pending_q <= 1'b0;
                default: begin
                end
            endcase

            if (invalidate_i) begin
                for (int entry = 0; entry < DEPTH; entry = entry + 1) begin
                    invalidated_q[entry] <= 1'b1;
                end
            end
            if (response_pop_i) begin
                read_ptr_q <= next_ptr(read_ptr_q);
            end
            if (issue_fire) begin
                issue_ptr_q <= next_ptr(issue_ptr_q);
            end
            if (enqueue_fire) begin
                ar_q[write_ptr_q] <= enqueue_ar_i;
                cacheable_q[write_ptr_q] <= enqueue_cacheable_i;
                index_q[write_ptr_q] <= enqueue_index_i;
                tag_q[write_ptr_q] <= enqueue_tag_i;
                way_q[write_ptr_q] <= enqueue_way_i;
                invalidated_q[write_ptr_q] <= invalidate_i;
                response_index_q[write_ptr_q] <= enqueue_response_index_i;
                write_ptr_q <= next_ptr(write_ptr_q);
            end
        end
    end

`ifdef ALKAID_CACHE_STATS
    // 当前 AR 握手沿写入的新请求也能在下一周期直接发出
    wire issue_will_have_next =
        ((count_q - issued_count_q) > COUNT_WIDTH'(1)) || enqueue_fire;
    longint unsigned fifo_stats_issue_count;
    longint unsigned fifo_stats_b2b_count;
    longint unsigned fifo_stats_no_next_count;
    longint unsigned fifo_stats_internal_gap_count;
    logic fifo_stats_prev_issue_q;
    logic fifo_stats_prev_had_next_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fifo_stats_issue_count <= '0;
            fifo_stats_b2b_count <= '0;
            fifo_stats_no_next_count <= '0;
            fifo_stats_internal_gap_count <= '0;
            fifo_stats_prev_issue_q <= 1'b0;
            fifo_stats_prev_had_next_q <= 1'b0;
        end else begin
            if (issue_fire) begin
                fifo_stats_issue_count <= fifo_stats_issue_count + 1;
                if (fifo_stats_prev_issue_q) begin
                    fifo_stats_b2b_count <= fifo_stats_b2b_count + 1;
                end
                if (!issue_will_have_next) begin
                    fifo_stats_no_next_count <= fifo_stats_no_next_count + 1;
                end
            end
            if (fifo_stats_prev_had_next_q && !issue_valid_o) begin
                fifo_stats_internal_gap_count <=
                    fifo_stats_internal_gap_count + 1;
            end
            fifo_stats_prev_issue_q <= issue_fire;
            fifo_stats_prev_had_next_q <= issue_fire &&
                                          issue_will_have_next;
        end
    end

    final begin
        $display("CACHE_FIFO_STATS: instance=%m depth=%0d issue=%0d b2b=%0d no_next=%0d internal_gap=%0d",
                 DEPTH, fifo_stats_issue_count, fifo_stats_b2b_count,
                 fifo_stats_no_next_count, fifo_stats_internal_gap_count);
    end
`endif

`ifndef SYNTHESIS
    always_ff @(posedge clk) begin
        if (rst_n) begin
            assert (count_q <= COUNT_WIDTH'(DEPTH));
            assert (issued_count_q <= count_q);
            assert (issue_pending_q == (issued_count_q < count_q));
            assert (!(response_pop_i && !response_valid_o));
        end
    end
`endif
endmodule

// 顺序响应 FIFO 为每笔上游读请求预留一个位置
// 命中数据和未命中数据可以先写入各自位置，队首就绪后才能返回上游
module axi_lite_cache_response_fifo #(
    parameter int DEPTH = 2,
    parameter int DATA_WIDTH = 32,
    parameter int INDEX_WIDTH = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input wire clk,
    input wire rst_n,

    input  wire                         allocate_valid_i,
    output wire                         allocate_ready_o,
    output wire [INDEX_WIDTH-1:0] allocate_index_o,
    output wire                         allocate_is_head_o,

    input wire                          hit_write_valid_i,
    input wire [INDEX_WIDTH-1:0]        hit_write_index_i,
    input wire [DATA_WIDTH-1:0]         hit_write_data_i,
    input wire [1:0]                    hit_write_resp_i,

    input wire                          miss_write_valid_i,
    input wire [INDEX_WIDTH-1:0]        miss_write_index_i,
    input wire [DATA_WIDTH-1:0]         miss_write_data_i,
    input wire [1:0]                    miss_write_resp_i,

    output wire                         head_valid_o,
    output wire                         head_allocated_o,
    output wire [INDEX_WIDTH-1:0]       head_index_o,
    output wire [DATA_WIDTH-1:0]        head_data_o,
    output wire [1:0]                   head_resp_o,
    input wire                          head_pop_i
);
    localparam int COUNT_WIDTH = $clog2(DEPTH + 1);

    localparam int ENTRY_WIDTH = DATA_WIDTH + 2;

    (* ram_style = "distributed" *)
    logic [ENTRY_WIDTH-1:0] entry_q [0:DEPTH-1];
    logic ready_q [0:DEPTH-1];
    logic [INDEX_WIDTH-1:0] read_ptr_q;
    logic [INDEX_WIDTH-1:0] write_ptr_q;
    logic [COUNT_WIDTH-1:0] count_q;

    function automatic [INDEX_WIDTH-1:0] next_ptr(
        input logic [INDEX_WIDTH-1:0] ptr
    );
        if ((DEPTH == 1) || (ptr == INDEX_WIDTH'(DEPTH - 1))) begin
            next_ptr = '0;
        end else begin
            next_ptr = ptr + INDEX_WIDTH'(1);
        end
    endfunction

    assign allocate_ready_o = (count_q != COUNT_WIDTH'(DEPTH)) ||
                              head_pop_i;
    assign allocate_index_o = write_ptr_q;
    assign allocate_is_head_o = (count_q == '0) ||
                                ((count_q == COUNT_WIDTH'(1)) &&
                                 head_pop_i);
    wire allocate_fire = allocate_valid_i && allocate_ready_o;

    assign head_allocated_o = count_q != '0;
    assign head_index_o = read_ptr_q;
    assign head_valid_o = head_allocated_o && ready_q[read_ptr_q];
    assign head_data_o = entry_q[read_ptr_q][DATA_WIDTH-1:0];
    assign head_resp_o = entry_q[read_ptr_q][ENTRY_WIDTH-1:DATA_WIDTH];

    wire completion_valid = hit_write_valid_i || miss_write_valid_i;
    wire [INDEX_WIDTH-1:0] completion_index = miss_write_valid_i ?
        miss_write_index_i : hit_write_index_i;
    wire [DATA_WIDTH-1:0] completion_data = miss_write_valid_i ?
        miss_write_data_i : hit_write_data_i;
    wire [1:0] completion_resp = miss_write_valid_i ?
        miss_write_resp_i : hit_write_resp_i;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            read_ptr_q <= '0;
            write_ptr_q <= '0;
            count_q <= '0;
            for (int entry = 0; entry < DEPTH; entry = entry + 1) begin
                ready_q[entry] <= 1'b0;
            end
        end else begin
            unique case ({allocate_fire, head_pop_i})
                2'b10: count_q <= count_q + COUNT_WIDTH'(1);
                2'b01: count_q <= count_q - COUNT_WIDTH'(1);
                default: begin
                end
            endcase
            if (head_pop_i) begin
                ready_q[read_ptr_q] <= 1'b0;
                read_ptr_q <= next_ptr(read_ptr_q);
            end
            if (completion_valid) begin
                entry_q[completion_index] <= {completion_resp,
                                              completion_data};
                ready_q[completion_index] <= 1'b1;
            end
            if (allocate_fire) begin
                ready_q[write_ptr_q] <= 1'b0;
                write_ptr_q <= next_ptr(write_ptr_q);
            end
        end
    end

`ifndef SYNTHESIS
    initial begin
        if (DEPTH < 1 || DEPTH > 4) begin
            $fatal(1, "Unsupported cache response FIFO depth");
        end
    end

    always_ff @(posedge clk) begin
        if (rst_n) begin
            assert (count_q <= COUNT_WIDTH'(DEPTH));
            assert (!(head_pop_i && (count_q == '0)));
            assert (!(hit_write_valid_i && miss_write_valid_i));
        end
    end
`endif
endmodule
