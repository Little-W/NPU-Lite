`timescale 1ns/1ps

module tb_npu_soc_write_adapter;
    localparam int unsigned ADDR_WIDTH = 64;
    localparam int unsigned ID_WIDTH = 8;
    localparam logic [63:0] WORD0_ADDR = 64'h0000_0000_9002_0080;
    localparam logic [63:0] WORD1_ADDR = 64'h0000_0000_9002_0088;
    localparam logic [63:0] SUBMIT_ADDR = 64'h0000_0000_9002_0090;
    localparam logic [63:0] CLEAR_ADDR = 64'h0000_0000_9002_0098;
    localparam logic [63:0] CMD_ADDR = 64'h0000_0000_9002_0000;
    localparam logic [1:0] RESP_OKAY = 2'b00;
    localparam logic [1:0] RESP_SLVERR = 2'b10;
    localparam logic [1:0] RESP_DECERR = 2'b11;

    logic clk_i;
    logic reset_n_i;

    logic [7:0] s_axi_awid_i;
    logic [63:0] s_axi_awaddr_i;
    logic [7:0] s_axi_awlen_i;
    logic [2:0] s_axi_awsize_i;
    logic [1:0] s_axi_awburst_i;
    logic s_axi_awlock_i;
    logic [3:0] s_axi_awcache_i;
    logic [2:0] s_axi_awprot_i;
    logic [3:0] s_axi_awqos_i;
    logic s_axi_awvalid_i;
    logic s_axi_awready_o;
    logic [63:0] s_axi_wdata_i;
    logic [7:0] s_axi_wstrb_i;
    logic s_axi_wlast_i;
    logic s_axi_wvalid_i;
    logic s_axi_wready_o;
    logic [7:0] s_axi_bid_o;
    logic [1:0] s_axi_bresp_o;
    logic s_axi_bvalid_o;
    logic s_axi_bready_i;

    logic [7:0] m_axi_awid_o;
    logic [63:0] m_axi_awaddr_o;
    logic [7:0] m_axi_awlen_o;
    logic [2:0] m_axi_awsize_o;
    logic [1:0] m_axi_awburst_o;
    logic m_axi_awlock_o;
    logic [3:0] m_axi_awcache_o;
    logic [2:0] m_axi_awprot_o;
    logic [3:0] m_axi_awqos_o;
    logic m_axi_awvalid_o;
    logic m_axi_awready_i;
    logic [63:0] m_axi_wdata_o;
    logic [7:0] m_axi_wstrb_o;
    logic m_axi_wlast_o;
    logic m_axi_wvalid_o;
    logic m_axi_wready_i;
    logic [7:0] m_axi_bid_i;
    logic [1:0] m_axi_bresp_i;
    logic m_axi_bvalid_i;
    logic m_axi_bready_o;

    logic [31:0] ready_lfsr_q;
    logic force_aw_stall;
    logic force_w_stall;
    logic expected_active;
    logic [7:0] expected_awid;
    logic [63:0] expected_awaddr;
    logic [7:0] expected_awlen;
    logic [2:0] expected_awsize;
    logic [1:0] expected_awburst;
    logic expected_awlock;
    logic [3:0] expected_awcache;
    logic [2:0] expected_awprot;
    logic [3:0] expected_awqos;
    logic [1:0] expected_response;
    logic [63:0] source_data [0:15];
    logic [7:0] source_strb [0:15];
    logic source_last [0:15];
    logic [63:0] expected_data [0:15];
    logic [7:0] expected_strb [0:15];
    logic expected_last [0:15];
    integer expected_beats;
    integer downstream_aw_count;
    integer downstream_w_count;
    integer downstream_completed;
    integer response_delay_q;
    integer test_count;

    logic target_write_busy_q;
    logic target_read_busy_q;
    integer target_read_delay_q;
    integer read_completed;
    logic cpu_arvalid;
    logic cpu_arready;

    logic aw_backpressured_q;
    logic [7:0] stalled_awid_q;
    logic [63:0] stalled_awaddr_q;
    logic [7:0] stalled_awlen_q;
    logic [2:0] stalled_awsize_q;
    logic [1:0] stalled_awburst_q;
    logic stalled_awlock_q;
    logic [3:0] stalled_awcache_q;
    logic [2:0] stalled_awprot_q;
    logic [3:0] stalled_awqos_q;
    logic w_backpressured_q;
    logic [63:0] stalled_wdata_q;
    logic [7:0] stalled_wstrb_q;
    logic stalled_wlast_q;
    logic b_backpressured_q;
    logic [7:0] stalled_bid_q;
    logic [1:0] stalled_bresp_q;

    npu_soc_write_adapter #(
        .ADDR_WIDTH(ADDR_WIDTH),
        .ID_WIDTH(ID_WIDTH)
    ) dut (.*);

    always #5 clk_i = ~clk_i;

    function automatic logic [31:0] xorshift32(input logic [31:0] value);
        logic [31:0] next_value;
        begin
            next_value = value ^ (value << 13);
            next_value = next_value ^ (next_value >> 17);
            next_value = next_value ^ (next_value << 5);
            return next_value;
        end
    endfunction

    // This small read arbiter mirrors the NPU frontend contract: an AR may
    // win before a not-yet-visible alias submission, but a pending AW blocks
    // a new AR and an accepted read blocks AW/W until its response completes.
    assign cpu_arready = reset_n_i && !target_read_busy_q &&
                         !target_write_busy_q && !m_axi_awvalid_o;
    assign m_axi_awready_i = reset_n_i && !force_aw_stall &&
                             !target_read_busy_q &&
                             (ready_lfsr_q[0] || ready_lfsr_q[7]);
    assign m_axi_wready_i = reset_n_i && !force_w_stall &&
                            !target_read_busy_q &&
                            (ready_lfsr_q[3] || ready_lfsr_q[11]);

    always_ff @(posedge clk_i or negedge reset_n_i) begin
        if (!reset_n_i) begin
            ready_lfsr_q <= 32'h1ace_b00c;
            m_axi_bid_i <= '0;
            m_axi_bresp_i <= RESP_OKAY;
            m_axi_bvalid_i <= 1'b0;
            downstream_aw_count <= 0;
            downstream_w_count <= 0;
            response_delay_q <= 0;
            target_write_busy_q <= 1'b0;
            target_read_busy_q <= 1'b0;
            target_read_delay_q <= 0;
        end else begin
            ready_lfsr_q <= xorshift32(ready_lfsr_q);

            if (cpu_arvalid && cpu_arready) begin
                target_read_busy_q <= 1'b1;
                target_read_delay_q <= 5;
            end else if (target_read_busy_q) begin
                if (target_read_delay_q == 0) begin
                    target_read_busy_q <= 1'b0;
                    read_completed <= read_completed + 1;
                end else begin
                    target_read_delay_q <= target_read_delay_q - 1;
                end
            end

            if (m_axi_awvalid_o && m_axi_awready_i) begin
                if (!expected_active) begin
                    $fatal(1, "unexpected downstream AW");
                end
                if (downstream_aw_count != 0) begin
                    $fatal(1, "duplicate downstream AW");
                end
                if ((m_axi_awid_o != expected_awid) ||
                    (m_axi_awaddr_o != expected_awaddr) ||
                    (m_axi_awlen_o != expected_awlen) ||
                    (m_axi_awsize_o != expected_awsize) ||
                    (m_axi_awburst_o != expected_awburst) ||
                    (m_axi_awlock_o != expected_awlock) ||
                    (m_axi_awcache_o != expected_awcache) ||
                    (m_axi_awprot_o != expected_awprot) ||
                    (m_axi_awqos_o != expected_awqos)) begin
                    $fatal(1, "downstream AW field mismatch");
                end
                downstream_aw_count <= 1;
                target_write_busy_q <= 1'b1;
            end

            if (m_axi_wvalid_o && m_axi_wready_i) begin
                if (!expected_active) begin
                    $fatal(1, "unexpected downstream W");
                end
                if (downstream_w_count >= expected_beats) begin
                    $fatal(1, "extra downstream W beat");
                end
                if ((m_axi_wdata_o != expected_data[downstream_w_count]) ||
                    (m_axi_wstrb_o != expected_strb[downstream_w_count]) ||
                    (m_axi_wlast_o != expected_last[downstream_w_count])) begin
                    $fatal(1, "downstream W mismatch beat=%0d",
                           downstream_w_count);
                end
                downstream_w_count <= downstream_w_count + 1;
            end

            if (!m_axi_bvalid_i && (downstream_aw_count == 1) &&
                (downstream_w_count == expected_beats)) begin
                if (response_delay_q == 0) begin
                    m_axi_bid_i <= expected_awid;
                    m_axi_bresp_i <= expected_response;
                    m_axi_bvalid_i <= 1'b1;
                end else begin
                    response_delay_q <= response_delay_q - 1;
                end
            end

            if (m_axi_bvalid_i && m_axi_bready_o) begin
                m_axi_bvalid_i <= 1'b0;
                downstream_aw_count <= 0;
                downstream_w_count <= 0;
                downstream_completed <= downstream_completed + 1;
                target_write_busy_q <= 1'b0;
            end
        end
    end

    always_ff @(posedge clk_i or negedge reset_n_i) begin
        if (!reset_n_i) begin
            aw_backpressured_q <= 1'b0;
            stalled_awid_q <= '0;
            stalled_awaddr_q <= '0;
            stalled_awlen_q <= '0;
            stalled_awsize_q <= '0;
            stalled_awburst_q <= '0;
            stalled_awlock_q <= 1'b0;
            stalled_awcache_q <= '0;
            stalled_awprot_q <= '0;
            stalled_awqos_q <= '0;
            w_backpressured_q <= 1'b0;
            stalled_wdata_q <= '0;
            stalled_wstrb_q <= '0;
            stalled_wlast_q <= 1'b0;
            b_backpressured_q <= 1'b0;
            stalled_bid_q <= '0;
            stalled_bresp_q <= '0;
        end else begin
            if (aw_backpressured_q &&
                (!m_axi_awvalid_o ||
                 (m_axi_awid_o != stalled_awid_q) ||
                 (m_axi_awaddr_o != stalled_awaddr_q) ||
                 (m_axi_awlen_o != stalled_awlen_q) ||
                 (m_axi_awsize_o != stalled_awsize_q) ||
                 (m_axi_awburst_o != stalled_awburst_q) ||
                 (m_axi_awlock_o != stalled_awlock_q) ||
                 (m_axi_awcache_o != stalled_awcache_q) ||
                 (m_axi_awprot_o != stalled_awprot_q) ||
                 (m_axi_awqos_o != stalled_awqos_q))) begin
                $fatal(1, "AW changed under backpressure");
            end
            if (w_backpressured_q &&
                (!m_axi_wvalid_o ||
                 (m_axi_wdata_o != stalled_wdata_q) ||
                 (m_axi_wstrb_o != stalled_wstrb_q) ||
                 (m_axi_wlast_o != stalled_wlast_q))) begin
                $fatal(1, "W changed under backpressure");
            end
            if (b_backpressured_q &&
                (!s_axi_bvalid_o ||
                 (s_axi_bid_o != stalled_bid_q) ||
                 (s_axi_bresp_o != stalled_bresp_q))) begin
                $fatal(1, "B changed under backpressure");
            end

            aw_backpressured_q <= m_axi_awvalid_o && !m_axi_awready_i;
            if (m_axi_awvalid_o) begin
                stalled_awid_q <= m_axi_awid_o;
                stalled_awaddr_q <= m_axi_awaddr_o;
                stalled_awlen_q <= m_axi_awlen_o;
                stalled_awsize_q <= m_axi_awsize_o;
                stalled_awburst_q <= m_axi_awburst_o;
                stalled_awlock_q <= m_axi_awlock_o;
                stalled_awcache_q <= m_axi_awcache_o;
                stalled_awprot_q <= m_axi_awprot_o;
                stalled_awqos_q <= m_axi_awqos_o;
            end
            w_backpressured_q <= m_axi_wvalid_o && !m_axi_wready_i;
            if (m_axi_wvalid_o) begin
                stalled_wdata_q <= m_axi_wdata_o;
                stalled_wstrb_q <= m_axi_wstrb_o;
                stalled_wlast_q <= m_axi_wlast_o;
            end
            b_backpressured_q <= s_axi_bvalid_o && !s_axi_bready_i;
            if (s_axi_bvalid_o) begin
                stalled_bid_q <= s_axi_bid_o;
                stalled_bresp_q <= s_axi_bresp_o;
            end
        end
    end

    task automatic send_aw(
        input logic [7:0] id,
        input logic [63:0] address,
        input logic [7:0] length,
        input logic [2:0] size,
        input logic [1:0] burst,
        input logic lock,
        input logic [3:0] cache,
        input logic [2:0] prot,
        input logic [3:0] qos,
        input integer delay_cycles
    );
        begin
            @(negedge clk_i);
            repeat (delay_cycles) @(negedge clk_i);
            s_axi_awid_i = id;
            s_axi_awaddr_i = address;
            s_axi_awlen_i = length;
            s_axi_awsize_i = size;
            s_axi_awburst_i = burst;
            s_axi_awlock_i = lock;
            s_axi_awcache_i = cache;
            s_axi_awprot_i = prot;
            s_axi_awqos_i = qos;
            s_axi_awvalid_i = 1'b1;
            do @(posedge clk_i); while (!s_axi_awready_o);
            @(negedge clk_i);
            s_axi_awvalid_i = 1'b0;
        end
    endtask

    task automatic send_w_burst(
        input integer beat_count,
        input integer delay_cycles
    );
        integer beat_index;
        begin
            @(negedge clk_i);
            repeat (delay_cycles) @(negedge clk_i);
            for (beat_index = 0; beat_index < beat_count;
                 beat_index = beat_index + 1) begin
                s_axi_wdata_i = source_data[beat_index];
                s_axi_wstrb_i = source_strb[beat_index];
                s_axi_wlast_i = source_last[beat_index];
                s_axi_wvalid_i = 1'b1;
                do @(posedge clk_i); while (!s_axi_wready_o);
                @(negedge clk_i);
            end
            s_axi_wvalid_i = 1'b0;
        end
    endtask

    task automatic issue_write(
        input logic [7:0] id,
        input logic [63:0] address,
        input logic [7:0] length,
        input logic [2:0] size,
        input logic [1:0] burst,
        input logic lock,
        input logic [3:0] cache,
        input logic [2:0] prot,
        input logic [3:0] qos,
        input integer beat_count,
        input integer order
    );
        integer aw_delay;
        integer w_delay;
        begin
            aw_delay = (order == 2) ? 4 : 0;
            w_delay = (order == 1) ? 4 : 0;
            fork
                send_aw(id, address, length, size, burst, lock,
                        cache, prot, qos, aw_delay);
                send_w_burst(beat_count, w_delay);
            join
        end
    endtask

    task automatic accept_response(
        input logic [7:0] id,
        input logic [1:0] response,
        input integer ready_delay
    );
        logic response_seen;
        begin
            repeat (ready_delay) @(negedge clk_i);
            s_axi_bready_i = 1'b1;
            response_seen = 1'b0;
            while (!response_seen) begin
                @(posedge clk_i);
                if (s_axi_bvalid_o && s_axi_bready_i) begin
                    if ((s_axi_bid_o != id) ||
                        (s_axi_bresp_o != response)) begin
                        $fatal(1, "upstream B mismatch");
                    end
                    response_seen = 1'b1;
                end
            end
            @(negedge clk_i);
            s_axi_bready_i = 1'b0;
            test_count = test_count + 1;
        end
    endtask

    task automatic configure_expected(
        input logic [7:0] id,
        input logic [63:0] address,
        input logic [7:0] length,
        input logic [2:0] size,
        input logic [1:0] burst,
        input logic lock,
        input logic [3:0] cache,
        input logic [2:0] prot,
        input logic [3:0] qos,
        input integer beat_count,
        input logic [1:0] response,
        input integer response_delay
    );
        integer beat_index;
        begin
            if (expected_active || (downstream_aw_count != 0) ||
                (downstream_w_count != 0) || m_axi_bvalid_i) begin
                $fatal(1, "overlapping downstream expectation");
            end
            expected_awid = id;
            expected_awaddr = address;
            expected_awlen = length;
            expected_awsize = size;
            expected_awburst = burst;
            expected_awlock = lock;
            expected_awcache = cache;
            expected_awprot = prot;
            expected_awqos = qos;
            expected_beats = beat_count;
            expected_response = response;
            response_delay_q = response_delay;
            for (beat_index = 0; beat_index < beat_count;
                 beat_index = beat_index + 1) begin
                expected_data[beat_index] = source_data[beat_index];
                expected_strb[beat_index] = source_strb[beat_index];
                expected_last[beat_index] = source_last[beat_index];
            end
            expected_active = 1'b1;
        end
    endtask

    task automatic local_alias_write(
        input logic [63:0] address,
        input logic [63:0] data,
        input logic [7:0] strb,
        input logic [7:0] id,
        input integer order,
        input logic [1:0] response
    );
        begin
            source_data[0] = data;
            source_strb[0] = strb;
            source_last[0] = 1'b1;
            issue_write(id, address, 8'd0, 3'd3, 2'b01, 1'b0,
                        4'h0, 3'h0, 4'h0, 1, order);
            accept_response(id, response, integer'(id[1:0]));
        end
    endtask

    task automatic submit_command(
        input logic [63:0] word0,
        input logic [63:0] word1,
        input logic [7:0] id,
        input logic [1:0] response,
        input integer order,
        input integer response_delay
    );
        begin
            source_data[0] = word0;
            source_strb[0] = 8'hff;
            source_last[0] = 1'b0;
            source_data[1] = word1;
            source_strb[1] = 8'hff;
            source_last[1] = 1'b1;
            configure_expected(id, CMD_ADDR, 8'd1, 3'd3, 2'b00, 1'b0,
                               4'ha, 3'h5, 4'hc, 2, response,
                               response_delay);
            source_data[0] = 64'd1;
            source_strb[0] = 8'h01;
            source_last[0] = 1'b1;
            issue_write(id, SUBMIT_ADDR, 8'd0, 3'd3, 2'b01, 1'b0,
                        4'ha, 3'h5, 4'hc, 1, order);
            accept_response(id, response, integer'(id[2:1]));
            expected_active = 1'b0;
        end
    endtask

    task automatic pulse_reset;
        begin
            @(negedge clk_i);
            reset_n_i = 1'b0;
            expected_active = 1'b0;
            repeat (2) @(posedge clk_i);
            if (s_axi_bvalid_o || m_axi_awvalid_o || m_axi_wvalid_o ||
                m_axi_bready_o || s_axi_awready_o || s_axi_wready_o) begin
                $fatal(1, "reset did not quiesce adapter");
            end
            @(negedge clk_i);
            reset_n_i = 1'b1;
            repeat (3) @(posedge clk_i);
        end
    endtask

    initial begin : stimulus
        integer index;
        integer beat_index;
        integer completed_before;
        integer reads_before;
        logic [31:0] random_q;
        logic [63:0] random_word0;
        logic [63:0] random_word1;
        logic [1:0] random_response;

        clk_i = 1'b0;
        reset_n_i = 1'b0;
        s_axi_awid_i = '0;
        s_axi_awaddr_i = '0;
        s_axi_awlen_i = '0;
        s_axi_awsize_i = '0;
        s_axi_awburst_i = '0;
        s_axi_awlock_i = 1'b0;
        s_axi_awcache_i = '0;
        s_axi_awprot_i = '0;
        s_axi_awqos_i = '0;
        s_axi_awvalid_i = 1'b0;
        s_axi_wdata_i = '0;
        s_axi_wstrb_i = '0;
        s_axi_wlast_i = 1'b0;
        s_axi_wvalid_i = 1'b0;
        s_axi_bready_i = 1'b0;
        force_aw_stall = 1'b0;
        force_w_stall = 1'b0;
        expected_active = 1'b0;
        expected_awid = '0;
        expected_awaddr = '0;
        expected_awlen = '0;
        expected_awsize = '0;
        expected_awburst = '0;
        expected_awlock = 1'b0;
        expected_awcache = '0;
        expected_awprot = '0;
        expected_awqos = '0;
        expected_response = RESP_OKAY;
        expected_beats = 0;
        downstream_completed = 0;
        test_count = 0;
        read_completed = 0;
        cpu_arvalid = 1'b0;
        for (index = 0; index < 16; index = index + 1) begin
            source_data[index] = '0;
            source_strb[index] = '0;
            source_last[index] = 1'b0;
            expected_data[index] = '0;
            expected_strb[index] = '0;
            expected_last[index] = 1'b0;
        end

        repeat (5) @(posedge clk_i);
        @(negedge clk_i);
        reset_n_i = 1'b1;
        repeat (3) @(posedge clk_i);

        // Ordinary CSR single-beat write, AW before W.  Every attribute and
        // WSTRB must pass unchanged and B must come from the NPU side.
        source_data[0] = 64'h0123_4567_89ab_cdef;
        source_strb[0] = 8'h5a;
        source_last[0] = 1'b1;
        configure_expected(8'h31, 64'h0000_0000_9000_0058,
                           8'd0, 3'd2, 2'b01, 1'b1,
                           4'hb, 3'h6, 4'hd, 1, RESP_OKAY, 4);
        issue_write(8'h31, 64'h0000_0000_9000_0058,
                    8'd0, 3'd2, 2'b01, 1'b1,
                    4'hb, 3'h6, 4'hd, 1, 1);
        accept_response(8'h31, RESP_OKAY, 5);
        expected_active = 1'b0;

        // Ordinary three-beat L1 burst, W before AW, proves that the normal
        // path remains a full streaming pass-through rather than an alias-
        // only one-beat sink.
        for (beat_index = 0; beat_index < 3; beat_index = beat_index + 1) begin
            source_data[beat_index] = 64'h1111_0000_0000_0000 +
                                      64'(beat_index);
            source_strb[beat_index] = 8'(8'hf0 | beat_index);
            source_last[beat_index] = (beat_index == 2);
        end
        configure_expected(8'h42, 64'h0000_0000_9010_0040,
                           8'd2, 3'd3, 2'b01, 1'b0,
                           4'h3, 3'h2, 4'h7, 3, RESP_SLVERR, 2);
        issue_write(8'h42, 64'h0000_0000_9010_0040,
                    8'd2, 3'd3, 2'b01, 1'b0,
                    4'h3, 3'h2, 4'h7, 3, 2);
        accept_response(8'h42, RESP_SLVERR, 3);
        expected_active = 1'b0;

        // Partial WSTRB assembly followed by a command.  The generated burst
        // inherits ID/cache/prot/qos from SUBMIT and overrides only the fields
        // mandated by the NPU command FIFO protocol.
        local_alias_write(WORD0_ADDR, 64'h0000_0000_5566_7788,
                          8'h0f, 8'h10, 1, RESP_OKAY);
        local_alias_write(WORD0_ADDR, 64'h1122_3344_0000_0000,
                          8'hf0, 8'h11, 2, RESP_OKAY);
        local_alias_write(WORD1_ADDR, 64'haa00_aa00_aa00_aa00,
                          8'haa, 8'h12, 0, RESP_OKAY);
        local_alias_write(WORD1_ADDR, 64'h00bb_00bb_00bb_00bb,
                          8'h55, 8'h13, 1, RESP_OKAY);
        submit_command(64'h1122_3344_5566_7788,
                       64'haabb_aabb_aabb_aabb,
                       8'h14, RESP_SLVERR, 2, 4);

        // Error retains the command image for a SUBMIT-only retry.
        submit_command(64'h1122_3344_5566_7788,
                       64'haabb_aabb_aabb_aabb,
                       8'h15, RESP_OKAY, 1, 1);
        completed_before = downstream_completed;
        local_alias_write(SUBMIT_ADDR, 64'd1, 8'h01,
                          8'h16, 0, RESP_SLVERR);
        if (downstream_completed != completed_before) begin
            $fatal(1, "incomplete SUBMIT reached NPU");
        end

        // CLEAR encoding and malformed alias metadata.  An incorrectly
        // formatted alias is transparently sent to the NPU for its standard
        // protocol error rather than being consumed as a bridge register.
        local_alias_write(WORD0_ADDR, 64'hdead_beef, 8'h0f,
                          8'h17, 1, RESP_OKAY);
        local_alias_write(CLEAR_ADDR, 64'd0, 8'h01,
                          8'h18, 2, RESP_SLVERR);
        local_alias_write(CLEAR_ADDR, 64'd1, 8'h01,
                          8'h19, 0, RESP_OKAY);
        source_data[0] = 64'hfeed_face_cafe_babe;
        source_strb[0] = 8'hff;
        source_last[0] = 1'b1;
        configure_expected(8'h1a, WORD0_ADDR, 8'd0, 3'd2, 2'b01, 1'b0,
                           4'h4, 3'h1, 4'h8, 1, RESP_DECERR, 0);
        issue_write(8'h1a, WORD0_ADDR, 8'd0, 3'd2, 2'b01, 1'b0,
                    4'h4, 3'h1, 4'h8, 1, 2);
        accept_response(8'h1a, RESP_DECERR, 1);
        expected_active = 1'b0;

        // A CPU read can win just before the internally generated AW becomes
        // visible.  The NPU's shared read/write arbitration then holds AW/W;
        // once AW is pending, a second AR must remain blocked.
        local_alias_write(WORD0_ADDR, 64'h0102_0304_0506_0708,
                          8'hff, 8'h20, 0, RESP_OKAY);
        local_alias_write(WORD1_ADDR, 64'h1112_1314_1516_1718,
                          8'hff, 8'h21, 1, RESP_OKAY);
        source_data[0] = 64'h0102_0304_0506_0708;
        source_strb[0] = 8'hff;
        source_last[0] = 1'b0;
        source_data[1] = 64'h1112_1314_1516_1718;
        source_strb[1] = 8'hff;
        source_last[1] = 1'b1;
        configure_expected(8'h22, CMD_ADDR, 8'd1, 3'd3, 2'b00, 1'b0,
                           4'ha, 3'h5, 4'hc, 2, RESP_OKAY, 1);
        source_data[0] = 64'd1;
        source_strb[0] = 8'h01;
        source_last[0] = 1'b1;
        reads_before = read_completed;
        @(negedge clk_i);
        cpu_arvalid = 1'b1;
        fork
            begin
                issue_write(8'h22, SUBMIT_ADDR, 8'd0, 3'd3, 2'b01,
                            1'b0, 4'ha, 3'h5, 4'hc, 1, 0);
                accept_response(8'h22, RESP_OKAY, 2);
            end
            begin
                do @(posedge clk_i); while (!cpu_arready);
                @(negedge clk_i);
                cpu_arvalid = 1'b0;
                wait (m_axi_awvalid_o);
                @(negedge clk_i);
                cpu_arvalid = 1'b1;
                repeat (3) begin
                    @(posedge clk_i);
                    if (cpu_arready) begin
                        $fatal(1, "AR passed a pending command AW");
                    end
                end
                @(negedge clk_i);
                cpu_arvalid = 1'b0;
            end
        join
        expected_active = 1'b0;
        if (read_completed != (reads_before + 1)) begin
            $fatal(1, "simultaneous read did not complete exactly once");
        end

        // Deterministic randomized mix of ordinary writes and command alias
        // submissions under independent AW/W/B backpressure.
        random_q = 32'hc001_d00d;
        for (index = 0; index < 128; index = index + 1) begin
            random_q = xorshift32(random_q);
            if (random_q[0]) begin
                source_data[0] = {random_q, xorshift32(random_q)};
                source_strb[0] = random_q[15:8];
                source_last[0] = 1'b1;
                case (index % 17)
                    0: random_response = RESP_SLVERR;
                    1: random_response = RESP_DECERR;
                    default: random_response = RESP_OKAY;
                endcase
                configure_expected(8'(index),
                    64'h0000_0000_9000_0000 + 64'(index * 8),
                    8'd0, random_q[18:16], random_q[20:19],
                    random_q[21], random_q[25:22], random_q[28:26],
                    random_q[31:28], 1, random_response,
                    integer'(random_q[4:2]));
                issue_write(8'(index),
                    64'h0000_0000_9000_0000 + 64'(index * 8),
                    8'd0, random_q[18:16], random_q[20:19],
                    random_q[21], random_q[25:22], random_q[28:26],
                    random_q[31:28], 1, integer'(random_q[6:5]) % 3);
                accept_response(8'(index), random_response,
                                integer'(random_q[9:7]));
                expected_active = 1'b0;
            end else begin
                random_word0 = {random_q, xorshift32(random_q)};
                random_q = xorshift32(random_q ^ 32'h55aa_0ff0);
                random_word1 = {xorshift32(random_q), random_q};
                local_alias_write(WORD0_ADDR, random_word0, 8'hff,
                                  8'(index), integer'(random_q[1:0]) % 3,
                                  RESP_OKAY);
                local_alias_write(WORD1_ADDR, random_word1, 8'hff,
                                  8'(index + 1),
                                  integer'(random_q[3:2]) % 3, RESP_OKAY);
                submit_command(random_word0, random_word1,
                               8'(index + 2), RESP_OKAY,
                               integer'(random_q[5:4]) % 3,
                               integer'(random_q[8:6]));
            end
        end

        // Reset independently clears a captured AW.
        send_aw(8'h40, WORD0_ADDR, 8'd0, 3'd3, 2'b01, 1'b0,
                4'h0, 3'h0, 4'h0, 0);
        if (s_axi_awready_o) begin
            $fatal(1, "AW-only capture was not retained");
        end
        pulse_reset();

        // Reset independently clears a captured W.
        source_data[0] = 64'h1234;
        source_strb[0] = 8'hff;
        source_last[0] = 1'b1;
        send_w_burst(1, 0);
        if (s_axi_wready_o) begin
            $fatal(1, "W-only capture was not retained");
        end
        pulse_reset();

        // Reset a launched command before downstream AW/W acceptance.
        local_alias_write(WORD0_ADDR, 64'h1111_2222_3333_4444,
                          8'hff, 8'h50, 0, RESP_OKAY);
        local_alias_write(WORD1_ADDR, 64'h5555_6666_7777_8888,
                          8'hff, 8'h51, 1, RESP_OKAY);
        source_data[0] = 64'h1111_2222_3333_4444;
        source_strb[0] = 8'hff;
        source_last[0] = 1'b0;
        source_data[1] = 64'h5555_6666_7777_8888;
        source_strb[1] = 8'hff;
        source_last[1] = 1'b1;
        configure_expected(8'h52, CMD_ADDR, 8'd1, 3'd3, 2'b00, 1'b0,
                           4'ha, 3'h5, 4'hc, 2, RESP_OKAY, 20);
        source_data[0] = 64'd1;
        source_strb[0] = 8'h01;
        source_last[0] = 1'b1;
        force_aw_stall = 1'b1;
        force_w_stall = 1'b1;
        issue_write(8'h52, SUBMIT_ADDR, 8'd0, 3'd3, 2'b01, 1'b0,
                    4'ha, 3'h5, 4'hc, 1, 0);
        wait (m_axi_awvalid_o && m_axi_wvalid_o);
        pulse_reset();
        force_aw_stall = 1'b0;
        force_w_stall = 1'b0;
        local_alias_write(SUBMIT_ADDR, 64'd1, 8'h01,
                          8'h53, 0, RESP_SLVERR);

        // Reset after AW and both W beats, while downstream B is delayed.
        local_alias_write(WORD0_ADDR, 64'h9999_aaaa_bbbb_cccc,
                          8'hff, 8'h60, 0, RESP_OKAY);
        local_alias_write(WORD1_ADDR, 64'hdddd_eeee_ffff_0001,
                          8'hff, 8'h61, 1, RESP_OKAY);
        source_data[0] = 64'h9999_aaaa_bbbb_cccc;
        source_strb[0] = 8'hff;
        source_last[0] = 1'b0;
        source_data[1] = 64'hdddd_eeee_ffff_0001;
        source_strb[1] = 8'hff;
        source_last[1] = 1'b1;
        configure_expected(8'h62, CMD_ADDR, 8'd1, 3'd3, 2'b00, 1'b0,
                           4'ha, 3'h5, 4'hc, 2, RESP_OKAY, 100);
        source_data[0] = 64'd1;
        source_strb[0] = 8'h01;
        source_last[0] = 1'b1;
        issue_write(8'h62, SUBMIT_ADDR, 8'd0, 3'd3, 2'b01, 1'b0,
                    4'ha, 3'h5, 4'hc, 1, 0);
        wait ((downstream_aw_count == 1) && (downstream_w_count == 2));
        if (!m_axi_bready_o) begin
            $fatal(1, "adapter did not enter downstream B wait");
        end
        pulse_reset();

        $display("tb_npu_soc_write_adapter PASS tests=%0d downstream=%0d reads=%0d",
                 test_count, downstream_completed, read_completed);
        $finish;
    end

    initial begin
        #5ms;
        $fatal(1, "npu_soc_write_adapter regression timeout");
    end

endmodule
