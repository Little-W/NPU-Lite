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
 */

`include "defines.svh"

`timescale 1ns/1ps

// Native AXI4-Full RAM slave.  Address descriptors are queued independently
// from data/response channels, so AR and AW may be accepted while earlier
// bursts are still executing.  Responses are completed in acceptance order,
// which is a legal conservative AXI4 ordering policy.
module gnrl_ram_axi #(
    parameter integer ADDR_WIDTH = 16,
    parameter integer DATA_WIDTH = 32,
    parameter bit     INIT_MEM = 1'b1,
    parameter         INIT_FILE = "prog.mem",
    parameter integer C_S_AXI_ID_WIDTH   = 4,
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 16,
    parameter integer OUTSTANDING_DEPTH  = 8
) (
    input  wire                                S_AXI_ACLK,
    input  wire                                S_AXI_ARESETN,

    input  wire [C_S_AXI_ID_WIDTH-1:0]         S_AXI_AWID,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]       S_AXI_AWADDR,
    input  wire [7:0]                          S_AXI_AWLEN,
    input  wire [2:0]                          S_AXI_AWSIZE,
    input  wire [1:0]                          S_AXI_AWBURST,
    input  wire                                S_AXI_AWLOCK,
    input  wire [3:0]                          S_AXI_AWCACHE,
    input  wire [2:0]                          S_AXI_AWPROT,
    input  wire [3:0]                          S_AXI_AWQOS,
    input  wire                                S_AXI_AWVALID,
    output wire                                S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0]       S_AXI_WDATA,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1:0]   S_AXI_WSTRB,
    input  wire                                S_AXI_WLAST,
    input  wire                                S_AXI_WVALID,
    output wire                                S_AXI_WREADY,
    output wire [C_S_AXI_ID_WIDTH-1:0]         S_AXI_BID,
    output wire [1:0]                          S_AXI_BRESP,
    output wire                                S_AXI_BVALID,
    input  wire                                S_AXI_BREADY,

    input  wire [C_S_AXI_ID_WIDTH-1:0]         S_AXI_ARID,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]       S_AXI_ARADDR,
    input  wire [7:0]                          S_AXI_ARLEN,
    input  wire [2:0]                          S_AXI_ARSIZE,
    input  wire [1:0]                          S_AXI_ARBURST,
    input  wire                                S_AXI_ARLOCK,
    input  wire [3:0]                          S_AXI_ARCACHE,
    input  wire [2:0]                          S_AXI_ARPROT,
    input  wire [3:0]                          S_AXI_ARQOS,
    input  wire                                S_AXI_ARVALID,
    output wire                                S_AXI_ARREADY,
    output wire [C_S_AXI_ID_WIDTH-1:0]         S_AXI_RID,
    output wire [C_S_AXI_DATA_WIDTH-1:0]       S_AXI_RDATA,
    output wire [1:0]                          S_AXI_RRESP,
    output wire                                S_AXI_RLAST,
    output wire                                S_AXI_RVALID,
    input  wire                                S_AXI_RREADY
);

    localparam integer DATA_BYTES = C_S_AXI_DATA_WIDTH / 8;
    localparam integer ADDR_LSB = $clog2(DATA_BYTES);
    localparam integer PTR_WIDTH = (OUTSTANDING_DEPTH <= 2) ? 1 : $clog2(OUTSTANDING_DEPTH);
    localparam integer COUNT_WIDTH = $clog2(OUTSTANDING_DEPTH + 1);
    localparam integer MEM_DEPTH = (1 << (ADDR_WIDTH - ADDR_LSB));
    localparam [PTR_WIDTH-1:0] LAST_PTR = PTR_WIDTH'(OUTSTANDING_DEPTH - 1);
    localparam [COUNT_WIDTH-1:0] FULL_COUNT = COUNT_WIDTH'(OUTSTANDING_DEPTH);

    // One descriptor represents a complete burst. AXI4 W beats follow AW order.
    reg [C_S_AXI_ID_WIDTH-1:0]   w_id       [0:OUTSTANDING_DEPTH-1];
    reg [C_S_AXI_ADDR_WIDTH-1:0] w_addr     [0:OUTSTANDING_DEPTH-1];
    reg [C_S_AXI_ADDR_WIDTH-1:0] w_start    [0:OUTSTANDING_DEPTH-1];
    reg [7:0]                    w_left     [0:OUTSTANDING_DEPTH-1];
    reg [7:0]                    w_len      [0:OUTSTANDING_DEPTH-1];
    reg [2:0]                    w_size     [0:OUTSTANDING_DEPTH-1];
    reg [1:0]                    w_burst    [0:OUTSTANDING_DEPTH-1];
    reg                          w_lock     [0:OUTSTANDING_DEPTH-1];
    reg [PTR_WIDTH-1:0]          w_rd_ptr;
    reg [PTR_WIDTH-1:0]          w_wr_ptr;
    reg [COUNT_WIDTH-1:0]        w_count;

    reg [C_S_AXI_ID_WIDTH-1:0]   r_id       [0:OUTSTANDING_DEPTH-1];
    reg [C_S_AXI_ADDR_WIDTH-1:0] r_addr     [0:OUTSTANDING_DEPTH-1];
    reg [C_S_AXI_ADDR_WIDTH-1:0] r_start    [0:OUTSTANDING_DEPTH-1];
    reg [7:0]                    r_left     [0:OUTSTANDING_DEPTH-1];
    reg [7:0]                    r_len      [0:OUTSTANDING_DEPTH-1];
    reg [2:0]                    r_size     [0:OUTSTANDING_DEPTH-1];
    reg [1:0]                    r_burst    [0:OUTSTANDING_DEPTH-1];
    reg                          r_lock     [0:OUTSTANDING_DEPTH-1];
    reg [PTR_WIDTH-1:0]          r_rd_ptr;
    reg [PTR_WIDTH-1:0]          r_wr_ptr;
    reg [COUNT_WIDTH-1:0]        r_count;

    // B has its own FIFO: BREADY back-pressure never drops a completed burst.
    reg [C_S_AXI_ID_WIDTH-1:0]   b_id       [0:OUTSTANDING_DEPTH-1];
    reg [1:0]                    b_resp     [0:OUTSTANDING_DEPTH-1];
    reg [PTR_WIDTH-1:0]          b_rd_ptr;
    reg [PTR_WIDTH-1:0]          b_wr_ptr;
    reg [COUNT_WIDTH-1:0]        b_count;

    (* ram_style = "block" *) reg [DATA_WIDTH-1:0] mem_r [0:MEM_DEPTH-1];
    integer init_fd;
    integer i;

    initial begin
        if (INIT_MEM) begin
            init_fd = $fopen(INIT_FILE, "r");
            if (init_fd != 0) begin
                $fclose(init_fd);
                $readmemh(INIT_FILE, mem_r);
            end else begin
                $display("WARNING: %m could not open %s, skip RAM init.", INIT_FILE);
            end
        end
    end

    function automatic [PTR_WIDTH-1:0] ptr_inc(input [PTR_WIDTH-1:0] ptr);
        begin
            if (ptr == LAST_PTR) ptr_inc = '0;
            else                               ptr_inc = ptr + 1'b1;
        end
    endfunction

    function automatic [C_S_AXI_ADDR_WIDTH-1:0] burst_next_addr(
        input [C_S_AXI_ADDR_WIDTH-1:0] current,
        input [C_S_AXI_ADDR_WIDTH-1:0] start,
        input [7:0]                    len,
        input [2:0]                    size,
        input [1:0]                    burst
    );
        reg [C_S_AXI_ADDR_WIDTH-1:0] bytes_per_beat;
        reg [C_S_AXI_ADDR_WIDTH-1:0] wrap_bytes;
        reg [C_S_AXI_ADDR_WIDTH-1:0] wrap_base;
        reg [C_S_AXI_ADDR_WIDTH-1:0] candidate;
        begin
            bytes_per_beat = {{(C_S_AXI_ADDR_WIDTH-1){1'b0}}, 1'b1} << size;
            candidate = current + bytes_per_beat;
            case (burst)
                2'b00: burst_next_addr = current; // FIXED
                2'b10: begin                       // WRAP
                    wrap_bytes = ({{(C_S_AXI_ADDR_WIDTH-8){1'b0}}, len} + 1'b1) * bytes_per_beat;
                    wrap_base  = start & ~(wrap_bytes - 1'b1);
                    burst_next_addr = (candidate >= (wrap_base + wrap_bytes)) ?
                                      wrap_base : candidate;
                end
                default: burst_next_addr = candidate; // INCR and reserved
            endcase
        end
    endfunction

    wire aw_fire = S_AXI_AWVALID && S_AXI_AWREADY;
    wire ar_fire = S_AXI_ARVALID && S_AXI_ARREADY;
    wire b_fire  = S_AXI_BVALID && S_AXI_BREADY;
    wire r_fire  = S_AXI_RVALID && S_AXI_RREADY;
    wire w_use_new_aw = (w_count == 0) && aw_fire;
    wire w_last_expected = w_use_new_aw ? (S_AXI_AWLEN == 0) :
                           ((w_count != 0) && (w_left[w_rd_ptr] == 0));
    wire w_fire = S_AXI_WVALID && S_AXI_WREADY;
    wire write_response_push = w_fire && w_last_expected;

    wire [ADDR_WIDTH-ADDR_LSB-1:0] r_word_addr = r_addr[r_rd_ptr][ADDR_WIDTH-1:ADDR_LSB];
    wire [ADDR_WIDTH-ADDR_LSB-1:0] w_word_addr = w_use_new_aw ?
        S_AXI_AWADDR[ADDR_WIDTH-1:ADDR_LSB] : w_addr[w_rd_ptr][ADDR_WIDTH-1:ADDR_LSB];

    // Cache/protection/QoS are architecturally accepted on this RAM.  Lock is
    // retained in each descriptor, so no AXI-Lite conversion can erase it.
    wire unused_aw_attrs = &{1'b0, S_AXI_AWCACHE, S_AXI_AWPROT, S_AXI_AWQOS};
    wire unused_ar_attrs = &{1'b0, S_AXI_ARCACHE, S_AXI_ARPROT, S_AXI_ARQOS};
    wire unused_lock_bits = (w_count != 0) ? w_lock[w_rd_ptr] :
                            ((r_count != 0) ? r_lock[r_rd_ptr] : 1'b0);

    assign S_AXI_AWREADY = (w_count < FULL_COUNT);
    assign S_AXI_ARREADY = (r_count < FULL_COUNT);
    assign S_AXI_WREADY  = ((w_count != 0) || (S_AXI_AWVALID && S_AXI_AWREADY)) &&
                          (!w_last_expected || (b_count < FULL_COUNT) || b_fire);

    assign S_AXI_BVALID = (b_count != 0);
    assign S_AXI_BID    = b_id[b_rd_ptr];
    assign S_AXI_BRESP  = b_resp[b_rd_ptr];

    assign S_AXI_RVALID = (r_count != 0);
    assign S_AXI_RID    = r_id[r_rd_ptr];
    assign S_AXI_RDATA  = mem_r[r_word_addr];
    assign S_AXI_RRESP  = 2'b00;
    assign S_AXI_RLAST  = (r_count != 0) && (r_left[r_rd_ptr] == 0);

    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            w_rd_ptr <= '0;
            w_wr_ptr <= '0;
            w_count  <= '0;
            r_rd_ptr <= '0;
            r_wr_ptr <= '0;
            r_count  <= '0;
            b_rd_ptr <= '0;
            b_wr_ptr <= '0;
            b_count  <= '0;
        end else begin
            case ({aw_fire, w_fire && w_last_expected})
                2'b10: w_count <= w_count + 1'b1;
                2'b01: w_count <= w_count - 1'b1;
                default: w_count <= w_count;
            endcase
            if (aw_fire) begin
                w_id[w_wr_ptr]    <= S_AXI_AWID;
                w_addr[w_wr_ptr]  <= (w_fire && w_use_new_aw && !w_last_expected) ?
                    burst_next_addr(S_AXI_AWADDR, S_AXI_AWADDR, S_AXI_AWLEN,
                                    S_AXI_AWSIZE, S_AXI_AWBURST) : S_AXI_AWADDR;
                w_start[w_wr_ptr] <= S_AXI_AWADDR;
                w_left[w_wr_ptr]  <= (w_fire && w_use_new_aw && !w_last_expected) ?
                    S_AXI_AWLEN - 1'b1 : S_AXI_AWLEN;
                w_len[w_wr_ptr]   <= S_AXI_AWLEN;
                w_size[w_wr_ptr]  <= S_AXI_AWSIZE;
                w_burst[w_wr_ptr] <= S_AXI_AWBURST;
                w_lock[w_wr_ptr]  <= S_AXI_AWLOCK;
                w_wr_ptr <= ptr_inc(w_wr_ptr);
            end
            if (w_fire) begin
                for (i = 0; i < DATA_BYTES; i = i + 1) begin
                    if (S_AXI_WSTRB[i]) mem_r[w_word_addr][i*8+:8] <= S_AXI_WDATA[i*8+:8];
                end
                if (w_last_expected && !w_use_new_aw) begin
                    w_rd_ptr <= ptr_inc(w_rd_ptr);
                end else if (!w_use_new_aw) begin
                    w_addr[w_rd_ptr] <= burst_next_addr(
                        w_addr[w_rd_ptr], w_start[w_rd_ptr], w_len[w_rd_ptr],
                        w_size[w_rd_ptr], w_burst[w_rd_ptr]);
                    w_left[w_rd_ptr] <= w_left[w_rd_ptr] - 1'b1;
                end
            end

            case ({ar_fire, r_fire && S_AXI_RLAST})
                2'b10: r_count <= r_count + 1'b1;
                2'b01: r_count <= r_count - 1'b1;
                default: r_count <= r_count;
            endcase
            if (ar_fire) begin
                r_id[r_wr_ptr]    <= S_AXI_ARID;
                r_addr[r_wr_ptr]  <= S_AXI_ARADDR;
                r_start[r_wr_ptr] <= S_AXI_ARADDR;
                r_left[r_wr_ptr]  <= S_AXI_ARLEN;
                r_len[r_wr_ptr]   <= S_AXI_ARLEN;
                r_size[r_wr_ptr]  <= S_AXI_ARSIZE;
                r_burst[r_wr_ptr] <= S_AXI_ARBURST;
                r_lock[r_wr_ptr]  <= S_AXI_ARLOCK;
                r_wr_ptr <= ptr_inc(r_wr_ptr);
            end
            if (r_fire) begin
                if (S_AXI_RLAST) begin
                    r_rd_ptr <= ptr_inc(r_rd_ptr);
                end else begin
                    r_addr[r_rd_ptr] <= burst_next_addr(
                        r_addr[r_rd_ptr], r_start[r_rd_ptr], r_len[r_rd_ptr],
                        r_size[r_rd_ptr], r_burst[r_rd_ptr]);
                    r_left[r_rd_ptr] <= r_left[r_rd_ptr] - 1'b1;
                end
            end

            case ({write_response_push, b_fire})
                2'b10: b_count <= b_count + 1'b1;
                2'b01: b_count <= b_count - 1'b1;
                default: b_count <= b_count;
            endcase
            if (write_response_push) begin
                b_id[b_wr_ptr] <= w_use_new_aw ? S_AXI_AWID : w_id[w_rd_ptr];
                b_resp[b_wr_ptr] <= (S_AXI_WLAST == w_last_expected) ? 2'b00 : 2'b10;
                b_wr_ptr <= ptr_inc(b_wr_ptr);
            end
            if (b_fire) begin
                b_rd_ptr <= ptr_inc(b_rd_ptr);
            end
        end
    end

endmodule
