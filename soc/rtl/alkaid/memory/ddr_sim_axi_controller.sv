/*
 The MIT License (MIT)

 Copyright (c) 2026 Yusen Wang

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.
*/

`timescale 1ns/1ps

// This model is a simulation-only target.  Hardware builds use the external
// DDR AXI target, whose implementation is supplied by the Vivado MIG flow.
`ifndef SYNTHESIS

// -----------------------------------------------------------------------------
// Sparse AXI4-Full DDR simulation target
// -----------------------------------------------------------------------------
// This is a behavioural external-memory target, rather than a DDR PHY.  Its
// address aperture is large (2 GiB by default) but its simulation backing store
// is sparse: unread locations return zero and only written bus words consume
// host memory.  Consequently a 2 GiB target does not allocate 2 GiB of the
// simulator's address space.
//
// ENABLE_DDR_TIMING=0 turns the target into a conventional large RAM model:
// read data and B responses appear one clock after the relevant transaction.
// With timing enabled, the first beat of each burst uses an open-page model:
//   closed bank : tRCD + tCL
//   row hit     :       tCL
//   row conflict: tRP + tRCD + tCL
// Consecutive beats are separated by tCCD.  Bank selection is interleaved below
// the row field, so sequential ROW_BYTES regions visit consecutive banks.  The
// model accepts one read burst and one write burst at a time; this intentionally
// keeps AXI ordering deterministic while exposing the latency differences that
// software and cache experiments need.
// -----------------------------------------------------------------------------
module ddr_sim_axi_controller #(
    parameter int C_S_AXI_ID_WIDTH   = 4,
    parameter int C_S_AXI_DATA_WIDTH = 64,
    parameter int C_S_AXI_ADDR_WIDTH = 64,
    parameter logic [63:0] BASE_ADDR = 64'h0000_0010_0000_0000,
    parameter logic [63:0] MEMORY_BYTES = 64'd2 * 1024 * 1024 * 1024,
    parameter bit ENABLE_DDR_TIMING = 1'b1,
    parameter int unsigned BANK_COUNT = 8,
    parameter int unsigned CHANNEL_COUNT = 1,
    parameter int unsigned CHANNEL_INTERLEAVE_BYTES = 256,
    parameter int unsigned ROW_BYTES = 8192,
    parameter int unsigned DDR_T_RCD = 6,
    parameter int unsigned DDR_T_CL  = 6,
    parameter int unsigned DDR_T_RP  = 6,
    parameter int unsigned DDR_T_CCD = 2,
    // Keep several read bursts in flight so the simulation target exposes
    // the same latency hiding opportunity as the NPU MIF read ring.  Data is
    // still returned strictly in AR order, therefore this does not change
    // the AXI ordering contract.
    parameter int unsigned READ_QUEUE_DEPTH = 8
) (
    input  wire                              S_AXI_ACLK,
    input  wire                              S_AXI_ARESETN,

    input  wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_AWID,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     S_AXI_AWADDR,
    input  wire [7:0]                        S_AXI_AWLEN,
    input  wire [2:0]                        S_AXI_AWSIZE,
    input  wire [1:0]                        S_AXI_AWBURST,
    input  wire                              S_AXI_AWLOCK,
    input  wire [3:0]                        S_AXI_AWCACHE,
    input  wire [2:0]                        S_AXI_AWPROT,
    input  wire [3:0]                        S_AXI_AWQOS,
    input  wire                              S_AXI_AWVALID,
    output wire                              S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0]     S_AXI_WDATA,
    input  wire [C_S_AXI_DATA_WIDTH/8-1:0]   S_AXI_WSTRB,
    input  wire                              S_AXI_WLAST,
    input  wire                              S_AXI_WVALID,
    output wire                              S_AXI_WREADY,
    output wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_BID,
    output wire [1:0]                        S_AXI_BRESP,
    output wire                              S_AXI_BVALID,
    input  wire                              S_AXI_BREADY,

    input  wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_ARID,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     S_AXI_ARADDR,
    input  wire [7:0]                        S_AXI_ARLEN,
    input  wire [2:0]                        S_AXI_ARSIZE,
    input  wire [1:0]                        S_AXI_ARBURST,
    input  wire                              S_AXI_ARLOCK,
    input  wire [3:0]                        S_AXI_ARCACHE,
    input  wire [2:0]                        S_AXI_ARPROT,
    input  wire [3:0]                        S_AXI_ARQOS,
    input  wire                              S_AXI_ARVALID,
    output wire                              S_AXI_ARREADY,
    output wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_RID,
    output wire [C_S_AXI_DATA_WIDTH-1:0]     S_AXI_RDATA,
    output wire [1:0]                        S_AXI_RRESP,
    output wire                              S_AXI_RLAST,
    output wire                              S_AXI_RVALID,
    input  wire                              S_AXI_RREADY
);
    localparam int unsigned BYTE_LANES = C_S_AXI_DATA_WIDTH / 8;
    localparam int unsigned BYTE_SHIFT = $clog2(BYTE_LANES);
    localparam int unsigned BANK_BITS = (BANK_COUNT <= 1) ? 1 : $clog2(BANK_COUNT);
    localparam int unsigned TOTAL_BANKS = BANK_COUNT * CHANNEL_COUNT;
    localparam int unsigned TOTAL_BANK_BITS = (TOTAL_BANKS <= 1) ? 1 : $clog2(TOTAL_BANKS);
    localparam int unsigned CHANNEL_SHIFT = $clog2(CHANNEL_INTERLEAVE_BYTES);
    localparam int unsigned ROW_SHIFT = $clog2(ROW_BYTES);
    localparam logic [63:0] MAX_MEMORY_BYTES = 64'd16 * 1024 * 1024 * 1024;

`ifdef NPU_SOC_DDR_DPI
    // Large deployment images stay mmap-backed in the Verilator host.  AXI
    // transactions still cross the complete SoC interconnect and this target;
    // DPI only replaces the sparse byte store behind the controller.
    import "DPI-C" function longint unsigned npu_soc_ddr_read_word(
        input longint unsigned byte_offset);
    import "DPI-C" function void npu_soc_ddr_write_word(
        input longint unsigned byte_offset,
        input longint unsigned data);
`endif

    // An integral-key associative array is deliberately kept out of synthesis.
    // Vivado still elaborates the AXI protocol shell when this source is packed,
    // while RTL simulators obtain a genuinely sparse 2 GiB backing store.
`ifndef SYNTHESIS
    logic [C_S_AXI_DATA_WIDTH-1:0] sparse_mem [longint unsigned];
`endif

    reg [TOTAL_BANKS-1:0] bank_open_q;
    reg [63:0] bank_row_q [0:TOTAL_BANKS-1];

    reg w_active_q;
    reg [C_S_AXI_ID_WIDTH-1:0] w_id_q;
    reg [C_S_AXI_ADDR_WIDTH-1:0] w_addr_q;
    reg [C_S_AXI_ADDR_WIDTH-1:0] w_start_q;
    reg [7:0] w_len_q;
    reg [7:0] w_left_q;
    reg [2:0] w_size_q;
    reg [1:0] w_burst_q;
    reg [15:0] w_response_latency_q;
    reg w_error_q;

    reg b_pending_q;
    reg [15:0] b_wait_q;
    reg b_valid_q;
    reg [C_S_AXI_ID_WIDTH-1:0] b_id_q;
    reg [1:0] b_resp_q;

    reg r_active_q;
    reg [C_S_AXI_ID_WIDTH-1:0] r_id_q;
    reg [C_S_AXI_ADDR_WIDTH-1:0] r_addr_q;
    reg [C_S_AXI_ADDR_WIDTH-1:0] r_start_q;
    reg [7:0] r_len_q;
    reg [7:0] r_left_q;
    reg [2:0] r_size_q;
    reg [1:0] r_burst_q;
    reg [15:0] r_wait_q;
    reg r_valid_q;
    reg [C_S_AXI_ID_WIDTH-1:0] r_id_response_q;
    reg [C_S_AXI_DATA_WIDTH-1:0] r_data_q;
    reg [1:0] r_resp_q;
    reg r_last_q;

    // Accepted bursts wait in a small FIFO behind the active burst.  The
    // previous model had a single pending slot, which made a MIF with eight
    // outstanding entries effectively serialize every DDR first-word
    // latency.  A fixed-depth FIFO keeps the model synthesizable in shape
    // (the whole target is simulation-only) and preserves in-order R data.
    localparam int unsigned READ_QUEUE_PTR_W =
        (READ_QUEUE_DEPTH <= 1) ? 1 : $clog2(READ_QUEUE_DEPTH);
    localparam int unsigned READ_QUEUE_COUNT_W = $clog2(READ_QUEUE_DEPTH + 1);
    reg [C_S_AXI_ID_WIDTH-1:0] r_pending_id_q [0:READ_QUEUE_DEPTH-1];
    reg [C_S_AXI_ADDR_WIDTH-1:0] r_pending_addr_q [0:READ_QUEUE_DEPTH-1];
    reg [7:0] r_pending_len_q [0:READ_QUEUE_DEPTH-1];
    reg [2:0] r_pending_size_q [0:READ_QUEUE_DEPTH-1];
    reg [1:0] r_pending_burst_q [0:READ_QUEUE_DEPTH-1];
    reg [15:0] r_pending_wait_q [0:READ_QUEUE_DEPTH-1];
    reg [READ_QUEUE_PTR_W-1:0] r_pending_head_q;
    reg [READ_QUEUE_PTR_W-1:0] r_pending_tail_q;
    reg [READ_QUEUE_COUNT_W-1:0] r_pending_count_q;

    function automatic [C_S_AXI_ADDR_WIDTH-1:0] burst_next_addr(
        input [C_S_AXI_ADDR_WIDTH-1:0] current,
        input [C_S_AXI_ADDR_WIDTH-1:0] start,
        input [7:0] len,
        input [2:0] size,
        input [1:0] burst
    );
        reg [C_S_AXI_ADDR_WIDTH-1:0] bytes_per_beat;
        reg [C_S_AXI_ADDR_WIDTH-1:0] wrap_bytes;
        reg [C_S_AXI_ADDR_WIDTH-1:0] wrap_base;
        reg [C_S_AXI_ADDR_WIDTH-1:0] candidate;
        begin
            bytes_per_beat = {{(C_S_AXI_ADDR_WIDTH-1){1'b0}}, 1'b1} << size;
            candidate = current + bytes_per_beat;
            case (burst)
                2'b00: burst_next_addr = current;
                2'b10: begin
                    wrap_bytes = ({{(C_S_AXI_ADDR_WIDTH-8){1'b0}}, len} + 1'b1) << size;
                    wrap_base = start & ~(wrap_bytes - 1'b1);
                    burst_next_addr = ((candidate & ~(wrap_bytes - 1'b1)) != wrap_base) ?
                                      wrap_base : candidate;
                end
                default: burst_next_addr = candidate;
            endcase
        end
    endfunction

    function automatic [63:0] address_offset(input [C_S_AXI_ADDR_WIDTH-1:0] addr);
        reg [63:0] full_addr;
        begin
            full_addr = addr;
            address_offset = full_addr - BASE_ADDR;
        end
    endfunction

    function automatic address_in_range(input [C_S_AXI_ADDR_WIDTH-1:0] addr);
        reg [63:0] full_addr;
        begin
            full_addr = addr;
            address_in_range = (full_addr >= BASE_ADDR) &&
                               ((full_addr - BASE_ADDR) < MEMORY_BYTES);
        end
    endfunction

    // 两通道按固定大小交错；仅行/bank 计时使用通道内地址，存储仍按系统 byte 地址。
    function automatic [63:0] channel_offset(input [C_S_AXI_ADDR_WIDTH-1:0] addr);
        reg [63:0] offset;
        begin
            offset = address_offset(addr);
            channel_offset = CHANNEL_COUNT == 2
                ? ((offset >> (CHANNEL_SHIFT+1)) << CHANNEL_SHIFT)
                    | (offset & (64'(CHANNEL_INTERLEAVE_BYTES)-1))
                : offset;
        end
    endfunction

    function automatic [TOTAL_BANK_BITS-1:0] address_bank(input [C_S_AXI_ADDR_WIDTH-1:0] addr);
        reg [63:0] offset;
        begin
            offset = address_offset(addr);
            // BANK_COUNT is constrained to a power of two, so truncating the
            // low BANK_BITS after the column field is exactly modulo-bank
            // selection and avoids a generic divider in the model shell.
            if (CHANNEL_COUNT == 2)
                address_bank = TOTAL_BANK_BITS'(((offset >> CHANNEL_SHIFT) & 1) * BANK_COUNT
                    + ((channel_offset(addr) >> ROW_SHIFT) & (BANK_COUNT-1)));
            else address_bank = TOTAL_BANK_BITS'(offset >> ROW_SHIFT);
        end
    endfunction

    function automatic [63:0] address_row(input [C_S_AXI_ADDR_WIDTH-1:0] addr);
        reg [63:0] offset;
        begin
            offset = address_offset(addr);
            address_row = channel_offset(addr) >> (ROW_SHIFT + BANK_BITS);
        end
    endfunction

    function automatic [15:0] first_access_latency(input [C_S_AXI_ADDR_WIDTH-1:0] addr);
        reg [TOTAL_BANK_BITS-1:0] bank;
        reg [63:0] row;
        begin
            if (!ENABLE_DDR_TIMING) begin
                first_access_latency = 16'd1;
            end else begin
                bank = address_bank(addr);
                row = address_row(addr);
                if (bank_open_q[bank] && (bank_row_q[bank] == row)) begin
                    first_access_latency = 16'(DDR_T_CL);
                end else if (bank_open_q[bank]) begin
                    first_access_latency = 16'(DDR_T_RP + DDR_T_RCD + DDR_T_CL);
                end else begin
                    first_access_latency = 16'(DDR_T_RCD + DDR_T_CL);
                end
            end
        end
    endfunction

    function automatic [15:0] next_beat_latency;
        begin
            next_beat_latency = ENABLE_DDR_TIMING ? 16'(DDR_T_CCD) : 16'd1;
        end
    endfunction

    function automatic longint unsigned word_key(input [C_S_AXI_ADDR_WIDTH-1:0] addr);
        begin
            word_key = address_offset(addr) >> BYTE_SHIFT;
        end
    endfunction

    function automatic [C_S_AXI_DATA_WIDTH-1:0] merge_wstrb(
        input [C_S_AXI_DATA_WIDTH-1:0] old_data,
        input [C_S_AXI_DATA_WIDTH-1:0] new_data,
        input [BYTE_LANES-1:0] strb
    );
        integer byte_idx;
        begin
            merge_wstrb = old_data;
            for (byte_idx = 0; byte_idx < BYTE_LANES; byte_idx = byte_idx + 1) begin
                if (strb[byte_idx]) begin
                    merge_wstrb[byte_idx*8 +: 8] = new_data[byte_idx*8 +: 8];
                end
            end
        end
    endfunction

    function automatic [C_S_AXI_DATA_WIDTH-1:0] memory_read(input [C_S_AXI_ADDR_WIDTH-1:0] addr);
`ifndef SYNTHESIS
        longint unsigned key;
`endif
        begin
            if (!address_in_range(addr)) begin
                memory_read = '0;
            end else begin
`ifndef SYNTHESIS
`ifdef NPU_SOC_DDR_DPI
                // DPI 存储字为 64 bit，宽 AXI 拍必须读取全部子字，不能隐式补零高位。
                for (integer word_index=0; word_index<C_S_AXI_DATA_WIDTH/64; word_index++)
                    memory_read[word_index*64 +: 64] = npu_soc_ddr_read_word(
                        (address_offset(addr) & ~(64'(BYTE_LANES-1))) + 64'(word_index*8));
`else
                key = word_key(addr);
                memory_read = sparse_mem.exists(key) ? sparse_mem[key] : '0;
`endif
`else
                // This target is simulation-only.  Retain a deterministic
                // zero-read stub for synthesis and IP-packaging elaboration.
                memory_read = '0;
`endif
            end
        end
    endfunction

    wire aw_fire = S_AXI_AWVALID && S_AXI_AWREADY;
    wire w_fire = S_AXI_WVALID && S_AXI_WREADY;
    wire ar_fire = S_AXI_ARVALID && S_AXI_ARREADY;
    wire b_fire = S_AXI_BVALID && S_AXI_BREADY;
    wire r_fire = S_AXI_RVALID && S_AXI_RREADY;
    wire w_last_expected = (w_left_q == 0);
    wire [C_S_AXI_ADDR_WIDTH-1:0] r_next_addr =
        burst_next_addr(r_addr_q, r_start_q, r_len_q,
                        r_size_q, r_burst_q);

    assign S_AXI_AWREADY = !w_active_q && !b_pending_q && !b_valid_q;
    assign S_AXI_WREADY = w_active_q && !b_pending_q && !b_valid_q;
    assign S_AXI_BID = b_id_q;
    assign S_AXI_BRESP = b_resp_q;
    assign S_AXI_BVALID = b_valid_q;

    // Do not accept on the active last-beat handshake.  A lookahead request
    // has the entire preceding burst in which to enter the pending slot, and
    // excluding this one ambiguous cycle keeps promotion deterministic.
    assign S_AXI_ARREADY = (r_pending_count_q < READ_QUEUE_COUNT_W'(READ_QUEUE_DEPTH)) &&
        (!r_active_q || !(r_valid_q && r_last_q));
    assign S_AXI_RID = r_id_response_q;
    assign S_AXI_RDATA = r_data_q;
    assign S_AXI_RRESP = r_resp_q;
    assign S_AXI_RLAST = r_last_q;
    assign S_AXI_RVALID = r_valid_q;

    integer bank_index;
`ifndef SYNTHESIS
    reg [C_S_AXI_DATA_WIDTH-1:0] write_old_word;
`endif

    initial begin
        if (!(C_S_AXI_DATA_WIDTH==64 || C_S_AXI_DATA_WIDTH==128 || C_S_AXI_DATA_WIDTH==256))
            $fatal(1,"DDR data width must be 64, 128 or 256");
        if (!(CHANNEL_COUNT==1 || CHANNEL_COUNT==2) ||
            CHANNEL_INTERLEAVE_BYTES<BYTE_LANES ||
            (CHANNEL_INTERLEAVE_BYTES & (CHANNEL_INTERLEAVE_BYTES-1))!=0)
            $fatal(1,"DDR channel configuration is invalid");
        if ((BANK_COUNT & (BANK_COUNT - 1)) != 0) begin
            $fatal(1, "ddr_sim_axi_controller: BANK_COUNT must be a power of two");
        end
        if ((ROW_BYTES & (ROW_BYTES - 1)) != 0 || ROW_BYTES < BYTE_LANES) begin
            $fatal(1, "ddr_sim_axi_controller: ROW_BYTES must be a power of two and at least one bus word");
        end
        if (MEMORY_BYTES == 0 || MEMORY_BYTES > MAX_MEMORY_BYTES) begin
            $fatal(1, "ddr_sim_axi_controller: MEMORY_BYTES must be in 1..MAX_MEMORY_BYTES");
        end
        if (READ_QUEUE_DEPTH == 0 || READ_QUEUE_DEPTH > 16) begin
            $fatal(1, "ddr_sim_axi_controller: READ_QUEUE_DEPTH must be in 1..16");
        end
    end

    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            bank_open_q <= '0;
            for (bank_index = 0; bank_index < TOTAL_BANKS; bank_index = bank_index + 1) begin
                bank_row_q[bank_index] <= '0;
            end
            w_active_q <= 1'b0;
            w_id_q <= '0;
            w_addr_q <= '0;
            w_start_q <= '0;
            w_len_q <= '0;
            w_left_q <= '0;
            w_size_q <= '0;
            w_burst_q <= '0;
            w_response_latency_q <= 16'd1;
            w_error_q <= 1'b0;
            b_pending_q <= 1'b0;
            b_wait_q <= '0;
            b_valid_q <= 1'b0;
            b_id_q <= '0;
            b_resp_q <= 2'b00;
            r_active_q <= 1'b0;
            r_id_q <= '0;
            r_addr_q <= '0;
            r_start_q <= '0;
            r_len_q <= '0;
            r_left_q <= '0;
            r_size_q <= '0;
            r_burst_q <= '0;
            r_wait_q <= '0;
            r_valid_q <= 1'b0;
            r_id_response_q <= '0;
            r_data_q <= '0;
            r_resp_q <= 2'b00;
            r_last_q <= 1'b0;
            r_pending_head_q <= '0;
            r_pending_tail_q <= '0;
            r_pending_count_q <= '0;
            for (integer pending_index = 0;
                 pending_index < READ_QUEUE_DEPTH; pending_index = pending_index + 1) begin
                r_pending_id_q[pending_index] <= '0;
                r_pending_addr_q[pending_index] <= '0;
                r_pending_len_q[pending_index] <= '0;
                r_pending_size_q[pending_index] <= '0;
                r_pending_burst_q[pending_index] <= '0;
                r_pending_wait_q[pending_index] <= '0;
            end
        end else begin
            // Address commands accepted behind the active burst continue
            // through their first-word latency in parallel with R data.  This
            // is the latency hiding provided by a real DDR command queue; the
            // response channel itself remains strictly ordered below.
            for (integer pending_index = 0;
                 pending_index < READ_QUEUE_DEPTH; pending_index = pending_index + 1) begin
                if (r_pending_wait_q[pending_index] != 0)
                    r_pending_wait_q[pending_index] <=
                        r_pending_wait_q[pending_index] - 1'b1;
            end
            if (aw_fire) begin
                w_active_q <= 1'b1;
                w_id_q <= S_AXI_AWID;
                w_addr_q <= S_AXI_AWADDR;
                w_start_q <= S_AXI_AWADDR;
                w_len_q <= S_AXI_AWLEN;
                w_left_q <= S_AXI_AWLEN;
                w_size_q <= S_AXI_AWSIZE;
                w_burst_q <= S_AXI_AWBURST;
                w_response_latency_q <= first_access_latency(S_AXI_AWADDR);
                w_error_q <= !address_in_range(S_AXI_AWADDR);
                bank_open_q[address_bank(S_AXI_AWADDR)] <= 1'b1;
                bank_row_q[address_bank(S_AXI_AWADDR)] <= address_row(S_AXI_AWADDR);
            end

            if (ar_fire && r_active_q) begin
                r_pending_id_q[r_pending_tail_q] <= S_AXI_ARID;
                r_pending_addr_q[r_pending_tail_q] <= S_AXI_ARADDR;
                r_pending_len_q[r_pending_tail_q] <= S_AXI_ARLEN;
                r_pending_size_q[r_pending_tail_q] <= S_AXI_ARSIZE;
                r_pending_burst_q[r_pending_tail_q] <= S_AXI_ARBURST;
                r_pending_wait_q[r_pending_tail_q] <=
                    (first_access_latency(S_AXI_ARADDR) > 1)
                        ? first_access_latency(S_AXI_ARADDR) - 16'd2 : 16'd0;
                r_pending_tail_q <= r_pending_tail_q == READ_QUEUE_PTR_W'(READ_QUEUE_DEPTH - 1)
                    ? '0 : r_pending_tail_q + 1'b1;
                r_pending_count_q <= r_pending_count_q + 1'b1;
            end else if (ar_fire) begin
                r_active_q <= 1'b1;
                r_id_q <= S_AXI_ARID;
                r_addr_q <= S_AXI_ARADDR;
                r_start_q <= S_AXI_ARADDR;
                r_len_q <= S_AXI_ARLEN;
                r_left_q <= S_AXI_ARLEN;
                r_size_q <= S_AXI_ARSIZE;
                r_burst_q <= S_AXI_ARBURST;
                if (first_access_latency(S_AXI_ARADDR) <= 1) begin
                    r_wait_q <= '0;
                    r_valid_q <= 1'b1;
                    r_id_response_q <= S_AXI_ARID;
                    r_data_q <= memory_read(S_AXI_ARADDR);
                    r_resp_q <= address_in_range(S_AXI_ARADDR) ? 2'b00 : 2'b11;
                    r_last_q <= (S_AXI_ARLEN == 0);
                end else begin
                    /* r_valid_q becomes visible during the cycle after the
                     * counter expires, so subtract two to model an exact
                     * address-to-first-data latency. */
                    r_wait_q <= first_access_latency(S_AXI_ARADDR) - 16'd2;
                end
                bank_open_q[address_bank(S_AXI_ARADDR)] <= 1'b1;
                bank_row_q[address_bank(S_AXI_ARADDR)] <= address_row(S_AXI_ARADDR);
            end

            if (w_fire) begin
`ifndef SYNTHESIS
                if (address_in_range(w_addr_q)) begin
                    write_old_word = memory_read(w_addr_q);
`ifdef NPU_SOC_DDR_DPI
                    write_old_word = merge_wstrb(write_old_word, S_AXI_WDATA, S_AXI_WSTRB);
                    for (integer word_index=0; word_index<C_S_AXI_DATA_WIDTH/64; word_index++)
                        if (|S_AXI_WSTRB[word_index*8 +: 8])
                            npu_soc_ddr_write_word(
                                (address_offset(w_addr_q) & ~(64'(BYTE_LANES-1))) + 64'(word_index*8),
                                write_old_word[word_index*64 +: 64]);
`else
                    sparse_mem[word_key(w_addr_q)] = merge_wstrb(
                        write_old_word, S_AXI_WDATA, S_AXI_WSTRB);
`endif
                end
`endif
                if (w_last_expected) begin
                    w_active_q <= 1'b0;
                    b_pending_q <= 1'b1;
                    b_wait_q <= (w_response_latency_q > 0) ?
                                w_response_latency_q - 1'b1 : '0;
                    b_id_q <= w_id_q;
                    b_resp_q <= (w_error_q || !address_in_range(w_addr_q) ||
                                 (S_AXI_WLAST != 1'b1)) ? 2'b10 : 2'b00;
                end else begin
                    w_addr_q <= burst_next_addr(w_addr_q, w_start_q, w_len_q,
                                                 w_size_q, w_burst_q);
                    w_left_q <= w_left_q - 1'b1;
                    w_error_q <= w_error_q || !address_in_range(w_addr_q);
                end
            end

            if (b_valid_q && b_fire) begin
                b_valid_q <= 1'b0;
            end
            if (!b_valid_q && b_pending_q) begin
                if (b_wait_q == 0) begin
                    b_valid_q <= 1'b1;
                    b_pending_q <= 1'b0;
                end else begin
                    b_wait_q <= b_wait_q - 1'b1;
                end
            end

            if (r_valid_q && r_fire) begin
                if (r_last_q) begin
                    if (r_pending_count_q != 0) begin
                        r_active_q <= 1'b1;
                        r_id_q <= r_pending_id_q[r_pending_head_q];
                        r_addr_q <= r_pending_addr_q[r_pending_head_q];
                        r_start_q <= r_pending_addr_q[r_pending_head_q];
                        r_len_q <= r_pending_len_q[r_pending_head_q];
                        r_left_q <= r_pending_len_q[r_pending_head_q];
                        r_size_q <= r_pending_size_q[r_pending_head_q];
                        r_burst_q <= r_pending_burst_q[r_pending_head_q];
                        r_pending_head_q <= r_pending_head_q == READ_QUEUE_PTR_W'(READ_QUEUE_DEPTH - 1)
                            ? '0 : r_pending_head_q + 1'b1;
                        r_pending_count_q <= r_pending_count_q - 1'b1;
                        if (r_pending_wait_q[r_pending_head_q] == 0) begin
                            r_wait_q <= '0;
                            r_valid_q <= 1'b1;
                            r_id_response_q <= r_pending_id_q[r_pending_head_q];
                            r_data_q <= memory_read(r_pending_addr_q[r_pending_head_q]);
                            r_resp_q <= address_in_range(r_pending_addr_q[r_pending_head_q])
                                ? 2'b00 : 2'b11;
                            r_last_q <= (r_pending_len_q[r_pending_head_q] == 0);
                        end else begin
                            r_valid_q <= 1'b0;
                            r_wait_q <= r_pending_wait_q[r_pending_head_q];
                        end
                        bank_open_q[address_bank(r_pending_addr_q[r_pending_head_q])] <= 1'b1;
                        bank_row_q[address_bank(r_pending_addr_q[r_pending_head_q])] <=
                            address_row(r_pending_addr_q[r_pending_head_q]);
                    end else begin
                        r_valid_q <= 1'b0;
                        r_active_q <= 1'b0;
                    end
                end else if (next_beat_latency() <= 1) begin
                    /* AXI permits every beat of a burst to handshake in
                     * consecutive cycles.  Keep RVALID asserted and advance
                     * the payload directly instead of injecting a model-only
                     * bubble after every accepted beat. */
                    r_addr_q <= r_next_addr;
                    r_left_q <= r_left_q - 1'b1;
                    r_wait_q <= '0;
                    r_id_response_q <= r_id_q;
                    r_data_q <= memory_read(r_next_addr);
                    r_resp_q <= address_in_range(r_next_addr) ? 2'b00 : 2'b11;
                    r_last_q <= (r_left_q == 1);
                end else begin
                    r_valid_q <= 1'b0;
                    r_addr_q <= r_next_addr;
                    r_left_q <= r_left_q - 1'b1;
                    r_wait_q <= next_beat_latency() - 16'd2;
                end
            end else if (r_active_q && !r_valid_q) begin
                if (r_wait_q == 0) begin
                    r_valid_q <= 1'b1;
                    r_id_response_q <= r_id_q;
                    r_data_q <= memory_read(r_addr_q);
                    r_resp_q <= address_in_range(r_addr_q) ? 2'b00 : 2'b11;
                    r_last_q <= (r_left_q == 0);
                end else begin
                    r_wait_q <= r_wait_q - 1'b1;
                end
            end
        end
    end

    // Attributes are deliberately retained on the port for a protocol-faithful
    // AXI4-Full target.  This model does not assign cache/QoS policy.
    wire unused_attrs = &{1'b0, S_AXI_AWLOCK, S_AXI_AWCACHE, S_AXI_AWPROT,
                          S_AXI_AWQOS, S_AXI_ARLOCK, S_AXI_ARCACHE,
                          S_AXI_ARPROT, S_AXI_ARQOS};

endmodule

`endif
