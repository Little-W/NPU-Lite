`timescale 1ns/1ps

module tb_apb_soc_dma;
    logic clk = 1'b0;
    logic reset_n = 1'b0;
    logic [11:0] paddr;
    logic [31:0] pwdata;
    logic pwrite;
    logic psel;
    logic penable;
    logic [31:0] prdata;
    logic pready;
    logic pslverr;
    logic irq;

    logic [1:0] awid;
    logic [63:0] awaddr;
    logic [7:0] awlen;
    logic [2:0] awsize;
    logic [1:0] awburst;
    logic awlock;
    logic [3:0] awcache;
    logic [2:0] awprot;
    logic [3:0] awqos;
    logic awvalid;
    logic awready;
    logic [63:0] wdata;
    logic [7:0] wstrb;
    logic wlast;
    logic wvalid;
    logic wready;
    logic [1:0] bid = 2'd0;
    logic [1:0] bresp = 2'd0;
    logic bvalid = 1'b0;
    logic bready;
    logic [1:0] arid;
    logic [63:0] araddr;
    logic [7:0] arlen;
    logic [2:0] arsize;
    logic [1:0] arburst;
    logic arlock;
    logic [3:0] arcache;
    logic [2:0] arprot;
    logic [3:0] arqos;
    logic arvalid;
    logic arready;
    logic [1:0] rid = 2'd0;
    logic [63:0] rdata = 64'd0;
    logic [1:0] rresp = 2'd0;
    logic rlast = 1'b1;
    logic rvalid = 1'b0;
    logic rready;

    logic [7:0] memory [0:8191];
    logic read_active_q;
    logic [63:0] read_address_q;
    logic [8:0] read_beats_q;
    logic [8:0] read_index_q;
    logic [2:0] read_size_q;
    logic [1:0] read_burst_q;
    logic [63:0] next_read_address;
    logic write_active_q;
    logic [63:0] write_address_q;
    logic [8:0] write_beats_q;
    logic [8:0] write_index_q;
    logic [2:0] write_size_q;
    logic [1:0] write_burst_q;
    logic [63:0] active_write_address;
    logic [1:0] write_id_q;
    logic inject_backpressure;
    logic [7:0] throttle_q;
    integer index;
    integer cycle;
    integer read_transactions;
    integer write_transactions;
    integer reads_before_fill;
    integer reads_before_aligned;
    integer writes_before_aligned;

    always #5 clk = ~clk;
    assign arready = !read_active_q && !rvalid;
    assign awready = !write_active_q && !bvalid;
    assign wready = write_active_q && !bvalid &&
        (!inject_backpressure || throttle_q[1:0] != 2'b01);
    assign next_read_address = read_address_q +
        (read_burst_q == 2'b01
            ? (64'(read_index_q + 9'd1) << read_size_q) : 64'd0);
    assign active_write_address = write_address_q +
        (write_burst_q == 2'b01
            ? (64'(write_index_q) << write_size_q) : 64'd0);

    apb_soc_dma dut (
        .clk_i(clk), .reset_n_i(reset_n),
        .paddr_i(paddr), .pwdata_i(pwdata), .pwrite_i(pwrite),
        .psel_i(psel), .penable_i(penable), .prdata_o(prdata),
        .pready_o(pready), .pslverr_o(pslverr), .irq_o(irq),
        .m_axi_awid_o(awid), .m_axi_awaddr_o(awaddr),
        .m_axi_awlen_o(awlen), .m_axi_awsize_o(awsize),
        .m_axi_awburst_o(awburst), .m_axi_awlock_o(awlock),
        .m_axi_awcache_o(awcache), .m_axi_awprot_o(awprot),
        .m_axi_awqos_o(awqos), .m_axi_awvalid_o(awvalid),
        .m_axi_awready_i(awready), .m_axi_wdata_o(wdata),
        .m_axi_wstrb_o(wstrb), .m_axi_wlast_o(wlast),
        .m_axi_wvalid_o(wvalid), .m_axi_wready_i(wready),
        .m_axi_bid_i(bid), .m_axi_bresp_i(bresp),
        .m_axi_bvalid_i(bvalid), .m_axi_bready_o(bready),
        .m_axi_arid_o(arid), .m_axi_araddr_o(araddr),
        .m_axi_arlen_o(arlen), .m_axi_arsize_o(arsize),
        .m_axi_arburst_o(arburst), .m_axi_arlock_o(arlock),
        .m_axi_arcache_o(arcache), .m_axi_arprot_o(arprot),
        .m_axi_arqos_o(arqos), .m_axi_arvalid_o(arvalid),
        .m_axi_arready_i(arready), .m_axi_rid_i(rid),
        .m_axi_rdata_i(rdata), .m_axi_rresp_i(rresp),
        .m_axi_rlast_i(rlast), .m_axi_rvalid_i(rvalid),
        .m_axi_rready_o(rready)
    );

    task automatic apb_write(input logic [7:0] address,
                             input logic [31:0] value);
        begin
            @(negedge clk);
            paddr = {4'd0, address};
            pwdata = value;
            pwrite = 1'b1;
            psel = 1'b1;
            penable = 1'b0;
            @(negedge clk);
            penable = 1'b1;
            @(negedge clk);
            psel = 1'b0;
            penable = 1'b0;
            pwrite = 1'b0;
        end
    endtask

    always_ff @(posedge clk) begin
        if (!reset_n) begin
            rvalid <= 1'b0;
            bvalid <= 1'b0;
            read_active_q <= 1'b0;
            read_address_q <= 64'd0;
            read_beats_q <= 9'd0;
            read_index_q <= 9'd0;
            read_size_q <= 3'd0;
            read_burst_q <= 2'd0;
            write_active_q <= 1'b0;
            write_address_q <= 64'd0;
            write_beats_q <= 9'd0;
            write_index_q <= 9'd0;
            write_size_q <= 3'd0;
            write_burst_q <= 2'd0;
            write_id_q <= 2'd0;
            throttle_q <= 8'd0;
            read_transactions <= 0;
            write_transactions <= 0;
        end else begin
            throttle_q <= throttle_q + 8'd1;
            if (rvalid && rready) begin
                if (read_index_q + 9'd1 == read_beats_q) begin
                    rvalid <= 1'b0;
                    read_active_q <= 1'b0;
                end else begin
                    read_index_q <= read_index_q + 9'd1;
                    for (index = 0; index < 8; index = index + 1)
                        rdata[index*8 +: 8] <=
                            memory[32'({next_read_address[12:3], 3'b000}) + index];
                    rlast <= read_index_q + 9'd2 == read_beats_q;
                    rvalid <= 1'b1;
                end
            end
            if (arvalid && arready) begin
                read_transactions <= read_transactions + 1;
                read_active_q <= 1'b1;
                read_address_q <= araddr;
                read_beats_q <= {1'b0, arlen} + 9'd1;
                read_index_q <= 9'd0;
                read_size_q <= arsize;
                read_burst_q <= arburst;
                for (index = 0; index < 8; index = index + 1)
                    rdata[index*8 +: 8] <=
                        memory[32'({araddr[12:3], 3'b000}) + index];
                rid <= arid;
                rresp <= 2'b00;
                rlast <= arlen == 8'd0;
                rvalid <= 1'b1;
            end
            if (awvalid && awready) begin
                write_transactions <= write_transactions + 1;
                write_active_q <= 1'b1;
                write_address_q <= awaddr;
                write_beats_q <= {1'b0, awlen} + 9'd1;
                write_index_q <= 9'd0;
                write_size_q <= awsize;
                write_burst_q <= awburst;
                write_id_q <= awid;
            end
            if (wvalid && wready) begin
                for (index = 0; index < 8; index = index + 1)
                    if (wstrb[index])
                        memory[32'({active_write_address[12:3], 3'b000}) +
                               index] <= wdata[index*8 +: 8];
                if (write_index_q + 9'd1 == write_beats_q) begin
                    bid <= write_id_q;
                    bresp <= wlast ? 2'b00 : 2'b10;
                    bvalid <= 1'b1;
                    write_active_q <= 1'b0;
                end else if (wlast) begin
                    bid <= write_id_q;
                    bresp <= 2'b10;
                    bvalid <= 1'b1;
                    write_active_q <= 1'b0;
                end else begin
                    write_index_q <= write_index_q + 9'd1;
                end
            end
            if (bvalid && bready)
                bvalid <= 1'b0;
        end
    end

    initial begin
        paddr = 12'd0;
        pwdata = 32'd0;
        pwrite = 1'b0;
        psel = 1'b0;
        penable = 1'b0;
        inject_backpressure = 1'b0;
        for (index = 0; index < 8192; index = index + 1)
            memory[index] = 8'(index ^ 8'h5a);
        repeat (4) @(posedge clk);
        reset_n = 1'b1;

        apb_write(8'h08, 32'h0000_0013);
        apb_write(8'h0c, 32'd0);
        apb_write(8'h10, 32'h0000_0085);
        apb_write(8'h14, 32'd0);
        apb_write(8'h18, 32'd37);
        apb_write(8'h00, 32'h0000_0003);

        for (cycle = 0; cycle < 1000 && !irq; cycle = cycle + 1)
            @(posedge clk);
        if (!irq)
            $fatal(1, "SoC DMA did not complete");
        for (index = 0; index < 37; index = index + 1)
            if (memory[32'h85 + index] !== 8'((32'h13 + index) ^ 8'h5a))
                $fatal(1, "SoC DMA data mismatch at byte %0d", index);
        if (dut.transferred_q != 32'd37 || !dut.done_q || dut.error_q)
            $fatal(1, "SoC DMA completion status mismatch");
        apb_write(8'h04, 32'h0000_0002);
        if (irq)
            $fatal(1, "SoC DMA interrupt did not clear");

        reads_before_fill = read_transactions;
        apb_write(8'h10, 32'h0000_00c3);
        apb_write(8'h14, 32'd0);
        apb_write(8'h18, 32'd29);
        apb_write(8'h24, 32'h0000_00a7);
        apb_write(8'h00, 32'h0000_0005);
        for (cycle = 0; cycle < 1000 && !dut.done_q; cycle = cycle + 1)
            @(posedge clk);
        if (!dut.done_q || dut.error_q ||
            read_transactions != reads_before_fill)
            $fatal(1, "SoC DMA fill did not complete without reads");
        for (index = 0; index < 29; index = index + 1)
            if (memory[32'hc3 + index] !== 8'ha7)
                $fatal(1, "SoC DMA fill mismatch at byte %0d", index);
        if (dut.transferred_q != 32'd29)
            $fatal(1, "SoC DMA fill transferred count mismatch");

        reads_before_aligned = read_transactions;
        writes_before_aligned = write_transactions;
        apb_write(8'h08, 32'h0000_0100);
        apb_write(8'h0c, 32'd0);
        apb_write(8'h10, 32'h0000_0400);
        apb_write(8'h14, 32'd0);
        apb_write(8'h18, 32'd256);
        apb_write(8'h00, 32'h0000_0001);
        for (cycle = 0; cycle < 1000 && !dut.done_q; cycle = cycle + 1)
            @(posedge clk);
        if (!dut.done_q || dut.error_q)
            $fatal(1, "SoC DMA aligned burst did not complete");
        for (index = 0; index < 256; index = index + 1)
            if (memory[32'h400 + index] !== 8'((32'h100 + index) ^ 8'h5a))
                $fatal(1, "SoC DMA aligned burst mismatch at byte %0d", index);
        if (read_transactions - reads_before_aligned != 2 ||
            write_transactions - writes_before_aligned != 2 ||
            dut.transferred_q != 32'd256)
            $fatal(1, "SoC DMA did not combine aligned data into 16-beat bursts");

        reads_before_aligned = read_transactions;
        writes_before_aligned = write_transactions;
        inject_backpressure = 1'b1;
        apb_write(8'h08, 32'h0000_0fc0);
        apb_write(8'h0c, 32'd0);
        apb_write(8'h10, 32'h0000_1800);
        apb_write(8'h14, 32'd0);
        apb_write(8'h18, 32'd256);
        apb_write(8'h00, 32'h0000_0001);
        for (cycle = 0; cycle < 2000 && !dut.done_q; cycle = cycle + 1)
            @(posedge clk);
        inject_backpressure = 1'b0;
        if (!dut.done_q || dut.error_q)
            $fatal(1, "SoC DMA boundary burst did not complete");
        for (index = 0; index < 256; index = index + 1)
            if (memory[32'h1800 + index] !==
                8'((32'h0fc0 + index) ^ 8'h5a))
                $fatal(1, "SoC DMA boundary burst mismatch at byte %0d", index);
        if (read_transactions - reads_before_aligned != 3 ||
            write_transactions - writes_before_aligned != 3 ||
            dut.transferred_q != 32'd256)
            $fatal(1, "SoC DMA burst crossed a 4 KiB boundary");
        $display("SOC_GENERAL_DMA_PASS copy_bytes=37 fill_bytes=29 burst_bytes=256 burst_transactions=2 boundary_transactions=3");
        $finish;
    end

endmodule
