`timescale 1ns/1ps

module tb_pdram_axi_controller;
    logic clk;
    logic reset_n;

    logic [1:0] awid;
    logic [11:0] awaddr;
    logic [7:0] awlen;
    logic [2:0] awsize;
    logic [1:0] awburst;
    logic awvalid;
    logic awready;
    logic [63:0] wdata;
    logic [7:0] wstrb;
    logic wlast;
    logic wvalid;
    logic wready;
    logic [1:0] bid;
    logic [1:0] bresp;
    logic bvalid;
    logic [1:0] arid;
    logic [11:0] araddr;
    logic [7:0] arlen;
    logic [2:0] arsize;
    logic [1:0] arburst;
    logic arvalid;
    logic arready;
    logic [1:0] rid;
    logic [63:0] rdata;
    logic [1:0] rresp;
    logic rlast;
    logic rvalid;

    always #5 clk = ~clk;

    gnrl_ram_pseudo_dual_axi #(
        .ADDR_WIDTH(12),
        .DATA_WIDTH(64),
        .INIT_MEM(1'b0),
        .C_S_AXI_ID_WIDTH(2),
        .C_S_AXI_DATA_WIDTH(64),
        .C_S_AXI_ADDR_WIDTH(12),
        .OUTSTANDING_DEPTH(4)
    ) dut (
        .S_AXI_ACLK(clk),
        .S_AXI_ARESETN(reset_n),
        .S_AXI_AWID(awid),
        .S_AXI_AWADDR(awaddr),
        .S_AXI_AWLEN(awlen),
        .S_AXI_AWSIZE(awsize),
        .S_AXI_AWBURST(awburst),
        .S_AXI_AWLOCK(1'b0),
        .S_AXI_AWCACHE(4'd0),
        .S_AXI_AWPROT(3'd0),
        .S_AXI_AWQOS(4'd0),
        .S_AXI_AWVALID(awvalid),
        .S_AXI_AWREADY(awready),
        .S_AXI_WDATA(wdata),
        .S_AXI_WSTRB(wstrb),
        .S_AXI_WLAST(wlast),
        .S_AXI_WVALID(wvalid),
        .S_AXI_WREADY(wready),
        .S_AXI_BID(bid),
        .S_AXI_BRESP(bresp),
        .S_AXI_BVALID(bvalid),
        .S_AXI_BREADY(1'b1),
        .S_AXI_ARID(arid),
        .S_AXI_ARADDR(araddr),
        .S_AXI_ARLEN(arlen),
        .S_AXI_ARSIZE(arsize),
        .S_AXI_ARBURST(arburst),
        .S_AXI_ARLOCK(1'b0),
        .S_AXI_ARCACHE(4'd0),
        .S_AXI_ARPROT(3'd0),
        .S_AXI_ARQOS(4'd0),
        .S_AXI_ARVALID(arvalid),
        .S_AXI_ARREADY(arready),
        .S_AXI_RID(rid),
        .S_AXI_RDATA(rdata),
        .S_AXI_RRESP(rresp),
        .S_AXI_RLAST(rlast),
        .S_AXI_RVALID(rvalid),
        .S_AXI_RREADY(1'b1),
        .S_AXI_RDATA_RAW(),
        .S_AXI_RDATA_FIFO_HEAD(),
        .S_AXI_RDATA_FIFO_NONEMPTY()
    );

    task automatic write_same_cycle(
        input logic [11:0] address,
        input logic [63:0] data
    );
        begin
            @(negedge clk);
            awaddr = address;
            wdata = data;
            awvalid = 1'b1;
            wvalid = 1'b1;
            @(posedge clk);
            if (!awready || !wready)
                $fatal(1, "same-cycle AW/W was not accepted");
            @(negedge clk);
            awvalid = 1'b0;
            wvalid = 1'b0;
            wait (bvalid);
            if (bid != awid || bresp != 2'b00)
                $fatal(1, "same-cycle write returned error");
            @(posedge clk);
        end
    endtask

    task automatic write_split(
        input logic [11:0] address,
        input logic [63:0] data
    );
        begin
            @(negedge clk);
            awaddr = address;
            awvalid = 1'b1;
            @(posedge clk);
            if (!awready)
                $fatal(1, "split AW was not accepted");
            @(negedge clk);
            awvalid = 1'b0;
            @(negedge clk);
            wdata = data;
            wvalid = 1'b1;
            @(posedge clk);
            if (!wready)
                $fatal(1, "split W was not accepted");
            @(negedge clk);
            wvalid = 1'b0;
            wait (bvalid);
            if (bid != awid || bresp != 2'b00)
                $fatal(1, "split write returned error");
            @(posedge clk);
        end
    endtask

    task automatic expect_read(
        input logic [11:0] address,
        input logic [63:0] expected
    );
        begin
            @(negedge clk);
            araddr = address;
            arvalid = 1'b1;
            @(posedge clk);
            if (!arready)
                $fatal(1, "read address was not accepted");
            @(negedge clk);
            arvalid = 1'b0;
            wait (rvalid);
            if (rid != arid || rresp != 2'b00 || !rlast ||
                rdata !== expected)
                $fatal(1, "read mismatch address=%h got=%h expected=%h",
                       address, rdata, expected);
            @(posedge clk);
        end
    endtask

    initial begin
        clk = 1'b0;
        reset_n = 1'b0;
        awid = 2'd1;
        awaddr = 12'd0;
        awlen = 8'd0;
        awsize = 3'd3;
        awburst = 2'b01;
        awvalid = 1'b0;
        wdata = 64'd0;
        wstrb = 8'hff;
        wlast = 1'b1;
        wvalid = 1'b0;
        arid = 2'd2;
        araddr = 12'd0;
        arlen = 8'd0;
        arsize = 3'd3;
        arburst = 2'b01;
        arvalid = 1'b0;

        repeat (4) @(posedge clk);
        reset_n = 1'b1;
        repeat (2) @(posedge clk);

        write_same_cycle(12'h100, 64'h0123_4567_89ab_cdef);
        write_split(12'h200, 64'hfedc_ba98_7654_3210);
        expect_read(12'h100, 64'h0123_4567_89ab_cdef);
        expect_read(12'h200, 64'hfedc_ba98_7654_3210);

        $display("TB_PDRAM_AXI_CONTROLLER_PASS");
        $finish;
    end
endmodule
