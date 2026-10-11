`timescale 1ns/1ps

module tb_npu_mif_request_arbiter;
    logic clk_i;
    logic reset_n = 1'b0;

    logic dma_req_valid_i, dma_req_ready_o, dma_req_write_i;
    logic [47:0] dma_req_addr_i;
    logic [63:0] dma_req_wdata_i;
    logic [7:0] dma_req_wstrb_i, dma_req_burst_len_i;
    logic dma_rsp_valid_o, dma_rsp_ready_i;
    logic [63:0] dma_rsp_rdata_o;
    logic [2:0] dma_rsp_status_o;

    logic program_req_valid_i, program_req_ready_o, program_req_write_i;
    logic [47:0] program_req_addr_i;
    logic [63:0] program_req_wdata_i;
    logic [7:0] program_req_wstrb_i, program_req_burst_len_i;
    logic program_rsp_valid_o, program_rsp_ready_i;
    logic [63:0] program_rsp_rdata_o;
    logic [2:0] program_rsp_status_o;

    logic descriptor_req_valid_i, descriptor_req_ready_o, descriptor_req_write_i;
    logic [47:0] descriptor_req_addr_i;
    logic [63:0] descriptor_req_wdata_i;
    logic [7:0] descriptor_req_wstrb_i, descriptor_req_burst_len_i;
    logic descriptor_rsp_valid_o, descriptor_rsp_ready_i;
    logic [63:0] descriptor_rsp_rdata_o;
    logic [2:0] descriptor_rsp_status_o;

    logic mif_req_valid_o, mif_req_ready_i, mif_req_write_o;
    logic [47:0] mif_req_addr_o;
    logic [63:0] mif_req_wdata_o;
    logic [7:0] mif_req_wstrb_o, mif_req_burst_len_o;
    logic mif_rsp_valid_i, mif_rsp_ready_o;
    logic [63:0] mif_rsp_rdata_i;
    logic [2:0] mif_rsp_status_i;
    logic activity_o;

    always #5 clk_i = ~clk_i;

    npu_mif_request_arbiter dut (.*);

    task automatic issue_and_check(
        input integer client,
        input logic [47:0] expected_addr
    );
        begin
            @(negedge clk_i);
            case (client)
                0: begin
                    dma_req_valid_i = 1'b1;
                    #1;
                    if (!dma_req_ready_o) $fatal(1, "DMA request not ready");
                end
                1: begin
                    program_req_valid_i = 1'b1;
                    #1;
                    if (!program_req_ready_o)
                        $fatal(1, "program request not ready");
                end
                default: begin
                    descriptor_req_valid_i = 1'b1;
                    #1;
                    if (!descriptor_req_ready_o)
                        $fatal(1, "descriptor request not ready");
                end
            endcase
            #1;
            if (!mif_req_valid_o || !activity_o ||
                mif_req_addr_o != expected_addr || mif_req_write_o ||
                mif_req_wdata_o != 64'd0 || mif_req_wstrb_o != 8'd0 ||
                mif_req_burst_len_o != 8'd0) begin
                $fatal(1, "client %0d request mux mismatch", client);
            end
            @(posedge clk_i);
            @(negedge clk_i);
            dma_req_valid_i = 1'b0;
            program_req_valid_i = 1'b0;
            descriptor_req_valid_i = 1'b0;
        end
    endtask

    task automatic return_and_check(input integer client);
        logic [63:0] expected_data;
        begin
            expected_data = 64'h1234_0000_0000_0000 | 64'(client);
            mif_rsp_rdata_i = expected_data;
            mif_rsp_status_i = 3'(client);
            mif_rsp_valid_i = 1'b1;
            #1;
            if (!mif_rsp_ready_o || !activity_o) begin
                $fatal(1, "client %0d response was not accepted", client);
            end
            case (client)
                0: if (!dma_rsp_valid_o || dma_rsp_rdata_o != expected_data ||
                      dma_rsp_status_o != 3'(client))
                       $fatal(1, "DMA response route mismatch");
                1: if (!program_rsp_valid_o ||
                      program_rsp_rdata_o != expected_data ||
                      program_rsp_status_o != 3'(client))
                       $fatal(1, "program response route mismatch");
                default: if (!descriptor_rsp_valid_o ||
                             descriptor_rsp_rdata_o != expected_data ||
                             descriptor_rsp_status_o != 3'(client))
                             $fatal(1, "descriptor response route mismatch");
            endcase
            @(posedge clk_i);
            @(negedge clk_i);
            mif_rsp_valid_i = 1'b0;
        end
    endtask

    initial begin
        clk_i = 1'b0;
        dma_req_valid_i = 1'b0;
        dma_req_write_i = 1'b0;
        dma_req_addr_i = 48'h0000_0000_0000_1000;
        dma_req_wdata_i = 64'd0;
        dma_req_wstrb_i = 8'd0;
        dma_req_burst_len_i = 8'd0;
        dma_rsp_ready_i = 1'b1;
        program_req_valid_i = 1'b0;
        program_req_write_i = 1'b0;
        program_req_addr_i = 48'h0000_0000_0000_2000;
        program_req_wdata_i = 64'd0;
        program_req_wstrb_i = 8'd0;
        program_req_burst_len_i = 8'd0;
        program_rsp_ready_i = 1'b1;
        descriptor_req_valid_i = 1'b0;
        descriptor_req_write_i = 1'b0;
        descriptor_req_addr_i = 48'h0000_0000_0000_3000;
        descriptor_req_wdata_i = 64'd0;
        descriptor_req_wstrb_i = 8'd0;
        descriptor_req_burst_len_i = 8'd0;
        descriptor_rsp_ready_i = 1'b1;
        mif_req_ready_i = 1'b1;
        mif_rsp_valid_i = 1'b0;
        mif_rsp_rdata_i = 64'd0;
        mif_rsp_status_i = 3'd0;

        repeat (3) @(posedge clk_i);
        @(negedge clk_i);
        reset_n = 1'b1;

        issue_and_check(0, dma_req_addr_i);
        return_and_check(0);
        issue_and_check(1, program_req_addr_i);
        return_and_check(1);
        issue_and_check(2, descriptor_req_addr_i);
        return_and_check(2);

        $display("PASS: MIF request arbiter wrapper routes all three clients");
        $finish;
    end
endmodule
