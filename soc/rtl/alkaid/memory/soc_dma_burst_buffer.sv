`timescale 1ns/1ps

// One-clock synchronous simple-dual-port RAM used by the SoC DMA. Payload
// storage is intentionally not reset so FPGA synthesis can map it to RAM.
module soc_dma_burst_buffer #(
    parameter int unsigned DATA_WIDTH = 64,
    parameter int unsigned DEPTH = 16,
    localparam int unsigned ADDR_WIDTH =
        DEPTH <= 1 ? 1 : $clog2(DEPTH)
) (
    input  logic                  clk_i,
    input  logic                  write_valid_i,
    input  logic [ADDR_WIDTH-1:0] write_addr_i,
    input  logic [DATA_WIDTH-1:0] write_data_i,
    input  logic                  read_valid_i,
    input  logic [ADDR_WIDTH-1:0] read_addr_i,
    output logic [DATA_WIDTH-1:0] read_data_o
);
    (* ram_style = "distributed" *)
    logic [DATA_WIDTH-1:0] memory_q [0:DEPTH-1];

    always_ff @(posedge clk_i) begin
        if (write_valid_i)
            memory_q[write_addr_i] <= write_data_i;
        if (read_valid_i)
            read_data_o <= memory_q[read_addr_i];
    end

    initial begin
        if (DATA_WIDTH < 1 || DEPTH < 1)
            $fatal(1, "soc_dma_burst_buffer parameters must be positive");
    end
endmodule
