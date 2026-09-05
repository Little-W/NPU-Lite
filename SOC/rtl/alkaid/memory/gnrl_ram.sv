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

`include "defines.svh"

// gnrl_ram 是按数据字寻址的同步读 RAM，参数决定容量、数据宽度和可选初始化文件
module gnrl_ram #(
    parameter ADDR_WIDTH = 16,  // 地址宽度参数
    parameter DATA_WIDTH = 32,  // 数据宽度参数
    parameter INIT_MEM = 1,  // 是否初始化内存，1表示初始化，0表示不初始化
    parameter INIT_FILE = "/media/5/Projects/RISC-V/tinyriscv/tools/prog.mem"  // 初始化文件路径
) (
    input wire clk,
    input wire rst_n,

    // we_i 为写使能，we_mask_i 指定需要更新的字节；addr_i 和 data_i 提供当前访问地址与写数据
    input wire                  we_i,
    input wire [(DATA_WIDTH/8)-1:0] we_mask_i,
    input wire [ADDR_WIDTH-1:0] addr_i,
    input wire [DATA_WIDTH-1:0] data_i,

    output reg [DATA_WIDTH-1:0] data_o  // data_o 在时钟沿后输出 addr_i 对应的数据字
);

    // ADDR_OFFSET 表示一个数据字所占字节数的对数，用于舍弃字节地址的低位
    localparam ADDR_OFFSET = $clog2(DATA_WIDTH / 8);

    // DEPTH 由字地址位数计算得到，使存储阵列容量随地址和数据宽度参数一起变化
    localparam DEPTH = (1 << (ADDR_WIDTH - ADDR_OFFSET));

    // mem_r 指定为块 RAM 风格，综合工具在容量合适时可推导片上存储资源以节省 LUT
    (* ram_style = "block" *) reg [DATA_WIDTH-1:0] mem_r[0:DEPTH-1];
    integer init_fd;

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

    // word_addr 去除字节偏移位后得到存储阵列索引，所有读写访问均使用该索引
    wire [ADDR_WIDTH-ADDR_OFFSET-1:0] word_addr;
    assign word_addr = addr_i[ADDR_WIDTH-1:ADDR_OFFSET];

    // 此时序块只在 we_i 有效时更新存储阵列，并逐字节应用 we_mask_i 以支持部分写入
    always @(posedge clk) begin
        if (we_i == `WriteEnable) begin
            // 每个掩码位只允许更新对应字节，未选中字节保留原存储内容
            for (int i = 0; i < DATA_WIDTH / 8; i++) begin
                if (we_mask_i[i]) mem_r[word_addr][i*8+:8] <= data_i[i*8+:8];
            end
        end
    end

    // 此时序块在每个时钟沿采样 word_addr 对应的数据，使 data_o 具有固定一拍读延迟
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            data_o <= {DATA_WIDTH{1'b0}};
        end else begin
            data_o <= mem_r[word_addr];
        end
    end

endmodule
