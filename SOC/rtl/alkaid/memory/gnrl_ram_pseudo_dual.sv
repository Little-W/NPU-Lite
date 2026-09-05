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

// gnrl_ram_pseudo_dual 通过独立读写地址实现伪双端口 RAM，读端始终保持同步一拍延迟
module gnrl_ram_pseudo_dual #(
    parameter ADDR_WIDTH = 16,  // 地址宽度参数
    parameter DATA_WIDTH = 32,  // 数据宽度参数
    parameter INIT_MEM = 1,     // 是否初始化内存，1表示初始化，0表示不初始化
    parameter string INIT_FILE = "prog.mem"  // 初始化文件路径
) (
    input wire clk,
    input wire rst_n,

    // 写端在 we_i 有效时按 we_mask_i 更新 waddr_i 指定的数据字
    input wire                  we_i,
    input wire [(DATA_WIDTH/8)-1:0] we_mask_i,
    input wire [ADDR_WIDTH-1:0] waddr_i,
    input wire [DATA_WIDTH-1:0] data_i,

    // 读端在每个时钟沿采样 raddr_i 指定的数据字，并在 data_o 上延后一拍输出
    input  wire [ADDR_WIDTH-1:0] raddr_i,
    output wire [DATA_WIDTH-1:0] data_o
);

    // ADDR_OFFSET 表示一个数据字的字节偏移位数，用于将字节地址转换为存储阵列索引
    localparam ADDR_OFFSET = $clog2(DATA_WIDTH / 8);

    // DEPTH 由字地址位数计算得到，使存储阵列容量随地址和数据宽度参数一起变化
    localparam DEPTH = (1 << (ADDR_WIDTH - ADDR_OFFSET));

    // mem_r 指定为块 RAM 风格，综合工具在容量合适时可推导片上存储资源以节省 LUT
    (* ram_style = "block" *) reg [DATA_WIDTH-1:0] mem_r[0:DEPTH-1];

    initial begin
        // When no image is selected, verification benches initialise mem_r
        // through the exposed RAM hierarchy.  Do not clear it here: two
        // unrelated time-zero initial blocks race in simulation and can erase
        // a test image after it has been loaded.  The RTL read port remains
        // synchronous and still infers block RAM.
        if (INIT_MEM) begin
            $readmemh(INIT_FILE, mem_r);
        end
    end

    // rword_addr 和 wword_addr 分别去除字节偏移位，形成独立读写端的存储阵列索引
    wire [ADDR_WIDTH-ADDR_OFFSET-1:0] rword_addr;
    wire [ADDR_WIDTH-ADDR_OFFSET-1:0] wword_addr;
    assign rword_addr = raddr_i[ADDR_WIDTH-1:ADDR_OFFSET];
    assign wword_addr = waddr_i[ADDR_WIDTH-1:ADDR_OFFSET];

    // 此时序块只在 we_i 有效时更新写地址对应的数据字，并逐字节应用写掩码
    always @(posedge clk) begin
        if (we_i == 1'b1) begin
            // 每个掩码位只允许更新对应字节，未选中字节保留原存储内容
            for (int i = 0; i < DATA_WIDTH / 8; i++) begin
                if (we_mask_i[i]) mem_r[wword_addr][i*8+:8] <= data_i[i*8+:8];
            end
        end
    end

    reg [DATA_WIDTH-1:0] data_r;

    // data_r 在时钟沿采样读地址对应的数据字，使 data_o 保持固定一拍同步读延迟
    always @(posedge clk) begin
        data_r <= mem_r[rword_addr];
    end

    assign data_o = data_r;

endmodule
