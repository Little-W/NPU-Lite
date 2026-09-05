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

// 带使能信号的D触发器
module gnrl_dfflr #(
    parameter DW = 32
) (

    input clk,
    input rst_n,

    input           lden,  // 使能信号
    input  [DW-1:0] dnxt,  // 下一个数据
    output [DW-1:0] qout   // 输出数据
);

    reg [DW-1:0] qout_r;

    // 带异步低有效复位和加载使能的基础寄存器
    always_ff @(posedge clk or negedge rst_n) begin : DFFLR_PROC
        if (!rst_n) qout_r <= {DW{1'b0}};  // 复位时输出0
        else if (lden) qout_r <= #1 dnxt;  // 使能时更新数据
    end

    assign qout = qout_r;

endmodule

// 本模块提供带异步复位的显式 D 输入选择寄存器，适合保存较晚确定的窄控制状态
// 更新条件由普通逻辑选择 D 输入，不直接连接大量 FPGA CE 引脚
// 综合器可在各寄存器附近复制这项更新控制
module gnrl_dfflr_dmux #(
    parameter DW = 32
) (

    input clk,
    input rst_n,

    input           lden,
    input  [DW-1:0] dnxt,
    output [DW-1:0] qout
);

    reg [DW-1:0] qout_r;

    // 使用显式保持值描述写入条件，接口与已有实例保持兼容
    always_ff @(posedge clk or negedge rst_n) begin : DFFLR_DMUX_PROC
        if (!rst_n) qout_r <= {DW{1'b0}};
        else qout_r <= #1 (lden ? dnxt : qout_r);
    end

    assign qout = qout_r;

endmodule

// 带使能、无复位的D触发器，适合由valid位保护的流水线payload
module gnrl_dffl #(
    parameter DW = 32
) (

    input clk,

    input           lden,
    input  [DW-1:0] dnxt,
    output [DW-1:0] qout
);

    reg [DW-1:0] qout_r;

    // 仅带加载使能的同步寄存器，适用于无需复位的数据通路
    always_ff @(posedge clk) begin : DFFL_PROC
        if (lden) qout_r <= #1 dnxt;
    end

    assign qout = qout_r;

endmodule

// 无复位的显式 D 输入选择寄存器，用于保存由有效位保护的数据通路字段
// 较晚的背压条件留在可以局部复制的普通数据逻辑中，不广播到一组专用 CE、置位或复位引脚
// 输出数值由独立的可复位 valid 位保护，功能上与 gnrl_dffl 一致
module gnrl_dffl_dmux #(
    parameter DW = 32
) (

    input clk,

    input           lden,
    input  [DW-1:0] dnxt,
    output [DW-1:0] qout
);

    reg [DW-1:0] qout_r;

    // 同步寄存器的显式数据选择形式，功能与 DFFL 相同
    always_ff @(posedge clk) begin : DFFL_DMUX_PROC
        qout_r <= #1 (lden ? dnxt : qout_r);
    end

    assign qout = qout_r;

endmodule

// 无使能信号的D触发器
module gnrl_dff #(
    parameter DW = 32
) (

    input clk,
    input rst_n,

    input  [DW-1:0] dnxt,  // 下一个数据
    output [DW-1:0] qout   // 输出数据
);

    reg [DW-1:0] qout_r;

    // 无加载使能的异步复位寄存器，时钟到达时总是采样输入
    always_ff @(posedge clk or negedge rst_n) begin : DFF_PROC
        if (!rst_n) qout_r <= {DW{1'b0}};  // 复位时输出0
        else qout_r <= #1 dnxt;            // 正常情况下更新数据
    end

    assign qout = qout_r;

endmodule
