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

// ============================================================================
// 模块名称：hot_cache_pending_match
// 功能说明：发射侧 LSU 热缓存标签目录的读后写旁路匹配单元
// 设计要点：
//   1. 物理分布式 RAM 在下一拍才提交已寄存的目录更新，本模块以组合旁路将挂起
//      更新实时覆盖到当前查找结果上，保证相邻周期访问可见最新标签。
//   2. 当 WAYS == 1（单路直映）时，通过 generate 严格隔离双路比较逻辑，避免
//      way1 冗余逻辑泄漏到单路高性能配置中。
// ============================================================================
module hot_cache_pending_match #(
    parameter int TAG_WIDTH = 1,  // 标签位宽
    parameter int IDX_WIDTH = 1,  // 组索引位宽
    parameter int WAYS      = 1   // 路数（支持 1 路直映或 2 路组相联）
) (
    // 查找请求输入
    input  logic                 lookup_cacheable_i,  // 当前查找地址属于可缓存 DTCM 区间
    input  logic [IDX_WIDTH-1:0] lookup_idx_i,        // 查找组索引
    input  logic [TAG_WIDTH-1:0] lookup_tag_i,        // 查找标签

    // 标签目录 RAM 读出的已存条目
    input  logic                 stored_valid0_i,     // Way 0 已存有效位
    input  logic [TAG_WIDTH-1:0] stored_tag0_i,       // Way 0 已存标签
    input  logic                 stored_valid1_i,     // Way 1 已存有效位（双路有效）
    input  logic [TAG_WIDTH-1:0] stored_tag1_i,       // Way 1 已存标签（双路有效）

    // 尚未写入目录 RAM 的挂起更新信息
    input  logic                 pending_valid_i,     // 存在挂起目录更新
    input  logic                 pending_clear_i,     // 挂起更新为失效/清除操作
    input  logic                 pending_full_i,      // 挂起清除作用于整表
    input  logic [IDX_WIDTH-1:0] pending_idx_i,       // 挂起更新组索引
    input  logic [TAG_WIDTH-1:0] pending_tag_i,       // 挂起更新标签
    input  logic                 pending_way_i,       // 挂起更新目标路号（双路有效）

    // 旁路修正后的各路命中输出
    output logic                 match0_o,            // Way 0 最终命中标志
    output logic                 match1_o             // Way 1 最终命中标志（单路恒为 0）
);

    // 整表失效或组索引相同时，挂起更新会影响当前查找结果
    logic pending_same_set;
    logic stored_match0;
    logic pending_tag_match;

    assign pending_same_set  = pending_valid_i &&
                               (pending_full_i || (pending_idx_i == lookup_idx_i));
    assign stored_match0     = stored_valid0_i && (stored_tag0_i == lookup_tag_i);
    assign pending_tag_match = pending_tag_i == lookup_tag_i;

    generate
        if (WAYS == 2) begin : gen_two_way_match
            // 双路模式：按挂起目标路分别覆盖 way0 与 way1 命中结果
            logic pending_write;
            logic pending_write_way0;
            logic pending_write_way1;
            logic pending_replace_way0;
            logic pending_replace_way1;
            logic stored_match1;
            logic pending_match0;
            logic pending_match1;

            assign pending_write        = pending_same_set && !pending_clear_i;
            assign pending_write_way0   = pending_write && !pending_way_i;
            assign pending_write_way1   = pending_write && pending_way_i;
            assign pending_replace_way0 = pending_same_set &&
                                          (pending_clear_i || pending_write_way0);
            assign pending_replace_way1 = pending_same_set &&
                                          (pending_clear_i || pending_write_way1);

            assign stored_match1  = stored_valid1_i && (stored_tag1_i == lookup_tag_i);
            assign pending_match0 = pending_write_way0 && pending_tag_match;
            assign pending_match1 = pending_write_way1 && pending_tag_match;

            assign match0_o = lookup_cacheable_i &&
                              ((stored_match0 && !pending_replace_way0) || pending_match0);
            assign match1_o = lookup_cacheable_i &&
                              ((stored_match1 && !pending_replace_way1) || pending_match1);
        end else begin : gen_single_way_match
            // 单路模式：同组任意挂起更新（清除或覆写）均直接取代已存 way0 结果
            logic pending_match0;

            assign pending_match0 = pending_same_set && !pending_clear_i && pending_tag_match;
            assign match0_o       = lookup_cacheable_i &&
                                    ((stored_match0 && !pending_same_set) || pending_match0);
            assign match1_o       = 1'b0;
        end
    endgenerate

endmodule
