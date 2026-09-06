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

/*
 * 发射侧热缓存标签目录的读后写旁路
 *
 * 物理分布式 RAM 会在下一拍接受已寄存的目录更新本模块把尚未写入的更新覆盖到
 * 当前查找结果上，使同一拍后的访问能够看到最新标签该逻辑只比较很窄的索引和标签，
 * 用组合旁路换取目录更新后的立即可见性
 */
module hot_cache_pending_match #(
    parameter int TAG_WIDTH = 1,
    parameter int IDX_WIDTH = 1,
    parameter int WAYS = 1
) (
    input wire                 lookup_cacheable_i,
    input wire [IDX_WIDTH-1:0] lookup_idx_i,
    input wire [TAG_WIDTH-1:0] lookup_tag_i,

    input wire                 stored_valid0_i,
    input wire [TAG_WIDTH-1:0] stored_tag0_i,
    input wire                 stored_valid1_i,
    input wire [TAG_WIDTH-1:0] stored_tag1_i,

    input wire                 pending_valid_i,
    input wire                 pending_clear_i,
    input wire                 pending_full_i,
    input wire [IDX_WIDTH-1:0] pending_idx_i,
    input wire [TAG_WIDTH-1:0] pending_tag_i,
    input wire                 pending_way_i,

    output wire match0_o,
    output wire match1_o
);

    // full 标志表示整表失效；否则只有相同组的挂起更新影响本次查找
    wire pending_same_set =
        pending_valid_i &&
        (pending_full_i || (pending_idx_i == lookup_idx_i));
    wire pending_select_way1 = (WAYS == 2) && pending_way_i;
    wire pending_write = pending_same_set && !pending_clear_i;
    wire pending_write_way0 = pending_write && !pending_select_way1;
    wire pending_write_way1 = pending_write && pending_select_way1;
    wire pending_replace_way0 =
        pending_same_set && (pending_clear_i || pending_write_way0);
    wire pending_replace_way1 =
        pending_same_set && (pending_clear_i || pending_write_way1);

    // 先计算 RAM 已存内容命中，再由挂起更新决定是否替换该结果
    wire stored_match0 =
        stored_valid0_i && (stored_tag0_i == lookup_tag_i);
    wire stored_match1 =
        (WAYS == 2) && stored_valid1_i &&
        (stored_tag1_i == lookup_tag_i);
    wire pending_match0 =
        pending_write_way0 && (pending_tag_i == lookup_tag_i);
    wire pending_match1 =
        pending_write_way1 && (pending_tag_i == lookup_tag_i);

    // 清除操作会遮蔽旧命中，写入操作则以挂起标签作为最新结果
    assign match0_o =
        lookup_cacheable_i &&
        ((stored_match0 && !pending_replace_way0) || pending_match0);
    assign match1_o =
        lookup_cacheable_i &&
        ((stored_match1 && !pending_replace_way1) || pending_match1);


endmodule
