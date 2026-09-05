`include "defines.svh"

/*
 * 压缩指令流整理器将 AXI 返回的 32 位取指字转换为 RVC 指令流
 * RVC 指令可能只占 16 位，本模块保存尚未使用的高半字
 * 32 位指令跨越两个取指字时，本模块将前一字的高半字与当前字的低半字拼接
 * flush 会丢弃暂存半字，避免跳转地址修正后再次使用旧取指地址的数据
 *
 * 本模块只保存一个半字寄存器，即可处理全部指令对齐情况
 * 跨字 32 位指令等待下一取指字时，AXI 仍可继续接收数据
 */
module ifu_c_stream (
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        flush_i,
    input  wire                        stall_i,
    input  wire [`INST_DATA_WIDTH-1:0] fetch_inst_i,
    input  wire [`INST_ADDR_WIDTH-1:0] fetch_addr_i,
    input  wire                        fetch_valid_i,
    output wire                        fetch_stall_o,
    output wire [`INST_DATA_WIDTH-1:0] inst_o,
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o,
    output wire                        inst_len_2_o,
    output wire                        inst_valid_o
);
    // upper_* 保存前一取指字未使用的高半字和它对应的 PC
    reg                        upper_valid;
    reg [15:0]                 upper_half;
    reg [`INST_ADDR_WIDTH-1:0] upper_pc;

    // RVC 规定半字低两位为 2'b11 时，该位置起始的是 32 位指令
    wire pending_is_32 = upper_half[1:0] == 2'b11;
    wire fetch_starts_upper = fetch_addr_i[1];
    wire [15:0] fetch_low_half = fetch_inst_i[15:0];
    wire [15:0] fetch_high_half = fetch_inst_i[31:16];
    wire fetch_low_is_32 = fetch_low_half[1:0] == 2'b11;
    wire fetch_high_is_32 = fetch_high_half[1:0] == 2'b11;

    // 跨字指令按小端半字顺序拼接，低地址半字位于结果低位
    wire [31:0] pending_full_inst = {fetch_low_half, upper_half};
    wire [31:0] direct_full_inst = fetch_inst_i;

    wire [31:0] pending_compressed_inst = {16'b0, upper_half};
    wire [31:0] fetch_upper_compressed_inst = {16'b0, fetch_high_half};
    wire [31:0] fetch_low_compressed_inst = {16'b0, fetch_low_half};

    wire output_pending_compressed =
        upper_valid && !pending_is_32;
    wire output_pending_full =
        upper_valid && pending_is_32 && fetch_valid_i;
    wire output_fetch_upper_compressed =
        !upper_valid && fetch_valid_i && fetch_starts_upper && !fetch_high_is_32;
    wire output_fetch_low_compressed =
        !upper_valid && fetch_valid_i && !fetch_starts_upper && !fetch_low_is_32;
    wire output_fetch_low_full =
        !upper_valid && fetch_valid_i && !fetch_starts_upper && fetch_low_is_32;

    // 只有下游能够接收时才置位输出有效信号
    // IF/ID stall 期间，输出指令和地址保持不变
    assign inst_valid_o =
        !stall_i &&
        (output_pending_compressed || output_pending_full ||
         output_fetch_upper_compressed || output_fetch_low_compressed ||
         output_fetch_low_full);

    // 跨字 32 位指令拼接完成后优先输出，其他情况直接选择当前字中的压缩或普通指令
    assign inst_o =
        output_pending_full ? pending_full_inst :
        output_fetch_low_full ? direct_full_inst :
        output_pending_compressed ? pending_compressed_inst :
        output_fetch_upper_compressed ? fetch_upper_compressed_inst :
        fetch_low_compressed_inst;

    // 暂存半字的地址必须随数据保存，不能改用下一次取指地址
    assign inst_addr_o =
        upper_valid ? upper_pc :
        fetch_addr_i;

    assign inst_len_2_o =
        output_pending_compressed || output_fetch_upper_compressed ||
        output_fetch_low_compressed;

    // 暂存高半字为 16 位指令时，或 IF/ID stall 时，本模块继续输出当前 AXI 取指字
    // 暂存高半字为 32 位指令时，本模块需要下一取指字的低半字，因此允许新数据进入
    assign fetch_stall_o =
        stall_i ||
        (upper_valid && !pending_is_32);

    // 以下三个条件分别表示低半字压缩指令后的高半字保留、高半字起始的 32 位指令
    // 以及跨字 32 位指令完成后保留当前字的高半字
    wire accept_fetch = fetch_valid_i && !fetch_stall_o;
    wire save_upper_from_low_compressed =
        accept_fetch && !upper_valid && !fetch_starts_upper && !fetch_low_is_32;
    wire save_upper_from_upper_full =
        accept_fetch && !upper_valid && fetch_starts_upper && fetch_high_is_32;
    wire save_upper_from_pending_full =
        accept_fetch && upper_valid && pending_is_32;

    // 有效位状态机只记录暂存半字是否待用，下一时序块更新半字数据和地址
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            upper_valid <= 1'b0;
        end else if (flush_i) begin
            // 跳转地址修正或异常后，旧取指地址留下的半字不得继续发射
            upper_valid <= 1'b0;
        end else if (!stall_i) begin
            if (output_pending_compressed) begin
                upper_valid <= 1'b0;
            end else if (save_upper_from_low_compressed) begin
                upper_valid <= 1'b1;
            end else if (save_upper_from_upper_full) begin
                upper_valid <= 1'b1;
            end else if (save_upper_from_pending_full) begin
                upper_valid <= 1'b1;
            end else if (output_fetch_low_full || output_fetch_upper_compressed) begin
                upper_valid <= 1'b0;
            end
        end
    end

    // 接收新取指字时，本块保存高半字和对应 PC，组合输出无需额外宽寄存器
    always_ff @(posedge clk) begin
        if (!stall_i) begin
            if (save_upper_from_low_compressed) begin
                // 当前低半字已作为压缩指令发射，高半字留待下一拍使用
                upper_half <= fetch_high_half;
                upper_pc <= fetch_addr_i + `INST_ADDR_WIDTH'd2;
            end else if (save_upper_from_upper_full) begin
                // 高半字起始的是 32 位指令，需等待下一取指字的低半字
                upper_half <= fetch_high_half;
                upper_pc <= fetch_addr_i;
            end else if (save_upper_from_pending_full) begin
                // 前一高半字已与当前低半字拼接，当前高半字成为下一条候选指令
                upper_half <= fetch_high_half;
                upper_pc <= upper_pc + `INST_ADDR_WIDTH'd4;
            end
        end
    end
endmodule
