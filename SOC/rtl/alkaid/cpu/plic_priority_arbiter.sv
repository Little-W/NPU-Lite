// 仲裁器在有效中断源中选择优先级最高的源编号
module plic_priority_arbiter #(
    parameter PLIC_NUM_SOURCES = 32
) (
    input  logic                                clk,
    input  logic                                rst_n,
    input  logic [                         7:0] pri_in            [PLIC_NUM_SOURCES-1:0],
    input  logic [        PLIC_NUM_SOURCES-1:0] valid_in,
    output logic [$clog2(PLIC_NUM_SOURCES)-1:0] find_max_id_out,
    output logic                                find_max_valid_out
);

    // 将中断源数量向上取整到不小于该数量的 2 的幂
    localparam integer NUM_SOURCES = PLIC_NUM_SOURCES;
    // 当 NUM_SOURCES 为 2**N + 1 时，使用 clog2(NUM_SOURCES - 1) 会少一位
    // 例如 17 个中断源会错误地按 16 个源分配索引，最后一个输入将无法参与仲裁
    localparam integer MAX_SOURCES_POW2 = 1 << $clog2(NUM_SOURCES);

    // 根据补齐后的数量计算仲裁树的流水级数
    localparam integer NUM_STAGES = $clog2(MAX_SOURCES_POW2);
    localparam integer ID_WIDTH = $clog2(MAX_SOURCES_POW2);

    // 这些寄存器保存每一级比较后的优先级和中断编号
    logic [         7:0] pri_regs   [NUM_STAGES:0][MAX_SOURCES_POW2-1:0];
    logic [ID_WIDTH-1:0] id_regs    [NUM_STAGES:0][MAX_SOURCES_POW2-1:0];

    // 有效状态沿仲裁树级数逐拍传递
    logic [NUM_STAGES:0] valid_regs;

    // 只要存在一个有效中断源，本次仲裁输入就有效
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) valid_regs[0] <= 1'b0;
        else valid_regs[0] <= |valid_in;
    end

    // 每拍将仲裁输入的有效状态推进一级
    genvar vstage;
    generate
        for (vstage = 0; vstage < NUM_STAGES; vstage = vstage + 1) begin : valid_regsline
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) valid_regs[vstage+1] <= 1'b0;
                else valid_regs[vstage+1] <= valid_regs[vstage];
            end
        end
    endgenerate

    // 将真实中断源和补齐的空位置写入仲裁树第一级
    genvar i;
    generate
        for (i = 0; i < NUM_SOURCES; i = i + 1) begin : stage0_initial
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pri_regs[0][i] <= 8'd0;
                    id_regs[0][i]  <= '0;
                end else begin
                    pri_regs[0][i] <= valid_in[i] ? pri_in[i] : 8'd0;
                    id_regs[0][i]  <= i;
                end
            end
        end
        for (i = NUM_SOURCES; i < MAX_SOURCES_POW2; i = i + 1) begin : stage0_pad
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pri_regs[0][i] <= 8'd0;
                    id_regs[0][i]  <= '0;
                end else begin
                    pri_regs[0][i] <= 8'd0;
                    id_regs[0][i]  <= i;
                end
            end
        end
    endgenerate

    // 为每一级仲裁树生成两两比较单元
    genvar stage;
    generate
        for (stage = 0; stage < NUM_STAGES; stage = stage + 1) begin : arbiter_pipeline
            localparam integer NUM_ELEMENTS_PREV = MAX_SOURCES_POW2 >> stage;
            localparam integer NUM_PAIRS_CURR = NUM_ELEMENTS_PREV >> 1;

            genvar j;
            for (j = 0; j < NUM_PAIRS_CURR; j = j + 1) begin : compare_pair
                // 当前比较单元从上一级取两个优先级和编号
                wire [         7:0] pri_l = pri_regs[stage][2*j];
                wire [         7:0] pri_r = pri_regs[stage][2*j+1];
                wire [ID_WIDTH-1:0] id_l = id_regs[stage][2*j];
                wire [ID_WIDTH-1:0] id_r = id_regs[stage][2*j+1];

                // 组合比较两个候选源并选择优先级较高者
                wire [         7:0] next_pri;
                wire [ID_WIDTH-1:0] next_id;

                assign next_pri = (pri_l > pri_r) ? pri_l : (pri_r > pri_l) ? pri_r : pri_l;

                assign next_id  = (pri_l > pri_r) ? id_l : (pri_r > pri_l) ? id_r : id_l;

                // 末级只需要保存选中的中断编号，优先级数值不再向外传递
                // 其余级同时保存优先级和编号，供下一层继续比较
                if (stage == NUM_STAGES-1) begin : gen_terminal_pair
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n) begin
                            id_regs[stage+1][j] <= '0;
                        end else begin
                            id_regs[stage+1][j] <= next_id;
                        end
                    end
                end else begin : gen_intermediate_pair
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n) begin
                            pri_regs[stage+1][j] <= 8'd0;
                            id_regs[stage+1][j]  <= '0;
                        end else begin
                            pri_regs[stage+1][j] <= next_pri;
                            id_regs[stage+1][j]  <= next_id;
                        end
                    end
                end
            end  // for (j)
        end  // for (stage)
    endgenerate


    // 当所有有效源优先级相同，使用编号较小的中断源作为确定结果
    logic [ID_WIDTH-1:0] fixed_id_regs[NUM_STAGES:0][MAX_SOURCES_POW2-1:0];

    // 将有效源编号写入固定优先级流水线的第一级
    generate
        for (i = 0; i < NUM_SOURCES; i = i + 1) begin : fixed_stage0_initial
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) fixed_id_regs[0][i] <= {ID_WIDTH{1'b1}};
                else fixed_id_regs[0][i] <= valid_in[i] ? i : {ID_WIDTH{1'b1}};
            end
        end
        for (i = NUM_SOURCES; i < MAX_SOURCES_POW2; i = i + 1) begin : fixed_stage0_pad
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) fixed_id_regs[0][i] <= {ID_WIDTH{1'b1}};
                else fixed_id_regs[0][i] <= {ID_WIDTH{1'b1}};
            end
        end
    endgenerate

    // 固定优先级流水线逐级选择编号较小的源
    generate
        for (stage = 0; stage < NUM_STAGES; stage = stage + 1) begin : fixed_pipeline
            localparam integer NUM_ELEMENTS_PREV = MAX_SOURCES_POW2 >> stage;
            localparam integer NUM_PAIRS_CURR = NUM_ELEMENTS_PREV >> 1;

            genvar j;
            for (j = 0; j < NUM_PAIRS_CURR; j = j + 1) begin : fixed_compare_pair
                wire [ID_WIDTH-1:0] id_l = fixed_id_regs[stage][2*j];
                wire [ID_WIDTH-1:0] id_r = fixed_id_regs[stage][2*j+1];

                wire [ID_WIDTH-1:0] next_id;
                assign next_id = (id_l < id_r) ? id_l : id_r;

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) fixed_id_regs[stage+1][j] <= {ID_WIDTH{1'b1}};
                    else fixed_id_regs[stage+1][j] <= next_id;
                end
            end
        end
    endgenerate

    // 检查输入中的中断源是否具有相同优先级
    logic all_pri_equal;
    always_comb begin
        all_pri_equal = 1'b1;
        for (int k = 1; k < NUM_SOURCES; k++) begin
            if (pri_regs[0][k] != pri_regs[0][0]) begin
                all_pri_equal = 1'b0;
            end
        end
    end

    // 将优先级相等状态与仲裁结果保持相同的流水级数
    logic [NUM_STAGES:0] all_pri_equal_regs;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) all_pri_equal_regs[0] <= 1'b0;
        else all_pri_equal_regs[0] <= all_pri_equal;
    end

    genvar estage;
    generate
        for (estage = 0; estage < NUM_STAGES; estage = estage + 1) begin : all_pri_equal_pipeline
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) all_pri_equal_regs[estage+1] <= 1'b0;
                else all_pri_equal_regs[estage+1] <= all_pri_equal_regs[estage];
            end
        end
    endgenerate

    // 根据优先级是否相同选择普通仲裁结果或固定编号结果
    assign find_max_id_out    = all_pri_equal_regs[NUM_STAGES] ? fixed_id_regs[NUM_STAGES][0] : id_regs[NUM_STAGES][0];
    assign find_max_valid_out = valid_regs[NUM_STAGES];

endmodule
