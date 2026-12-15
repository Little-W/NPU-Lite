// 同步事件表存储器：采用 5 份同写独立读的同步存储阵列，复位后逐行清零完成初始化。
// 条目位域布局：[18:7] 生产者命令 ID，[6:3] 代次编号，[2:0] 事件状态。
// 五个读端口的数据前递逻辑相互独立，避免写前递在仿真依赖图中制造跨端口伪组合环。
module npu_event_table_sync #(
  parameter int unsigned EVENT_COUNT = 255,
  parameter bit READ0_RESPONSE_FORWARD = 1'b1,
  parameter bit READ1_RESPONSE_FORWARD = 1'b1,
  parameter bit READ2_RESPONSE_FORWARD = 1'b1,
  parameter bit READ3_RESPONSE_FORWARD = 1'b1,
  parameter bit READ4_RESPONSE_FORWARD = 1'b1,
  localparam int unsigned EVENT_ADDR_W =
    (EVENT_COUNT <= 1) ? 1 : $clog2(EVENT_COUNT)
) (
  input  wire logic                    clk_i,          // 系统时钟
  input  wire logic                    reset_n,        // 异步低有效复位
  input  wire logic                    clear_i,        // 同步清空事件表请求
  output wire logic                    init_done_o,    // 初始化完成标志

  input  wire logic                    write_valid_i,  // 公共写使能
  input  wire logic [EVENT_ADDR_W-1:0] write_addr_i,   // 公共写地址
  input  wire logic [18:0]             write_data_i,   // 公共写数据

  input  wire logic                    read0_valid_i,  // 读端口 0 请求有效
  input  wire logic [EVENT_ADDR_W-1:0] read0_addr_i,   // 读端口 0 地址
  output wire logic                    read0_valid_o,  // 读端口 0 响应有效
  output wire logic [18:0]             read0_data_o,   // 读端口 0 数据

  input  wire logic                    read1_valid_i,  // 读端口 1 请求有效
  input  wire logic [EVENT_ADDR_W-1:0] read1_addr_i,   // 读端口 1 地址
  output wire logic                    read1_valid_o,  // 读端口 1 响应有效
  output wire logic [18:0]             read1_data_o,   // 读端口 1 数据

  input  wire logic                    read2_valid_i,  // 读端口 2 请求有效
  input  wire logic [EVENT_ADDR_W-1:0] read2_addr_i,   // 读端口 2 地址
  output wire logic                    read2_valid_o,  // 读端口 2 响应有效
  output wire logic [18:0]             read2_data_o,   // 读端口 2 数据

  input  wire logic                    read3_valid_i,  // 读端口 3 请求有效
  input  wire logic [EVENT_ADDR_W-1:0] read3_addr_i,   // 读端口 3 地址
  output wire logic                    read3_valid_o,  // 读端口 3 响应有效
  output wire logic [18:0]             read3_data_o,   // 读端口 3 数据

  input  wire logic                    read4_valid_i,  // 读端口 4 请求有效
  input  wire logic [EVENT_ADDR_W-1:0] read4_addr_i,   // 读端口 4 地址
  output wire logic                    read4_valid_o,  // 读端口 4 响应有效
  output wire logic [18:0]             read4_data_o    // 读端口 4 数据
);
  localparam logic [18:0] EVENT_RESET_ENTRY = 19'd0;

  // 五份 255x19 同步存储阵列，便于综合工具映射为独立读端口块 RAM。
  logic [18:0] event_mem0_q [0:EVENT_COUNT-1];
  logic [18:0] event_mem1_q [0:EVENT_COUNT-1];
  logic [18:0] event_mem2_q [0:EVENT_COUNT-1];
  logic [18:0] event_mem3_q [0:EVENT_COUNT-1];
  logic [18:0] event_mem4_q [0:EVENT_COUNT-1];
  logic [EVENT_ADDR_W-1:0] init_addr_q;
  logic                    init_done_q;
  logic                    memory_write_valid;
  logic [EVENT_ADDR_W-1:0] memory_write_addr;
  logic [18:0]             memory_write_data;
  logic [18:0] event_mem0_read_q;
  logic [18:0] event_mem1_read_q;
  logic [18:0] event_mem2_read_q;
  logic [18:0] event_mem3_read_q;
  logic [18:0] event_mem4_read_q;
  logic        read0_valid_q;
  logic        read1_valid_q;
  logic        read2_valid_q;
  logic        read3_valid_q;
  logic        read4_valid_q;
  logic [EVENT_ADDR_W-1:0] read0_addr_q;
  logic [EVENT_ADDR_W-1:0] read1_addr_q;
  logic [EVENT_ADDR_W-1:0] read2_addr_q;
  logic [EVENT_ADDR_W-1:0] read3_addr_q;
  logic [EVENT_ADDR_W-1:0] read4_addr_q;
  logic        read0_bypass_valid_q;
  logic        read1_bypass_valid_q;
  logic        read2_bypass_valid_q;
  logic        read3_bypass_valid_q;
  logic        read4_bypass_valid_q;
  logic [18:0] read0_bypass_data_q;
  logic [18:0] read1_bypass_data_q;
  logic [18:0] read2_bypass_data_q;
  logic [18:0] read3_bypass_data_q;
  logic [18:0] read4_bypass_data_q;

  assign init_done_o   = init_done_q;
  assign read0_valid_o = read0_valid_q;
  assign read1_valid_o = read1_valid_q;
  assign read2_valid_o = read2_valid_q;
  assign read3_valid_o = read3_valid_q;
  assign read4_valid_o = read4_valid_q;

  // 初始化阶段由初始化计数器独占写端口，初始化完成后切回业务写请求。
  always_comb begin
    memory_write_valid = 1'b1;
    memory_write_addr = init_addr_q;
    memory_write_data = EVENT_RESET_ENTRY;
    if (init_done_q) begin
      memory_write_valid = write_valid_i;
      memory_write_addr = write_addr_i;
      memory_write_data = write_data_i;
    end
  end

  // 五路读响应各自独立输出与前递：当某端口未开启响应周期写前递时，其数据通路完全不依赖写口。
  wire logic [18:0] read0_base_data = read0_bypass_valid_q ? read0_bypass_data_q : event_mem0_read_q;
  wire logic [18:0] read1_base_data = read1_bypass_valid_q ? read1_bypass_data_q : event_mem1_read_q;
  wire logic [18:0] read2_base_data = read2_bypass_valid_q ? read2_bypass_data_q : event_mem2_read_q;
  wire logic [18:0] read3_base_data = read3_bypass_valid_q ? read3_bypass_data_q : event_mem3_read_q;
  wire logic [18:0] read4_base_data = read4_bypass_valid_q ? read4_bypass_data_q : event_mem4_read_q;

  assign read0_data_o = (READ0_RESPONSE_FORWARD && read0_valid_q && write_valid_i &&
                         (read0_addr_q == write_addr_i))
                        ? write_data_i : read0_base_data;
  assign read1_data_o = (READ1_RESPONSE_FORWARD && read1_valid_q && write_valid_i &&
                         (read1_addr_q == write_addr_i))
                        ? write_data_i : read1_base_data;
  assign read2_data_o = (READ2_RESPONSE_FORWARD && read2_valid_q && write_valid_i &&
                         (read2_addr_q == write_addr_i))
                        ? write_data_i : read2_base_data;
  assign read3_data_o = (READ3_RESPONSE_FORWARD && read3_valid_q && write_valid_i &&
                         (read3_addr_q == write_addr_i))
                        ? write_data_i : read3_base_data;
  assign read4_data_o = (READ4_RESPONSE_FORWARD && read4_valid_q && write_valid_i &&
                         (read4_addr_q == write_addr_i))
                        ? write_data_i : read4_base_data;

  // 控制与同拍写前递寄存器：复位或 clear_i 时重新触发初始化清零。
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      init_addr_q <= '0;
      init_done_q <= 1'b0;
      read0_valid_q <= 1'b0;
      read1_valid_q <= 1'b0;
      read2_valid_q <= 1'b0;
      read3_valid_q <= 1'b0;
      read4_valid_q <= 1'b0;
      read0_addr_q <= '0;
      read1_addr_q <= '0;
      read2_addr_q <= '0;
      read3_addr_q <= '0;
      read4_addr_q <= '0;
      read0_bypass_valid_q <= 1'b0;
      read1_bypass_valid_q <= 1'b0;
      read2_bypass_valid_q <= 1'b0;
      read3_bypass_valid_q <= 1'b0;
      read4_bypass_valid_q <= 1'b0;
      read0_bypass_data_q <= '0;
      read1_bypass_data_q <= '0;
      read2_bypass_data_q <= '0;
      read3_bypass_data_q <= '0;
      read4_bypass_data_q <= '0;
    end else if (clear_i) begin
      init_addr_q <= '0;
      init_done_q <= 1'b0;
      read0_valid_q <= 1'b0;
      read1_valid_q <= 1'b0;
      read2_valid_q <= 1'b0;
      read3_valid_q <= 1'b0;
      read4_valid_q <= 1'b0;
      read0_bypass_valid_q <= 1'b0;
      read1_bypass_valid_q <= 1'b0;
      read2_bypass_valid_q <= 1'b0;
      read3_bypass_valid_q <= 1'b0;
      read4_bypass_valid_q <= 1'b0;
    end else begin
      if (!init_done_q) begin
        if (init_addr_q == EVENT_ADDR_W'(EVENT_COUNT - 1)) begin
          init_done_q <= 1'b1;
        end else begin
          init_addr_q <= init_addr_q + 1'b1;
        end
      end

      read0_valid_q <= init_done_q && read0_valid_i;
      read1_valid_q <= init_done_q && read1_valid_i;
      read2_valid_q <= init_done_q && read2_valid_i;
      read3_valid_q <= init_done_q && read3_valid_i;
      read4_valid_q <= init_done_q && read4_valid_i;
      if (read0_valid_i) begin
        read0_addr_q <= read0_addr_i;
        read0_bypass_valid_q <= write_valid_i && (write_addr_i == read0_addr_i);
        read0_bypass_data_q <= write_data_i;
      end
      if (read1_valid_i) begin
        read1_addr_q <= read1_addr_i;
        read1_bypass_valid_q <= write_valid_i && (write_addr_i == read1_addr_i);
        read1_bypass_data_q <= write_data_i;
      end
      if (read2_valid_i) begin
        read2_addr_q <= read2_addr_i;
        read2_bypass_valid_q <= write_valid_i && (write_addr_i == read2_addr_i);
        read2_bypass_data_q <= write_data_i;
      end
      if (read3_valid_i) begin
        read3_addr_q <= read3_addr_i;
        read3_bypass_valid_q <= write_valid_i && (write_addr_i == read3_addr_i);
        read3_bypass_data_q <= write_data_i;
      end
      if (read4_valid_i) begin
        read4_addr_q <= read4_addr_i;
        read4_bypass_valid_q <= write_valid_i && (write_addr_i == read4_addr_i);
        read4_bypass_data_q <= write_data_i;
      end
    end
  end

  // 存储阵列不带复位分支以保证块 RAM 推断。
  always_ff @(posedge clk_i) begin
    if (read0_valid_i)
      event_mem0_read_q <= event_mem0_q[read0_addr_i];
    if (read1_valid_i)
      event_mem1_read_q <= event_mem1_q[read1_addr_i];
    if (read2_valid_i)
      event_mem2_read_q <= event_mem2_q[read2_addr_i];
    if (read3_valid_i)
      event_mem3_read_q <= event_mem3_q[read3_addr_i];
    if (read4_valid_i)
      event_mem4_read_q <= event_mem4_q[read4_addr_i];

    if (memory_write_valid) begin
      event_mem0_q[memory_write_addr] <= memory_write_data;
      event_mem1_q[memory_write_addr] <= memory_write_data;
      event_mem2_q[memory_write_addr] <= memory_write_data;
      event_mem3_q[memory_write_addr] <= memory_write_data;
      event_mem4_q[memory_write_addr] <= memory_write_data;
    end
  end
endmodule
