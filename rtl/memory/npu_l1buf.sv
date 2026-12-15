`default_nettype none
`ifndef NPU_L1_EXTERNAL_BANK
module npu_l1buf_bank #(
  parameter int unsigned ROWS = 8192,
  localparam int unsigned ROW_W = (ROWS <= 1) ? 1 : $clog2(ROWS)
) (
  input wire logic clk_i,
  input wire logic read_enable_i,
  input wire logic [ROW_W-1:0] read_row_i,
  output wire logic [63:0] rdata_o,
  input wire logic write_enable_i,
  input wire logic [ROW_W-1:0] write_row_i,
  input wire logic [63:0] wdata_i,
  input wire logic [7:0] wstrb_i
);
  // One 64-bit 1R1W bank with explicit byte write enables. Keeping the
  // byte-enable conditions at the memory write port lets Vivado infer the
  // BRAM write lanes directly instead of replicating eight RAM wrapper
  // interfaces. The controller prevents same-row read/write collisions.
  (* ram_style = "block" *) logic [63:0] memory_q [0:ROWS-1];
  // 第一级为 BRAM 同步读，第二级可吸收到 RAMB36 的输出寄存器。
  // 数据不复位；控制器的完成标签保证未完成读的数据不可见。
  logic [63:0] read_data_q;
  logic [63:0] rdata_q;
  logic read_enable_q;
  assign rdata_o = rdata_q;
  always_ff @(posedge clk_i) begin
    read_enable_q <= read_enable_i;
    if (read_enable_q) rdata_q <= read_data_q;
    if (write_enable_i) begin
      if (wstrb_i[0]) memory_q[write_row_i][7:0] <= wdata_i[7:0];
      if (wstrb_i[1]) memory_q[write_row_i][15:8] <= wdata_i[15:8];
      if (wstrb_i[2]) memory_q[write_row_i][23:16] <= wdata_i[23:16];
      if (wstrb_i[3]) memory_q[write_row_i][31:24] <= wdata_i[31:24];
      if (wstrb_i[4]) memory_q[write_row_i][39:32] <= wdata_i[39:32];
      if (wstrb_i[5]) memory_q[write_row_i][47:40] <= wdata_i[47:40];
      if (wstrb_i[6]) memory_q[write_row_i][55:48] <= wdata_i[55:48];
      if (wstrb_i[7]) memory_q[write_row_i][63:56] <= wdata_i[63:56];
    end
    if (read_enable_i) read_data_q <= memory_q[read_row_i];
  end
endmodule
`endif

module npu_l1buf #(
  parameter int unsigned CLIENTS   = 6,
  parameter int unsigned L1_BYTES  = 2 * 1024 * 1024,
  parameter int unsigned BANKS     = 4,
  parameter int unsigned PANEL_LANES = 32,
  parameter bit NATIVE_READ_ENABLE = 1'b0,
  parameter int unsigned NATIVE_READ_DATA_W = 256,
  parameter bit PANEL_BC_64B_ALIGNED = 1'b0,
  localparam int unsigned CLIENT_W = (CLIENTS <= 1) ? 1 : $clog2(CLIENTS),
  localparam int unsigned WORDS    = L1_BYTES / 8,
  localparam int unsigned ROWS     = WORDS / BANKS,
  localparam int unsigned BANK_W   = (BANKS <= 1) ? 1 : $clog2(BANKS),
  localparam int unsigned ROW_W    = (ROWS <= 1) ? 1 : $clog2(ROWS)
) (
  input  wire logic                    clk_i,
  input  wire logic                    reset_n,
  input  wire logic                             native_req_valid_i,
  output wire logic                             native_req_ready_o,
  input  wire logic [20:0]                      native_req_addr_i,
  input  wire logic [NATIVE_READ_DATA_W/64-1:0] native_req_mask_i,
  output wire logic                             native_rsp_valid_o,
  input  wire logic                             native_rsp_ready_i,
  output wire logic [NATIVE_READ_DATA_W-1:0]    native_rsp_data_o,
  output wire logic [2:0]                       native_rsp_status_o,

  input  wire logic [CLIENTS-1:0]               req_valid_i,
  output wire logic [CLIENTS-1:0]               req_ready_o,
  input  wire logic [CLIENTS-1:0]               req_write_i,
  input  wire logic [CLIENTS*21-1:0]            req_addr_i,
  input  wire logic [CLIENTS*64-1:0]            req_wdata_i,
  input  wire logic [CLIENTS*8-1:0]             req_wstrb_i,

  output wire logic [CLIENTS-1:0]               rsp_valid_o,
  input  wire logic [CLIENTS-1:0]               rsp_ready_i,
  output wire logic [CLIENTS*64-1:0]            rsp_rdata_o,
  output wire logic [CLIENTS*3-1:0]             rsp_status_o,

  input  wire logic                             panel_req_valid_i,
  output wire logic                             panel_req_ready_o,
  input  wire logic                             panel_req_write_i,
  input  wire logic                             panel_req_b_only_i,
  input  wire logic                             panel_req_compact_a_i,
  input  wire logic [1:0]                       panel_req_dtype_i,
  input  wire logic [20:0]                      panel_req_a_base_i,
  input  wire logic [20:0]                      panel_req_b_base_i,
  input  wire logic [20:0]                      panel_req_c_base_i,
  input  wire logic [14:0]                      panel_req_group_i,
  input  wire logic [2:0]                       panel_req_pair_i,
  input  wire logic [16*64-1:0]                 panel_req_wdata_i,
  output wire logic                             panel_rsp_valid_o,
  input  wire logic                             panel_rsp_ready_i,
  output wire logic [PANEL_LANES*64-1:0]        panel_rsp_rdata_o,
  output wire logic [2:0]                       panel_rsp_status_o,

  output wire logic                             l1_idle_o,
  output wire logic [CLIENTS-1:0]               write_pending_o,
  output wire logic                             panel_write_pending_o
);
  import npu_rtl_pkg::*;

  // 请求入队时一次预留端到端响应额度，仲裁无需等待完成计数反馈。
  // 两项请求队列与八项响应额度覆盖命令、BRAM、返回选择和响应背压；
  // 额度仅由入口握手与响应消费更新，bank 仲裁不再位于额度计数的路径上。
  // 每客户端采用两项直出队头移位队列，消除 request_head_q 指针多路器，
  // 并提前译码读/写合法与故障标志，缩短仲裁与命令装填的关键组合路径。
  logic [CLIENTS-1:0] request_valid_q, request_execute;
  logic [CLIENTS-1:0] request_push;
  logic [3:0] reserved_count_q [CLIENTS];
  logic [BANKS-1:0] request_bank_hit [CLIENTS];
  logic [2:0] input_status [CLIENTS];
  logic [CLIENTS-1:0] request_write_q;
  logic [CLIENTS-1:0] request_read_ok_q, request_write_ok_q, request_fault_q;
  logic [63:0] request_wdata_q [CLIENTS];
  logic [7:0] request_wstrb_q [CLIENTS];
  logic [BANK_W-1:0] request_bank [CLIENTS];
  logic [ROW_W-1:0] request_row [CLIENTS];
  logic [2:0] request_status [CLIENTS];
`ifndef SYNTHESIS
  // 供白盒仿真测试观测的等效两项队列信号（综合时剔除）。
  logic [CLIENTS-1:0] request_head_q;
  logic [1:0]         request_count_q [CLIENTS];
  logic               request_write_mem [CLIENTS][2];
`endif
  logic [CLIENTS-1:0] completion_valid_q, completion_read_q;
  logic [CLIENTS-1:0] response_stage_valid_q;
  logic [CLIENTS-1:0] completion_issue_valid_q, completion_banked_valid_q;
  typedef struct packed {
    logic read;
    logic [BANK_W-1:0] bank;
    logic [2:0] status;
  } ordinary_tag_t;
  ordinary_tag_t completion_issue_tag_q [CLIENTS], completion_banked_tag_q [CLIENTS];
  ordinary_tag_t response_stage_tag_q [CLIENTS];
  logic [BANK_W-1:0] completion_bank_q [CLIENTS];
  logic [2:0] completion_status_q [CLIENTS];
  logic [3:0] rsp_count_q [CLIENTS];
  logic [CLIENTS-1:0] rsp_pop;
  logic [2:0] rsp_read_slot [CLIENTS];

  logic [BANKS-1:0] normal_bank_read, normal_bank_write;
  logic [CLIENTS-1:0] normal_read_grant [BANKS], normal_write_grant [BANKS];
  logic [CLIENTS-1:0] request_same_row [CLIENTS];
  wire [CLIENTS*ROW_W-1:0] request_rows_bus;
  wire [CLIENTS*CLIENTS-1:0] request_same_row_bus;
  logic [BANKS-1:0] bank_read_enable, bank_write_enable;
  logic [ROW_W-1:0] bank_read_row [BANKS], bank_write_row [BANKS];
  logic [63:0] bank_wdata [BANKS];
  logic [7:0] bank_wstrb [BANKS];
  logic [63:0] bank_rdata [BANKS];
  // 仲裁结果先保存到每 bank 的命令寄存器，再驱动固定位置的 BRAM。
  typedef struct packed {
    logic [ROW_W-1:0] read_row, write_row;
    logic [63:0] wdata;
    logic [7:0] wstrb;
  } bank_command_t;
  bank_command_t bank_command_q [BANKS];
  logic [BANKS-1:0] bank_read_enable_q, bank_write_enable_q;

  logic [BANKS*64-1:0] bank_return_payload;
  logic native_valid,native_ready,native_fire,native_idle,native_compete,native_compete_q,native_panel_conflict;
  logic [BANK_W-1:0] native_start;
  logic [CLIENTS-1:0] native_client_same_row,native_client_overlap;
  logic [BANKS-1:0] native_mask,native_grant,native_wrap_mask;
  logic [BANKS*ROW_W-1:0] native_rows;
  logic [ROW_W-1:0] native_base_row, native_next_row;
  logic [2:0] native_quantum_q;
  // 宽读直接驱动各 bank 行地址，不进入普通客户端的任意地址交叉连接。
  if(NATIVE_READ_ENABLE)begin:g_native_read
    npu_l1_bank_read_port #(.DATA_W(NATIVE_READ_DATA_W),.BANKS(BANKS),.L1_BYTES(L1_BYTES)) u_port(
      .clk_i(clk_i),.reset_n(reset_n),.req_valid_i(native_req_valid_i),.req_ready_o(native_req_ready_o),
      .req_addr_i(native_req_addr_i),.req_mask_i(native_req_mask_i),
      .rsp_valid_o(native_rsp_valid_o),.rsp_ready_i(native_rsp_ready_i),
      .rsp_data_o(native_rsp_data_o),.rsp_status_o(native_rsp_status_o),
      .issue_valid_o(native_valid),.issue_ready_i(native_ready),
      .bank_mask_o(native_mask),.bank_start_o(native_start),.bank_rows_o(native_rows),
      .bank_base_row_o(native_base_row),.bank_next_row_o(native_next_row),
      .bank_wrap_mask_o(native_wrap_mask),.bank_data_i(bank_return_payload),.idle_o(native_idle));
  end else begin:g_no_native_read
    assign native_req_ready_o=1'b0;assign native_rsp_valid_o=1'b0;
    assign native_rsp_data_o='0;assign native_rsp_status_o='0;
    assign native_valid=1'b0;assign native_mask='0;assign native_start='0;
    assign native_rows='0;assign native_base_row='0;assign native_next_row='0;
    assign native_wrap_mask='0;assign native_idle=1'b1;
  end
  // 每连续七次宽读后，给发生同 bank 冲突的普通请求一次机会；无竞争不留空拍。
  // 面板已预约的读口或同一行写口优先，宽读整体等待以保持一拍一组的原子性。
  always_comb begin
    native_compete=1'b0;native_panel_conflict=1'b0;
    for(integer bank=0;bank<BANKS;bank++)begin
      if(native_mask[bank])begin
        if(panel_request_execute && panel_bank_enable[bank] &&
           (!panel_stage_write_q || BANKS==4 || panel_bank_row[bank]==native_rows[bank*ROW_W+:ROW_W]))
          native_panel_conflict=1'b1;
      end
    end
    for(integer client=0;client<CLIENTS;client++)
      if((request_read_ok_q[client] || (request_write_ok_q[client] && native_client_same_row[client])) &&
         native_client_overlap[client])
        native_compete=1'b1;
  end
  // 连续宽拍至多跨一次行边界，基行与跨行地址均直接来自宽读请求队头寄存器。
  for(genvar client=0;client<CLIENTS;client++)begin:g_native_client
    assign native_client_overlap[client]=|(native_mask & request_bank_hit[client]);
    assign native_client_same_row[client]=request_bank[client]<native_start
      ? request_row[client]==native_next_row : request_row[client]==native_base_row;
  end
  // 公平性仅需上一拍竞争快照；不把全局竞争归约串到bank命令数据选择前。
  assign native_ready=!native_panel_conflict && !(native_compete_q && native_quantum_q==7);
  assign native_fire=native_valid && native_ready;
  assign native_grant=native_mask & {BANKS{native_fire}};
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin native_quantum_q<=0;native_compete_q<=0;end
    else begin
      native_compete_q<=native_compete;
      if(native_valid && native_compete_q && native_quantum_q==7)native_quantum_q<=0;
      else if(native_fire)native_quantum_q<=native_quantum_q+1'b1;
    end

  // A/C uses all 16 banks.  B follows on the next cycle using sixteen banks
  // for packed INT4, eight for INT8, or four for INT16. Ordinary clients may
  // use every bank not reserved by the current panel phase.
  logic panel_stage_valid_q, panel_stage_write_q, panel_stage_b_only_q;
  // Logical panels keep sixteen A/C words and up to sixteen B words.
  // Four/eight banks issue each logical half in four/two bank-width chunks.
  localparam int HALF_CHUNKS = BANKS < 16 ? 16 / BANKS : 1;
  localparam int CHUNK_W = $clog2(2 * HALF_CHUNKS);
  localparam int GATHER_BITS = (BANKS < 16 ? 32 - BANKS : 16) * 64;
  logic [CHUNK_W-1:0] panel_chunk_q, panel_capture_chunk_q;
  wire panel_phase_q = panel_chunk_q[CHUNK_W-1];
  logic [1:0] panel_stage_dtype_q;
  wire panel_input_narrow = panel_req_dtype_i == NPU_DTYPE_INT4 ||
                            panel_req_dtype_i == NPU_DTYPE_INT8;
  wire panel_stage_narrow = panel_stage_dtype_q == NPU_DTYPE_INT4 ||
                            panel_stage_dtype_q == NPU_DTYPE_INT8;
  wire panel_input_int4 = panel_req_dtype_i == NPU_DTYPE_INT4;
  wire panel_stage_int4 = panel_stage_dtype_q == NPU_DTYPE_INT4;
  // Form group starts at request capture, outside the bank-arbitration path.
  // Keep all carry bits: a malformed 15-bit group can exceed 4 MiB.
  logic [BANK_W-1:0] panel_main_start_bank_q, panel_b_start_bank_q, panel_phase_start_bank;
  logic [22:0] panel_input_main_start;
  logic [BANK_W-1:0] panel_capture_start_bank_q;
  logic [22:0] panel_input_a_start, panel_input_b_start, panel_input_c_start;
  logic [2:0] panel_input_status, panel_stage_status_q;
  logic [16*64-1:0] panel_stage_wdata_q;
  logic panel_request_execute, panel_stage_ready, panel_last;
  logic [2:0] panel_request_status;
  logic [BANKS-1:0] panel_bank_enable;
  logic [BANKS-1:0] panel_main_bank_enable_q;
  logic [BANKS-1:0] panel_b_bank_enable_q;
  logic [ROW_W-1:0] panel_bank_row [BANKS];
  wire [2*HALF_CHUNKS*ROW_W-1:0] panel_arb_rows [BANKS];
  logic [63:0] panel_bank_wdata [BANKS];
  logic [63:0] panel_rotated_write_data [BANKS];
  logic [63:0] panel_rotated_read_data [BANKS];
  logic panel_capture_valid_q, panel_capture_last_q;
  logic panel_capture_phase_q, panel_capture_b_only_q, panel_capture_read_q;
  logic [PANEL_LANES-1:0] panel_capture_lanes_q;
  logic [2:0] panel_capture_status_q;
  logic [GATHER_BITS-1:0] panel_gather_q;
  logic [PANEL_LANES*64-1:0] panel_capture_data;
  logic panel_capture_pop, panel_capture_ready, panel_capture_read_stall;

  // 面板读标签与两级 BRAM 读同步。返回队列保存实际数据，输出回压不再
  // 要求整个 bank 保持旧读值，普通客户端可使用没有被当前请求占用的端口。
  typedef struct packed {
    logic last, phase, b_only, read, write;
    logic [CHUNK_W-1:0] chunk;
    logic [PANEL_LANES-1:0] lanes;
    logic [2:0] status;
    logic [BANK_W-1:0] start_bank;
  } panel_tag_t;
  typedef struct packed {
    panel_tag_t tag;
    logic [BANKS*64-1:0] data;
  } panel_return_t;
  panel_tag_t panel_issue_q [3];
  logic [2:0] panel_issue_valid_q;
  logic [3:0] panel_reserved_q, panel_reserved_writes_q;
  logic [63:0] panel_return_data [BANKS];
  panel_return_t panel_return_head;
  logic panel_return_ready;
  for(genvar bank=0;bank<BANKS;bank++) begin : g_return_data
    assign bank_return_payload[bank*64+:64] = bank_rdata[bank];
    assign panel_return_data[bank] = panel_return_head.data[bank*64+:64];
  end
  npu_sync_fifo #(.WIDTH($bits(panel_return_t)),.DEPTH(8),
    .REGISTER_STORAGE(1'b1),.CUT_READY(1'b1)) u_panel_return_fifo (
    .clk_i,.reset_n,.clear_i(1'b0),
    .s_valid_i(panel_issue_valid_q[2]),.s_ready_o(panel_return_ready),
    .s_data_i({panel_issue_q[2],bank_return_payload}),
    .m_valid_o(panel_capture_valid_q),.m_ready_i(panel_capture_pop),
    .m_data_o(panel_return_head),.empty_after_o()
  );
  assign panel_capture_ready = panel_reserved_q < 4'd8;
  assign panel_capture_last_q = panel_return_head.tag.last;
  assign panel_capture_chunk_q = panel_return_head.tag.chunk;
  assign panel_capture_phase_q = panel_return_head.tag.phase;
  assign panel_capture_b_only_q = panel_return_head.tag.b_only;
  assign panel_capture_read_q = panel_return_head.tag.read;
  assign panel_capture_lanes_q = panel_return_head.tag.lanes;
  assign panel_capture_status_q = panel_return_head.tag.status;
  assign panel_capture_start_bank_q = panel_return_head.tag.start_bank;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) begin
      panel_issue_valid_q <= 0;
      panel_reserved_q <= 0;
      panel_reserved_writes_q <= 0;
    end else begin
      panel_issue_valid_q <= {panel_issue_valid_q[1:0],panel_request_execute};
      case({panel_request_execute,panel_capture_pop})
        2'b10: panel_reserved_q <= panel_reserved_q+1'b1;
        2'b01: panel_reserved_q <= panel_reserved_q-1'b1;
        default: begin end
      endcase
      case({panel_request_execute && panel_stage_write_q,
            panel_capture_pop && panel_return_head.tag.write})
        2'b10: panel_reserved_writes_q <= panel_reserved_writes_q+1'b1;
        2'b01: panel_reserved_writes_q <= panel_reserved_writes_q-1'b1;
        default: begin end
      endcase
    end
  end
  always_ff @(posedge clk_i) begin
    panel_issue_q[2] <= panel_issue_q[1];
    panel_issue_q[1] <= panel_issue_q[0];
    panel_issue_q[0].last <= panel_last;
    panel_issue_q[0].chunk <= panel_chunk_q;
    panel_issue_q[0].phase <= panel_phase_q || panel_stage_b_only_q;
    panel_issue_q[0].b_only <= panel_stage_b_only_q;
    panel_issue_q[0].read <= !panel_stage_write_q && panel_request_status == NPU_L1_OK;
    panel_issue_q[0].write <= panel_stage_write_q;
    panel_issue_q[0].status <= panel_request_status;
    panel_issue_q[0].start_bank <= panel_phase_start_bank;
    for(int lane=0;lane<PANEL_LANES;lane++)
      panel_issue_q[0].lanes[lane] <= BANKS < 16
        ? (lane/BANKS == int'(panel_chunk_q) &&
            (!panel_phase_q || panel_stage_int4 ||
             (panel_stage_narrow && lane < 24) || lane < 20))
        : ((panel_phase_q || panel_stage_b_only_q)
            ? (lane >= 16 && (panel_stage_int4 ||
                (panel_stage_narrow && lane < 24) || lane < 20)) : lane < 16);
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i) if(reset_n && panel_issue_valid_q[2])
    assert(panel_return_ready) else $fatal(1,"L1 panel return credit overflow");
`endif

  // Report accepted ordinary writes while queued or committing to RAM.
  // Consumers also include their external upstream write-valid signals.
  // Completion covers the cycle immediately following the RAM edge.
  assign panel_write_pending_o = (panel_req_valid_i && panel_req_write_i)
      || (panel_stage_valid_q && panel_stage_write_q)
      || (panel_reserved_writes_q != 0);

  for (genvar client = 0; client < CLIENTS; client++) begin : g_client
    // 两项直出队头移位队列（head 为队头直出寄存器，tail 为次项缓冲寄存器）。
    logic head_valid_q, tail_valid_q;
    logic head_write_q, tail_write_q;
    logic head_read_ok_q, head_write_ok_q, head_fault_q;
    logic tail_read_ok_q, tail_write_ok_q, tail_fault_q;
    logic [BANK_W-1:0] head_bank_q, tail_bank_q;
    logic [ROW_W-1:0]  head_row_q, tail_row_q;
    logic [63:0]       head_wdata_q, tail_wdata_q;
    logic [7:0]        head_wstrb_q, tail_wstrb_q;
    logic [2:0]        head_status_q, tail_status_q;
    logic [BANKS-1:0]  head_bank_hit_q, tail_bank_hit_q;

    wire [BANK_W-1:0] in_bank = req_addr_i[client*21 + 3 +: BANK_W];
    wire [ROW_W-1:0]  in_row  = req_addr_i[client*21 + 3 + BANK_W +: ROW_W];
    wire [BANKS-1:0]  in_bank_hit;
    for (genvar b = 0; b < BANKS; b++) begin : g_in_bank_hit
      assign in_bank_hit[b] = (in_bank == BANK_W'(b));
    end

    assign input_status[client] = req_addr_i[client*21 +: 3] != 0
        ? NPU_L1_PROTOCOL_ERROR
        : req_addr_i[client*21 +: 21] > 21'(L1_BYTES - 8)
          ? NPU_L1_ADDR_FAULT : NPU_L1_OK;
    wire in_ok       = (input_status[client] == NPU_L1_OK);
    wire in_read_ok  = in_ok && !req_write_i[client];
    wire in_write_ok = in_ok && req_write_i[client];
    wire in_fault    = !in_ok;

    assign write_pending_o[client] = (head_valid_q && head_write_q)
        || (tail_valid_q && tail_write_q)
        || (completion_valid_q[client] && !completion_read_q[client])
        || (completion_issue_valid_q[client] && !completion_issue_tag_q[client].read)
        || (completion_banked_valid_q[client] && !completion_banked_tag_q[client].read)
        || (response_stage_valid_q[client] && !response_stage_tag_q[client].read);
    assign request_valid_q[client]    = head_valid_q;
    assign request_write_q[client]    = head_write_q;
    assign request_read_ok_q[client]  = head_read_ok_q;
    assign request_write_ok_q[client] = head_write_ok_q;
    assign request_fault_q[client]    = head_fault_q;
    assign request_wdata_q[client]    = head_wdata_q;
    assign request_wstrb_q[client]    = head_wstrb_q;
    assign request_bank[client]       = head_bank_q;
    assign request_row[client]        = head_row_q;
    assign request_status[client]     = head_status_q;
    assign request_bank_hit[client]   = head_bank_hit_q;
`ifndef SYNTHESIS
    assign request_head_q[client]       = 1'b0;
    assign request_count_q[client]      = {tail_valid_q, head_valid_q && !tail_valid_q};
    assign request_write_mem[client][0] = head_write_q;
    assign request_write_mem[client][1] = tail_write_q;
`endif

    assign rsp_read_slot[client] = 3'(rsp_count_q[client] - 1'b1);
    assign rsp_valid_o[client]   = rsp_count_q[client] != 0;
    assign rsp_pop[client]       = rsp_valid_o[client] && rsp_ready_i[client];
    // 入口最多接收八项未消费请求；已入队请求自带响应额度，允许立即仲裁。
    assign req_ready_o[client]   = !tail_valid_q &&
        (!reserved_count_q[client][3] || rsp_pop[client]);
    assign request_push[client]  = req_valid_i[client] && req_ready_o[client];
    assign request_rows_bus[client*ROW_W +: ROW_W] = request_row[client];
    assign request_same_row_bus[client*CLIENTS +: CLIENTS] = request_same_row[client];
    for (genvar other = 0; other < CLIENTS; other++) begin : g_row_compare
      assign request_same_row[client][other] = request_row[client] == request_row[other];
    end
    // 客户端授权仅来自其命中的单个 bank，直接归约得到执行弹出信号。
    logic [BANKS-1:0] bank_grants;
    for (genvar bank = 0; bank < BANKS; bank++) begin : g_grant
      assign bank_grants[bank] = normal_read_grant[bank][client]
          || normal_write_grant[bank][client];
    end
    assign request_execute[client] = (|bank_grants) || head_fault_q;

`ifndef SYNTHESIS
    always_ff @(posedge clk_i) if(reset_n) begin
      assert(reserved_count_q[client] <= 8 && rsp_count_q[client] <= 8 &&
             rsp_count_q[client] <= reserved_count_q[client])
        else $fatal(1,"L1 ingress credit overflow client=%0d",client);
      if(request_execute[client]) assert(request_valid_q[client] && reserved_count_q[client] != 0)
        else $fatal(1,"L1 grant without reservation client=%0d",client);
    end
`endif

    logic [66:0] response_insert, response_oldest;
    // 16:1 bank 选择拆成两级 4:1；中间寄存器靠近四个 bank 的返回端。
    // 有效位与 status/read/bank 标签同时多走一拍，不增加 RAM 端口或改变访问顺序。
    logic [63:0] return_group_q [BANKS/4];
    for (genvar group=0;group<BANKS/4;group++) begin : g_return_group
      always_ff @(posedge clk_i)
        return_group_q[group] <= bank_rdata[group*4+int'(completion_bank_q[client][1:0])];
    end
    always_ff @(posedge clk_i)
      response_stage_tag_q[client] <= {completion_read_q[client],
          completion_bank_q[client],completion_status_q[client]};
    assign response_insert = {response_stage_tag_q[client].status,
        response_stage_tag_q[client].read
        ? return_group_q[int'(response_stage_tag_q[client].bank)>>2] : 64'd0};
    assign rsp_rdata_o[client*64 +: 64] = response_oldest[63:0];
    assign rsp_status_o[client*3 +: 3] = response_oldest[66:64];
    for (genvar bit_idx = 0; bit_idx < 67; bit_idx++) begin : g_response_shift
      (* shreg_extract = "yes" *) logic [7:0] shift_q;
      always_ff @(posedge clk_i)
        if (response_stage_valid_q[client])
          shift_q <= {shift_q[6:0], response_insert[bit_idx]};
      assign response_oldest[bit_idx] = shift_q[rsp_read_slot[client]];
    end

    // 队头/次项装载控制：空队直入队头，队头弹出时优先从次项补位，其次由同拍入队补位。
    wire load_head_from_tail = request_execute[client] && tail_valid_q;
    wire load_head_from_in   = request_push[client] && (!head_valid_q || request_execute[client]);
    wire load_tail_from_in   = request_push[client] && head_valid_q && !request_execute[client];

    always_ff @(posedge clk_i) begin
      if (load_head_from_tail) begin
        head_bank_q  <= tail_bank_q;
        head_row_q   <= tail_row_q;
        head_wdata_q <= tail_wdata_q;
        head_wstrb_q <= tail_wstrb_q;
      end else if (load_head_from_in) begin
        head_bank_q  <= in_bank;
        head_row_q   <= in_row;
        head_wdata_q <= req_wdata_i[client*64 +: 64];
        head_wstrb_q <= req_wstrb_i[client*8 +: 8];
      end
      if (load_tail_from_in) begin
        tail_bank_q  <= in_bank;
        tail_row_q   <= in_row;
        tail_wdata_q <= req_wdata_i[client*64 +: 64];
        tail_wstrb_q <= req_wstrb_i[client*8 +: 8];
      end
    end

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        head_valid_q      <= 1'b0;
        tail_valid_q      <= 1'b0;
        head_write_q      <= 1'b0;
        tail_write_q      <= 1'b0;
        head_read_ok_q    <= 1'b0;
        head_write_ok_q   <= 1'b0;
        head_fault_q      <= 1'b0;
        tail_read_ok_q    <= 1'b0;
        tail_write_ok_q   <= 1'b0;
        tail_fault_q      <= 1'b0;
        head_status_q     <= NPU_L1_OK;
        tail_status_q     <= NPU_L1_OK;
        head_bank_hit_q   <= '0;
        tail_bank_hit_q   <= '0;
        reserved_count_q[client] <= '0;
        completion_valid_q[client] <= 1'b0;
        response_stage_valid_q[client] <= 1'b0;
        completion_issue_valid_q[client] <= 1'b0;
        completion_banked_valid_q[client] <= 1'b0;
        completion_read_q[client] <= 1'b0;
        completion_bank_q[client] <= '0;
        completion_status_q[client] <= NPU_L1_OK;
        rsp_count_q[client] <= '0;
      end else begin
        head_valid_q <= (head_valid_q && !request_execute[client]) || tail_valid_q || request_push[client];
        tail_valid_q <= (tail_valid_q && !request_execute[client]) || (head_valid_q && request_push[client] && !request_execute[client]);
        if (load_head_from_tail) begin
          head_write_q    <= tail_write_q;
          head_read_ok_q  <= tail_read_ok_q;
          head_write_ok_q <= tail_write_ok_q;
          head_fault_q    <= tail_fault_q;
          head_status_q   <= tail_status_q;
          head_bank_hit_q <= tail_bank_hit_q;
        end else if (load_head_from_in) begin
          head_write_q    <= req_write_i[client];
          head_read_ok_q  <= in_read_ok;
          head_write_ok_q <= in_write_ok;
          head_fault_q    <= in_fault;
          head_status_q   <= input_status[client];
          head_bank_hit_q <= in_bank_hit;
        end else if (request_execute[client]) begin
          head_read_ok_q  <= 1'b0;
          head_write_ok_q <= 1'b0;
          head_fault_q    <= 1'b0;
        end
        if (load_tail_from_in) begin
          tail_write_q    <= req_write_i[client];
          tail_read_ok_q  <= in_read_ok;
          tail_write_ok_q <= in_write_ok;
          tail_fault_q    <= in_fault;
          tail_status_q   <= input_status[client];
          tail_bank_hit_q <= in_bank_hit;
        end
        case ({request_push[client], rsp_pop[client]})
          2'b10: reserved_count_q[client] <= reserved_count_q[client] + 1'b1;
          2'b01: reserved_count_q[client] <= reserved_count_q[client] - 1'b1;
          default: begin end
        endcase
        completion_banked_valid_q[client] <= request_execute[client];
        completion_issue_valid_q[client] <= completion_banked_valid_q[client];
        completion_issue_tag_q[client] <= completion_banked_tag_q[client];
        completion_valid_q[client] <= completion_issue_valid_q[client];
        response_stage_valid_q[client] <= completion_valid_q[client];
        completion_banked_tag_q[client] <= {
          head_read_ok_q, head_bank_q, head_status_q};
        completion_read_q[client] <= completion_issue_tag_q[client].read;
        completion_bank_q[client] <= completion_issue_tag_q[client].bank;
        completion_status_q[client] <= completion_issue_tag_q[client].status;
        case ({response_stage_valid_q[client], rsp_pop[client]})
          2'b10: rsp_count_q[client] <= rsp_count_q[client] + 1'b1;
          2'b01: rsp_count_q[client] <= rsp_count_q[client] - 1'b1;
          default: begin end
        endcase
      end
    end
  end

  always_comb begin
    // 21-bit基址加15-bit group×128的最大值小于2^23，统一为23-bit无符号运算。
    panel_input_a_start = {2'b0, panel_req_a_base_i} +
        (panel_req_compact_a_i ? 23'd0 : (23'(panel_req_group_i) << 7));
    panel_input_b_start = {2'b0, panel_req_b_base_i} +
        (23'(panel_req_group_i) <<
          (panel_input_int4 ? 7 : (panel_input_narrow ? 6 : 5)));
    panel_input_c_start = {2'b0, panel_req_c_base_i} + (23'(panel_req_pair_i) << 7);
    panel_input_status = NPU_L1_OK;
    if (panel_req_write_i || panel_req_dtype_i == NPU_DTYPE_INT32) begin
      if (panel_input_c_start + 23'd128 > 23'(L1_BYTES))
        panel_input_status = NPU_L1_ADDR_FAULT;
      if (panel_input_c_start[2:0] != 0)
        panel_input_status = NPU_L1_PROTOCOL_ERROR;
    end else if (panel_req_b_only_i) begin
      if (panel_input_b_start +
            (panel_input_int4 ? 23'd128 :
             (panel_input_narrow ? 23'd64 : 23'd32)) > 23'(L1_BYTES))
        panel_input_status = NPU_L1_ADDR_FAULT;
      if (panel_input_b_start[2:0] != 0)
        panel_input_status = NPU_L1_PROTOCOL_ERROR;
    end else begin
      if (panel_input_a_start + 23'd128 > 23'(L1_BYTES) ||
          panel_input_b_start +
            (panel_input_int4 ? 23'd128 :
             (panel_input_narrow ? 23'd64 : 23'd32)) > 23'(L1_BYTES))
        panel_input_status = NPU_L1_ADDR_FAULT;
      if (panel_input_a_start[2:0] != 0 || panel_input_b_start[2:0] != 0)
        panel_input_status = NPU_L1_PROTOCOL_ERROR;
    end
    if (panel_req_dtype_i != NPU_DTYPE_INT4 &&
        panel_req_dtype_i != NPU_DTYPE_INT8 && panel_req_dtype_i != NPU_DTYPE_INT16 &&
        panel_req_dtype_i != NPU_DTYPE_INT32)
      panel_input_status = NPU_L1_PROTOCOL_ERROR;
    // Optional SoC profile: W4A8 B/C storage is 64-byte aligned. Compact-A
    // deliberately remains byte-group packed and can start in any bank.
    if (PANEL_BC_64B_ALIGNED) begin
      if (panel_req_write_i || panel_req_dtype_i == NPU_DTYPE_INT32) begin
        if (panel_input_c_start[5:0] != 0)
          panel_input_status = NPU_L1_PROTOCOL_ERROR;
      end else begin
        if (panel_input_b_start[5:0] != 0)
          panel_input_status = NPU_L1_PROTOCOL_ERROR;
      end
    end
  end

  assign panel_input_main_start =
      panel_req_write_i || panel_req_dtype_i == NPU_DTYPE_INT32
      ? panel_input_c_start
      : (panel_req_b_only_i ? panel_input_b_start : panel_input_a_start);
  assign panel_phase_start_bank = panel_phase_q || panel_stage_b_only_q
      ? panel_b_start_bank_q : panel_main_start_bank_q;
  assign panel_request_status = panel_stage_status_q;

  // A/C are exactly one bank-width of consecutive words. B is a shorter
  // consecutive run. The only possible row crossing is at the wrap bank;
  // determine it directly instead of adding and routing 24 lane addresses.
  for (genvar bank = 0; bank < BANKS; bank++) begin : g_panel_bank
    wire [BANK_W-1:0] input_b_lane = BANK_W'(bank) - panel_input_b_start[3 +: BANK_W];
    wire input_b_bank_enable = (panel_input_int4 && (BANKS <= 16 || input_b_lane < BANK_W'(16))) ||
        (BANKS <= 8 && panel_input_narrow) || BANKS == 4 || input_b_lane <
          (panel_input_narrow ? BANK_W'(8) : BANK_W'(4));
    // 首阶段的 bank 预约在入口生成。B-only 和错误状态不再穿过普通请求的
    // round-robin、同一行冲突及完成计数路径；流水拍数和实际预约范围不变。
    wire [22:0] input_first_start = panel_req_b_only_i
        ? panel_input_b_start : panel_input_main_start;
    // Decode the short B run at the existing request-capture boundary. Bank
    // arbitration then sees a registered reservation bit, without a subtract
    // and range compare ahead of round-robin and same-row collision logic.
    always_ff @(posedge clk_i) begin
      if (panel_stage_ready && panel_req_valid_i) begin
        panel_b_bank_enable_q[bank] <= panel_input_status == NPU_L1_OK &&
            input_b_bank_enable;
        panel_main_bank_enable_q[bank] <= panel_input_status == NPU_L1_OK &&
            (panel_req_b_only_i ? input_b_bank_enable :
              (BANKS <= 16 || BANK_W'(bank)-panel_input_main_start[3 +: BANK_W] < BANK_W'(16)));
      end
    end
    assign panel_bank_enable[bank] = panel_phase_q
        ? panel_b_bank_enable_q[bank] : panel_main_bank_enable_q[bank];
    wire main_wrap,b_wrap;
    if(bank==BANKS-1)begin:g_last_bank_wrap
      assign main_wrap=1'b0;assign b_wrap=1'b0;
    end else begin:g_bank_wrap
      assign main_wrap=BANK_W'(bank)<input_first_start[3 +: BANK_W];
      assign b_wrap=BANK_W'(bank)<panel_input_b_start[3 +: BANK_W];
    end
    logic [ROW_W-1:0] main_rows_q [HALF_CHUNKS], b_rows_q [HALF_CHUNKS];
    for (genvar chunk = 0; chunk < HALF_CHUNKS; chunk++) begin : g_chunk_row
      assign panel_arb_rows[bank][chunk*ROW_W+:ROW_W]=main_rows_q[chunk];
      assign panel_arb_rows[bank][(HALF_CHUNKS+chunk)*ROW_W+:ROW_W]=b_rows_q[chunk];
      always_ff @(posedge clk_i) begin
        if (panel_stage_ready && panel_req_valid_i) begin
          main_rows_q[chunk] <= ROW_W'(input_first_start >> (3 + BANK_W))
              + ROW_W'(main_wrap) + ROW_W'(chunk);
          b_rows_q[chunk] <= ROW_W'(panel_input_b_start >> (3 + BANK_W))
              + ROW_W'(b_wrap) + ROW_W'(chunk);
        end
      end
    end
    assign panel_bank_row[bank] = panel_phase_q
        ? b_rows_q[int'(panel_chunk_q) % HALF_CHUNKS]
        : main_rows_q[int'(panel_chunk_q) % HALF_CHUNKS];
    assign panel_bank_wdata[bank] = panel_rotated_write_data[bank];
  end
  // B/C starts are 64-byte aligned, so their bank index is only 0 or 8 and
  // needs one half swap. Compact-A keeps its generic barrel read because its
  // per-group byte stride can be smaller than 64 bytes (M=1 uses 8 bytes).
  if (PANEL_BC_64B_ALIGNED && BANKS == 16) begin : g_panel_rotate_bc_aligned
    for (genvar bank = 0; bank < BANKS; bank++) begin : g_word
      assign panel_rotated_write_data[bank] = panel_main_start_bank_q[BANK_W-1]
          ? panel_stage_wdata_q[((bank + BANKS/2) % BANKS)*64 +: 64]
          : panel_stage_wdata_q[bank*64 +: 64];
    end
    for (genvar level = 0; level <= BANK_W; level++) begin : g_a_read_rotate
      logic [63:0] read_data [BANKS];
      for (genvar bank = 0; bank < BANKS; bank++) begin : g_word
        if (level == 0) begin : g_input
          assign read_data[bank] = panel_return_data[bank];
        end else begin : g_stage
          assign read_data[bank] = panel_capture_start_bank_q[level-1]
              ? g_a_read_rotate[level-1].read_data[(bank + (1 << (level-1))) % BANKS]
              : g_a_read_rotate[level-1].read_data[bank];
        end
      end
    end
    for (genvar bank = 0; bank < BANKS; bank++) begin : g_read_output
      wire [63:0] half_swap_read_data = panel_capture_start_bank_q[BANK_W-1]
          ? panel_return_data[(bank + BANKS/2) % BANKS]
          : panel_return_data[bank];
      assign panel_rotated_read_data[bank] =
          (panel_capture_phase_q || panel_capture_b_only_q)
          ? half_swap_read_data : g_a_read_rotate[BANK_W].read_data[bank];
    end
  end else begin : g_panel_rotate_generic
    for (genvar level = 0; level <= BANK_W; level++) begin : g_panel_rotate
      logic [63:0] write_data [BANKS];
      logic [63:0] read_data [BANKS];
      for (genvar bank = 0; bank < BANKS; bank++) begin : g_word
        if (level == 0) begin : g_input
          if(bank<16)
            assign write_data[bank] = panel_stage_wdata_q[((int'(panel_chunk_q) % HALF_CHUNKS)*BANKS+bank)*64 +: 64];
          else assign write_data[bank] = 64'd0;
          assign read_data[bank] = panel_return_data[bank];
        end else begin : g_stage
          assign write_data[bank] = panel_main_start_bank_q[level-1]
              ? g_panel_rotate[level-1].write_data[(bank + BANKS - (1 << (level-1))) % BANKS]
              : g_panel_rotate[level-1].write_data[bank];
          assign read_data[bank] = panel_capture_start_bank_q[level-1]
              ? g_panel_rotate[level-1].read_data[(bank + (1 << (level-1))) % BANKS]
              : g_panel_rotate[level-1].read_data[bank];
        end
      end
    end
    for (genvar bank = 0; bank < BANKS; bank++) begin : g_output
      assign panel_rotated_write_data[bank] = g_panel_rotate[BANK_W].write_data[bank];
      assign panel_rotated_read_data[bank] = g_panel_rotate[BANK_W].read_data[bank];
    end
  end

  assign panel_last = panel_request_status != NPU_L1_OK ||
      (BANKS >= 16 ? (panel_phase_q || panel_stage_b_only_q ||
        panel_stage_write_q || panel_stage_dtype_q == NPU_DTYPE_INT32) :
      ((panel_stage_write_q || panel_stage_dtype_q == NPU_DTYPE_INT32)
        ? panel_chunk_q == CHUNK_W'(HALF_CHUNKS-1)
        : panel_chunk_q == CHUNK_W'(HALF_CHUNKS +
            (panel_stage_int4 ? (16+BANKS-1)/BANKS :
             panel_stage_narrow ? (8+BANKS-1)/BANKS : (4+BANKS-1)/BANKS)-1)));
  // Four-bank panels reserve both ports of each participating bank during
  // that chunk, cutting row-comparison feedback out of ordinary arbitration.
  // Ordinary R/W clients still operate concurrently between panel chunks.
  // A four-bank panel is pipelined at one RAM chunk per cycle. A separate
  // final response register frees the RAM outputs before the consumer retires
  // the whole panel. Response credit is registered; consumer ready never
  // propagates into bank arbitration.
  if (BANKS == 4) begin : g_elastic_panel_response
    logic valid_q;
    logic [PANEL_LANES*64-1:0] data_q;
    logic [2:0] status_q;
    wire push = panel_capture_valid_q && panel_capture_last_q && !valid_q;
    wire pop = valid_q && panel_rsp_ready_i;
    assign panel_capture_pop = panel_capture_valid_q && (!panel_capture_last_q || !valid_q);

    assign panel_rsp_valid_o = valid_q;
    assign panel_rsp_rdata_o = data_q;
    assign panel_rsp_status_o = status_q;
    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) valid_q <= 1'b0;
      else begin
        if (push) valid_q <= 1'b1;
        else if (pop) valid_q <= 1'b0;
      end
    end
    always_ff @(posedge clk_i) begin
      if (push) begin
        data_q <= panel_capture_data;
        status_q <= panel_capture_status_q;
      end
    end
  end else begin : g_held_chunk_panel_response
    assign panel_capture_pop = panel_capture_valid_q && (!panel_capture_last_q || panel_rsp_ready_i);

    assign panel_rsp_valid_o = panel_capture_valid_q && panel_capture_last_q;
    assign panel_rsp_rdata_o = panel_capture_data;
    assign panel_rsp_status_o = panel_capture_status_q;
  end
  assign panel_capture_read_stall = 1'b0;
  assign panel_request_execute = panel_stage_valid_q && panel_capture_ready;
  assign panel_stage_ready = !panel_stage_valid_q || (panel_request_execute && panel_last);
  assign panel_req_ready_o = panel_stage_ready;

  for (genvar bank = 0; bank < BANKS; bank++) begin : g_bank
    wire [CLIENTS-1:0] read_eligible, write_eligible;
    for (genvar client = 0; client < CLIENTS; client++) begin : g_eligible
      assign read_eligible[client]  = request_read_ok_q[client]  && request_bank_hit[client][bank] && !panel_capture_read_stall;
      assign write_eligible[client] = request_write_ok_q[client] && request_bank_hit[client][bank];
    end
    // 预约兼容选择与普通选择并行，阶段/mask 仅控制最终提交多路器。
    // 下游直接使用独热授权做与或选择，不经二进制编码再译码，减少 2 级 LUT 延迟。
    npu_l1_bank_arbiter #(.CLIENTS(CLIENTS),.ROW_W(ROW_W),
      .PANEL_CHUNKS(2*HALF_CHUNKS),.PANEL_BLOCKS_BOTH(BANKS==4)) u_arbiter(
      .clk_i(clk_i),.reset_n(reset_n),.read_eligible_i(read_eligible),.write_eligible_i(write_eligible),
      .rows_i(request_rows_bus),.same_row_i(request_same_row_bus),
      .panel_active_i(panel_request_execute && panel_bank_enable[bank]),
      .panel_write_i(panel_stage_write_q),.panel_chunk_i(panel_chunk_q),
      .panel_rows_i(panel_arb_rows[bank]),.native_active_i(native_grant[bank]),
      .native_same_row_i(native_client_same_row),
      .read_o(normal_bank_read[bank]),.write_o(normal_bank_write[bank]),
      .read_grant_o(normal_read_grant[bank]),.write_grant_o(normal_write_grant[bank]),
      .read_client_o(),.write_client_o());
    wire panel_read  = panel_request_execute && panel_bank_enable[bank] && !panel_stage_write_q;
    wire panel_write = panel_request_execute && panel_bank_enable[bank] && panel_stage_write_q;
    logic [ROW_W-1:0] normal_rrow_mux, normal_wrow_mux;
    logic [63:0]      normal_wdata_mux;
    logic [7:0]       normal_wstrb_mux;
    always_comb begin
      normal_rrow_mux  = '0;
      normal_wrow_mux  = '0;
      normal_wdata_mux = '0;
      normal_wstrb_mux = '0;
      for (integer c = 0; c < CLIENTS; c++) begin
        if (normal_read_grant[bank][c])  normal_rrow_mux  |= request_row[c];
        if (normal_write_grant[bank][c]) begin
          normal_wrow_mux  |= request_row[c];
          normal_wdata_mux |= request_wdata_q[c];
          normal_wstrb_mux |= request_wstrb_q[c];
        end
      end
    end
    assign bank_read_enable[bank]  = panel_read || native_grant[bank] || normal_bank_read[bank];
    assign bank_write_enable[bank] = panel_write || normal_bank_write[bank];
    assign bank_read_row[bank]  = panel_read ? panel_bank_row[bank]
        : native_grant[bank] ? native_rows[bank*ROW_W +: ROW_W]
        : normal_rrow_mux;
    assign bank_write_row[bank] = panel_write ? panel_bank_row[bank] : normal_wrow_mux;
    assign bank_wdata[bank]     = panel_write ? panel_bank_wdata[bank] : normal_wdata_mux;
    assign bank_wstrb[bank]     = panel_write ? 8'hff : normal_wstrb_mux;
    always_ff @(posedge clk_i or negedge reset_n) begin
      if(!reset_n) begin
        bank_read_enable_q[bank] <= 1'b0;
        bank_write_enable_q[bank] <= 1'b0;
      end else begin
        bank_read_enable_q[bank] <= bank_read_enable[bank];
        bank_write_enable_q[bank] <= bank_write_enable[bank];
      end
    end
    always_ff @(posedge clk_i) begin
      bank_command_q[bank].read_row <= bank_read_row[bank];
      bank_command_q[bank].write_row <= bank_write_row[bank];
      bank_command_q[bank].wdata <= bank_wdata[bank];
      bank_command_q[bank].wstrb <= bank_wstrb[bank];
    end
`ifndef SYNTHESIS
    // 伪双口RAM不依赖厂商同址读写模式：所有路径均须在仲裁处拆开同一行。
    always_ff @(posedge clk_i)if(reset_n && bank_read_enable_q[bank] && bank_write_enable_q[bank])
      assert(bank_command_q[bank].read_row!=bank_command_q[bank].write_row)
        else $fatal(1,"L1 same-row read/write collision bank=%0d",bank);
`endif
    npu_l1buf_bank #(.ROWS(ROWS)) u_bank (
      .clk_i(clk_i), .read_enable_i(bank_read_enable_q[bank]), .read_row_i(bank_command_q[bank].read_row),
      .rdata_o(bank_rdata[bank]), .write_enable_i(bank_write_enable_q[bank]),
      .write_row_i(bank_command_q[bank].write_row), .wdata_i(bank_command_q[bank].wdata), .wstrb_i(bank_command_q[bank].wstrb)
    );
  end

  always_comb begin
    if (BANKS < 16)
      panel_capture_data = panel_capture_read_q &&
          (panel_capture_chunk_q != (panel_capture_b_only_q ? CHUNK_W'(HALF_CHUNKS) : CHUNK_W'(0)))
          ? {{(PANEL_LANES*64-GATHER_BITS){1'b0}}, panel_gather_q} : '0;
    else
      panel_capture_data = panel_capture_phase_q && !panel_capture_b_only_q
          ? {{(PANEL_LANES-16)*64{1'b0}}, 1024'(panel_gather_q)} : '0;
    for (int lane = 0; lane < PANEL_LANES; lane++)
      if (panel_capture_read_q && panel_capture_lanes_q[lane])
        panel_capture_data[lane*64 +: 64] = panel_rotated_read_data[lane % (BANKS < 16 ? BANKS : 16)];
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      panel_stage_valid_q <= 1'b0;
      panel_stage_write_q <= 1'b0;
      panel_stage_b_only_q <= 1'b0;
      panel_stage_dtype_q <= NPU_DTYPE_INT8;
      panel_main_start_bank_q <= '0;
      panel_b_start_bank_q <= '0;
      panel_stage_status_q <= NPU_L1_OK;
      panel_stage_wdata_q <= '0;
      panel_chunk_q <= '0;
      panel_gather_q <= '0;
    end else begin
      if (panel_stage_ready) begin
        panel_stage_valid_q <= panel_req_valid_i;
        panel_chunk_q <= BANKS < 16 && panel_req_b_only_i ? CHUNK_W'(HALF_CHUNKS) : CHUNK_W'(0);
        if (panel_req_valid_i) begin
          panel_stage_write_q <= panel_req_write_i;
          panel_stage_b_only_q <= panel_req_b_only_i;
          panel_stage_dtype_q <= panel_req_dtype_i;
          panel_main_start_bank_q <= panel_input_main_start[3 +: BANK_W];
          panel_b_start_bank_q <= panel_input_b_start[3 +: BANK_W];
          panel_stage_status_q <= panel_input_status;
          panel_stage_wdata_q <= panel_req_wdata_i;
        end
      end else if (panel_request_execute) panel_chunk_q <= panel_chunk_q + CHUNK_W'(1);

      if (panel_capture_pop) begin
        if (BANKS < 16 && !panel_capture_last_q)
          panel_gather_q <= GATHER_BITS'(panel_capture_data);
        else if (BANKS >= 16 && !panel_capture_phase_q)
          panel_gather_q <= 1024'(panel_capture_data);
      end
    end
  end

  // 空闲只允许保守地延后宣告。输入有效信号既阻止当前宣告，也进入下一拍
  // 快照，避免同拍新请求入队后将旧 empty 状态误报为空闲。
  logic queues_idle, idle_snapshot_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) idle_snapshot_q <= 1'b0;
    else idle_snapshot_q <= queues_idle && !(|req_valid_i) && !panel_req_valid_i && !(NATIVE_READ_ENABLE && native_req_valid_i);
  end
  assign l1_idle_o = idle_snapshot_q && !(|req_valid_i) && !panel_req_valid_i && !(NATIVE_READ_ENABLE && native_req_valid_i);
  always_comb begin
    queues_idle = !(|request_valid_q) && !(|completion_valid_q) && !(|completion_issue_valid_q) && !(|completion_banked_valid_q) && !(|response_stage_valid_q)
        && !panel_stage_valid_q && panel_reserved_q == 0 && !panel_rsp_valid_o && native_idle;
    for (int client = 0; client < CLIENTS; client++)
      if (rsp_count_q[client] != 0) queues_idle = 1'b0;
  end

  initial begin
    if (CLIENTS < 1 || L1_BYTES < 128 || L1_BYTES > (2 * 1024 * 1024)
        || L1_BYTES % (BANKS * 8) != 0 || (BANKS != 4 && BANKS != 8 && BANKS != 16 && BANKS != 32 && BANKS != 64) || PANEL_LANES != 32)
      $error("L1BUF requires 4, 8, 16, 32 or 64 1R1W banks, 32 panel lanes and an integral bank depth");
  end
endmodule

`default_nettype wire
