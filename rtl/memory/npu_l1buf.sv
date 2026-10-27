`default_nettype none
`ifndef NPU_L1_EXTERNAL_BANK
module npu_l1buf_bank #(
  parameter int unsigned ROWS = 8192,
  localparam int unsigned ROW_W = (ROWS <= 1) ? 1 : $clog2(ROWS)
) (
  input wire logic clk_i,
  input wire logic read_enable_i,
  input wire logic [ROW_W-1:0] read_row_i,
  output logic [63:0] rdata_o,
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
  logic read_enable_q;
  always_ff @(posedge clk_i) begin
    read_enable_q <= read_enable_i;
    if (read_enable_q) rdata_o <= read_data_q;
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
  input wire logic native_req_valid_i, output logic native_req_ready_o,
  input wire logic [20:0] native_req_addr_i,
  input wire logic [NATIVE_READ_DATA_W/64-1:0] native_req_mask_i,
  output logic native_rsp_valid_o, input wire logic native_rsp_ready_i,
  output logic [NATIVE_READ_DATA_W-1:0] native_rsp_data_o,
  output logic [2:0] native_rsp_status_o,

  input  wire logic [CLIENTS-1:0]      req_valid_i,
  output logic [CLIENTS-1:0]      req_ready_o,
  input  wire logic [CLIENTS-1:0]      req_write_i,
  input  wire logic [CLIENTS*21-1:0]   req_addr_i,
  input  wire logic [CLIENTS*64-1:0]   req_wdata_i,
  input  wire logic [CLIENTS*8-1:0]    req_wstrb_i,

  output logic [CLIENTS-1:0]      rsp_valid_o,
  input  wire logic [CLIENTS-1:0]      rsp_ready_i,
  output logic [CLIENTS*64-1:0]   rsp_rdata_o,
  output logic [CLIENTS*3-1:0]    rsp_status_o,

  input  wire logic                     panel_req_valid_i,
  output logic                     panel_req_ready_o,
  input  wire logic                     panel_req_write_i,
  input  wire logic                     panel_req_b_only_i,
  input  wire logic                     panel_req_compact_a_i,
  input  wire logic [1:0]               panel_req_dtype_i,
  input  wire logic [20:0]              panel_req_a_base_i,
  input  wire logic [20:0]              panel_req_b_base_i,
  input  wire logic [20:0]              panel_req_c_base_i,
  input  wire logic [14:0]              panel_req_group_i,
  input  wire logic [2:0]               panel_req_pair_i,
  input  wire logic [16*64-1:0]         panel_req_wdata_i,
  output logic                     panel_rsp_valid_o,
  input  wire logic                     panel_rsp_ready_i,
  output logic [PANEL_LANES*64-1:0] panel_rsp_rdata_o,
  output logic [2:0]               panel_rsp_status_o,

  output logic                    l1_idle_o,
  output logic [CLIENTS-1:0]      write_pending_o,
  output logic                    panel_write_pending_o
);
  import npu_rtl_pkg::*;

  // 请求入队时一次预留端到端响应额度，仲裁无需等待完成计数反馈。
  // 两项请求队列与八项响应额度覆盖命令、BRAM、返回选择和响应背压；
  // 额度仅由入口握手与响应消费更新，bank 仲裁不再位于额度计数的路径上。
  logic [CLIENTS-1:0] request_valid_q, request_execute;
  logic [CLIENTS-1:0] request_push, request_head_q, request_tail_q;
  logic [1:0] request_count_q [CLIENTS];
  logic [3:0] reserved_count_q [CLIENTS];
  logic request_write_mem [CLIENTS][2];
  logic [20:0] request_addr_mem [CLIENTS][2];
  logic [63:0] request_wdata_mem [CLIENTS][2];
  logic [7:0] request_wstrb_mem [CLIENTS][2];
  logic [2:0] request_status_mem [CLIENTS][2];
  logic [BANKS-1:0] request_bank_mem [CLIENTS][2];
  logic [BANKS-1:0] request_bank_hit [CLIENTS];
  logic [2:0] input_status [CLIENTS];
  logic [CLIENTS-1:0] request_write_q;
  logic [20:0] request_addr_q [CLIENTS];
  logic [63:0] request_wdata_q [CLIENTS];
  logic [7:0] request_wstrb_q [CLIENTS];
  logic [BANK_W-1:0] request_bank [CLIENTS];
  logic [ROW_W-1:0] request_row [CLIENTS];
  logic [2:0] request_status [CLIENTS];
  logic [CLIENTS-1:0] request_credit;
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

  logic [CLIENTS-1:0] rr_read_mask_q [BANKS], rr_write_mask_q [BANKS];
  logic [BANKS-1:0] conflict_write_q, normal_alias_conflict;
  logic [BANKS-1:0] normal_bank_read, normal_bank_write;
  logic [CLIENT_W-1:0] normal_read_client [BANKS], normal_write_client [BANKS];
  logic [CLIENTS-1:0] normal_read_grant [BANKS], normal_write_grant [BANKS];
  logic [CLIENTS-1:0] request_same_row [CLIENTS];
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
  logic [BANKS-1:0] native_mask,native_grant;
  logic [BANKS*ROW_W-1:0] native_rows;
  logic [2:0] native_quantum_q;
  // 宽读直接驱动各bank行地址，不进入普通客户端的任意地址交叉连接。
  if(NATIVE_READ_ENABLE)begin:g_native_read
    npu_l1_bank_read_port #(.DATA_W(NATIVE_READ_DATA_W),.BANKS(BANKS),.L1_BYTES(L1_BYTES)) u_port(
      .clk_i,.reset_n,.req_valid_i(native_req_valid_i),.req_ready_o(native_req_ready_o),
      .req_addr_i(native_req_addr_i),.req_mask_i(native_req_mask_i),
      .rsp_valid_o(native_rsp_valid_o),.rsp_ready_i(native_rsp_ready_i),
      .rsp_data_o(native_rsp_data_o),.rsp_status_o(native_rsp_status_o),
      .issue_valid_o(native_valid),.issue_ready_i(native_ready),
      .bank_mask_o(native_mask),.bank_start_o(native_start),.bank_rows_o(native_rows),.bank_data_i(bank_return_payload),.idle_o(native_idle));
  end else begin:g_no_native_read
    assign native_req_ready_o=0;assign native_rsp_valid_o=0;
    assign native_rsp_data_o=0;assign native_rsp_status_o=0;
    assign native_valid=0;assign native_mask=0;assign native_start=0;assign native_rows=0;assign native_idle=1;
  end
  // 每连续七次宽读后，给发生同bank冲突的普通请求一次机会；无竞争不留空拍。
  // 面板已预约的读口或同一行写口优先，宽读整体等待以保持一拍一组的原子性。
  always_comb begin
    native_compete=0;native_panel_conflict=0;
    for(integer bank=0;bank<BANKS;bank++)begin
      if(native_mask[bank])begin
        if(panel_request_execute && panel_bank_enable[bank] &&
           (!panel_stage_write_q || BANKS==4 || panel_bank_row[bank]==native_rows[bank*ROW_W+:ROW_W]))
          native_panel_conflict=1;
      end
    end
    for(integer client=0;client<CLIENTS;client++)
      if(request_valid_q[client] && request_status[client]==NPU_L1_OK && native_client_overlap[client] &&
         (!request_write_q[client] || native_client_same_row[client]))native_compete=1;
  end
  // 连续宽拍至多跨一次行边界。同一客户端的别名比较只做一次，不在每个bank重复。
  wire [ROW_W-1:0] native_base_row=native_rows[(BANKS-1)*ROW_W+:ROW_W];
  wire [ROW_W-1:0] native_next_row=native_base_row+1'b1;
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
    assign write_pending_o[client] = (request_count_q[client] != 0 && request_write_q[client])
        || (request_count_q[client] == 2 && request_write_mem[client][!request_head_q[client]])
        || (completion_valid_q[client] && !completion_read_q[client])
        || (completion_issue_valid_q[client] && !completion_issue_tag_q[client].read)
        || (completion_banked_valid_q[client] && !completion_banked_tag_q[client].read)
        || (response_stage_valid_q[client] && !response_stage_tag_q[client].read);
    assign request_valid_q[client] = request_count_q[client] != 0;
    assign request_write_q[client] = request_write_mem[client][request_head_q[client]];
    assign request_addr_q[client] = request_addr_mem[client][request_head_q[client]];
    assign request_wdata_q[client] = request_wdata_mem[client][request_head_q[client]];
    assign request_wstrb_q[client] = request_wstrb_mem[client][request_head_q[client]];
    assign request_bank[client] = BANK_W'(request_addr_q[client][20:3] % BANKS);
    assign request_row[client] = ROW_W'(request_addr_q[client][20:3] / BANKS);
    assign request_status[client] = request_status_mem[client][request_head_q[client]];
    assign request_bank_hit[client] = request_bank_mem[client][request_head_q[client]];
    assign input_status[client] = req_addr_i[client*21 +: 3] != 0
        ? NPU_L1_PROTOCOL_ERROR
        : req_addr_i[client*21 +: 21] > 21'(L1_BYTES - 8)
          ? NPU_L1_ADDR_FAULT : NPU_L1_OK;
    assign rsp_read_slot[client] = 3'(rsp_count_q[client] - 1'b1);
    assign rsp_valid_o[client] = rsp_count_q[client] != 0;
    assign rsp_pop[client] = rsp_valid_o[client] && rsp_ready_i[client];
    // 入口最多接收八项未消费请求；已入队请求自带响应额度，允许立即仲裁。
    assign request_credit[client] = 1'b1;
    assign req_ready_o[client] = request_count_q[client] != 2'd2 &&
        (!reserved_count_q[client][3] || rsp_pop[client]);
    assign request_push[client] = req_valid_i[client] && req_ready_o[client];
    for (genvar other = 0; other < CLIENTS; other++) begin : g_row_compare
      assign request_same_row[client][other] = request_row[client] == request_row[other];
    end
    // Grants for a client can only originate at its own bank. Express the
    // merge as a reduction, not successive writes to a variable bit index.
    logic [BANKS-1:0] bank_grants;
    for (genvar bank = 0; bank < BANKS; bank++) begin : g_grant
      assign bank_grants[bank] = normal_read_grant[bank][client]
          || normal_write_grant[bank][client];
    end
    assign request_execute[client] = (|bank_grants)
        || (request_valid_q[client] && request_credit[client]
            && request_status[client] != NPU_L1_OK);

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

    // Queue validity protects payload after reset. Fixed slot write enables
    // avoid a dynamic write selector and do not alter admission or latency.
    for (genvar slot=0;slot<2;slot++) begin : g_payload
      always_ff @(posedge clk_i) begin
        if (reset_n && request_push[client] && request_tail_q[client] == 1'(slot)) begin
          request_addr_mem[client][slot] <= req_addr_i[client*21 +: 21];
          request_wdata_mem[client][slot] <= req_wdata_i[client*64 +: 64];
          request_wstrb_mem[client][slot] <= req_wstrb_i[client*8 +: 8];
        end
      end
    end

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        request_count_q[client] <= '0;
        request_head_q[client] <= 1'b0;
        request_tail_q[client] <= 1'b0;
        reserved_count_q[client] <= '0;
        for (int slot = 0; slot < 2; slot++) begin
          request_status_mem[client][slot] <= NPU_L1_OK;
          request_bank_mem[client][slot] <= '0;
          request_write_mem[client][slot] <= 1'b0;
        end
        completion_valid_q[client] <= 1'b0;
        response_stage_valid_q[client] <= 1'b0;
        completion_issue_valid_q[client] <= 1'b0;
        completion_banked_valid_q[client] <= 1'b0;
        completion_read_q[client] <= 1'b0;
        completion_bank_q[client] <= '0;
        completion_status_q[client] <= NPU_L1_OK;
        rsp_count_q[client] <= '0;
      end else begin
        if (request_push[client]) begin
          request_status_mem[client][request_tail_q[client]] <= input_status[client];
          for (int bank=0;bank<BANKS;bank++)
            request_bank_mem[client][request_tail_q[client]][bank] <=
                BANK_W'(req_addr_i[client*21+3 +: 18] % BANKS) == BANK_W'(bank);
          request_write_mem[client][request_tail_q[client]] <= req_write_i[client];
          request_tail_q[client] <= !request_tail_q[client];
        end
        // Make the exact next state explicit so the deep execute cone is not
        // replicated onto the clock-enable pins of head and completion payload.
        request_head_q[client] <= request_head_q[client] ^ request_execute[client];
        // 不让迟到的 grant 同时驱动计数器 CE 和进位链。
        request_count_q[client][0] <= request_count_q[client][0] ^
            request_push[client] ^ request_execute[client];
        request_count_q[client][1] <= request_count_q[client][1] ^
            (request_push[client] && !request_execute[client] && request_count_q[client][0]) ^
            (!request_push[client] && request_execute[client] && !request_count_q[client][0]);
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
          !request_write_q[client] && request_status[client] == NPU_L1_OK,
          request_bank[client],request_status[client]};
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
    panel_input_a_start = {3'b0, panel_req_a_base_i} +
        (panel_req_compact_a_i ? 23'd0 : (23'(panel_req_group_i) << 7));
    panel_input_b_start = {3'b0, panel_req_b_base_i} +
        (23'(panel_req_group_i) <<
          (panel_input_int4 ? 7 : (panel_input_narrow ? 6 : 5)));
    panel_input_c_start = {3'b0, panel_req_c_base_i} + (23'(panel_req_pair_i) << 7);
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

  always_comb begin
    normal_bank_read = '0;
    normal_bank_write = '0;
      normal_alias_conflict = '0;
    for (int bank = 0; bank < BANKS; bank++) begin
      normal_read_client[bank] = '0;
      normal_write_client[bank] = '0;
      normal_read_grant[bank] = '0;
      normal_write_grant[bank] = '0;
      begin
        logic [CLIENTS-1:0] read_eligible, write_eligible, read_tail, write_tail;
        logic [CLIENTS-1:0] read_candidates, write_candidates;
        for (int client = 0; client < CLIENTS; client++) begin
          read_eligible[client] = request_valid_q[client] && !request_write_q[client]
              && request_credit[client] && request_status[client] == NPU_L1_OK
              && request_bank_hit[client][bank]
              && !panel_capture_read_stall
              && !(panel_request_execute && panel_bank_enable[bank] &&
                   (BANKS == 4 || !panel_stage_write_q || panel_bank_row[bank] == request_row[client]));
          write_eligible[client] = request_valid_q[client] && request_write_q[client]
              && request_credit[client] && request_status[client] == NPU_L1_OK
              && request_bank_hit[client][bank]
              && !(panel_request_execute && panel_bank_enable[bank] &&
                   (BANKS == 4 || panel_stage_write_q || panel_bank_row[bank] == request_row[client]));
          read_tail[client] = read_eligible[client] && rr_read_mask_q[bank][client];
          write_tail[client] = write_eligible[client] && rr_write_mask_q[bank][client];
        end
        read_candidates = |read_tail ? read_tail : read_eligible;
        write_candidates = |write_tail ? write_tail : write_eligible;
        normal_bank_read[bank] = |read_candidates;
        normal_bank_write[bank] = |write_candidates;
        // 最低有效候选成为 one-hot grant；编码为并行按位 OR，避免优先多路器链。
        for (int client = 0; client < CLIENTS; client++) begin
          // 固定掩码前缀归约代替补码加法，避免综合为逐位进位链。
          normal_read_grant[bank][client] = read_candidates[client] &&
              !(|(read_candidates & ((CLIENTS'(1) << client)-1'b1)));
          normal_write_grant[bank][client] = write_candidates[client] &&
              !(|(write_candidates & ((CLIENTS'(1) << client)-1'b1)));
        end
        for (int client = 0; client < CLIENTS; client++) begin
          normal_read_client[bank] |= CLIENT_W'(client) & {CLIENT_W{normal_read_grant[bank][client]}};
          normal_write_client[bank] |= CLIENT_W'(client) & {CLIENT_W{normal_write_grant[bank][client]}};
        end
      end
      // Different rows may use R and W together. Alternate conflicting
      // read/write grants so a continuously active writer cannot starve a reader.
      begin : alias_reduce
        logic [CLIENTS-1:0] reader_conflicts;
        for (int reader = 0; reader < CLIENTS; reader++)
          reader_conflicts[reader] = normal_read_grant[bank][reader] &&
              (|(normal_write_grant[bank] & request_same_row[reader]));
        normal_alias_conflict[bank] = |reader_conflicts;
      end
      // 普通口先独立选胜者；原生宽读的mask/row不进入轮转编码与同址判定链。
      if (normal_alias_conflict[bank] && !native_grant[bank]) begin
        if (conflict_write_q[bank]) begin
          normal_bank_read[bank] = 1'b0;
          normal_read_grant[bank] = '0;
        end else begin
          normal_bank_write[bank] = 1'b0;
          normal_write_grant[bank] = '0;
        end
      end
      // 宽口在最终提交边界覆盖读胜者；不同行的普通写仍可与它并行。
      // 同址写本拍不提交，保留原请求等待下一次公平让拍，不重新选择另一写者。
      if(native_grant[bank])begin
        normal_bank_read[bank]=0;normal_read_grant[bank]='0;
        if(|(normal_write_grant[bank] & native_client_same_row))begin
          normal_bank_write[bank]=0;normal_write_grant[bank]='0;
        end
      end
    end
  end

  for (genvar bank = 0; bank < BANKS; bank++) begin : g_bank
    wire panel_read = panel_request_execute && panel_bank_enable[bank] && !panel_stage_write_q;
    wire panel_write = panel_request_execute && panel_bank_enable[bank] && panel_stage_write_q;
    assign bank_read_enable[bank] = panel_read || native_grant[bank] || normal_bank_read[bank];
    assign bank_write_enable[bank] = panel_write || normal_bank_write[bank];
    assign bank_read_row[bank] = panel_read ? panel_bank_row[bank]
        : native_grant[bank] ? native_rows[bank*ROW_W+:ROW_W]
        : request_row[normal_read_client[bank]];
    assign bank_write_row[bank] = panel_write ? panel_bank_row[bank]
        : request_row[normal_write_client[bank]];
    assign bank_wdata[bank] = panel_write ? panel_bank_wdata[bank]
        : request_wdata_q[normal_write_client[bank]];
    assign bank_wstrb[bank] = panel_write ? 8'hff : request_wstrb_q[normal_write_client[bank]];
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
    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        rr_read_mask_q[bank] <= '1;
        rr_write_mask_q[bank] <= '1;
        conflict_write_q[bank] <= 1'b0;
      end else begin
        for (int client=0; client<CLIENTS; client++) begin
          // one-hot grant 直接生成下一轮允许的编号区间，不再编码后比较。
          if (normal_bank_read[bank])
            rr_read_mask_q[bank][client] <= normal_read_grant[bank][CLIENTS-1] ||
                (|(normal_read_grant[bank] & ((CLIENTS'(1)<<client)-1'b1)));
          if (normal_bank_write[bank])
            rr_write_mask_q[bank][client] <= normal_write_grant[bank][CLIENTS-1] ||
                (|(normal_write_grant[bank] & ((CLIENTS'(1)<<client)-1'b1)));
        end
        if (normal_alias_conflict[bank] && !native_grant[bank]) conflict_write_q[bank] <= !conflict_write_q[bank];
      end
    end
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
