// 仅用于Matrix/Vector物理核验，真实同域FF提供父上下文；不进入生产SoC源表。
module npu_matrix_vector_timing_context #(

  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter int unsigned FAST_L1_DATA_W=256,
  parameter bit USE_MMCM=0,
  parameter int unsigned RESPONSE_TAG_DEPTH = 2,
  parameter int unsigned L1_PORTS = 2,
  parameter int unsigned BYPASS_ENTRIES = 8,
  parameter int unsigned PE_ISSUE_INTERVAL = 1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  parameter bit SCALAR_ENABLE = 1'b0,
  parameter bit VECTOR_ENABLE = 1'b1,
  parameter bit MATRIX_W4A8_ONLY = 1'b0,
  parameter bit MATRIX_MQR1_REQUANT_ENABLE = 1'b1,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned TAG_COUNT_W =
    (RESPONSE_TAG_DEPTH <= 1) ? 1 :
    $clog2(L1_PORTS * RESPONSE_TAG_DEPTH + 1),
  localparam int unsigned BYPASS_COUNT_W =
    (BYPASS_ENTRIES <= 1) ? 1 : $clog2(BYPASS_ENTRIES + 1)
) (input logic clk_i,reset_n,output logic [63:0] activity_o);
  wire core_clk,clock_locked;
  if(USE_MMCM)begin:g_mmcm
    npu_ooc_clock_context u_clock(.clk_i,.reset_n,.clk_o(core_clk),.locked_o(clock_locked));
  end else begin:g_direct_clock
    assign core_clk=clk_i;assign clock_locked=1'b1;
  end
  typedef struct packed {
    logic fast_l1_req_ready_i,fast_l1_rsp_valid_i;
    logic [FAST_L1_DATA_W-1:0] fast_l1_rsp_data_i;logic [2:0] fast_l1_rsp_status_i;
    logic matrix_task_valid_i;
    logic [7:0] matrix_opcode_i;
    logic [11:0] matrix_command_id_i;
    logic [2047:0] matrix_desc_i;
    logic matrix_done_ready_i;
    logic vector_task_valid_i;
    logic [7:0] vector_opcode_i;
    logic [11:0] vector_command_id_i;
    logic [2047:0] vector_desc_i;
    logic vector_done_ready_i;
    logic [L1_PORTS*1-1:0] l1_req_ready_i;
    logic [L1_PORTS*1-1:0] l1_rsp_valid_i;
    logic [L1_PORTS*64-1:0] l1_rsp_rdata_i;
    logic [L1_PORTS*3-1:0] l1_rsp_status_i;
    logic panel_req_ready_i;
    logic panel_rsp_valid_i;
    logic [32*64-1:0] panel_rsp_rdata_i;
    logic [2:0] panel_rsp_status_i;
    logic protocol_error_clear_i;
    logic bypass_clear_i;
    logic external_write_valid_i;
    logic [20:0] external_write_addr_i;
    logic [7:0] external_write_byte_mask_i;
    logic external_write_hazard_valid_i;
    logic [20:0] external_write_hazard_addr_i;
    logic external_write_hazard_all_i;
  } stimulus_t;
  typedef struct packed {
    logic fast_l1_req_valid_o,fast_l1_rsp_ready_o;logic [20:0] fast_l1_req_addr_o;
    logic [FAST_L1_DATA_W/64-1:0] fast_l1_req_mask_o;
    logic matrix_task_ready_o;
    logic matrix_done_valid_o;
    logic [11:0] matrix_done_command_id_o;
    logic [7:0] matrix_done_status_o;
    logic [47:0] matrix_done_fault_addr_o;
    logic [63:0] matrix_done_progress_o;
    logic vector_task_ready_o;
    logic vector_done_valid_o;
    logic [7:0] vector_done_status_o;
    logic [47:0] vector_done_fault_addr_o;
    logic [63:0] vector_done_progress_o;
    logic [L1_PORTS*1-1:0] l1_req_valid_o;
    logic [L1_PORTS*1-1:0] l1_req_write_o;
    logic [L1_PORTS*21-1:0] l1_req_addr_o;
    logic [L1_PORTS*64-1:0] l1_req_wdata_o;
    logic [L1_PORTS*8-1:0] l1_req_wstrb_o;
    logic [L1_PORTS*1-1:0] l1_rsp_ready_o;
    logic panel_req_valid_o;
    logic panel_req_write_o;
    logic panel_req_b_only_o;
    logic panel_req_compact_a_o;
    logic [1:0] panel_req_dtype_o;
    logic [20:0] panel_req_a_base_o;
    logic [20:0] panel_req_b_base_o;
    logic [20:0] panel_req_c_base_o;
    logic [14:0] panel_req_group_o;
    logic [2:0] panel_req_pair_o;
    logic [16*64-1:0] panel_req_wdata_o;
    logic panel_rsp_ready_o;
    logic [31:0] bypass_hit_count_o;
    logic [31:0] vector_l1_count_o;
    logic [TAG_COUNT_W-1:0] l1_outstanding_o;
    logic [BYPASS_COUNT_W-1:0] bypass_occupancy_o;
    logic protocol_error_o;
    logic [31:0] matrix_pe_grant_count_o;
    logic [63:0] matrix_compute_window_cycles_o;
    logic [63:0] matrix_active_step_cycles_o;
    logic [63:0] matrix_active_pe_slots_o;
    logic [63:0] matrix_available_pe_slots_o;
    npu_rtl_pkg::npu_numeric_event_t numeric_event_o;
    logic [31:0] vector_pe_grant_count_o;
    logic [31:0] matrix_pe_wait_cycle_count_o;
    logic [31:0] vector_pe_wait_cycle_count_o;
    logic [31:0] pe_conflict_cycle_count_o;
    logic [31:0] pe_idle_cycle_count_o;
  } response_t;
  localparam integer INPUT_BITS=$bits(stimulus_t),OUTPUT_BITS=$bits(response_t);
  (* dont_touch="true" *) logic [INPUT_BITS-1:0] input_q;
  logic [63:0] seed_q,digest,activity_q;
  // IO观察寄存与内部反馈分离，输出多一拍只改变核验签名，不改变生产协议。
  (* IOB="TRUE" *) logic [63:0] output_q;
  assign activity_o=output_q;
  always_ff @(posedge core_clk)output_q<=activity_q;
  (* ASYNC_REG="TRUE" *) logic [1:0] reset_release_q=0;
  stimulus_t stimulus;
  response_t response;
  wire [OUTPUT_BITS-1:0] result_bits=response;
  assign stimulus=stimulus_t'(input_q);
  always_ff @(posedge core_clk)reset_release_q<=(!reset_n || !clock_locked) ? 2'b00 : {reset_release_q[0],1'b1};
  always_ff @(posedge core_clk)begin
    if(!reset_release_q[1])begin input_q<='0;seed_q<=64'h13579bdf2468ace1;activity_q<=0;end
    else begin
      seed_q<={seed_q[62:0],seed_q[63]^seed_q[62]^seed_q[60]^seed_q[59]};
      for(integer b=0;b<INPUT_BITS;b++)input_q[b]<=input_q[(b+1)%INPUT_BITS]^seed_q[b%64];
      activity_q<={activity_q[62:0],activity_q[63]}^digest;
    end
  end
  always_comb begin
    digest=0;
    for(integer b=0;b<OUTPUT_BITS;b++)digest[b%64]^=result_bits[b];
  end
  (* dont_touch="true" *) npu_matrix_vector_engine #(
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),.FAST_L1_DATA_W(FAST_L1_DATA_W),
    .RESPONSE_TAG_DEPTH(RESPONSE_TAG_DEPTH),
    .L1_PORTS(L1_PORTS),
    .BYPASS_ENTRIES(BYPASS_ENTRIES),
    .PE_ISSUE_INTERVAL(PE_ISSUE_INTERVAL),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS),
    .SCALAR_ENABLE(SCALAR_ENABLE),
    .VECTOR_ENABLE(VECTOR_ENABLE),
    .MATRIX_W4A8_ONLY(MATRIX_W4A8_ONLY),
    .MATRIX_MQR1_REQUANT_ENABLE(MATRIX_MQR1_REQUANT_ENABLE)
  ) u_matrix_vector (
    .fast_l1_req_valid_o(response.fast_l1_req_valid_o),.fast_l1_req_ready_i(stimulus.fast_l1_req_ready_i),
    .fast_l1_req_addr_o(response.fast_l1_req_addr_o),.fast_l1_req_mask_o(response.fast_l1_req_mask_o),.fast_l1_rsp_valid_i(stimulus.fast_l1_rsp_valid_i),
    .fast_l1_rsp_ready_o(response.fast_l1_rsp_ready_o),.fast_l1_rsp_data_i(stimulus.fast_l1_rsp_data_i),
    .fast_l1_rsp_status_i(stimulus.fast_l1_rsp_status_i),
    .clk_i(core_clk),
    .reset_n(reset_release_q[1]),
    .matrix_task_valid_i(stimulus.matrix_task_valid_i),
    .matrix_task_ready_o(response.matrix_task_ready_o),
    .matrix_opcode_i(stimulus.matrix_opcode_i),
    .matrix_command_id_i(stimulus.matrix_command_id_i),
    .matrix_desc_i(stimulus.matrix_desc_i),
    .matrix_done_valid_o(response.matrix_done_valid_o),
    .matrix_done_ready_i(stimulus.matrix_done_ready_i),
    .matrix_done_command_id_o(response.matrix_done_command_id_o),
    .matrix_done_status_o(response.matrix_done_status_o),
    .matrix_done_fault_addr_o(response.matrix_done_fault_addr_o),
    .matrix_done_progress_o(response.matrix_done_progress_o),
    .vector_task_valid_i(stimulus.vector_task_valid_i),
    .vector_task_ready_o(response.vector_task_ready_o),
    .vector_opcode_i(stimulus.vector_opcode_i),
    .vector_command_id_i(stimulus.vector_command_id_i),
    .vector_desc_i(stimulus.vector_desc_i),
    .vector_done_valid_o(response.vector_done_valid_o),
    .vector_done_ready_i(stimulus.vector_done_ready_i),
    .vector_done_status_o(response.vector_done_status_o),
    .vector_done_fault_addr_o(response.vector_done_fault_addr_o),
    .vector_done_progress_o(response.vector_done_progress_o),
    .l1_req_valid_o(response.l1_req_valid_o),
    .l1_req_ready_i(stimulus.l1_req_ready_i),
    .l1_req_write_o(response.l1_req_write_o),
    .l1_req_addr_o(response.l1_req_addr_o),
    .l1_req_wdata_o(response.l1_req_wdata_o),
    .l1_req_wstrb_o(response.l1_req_wstrb_o),
    .l1_rsp_valid_i(stimulus.l1_rsp_valid_i),
    .l1_rsp_ready_o(response.l1_rsp_ready_o),
    .l1_rsp_rdata_i(stimulus.l1_rsp_rdata_i),
    .l1_rsp_status_i(stimulus.l1_rsp_status_i),
    .panel_req_valid_o(response.panel_req_valid_o),
    .panel_req_ready_i(stimulus.panel_req_ready_i),
    .panel_req_write_o(response.panel_req_write_o),
    .panel_req_b_only_o(response.panel_req_b_only_o),
    .panel_req_compact_a_o(response.panel_req_compact_a_o),
    .panel_req_dtype_o(response.panel_req_dtype_o),
    .panel_req_a_base_o(response.panel_req_a_base_o),
    .panel_req_b_base_o(response.panel_req_b_base_o),
    .panel_req_c_base_o(response.panel_req_c_base_o),
    .panel_req_group_o(response.panel_req_group_o),
    .panel_req_pair_o(response.panel_req_pair_o),
    .panel_req_wdata_o(response.panel_req_wdata_o),
    .panel_rsp_valid_i(stimulus.panel_rsp_valid_i),
    .panel_rsp_ready_o(response.panel_rsp_ready_o),
    .panel_rsp_rdata_i(stimulus.panel_rsp_rdata_i),
    .panel_rsp_status_i(stimulus.panel_rsp_status_i),
    .protocol_error_clear_i(stimulus.protocol_error_clear_i),
    .bypass_clear_i(stimulus.bypass_clear_i),
    .external_write_valid_i(stimulus.external_write_valid_i),
    .external_write_addr_i(stimulus.external_write_addr_i),
    .external_write_byte_mask_i(stimulus.external_write_byte_mask_i),
    .external_write_hazard_valid_i(stimulus.external_write_hazard_valid_i),
    .external_write_hazard_addr_i(stimulus.external_write_hazard_addr_i),
    .external_write_hazard_all_i(stimulus.external_write_hazard_all_i),
    .bypass_hit_count_o(response.bypass_hit_count_o),
    .vector_l1_count_o(response.vector_l1_count_o),
    .l1_outstanding_o(response.l1_outstanding_o),
    .bypass_occupancy_o(response.bypass_occupancy_o),
    .protocol_error_o(response.protocol_error_o),
    .matrix_pe_grant_count_o(response.matrix_pe_grant_count_o),
    .matrix_compute_window_cycles_o(response.matrix_compute_window_cycles_o),
    .matrix_active_step_cycles_o(response.matrix_active_step_cycles_o),
    .matrix_active_pe_slots_o(response.matrix_active_pe_slots_o),
    .matrix_available_pe_slots_o(response.matrix_available_pe_slots_o),
    .numeric_event_o(response.numeric_event_o),
    .vector_pe_grant_count_o(response.vector_pe_grant_count_o),
    .matrix_pe_wait_cycle_count_o(response.matrix_pe_wait_cycle_count_o),
    .vector_pe_wait_cycle_count_o(response.vector_pe_wait_cycle_count_o),
    .pe_conflict_cycle_count_o(response.pe_conflict_cycle_count_o),
    .pe_idle_cycle_count_o(response.pe_idle_cycle_count_o)
  );
endmodule
