// 可配置的统一Matrix/Vector阵列；128 PE配置增加K/M平面，传统路径仍复用plane0。
module npu_reconfigurable_matrix_vector_array #(
  parameter bit W4A8_ONLY = 1'b0,
  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter int unsigned OPERAND_FIFO_DEPTH = PHYSICAL_PE_COUNT >= 16 ? 8 : 2
) (
  input  logic              clk_i,
  input  logic              reset_n,

  input  logic              config_valid_i,
  input  logic [1:0]        topology_i,
  input  logic [1:0]        dtype_i,
  input  logic              w4a8_i,
  input  logic              w6a8_i,

  input  logic              operand_clear_i,
  input  logic              a_valid_i,
  output logic              a_ready_o,
  output logic              a_empty_after_o,
  input  logic              b_valid_i,
  output logic              b_ready_o,
  output logic              b_empty_after_o,
  input  npu_engine_pkg::npu_matrix_root_operands_t a_root_operands_i,
  input  npu_engine_pkg::npu_matrix_root_operands_t b_root_operands_i,

  input  logic              accum_clear_i,
  input  logic              accum_load_valid_i,
  output logic              accum_load_ready_o,
  input  logic [3:0]        accum_control_context_i,
  input  logic [3:0]        accum_read_context_i,
  input  logic [15:0]       accum_load_mask_i,
  input  npu_engine_pkg::npu_matrix_logical_accums_t accum_load_data_i,
  input  logic              step_valid_i,
  output logic              step_ready_o,
  input  logic [3:0]        step_context_i,
  input  logic [3:0]        a_group_i,
  input  logic [1:0]        b_group_i,
  input  logic              a_advance_i,
  input  logic              b_advance_i,
  input  logic [15:0]       pe_enable_i,

  output npu_engine_pkg::npu_matrix_logical_accums_t accums_o,
  output logic              physical_step_active_o,
  output logic [7:0]        physical_active_pe_count_o,
  output logic              pipeline_pending_o,
  output logic              a_pop_o,
  output logic              b_pop_o,
  input logic parallel_mode_i,
  input npu_matrix_parallel_pkg::parallel_step_t parallel_i,
  output logic parallel_ready_o,
  output npu_matrix_parallel_pkg::parallel_result_t parallel_o,
  input logic parallel_result_ready_i
);

  import npu_engine_pkg::*;
  generate if(PHYSICAL_PE_COUNT<=16)begin:g_time_multiplexed
    wire [4:0] count;
    assign physical_active_pe_count_o={3'd0,count};
    assign parallel_ready_o=1'b0;
    assign parallel_o='0;
    npu_matrix_time_multiplexed_array #(.W4A8_ONLY(W4A8_ONLY),
      .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),.OPERAND_FIFO_DEPTH(OPERAND_FIFO_DEPTH)) u_array(
      .clk_i,.reset_n,.config_valid_i,.topology_i,.dtype_i,.w4a8_i,.w6a8_i,
      .operand_clear_i,.a_valid_i,.a_ready_o,.a_empty_after_o,.b_valid_i,.b_ready_o,.b_empty_after_o,
      .a_root_operands_i,.b_root_operands_i,.accum_clear_i,.accum_load_valid_i,.accum_load_ready_o,
      .accum_control_context_i,.accum_read_context_i,.accum_load_mask_i,.accum_load_data_i,
      .step_valid_i,.step_ready_o,.step_context_i,.a_group_i,.b_group_i,.a_advance_i,.b_advance_i,
      .pe_enable_i,.accums_o,.physical_step_active_o,
      .physical_active_pe_count_o(count),.pipeline_pending_o,.a_pop_o,.b_pop_o);
  end else begin:g_parallel
    logic [1:0] topology_q,dtype_q;
    logic w4_q,w6_q;
    npu_matrix_root_operands_t a_head,b_head;
    logic a_valid,b_valid,legacy_ready,bank_pending;
    logic [16*64-1:0] legacy_a;
    logic [16*32-1:0] legacy_b;
    wire step=step_valid_i && step_ready_o;
    assign step_ready_o=a_valid && b_valid && !operand_clear_i &&
        !accum_load_valid_i && !parallel_mode_i && legacy_ready;
    assign accum_load_ready_o=!parallel_mode_i && !operand_clear_i && !step_valid_i && !bank_pending;
    assign a_pop_o=step && a_advance_i;
    assign b_pop_o=step && b_advance_i;
    assign pipeline_pending_o=bank_pending;
    npu_sync_fifo #(.WIDTH($bits(npu_matrix_root_operands_t)),.DEPTH(OPERAND_FIFO_DEPTH),
        .CUT_READY(1),.REGISTER_STORAGE(1)) u_a(
      .clk_i,.reset_n,.clear_i(operand_clear_i),.s_valid_i(a_valid_i),.s_ready_o(a_ready_o),
      .s_data_i(a_root_operands_i),.m_valid_o(a_valid),.m_ready_i(a_pop_o),
      .m_data_o(a_head),.empty_after_o(a_empty_after_o));
    npu_sync_fifo #(.WIDTH($bits(npu_matrix_root_operands_t)),.DEPTH(OPERAND_FIFO_DEPTH),
        .CUT_READY(1),.REGISTER_STORAGE(1)) u_b(
      .clk_i,.reset_n,.clear_i(operand_clear_i),.s_valid_i(b_valid_i),.s_ready_o(b_ready_o),
      .s_data_i(b_root_operands_i),.m_valid_o(b_valid),.m_ready_i(b_pop_o),
      .m_data_o(b_head),.empty_after_o(b_empty_after_o));
    always_ff @(posedge clk_i or negedge reset_n)
      if(!reset_n)begin topology_q<=0;dtype_q<=NPU_DTYPE_INT8;w4_q<=0;w6_q<=0;end
      else if(config_valid_i)begin topology_q<=topology_i;dtype_q<=dtype_i;w4_q<=w4a8_i;w6_q<=w6a8_i;end
    for(genvar c=0;c<16;c++)begin:g_legacy_operands
      logic [3:0] a_index,b_index;
      always_comb begin
        a_index=a_group_i;b_index=4'(c);
        case(topology_q)
          2'd0:begin a_index={a_group_i[1:0],2'(c/4)};b_index={b_group_i,2'(c%4)};end
          2'd1:begin a_index={a_group_i[2:0],1'(c/8)};b_index={b_group_i[0],3'(c%8)};end
          2'd3:begin a_index=4'(c);b_index=4'(c);end
          default:begin end
        endcase
      end
      assign legacy_a[c*64+:64]=a_head[a_index*64+:64];
      assign legacy_b[c*32+:32]=b_head[b_index*64+:32];
    end
    npu_matrix_parallel_pe_bank u_bank(
      .clk_i,.reset_n,.clear_i(accum_clear_i),.operand_clear_i,.parallel_mode_i,
      .dtype_i(dtype_q),.w4a8_i(w4_q),.w6a8_i(w6_q),
      .legacy_valid_i(step),.legacy_ready_o(legacy_ready),
      .legacy_context_i(step_context_i),.legacy_read_context_i(accum_read_context_i),
      .legacy_mask_i(pe_enable_i),.legacy_a_i(legacy_a),.legacy_b_i(legacy_b),
      .seed_valid_i(accum_load_valid_i && accum_load_ready_o),.seed_context_i(accum_control_context_i),
      .seed_mask_i(accum_load_mask_i),.seed_data_i(accum_load_data_i),.legacy_result_o(accums_o),
      .s_valid_i(parallel_i.valid),.s_ready_o(parallel_ready_o),
      .s_first_i(parallel_i.first),.s_last_i(parallel_i.last),.s_tag_i(parallel_i.tag),
      .s_plane_mask_i(parallel_i.plane_mask),.s_column_mask_i(parallel_i.column_mask),
      .s_a_i(parallel_i.a),.s_b_i(parallel_i.b),
      .m_valid_o(parallel_o.valid),.m_ready_i(parallel_result_ready_i),
      .m_partial_o(parallel_o.partials),.m_tag_o(parallel_o.tag),
      .pipeline_pending_o(bank_pending),.physical_step_o(physical_step_active_o),
      .active_pe_count_o(physical_active_pe_count_o));
    initial if(PHYSICAL_PE_COUNT!=128 || OPERAND_FIFO_DEPTH<2 || OPERAND_FIFO_DEPTH>16)
      $fatal(1,"large array requires128 PEs and2..16 operand entries");
  end endgenerate
endmodule
