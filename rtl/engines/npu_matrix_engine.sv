module npu_matrix_engine #(
  parameter bit LOCAL_PSUM_ENABLE = 1'b1,
  parameter bit SCALAR_ENABLE = 1'b1,
  parameter bit OUTER_ENABLE = 1'b1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  parameter int unsigned DIP_ARRAY_N = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          task_outer_supported_o,
  output logic          local_psum_valid_o,

  output logic          pe_req_valid_o,
  input  logic          pe_req_ready_i,
  output logic [10:0]   pe_req_local_tag_o,
  output logic          pe_req_elementwise_o,
  output logic [1:0]    pe_req_dtype_a_o,
  output logic [1:0]    pe_req_dtype_b_o,
  output logic [GROUP_COUNT-1:0] pe_req_group_enable_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_a_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_b_o,
  input  logic          pe_rsp_valid_i,
  input  logic [10:0]   pe_rsp_local_tag_i,
  input  logic          pe_rsp_elementwise_i,
  input  logic [1:0]    pe_rsp_dtype_a_i,
  input  logic [1:0]    pe_rsp_dtype_b_i,
  input  logic [GROUP_COUNT-1:0] pe_rsp_group_enable_i,
  input  logic          pe_rsp_pair_valid_i,
  input  logic          pe_rsp_error_i,
  input  logic [GROUP_OPERAND_W-1:0]
                       pe_rsp_dot_contributions_i,
  input  logic [4:0]    pe_rsp_element_count_i,
  input  logic [511:0]  pe_rsp_elements_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [19:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i
);

  import npu_engine_pkg::*;

  localparam int unsigned DIP_CORE_ARRAY_N = DIP_ARRAY_N;
  localparam int unsigned DIP_STREAM_ROWS = 256;

  initial begin : check_matrix_engine_parameters
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Matrix engine supports 4 to 16 groups");
    if (DIP_ARRAY_N < 1 || DIP_ARRAY_N > 16)
      $fatal(1, "Matrix engine DIP_ARRAY_N must be from 1 through 16");
    if ((DIP_ARRAY_N & (DIP_ARRAY_N - 1)) != 0)
      $fatal(1, "Matrix engine DIP_ARRAY_N must be a power of two");
  end

  typedef enum logic [2:0] {
    PATH_IDLE,
    PATH_CLASSIFY,
    PATH_SCALAR,
    PATH_OUTER,
    PATH_DIP,
    PATH_REJECT
  } path_t;

  path_t active_path_q;
  logic child_issued_q;
  logic [7:0] task_opcode_q;
  logic [11:0] task_command_id_q;
  logic [2047:0] task_desc_q;
  logic [31:0] outer_task_count_q;
  logic [31:0] multi_dtype_outer_task_count_q;
  logic [31:0] dip_task_count_q;

  logic scalar_task_valid;
  logic scalar_task_ready;
  logic scalar_local_psum_valid;
  logic scalar_done_valid;
  logic [7:0] scalar_done_status;
  logic [47:0] scalar_done_fault_addr;
  logic [63:0] scalar_done_progress;
  logic scalar_l1_req_valid;
  logic scalar_l1_req_write;
  logic [19:0] scalar_l1_req_addr;
  logic [63:0] scalar_l1_req_wdata;
  logic [7:0] scalar_l1_req_wstrb;
  logic scalar_l1_rsp_ready;
  logic scalar_pe_req_valid;
  logic [10:0] scalar_pe_req_local_tag;
  logic scalar_pe_req_elementwise;
  logic [1:0] scalar_pe_req_dtype_a;
  logic [1:0] scalar_pe_req_dtype_b;
  logic [3:0] scalar_pe_req_group_enable;
  logic [255:0] scalar_pe_req_operand_a;
  logic [255:0] scalar_pe_req_operand_b;

  logic multi_dtype_outer_task_valid;
  logic multi_dtype_outer_task_ready;
  logic multi_dtype_outer_done_valid;
  logic [7:0] multi_dtype_outer_done_status;
  logic [47:0] multi_dtype_outer_done_fault_addr;
  logic [63:0] multi_dtype_outer_done_progress;
  logic multi_dtype_outer_l1_req_valid;
  logic multi_dtype_outer_l1_req_write;
  logic [19:0] multi_dtype_outer_l1_req_addr;
  logic [63:0] multi_dtype_outer_l1_req_wdata;
  logic [7:0] multi_dtype_outer_l1_req_wstrb;
  logic multi_dtype_outer_l1_rsp_ready;
  logic multi_dtype_outer_task_supported;
  logic multi_dtype_outer_local_psum_valid;
  logic multi_dtype_outer_pe_req_valid;
  logic [10:0] multi_dtype_outer_pe_req_local_tag;
  logic multi_dtype_outer_pe_req_elementwise;
  logic [1:0] multi_dtype_outer_pe_req_dtype_a;
  logic [1:0] multi_dtype_outer_pe_req_dtype_b;
  logic [GROUP_COUNT-1:0]
    multi_dtype_outer_pe_req_group_enable;
  logic [GROUP_OPERAND_W-1:0]
    multi_dtype_outer_pe_req_operand_a;
  logic [GROUP_OPERAND_W-1:0]
    multi_dtype_outer_pe_req_operand_b;

  logic dip_task_valid;
  logic dip_task_ready;
  logic dip_done_valid;
  logic [7:0] dip_done_status;
  logic [47:0] dip_done_fault_addr;
  logic [63:0] dip_done_progress;
  logic dip_l1_req_valid;
  logic dip_l1_req_write;
  logic [19:0] dip_l1_req_addr;
  logic [63:0] dip_l1_req_wdata;
  logic [7:0] dip_l1_req_wstrb;
  logic dip_l1_rsp_ready;

  function automatic logic [4:0] dip_logical_size(
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT16: dip_logical_size = 5'(DIP_CORE_ARRAY_N);
      NPU_DTYPE_INT8:  dip_logical_size = 5'(DIP_CORE_ARRAY_N);
      default:         dip_logical_size = 5'd0;
    endcase
  endfunction

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic dip_task_eligible(
    input logic [7:0] opcode,
    input logic [2047:0] desc
  );
    logic [31:0] numeric_cfg;
    logic [1:0] a_dtype;
    logic [1:0] b_dtype;
    logic [1:0] c_dtype;
    logic [4:0] logical_n;
    logic [31:0] matrix_m;
    logic [31:0] matrix_n;
    logic [31:0] matrix_k;
    logic [31:0] batch_count;
    logic [31:0] matrix_flags;
    logic [31:0] lda_bytes;
    logic [31:0] ldb_bytes;
    logic [31:0] ldc_bytes;
    logic [7:0] a_pack;
    logic [7:0] b_pack;
    logic [7:0] c_pack;
    logic opcode_ok;
    logic pack_ok;
    logic [31:0] expected_last_k;
    logic [31:0] input_element_bytes;
    logic k_segment_valid;
    begin
      numeric_cfg = desc[448 +: 32];
      a_dtype = numeric_cfg[1:0];
      b_dtype = numeric_cfg[3:2];
      c_dtype = numeric_cfg[7:6];
      logical_n = dip_logical_size(a_dtype);
      matrix_m = desc[16'h40 * 8 +: 32];
      matrix_n = desc[16'h44 * 8 +: 32];
      matrix_k = desc[16'h48 * 8 +: 32];
      batch_count = desc[16'h4c * 8 +: 32];
      matrix_flags = desc[16'h5c * 8 +: 32];
      lda_bytes = desc[16'h60 * 8 +: 32];
      ldb_bytes = desc[16'h64 * 8 +: 32];
      ldc_bytes = desc[16'h68 * 8 +: 32];
      a_pack = desc[16'h90 * 8 +: 8];
      b_pack = desc[16'h91 * 8 +: 8];
      c_pack = desc[16'h92 * 8 +: 8];
      input_element_bytes =
        a_dtype == NPU_DTYPE_INT16 ? 32'd2 : 32'd1;
      case (a_dtype)
        NPU_DTYPE_INT8:
          k_segment_valid =
            (matrix_k % DIP_CORE_ARRAY_N) == 0;
        NPU_DTYPE_INT16:
          k_segment_valid =
            (matrix_k % DIP_CORE_ARRAY_N) == 0;
        default:
          k_segment_valid = 1'b0;
      endcase
      if (matrix_k == 0)
        expected_last_k = 32'd0;
      else if (matrix_k[3:0] == 0)
        expected_last_k = 32'd16;
      else
        expected_last_k = {28'd0, matrix_k[3:0]};

      opcode_ok =
        (opcode == NPU_MATRIX_GEMM && batch_count == 1) ||
        (opcode == NPU_MATRIX_BMM && batch_count != 0);
      pack_ok =
        (
          a_dtype == NPU_DTYPE_INT8 &&
          a_pack == 8'd0 &&
          b_pack == 8'd2
        ) ||
        (
          a_dtype == NPU_DTYPE_INT16 &&
          a_pack == 8'd5 &&
          b_pack == 8'd6
        );

      dip_task_eligible =
        opcode_ok &&
        (a_dtype == NPU_DTYPE_INT16 || a_dtype == NPU_DTYPE_INT8) &&
        desc[7:0] == 8'h01 &&
        desc[15:8] == 8'h02 &&
        desc[31:16] == 16'd256 &&
        logical_n != 0 &&
        a_dtype == b_dtype &&
        numeric_cfg[5:4] == NPU_DTYPE_INT32 &&
        c_dtype == NPU_DTYPE_INT32 &&
        numeric_cfg[31:8] == 24'd0 &&
        (
          (matrix_m == {27'd0, logical_n} &&
           matrix_k <= 32'd64) ||
          (matrix_m == DIP_STREAM_ROWS &&
           matrix_k == DIP_CORE_ARRAY_N)
        ) &&
        matrix_n == {27'd0, logical_n} &&
        matrix_k != 0 &&
        matrix_k <= 32'd64 &&
        k_segment_valid &&
        desc[16'h50 * 8 +: 32] == matrix_m &&
        desc[16'h54 * 8 +: 32] == {27'd0, logical_n} &&
        desc[16'h58 * 8 +: 32] == expected_last_k &&
        matrix_flags == 32'h0000_0080 &&
        lda_bytes >= matrix_k * input_element_bytes &&
        ldb_bytes >= 32'd8 &&
        ldc_bytes >= ({27'd0, logical_n} << 2) &&
        ldc_bytes[2:0] == 3'd0 &&
        pack_ok &&
        c_pack == 8'd4 &&
        desc[16'h93 * 8 +: 8] == 8'd0 &&
        (desc[16'h94 * 8 +: 8] == 8'd0 ||
         desc[16'h94 * 8 +: 8] == 8'd2) &&
        desc[16'h95 * 8 +: 8] == 8'd0 &&
        desc[16'h98 * 8 +: 32] == 32'd0 &&
        desc[16'h9c * 8 +: 32] == 32'd0 &&
        desc[16'ha0 * 8 +: 32] == 32'd0 &&
        desc[16'ha4 * 8 +: 8] == 8'd0 &&
        desc[16'ha5 * 8 +: 8] == 8'd0 &&
        desc[16'ha7 * 8 +: 8] == 8'd0 &&
        desc[16'hac * 8 +: 32] == 32'd0 &&
        desc[16'hb0 * 8 +: 8] == 8'd0 &&
        desc[64 + 20 +: 44] == 44'd0 &&
        desc[128 + 20 +: 44] == 44'd0 &&
        desc[256 + 20 +: 44] == 44'd0 &&
        desc[256 +: 3] == 3'd0 &&
        desc[16'h80 * 8 +: 3] == 3'd0;
    end
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  wire choose_outer =
    multi_dtype_outer_task_supported;
  wire choose_dip =
    dip_task_eligible(task_opcode_q, task_desc_q);
  wire idle_path = active_path_q == PATH_IDLE;

  assign task_outer_supported_o =
    multi_dtype_outer_task_supported;
  assign local_psum_valid_o =
    scalar_local_psum_valid ||
    multi_dtype_outer_local_psum_valid;

  assign scalar_task_valid =
    active_path_q == PATH_SCALAR && !child_issued_q;
  assign multi_dtype_outer_task_valid =
    active_path_q == PATH_OUTER && !child_issued_q;
  assign dip_task_valid =
    active_path_q == PATH_DIP && !child_issued_q;
  assign task_ready_o = idle_path;

  generate
    if (SCALAR_ENABLE) begin : g_scalar_engine
      npu_matrix_scalar_engine u_scalar_engine (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .task_valid_i(scalar_task_valid),
        .task_ready_o(scalar_task_ready),
        .opcode_i(task_opcode_q),
        .command_id_i(task_command_id_q),
        .desc_i(task_desc_q),
        .local_psum_valid_o(scalar_local_psum_valid),
        .pe_req_valid_o(scalar_pe_req_valid),
        .pe_req_ready_i(
          pe_req_ready_i && active_path_q == PATH_SCALAR
        ),
        .pe_req_local_tag_o(scalar_pe_req_local_tag),
        .pe_req_elementwise_o(scalar_pe_req_elementwise),
        .pe_req_dtype_a_o(scalar_pe_req_dtype_a),
        .pe_req_dtype_b_o(scalar_pe_req_dtype_b),
        .pe_req_group_enable_o(scalar_pe_req_group_enable),
        .pe_req_operand_a_o(scalar_pe_req_operand_a),
        .pe_req_operand_b_o(scalar_pe_req_operand_b),
        .pe_rsp_valid_i(
          pe_rsp_valid_i && active_path_q == PATH_SCALAR
        ),
        .pe_rsp_local_tag_i(pe_rsp_local_tag_i),
        .pe_rsp_elementwise_i(pe_rsp_elementwise_i),
        .pe_rsp_dtype_a_i(pe_rsp_dtype_a_i),
        .pe_rsp_dtype_b_i(pe_rsp_dtype_b_i),
        .pe_rsp_group_enable_i(pe_rsp_group_enable_i[3:0]),
        .pe_rsp_pair_valid_i(pe_rsp_pair_valid_i),
        .pe_rsp_error_i(pe_rsp_error_i),
        .pe_rsp_dot_contributions_i(
          pe_rsp_dot_contributions_i[255:0]
        ),
        .pe_rsp_element_count_i(pe_rsp_element_count_i),
        .pe_rsp_elements_i(pe_rsp_elements_i),
        .done_valid_o(scalar_done_valid),
        .done_ready_i(
          done_ready_i && active_path_q == PATH_SCALAR
        ),
        .done_status_o(scalar_done_status),
        .done_fault_addr_o(scalar_done_fault_addr),
        .done_progress_o(scalar_done_progress),
        .l1_req_valid_o(scalar_l1_req_valid),
        .l1_req_ready_i(
          l1_req_ready_i && active_path_q == PATH_SCALAR
        ),
        .l1_req_write_o(scalar_l1_req_write),
        .l1_req_addr_o(scalar_l1_req_addr),
        .l1_req_wdata_o(scalar_l1_req_wdata),
        .l1_req_wstrb_o(scalar_l1_req_wstrb),
        .l1_rsp_valid_i(
          l1_rsp_valid_i && active_path_q == PATH_SCALAR
        ),
        .l1_rsp_ready_o(scalar_l1_rsp_ready),
        .l1_rsp_rdata_i(l1_rsp_rdata_i),
        .l1_rsp_status_i(l1_rsp_status_i)
      );
    end else begin : g_no_scalar_engine
      always_comb begin
        scalar_task_ready = 1'b0;
        scalar_local_psum_valid = 1'b0;
        scalar_done_valid = 1'b0;
        scalar_done_status = NPU_STATUS_BAD_DESC;
        scalar_done_fault_addr = 48'd0;
        scalar_done_progress = 64'd0;
        scalar_l1_req_valid = 1'b0;
        scalar_l1_req_write = 1'b0;
        scalar_l1_req_addr = 20'd0;
        scalar_l1_req_wdata = 64'd0;
        scalar_l1_req_wstrb = 8'd0;
        scalar_l1_rsp_ready = 1'b0;
        scalar_pe_req_valid = 1'b0;
        scalar_pe_req_local_tag = 11'd0;
        scalar_pe_req_elementwise = 1'b0;
        scalar_pe_req_dtype_a = NPU_DTYPE_INT16;
        scalar_pe_req_dtype_b = NPU_DTYPE_INT16;
        scalar_pe_req_group_enable = 4'd0;
        scalar_pe_req_operand_a = 256'd0;
        scalar_pe_req_operand_b = 256'd0;
      end
    end
  endgenerate

  generate
    if (OUTER_ENABLE) begin : g_outer_engine
      npu_matrix_multi_dtype_outer_engine #(
        .LOCAL_PSUM_ENABLE(LOCAL_PSUM_ENABLE),
        .BASE_MUL_ROWS(BASE_MUL_ROWS),
        .BASE_MUL_COLS(BASE_MUL_COLS)
      ) u_multi_dtype_outer_engine (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .task_valid_i(multi_dtype_outer_task_valid),
        .task_ready_o(multi_dtype_outer_task_ready),
        .opcode_i(idle_path ? opcode_i : task_opcode_q),
        .command_id_i(
          idle_path ? command_id_i : task_command_id_q
        ),
        .desc_i(idle_path ? desc_i : task_desc_q),
        .task_supported_o(multi_dtype_outer_task_supported),
        .local_psum_valid_o(multi_dtype_outer_local_psum_valid),
        .pe_req_valid_o(multi_dtype_outer_pe_req_valid),
        .pe_req_ready_i(
          pe_req_ready_i && active_path_q == PATH_OUTER
        ),
        .pe_req_local_tag_o(multi_dtype_outer_pe_req_local_tag),
        .pe_req_elementwise_o(
          multi_dtype_outer_pe_req_elementwise
        ),
        .pe_req_dtype_a_o(multi_dtype_outer_pe_req_dtype_a),
        .pe_req_dtype_b_o(multi_dtype_outer_pe_req_dtype_b),
        .pe_req_group_enable_o(
          multi_dtype_outer_pe_req_group_enable
        ),
        .pe_req_operand_a_o(multi_dtype_outer_pe_req_operand_a),
        .pe_req_operand_b_o(multi_dtype_outer_pe_req_operand_b),
        .pe_rsp_valid_i(
          pe_rsp_valid_i && active_path_q == PATH_OUTER
        ),
        .pe_rsp_local_tag_i(pe_rsp_local_tag_i),
        .pe_rsp_elementwise_i(pe_rsp_elementwise_i),
        .pe_rsp_dtype_a_i(pe_rsp_dtype_a_i),
        .pe_rsp_dtype_b_i(pe_rsp_dtype_b_i),
        .pe_rsp_group_enable_i(pe_rsp_group_enable_i),
        .pe_rsp_pair_valid_i(pe_rsp_pair_valid_i),
        .pe_rsp_error_i(pe_rsp_error_i),
        .pe_rsp_dot_contributions_i(pe_rsp_dot_contributions_i),
        .pe_rsp_element_count_i(pe_rsp_element_count_i),
        .pe_rsp_elements_i(pe_rsp_elements_i),
        .done_valid_o(multi_dtype_outer_done_valid),
        .done_ready_i(
          done_ready_i && active_path_q == PATH_OUTER
        ),
        .done_status_o(multi_dtype_outer_done_status),
        .done_fault_addr_o(multi_dtype_outer_done_fault_addr),
        .done_progress_o(multi_dtype_outer_done_progress),
        .l1_req_valid_o(multi_dtype_outer_l1_req_valid),
        .l1_req_ready_i(
          l1_req_ready_i && active_path_q == PATH_OUTER
        ),
        .l1_req_write_o(multi_dtype_outer_l1_req_write),
        .l1_req_addr_o(multi_dtype_outer_l1_req_addr),
        .l1_req_wdata_o(multi_dtype_outer_l1_req_wdata),
        .l1_req_wstrb_o(multi_dtype_outer_l1_req_wstrb),
        .l1_rsp_valid_i(
          l1_rsp_valid_i && active_path_q == PATH_OUTER
        ),
        .l1_rsp_ready_o(multi_dtype_outer_l1_rsp_ready),
        .l1_rsp_rdata_i(l1_rsp_rdata_i),
        .l1_rsp_status_i(l1_rsp_status_i)
      );
    end else begin : g_no_outer_engine
      always_comb begin
        multi_dtype_outer_task_ready = 1'b0;
        multi_dtype_outer_done_valid = 1'b0;
        multi_dtype_outer_done_status = NPU_STATUS_BAD_DESC;
        multi_dtype_outer_done_fault_addr = 48'd0;
        multi_dtype_outer_done_progress = 64'd0;
        multi_dtype_outer_l1_req_valid = 1'b0;
        multi_dtype_outer_l1_req_write = 1'b0;
        multi_dtype_outer_l1_req_addr = 20'd0;
        multi_dtype_outer_l1_req_wdata = 64'd0;
        multi_dtype_outer_l1_req_wstrb = 8'd0;
        multi_dtype_outer_l1_rsp_ready = 1'b0;
        multi_dtype_outer_task_supported = 1'b0;
        multi_dtype_outer_local_psum_valid = 1'b0;
        multi_dtype_outer_pe_req_valid = 1'b0;
        multi_dtype_outer_pe_req_local_tag = 11'd0;
        multi_dtype_outer_pe_req_elementwise = 1'b0;
        multi_dtype_outer_pe_req_dtype_a = NPU_DTYPE_INT16;
        multi_dtype_outer_pe_req_dtype_b = NPU_DTYPE_INT16;
        multi_dtype_outer_pe_req_group_enable = '0;
        multi_dtype_outer_pe_req_operand_a = '0;
        multi_dtype_outer_pe_req_operand_b = '0;
      end
    end
  endgenerate

  npu_matrix_dip_engine #(
    .ARRAY_N(DIP_ARRAY_N)
  ) u_dip_engine (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(dip_task_valid),
    .task_ready_o(dip_task_ready),
    .opcode_i(task_opcode_q),
    .command_id_i(task_command_id_q),
    .desc_i(task_desc_q),
    .done_valid_o(dip_done_valid),
    .done_ready_i(done_ready_i && active_path_q == PATH_DIP),
    .done_status_o(dip_done_status),
    .done_fault_addr_o(dip_done_fault_addr),
    .done_progress_o(dip_done_progress),
    .l1_req_valid_o(dip_l1_req_valid),
    .l1_req_ready_i(
      l1_req_ready_i && active_path_q == PATH_DIP
    ),
    .l1_req_write_o(dip_l1_req_write),
    .l1_req_addr_o(dip_l1_req_addr),
    .l1_req_wdata_o(dip_l1_req_wdata),
    .l1_req_wstrb_o(dip_l1_req_wstrb),
    .l1_rsp_valid_i(
      l1_rsp_valid_i && active_path_q == PATH_DIP
    ),
    .l1_rsp_ready_o(dip_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i)
  );

  always_comb begin
    done_valid_o = 1'b0;
    done_status_o = NPU_STATUS_SUCCESS;
    done_fault_addr_o = 48'd0;
    done_progress_o = 64'd0;
    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;
    pe_req_valid_o = 1'b0;
    pe_req_local_tag_o = 11'd0;
    pe_req_elementwise_o = 1'b0;
    pe_req_dtype_a_o = NPU_DTYPE_INT16;
    pe_req_dtype_b_o = NPU_DTYPE_INT16;
    pe_req_group_enable_o = '0;
    pe_req_operand_a_o = '0;
    pe_req_operand_b_o = '0;

    case (active_path_q)
      PATH_SCALAR: begin
        done_valid_o = scalar_done_valid;
        done_status_o = scalar_done_status;
        done_fault_addr_o = scalar_done_fault_addr;
        done_progress_o = scalar_done_progress;
        l1_req_valid_o = scalar_l1_req_valid;
        l1_req_write_o = scalar_l1_req_write;
        l1_req_addr_o = scalar_l1_req_addr;
        l1_req_wdata_o = scalar_l1_req_wdata;
        l1_req_wstrb_o = scalar_l1_req_wstrb;
        l1_rsp_ready_o = scalar_l1_rsp_ready;
        pe_req_valid_o = scalar_pe_req_valid;
        pe_req_local_tag_o = scalar_pe_req_local_tag;
        pe_req_elementwise_o = scalar_pe_req_elementwise;
        pe_req_dtype_a_o = scalar_pe_req_dtype_a;
        pe_req_dtype_b_o = scalar_pe_req_dtype_b;
        pe_req_group_enable_o[3:0] =
          scalar_pe_req_group_enable;
        pe_req_operand_a_o[255:0] = scalar_pe_req_operand_a;
        pe_req_operand_b_o[255:0] = scalar_pe_req_operand_b;
      end

      PATH_OUTER: begin
        done_valid_o = multi_dtype_outer_done_valid;
        done_status_o = multi_dtype_outer_done_status;
        done_fault_addr_o = multi_dtype_outer_done_fault_addr;
        done_progress_o = multi_dtype_outer_done_progress;
        l1_req_valid_o = multi_dtype_outer_l1_req_valid;
        l1_req_write_o = multi_dtype_outer_l1_req_write;
        l1_req_addr_o = multi_dtype_outer_l1_req_addr;
        l1_req_wdata_o = multi_dtype_outer_l1_req_wdata;
        l1_req_wstrb_o = multi_dtype_outer_l1_req_wstrb;
        l1_rsp_ready_o = multi_dtype_outer_l1_rsp_ready;
        pe_req_valid_o = multi_dtype_outer_pe_req_valid;
        pe_req_local_tag_o =
          multi_dtype_outer_pe_req_local_tag;
        pe_req_elementwise_o =
          multi_dtype_outer_pe_req_elementwise;
        pe_req_dtype_a_o = multi_dtype_outer_pe_req_dtype_a;
        pe_req_dtype_b_o = multi_dtype_outer_pe_req_dtype_b;
        pe_req_group_enable_o =
          multi_dtype_outer_pe_req_group_enable;
        pe_req_operand_a_o =
          multi_dtype_outer_pe_req_operand_a;
        pe_req_operand_b_o =
          multi_dtype_outer_pe_req_operand_b;
      end

      PATH_DIP: begin
        done_valid_o = dip_done_valid;
        done_status_o = dip_done_status;
        done_fault_addr_o = dip_done_fault_addr;
        done_progress_o = dip_done_progress;
        l1_req_valid_o = dip_l1_req_valid;
        l1_req_write_o = dip_l1_req_write;
        l1_req_addr_o = dip_l1_req_addr;
        l1_req_wdata_o = dip_l1_req_wdata;
        l1_req_wstrb_o = dip_l1_req_wstrb;
        l1_rsp_ready_o = dip_l1_rsp_ready;
      end

      PATH_REJECT: begin
        done_valid_o = 1'b1;
        done_status_o = NPU_STATUS_BAD_DESC;
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_path_q <= PATH_IDLE;
      child_issued_q <= 1'b0;
      outer_task_count_q <= 32'd0;
      multi_dtype_outer_task_count_q <= 32'd0;
      dip_task_count_q <= 32'd0;
    end else begin
      if (idle_path && task_valid_i && task_ready_o) begin
        task_opcode_q <= opcode_i;
        task_command_id_q <= command_id_i;
        task_desc_q <= desc_i;
        active_path_q <= PATH_CLASSIFY;
        child_issued_q <= 1'b0;
      end else if (active_path_q == PATH_CLASSIFY) begin
        if (choose_dip) begin
          active_path_q <= PATH_DIP;
          dip_task_count_q <= dip_task_count_q + 1'b1;
        end else if (choose_outer) begin
          active_path_q <= PATH_OUTER;
          outer_task_count_q <= outer_task_count_q + 1'b1;
          multi_dtype_outer_task_count_q <=
            multi_dtype_outer_task_count_q + 1'b1;
        end else if (SCALAR_ENABLE)
          active_path_q <= PATH_SCALAR;
        else
          active_path_q <= PATH_REJECT;
      end else if (
        (active_path_q == PATH_SCALAR &&
         scalar_task_valid && scalar_task_ready) ||
        (active_path_q == PATH_OUTER &&
         multi_dtype_outer_task_valid &&
         multi_dtype_outer_task_ready) ||
        (active_path_q == PATH_DIP &&
         dip_task_valid && dip_task_ready)
      ) begin
        child_issued_q <= 1'b1;
      end else if (
        (active_path_q == PATH_SCALAR &&
         scalar_done_valid && done_ready_i) ||
        (active_path_q == PATH_OUTER &&
         multi_dtype_outer_done_valid && done_ready_i) ||
        (active_path_q == PATH_DIP &&
         dip_done_valid && done_ready_i) ||
        (active_path_q == PATH_REJECT && done_ready_i)
      ) begin
        active_path_q <= PATH_IDLE;
        child_issued_q <= 1'b0;
      end
    end
  end

endmodule
