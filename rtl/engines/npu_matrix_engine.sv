module npu_matrix_engine (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,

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

  typedef enum logic [1:0] {
    PATH_IDLE,
    PATH_CLASSIFY,
    PATH_SCALAR,
    PATH_OUTER
  } path_t;

  path_t active_path_q;
  logic child_issued_q;
  logic [7:0] task_opcode_q;
  logic [11:0] task_command_id_q;
  logic [2047:0] task_desc_q;
  logic [31:0] outer_task_count_q;

  logic scalar_task_valid;
  logic scalar_task_ready;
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

  logic outer_task_valid;
  logic outer_task_ready;
  logic outer_done_valid;
  logic [7:0] outer_done_status;
  logic [47:0] outer_done_fault_addr;
  logic [63:0] outer_done_progress;
  logic outer_l1_req_valid;
  logic outer_l1_req_write;
  logic [19:0] outer_l1_req_addr;
  logic [63:0] outer_l1_req_wdata;
  logic [7:0] outer_l1_req_wstrb;
  logic outer_l1_rsp_ready;

  function automatic logic [31:0] expected_tail(
    input logic [31:0] size,
    input logic [31:0] tile
  );
    if (size == 0)
      return 32'd0;
    if ((size % tile) == 0)
      return tile;
    return size % tile;
  endfunction

  function automatic logic outer_task_eligible(
    input logic [7:0] opcode,
    input logic [2047:0] desc
  );
    logic [31:0] numeric_cfg;
    logic [1:0] a_dtype;
    logic [1:0] b_dtype;
    logic [1:0] c_dtype;
    logic [31:0] matrix_m;
    logic [31:0] matrix_n;
    logic [31:0] matrix_k;
    logic [31:0] batch_count;
    logic [31:0] matrix_flags;
    logic [7:0] a_pack;
    logic [7:0] b_pack;
    logic [7:0] c_pack;
    logic [31:0] lda_bytes;
    logic [31:0] ldb_bytes;
    logic [31:0] ldc_bytes;
    logic [31:0] requant_count;
    logic [31:0] bias_count;
    logic [31:0] requant_region_bytes;
    logic [7:0] requant_mode;
    logic [7:0] residual_mode;
    logic [7:0] requant_entry_bytes;
    logic [7:0] inline_requant;
    logic [7:0] inline_requant_shift;
    logic gemm_ok;
    logic accum_ok;
    logic unused_desc_bits;
    logic unused_numeric_bits;
    begin
      numeric_cfg = desc[448 +: 32];
      a_dtype = numeric_cfg[1:0];
      b_dtype = numeric_cfg[3:2];
      c_dtype = numeric_cfg[7:6];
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
      requant_count = desc[16'h9c * 8 +: 32];
      bias_count = desc[16'ha0 * 8 +: 32];
      requant_mode = desc[16'ha4 * 8 +: 8];
      residual_mode = desc[16'ha5 * 8 +: 8];
      requant_entry_bytes = desc[16'ha6 * 8 +: 8];
      requant_region_bytes = desc[16'ha8 * 8 +: 32];
      inline_requant = desc[16'hb0 * 8 +: 8];
      inline_requant_shift = desc[16'hb1 * 8 +: 8];
      unused_desc_bits = ^desc;
      unused_numeric_bits = ^numeric_cfg[16:12];

      gemm_ok =
        opcode == NPU_MATRIX_GEMM &&
        c_dtype == NPU_DTYPE_INT8 &&
        c_pack == 8'd0 &&
        matrix_flags == 32'h0000_00a0 &&
        ldc_bytes >= matrix_n &&
        requant_count == 32'd1 &&
        requant_mode == 8'd1 &&
        requant_entry_bytes == 8'd8 &&
        requant_region_bytes >= 32'd8 &&
        inline_requant == 8'd1 &&
        inline_requant_shift <= 8'd31;

      accum_ok =
        (opcode == NPU_MATRIX_GEMM_ACCUM ||
         opcode == NPU_MATRIX_GEMM_ACCUM_HOLD) &&
        c_dtype == NPU_DTYPE_INT32 &&
        c_pack == 8'd4 &&
        matrix_flags == 32'h0000_0040 &&
        ldc_bytes >= (matrix_n << 2) &&
        requant_count == 32'd0 &&
        requant_mode == 8'd0 &&
        inline_requant == 8'd0 &&
        inline_requant_shift == 8'd0 &&
        desc[192 +: 64] == desc[256 +: 64] &&
        desc[16'h88 * 8 +: 64] ==
          desc[16'h80 * 8 +: 64];

      return
        (gemm_ok || accum_ok) &&
        desc[7:0] == 8'h01 &&
        desc[15:8] == 8'h02 &&
        desc[31:16] == 16'd256 &&
        matrix_m != 0 &&
        matrix_n != 0 &&
        matrix_k != 0 &&
        batch_count == 1 &&
        a_dtype == NPU_DTYPE_INT8 &&
        b_dtype == NPU_DTYPE_INT8 &&
        numeric_cfg[5:4] == NPU_DTYPE_INT32 &&
        numeric_cfg[9:8] == 2'd0 &&
        numeric_cfg[11:10] == 2'd0 &&
        numeric_cfg[31:17] == 15'd0 &&
        desc[16'h50 * 8 +: 32] ==
          expected_tail(matrix_m, 32'd8) &&
        desc[16'h54 * 8 +: 32] ==
          expected_tail(matrix_n, 32'd8) &&
        desc[16'h58 * 8 +: 32] ==
          expected_tail(matrix_k, 32'd16) &&
        lda_bytes >= matrix_k &&
        ldb_bytes >= matrix_n &&
        a_pack == 8'd0 &&
        b_pack == 8'd2 &&
        desc[16'h93 * 8 +: 8] == 8'd0 &&
        desc[16'h94 * 8 +: 8] == 8'd0 &&
        desc[16'h95 * 8 +: 8] == 8'd0 &&
        desc[16'h98 * 8 +: 32] == 32'd0 &&
        bias_count == 32'd0 &&
        residual_mode == 8'd0 &&
        desc[16'ha7 * 8 +: 8] == 8'd0 &&
        desc[16'hac * 8 +: 32] == 32'd0 &&
        desc[64 + 20 +: 44] == 44'd0 &&
        desc[128 + 20 +: 44] == 44'd0 &&
        desc[256 + 20 +: 44] == 44'd0 &&
        desc[128 +: 3] == 3'd0 &&
        desc[256 +: 3] == 3'd0 &&
        ldc_bytes[2:0] == 3'd0 &&
        ((opcode != NPU_MATRIX_GEMM_ACCUM &&
          opcode != NPU_MATRIX_GEMM_ACCUM_HOLD) ||
         desc[192 + 20 +: 44] == 44'd0);
    end
  endfunction

  wire choose_outer =
    task_opcode_q == NPU_MATRIX_GEMM_ZERO_LOCAL ||
    task_opcode_q == NPU_MATRIX_GEMM_ACCUM_HOLD ||
    outer_task_eligible(task_opcode_q, task_desc_q);
  wire idle_path = active_path_q == PATH_IDLE;

  assign scalar_task_valid =
    active_path_q == PATH_SCALAR && !child_issued_q;
  assign outer_task_valid =
    active_path_q == PATH_OUTER && !child_issued_q;
  assign task_ready_o = idle_path;

  npu_matrix_scalar_engine u_scalar_engine (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(scalar_task_valid),
    .task_ready_o(scalar_task_ready),
    .opcode_i(task_opcode_q),
    .command_id_i(task_command_id_q),
    .desc_i(task_desc_q),
    .done_valid_o(scalar_done_valid),
    .done_ready_i(done_ready_i && active_path_q == PATH_SCALAR),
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

  npu_matrix_outer_engine u_outer_engine (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(outer_task_valid),
    .task_ready_o(outer_task_ready),
    .opcode_i(task_opcode_q),
    .command_id_i(task_command_id_q),
    .desc_i(task_desc_q),
    .done_valid_o(outer_done_valid),
    .done_ready_i(done_ready_i && active_path_q == PATH_OUTER),
    .done_status_o(outer_done_status),
    .done_fault_addr_o(outer_done_fault_addr),
    .done_progress_o(outer_done_progress),
    .l1_req_valid_o(outer_l1_req_valid),
    .l1_req_ready_i(
      l1_req_ready_i && active_path_q == PATH_OUTER
    ),
    .l1_req_write_o(outer_l1_req_write),
    .l1_req_addr_o(outer_l1_req_addr),
    .l1_req_wdata_o(outer_l1_req_wdata),
    .l1_req_wstrb_o(outer_l1_req_wstrb),
    .l1_rsp_valid_i(
      l1_rsp_valid_i && active_path_q == PATH_OUTER
    ),
    .l1_rsp_ready_o(outer_l1_rsp_ready),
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
      end

      PATH_OUTER: begin
        done_valid_o = outer_done_valid;
        done_status_o = outer_done_status;
        done_fault_addr_o = outer_done_fault_addr;
        done_progress_o = outer_done_progress;
        l1_req_valid_o = outer_l1_req_valid;
        l1_req_write_o = outer_l1_req_write;
        l1_req_addr_o = outer_l1_req_addr;
        l1_req_wdata_o = outer_l1_req_wdata;
        l1_req_wstrb_o = outer_l1_req_wstrb;
        l1_rsp_ready_o = outer_l1_rsp_ready;
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_path_q <= PATH_IDLE;
      child_issued_q <= 1'b0;
      outer_task_count_q <= 32'd0;
    end else begin
      if (idle_path && task_valid_i && task_ready_o) begin
        task_opcode_q <= opcode_i;
        task_command_id_q <= command_id_i;
        task_desc_q <= desc_i;
        active_path_q <= PATH_CLASSIFY;
        child_issued_q <= 1'b0;
      end else if (active_path_q == PATH_CLASSIFY) begin
        if (choose_outer) begin
          active_path_q <= PATH_OUTER;
          outer_task_count_q <= outer_task_count_q + 1'b1;
        end else
          active_path_q <= PATH_SCALAR;
      end else if (
        (active_path_q == PATH_SCALAR &&
         scalar_task_valid && scalar_task_ready) ||
        (active_path_q == PATH_OUTER &&
         outer_task_valid && outer_task_ready)
      ) begin
        child_issued_q <= 1'b1;
      end else if (
        (active_path_q == PATH_SCALAR &&
         scalar_done_valid && done_ready_i) ||
        (active_path_q == PATH_OUTER &&
         outer_done_valid && done_ready_i)
      ) begin
        active_path_q <= PATH_IDLE;
        child_issued_q <= 1'b0;
      end
    end
  end

endmodule
