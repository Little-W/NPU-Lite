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
  logic [31:0] multi_dtype_outer_task_count_q;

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

  wire choose_outer =
    multi_dtype_outer_task_supported;
  wire idle_path = active_path_q == PATH_IDLE;

  assign scalar_task_valid =
    active_path_q == PATH_SCALAR && !child_issued_q;
  assign multi_dtype_outer_task_valid =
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

  npu_matrix_multi_dtype_outer_engine u_multi_dtype_outer_engine (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(multi_dtype_outer_task_valid),
    .task_ready_o(multi_dtype_outer_task_ready),
    .opcode_i(task_opcode_q),
    .command_id_i(task_command_id_q),
    .desc_i(task_desc_q),
    .task_supported_o(multi_dtype_outer_task_supported),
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
          multi_dtype_outer_task_count_q <=
            multi_dtype_outer_task_count_q + 1'b1;
        end else
          active_path_q <= PATH_SCALAR;
      end else if (
        (active_path_q == PATH_SCALAR &&
         scalar_task_valid && scalar_task_ready) ||
        (active_path_q == PATH_OUTER &&
         multi_dtype_outer_task_valid &&
         multi_dtype_outer_task_ready)
      ) begin
        child_issued_q <= 1'b1;
      end else if (
        (active_path_q == PATH_SCALAR &&
         scalar_done_valid && done_ready_i) ||
        (active_path_q == PATH_OUTER &&
         multi_dtype_outer_done_valid && done_ready_i)
      ) begin
        active_path_q <= PATH_IDLE;
        child_issued_q <= 1'b0;
      end
    end
  end

endmodule
