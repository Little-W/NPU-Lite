module npu_matrix_context_dispatch (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          protocol_error_clear_i,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    task_opcode_i,
  input  logic [11:0]   task_command_id_i,

  output logic          context0_task_valid_o,
  input  logic          context0_task_ready_i,
  output logic          context1_task_valid_o,
  input  logic          context1_task_ready_i,
  input  logic          outer_task_supported_i,
  input  logic          outer_local_psum_valid_i,

  input  logic          context0_done_valid_i,
  output logic          context0_done_ready_o,
  input  logic [7:0]    context0_done_status_i,
  input  logic [47:0]   context0_done_fault_addr_i,
  input  logic [63:0]   context0_done_progress_i,

  input  logic          context1_done_valid_i,
  output logic          context1_done_ready_o,
  input  logic [7:0]    context1_done_status_i,
  input  logic [47:0]   context1_done_fault_addr_i,
  input  logic [63:0]   context1_done_progress_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [11:0]   done_command_id_o,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          task_accept_valid_o,
  output logic          task_accept_context_o,
  output logic [1:0]    context_active_o,
  output logic [11:0]   context0_command_id_o,
  output logic [11:0]   context1_command_id_o,
  output logic          protocol_error_o
);

  import npu_engine_pkg::*;

  localparam logic CONTEXT0 = 1'b0;
  localparam logic CONTEXT1 = 1'b1;

  logic context0_active_q;
  logic context1_active_q;
  logic [11:0] context0_command_id_q;
  logic [11:0] context1_command_id_q;
  logic next_task_context_q;
  logic next_done_context_q;

  logic task_grant_valid;
  logic task_grant_context;
  logic done_grant_valid;
  logic done_grant_context;
  logic context0_task_accept;
  logic context1_task_accept;
  logic context0_done_accept;
  logic context1_done_accept;

  wire outer_required =
    task_opcode_i == NPU_MATRIX_GEMM_ZERO_LOCAL ||
    task_opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD ||
    (
      task_opcode_i == NPU_MATRIX_GEMM_ACCUM &&
      (
        outer_task_supported_i ||
        outer_local_psum_valid_i
      )
    );
  wire outer_eligible =
    outer_required ||
    (
      task_opcode_i == NPU_MATRIX_GEMM &&
      outer_task_supported_i &&
      !outer_local_psum_valid_i
    );
  wire scalar_eligible = !outer_required;

  always_comb begin
    task_grant_valid = 1'b0;
    task_grant_context = next_task_context_q;

    if (outer_required) begin
      if (!context0_active_q && context0_task_ready_i) begin
        task_grant_valid = 1'b1;
        task_grant_context = CONTEXT0;
      end
    end else if (
      outer_eligible && scalar_eligible &&
      !context0_active_q && context0_task_ready_i &&
      !context1_active_q && context1_task_ready_i
    ) begin
      task_grant_valid = 1'b1;
      task_grant_context = next_task_context_q;
    end else if (
      outer_eligible &&
      !context0_active_q && context0_task_ready_i
    ) begin
      task_grant_valid = 1'b1;
      task_grant_context = CONTEXT0;
    end else if (
      scalar_eligible &&
      !context1_active_q && context1_task_ready_i
    ) begin
      task_grant_valid = 1'b1;
      task_grant_context = CONTEXT1;
    end
  end

  assign task_ready_o = task_grant_valid;
  assign context0_task_valid_o =
    task_valid_i && task_grant_valid &&
    task_grant_context == CONTEXT0;
  assign context1_task_valid_o =
    task_valid_i && task_grant_valid &&
    task_grant_context == CONTEXT1;
  assign context0_task_accept =
    context0_task_valid_o && context0_task_ready_i;
  assign context1_task_accept =
    context1_task_valid_o && context1_task_ready_i;
  assign task_accept_valid_o =
    context0_task_accept || context1_task_accept;
  assign task_accept_context_o =
    context1_task_accept ? CONTEXT1 : CONTEXT0;

  always_comb begin
    done_grant_valid = 1'b0;
    done_grant_context = next_done_context_q;

    if (context0_done_valid_i && context1_done_valid_i) begin
      done_grant_valid = 1'b1;
      done_grant_context = next_done_context_q;
    end else if (context0_done_valid_i) begin
      done_grant_valid = 1'b1;
      done_grant_context = CONTEXT0;
    end else if (context1_done_valid_i) begin
      done_grant_valid = 1'b1;
      done_grant_context = CONTEXT1;
    end
  end

  always_comb begin
    done_valid_o = done_grant_valid;
    done_command_id_o = 12'd0;
    done_status_o = NPU_STATUS_BAD_DESC;
    done_fault_addr_o = 48'd0;
    done_progress_o = 64'd0;
    context0_done_ready_o = 1'b0;
    context1_done_ready_o = 1'b0;

    if (done_grant_valid && done_grant_context == CONTEXT0) begin
      done_command_id_o = context0_command_id_q;
      done_status_o = context0_done_status_i;
      done_fault_addr_o = context0_done_fault_addr_i;
      done_progress_o = context0_done_progress_i;
      context0_done_ready_o = done_ready_i;
    end else if (done_grant_valid) begin
      done_command_id_o = context1_command_id_q;
      done_status_o = context1_done_status_i;
      done_fault_addr_o = context1_done_fault_addr_i;
      done_progress_o = context1_done_progress_i;
      context1_done_ready_o = done_ready_i;
    end
  end

  assign context0_done_accept =
    context0_done_valid_i && context0_done_ready_o;
  assign context1_done_accept =
    context1_done_valid_i && context1_done_ready_o;
  assign context_active_o = {
    context1_active_q,
    context0_active_q
  };
  assign context0_command_id_o = context0_command_id_q;
  assign context1_command_id_o = context1_command_id_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      context0_active_q <= 1'b0;
      context1_active_q <= 1'b0;
      context0_command_id_q <= 12'd0;
      context1_command_id_q <= 12'd0;
      next_task_context_q <= CONTEXT0;
      next_done_context_q <= CONTEXT0;
      protocol_error_o <= 1'b0;
    end else begin
      if (context0_task_accept) begin
        context0_active_q <= 1'b1;
        context0_command_id_q <= task_command_id_i;
        next_task_context_q <= CONTEXT1;
      end else if (context0_done_accept) begin
        context0_active_q <= 1'b0;
      end

      if (context1_task_accept) begin
        context1_active_q <= 1'b1;
        context1_command_id_q <= task_command_id_i;
        next_task_context_q <= CONTEXT0;
      end else if (context1_done_accept) begin
        context1_active_q <= 1'b0;
      end

      if (context0_done_accept) begin
        next_done_context_q <= CONTEXT1;
      end else if (context1_done_accept) begin
        next_done_context_q <= CONTEXT0;
      end

      if (protocol_error_clear_i)
        protocol_error_o <= 1'b0;
      if (
        (context0_done_valid_i && !context0_active_q) ||
        (context1_done_valid_i && !context1_active_q) ||
        (context0_task_accept && context0_active_q) ||
        (context1_task_accept && context1_active_q)
      )
        protocol_error_o <= 1'b1;
    end
  end

endmodule
