/*
 * Descriptor-only MQR4 phase dispatcher.
 *
 * The controller deliberately owns opcode 0x47 instead of forwarding it to
 * DIRECT_GEMM.  The arithmetic/data mover is added phase by phase: PREP must
 * generate one row's A8 state, ACCUM writes tile raw values, REDUCE consumes
 * every summary, and FINAL performs one row-wide RNE.  Until those datapath
 * states are wired, a syntactically valid descriptor is accepted and returns
 * DTYPE_UNSUPPORTED after its phase has been latched.  This fail-closed status
 * prevents software from treating the skeleton as a completed MQR4 result.
 */
module npu_matrix_mqr4_controller (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          task_supported_o,
  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o
);
  import npu_engine_pkg::*;

  typedef enum logic [1:0] {
    ST_IDLE,
    ST_DISPATCH,
    ST_DONE
  } state_t;

  state_t state_q;
  logic desc_valid;
  logic [1:0] desc_phase;
  logic [31:0] desc_tile_base;
  logic [31:0] desc_tile_cols;
  logic [1:0] phase_q;
  logic [63:0] progress_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;

  /* verilator lint_off PINCONNECTEMPTY */
  npu_matrix_mqr4_desc_decode u_desc_decode (
    .desc_i(desc_i),
    .valid_o(desc_valid),
    .v2_o(),
    .phase_o(desc_phase),
    .first_o(),
    .last_o(),
    .rows_o(),
    .n_o(),
    .k_o(),
    .tile_base_o(desc_tile_base),
    .tile_cols_o(desc_tile_cols),
    .total_tiles_o(),
    .source_addr_o(),
    .weights_addr_o(),
    .profile_addr_o(),
    .output_addr_o(),
    .activation_addr_o(),
    .wide_addr_o(),
    .common_shift_addr_o(),
    .bias_addr_o(),
    .output_scale_addr_o(),
    .state_addr_o(),
    .summary_addr_o(),
    .source_bytes_o(),
    .weights_bytes_o(),
    .profile_bytes_o(),
    .output_bytes_o(),
    .activation_bytes_o(),
    .wide_bytes_o(),
    .state_bytes_o(),
    .summary_bytes_o(),
    .summary_stride_o()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  wire task_fire = task_valid_i && task_ready_o;
  wire unused_command_id = ^command_id_i;

  assign task_supported_o = opcode_i == NPU_MATRIX_MQR4_GEMM;
  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      phase_q <= 2'd0;
      progress_q <= 64'd0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
    end else begin
      case (state_q)
        ST_IDLE: begin
          if (task_fire) begin
            progress_q <= 64'd0;
            fault_addr_q <= 48'd0;
            if (!task_supported_o || !desc_valid) begin
              status_q <= NPU_STATUS_BAD_DESC;
              state_q <= ST_DONE;
            end else begin
              phase_q <= desc_phase;
              progress_q <= {32'd0, desc_tile_base} + {32'd0, desc_tile_cols};
              state_q <= ST_DISPATCH;
            end
          end
        end

        ST_DISPATCH: begin
          /*
           * Reserve an explicit state per externally visible phase.  Each
           * branch will be replaced by its data-path sequence, not a Direct
           * controller call, so MQR4 cannot silently narrow to per-group RNE.
           */
          case (phase_q)
            2'd0, 2'd1, 2'd2, 2'd3:
              status_q <= NPU_STATUS_DTYPE_UNSUPPORTED;
            default:
              status_q <= NPU_STATUS_BAD_DESC;
          endcase
          state_q <= ST_DONE;
        end

        ST_DONE: begin
          if (done_ready_i)
            state_q <= ST_IDLE;
        end

        default: state_q <= ST_IDLE;
      endcase
    end
  end
endmodule
