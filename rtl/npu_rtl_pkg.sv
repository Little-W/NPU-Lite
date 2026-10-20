`timescale 1ns/1ps

package npu_rtl_pkg;

  /* verilator lint_off UNUSEDPARAM */
  localparam int unsigned NPU_DATA_W         = 64;
  localparam int unsigned NPU_GADDR_W        = 48;
  localparam int unsigned NPU_L1_ADDR_W      = 21;
  localparam int unsigned NPU_CMD_W          = 128;
  localparam int unsigned NPU_DESC_W         = 2048;
  localparam int unsigned NPU_DESC_MAX_BYTES = NPU_DESC_W / 8;
  /* verilator lint_on UNUSEDPARAM */

  // 数值诊断旁带：仅在结果退休或错误首次确认时报告，不参与运算握手。
  // 饱和是合法的窄化结果；overflow/invalid_scale 是两类独立的异常。
  typedef struct packed {
    logic [3:0] engine;
    logic [11:0] command_id;
    logic [4:0] saturations;
    logic overflow;
    logic invalid_scale;
  } npu_numeric_event_t;

  typedef enum logic [1:0] {
    NPU_DTYPE_INT4  = 2'd0,
    NPU_DTYPE_INT8  = 2'd1,
    NPU_DTYPE_INT32 = 2'd2,
    NPU_DTYPE_INT16 = 2'd3
  } npu_dtype_e;

  // Zero-filled unused dtype fields share the two-bit INT4 encoding.  Opcode
  // decoders decide whether the corresponding operand is present.
  /* verilator lint_off UNUSEDPARAM */
  localparam logic [1:0] NPU_DTYPE_RESERVED = NPU_DTYPE_INT4;
  /* verilator lint_on UNUSEDPARAM */

  typedef enum logic [3:0] {
    NPU_ENGINE_CONTROL = 4'h0,
    NPU_ENGINE_DMA     = 4'h1,
    NPU_ENGINE_MATRIX  = 4'h2,
    NPU_ENGINE_VECTOR  = 4'h3,
    NPU_ENGINE_COMPLEX = 4'h4
  } npu_engine_e;

  typedef enum logic [7:0] {
    NPU_STATUS_SUCCESS              = 8'h00,
    NPU_STATUS_ILLEGAL_OPCODE       = 8'h01,
    NPU_STATUS_BAD_DESC             = 8'h02,
    NPU_STATUS_BAD_SHAPE            = 8'h03,
    NPU_STATUS_ADDR_FAULT           = 8'h04,
    NPU_STATUS_BUS_DECERR           = 8'h05,
    NPU_STATUS_BUS_SLVERR           = 8'h06,
    NPU_STATUS_DTYPE_UNSUPPORTED    = 8'h07,
    NPU_STATUS_DEPENDENCY_FAILED    = 8'h08,
    NPU_STATUS_TIMEOUT              = 8'h09,
    NPU_STATUS_ABORTED              = 8'h0a,
    NPU_STATUS_L1_ECC_UNCORRECTABLE = 8'h0b,
    NPU_STATUS_NUMERIC_EXCEPTION    = 8'h0c,
    NPU_STATUS_ADDR_OVERLAP         = 8'h0d
  } npu_status_e;

  typedef enum logic [2:0] {
    NPU_MEM_OK       = 3'd0,
    NPU_MEM_ADDR     = 3'd1,
    NPU_MEM_PERM     = 3'd2,
    NPU_MEM_SLVERR   = 3'd3,
    NPU_MEM_DECERR   = 3'd4,
    NPU_MEM_PROTOCOL = 3'd5
  } npu_mem_status_e;

  typedef enum logic [2:0] {
    NPU_L1_OK             = 3'd0,
    NPU_L1_ECC_CORRECTED  = 3'd1,
    NPU_L1_ECC_UNCORRECT  = 3'd2,
    NPU_L1_PROTOCOL_ERROR = 3'd3,
    NPU_L1_ADDR_FAULT     = 3'd4
  } npu_l1_status_e;

  typedef enum logic [2:0] {
    NPU_EVENT_FREE    = 3'd0,
    NPU_EVENT_PENDING = 3'd1,
    NPU_EVENT_SUCCESS = 3'd2,
    NPU_EVENT_ERROR   = 3'd3
  } npu_event_state_e;

  typedef enum logic [3:0] {
    NPU_TASK_FREE        = 4'd0,
    NPU_TASK_WAIT_EVENT  = 4'd2,
    NPU_TASK_READY       = 4'd3,
    NPU_TASK_RUNNING     = 4'd4,
    NPU_TASK_SUCCESS     = 4'd5,
    NPU_TASK_ERROR       = 4'd6
  } npu_task_state_e;

  localparam logic [11:0] NPU_EVENT_NONE = 12'hfff;
  /* verilator lint_off UNUSEDPARAM */
  localparam logic [7:0] NPU_STATUS_NOT_FOUND = 8'h81;

  localparam logic [1:0] NPU_CTL_WAIT  = 2'd1;
  localparam logic [1:0] NPU_CTL_QUERY = 2'd2;
  localparam logic [1:0] NPU_CTL_FENCE = 2'd3;
  /* verilator lint_on UNUSEDPARAM */

  localparam logic [7:0] NPU_OPCODE_NOP              = 8'h00;
  localparam logic [7:0] NPU_OPCODE_EVENT_SIGNAL     = 8'h01;
  localparam logic [7:0] NPU_OPCODE_EVENT_REARM      = 8'h02;
  localparam logic [7:0] NPU_OPCODE_EVENT_JOIN       = 8'h03;
  localparam logic [7:0] NPU_OPCODE_GLOBAL_FENCE     = 8'h04;
  localparam logic [7:0] NPU_OPCODE_SET_WEIGHT_WINDOW = 8'h05;
  localparam logic [7:0] NPU_OPCODE_SET_KV_WINDOW     = 8'h06;
  localparam logic [7:0] NPU_OPCODE_EVENT_REARM_RANGE = 8'h08;
  /* The limit is consumed by npu_lsc; keep it quiet when this package is
   * linted in isolation with only the program sequencer. */
  /* verilator lint_off UNUSEDPARAM */
  localparam logic [31:0] NPU_PROGRAM_CONTEXT_MAX_TOKENS = 32'd262144;
  /* cmd128 field 53 is consumed by npu_program_sequencer and never reaches
   * the command frontend/task scheduler. */
  localparam logic [5:0] NPU_CMD_FIELD_CONTEXT_GUARD = 6'd53;
  localparam logic [23:0] NPU_CONTEXT_PATCH_MAGIC = 24'hc0_25a7;
  localparam logic [23:0] NPU_CONTEXT_LOOP_MAGIC = 24'hc0_25b0;
  localparam logic [7:0] NPU_CONTEXT_META_GUARD_MARKER = 8'h01;
  localparam logic [7:0] NPU_CONTEXT_META_PATCH_MARKER = 8'h02;
  localparam logic [7:0] NPU_CONTEXT_META_LOOP_BEGIN_MARKER = 8'h03;
  localparam logic [7:0] NPU_CONTEXT_META_LOOP_END_MARKER = 8'h04;
  /* A continuation command reuses the most recently materialized tiled
   * GROUP_REQUANT descriptor and replaces only the four tile-local L1 addresses.
   * It remains a Matrix GROUP_REQUANT operation after frontend expansion. */
  localparam logic [5:0] NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE = 6'd54;
  /* Inline first-tile/phase command.  Unlike CONTINUE, this command uses
   * the cached GROUP_REQUANT template with an explicitly selected phase and starts
   * from tile column zero.  The payload remains the four 20-bit L1
   * addresses; timeout_class carries the phase for this Matrix-only ABI. */
  localparam logic [5:0] NPU_CMD_FIELD_GROUP_REQUANT_INLINE = 6'd55;
  /* Compact per-token A8 producer.  The 80-bit payload carries three L1
   * addresses, length and source dtype; the M4TS state still carries the
   * runtime-generated scale and reciprocal. */
  localparam logic [5:0] NPU_CMD_FIELD_DYNAMIC_A8_INLINE = 6'd56;
  localparam logic [7:0] NPU_OPCODE_DMA_COPY_1D      = 8'h20;
  localparam logic [7:0] NPU_OPCODE_DMA_COPY_ND      = 8'h21;
  localparam logic [7:0] NPU_OPCODE_DMA_FILL         = 8'h22;
  localparam logic [7:0] NPU_OPCODE_DMA_TRANSPOSE_2D = 8'h23;
  localparam logic [7:0] NPU_OPCODE_DMA_PACK         = 8'h24;
  localparam logic [7:0] NPU_OPCODE_DMA_SPLIT        = 8'h25;
  localparam logic [7:0] NPU_OPCODE_DMA_GATHER_ND    = 8'h28;
  localparam logic [7:0] NPU_OPCODE_DMA_SCATTER_ND   = 8'h29;
  localparam logic [7:0] NPU_OPCODE_GEMM             = 8'h40;
  localparam logic [7:0] NPU_OPCODE_BMM              = 8'h41;
  localparam logic [7:0] NPU_OPCODE_GEMM_ACCUM       = 8'h42;
  localparam logic [7:0] NPU_OPCODE_GEMM_ZERO        = 8'h43;
  localparam logic [7:0] NPU_OPCODE_GEMM_ZERO_LOCAL  = 8'h44;
  localparam logic [7:0] NPU_OPCODE_GEMM_ACCUM_HOLD  = 8'h45;
  localparam logic [7:0] NPU_OPCODE_DIRECT_GEMM      = 8'h46;
  localparam logic [7:0] NPU_OPCODE_GROUP_REQUANT_GEMM        = 8'h47;
  localparam logic [7:0] NPU_OPCODE_VADD_I           = 8'h60;
  localparam logic [7:0] NPU_OPCODE_VSUB_I           = 8'h61;
  localparam logic [7:0] NPU_OPCODE_VMUL_I           = 8'h62;
  localparam logic [7:0] NPU_OPCODE_VFMA_I           = 8'h63;
  localparam logic [7:0] NPU_OPCODE_VMAX_I           = 8'h64;
  localparam logic [7:0] NPU_OPCODE_VMIN_I           = 8'h65;
  localparam logic [7:0] NPU_OPCODE_VCMP_I           = 8'h66;
  localparam logic [7:0] NPU_OPCODE_VSEL_I           = 8'h67;
  localparam logic [7:0] NPU_OPCODE_VCLAMP_I         = 8'h68;
  localparam logic [7:0] NPU_OPCODE_VRELU_I          = 8'h69;
  localparam logic [7:0] NPU_OPCODE_VACT_I           = 8'h80;
  localparam logic [7:0] NPU_OPCODE_VSOFTMAX_I       = 8'h81;
  localparam logic [7:0] NPU_OPCODE_VNORM_I          = 8'h82;
  localparam logic [7:0] NPU_OPCODE_VROPE_I          = 8'h83;
  localparam logic [7:0] NPU_OPCODE_VSTAT_I          = 8'h84;
  localparam logic [7:0] NPU_OPCODE_I2F_I            = 8'h85;
  localparam logic [7:0] NPU_OPCODE_F2I_I            = 8'h85;
  localparam logic [7:0] NPU_OPCODE_VADD_RESCALE_I   = 8'h86;
  localparam logic [7:0] NPU_OPCODE_VMUL_RESCALE_I   = 8'h87;
  localparam logic [7:0] NPU_OPCODE_REQUANTIZE_I     = 8'h88;
  localparam logic [7:0] NPU_OPCODE_FP32_ADD_I       = 8'h89;
  localparam logic [7:0] NPU_OPCODE_FP32_SUM_I       = 8'h8a;
  localparam logic [7:0] NPU_OPCODE_FP32_MAC_I       = 8'h8b;
  localparam logic [7:0] NPU_OPCODE_FP32_REQUANT_I   = 8'h8c;
  localparam logic [7:0] NPU_OPCODE_ARGMAX_I         = 8'h8d;
  localparam logic [7:0] NPU_OPCODE_FP32_REDUCE_MAC_I = 8'h8e;
  localparam logic [7:0] NPU_OPCODE_MIXED_FMA_I       = 8'h8f;
  localparam logic [7:0] NPU_OPCODE_ONLINE_SOFTMAX_PV_I = 8'h90;
  localparam logic [7:0] NPU_OPCODE_DYNAMIC_A8_I      = 8'h91;
  localparam logic [7:0] NPU_OPCODE_FP32_MUL_SCALE_I = 8'h92;
  /* Keep package-only constants visible to full builds while suppressing
   * isolation-lint noise for the many opcode aliases. */
  /* verilator lint_on UNUSEDPARAM */

  function automatic logic npu_cmd_opcode_valid(
    input logic [5:0] opcode_field
  );
    return opcode_field <= 6'd52 ||
           opcode_field == NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE ||
           opcode_field == NPU_CMD_FIELD_GROUP_REQUANT_INLINE ||
           opcode_field == NPU_CMD_FIELD_DYNAMIC_A8_INLINE;
  endfunction

  function automatic logic [3:0] npu_cmd_engine_from_opcode(
    input logic [5:0] opcode_field
  );
    if (!npu_cmd_opcode_valid(opcode_field))
      return 4'hf;
    if ((opcode_field >= 6'd33 && opcode_field <= 6'd35) ||
        opcode_field == 6'd48 ||
        opcode_field == NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE ||
        opcode_field == NPU_CMD_FIELD_GROUP_REQUANT_INLINE)
      return NPU_ENGINE_MATRIX;
    if (opcode_field == NPU_CMD_FIELD_DYNAMIC_A8_INLINE)
      return NPU_ENGINE_COMPLEX;
    if (opcode_field == 6'd44 || opcode_field == 6'd46 ||
        opcode_field == 6'd52)
      return NPU_ENGINE_CONTROL;
    if (opcode_field == 6'd45)
      return NPU_ENGINE_DMA;
    if (opcode_field <= 6'd4)
      return NPU_ENGINE_CONTROL;
    if (opcode_field <= 6'd11)
      return NPU_ENGINE_DMA;
    if (opcode_field <= 6'd15)
      return NPU_ENGINE_MATRIX;
    if (opcode_field <= 6'd25)
      return NPU_ENGINE_VECTOR;
    return NPU_ENGINE_COMPLEX;
  endfunction

  function automatic logic [7:0] npu_cmd_expanded_opcode(
    input logic [5:0] opcode_field
  );
    if (!npu_cmd_opcode_valid(opcode_field))
      return 8'hff;
    if (opcode_field <= 6'd4)
      return {2'd0, opcode_field};
    if (opcode_field <= 6'd10)
      return NPU_OPCODE_DMA_COPY_1D
           + 8'(opcode_field - 6'd5);
    if (opcode_field == 6'd11)
      return NPU_OPCODE_DMA_GATHER_ND;
    if (opcode_field <= 6'd15)
      return NPU_OPCODE_GEMM
           + 8'(opcode_field - 6'd12);
    if (opcode_field <= 6'd25)
      return NPU_OPCODE_VADD_I
           + 8'(opcode_field - 6'd16);
    unique case (opcode_field)
      6'd26: return NPU_OPCODE_VACT_I;
      6'd27: return NPU_OPCODE_VSOFTMAX_I;
      6'd28: return NPU_OPCODE_VNORM_I;
      6'd29: return NPU_OPCODE_VROPE_I;
      6'd30: return NPU_OPCODE_VSTAT_I;
      6'd31: return NPU_OPCODE_I2F_I;
      6'd32: return NPU_OPCODE_VADD_RESCALE_I;
      6'd33: return NPU_OPCODE_GEMM_ZERO_LOCAL;
      6'd34: return NPU_OPCODE_GEMM_ACCUM_HOLD;
      6'd35: return NPU_OPCODE_DIRECT_GEMM;
      6'd48: return NPU_OPCODE_GROUP_REQUANT_GEMM;
      6'd49: return NPU_OPCODE_ONLINE_SOFTMAX_PV_I;
      6'd50: return NPU_OPCODE_DYNAMIC_A8_I;
      NPU_CMD_FIELD_DYNAMIC_A8_INLINE: return NPU_OPCODE_DYNAMIC_A8_I;
      6'd51: return NPU_OPCODE_FP32_MUL_SCALE_I;
      6'd52: return NPU_OPCODE_EVENT_REARM_RANGE;
      NPU_CMD_FIELD_GROUP_REQUANT_CONTINUE: return NPU_OPCODE_GROUP_REQUANT_GEMM;
      NPU_CMD_FIELD_GROUP_REQUANT_INLINE: return NPU_OPCODE_GROUP_REQUANT_GEMM;
      6'd36: return NPU_OPCODE_VMUL_RESCALE_I;
      6'd37: return NPU_OPCODE_REQUANTIZE_I;
      6'd38: return NPU_OPCODE_FP32_ADD_I;
      6'd39: return NPU_OPCODE_FP32_SUM_I;
      6'd40: return NPU_OPCODE_FP32_MAC_I;
      6'd41: return NPU_OPCODE_FP32_REQUANT_I;
      6'd42: return NPU_OPCODE_ARGMAX_I;
      6'd43: return NPU_OPCODE_FP32_REDUCE_MAC_I;
      6'd47: return NPU_OPCODE_MIXED_FMA_I;
      6'd44: return NPU_OPCODE_SET_WEIGHT_WINDOW;
      6'd45: return NPU_OPCODE_DMA_SCATTER_ND;
      6'd46: return NPU_OPCODE_SET_KV_WINDOW;
      default: return 8'hff;
    endcase
  endfunction

  function automatic logic [11:0] npu_cmd_event_ref(
    input logic [7:0] event_id
  );
    return event_id == 8'hff ? NPU_EVENT_NONE : {4'd0, event_id};
  endfunction

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic [11:0] npu_cmd_command_id(
    input logic [127:0] command
  );
    return {2'd0, command[121:112]};
  endfunction

  function automatic logic [3:0] npu_cmd_engine(
    input logic [127:0] command
  );
    return npu_cmd_engine_from_opcode(command[127:122]);
  endfunction

  function automatic logic [7:0] npu_cmd_opcode(
    input logic [127:0] command
  );
    return npu_cmd_expanded_opcode(command[127:122]);
  endfunction

  function automatic logic [11:0] npu_cmd_wait0(
    input logic [127:0] command
  );
    return npu_cmd_event_ref(command[111:104]);
  endfunction

  function automatic logic [11:0] npu_cmd_wait1(
    input logic [127:0] command
  );
    return npu_cmd_event_ref(command[103:96]);
  endfunction

  function automatic logic [11:0] npu_cmd_signal(
    input logic [127:0] command
  );
    return npu_cmd_event_ref(command[95:88]);
  endfunction

  function automatic logic [11:0] npu_cmd_header_flags(
    input logic [127:0] command
  );
    logic [11:0] flags;
    begin
      flags = 12'd0;
      flags[0] = command[87];
      flags[1] = command[86];
      flags[2] = command[85];
      flags[4] = command[84];
      flags[7:6] = command[83:82];
      return flags;
    end
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  function automatic logic npu_dtype_valid(input logic [1:0] dtype);
    return dtype inside {
      NPU_DTYPE_INT4,
      NPU_DTYPE_INT8,
      NPU_DTYPE_INT32,
      NPU_DTYPE_INT16
    };
  endfunction

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic npu_numeric_cfg_valid(input logic [31:0] cfg);
    logic dtype_fields_valid;
    begin
      dtype_fields_valid =
          npu_dtype_valid(cfg[1:0])
        & npu_dtype_valid(cfg[3:2])
        & npu_dtype_valid(cfg[5:4])
        & npu_dtype_valid(cfg[7:6]);
      // acc_dtype uses its own encoding: zero denotes an INT32 accumulator.
      return dtype_fields_valid & (cfg[9:8] == 2'd0) & (cfg[31:18] == 14'd0);
    end
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  function automatic logic npu_event_ref_valid(input logic [11:0] event_ref);
    return (event_ref == NPU_EVENT_NONE) || (event_ref[7:0] != 8'hff);
  endfunction

  function automatic logic npu_opcode_engine_valid(
    input logic [3:0] engine,
    input logic [7:0] opcode
  );
    begin
      unique case (engine)
        NPU_ENGINE_CONTROL: begin
          return opcode inside {
            NPU_OPCODE_NOP,
            NPU_OPCODE_EVENT_SIGNAL,
            NPU_OPCODE_EVENT_REARM,
            NPU_OPCODE_EVENT_JOIN,
            NPU_OPCODE_GLOBAL_FENCE,
            NPU_OPCODE_SET_WEIGHT_WINDOW,
            NPU_OPCODE_SET_KV_WINDOW,
            NPU_OPCODE_EVENT_REARM_RANGE
          };
        end
        NPU_ENGINE_DMA: begin
          return opcode inside {
            NPU_OPCODE_DMA_COPY_1D,
            NPU_OPCODE_DMA_COPY_ND,
            NPU_OPCODE_DMA_FILL,
            NPU_OPCODE_DMA_TRANSPOSE_2D,
            NPU_OPCODE_DMA_PACK,
            NPU_OPCODE_DMA_SPLIT,
            NPU_OPCODE_DMA_GATHER_ND,
            NPU_OPCODE_DMA_SCATTER_ND
          };
        end
        NPU_ENGINE_MATRIX: begin
          return opcode inside {
            NPU_OPCODE_GEMM,
            NPU_OPCODE_BMM,
            NPU_OPCODE_GEMM_ACCUM,
            NPU_OPCODE_GEMM_ZERO,
            NPU_OPCODE_GEMM_ZERO_LOCAL,
            NPU_OPCODE_GEMM_ACCUM_HOLD,
            NPU_OPCODE_DIRECT_GEMM,
            NPU_OPCODE_GROUP_REQUANT_GEMM
          };
        end
        NPU_ENGINE_VECTOR: begin
          return opcode inside {
            NPU_OPCODE_VADD_I,
            NPU_OPCODE_VSUB_I,
            NPU_OPCODE_VMUL_I,
            NPU_OPCODE_VFMA_I,
            NPU_OPCODE_VMAX_I,
            NPU_OPCODE_VMIN_I,
            NPU_OPCODE_VCMP_I,
            NPU_OPCODE_VSEL_I,
            NPU_OPCODE_VCLAMP_I,
            NPU_OPCODE_VRELU_I
          };
        end
        NPU_ENGINE_COMPLEX: begin
          return opcode inside {
            NPU_OPCODE_VACT_I,
            NPU_OPCODE_VSOFTMAX_I,
            NPU_OPCODE_VNORM_I,
            NPU_OPCODE_VROPE_I,
            NPU_OPCODE_VSTAT_I,
            NPU_OPCODE_I2F_I,
            NPU_OPCODE_VADD_RESCALE_I,
            NPU_OPCODE_VMUL_RESCALE_I,
            NPU_OPCODE_REQUANTIZE_I,
            NPU_OPCODE_FP32_ADD_I,
            NPU_OPCODE_FP32_SUM_I,
            NPU_OPCODE_FP32_MAC_I,
            NPU_OPCODE_FP32_REQUANT_I,
            NPU_OPCODE_MIXED_FMA_I,
            NPU_OPCODE_ONLINE_SOFTMAX_PV_I,
            NPU_OPCODE_DYNAMIC_A8_I,
            NPU_OPCODE_FP32_MUL_SCALE_I
          };
        end
        default: return 1'b0;
      endcase
    end
  endfunction

  function automatic logic [15:0] npu_desc_bytes_for_engine(input logic [3:0] engine);
    unique case (engine)
      NPU_ENGINE_CONTROL: return 16'd64;
      NPU_ENGINE_VECTOR:  return 16'd192;
      NPU_ENGINE_DMA,
      NPU_ENGINE_MATRIX,
      NPU_ENGINE_COMPLEX: return 16'd256;
      default:            return 16'd0;
    endcase
  endfunction

  function automatic logic [7:0] npu_mem_to_task_status(input logic [2:0] status);
    unique case (status)
      NPU_MEM_OK:       return NPU_STATUS_SUCCESS;
      NPU_MEM_ADDR,
      NPU_MEM_PERM:     return NPU_STATUS_ADDR_FAULT;
      NPU_MEM_SLVERR:   return NPU_STATUS_BUS_SLVERR;
      NPU_MEM_DECERR:   return NPU_STATUS_BUS_DECERR;
      default:          return NPU_STATUS_BAD_DESC;
    endcase
  endfunction

endpackage
