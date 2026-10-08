module npu_inline_desc_decode (
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic [127:0]  cmd_i,
  /* verilator lint_on UNUSEDSIGNAL */
  input  logic [47:0]   input_base_i,
  input  logic [47:0]   weight_base_i,
  input  logic [47:0]   work_base_i,
  input  logic [47:0]   output_base_i,
  input  logic [47:0]   kv_base_i,
  input  logic [19:0]   param_l1_base_i,
  output logic           valid_o,
  output logic [3:0]     engine_o,
  output logic [7:0]     opcode_o,
  output logic [2047:0] desc_flat_o
);
  import npu_rtl_pkg::*;

  logic [5:0]  command_opcode_full;
  logic [5:0]  command_opcode;
  logic [79:0] payload;
  logic [1:0]  header_dtype;
  logic [27:0] src_aref;
  logic [27:0] dst_aref;
  logic [63:0] src_addr;
  logic [63:0] dst_addr;
  logic [31:0] count;
  logic [31:0] rows;
  logic [31:0] length;
  logic [31:0] row_bytes_src;
  logic [31:0] row_bytes_dst;
  logic [9:0] transpose_src_stride;
  logic [17:0] transpose_src_span;
  logic [31:0] numeric_cfg;
  logic [1:0]  src_dtype;
  logic [1:0]  src1_dtype;
  logic [1:0]  src2_dtype;
  logic [1:0]  dst_dtype;
  logic [6:0]  matrix_m;
  logic [6:0]  matrix_n;
  logic [6:0]  matrix_k;
  logic [6:0]  batch_count;
  logic [1:0]  matrix_src_dtype;
  logic [1:0]  matrix_src1_dtype;
  logic [1:0]  matrix_dst_dtype;
  logic [6:0]  matrix_m_tail;
  logic [6:0]  matrix_n_tail;
  logic [6:0]  matrix_k_tail;
  logic [8:0]  matrix_a_row_bytes;
  logic [8:0]  matrix_b_row_bytes;
  logic [8:0]  matrix_c_row_bytes;
  logic [15:0] matrix_a_total_bytes;
  logic [15:0] matrix_c_total_bytes;
  logic [2:0]  matrix_k_tile_count;
  logic [3:0]  matrix_n_tile_count;
  logic [5:0]  matrix_b_tile_count;
  logic [14:0] matrix_b_total_bytes;
  logic [12:0] matrix_mk_elements;
  logic [12:0] matrix_mn_elements;
  logic [14:0] matrix_acc_total_bytes;
  logic [31:0] matrix_flags;
  logic [31:0] vector_flags;
  logic [7:0]  broadcast_mode;
  logic [31:0] function_mode;
  logic [31:0] mask_mode;
  logic [63:0] aux_addr;
  logic [63:0] beta_addr;
  logic [31:0] direct_m;
  logic [31:0] direct_n;
  logic [31:0] direct_k;
  logic [31:0] direct_group_count;
  logic [9:0]  direct_requant_profile;
  logic [20:0] direct_requant_addr;
  // Only a legal K >= 256, K <= 4864 and K%128==0 may reach
  // the AWQ profile-range check. K's encoded maximum is 16384;
  // floor(K/128)-1 therefore fits seven bits on every valid path.
  // Keep the invalid K checks independent rather than propagating a
  // 32-bit underflow/multiply through the final admission predicate.
  wire [6:0] direct_awq_tail_groups = direct_k[13:7] - 7'd1;
  wire [8:0] direct_awq_profile_span = direct_ultra_compact_requant
      ? {2'd0, direct_awq_tail_groups}
      : direct_compact_requant
          ? {1'd0, direct_awq_tail_groups, 1'b0}
          : ({2'd0, direct_awq_tail_groups} +
             {1'd0, direct_awq_tail_groups, 1'b0});
  wire [10:0] direct_awq_profile_end =
      {1'b0, direct_requant_profile} + {2'd0, direct_awq_profile_span};
  wire         direct_compact_requant = cmd_i[3] && cmd_i[5] &&
    ({cmd_i[37:36], cmd_i[31:30], cmd_i[11:6]} != 10'd0);
  wire         direct_ultra_compact_requant = direct_compact_requant &&
    direct_requant_profile[8];
  logic [8:0]  gather_block_count;
  logic [12:0] gather_block_bytes;
  logic [20:0] gather_total_bytes;
  logic [20:0] gather_index_end;
  logic [20:0] gather_dst_end;

  function automatic logic [2:0] dtype_bytes_value(
    input logic [1:0] dtype
  );
    unique case (dtype)
      NPU_DTYPE_INT8:  return 3'd1;
      NPU_DTYPE_INT16: return 3'd2;
      NPU_DTYPE_INT32: return 3'd4;
      default:         return 3'd1;
    endcase
  endfunction

  function automatic logic [2:0] dtype_rank(
    input logic [1:0] dtype
  );
    unique case (dtype)
      NPU_DTYPE_INT8:  return 3'd1;
      NPU_DTYPE_INT16: return 3'd2;
      NPU_DTYPE_INT32: return 3'd3;
      default:         return 3'd0;
    endcase
  endfunction

  function automatic logic matrix_mul_input_dtype_valid(
    input logic [1:0] dtype
  );
    return dtype == NPU_DTYPE_INT8 || dtype == NPU_DTYPE_INT16;
  endfunction

  function automatic logic vector_mul_input_dtype_valid(
    input logic [1:0] dtype
  );
    return dtype == NPU_DTYPE_INT4 ||
           dtype == NPU_DTYPE_INT8 || dtype == NPU_DTYPE_INT16;
  endfunction

  function automatic logic [31:0] storage_bytes(
    input logic [31:0] elements,
    input logic [1:0] dtype
  );
    unique case (dtype)
      NPU_DTYPE_INT4:  return (elements + 1'b1) >> 1;
      NPU_DTYPE_INT8:  return elements;
      NPU_DTYPE_INT16: return elements << 1;
      NPU_DTYPE_INT32: return elements << 2;
      default:         return elements;
    endcase
  endfunction

  function automatic logic [7:0] matrix_pack_a(
    input logic [1:0] dtype
  );
    unique case (dtype)
      NPU_DTYPE_INT8:  return 8'd0;
      NPU_DTYPE_INT16: return 8'd5;
      NPU_DTYPE_INT32: return 8'd4;
      default:         return 8'd0;
    endcase
  endfunction

  function automatic logic [7:0] matrix_pack_b_tiled(
    input logic [1:0] dtype
  );
    unique case (dtype)
      NPU_DTYPE_INT8:  return 8'd2;
      NPU_DTYPE_INT16: return 8'd6;
      NPU_DTYPE_INT32: return 8'd4;
      default:         return 8'd0;
    endcase
  endfunction

  function automatic logic [7:0] matrix_pack_c(
    input logic [1:0] dtype
  );
    unique case (dtype)
      NPU_DTYPE_INT8:  return 8'd0;
      NPU_DTYPE_INT16: return 8'd5;
      NPU_DTYPE_INT32: return 8'd4;
      default:         return 8'd0;
    endcase
  endfunction

  function automatic logic [31:0] broadcast_row_bytes(
    input logic [31:0] columns,
    input logic [1:0] dtype,
    input logic [1:0] mode
  );
    unique case (mode)
      2'd0: return storage_bytes(columns, dtype);
      2'd2: return {29'd0, dtype_bytes_value(dtype)};
      default: return 32'd0;
    endcase
  endfunction

  function automatic logic [31:0] fp32_pow2(
    input logic [3:0] exponent
  );
    unique case (exponent)
      4'h0: return 32'h3f80_0000;
      4'h1: return 32'h4000_0000;
      4'h2: return 32'h4080_0000;
      4'h3: return 32'h4100_0000;
      4'h4: return 32'h4180_0000;
      4'h5: return 32'h4200_0000;
      4'h6: return 32'h4280_0000;
      4'h7: return 32'h4300_0000;
      4'h8: return 32'h3b80_0000;
      4'h9: return 32'h3c00_0000;
      4'ha: return 32'h3c80_0000;
      4'hb: return 32'h3d00_0000;
      4'hc: return 32'h3d80_0000;
      4'hd: return 32'h3e00_0000;
      4'he: return 32'h3e80_0000;
      default: return 32'h3f00_0000;
    endcase
  endfunction

  function automatic logic [31:0] epsilon_bits(
    input logic [1:0] profile
  );
    unique case (profile)
      2'd0: return 32'h3727_c5ac;
      2'd1: return 32'h3586_37bd;
      2'd2: return 32'h3a83_126f;
      default: return 32'h38d1_b717;
    endcase
  endfunction

  function automatic logic [63:0] lref14_addr(
    input logic [13:0] reference
  );
    return {44'd0, reference, 6'd0};
  endfunction

  function automatic logic [63:0] lref12_addr(
    input logic [11:0] reference
  );
    return {46'd0, reference, 6'd0};
  endfunction

  function automatic logic [63:0] lref16_addr(
    input logic [15:0] reference
  );
    return {44'd0, reference, 4'd0};
  endfunction

  function automatic logic [47:0] aref_base(
    input logic [2:0] base_select
  );
    unique case (base_select)
      3'd0: return 48'd0;
      3'd1: return input_base_i;
      3'd2: return weight_base_i;
      3'd3: return work_base_i;
      3'd4: return output_base_i;
      3'd5: return kv_base_i;
      default: return 48'd0;
    endcase
  endfunction

  function automatic logic aref_valid(input logic [27:0] reference);
    /* verilator lint_off UNUSEDSIGNAL */
    logic [48:0] address_sum;
    /* verilator lint_on UNUSEDSIGNAL */
    begin
      address_sum =
        {1'b0, aref_base(reference[26:24])} +
        {25'd0, reference[23:0]};
      if (!reference[27])
        return (reference[26:24] == 3'd0) &&
               (reference[23:21] == 3'd0);
      return (reference[26:24] <= 3'd5) && !address_sum[48];
    end
  endfunction

  function automatic logic [63:0] aref_addr(input logic [27:0] reference);
    logic [47:0] address_sum;
    begin
      if (!reference[27])
        return {43'd0, reference[20:0]};
      address_sum =
        aref_base(reference[26:24]) +
        {24'd0, reference[23:0]};
      return {16'd0, address_sum};
    end
  endfunction

  always_comb begin
    direct_m = {28'd0, cmd_i[35:32]} + 1'b1;
    direct_n = {28'd0, cmd_i[29:26]} + 1'b1;
    direct_k = {18'd0, cmd_i[25:12]} + 1'b1;
    direct_requant_profile =
      {cmd_i[37:36], cmd_i[31:30], cmd_i[11:6]};
    direct_requant_addr = {1'b0, param_l1_base_i} +
      {5'd0, direct_requant_profile, 6'd0};
    unique case (cmd_i[81:80])
      NPU_DTYPE_INT4:
        direct_group_count = (direct_k + 32'd15) >> 4;
      NPU_DTYPE_INT8:
        direct_group_count = cmd_i[3]
          ? (direct_k + 32'd7) >> 3
          : (direct_k + 32'd3) >> 2;
      default:
        direct_group_count = direct_k;
    endcase

    gather_block_count = {1'b0, cmd_i[19:12]} + 9'd1;
    gather_block_bytes = {1'b0, cmd_i[11:0]} + 13'd1;
    gather_total_bytes = gather_block_count * gather_block_bytes;
    gather_index_end =
      {1'b0, cmd_i[51:36], 4'd0} + {10'd0, gather_block_count, 2'd0};
    gather_dst_end =
      {1'b0, cmd_i[35:20], 4'd0} + gather_total_bytes;

    matrix_src_dtype = cmd_i[81:80];
    if (cmd_i[127:122] == 6'd13) begin
      batch_count = {1'b0, cmd_i[37:32]} + 7'd1;
      matrix_m = {1'b0, cmd_i[31:26]} + 7'd1;
      matrix_n = {1'b0, cmd_i[25:20]} + 7'd1;
      matrix_k = {1'b0, cmd_i[19:14]} + 7'd1;
      matrix_src1_dtype = cmd_i[81:80];
      matrix_dst_dtype = cmd_i[12:11];
    end else begin
      batch_count = 7'd1;
      matrix_m = {1'b0, cmd_i[25:20]} + 7'd1;
      matrix_n = {1'b0, cmd_i[19:14]} + 7'd1;
      matrix_k = {1'b0, cmd_i[13:8]} + 7'd1;
      matrix_src1_dtype = cmd_i[81:80];
      matrix_dst_dtype = cmd_i[6:5];
    end

    matrix_m_tail =
      matrix_m[2:0] == 3'd0
        ? 7'd8 : {4'd0, matrix_m[2:0]};
    matrix_n_tail =
      matrix_n[2:0] == 3'd0
        ? 7'd8 : {4'd0, matrix_n[2:0]};
    matrix_k_tail =
      matrix_k[3:0] == 4'd0
        ? 7'd16 : {3'd0, matrix_k[3:0]};

    unique case (matrix_src_dtype)
      NPU_DTYPE_INT8:
        matrix_a_row_bytes = {2'd0, matrix_k};
      NPU_DTYPE_INT16:
        matrix_a_row_bytes = {1'd0, matrix_k, 1'b0};
      default:
        matrix_a_row_bytes = {matrix_k, 2'b0};
    endcase

    unique case (matrix_src1_dtype)
      NPU_DTYPE_INT8:
        matrix_b_row_bytes = {2'd0, matrix_n};
      NPU_DTYPE_INT16:
        matrix_b_row_bytes = {1'd0, matrix_n, 1'b0};
      default:
        matrix_b_row_bytes = {matrix_n, 2'b0};
    endcase

    unique case (matrix_dst_dtype)
      NPU_DTYPE_INT8:
        matrix_c_row_bytes = {2'd0, matrix_n};
      NPU_DTYPE_INT16:
        matrix_c_row_bytes = {1'd0, matrix_n, 1'b0};
      default:
        matrix_c_row_bytes = {matrix_n, 2'b0};
    endcase

    matrix_mk_elements = matrix_m * matrix_k;
    matrix_mn_elements = matrix_m * matrix_n;
    unique case (matrix_src_dtype)
      NPU_DTYPE_INT8:
        matrix_a_total_bytes = {3'd0, matrix_mk_elements};
      NPU_DTYPE_INT16:
        matrix_a_total_bytes = {2'd0, matrix_mk_elements, 1'b0};
      default:
        matrix_a_total_bytes = {1'd0, matrix_mk_elements, 2'b0};
    endcase
    unique case (matrix_dst_dtype)
      NPU_DTYPE_INT8:
        matrix_c_total_bytes = {3'd0, matrix_mn_elements};
      NPU_DTYPE_INT16:
        matrix_c_total_bytes = {2'd0, matrix_mn_elements, 1'b0};
      default:
        matrix_c_total_bytes = {1'd0, matrix_mn_elements, 2'b0};
    endcase
    matrix_k_tile_count =
      matrix_k[6:4] + {2'd0, |matrix_k[3:0]};
    matrix_n_tile_count =
      matrix_n[6:3] + {3'd0, |matrix_n[2:0]};
    unique case (matrix_k_tile_count)
      3'd1:
        matrix_b_tile_count = {2'd0, matrix_n_tile_count};
      3'd2:
        matrix_b_tile_count = {1'd0, matrix_n_tile_count, 1'b0};
      3'd3:
        matrix_b_tile_count =
          {2'd0, matrix_n_tile_count} +
          {1'd0, matrix_n_tile_count, 1'b0};
      default:
        matrix_b_tile_count = {matrix_n_tile_count, 2'b0};
    endcase
    unique case (matrix_src1_dtype)
      NPU_DTYPE_INT8:
        matrix_b_total_bytes =
          {2'd0, matrix_b_tile_count, 7'd0};
      NPU_DTYPE_INT16:
        matrix_b_total_bytes =
          {1'd0, matrix_b_tile_count, 8'd0};
      default:
        matrix_b_total_bytes =
          {matrix_b_tile_count, 9'd0};
    endcase
    matrix_acc_total_bytes = {matrix_mn_elements, 2'b0};
  end

  always_comb begin
    command_opcode_full = cmd_i[127:122];
    command_opcode = command_opcode_full;
    payload = cmd_i[79:0];
    header_dtype = cmd_i[81:80];
    engine_o = npu_cmd_engine_from_opcode(command_opcode_full);
    opcode_o = npu_cmd_expanded_opcode(command_opcode_full);
    valid_o = npu_cmd_opcode_valid(command_opcode_full);
    desc_flat_o = 2048'd0;

    src_aref = payload[79:52];
    dst_aref = payload[51:24];
    src_addr = aref_addr(src_aref);
    dst_addr = aref_addr(dst_aref);
    count = {12'd0, payload[23:4]};
    rows = {24'd0, payload[23:16]};
    length = {24'd0, payload[15:8]};
    row_bytes_src = 32'd0;
    row_bytes_dst = 32'd0;
    transpose_src_stride = 10'd0;
    transpose_src_span = 18'd0;
    numeric_cfg = 32'd0;
    src_dtype = header_dtype;
    src1_dtype = header_dtype;
    src2_dtype = header_dtype;
    dst_dtype = header_dtype;
    matrix_flags = 32'd0;
    vector_flags = 32'd0;
    broadcast_mode = 8'd0;
    function_mode = 32'd0;
    mask_mode = 32'd0;
    aux_addr = 64'd0;
    beta_addr = 64'd0;

    desc_flat_o[7:0] = 8'h01;
    desc_flat_o[15:8] = {4'd0, engine_o};
    desc_flat_o[31:16] = npu_desc_bytes_for_engine(engine_o);
    desc_flat_o[511:480] = {22'd0, cmd_i[121:112]};

    unique case (command_opcode)
      /* MQR4 needs FP32 source, generated A8 codes, a profile and 128-bit
       * wide scratch bindings.  Those six memory regions cannot be encoded
       * in cmd128, so opcode 48 is intentionally accepted only through the
       * descriptor submission path.  Keep this explicit rather than relying
       * on the default branch: npu_cmd_opcode_valid() recognizes 48 so the
       * scheduler can carry its external descriptor. */
      6'd48, 6'd50, NPU_CMD_FIELD_MQR4_CONTINUE,
      NPU_CMD_FIELD_MQR4_INLINE: begin
        /* MQR4 and Dynamic-A8 require external descriptors: the former has
         * six regions and Dynamic-A8 has src/clip/A8/state bindings.  The
         * inline form is materialized by the frontend loader from its
         * cached template, so it must not fall through as a normal command. */
        valid_o = 1'b0;
      end
      6'd0, 6'd1, 6'd2, 6'd3, 6'd4, 6'd52: begin
        desc_flat_o[31:16] = 16'd64;
        desc_flat_o[64 +: 64] =
          {52'd0, npu_cmd_event_ref(cmd_i[111:104])};
        desc_flat_o[128 +: 64] =
          {52'd0, npu_cmd_event_ref(cmd_i[103:96])};
        desc_flat_o[256 +: 64] =
          {52'd0, npu_cmd_event_ref(cmd_i[95:88])};
        desc_flat_o[320 +: 64] = {60'd0, payload[79:76]};
        desc_flat_o[39:32] = {7'd0, payload[75]};
        valid_o = valid_o && (payload[74:0] == 75'd0);
        unique case (command_opcode)
          6'd0:
            valid_o = valid_o &&
              (cmd_i[111:88] == 24'hff_ffff) &&
              (payload[79:75] == 5'd0);
          6'd1, 6'd2:
            valid_o = valid_o &&
              (cmd_i[111:96] == 16'hffff) &&
              (cmd_i[95:88] != 8'hff) &&
              (payload[79:75] == 5'd0);
          6'd3:
            valid_o = valid_o &&
              (cmd_i[111:104] != 8'hff) &&
              (cmd_i[103:96] != 8'hff) &&
              (cmd_i[95:88] != 8'hff) &&
              (cmd_i[111:104] != cmd_i[103:96]) &&
              (payload[79:76] == 4'd0);
          6'd52:
            valid_o = valid_o &&
              (cmd_i[111:96] == 16'hffff) &&
              (cmd_i[95:88] != 8'hff) &&
              (payload[79:75] == 5'd0);
          default:
            valid_o = valid_o &&
              (cmd_i[111:96] == 16'hffff) &&
              (payload[79:76] != 4'd0) &&
              !payload[75];
        endcase
      end

      6'd44: begin
        desc_flat_o[31:16] = 16'd64;
        desc_flat_o[320 +: 64] = {60'd0, payload[79:76]};
        valid_o = valid_o &&
          (cmd_i[111:88] == 24'hff_ffff) &&
          (payload[75:0] == 76'd0);
      end

      6'd46: begin
        desc_flat_o[31:16] = 16'd64;
        desc_flat_o[320 +: 64] = {56'd0, payload[79:72]};
        valid_o = valid_o &&
          (cmd_i[111:88] == 24'hff_ffff) &&
          (payload[71:0] == 72'd0);
      end

      6'd5, 6'd6: begin
        dst_dtype = payload[3:2];
        numeric_cfg[1:0] = src_dtype;
        numeric_cfg[3:2] = src_dtype;
        numeric_cfg[5:4] = src_dtype;
        numeric_cfg[7:6] = dst_dtype;
        valid_o = valid_o && aref_valid(src_aref) &&
                  aref_valid(dst_aref) && (count != 0) &&
                  (payload[1:0] == 2'd0) &&
                  (src_dtype != NPU_DTYPE_INT4) &&
                  (dst_dtype != NPU_DTYPE_INT4) &&
                  npu_dtype_valid(src_dtype) &&
                  npu_dtype_valid(dst_dtype);
        desc_flat_o[39:32] = {
          4'd0, dst_aref[27], 2'd0, src_aref[27]
        };
        desc_flat_o[64 +: 64] = src_addr;
        desc_flat_o[256 +: 64] = dst_addr;
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h41 * 8 +: 8] = {7'd0, src_aref[27]};
        desc_flat_o[16'h42 * 8 +: 8] = {7'd0, dst_aref[27]};
        if (dtype_rank(src_dtype) == dtype_rank(dst_dtype))
          desc_flat_o[16'h43 * 8 +: 8] = 8'd0;
        else if (dtype_rank(src_dtype) < dtype_rank(dst_dtype))
          desc_flat_o[16'h43 * 8 +: 8] = 8'd1;
        else
          desc_flat_o[16'h43 * 8 +: 8] = 8'd2;
        desc_flat_o[16'h44 * 8 +: 8] = 8'd255;
        desc_flat_o[16'h45 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h46 * 8] = 1'b0;
        desc_flat_o[16'h47 * 8] = 1'b0;
        desc_flat_o[16'h48 * 8 +: 32] = count;
        desc_flat_o[16'h98 * 8 +: 64] =
          {32'd0, storage_bytes(count, src_dtype)};
        desc_flat_o[16'ha0 * 8 +: 64] =
          {32'd0, storage_bytes(count, dst_dtype)};
      end

      6'd7: begin
        count = {12'd0, payload[51:32]};
        dst_aref = payload[79:52];
        dst_addr = aref_addr(dst_aref);
        numeric_cfg[1:0] = header_dtype;
        numeric_cfg[3:2] = header_dtype;
        numeric_cfg[5:4] = header_dtype;
        numeric_cfg[7:6] = header_dtype;
        valid_o = valid_o && aref_valid(dst_aref) && (count != 0) &&
                  (header_dtype != NPU_DTYPE_INT4) &&
                  npu_dtype_valid(header_dtype);
        desc_flat_o[39:32] = {4'd0, dst_aref[27], 3'd0};
        desc_flat_o[256 +: 64] = dst_addr;
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h41 * 8 +: 8] = 8'd0;
        desc_flat_o[16'h42 * 8 +: 8] = {7'd0, dst_aref[27]};
        desc_flat_o[16'h43 * 8 +: 8] = 8'd0;
        desc_flat_o[16'h44 * 8 +: 8] = 8'd7;
        desc_flat_o[16'h45 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h48 * 8 +: 32] = count;
        desc_flat_o[16'h90 * 8 +: 32] = payload[31:0];
        desc_flat_o[16'ha0 * 8 +: 64] =
          {32'd0, storage_bytes(count, header_dtype)};
      end

      6'd8: begin
        dst_dtype = payload[7:6];
        rows = {24'd0, payload[23:16]};
        length = {24'd0, payload[15:8]};
        row_bytes_src = storage_bytes(length, src_dtype);
        row_bytes_dst = storage_bytes(rows, dst_dtype);
        transpose_src_stride = payload[5:0] == 6'd0
          ? row_bytes_src[9:0] : {payload[5:0], 4'b0000};
        transpose_src_span =
          ({10'd0, (rows[7:0] - 8'd1)} *
           {8'd0, transpose_src_stride}) +
          {8'd0, row_bytes_src[9:0]};
        numeric_cfg[1:0] = src_dtype;
        numeric_cfg[3:2] = src_dtype;
        numeric_cfg[5:4] = src_dtype;
        numeric_cfg[7:6] = dst_dtype;
        valid_o = valid_o && aref_valid(src_aref) &&
                  aref_valid(dst_aref) && (src_dtype == dst_dtype) &&
                  (src_dtype != NPU_DTYPE_INT4) &&
                  npu_dtype_valid(src_dtype) &&
                  (rows != 0) && (length != 0) &&
                  ((payload[5:0] == 6'd0) ||
                   ({22'd0, payload[5:0], 4'b0000} >= row_bytes_src));
        desc_flat_o[39:32] = {
          4'd0, dst_aref[27], 2'd0, src_aref[27]
        };
        desc_flat_o[64 +: 64] = src_addr;
        desc_flat_o[256 +: 64] = dst_addr;
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 8] = 8'd2;
        desc_flat_o[16'h41 * 8 +: 8] = {7'd0, src_aref[27]};
        desc_flat_o[16'h42 * 8 +: 8] = {7'd0, dst_aref[27]};
        desc_flat_o[16'h44 * 8 +: 8] = 8'd7;
        desc_flat_o[16'h45 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h46 * 8] = 1'b0;
        desc_flat_o[16'h47 * 8] = 1'b0;
        desc_flat_o[16'h48 * 8 +: 32] = rows;
        desc_flat_o[16'h4c * 8 +: 32] = length;
        desc_flat_o[16'h60 * 8 +: 32] =
          {22'd0, transpose_src_stride};
        desc_flat_o[16'h78 * 8 +: 32] = row_bytes_dst;
        desc_flat_o[16'h98 * 8 +: 64] =
          {46'd0, transpose_src_span};
        desc_flat_o[16'ha0 * 8 +: 64] =
          {32'd0, length * row_bytes_dst};
      end

      6'd9, 6'd10: begin
        count = {26'd0, payload[23:18]} + 32'd1;
        rows = ({26'd0, payload[17:12]} + 32'd1) *
               dtype_bytes_value(header_dtype);
        length = {20'd0, payload[11:0]} + 32'd1;
        numeric_cfg[1:0] = header_dtype;
        numeric_cfg[3:2] = header_dtype;
        numeric_cfg[5:4] = header_dtype;
        numeric_cfg[7:6] = header_dtype;
        valid_o = valid_o && aref_valid(src_aref) &&
                  aref_valid(dst_aref) && (count != 0) &&
                  (rows != 0) && (length >= rows) &&
                  (header_dtype != NPU_DTYPE_INT4) &&
                  npu_dtype_valid(header_dtype);
        desc_flat_o[39:32] = {
          4'd0, dst_aref[27], 2'd0, src_aref[27]
        };
        desc_flat_o[64 +: 64] = src_addr;
        desc_flat_o[256 +: 64] = dst_addr;
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h41 * 8 +: 8] = {7'd0, src_aref[27]};
        desc_flat_o[16'h42 * 8 +: 8] = {7'd0, dst_aref[27]};
        desc_flat_o[16'h44 * 8 +: 8] = 8'd7;
        desc_flat_o[16'h45 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h48 * 8 +: 32] = count;
        desc_flat_o[16'h98 * 8 +: 64] =
          command_opcode == 6'd9
            ? {32'd0, (count - 1'b1) * length + rows}
            : {32'd0, count * rows};
        desc_flat_o[16'ha0 * 8 +: 64] =
          command_opcode == 6'd9
            ? {32'd0, count * rows}
            : {32'd0, (count - 1'b1) * length + rows};
        desc_flat_o[16'ha8 * 8 +: 16] = count[15:0];
        desc_flat_o[16'haa * 8 +: 16] = rows[15:0];
        desc_flat_o[16'hac * 8 +: 32] = length;
      end

      6'd11: begin
        src_aref = payload[79:52];
        src_addr = aref_addr(src_aref);
        numeric_cfg[1:0] = header_dtype;
        numeric_cfg[3:2] = NPU_DTYPE_INT32;
        numeric_cfg[5:4] = NPU_DTYPE_INT4;
        numeric_cfg[7:6] = header_dtype;
        valid_o = valid_o && src_aref[27] && aref_valid(src_aref) &&
                  npu_dtype_valid(header_dtype) &&
                  (gather_index_end <= 21'h10_0000) &&
                  (gather_dst_end <= 21'h10_0000);
        desc_flat_o[39:32] = 8'h01;
        desc_flat_o[64 +: 64] = src_addr;
        desc_flat_o[128 +: 64] = lref16_addr(payload[51:36]);
        desc_flat_o[256 +: 64] = lref16_addr(payload[35:20]);
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h41 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h42 * 8 +: 8] = 8'd0;
        desc_flat_o[16'h43 * 8 +: 8] = 8'd0;
        desc_flat_o[16'h44 * 8 +: 8] = 8'd15;
        desc_flat_o[16'h45 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h48 * 8 +: 32] = {19'd0, gather_block_bytes};
        desc_flat_o[16'h98 * 8 +: 64] =
          64'h0001_0000_0000_0000 - src_addr;
        desc_flat_o[16'ha0 * 8 +: 64] = {43'd0, gather_total_bytes};
        desc_flat_o[16'ha8 * 8 +: 16] = {7'd0, gather_block_count};
        desc_flat_o[16'haa * 8 +: 16] = {3'd0, gather_block_bytes};
      end

      6'd45: begin
        dst_aref = payload[79:52];
        dst_addr = aref_addr(dst_aref);
        numeric_cfg[1:0] = header_dtype;
        numeric_cfg[3:2] = NPU_DTYPE_INT32;
        numeric_cfg[5:4] = NPU_DTYPE_INT4;
        numeric_cfg[7:6] = header_dtype;
        valid_o = valid_o && dst_aref[27] && aref_valid(dst_aref) &&
                  npu_dtype_valid(header_dtype) &&
                  (gather_index_end <= 21'h10_0000) &&
                  (gather_dst_end <= 21'h10_0000);
        desc_flat_o[39:32] = 8'h10;
        desc_flat_o[64 +: 64] = lref16_addr(payload[35:20]);
        desc_flat_o[128 +: 64] = lref16_addr(payload[51:36]);
        desc_flat_o[256 +: 64] = dst_addr;
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h41 * 8 +: 8] = 8'd0;
        desc_flat_o[16'h42 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h43 * 8 +: 8] = 8'd0;
        desc_flat_o[16'h44 * 8 +: 8] = 8'd15;
        desc_flat_o[16'h45 * 8 +: 8] = 8'd1;
        desc_flat_o[16'h48 * 8 +: 32] = {19'd0, gather_block_bytes};
        desc_flat_o[16'h98 * 8 +: 64] = {43'd0, gather_total_bytes};
        desc_flat_o[16'ha0 * 8 +: 64] =
          64'h0001_0000_0000_0000 - dst_addr;
        desc_flat_o[16'ha8 * 8 +: 16] = {7'd0, gather_block_count};
        desc_flat_o[16'haa * 8 +: 16] = {3'd0, gather_block_bytes};
      end

      6'd12, 6'd14, 6'd15, 6'd33, 6'd34: begin
        src_dtype = matrix_src_dtype;
        src1_dtype = matrix_src1_dtype;
        src2_dtype = NPU_DTYPE_INT32;
        dst_dtype = matrix_dst_dtype;
        numeric_cfg[1:0] = src_dtype;
        numeric_cfg[3:2] = src1_dtype;
        numeric_cfg[5:4] = src2_dtype;
        numeric_cfg[7:6] = dst_dtype;
        numeric_cfg[12] = 1'b1;
        desc_flat_o[64 +: 64] = lref14_addr(payload[79:66]);
        desc_flat_o[128 +: 64] = lref14_addr(payload[65:52]);
        desc_flat_o[256 +: 64] = lref14_addr(payload[51:38]);
        desc_flat_o[320 +: 64] = lref12_addr(payload[37:26]);
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 32] = {25'd0, matrix_m};
        desc_flat_o[16'h44 * 8 +: 32] = {25'd0, matrix_n};
        desc_flat_o[16'h48 * 8 +: 32] = {25'd0, matrix_k};
        desc_flat_o[16'h4c * 8 +: 32] = 32'd1;
        desc_flat_o[16'h50 * 8 +: 32] =
          {25'd0, matrix_m_tail};
        desc_flat_o[16'h54 * 8 +: 32] =
          {25'd0, matrix_n_tail};
        desc_flat_o[16'h58 * 8 +: 32] =
          {25'd0, matrix_k_tail};
        matrix_flags[2] =
          (command_opcode == 6'd12) && (payload[37:26] != 12'd0);
        matrix_flags[5] =
          (command_opcode == 6'd12) && (dst_dtype != NPU_DTYPE_INT32);
        matrix_flags[6] =
          command_opcode == 6'd14 || command_opcode == 6'd34;
        matrix_flags[7] = command_opcode == 6'd12;
        desc_flat_o[16'h5c * 8 +: 32] = matrix_flags;
        desc_flat_o[16'h60 * 8 +: 32] =
          {23'd0, matrix_a_row_bytes};
        desc_flat_o[16'h64 * 8 +: 32] =
          {23'd0, matrix_b_row_bytes};
        desc_flat_o[16'h68 * 8 +: 32] =
          {23'd0, matrix_c_row_bytes};
        desc_flat_o[16'h6c * 8 +: 32] = 32'd4;
        desc_flat_o[16'h70 * 8 +: 64] =
          {48'd0, matrix_a_total_bytes};
        desc_flat_o[16'h78 * 8 +: 64] =
          {49'd0, matrix_b_total_bytes};
        desc_flat_o[16'h80 * 8 +: 64] =
          {48'd0, matrix_c_total_bytes};
        desc_flat_o[16'h88 * 8 +: 64] =
          {49'd0, matrix_acc_total_bytes};
        desc_flat_o[16'h90 * 8 +: 8] = matrix_pack_a(src_dtype);
        desc_flat_o[16'h91 * 8 +: 8] =
          matrix_pack_b_tiled(src1_dtype);
        desc_flat_o[16'h92 * 8 +: 8] = matrix_pack_c(dst_dtype);
        desc_flat_o[16'h94 * 8 +: 8] = 8'd0;
        if (matrix_flags[2])
          desc_flat_o[16'ha0 * 8 +: 32] = {25'd0, matrix_n};
        if (matrix_flags[5]) begin
          desc_flat_o[16'h9c * 8 +: 32] = 32'd1;
          desc_flat_o[16'ha4 * 8 +: 8] = 8'd1;
          desc_flat_o[16'ha6 * 8 +: 8] = 8'd8;
          desc_flat_o[16'ha8 * 8 +: 32] = 32'd8;
          desc_flat_o[16'hb0 * 8] = 1'b1;
          desc_flat_o[16'hb1 * 8 +: 8] =
            {3'd0, payload[4:0]};
        end
        if (command_opcode == 6'd14 ||
            command_opcode == 6'd34) begin
          desc_flat_o[192 +: 64] = lref14_addr(payload[51:38]);
          valid_o = valid_o && (dst_dtype == NPU_DTYPE_INT32) &&
                    (payload[37:26] == 12'd0) &&
                    (payload[4:0] == 5'd0) &&
                    !payload[7] &&
                    matrix_mul_input_dtype_valid(src_dtype);
        end else if (command_opcode == 6'd15 ||
                     command_opcode == 6'd33) begin
          valid_o = valid_o && (dst_dtype == NPU_DTYPE_INT32) &&
                    (payload[79:66] == 14'd0) &&
                    (payload[65:52] == 14'd0) &&
                    (payload[37:26] == 12'd0) &&
                    (payload[13:8] == 6'd0) &&
                    !payload[7] &&
                    (payload[4:0] == 5'd0);
          numeric_cfg = 32'd0;
          numeric_cfg[1:0] = NPU_DTYPE_INT8;
          numeric_cfg[3:2] = NPU_DTYPE_INT8;
          numeric_cfg[5:4] = NPU_DTYPE_INT8;
          numeric_cfg[7:6] = NPU_DTYPE_INT32;
          desc_flat_o[64 +: 192] = 192'd0;
          desc_flat_o[320 +: 128] = 128'd0;
          desc_flat_o[448 +: 32] = numeric_cfg;
          desc_flat_o[16'h48 * 8 +: 32] = 32'd0;
          desc_flat_o[16'h58 * 8 +: 32] = 32'd0;
          desc_flat_o[16'h5c * 8 +: 32] = 32'd0;
          desc_flat_o[16'h60 * 8 +: 64] = 64'd0;
          desc_flat_o[16'h6c * 8 +: 32] = 32'd0;
          desc_flat_o[16'h70 * 8 +: 128] = 128'd0;
          desc_flat_o[16'h88 * 8 +: 64] = 64'd0;
          desc_flat_o[16'h90 * 8 +: 8] =
            8'd0;
          desc_flat_o[16'h91 * 8 +: 8] =
            8'd0;
          desc_flat_o[16'h92 * 8 +: 8] =
            matrix_pack_c(NPU_DTYPE_INT32);
        end else begin
          valid_o = valid_o &&
            ((dst_dtype != NPU_DTYPE_INT32) ||
             (payload[4:0] == 5'd0)) &&
            !payload[7] &&
            matrix_mul_input_dtype_valid(src_dtype) &&
            npu_dtype_valid(dst_dtype);
        end
      end

      6'd35: begin
        src_dtype = header_dtype;
        src1_dtype = payload[3] ? NPU_DTYPE_INT4 : header_dtype;
        src2_dtype = NPU_DTYPE_INT32;
        dst_dtype = NPU_DTYPE_INT32;
        numeric_cfg[1:0] = src_dtype;
        numeric_cfg[3:2] = src1_dtype;
        numeric_cfg[5:4] = src2_dtype;
        numeric_cfg[7:6] = dst_dtype;
        numeric_cfg[12] = 1'b1;

        /* Direct GEMM accepts INT8/INT16 same-dtype inputs and W4A8 via
         * payload[3].  Packed W4A4 is deliberately not part of the hardware
         * arithmetic contract. */
        valid_o = valid_o &&
          matrix_mul_input_dtype_valid(src_dtype) &&
          direct_m >= 32'd1 && direct_m <= 32'd16 &&
          direct_n >= 32'd1 && direct_n <= 32'd16 &&
          direct_k != 0 &&
          ((src_dtype == NPU_DTYPE_INT8 && payload[3] &&
            direct_k <= 32'd4864) ||
           (src_dtype == NPU_DTYPE_INT8 && !payload[3] && payload[5] &&
            direct_k <= 32'd2048) ||
           (src_dtype != NPU_DTYPE_INT4 && !payload[3] && !payload[5] &&
            direct_k <= 32'd16384)) &&
          (!payload[3] || src_dtype == NPU_DTYPE_INT8) &&
          (!payload[5] || src_dtype == NPU_DTYPE_INT8) &&
          (!direct_compact_requant || payload[2]) &&
          (direct_requant_profile == 10'd0 ||
           (!direct_requant_addr[20] &&
            direct_requant_addr[19:0] <=
              (direct_ultra_compact_requant ? 20'hfffc0 :
               direct_compact_requant ? 20'hfff80 : 20'hfff40))) &&
          (!payload[2] || direct_m == 32'd1) &&
          (!payload[4] ||
           (payload[3] && payload[2] && direct_m == 32'd1 &&
            ((direct_requant_profile == 10'd0 && !payload[0]) ||
             (direct_requant_profile != 10'd0 &&
              direct_k >= 32'd256 && direct_k <= 32'd4864 &&
              direct_k[6:0] == 7'd0 &&
              direct_awq_profile_end <= 11'd1023)))) &&
          (!payload[5] ||
           (payload[3]
             ? direct_compact_requant
             : (payload[2] && !payload[0] && !payload[4] &&
                direct_m == 32'd1)));

        desc_flat_o[39:32] = 8'd0;
        desc_flat_o[64 +: 64] = lref14_addr(payload[79:66]);
        desc_flat_o[128 +: 64] = lref14_addr(payload[65:52]);
        desc_flat_o[256 +: 64] = lref14_addr(payload[51:38]);
        desc_flat_o[384 +: 64] = direct_requant_profile == 10'd0
          ? 64'd0 : {44'd0, direct_requant_addr[19:0]};
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 32] = direct_m;
        desc_flat_o[16'h44 * 8 +: 32] = direct_n;
        desc_flat_o[16'h48 * 8 +: 32] = direct_k;
        desc_flat_o[16'h4c * 8 +: 32] = 32'd1;
        desc_flat_o[16'h50 * 8 +: 32] = 32'd16;
        desc_flat_o[16'h54 * 8 +: 32] = 32'd16;
        unique case (src_dtype)
          NPU_DTYPE_INT4:
            desc_flat_o[16'h58 * 8 +: 32] = 32'd16;
          NPU_DTYPE_INT8:
            desc_flat_o[16'h58 * 8 +: 32] = payload[3] ? 32'd8 : 32'd4;
          default:
            desc_flat_o[16'h58 * 8 +: 32] = 32'd1;
        endcase
        matrix_flags = 32'h0000_0080;
        matrix_flags[5] = direct_requant_profile != 10'd0;
        matrix_flags[6] = payload[0];
        matrix_flags[8] = payload[1];
        matrix_flags[9] = payload[2];
        matrix_flags[10] = payload[4] && direct_requant_profile == 10'd0;
        matrix_flags[11] = payload[5] && !payload[3];
        matrix_flags[12] = payload[4] && direct_requant_profile != 10'd0;
        matrix_flags[13] = direct_compact_requant;
        matrix_flags[14] = direct_ultra_compact_requant;
        desc_flat_o[16'h5c * 8 +: 32] = matrix_flags;
        if (!payload[1]) begin
          desc_flat_o[16'h60 * 8 +: 32] = direct_group_count << 7;
        end else begin
          unique case (src_dtype)
            NPU_DTYPE_INT4:
              desc_flat_o[16'h60 * 8 +: 32] =
                (direct_group_count * direct_m) << 3;
            NPU_DTYPE_INT8:
              desc_flat_o[16'h60 * 8 +: 32] = direct_group_count *
                (payload[3]
                  ? (direct_m << 3)
                  : (((direct_m + 1'b1) >> 1) << 3));
            default:
              desc_flat_o[16'h60 * 8 +: 32] =
                direct_group_count *
                (((direct_m + 32'd3) >> 2) << 3);
          endcase
        end
        unique case (src_dtype)
          NPU_DTYPE_INT4:
            desc_flat_o[16'h64 * 8 +: 32] = direct_group_count << 7;
          NPU_DTYPE_INT8:
            desc_flat_o[16'h64 * 8 +: 32] = direct_group_count << 6;
          default:
            desc_flat_o[16'h64 * 8 +: 32] = direct_group_count << 5;
        endcase
        desc_flat_o[16'h68 * 8 +: 32] = payload[5]
          ? (((direct_k + 32'd15) >> 4) << 6)
          : (payload[4]
              ? (((direct_k + 32'd31) >> 5) << 6)
              : (payload[2] ? 32'd64 : 32'd1024));
        desc_flat_o[16'h6c * 8 +: 32] = 32'd4;
        desc_flat_o[16'h9c * 8 +: 32] = direct_requant_profile == 10'd0
          ? 32'd0 : 32'd16;
        desc_flat_o[16'ha8 * 8 +: 32] = direct_requant_profile == 10'd0
          ? 32'd0 : (direct_ultra_compact_requant ? 32'd64 :
                     direct_compact_requant ? 32'd128 : 32'd192);
        desc_flat_o[16'h90 * 8 +: 8] = payload[3]
          ? 8'd12 : (src_dtype == NPU_DTYPE_INT16 ? 8'd9 : 8'd7);
        desc_flat_o[16'h91 * 8 +: 8] = payload[3]
          ? 8'd13 : (src_dtype == NPU_DTYPE_INT16 ? 8'd10 : 8'd8);
        desc_flat_o[16'h92 * 8 +: 8] = 8'd11;
      end

      6'd13: begin
        src_dtype = matrix_src_dtype;
        src1_dtype = matrix_src1_dtype;
        src2_dtype = NPU_DTYPE_INT32;
        dst_dtype = matrix_dst_dtype;
        numeric_cfg[1:0] = src_dtype;
        numeric_cfg[3:2] = src1_dtype;
        numeric_cfg[5:4] = src2_dtype;
        numeric_cfg[7:6] = dst_dtype;
        numeric_cfg[12] = 1'b1;
        valid_o = valid_o && (payload[5:0] == 6'd0) &&
          ((dst_dtype != NPU_DTYPE_INT32) ||
           (payload[10:6] == 5'd0)) &&
          !payload[13] &&
          matrix_mul_input_dtype_valid(src_dtype) &&
          npu_dtype_valid(dst_dtype);
        desc_flat_o[64 +: 64] = lref14_addr(payload[79:66]);
        desc_flat_o[128 +: 64] = lref14_addr(payload[65:52]);
        desc_flat_o[256 +: 64] = lref14_addr(payload[51:38]);
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 32] = {25'd0, matrix_m};
        desc_flat_o[16'h44 * 8 +: 32] = {25'd0, matrix_n};
        desc_flat_o[16'h48 * 8 +: 32] = {25'd0, matrix_k};
        desc_flat_o[16'h4c * 8 +: 32] = {25'd0, batch_count};
        desc_flat_o[16'h50 * 8 +: 32] =
          {25'd0, matrix_m_tail};
        desc_flat_o[16'h54 * 8 +: 32] =
          {25'd0, matrix_n_tail};
        desc_flat_o[16'h58 * 8 +: 32] =
          {25'd0, matrix_k_tail};
        matrix_flags[5] = dst_dtype != NPU_DTYPE_INT32;
        matrix_flags[7] = 1'b1;
        desc_flat_o[16'h5c * 8 +: 32] = matrix_flags;
        desc_flat_o[16'h60 * 8 +: 32] =
          {23'd0, matrix_a_row_bytes};
        desc_flat_o[16'h64 * 8 +: 32] =
          {23'd0, matrix_b_row_bytes};
        desc_flat_o[16'h68 * 8 +: 32] =
          {23'd0, matrix_c_row_bytes};
        desc_flat_o[16'h6c * 8 +: 32] = 32'd4;
        desc_flat_o[16'h70 * 8 +: 64] =
          {48'd0, matrix_a_total_bytes};
        desc_flat_o[16'h78 * 8 +: 64] =
          {49'd0, matrix_b_total_bytes};
        desc_flat_o[16'h80 * 8 +: 64] =
          {48'd0, matrix_c_total_bytes};
        desc_flat_o[16'h88 * 8 +: 64] =
          {49'd0, matrix_acc_total_bytes};
        desc_flat_o[16'h90 * 8 +: 8] = matrix_pack_a(src_dtype);
        desc_flat_o[16'h91 * 8 +: 8] =
          matrix_pack_b_tiled(src1_dtype);
        desc_flat_o[16'h92 * 8 +: 8] = matrix_pack_c(dst_dtype);
        desc_flat_o[16'h94 * 8 +: 8] = 8'd0;
        if (matrix_flags[5]) begin
          desc_flat_o[16'h9c * 8 +: 32] = 32'd1;
          desc_flat_o[16'ha4 * 8 +: 8] = 8'd1;
          desc_flat_o[16'ha6 * 8 +: 8] = 8'd8;
          desc_flat_o[16'ha8 * 8 +: 32] = 32'd8;
          desc_flat_o[16'hb0 * 8] = 1'b1;
          desc_flat_o[16'hb1 * 8 +: 8] =
            {3'd0, payload[10:6]};
        end
      end

      6'd16, 6'd17, 6'd18, 6'd19, 6'd20,
      6'd21, 6'd22, 6'd23, 6'd24, 6'd25: begin
        rows = {27'd0, payload[15:11]} + 1'b1;
        length = {27'd0, payload[10:6]} + 1'b1;
        src_dtype = header_dtype;
        src1_dtype = header_dtype;
        src2_dtype = header_dtype;
        dst_dtype = header_dtype;
        broadcast_mode = {
          2'd0,
          command_opcode == 6'd16 ? 2'd0 : payload[1:0],
          payload[3:2], payload[5:4]
        };
        if (command_opcode == 6'd18) begin
          dst_dtype = NPU_DTYPE_INT32;
        end else if (command_opcode == 6'd19) begin
          dst_dtype = NPU_DTYPE_INT32;
          src2_dtype = NPU_DTYPE_INT32;
        end else if (command_opcode == 6'd22) begin
          dst_dtype = NPU_DTYPE_INT8;
        end
        numeric_cfg[1:0] = src_dtype;
        numeric_cfg[3:2] = src1_dtype;
        numeric_cfg[5:4] = src2_dtype;
        numeric_cfg[7:6] = dst_dtype;
        desc_flat_o[64 +: 64] = lref16_addr(payload[79:64]);
        desc_flat_o[128 +: 64] = lref16_addr(payload[63:48]);
        desc_flat_o[192 +: 64] = lref16_addr(payload[47:32]);
        desc_flat_o[256 +: 64] = lref16_addr(payload[31:16]);
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h40 * 8 +: 32] = rows;
        desc_flat_o[16'h44 * 8 +: 32] = length;
        desc_flat_o[16'h48 * 8 +: 32] = length;
        desc_flat_o[16'h50 * 8 +: 32] =
          {29'd0, dtype_bytes_value(src_dtype)};
        desc_flat_o[16'h54 * 8 +: 32] =
          broadcast_row_bytes(length, src_dtype, payload[5:4]);
        desc_flat_o[16'h58 * 8 +: 32] =
          {29'd0, dtype_bytes_value(src1_dtype)};
        desc_flat_o[16'h5c * 8 +: 32] =
          broadcast_row_bytes(length, src1_dtype, payload[3:2]);
        desc_flat_o[16'h60 * 8 +: 32] =
          {29'd0, dtype_bytes_value(src2_dtype)};
        desc_flat_o[16'h64 * 8 +: 32] =
          broadcast_row_bytes(length, src2_dtype, payload[1:0]);
        desc_flat_o[16'h68 * 8 +: 32] =
          {29'd0, dtype_bytes_value(dst_dtype)};
        desc_flat_o[16'h6c * 8 +: 32] =
          storage_bytes(length, dst_dtype);
        desc_flat_o[16'h78 * 8 +: 8] = broadcast_mode;
        desc_flat_o[16'h7a * 8 +: 8] =
          command_opcode == 6'd16 ? {6'd0, payload[1:0]} : 8'd0;
        valid_o = valid_o &&
          npu_dtype_valid(src_dtype) &&
          npu_dtype_valid(dst_dtype) &&
          ((command_opcode != 6'd16) ||
           (payload[1:0] == 2'd0) ||
           (payload[1:0] == 2'd2)) &&
          (((command_opcode == 6'd19) ||
            (command_opcode == 6'd22) ||
            (command_opcode == 6'd23) ||
            (command_opcode == 6'd24)) ||
           (payload[47:32] == 16'd0));
        if (command_opcode == 6'd18 || command_opcode == 6'd19)
          valid_o = valid_o && vector_mul_input_dtype_valid(src_dtype);
        if (command_opcode == 6'd22) begin
          desc_flat_o[192 +: 64] = 64'd0;
          desc_flat_o[16'h79 * 8 +: 8] =
            {5'd0, payload[47:45]};
          valid_o = valid_o && (payload[44:32] == 13'd0) &&
                    (payload[47:45] <= 3'd5) &&
                    (payload[1:0] == 2'd0);
        end
        if (command_opcode == 6'd23) begin
          vector_flags[0] = 1'b1;
          desc_flat_o[192 +: 64] = 64'd0;
          desc_flat_o[320 +: 64] = lref16_addr(payload[47:32]);
          desc_flat_o[16'h7b * 8 +: 8] = 8'd1;
          desc_flat_o[16'h90 * 8 +: 32] = 32'd1;
          desc_flat_o[16'h94 * 8 +: 32] = length;
          valid_o = valid_o && (payload[1:0] == 2'd0);
        end
        if (command_opcode == 6'd24) begin
          desc_flat_o[128 +: 64] = 64'd0;
          desc_flat_o[192 +: 64] = 64'd0;
          desc_flat_o[16'h70 * 8 +: 32] =
            {{16{payload[63]}}, payload[63:48]};
          desc_flat_o[16'h74 * 8 +: 32] =
            {{16{payload[47]}}, payload[47:32]};
          valid_o = valid_o &&
                    (payload[3:0] == 4'd0) &&
                    ($signed(payload[63:48]) <=
                     $signed(payload[47:32]));
        end
        if (command_opcode == 6'd25) begin
          desc_flat_o[128 +: 64] = 64'd0;
          desc_flat_o[192 +: 64] = 64'd0;
          valid_o = valid_o && (payload[63:32] == 32'd0) &&
                    (payload[3:0] == 4'd0);
        end
        desc_flat_o[16'h4c * 8 +: 32] = vector_flags;
      end

      6'd26, 6'd27, 6'd28, 6'd29, 6'd30, 6'd31, 6'd32, 6'd36, 6'd37,
      6'd38, 6'd39, 6'd40, 6'd41, 6'd42, 6'd43, 6'd47, 6'd49, 6'd51: begin
        rows = {27'd0, payload[31:27]} + 1'b1;
        length = {24'd0, payload[26:19]} + 1'b1;
        src_dtype = header_dtype;
        src1_dtype = header_dtype;
        src2_dtype = header_dtype;
        dst_dtype = header_dtype;
        aux_addr = lref16_addr(payload[63:48]);
        row_bytes_src = storage_bytes(length, src_dtype);
        desc_flat_o[64 +: 64] = lref16_addr(payload[79:64]);
        desc_flat_o[256 +: 64] = lref16_addr(payload[47:32]);
        desc_flat_o[16'h40 * 8 +: 32] = rows;
        desc_flat_o[16'h44 * 8 +: 32] = length;
        desc_flat_o[16'h48 * 8 +: 32] = length;
        desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
        desc_flat_o[16'h5c * 8 +: 32] =
          storage_bytes(length, dst_dtype);
        // Byte 0xac carries the Complex multi-command slice role.  A zero
        // role preserves the original single-command behavior.
        desc_flat_o[16'hac * 8 +: 8] = 8'd0;

        unique case (command_opcode)
          6'd26: begin
            numeric_cfg[1:0] = src_dtype;
            numeric_cfg[3:2] = src_dtype;
            numeric_cfg[5:4] = src_dtype;
            numeric_cfg[12] = 1'b1;
            numeric_cfg[16] = 1'b1;
            if (payload[0]) begin
              function_mode = payload[3] ? 32'd26 :
                                             {30'd0, payload[2:1]};
              dst_dtype = src_dtype;
              numeric_cfg[7:6] = src_dtype;
              numeric_cfg[15] = 1'b1;
              desc_flat_o[16'ha0 * 8 +: 64] =
                lref16_addr({payload[18:4], 1'b0});
              valid_o = valid_o &&
                        ({payload[18:4], 1'b0} <= 16'hfffc) &&
                        (payload[4] == 1'b0) &&
                        (!payload[3] || payload[2:1] == 2'd3) &&
                        (payload[63:48] == 16'd0) &&
                        (src_dtype == NPU_DTYPE_INT8 ||
                         src_dtype == NPU_DTYPE_INT16);
            end else begin
              function_mode = {30'd0, payload[18:17]};
              dst_dtype = payload[8:7];
              numeric_cfg[7:6] = dst_dtype;
              numeric_cfg[14:13] = 2'd1;
              desc_flat_o[16'h70 * 8 +: 32] =
                fp32_pow2(payload[16:13]);
              desc_flat_o[16'h7c * 8 +: 32] =
                fp32_pow2(payload[12:9]);
              unique case (payload[6:5])
                2'd0: begin
                  desc_flat_o[16'h94 * 8 +: 32] = 32'hc180_0000;
                  desc_flat_o[16'h98 * 8 +: 32] = 32'h4180_0000;
                end
                2'd1: begin
                  desc_flat_o[16'h94 * 8 +: 32] = 32'hc100_0000;
                  desc_flat_o[16'h98 * 8 +: 32] = 32'h4100_0000;
                end
                2'd2: begin
                  desc_flat_o[16'h94 * 8 +: 32] = 32'hc080_0000;
                  desc_flat_o[16'h98 * 8 +: 32] = 32'h4080_0000;
                end
                default: begin
                  desc_flat_o[16'h94 * 8 +: 32] = 32'hc000_0000;
                  desc_flat_o[16'h98 * 8 +: 32] = 32'h4000_0000;
                end
              endcase
              valid_o = valid_o && (payload[4:0] == 5'd0) &&
                        (payload[63:48] == 16'd0) &&
                        npu_dtype_valid(src_dtype) &&
                        npu_dtype_valid(dst_dtype);
            end
          end

          6'd27: begin
            function_mode = 32'd4;
            numeric_cfg[1:0] = src_dtype;
            numeric_cfg[3:2] = src_dtype;
            numeric_cfg[5:4] = src_dtype;
            numeric_cfg[12] = 1'b1;
            numeric_cfg[16] = 1'b1;
            desc_flat_o[16'hb0 * 8 +: 32] = length;
            desc_flat_o[16'h94 * 8 +: 32] = 32'hc180_0000;
            desc_flat_o[16'h98 * 8 +: 32] = 32'h4180_0000;
            if (payload[0]) begin
              dst_dtype = src_dtype;
              numeric_cfg[7:6] = src_dtype;
              numeric_cfg[15] = 1'b1;
              desc_flat_o[16'ha0 * 8 +: 64] =
                lref16_addr({payload[18:5], 2'b00});
              desc_flat_o[16'hac * 8 +: 8] =
                {5'd0, payload[3:1]};
              valid_o = valid_o &&
                        ({payload[18:5], 2'b00} <= 16'hfffc) &&
                        (payload[4] == 1'b0) &&
                        (payload[3:1] <= 3'd6) &&
                        (payload[63:48] == 16'd0) &&
                        ((payload[3:1] == 3'd0) ||
                         (rows == 32'd1)) &&
                        (src_dtype == NPU_DTYPE_INT8 ||
                         src_dtype == NPU_DTYPE_INT16);
            end else begin
              mask_mode = {30'd0, payload[18:17]};
              dst_dtype = payload[7:6];
              numeric_cfg[7:6] = dst_dtype;
              numeric_cfg[14:13] = 2'd1;
              desc_flat_o[16'h70 * 8 +: 32] =
                fp32_pow2(payload[15:12]);
              desc_flat_o[16'h7c * 8 +: 32] =
                fp32_pow2(payload[11:8]);
              desc_flat_o[16'h9e * 8 +: 8] = {7'd0, payload[16]};
              if (mask_mode == 32'd1) begin
                desc_flat_o[16'h60 * 8 +: 64] = aux_addr;
                desc_flat_o[16'h68 * 8 +: 32] = length;
              end else if (mask_mode == 32'd3) begin
                desc_flat_o[16'hc0 * 8 +: 64] = aux_addr;
                desc_flat_o[16'hc8 * 8 +: 32] = 32'd4;
              end
              valid_o = valid_o && (payload[5:0] == 6'd0) &&
                (((mask_mode == 32'd0) &&
                  (payload[63:48] == 16'd0)) ||
                 (mask_mode == 32'd1 || mask_mode == 32'd3)) &&
                (mask_mode != 32'd2);
              valid_o = valid_o && npu_dtype_valid(src_dtype) &&
                        npu_dtype_valid(dst_dtype);
            end
          end

          6'd28: begin
            function_mode = payload[18] ? 32'd6 : 32'd5;
            beta_addr =
              aux_addr + (({32'd0, storage_bytes(length, src_dtype)} +
                           64'd63) & ~64'd63);
            numeric_cfg[1:0] = src_dtype;
            numeric_cfg[3:2] = src_dtype;
            numeric_cfg[5:4] = src_dtype;
            numeric_cfg[12] = 1'b1;
            numeric_cfg[16] = 1'b1;
            desc_flat_o[128 +: 64] = aux_addr;
            desc_flat_o[192 +: 64] =
              payload[18] ? 64'd0 : beta_addr;
            desc_flat_o[16'h54 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h58 * 8 +: 32] = 32'd0;
            desc_flat_o[16'hb0 * 8 +: 32] = length;
            if (payload[0]) begin
              dst_dtype = src_dtype;
              numeric_cfg[7:6] = src_dtype;
              numeric_cfg[15] = 1'b1;
              desc_flat_o[16'ha0 * 8 +: 64] =
                lref16_addr({payload[17:4], 2'b00});
              desc_flat_o[16'hac * 8 +: 8] =
                {5'd0, payload[3:1]};
              valid_o = valid_o &&
                        ({payload[17:4], 2'b00} <= 16'hfffc) &&
                        (payload[3:1] <= 3'd6) &&
                        ((payload[3:1] == 3'd0) ||
                         (rows == 32'd1)) &&
                        (!payload[18] ||
                         (payload[3:1] != 3'd3 &&
                          payload[3:1] != 3'd4)) &&
                        (payload[18] || beta_addr[63:20] == 44'd0) &&
                        (src_dtype == NPU_DTYPE_INT8 ||
                         src_dtype == NPU_DTYPE_INT16);
            end else begin
              dst_dtype = payload[3:2];
              numeric_cfg[7:6] = dst_dtype;
              numeric_cfg[14:13] = 2'd1;
              desc_flat_o[16'h70 * 8 +: 32] =
                fp32_pow2(payload[15:12]);
              desc_flat_o[16'h74 * 8 +: 32] =
                fp32_pow2(payload[11:8]);
              desc_flat_o[16'h78 * 8 +: 32] =
                fp32_pow2(payload[11:8]);
              desc_flat_o[16'h7c * 8 +: 32] =
                fp32_pow2(payload[7:4]);
              desc_flat_o[16'h90 * 8 +: 32] =
                epsilon_bits(payload[17:16]);
              /* Non-qparam NORM reserves payload bit 1 for raw binary32
               * containers.  Keep bit 0 as the qparam selector so this
               * cannot alias any sliced-Norm code. */
              if (!payload[0] && payload[1]) begin
                desc_flat_o[16'haf * 8 +: 8] = 8'd1;
                desc_flat_o[16'hac * 8 +: 8] = {5'd0, payload[6:4]};
                /* Raw RMSNorm reuses payload[6:4] as the slice role; keep
                 * the descriptor's FP32-container output scale at one. */
                desc_flat_o[16'h7c * 8 +: 32] = 32'h3f80_0000;
              end
              valid_o = valid_o &&
                        ((!payload[0] && payload[1])
                           ? (payload[18] && src_dtype == NPU_DTYPE_INT32 &&
                              dst_dtype == NPU_DTYPE_INT32 &&
                              payload[15:7] == 9'd0 &&
                              (payload[6:4] == 3'd0 ||
                               payload[6:4] == 3'd1 ||
                               payload[6:4] == 3'd2 ||
                               payload[6:4] == 3'd5 ||
                               payload[6:4] == 3'd6))
                           : (payload[1:0] == 2'd0 &&
                              npu_dtype_valid(src_dtype) &&
                              npu_dtype_valid(dst_dtype))) &&
                        (payload[18] || beta_addr[63:20] == 44'd0);
            end
          end

          6'd29: begin
            function_mode = 32'd15;
            src_dtype = NPU_DTYPE_INT16;
            src1_dtype = NPU_DTYPE_INT16;
            dst_dtype = NPU_DTYPE_INT16;
            numeric_cfg[1:0] = NPU_DTYPE_INT16;
            numeric_cfg[3:2] = NPU_DTYPE_INT16;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = NPU_DTYPE_INT16;
            numeric_cfg[12] = 1'b1;
            desc_flat_o[128 +: 64] = aux_addr;
            desc_flat_o[16'h50 * 8 +: 32] = {length[30:0], 1'b0};
            desc_flat_o[16'h54 * 8 +: 32] = {length[30:0], 1'b0};
            desc_flat_o[16'h5c * 8 +: 32] = {length[30:0], 1'b0};
            valid_o = valid_o &&
                      (header_dtype == NPU_DTYPE_INT16) &&
                      (payload[18:0] == 19'd0) &&
                      (length[0] == 1'b0);
          end

          6'd30: begin
            function_mode = 32'd7 + {30'd0, payload[18:17]};
            dst_dtype = NPU_DTYPE_INT32;
            numeric_cfg[1:0] = src_dtype;
            numeric_cfg[3:2] = src_dtype;
            numeric_cfg[5:4] = src_dtype;
            numeric_cfg[7:6] = dst_dtype;
            numeric_cfg[12] = 1'b1;
            desc_flat_o[16'h5c * 8 +: 32] = 32'd4;
            desc_flat_o[16'hac * 8 +: 8] =
              {5'd0, payload[16:14]};
            valid_o = valid_o && (payload[18:17] <= 2'd2) &&
                      (payload[13:0] == 14'd0) &&
                      (payload[16:14] <= 3'd2) &&
                      ((payload[16:14] == 3'd0) ||
                       (rows == 32'd1)) &&
                      (payload[63:48] == 16'd0) &&
                      npu_dtype_valid(src_dtype);
          end

          6'd31: begin
            // Dedicated same-width conversion. metadata[5]=0 selects signed
            // Q to IEEE; metadata[5]=1 selects IEEE to signed Q.
            function_mode = 32'd22;
            src_dtype = header_dtype;
            src1_dtype = NPU_DTYPE_RESERVED;
            src2_dtype = NPU_DTYPE_RESERVED;
            dst_dtype = header_dtype;
            numeric_cfg[1:0] = header_dtype;
            numeric_cfg[3:2] = NPU_DTYPE_RESERVED;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = header_dtype;
            numeric_cfg[12] = 1'b1;
            row_bytes_src = header_dtype == NPU_DTYPE_INT16
                ? ((length + 32'd7) >> 3) << 4
                : ({21'd0, length[8:1], 3'b000} +
                   (length[0] ? 32'd8 : 32'd0));
            desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h54 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h58 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h5c * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'hac * 8 +: 19] = {13'd0, payload[5:0]};
            valid_o = valid_o && payload[63:48] == 0 &&
                payload[18:6] == 0 &&
                (header_dtype == NPU_DTYPE_INT32 ||
                 header_dtype == NPU_DTYPE_INT16);
          end

          6'd42: begin
            // ARGMAX reuses the STAT comparison path but writes the
            // zero-based index of the first maximum.  Across a PARTIAL/FINAL
            // chain the index is relative to the concatenated slices.
            function_mode = 32'd20;
            dst_dtype = NPU_DTYPE_INT32;
            numeric_cfg[1:0] = src_dtype;
            numeric_cfg[3:2] = src_dtype;
            numeric_cfg[5:4] = src_dtype;
            numeric_cfg[7:6] = dst_dtype;
            numeric_cfg[12] = 1'b1;
            numeric_cfg[16] = payload[13];
            numeric_cfg[17] = payload[12];
            desc_flat_o[16'h5c * 8 +: 32] = 32'd4;
            desc_flat_o[16'hac * 8 +: 8] =
              {5'd0, payload[16:14]};
            valid_o = valid_o &&
                      (payload[18:17] == 2'd0) &&
                      (payload[11:0] == 12'd0) &&
                      (payload[16:14] <= 3'd2) &&
                      ((payload[16:14] == 3'd0) ||
                       (rows == 32'd1)) &&
                      (!payload[13] ||
                       src_dtype == NPU_DTYPE_INT32) &&
                      (!payload[12] ||
                       (src_dtype == NPU_DTYPE_INT8 && rows == 32'd1)) &&
                      (payload[63:48] == 16'd0) &&
                      npu_dtype_valid(src_dtype);
          end

          6'd37: begin
            function_mode = 32'd14;
            dst_dtype = payload[2:1];
            numeric_cfg[1:0] = src_dtype;
            numeric_cfg[3:2] = NPU_DTYPE_RESERVED;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = dst_dtype;
            numeric_cfg[12] = 1'b1;
            numeric_cfg[15] = 1'b1;
            numeric_cfg[17] = payload[3];
            desc_flat_o[16'h5c * 8 +: 32] = payload[3]
              ? (((length + 32'd3) >> 2) << 3)
              : storage_bytes(length, dst_dtype);
            desc_flat_o[16'ha0 * 8 +: 64] =
              lref16_addr({payload[18:4], 1'b0});
            valid_o = valid_o && payload[0] &&
                      ({payload[18:4], 1'b0} <= 16'hfffc) &&
                      !payload[4] &&
                      (!payload[3] ||
                       (rows == 32'd1 &&
                        dst_dtype == NPU_DTYPE_INT8)) &&
                      (payload[63:48] == 16'd0) &&
                      (src_dtype == NPU_DTYPE_INT8 ||
                       src_dtype == NPU_DTYPE_INT16 ||
                       src_dtype == NPU_DTYPE_INT32) &&
                      (dst_dtype == NPU_DTYPE_INT4 ||
                       dst_dtype == NPU_DTYPE_INT8 ||
                       dst_dtype == NPU_DTYPE_INT16);
          end

          6'd38: begin
            function_mode = 32'd16;
            src_dtype = header_dtype;
            src1_dtype = header_dtype;
            src2_dtype = NPU_DTYPE_RESERVED;
            dst_dtype = header_dtype;
            numeric_cfg[1:0] = header_dtype;
            numeric_cfg[3:2] = header_dtype;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = header_dtype;
            numeric_cfg[12] = 1'b1;
            desc_flat_o[128 +: 64] = aux_addr;
            // Raw FP32 tensors are padded to a complete 64-bit beat per row.
            row_bytes_src = header_dtype == NPU_DTYPE_INT16
                ? (((length + 32'd7) >> 3) << 4)
                : (((length + 32'd1) >> 1) << 3);
            desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h54 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h5c * 8 +: 32] = row_bytes_src;
            valid_o = valid_o &&
                      (header_dtype == NPU_DTYPE_INT16 ||
                       header_dtype == NPU_DTYPE_INT32) &&
                      (payload[18:0] == 19'd0);
          end

          6'd39: begin
            function_mode = 32'd17;
            src_dtype = header_dtype;
            src1_dtype = NPU_DTYPE_RESERVED;
            src2_dtype = NPU_DTYPE_RESERVED;
            dst_dtype = header_dtype;
            numeric_cfg[1:0] = header_dtype;
            numeric_cfg[3:2] = NPU_DTYPE_RESERVED;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = header_dtype;
            numeric_cfg[12] = 1'b1;
            // Raw FP32 input rows are padded to complete 64-bit beats.  One
            // 32-bit sum is written into an eight-byte destination row.
            row_bytes_src = header_dtype == NPU_DTYPE_INT16
                ? (((length + 32'd7) >> 3) << 4)
                : (((length + 32'd1) >> 1) << 3);
            desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h54 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h5c * 8 +: 32] = 32'd8;
            desc_flat_o[16'hac * 8 +: 8] = {5'd0, payload[16:14]};
            valid_o = valid_o &&
                      (header_dtype == NPU_DTYPE_INT16 ||
                       header_dtype == NPU_DTYPE_INT32) &&
                      (payload[63:48] == 16'd0) &&
                      (payload[18:17] == 2'd0) &&
                      (payload[13:0] == 14'd0) &&
                      (payload[16:14] <= 3'd2) &&
                      (payload[16:14] == 0 || rows == 1);
          end

          6'd49: begin
            // ONLINE_SOFTMAX_PV consumes either raw binary32 rows or the
            // compact signed-INT16 attention rows.  The command dtype selects
            // INT16; metadata [6:0] is valid_length-1, [10:7] is the signed
            // four-bit score exponent and [16:11] is the signed six-bit V
            // exponent.  Six V bits cover the roughly 2^-17 scales emitted
            // by real W4A8 projections without an external descriptor.
            function_mode = 32'd23;
            src_dtype = header_dtype;
            src1_dtype = header_dtype;
            src2_dtype = NPU_DTYPE_RESERVED;
            dst_dtype = NPU_DTYPE_INT32;
            numeric_cfg[1:0] = header_dtype;
            numeric_cfg[3:2] = header_dtype;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = NPU_DTYPE_INT32;
            numeric_cfg[12] = 1'b1;
            row_bytes_src = header_dtype == NPU_DTYPE_INT16
                ? (((length + 32'd7) >> 3) << 4)
                : (((length + 32'd1) >> 1) << 3);
            desc_flat_o[128 +: 64] = aux_addr;
            desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h54 * 8 +: 32] = header_dtype == NPU_DTYPE_INT16
                ? 32'd128 : 32'd256;
            desc_flat_o[16'h58 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h5c * 8 +: 32] = 32'd4;
            desc_flat_o[16'h9f * 8 +: 8] = {6'd0, payload[18:17]};
            desc_flat_o[16'hac * 8 +: 19] = payload[18:0];
            valid_o = valid_o &&
                      (header_dtype == NPU_DTYPE_INT16 ||
                       header_dtype == NPU_DTYPE_INT32) &&
                      (header_dtype == NPU_DTYPE_INT16
                          ? (({1'b0, payload[6:0]} + 8'd1) <= length[7:0])
                          : (payload[16:7] == 10'd0 &&
                             (payload[6:0] == 7'd0 ||
                              {1'b0, payload[6:0]} <= length[7:0]))) &&
                      (payload[18:17] <= 2'd2) &&
                      (header_dtype == NPU_DTYPE_INT16
                          ? (({1'b0, payload[6:0]} + 8'd1) <= length[7:0])
                          : (payload[16:7] == 10'd0));
          end

          6'd40, 6'd51: begin
            function_mode = 32'd18;
            src_dtype = header_dtype;
            src1_dtype = header_dtype;
            src2_dtype = payload[1] ? NPU_DTYPE_INT32 : NPU_DTYPE_RESERVED;
            dst_dtype = header_dtype;
            numeric_cfg[1:0] = header_dtype;
            numeric_cfg[3:2] = header_dtype;
            numeric_cfg[5:4] = src2_dtype;
            numeric_cfg[7:6] = header_dtype;
            numeric_cfg[12] = 1'b1;
            desc_flat_o[128 +: 64] = aux_addr;
            desc_flat_o[192 +: 64] = payload[1]
              ? lref16_addr(payload[18:3]) : 64'd0;
            row_bytes_src = header_dtype == NPU_DTYPE_INT16
                ? (((length + 32'd7) >> 3) << 4)
                : (((length + 32'd1) >> 1) << 3);
            desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h54 * 8 +: 32] = payload[2]
              ? 32'd0 : row_bytes_src;
            desc_flat_o[16'h58 * 8 +: 32] = payload[1]
              ? 32'd16 : 32'd0;
            desc_flat_o[16'h5c * 8 +: 32] = row_bytes_src;
            // Byte 0xac selects src0 conversion, optional row-scale input,
            // and feature broadcast for the static weight-scale vector.
            desc_flat_o[16'hac * 8 +: 8] = {5'd0, payload[2:0]};
            valid_o = valid_o &&
                      ((header_dtype == NPU_DTYPE_INT32) ||
                       (header_dtype == NPU_DTYPE_INT16 &&
                        payload[18:0] == 19'd0)) &&
                      (!payload[1] ? payload[18:3] == 16'd0 :
                       payload[18:3] <= 16'hfffc);
          end

          6'd43: begin
            // Cross-row native Q4_0 scale reduction.  Each source row is an
            // INT32 partial vector and src1 holds the corresponding FP32
            // block scales.  All rows accumulate into destination row zero.
            function_mode = 32'd18;
            src_dtype = NPU_DTYPE_INT32;
            src1_dtype = NPU_DTYPE_INT32;
            src2_dtype = NPU_DTYPE_RESERVED;
            dst_dtype = NPU_DTYPE_INT32;
            numeric_cfg[1:0] = NPU_DTYPE_INT32;
            numeric_cfg[3:2] = NPU_DTYPE_INT32;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = NPU_DTYPE_INT32;
            numeric_cfg[12] = 1'b1;
            desc_flat_o[128 +: 64] = aux_addr;
            row_bytes_src =
                {21'd0, length[8:1], 3'b000} +
                (length[0] ? 32'd8 : 32'd0);
            if (row_bytes_src < 32'd64)
              row_bytes_src = 32'd64;
            desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h54 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h58 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h5c * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'hac * 8 +: 8] = 8'd1;
            valid_o = valid_o &&
                      (header_dtype == NPU_DTYPE_INT32) &&
                      (payload[18:0] == 19'd1);
          end

          6'd47: begin
            // Public fused FMA.  INT32 carries packed binary32 (two lanes),
            // while INT16 carries packed binary16 (eight lanes per block).
            function_mode = 32'd21;
            src_dtype = header_dtype;
            src1_dtype = header_dtype;
            src2_dtype = NPU_DTYPE_RESERVED;
            dst_dtype = header_dtype;
            numeric_cfg[1:0] = header_dtype;
            numeric_cfg[3:2] = header_dtype;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = header_dtype;
            numeric_cfg[12] = 1'b1;
            desc_flat_o[128 +: 64] = aux_addr;
            row_bytes_src = header_dtype == NPU_DTYPE_INT16
                ? ((length + 32'd7) >> 3) << 4
                : ({21'd0, length[8:1], 3'b000} +
                   (length[0] ? 32'd8 : 32'd0));
            desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h54 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h58 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h5c * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'hac * 8 +: 19] = payload[18:0];
            valid_o = valid_o && payload[18:12] == 0 &&
                (header_dtype == NPU_DTYPE_INT32 ||
                 header_dtype == NPU_DTYPE_INT16);
          end

          6'd41: begin
            function_mode = 32'd19;
            src_dtype = NPU_DTYPE_INT32;
            src1_dtype = NPU_DTYPE_RESERVED;
            src2_dtype = NPU_DTYPE_RESERVED;
            dst_dtype = payload[2:1];
            numeric_cfg[1:0] = NPU_DTYPE_INT32;
            numeric_cfg[3:2] = NPU_DTYPE_RESERVED;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = dst_dtype;
            numeric_cfg[12] = 1'b1;
            numeric_cfg[15] = 1'b1;
            numeric_cfg[16] = 1'b1;
            numeric_cfg[17] = payload[3];
            row_bytes_src =
                {21'd0, length[8:1], 3'b000} +
                (length[0] ? 32'd8 : 32'd0);
            desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
            desc_flat_o[16'h54 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h58 * 8 +: 32] = 32'd0;
            desc_flat_o[16'h5c * 8 +: 32] =
              payload[3] ? (((length + 32'd3) >> 2) << 3)
                         : storage_bytes(length, dst_dtype);
            desc_flat_o[16'ha0 * 8 +: 64] =
              lref16_addr({payload[18:4], 1'b0});
            valid_o = valid_o && payload[0] &&
                      ({payload[18:4], 1'b0} <= 16'hfffc) &&
                      !payload[4] &&
                      (!payload[3] ||
                       (rows == 32'd1 &&
                        dst_dtype == NPU_DTYPE_INT8)) &&
                      (payload[63:48] == 16'd0) &&
                      (header_dtype == NPU_DTYPE_INT32) &&
                      (dst_dtype == NPU_DTYPE_INT4 ||
                       dst_dtype == NPU_DTYPE_INT8 ||
                       dst_dtype == NPU_DTYPE_INT16);
          end

          default: begin
            function_mode = command_opcode == 6'd32 ? 32'd12 : 32'd13;
            desc_flat_o[128 +: 64] = aux_addr;
            numeric_cfg[1:0] = src_dtype;
            numeric_cfg[3:2] = src_dtype;
            numeric_cfg[5:4] = src_dtype;
            numeric_cfg[12] = 1'b1;
            if (payload[0]) begin
              dst_dtype = src_dtype;
              numeric_cfg[7:6] = src_dtype;
              numeric_cfg[15] = 1'b1;
              desc_flat_o[16'h54 * 8 +: 32] =
                broadcast_row_bytes(
                  length, src1_dtype, payload[2:1]
                );
              desc_flat_o[16'ha0 * 8 +: 64] =
                lref16_addr(payload[18:3]);
              desc_flat_o[16'had * 8 +: 8] =
                {6'd0, payload[2:1]};
              valid_o = valid_o &&
                        (payload[18:3] <= 16'hfffc) &&
                        (payload[4:3] == 2'd0) &&
                        (src_dtype == NPU_DTYPE_INT8 ||
                         src_dtype == NPU_DTYPE_INT16);
            end else begin
              if (command_opcode == 6'd36)
                valid_o = 1'b0;
              dst_dtype = payload[6:5];
              numeric_cfg[7:6] = dst_dtype;
              numeric_cfg[14:13] = 2'd1;
              numeric_cfg[16] = 1'b1;
              desc_flat_o[16'h54 * 8 +: 32] =
                storage_bytes(length, src1_dtype);
              desc_flat_o[16'h70 * 8 +: 32] =
                fp32_pow2(payload[18:15]);
              desc_flat_o[16'h74 * 8 +: 32] =
                fp32_pow2(payload[14:11]);
              desc_flat_o[16'h7c * 8 +: 32] =
                fp32_pow2(payload[10:7]);
              valid_o = valid_o && (payload[4:0] == 5'd0);
            end
            valid_o = valid_o && npu_dtype_valid(src_dtype) &&
                      npu_dtype_valid(dst_dtype);
          end
        endcase
        desc_flat_o[448 +: 32] = numeric_cfg;
        desc_flat_o[16'h4c * 8 +: 32] = function_mode;
        if (command_opcode == 6'd30 || command_opcode == 6'd42)
          desc_flat_o[16'h5c * 8 +: 32] = 32'd4;
        else if (command_opcode != 6'd31 && command_opcode != 6'd37 &&
                 command_opcode != 6'd38 &&
                 command_opcode != 6'd39 && command_opcode != 6'd40 &&
                 command_opcode != 6'd49 &&
                 command_opcode != 6'd51 &&
                 command_opcode != 6'd41 && command_opcode != 6'd43 &&
                 command_opcode != 6'd47)
          desc_flat_o[16'h5c * 8 +: 32] =
            storage_bytes(length, dst_dtype);
        desc_flat_o[16'h6c * 8 +: 32] = mask_mode;
      end

      default: valid_o = 1'b0;
    endcase
  end

endmodule
