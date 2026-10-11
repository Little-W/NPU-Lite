package npu_inline_desc_decode_pkg;
  import npu_rtl_pkg::*;

  // cmd128 的矩阵、GATHER 与权重 profile 派生字段作为一个只读预解码记录传递。
  typedef struct packed {
    logic [31:0] direct_m, direct_n, direct_k, direct_group_count;
    logic [9:0] direct_requant_profile;
    logic [20:0] direct_requant_addr;
    logic [8:0] gather_block_count;
    logic [12:0] gather_block_bytes;
    logic [20:0] gather_total_bytes, gather_index_end, gather_dst_end;
    logic [6:0] batch_count, matrix_m, matrix_n, matrix_k;
    logic [1:0] matrix_src_dtype, matrix_src1_dtype, matrix_dst_dtype;
    logic [6:0] matrix_m_tail, matrix_n_tail, matrix_k_tail;
    logic [8:0] matrix_a_row_bytes, matrix_b_row_bytes, matrix_c_row_bytes;
    logic [15:0] matrix_a_total_bytes, matrix_c_total_bytes;
    logic [2:0] matrix_k_tile_count;
    logic [3:0] matrix_n_tile_count;
    logic [5:0] matrix_b_tile_count;
    logic [14:0] matrix_b_total_bytes;
    logic [12:0] matrix_mk_elements, matrix_mn_elements;
    logic [14:0] matrix_acc_total_bytes;
  } npu_inline_predecode_t;

  // 预先计算 descriptor 的矩阵尺寸、存储跨度及 profile 地址。
  function automatic npu_inline_predecode_t decode_inline_predecode(
    input logic [127:0] cmd,
    input logic [19:0] param_l1_base
  );
    npu_inline_predecode_t result;
    begin
      result.direct_m = {28'd0, cmd[35:32]} + 1'b1;
      result.direct_n = {28'd0, cmd[29:26]} + 1'b1;
      result.direct_k = {18'd0, cmd[25:12]} + 1'b1;
      result.direct_requant_profile = {cmd[37:36], cmd[31:30], cmd[11:6]};
      result.direct_requant_addr = {1'b0, param_l1_base} +
          {5'd0, result.direct_requant_profile, 6'd0};
      unique case (cmd[81:80])
        NPU_DTYPE_INT4:
          result.direct_group_count = (result.direct_k + 32'd15) >> 4;
        NPU_DTYPE_INT8:
          result.direct_group_count = cmd[3]
              ? (result.direct_k + 32'd7) >> 3
              : (result.direct_k + 32'd3) >> 2;
        default: result.direct_group_count = result.direct_k;
      endcase

      result.gather_block_count = {1'b0, cmd[19:12]} + 9'd1;
      result.gather_block_bytes = {1'b0, cmd[11:0]} + 13'd1;
      result.gather_total_bytes = result.gather_block_count * result.gather_block_bytes;
      result.gather_index_end = {1'b0, cmd[51:36], 4'd0} +
          {10'd0, result.gather_block_count, 2'd0};
      result.gather_dst_end = {1'b0, cmd[35:20], 4'd0} + result.gather_total_bytes;

      result.matrix_src_dtype = cmd[81:80];
      if (cmd[127:122] == 6'd13) begin
        result.batch_count = {1'b0, cmd[37:32]} + 7'd1;
        result.matrix_m = {1'b0, cmd[31:26]} + 7'd1;
        result.matrix_n = {1'b0, cmd[25:20]} + 7'd1;
        result.matrix_k = {1'b0, cmd[19:14]} + 7'd1;
        result.matrix_src1_dtype = cmd[81:80];
        result.matrix_dst_dtype = cmd[12:11];
      end else begin
        result.batch_count = 7'd1;
        result.matrix_m = {1'b0, cmd[25:20]} + 7'd1;
        result.matrix_n = {1'b0, cmd[19:14]} + 7'd1;
        result.matrix_k = {1'b0, cmd[13:8]} + 7'd1;
        result.matrix_src1_dtype = cmd[81:80];
        result.matrix_dst_dtype = cmd[6:5];
      end

      result.matrix_m_tail = result.matrix_m[2:0] == 3'd0
          ? 7'd8 : {4'd0, result.matrix_m[2:0]};
      result.matrix_n_tail = result.matrix_n[2:0] == 3'd0
          ? 7'd8 : {4'd0, result.matrix_n[2:0]};
      result.matrix_k_tail = result.matrix_k[3:0] == 4'd0
          ? 7'd16 : {3'd0, result.matrix_k[3:0]};

      unique case (result.matrix_src_dtype)
        NPU_DTYPE_INT8: result.matrix_a_row_bytes = {2'd0, result.matrix_k};
        NPU_DTYPE_INT16: result.matrix_a_row_bytes = {1'd0, result.matrix_k, 1'b0};
        default: result.matrix_a_row_bytes = {result.matrix_k, 2'b0};
      endcase
      unique case (result.matrix_src1_dtype)
        NPU_DTYPE_INT8: result.matrix_b_row_bytes = {2'd0, result.matrix_n};
        NPU_DTYPE_INT16: result.matrix_b_row_bytes = {1'd0, result.matrix_n, 1'b0};
        default: result.matrix_b_row_bytes = {result.matrix_n, 2'b0};
      endcase
      unique case (result.matrix_dst_dtype)
        NPU_DTYPE_INT8: result.matrix_c_row_bytes = {2'd0, result.matrix_n};
        NPU_DTYPE_INT16: result.matrix_c_row_bytes = {1'd0, result.matrix_n, 1'b0};
        default: result.matrix_c_row_bytes = {result.matrix_n, 2'b0};
      endcase

      result.matrix_mk_elements = result.matrix_m * result.matrix_k;
      result.matrix_mn_elements = result.matrix_m * result.matrix_n;
      unique case (result.matrix_src_dtype)
        NPU_DTYPE_INT8: result.matrix_a_total_bytes = {3'd0, result.matrix_mk_elements};
        NPU_DTYPE_INT16: result.matrix_a_total_bytes = {2'd0, result.matrix_mk_elements, 1'b0};
        default: result.matrix_a_total_bytes = {1'd0, result.matrix_mk_elements, 2'b0};
      endcase
      unique case (result.matrix_dst_dtype)
        NPU_DTYPE_INT8: result.matrix_c_total_bytes = {3'd0, result.matrix_mn_elements};
        NPU_DTYPE_INT16: result.matrix_c_total_bytes = {2'd0, result.matrix_mn_elements, 1'b0};
        default: result.matrix_c_total_bytes = {1'd0, result.matrix_mn_elements, 2'b0};
      endcase
      result.matrix_k_tile_count = result.matrix_k[6:4] + {2'd0, |result.matrix_k[3:0]};
      result.matrix_n_tile_count = result.matrix_n[6:3] + {3'd0, |result.matrix_n[2:0]};
      unique case (result.matrix_k_tile_count)
        3'd1: result.matrix_b_tile_count = {2'd0, result.matrix_n_tile_count};
        3'd2: result.matrix_b_tile_count = {1'd0, result.matrix_n_tile_count, 1'b0};
        3'd3: result.matrix_b_tile_count =
            {2'd0, result.matrix_n_tile_count} + {1'd0, result.matrix_n_tile_count, 1'b0};
        default: result.matrix_b_tile_count = {result.matrix_n_tile_count, 2'b0};
      endcase
      unique case (result.matrix_src1_dtype)
        NPU_DTYPE_INT8: result.matrix_b_total_bytes = {2'd0, result.matrix_b_tile_count, 7'd0};
        NPU_DTYPE_INT16: result.matrix_b_total_bytes = {1'd0, result.matrix_b_tile_count, 8'd0};
        default: result.matrix_b_total_bytes = {result.matrix_b_tile_count, 9'd0};
      endcase
      result.matrix_acc_total_bytes = {result.matrix_mn_elements, 2'b0};
      return result;
    end
  endfunction

  // Inline descriptor 的纯格式辅助函数，与外部基址配置显式解耦。
  function automatic logic [2:0] dtype_bytes_value(input logic [1:0] dtype);
    unique case (dtype)
      NPU_DTYPE_INT8: return 3'd1;
      NPU_DTYPE_INT16: return 3'd2;
      NPU_DTYPE_INT32: return 3'd4;
      default: return 3'd1;
    endcase
  endfunction

  function automatic logic [2:0] dtype_rank(input logic [1:0] dtype);
    unique case (dtype)
      NPU_DTYPE_INT8: return 3'd1;
      NPU_DTYPE_INT16: return 3'd2;
      NPU_DTYPE_INT32: return 3'd3;
      default: return 3'd0;
    endcase
  endfunction

  function automatic logic matrix_mul_input_dtype_valid(input logic [1:0] dtype);
    return dtype == NPU_DTYPE_INT8 || dtype == NPU_DTYPE_INT16;
  endfunction

  function automatic logic vector_mul_input_dtype_valid(input logic [1:0] dtype);
    return dtype == NPU_DTYPE_INT4 || dtype == NPU_DTYPE_INT8 ||
           dtype == NPU_DTYPE_INT16;
  endfunction

  function automatic logic [31:0] storage_bytes(
    input logic [31:0] elements, input logic [1:0] dtype
  );
    unique case (dtype)
      NPU_DTYPE_INT4: return (elements + 1'b1) >> 1;
      NPU_DTYPE_INT8: return elements;
      NPU_DTYPE_INT16: return elements << 1;
      NPU_DTYPE_INT32: return elements << 2;
      default: return elements;
    endcase
  endfunction

  function automatic logic [7:0] matrix_pack_a(input logic [1:0] dtype);
    unique case (dtype)
      NPU_DTYPE_INT8: return 8'd0;
      NPU_DTYPE_INT16: return 8'd5;
      NPU_DTYPE_INT32: return 8'd4;
      default: return 8'd0;
    endcase
  endfunction

  function automatic logic [7:0] matrix_pack_b_tiled(input logic [1:0] dtype);
    unique case (dtype)
      NPU_DTYPE_INT8: return 8'd2;
      NPU_DTYPE_INT16: return 8'd6;
      NPU_DTYPE_INT32: return 8'd4;
      default: return 8'd0;
    endcase
  endfunction

  function automatic logic [7:0] matrix_pack_c(input logic [1:0] dtype);
    unique case (dtype)
      NPU_DTYPE_INT8: return 8'd0;
      NPU_DTYPE_INT16: return 8'd5;
      NPU_DTYPE_INT32: return 8'd4;
      default: return 8'd0;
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

  function automatic logic [31:0] fp32_pow2(input logic [3:0] exponent);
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

  function automatic logic [31:0] epsilon_bits(input logic [1:0] profile);
    unique case (profile)
      2'd0: return 32'h3727_c5ac;
      2'd1: return 32'h3586_37bd;
      2'd2: return 32'h3a83_126f;
      default: return 32'h38d1_b717;
    endcase
  endfunction

  function automatic logic [63:0] lref14_addr(input logic [13:0] reference);
    return {44'd0, reference, 6'd0};
  endfunction
  function automatic logic [63:0] lref12_addr(input logic [11:0] reference);
    return {46'd0, reference, 6'd0};
  endfunction
  function automatic logic [63:0] lref16_addr(input logic [15:0] reference);
    return {44'd0, reference, 4'd0};
  endfunction

  function automatic logic [47:0] aref_base(
    input logic [2:0] base_select,
    input logic [47:0] input_base,
    input logic [47:0] weight_base,
    input logic [47:0] work_base,
    input logic [47:0] output_base,
    input logic [47:0] kv_base
  );
    unique case (base_select)
      3'd0: return 48'd0;
      3'd1: return input_base;
      3'd2: return weight_base;
      3'd3: return work_base;
      3'd4: return output_base;
      3'd5: return kv_base;
      default: return 48'd0;
    endcase
  endfunction

  function automatic logic aref_valid(
    input logic [27:0] reference,
    input logic [47:0] input_base,
    input logic [47:0] weight_base,
    input logic [47:0] work_base,
    input logic [47:0] output_base,
    input logic [47:0] kv_base
  );
    logic [48:0] address_sum;
    begin
      address_sum = {1'b0, aref_base(reference[26:24], input_base, weight_base,
                                      work_base, output_base, kv_base)} +
                    {25'd0, reference[23:0]};
      if (!reference[27])
        return (reference[26:24] == 3'd0) && (reference[23:21] == 3'd0);
      return (reference[26:24] <= 3'd5) && !address_sum[48];
    end
  endfunction

  function automatic logic [63:0] aref_addr(
    input logic [27:0] reference,
    input logic [47:0] input_base,
    input logic [47:0] weight_base,
    input logic [47:0] work_base,
    input logic [47:0] output_base,
    input logic [47:0] kv_base
  );
    logic [47:0] address_sum;
    begin
      if (!reference[27]) return {43'd0, reference[20:0]};
      address_sum = aref_base(reference[26:24], input_base, weight_base,
                              work_base, output_base, kv_base) +
                    {24'd0, reference[23:0]};
      return {16'd0, address_sum};
    end
  endfunction
endpackage
