// Complex opcode 的 inline descriptor 展开器。输入仍是静态 cmd128；本模块只生成
// Complex 的 256 B descriptor 与合法性结果，不触碰调度、访存或执行状态。
module npu_inline_complex_desc_decode (
  // 编译器生成的 128-bit inline 指令，payload 的解释由 opcode 决定。
  input  logic [127:0] cmd_i,
  // opcode 和 payload 字段均合法时置位，供主 decoder 统一拦截非法命令。
  output logic         valid_o,
  // 展开后的 descriptor 按字节平铺，字段偏移遵循 npu_engine_pkg ABI。
  output logic [2047:0] desc_flat_o
);
  import npu_rtl_pkg::*;
  import npu_inline_desc_decode_pkg::*;

  logic [5:0] command_opcode;
  logic [79:0] payload;
  logic [1:0] header_dtype;
  logic [31:0] rows, length, row_bytes_src;
  logic [31:0] numeric_cfg, function_mode, mask_mode;
  logic [1:0] src_dtype, src1_dtype, src2_dtype, dst_dtype;
  logic [63:0] aux_addr, beta_addr;
  logic [3:0] engine;

  always_comb begin
    // 从 inline 指令提取公共头、长度与基地址；具体运算字段随后按 opcode 覆盖。
    command_opcode = cmd_i[127:122];
    payload = cmd_i[79:0];
    header_dtype = cmd_i[81:80];
    engine = npu_cmd_engine_from_opcode(cmd_i[127:122]);
    valid_o = npu_cmd_opcode_valid(cmd_i[127:122]);
    desc_flat_o = 2048'd0;

    desc_flat_o[7:0] = 8'h01;
    desc_flat_o[15:8] = {4'd0, engine};
    desc_flat_o[31:16] = npu_desc_bytes_for_engine(engine);
    desc_flat_o[511:480] = {22'd0, cmd_i[121:112]};

    rows = {27'd0, payload[31:27]} + 1'b1;
    length = {24'd0, payload[26:19]} + 1'b1;
    row_bytes_src = storage_bytes(length, header_dtype);
    src_dtype = header_dtype;
    src1_dtype = header_dtype;
    src2_dtype = header_dtype;
    dst_dtype = header_dtype;
    numeric_cfg = 32'd0;
    function_mode = 32'd0;
    mask_mode = 32'd0;
    aux_addr = lref16_addr(payload[63:48]);
    beta_addr = 64'd0;

    desc_flat_o[64 +: 64] = lref16_addr(payload[79:64]);
    desc_flat_o[256 +: 64] = lref16_addr(payload[47:32]);
    desc_flat_o[16'h40 * 8 +: 32] = rows;
    desc_flat_o[16'h44 * 8 +: 32] = length;
    desc_flat_o[16'h48 * 8 +: 32] = length;
    desc_flat_o[16'h50 * 8 +: 32] = row_bytes_src;
    desc_flat_o[16'h5c * 8 +: 32] = storage_bytes(length, dst_dtype);
    // 零 slice role 保留单条 Complex 指令的原有执行语义。
    desc_flat_o[16'hac * 8 +: 8] = 8'd0;

    // 下列 case 保持原有 Complex opcode 编码和 descriptor 字段语义。
    unique case (command_opcode)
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
              desc_flat_o[16'haf * 8 +: 8] = {7'd0, payload[1]};
              if (payload[1]) begin
                desc_flat_o[16'h94 * 8 +: 32] = 32'hff7f_ffff;
                desc_flat_o[16'h98 * 8 +: 32] = 32'h7f7f_ffff;
              end
              valid_o = valid_o && (payload[4:2] == 3'd0) &&
                        (!payload[1] ||
                         (function_mode == 3 && src_dtype == NPU_DTYPE_INT32 &&
                          dst_dtype == NPU_DTYPE_INT32 && payload[16:9] == 0)) &&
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
                        (payload[18] || beta_addr[63:21] == 44'd0) &&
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
                        (payload[18] || beta_addr[63:21] == 44'd0);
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
                       ((src_dtype == NPU_DTYPE_INT8 || src_dtype == NPU_DTYPE_INT16) &&
                        rows == 32'd1)) &&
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
            // bit 13 选择 FP16 输入、精确宽归约、FP32 输出；旧码零保持同宽行为。
            dst_dtype = payload[13] ? NPU_DTYPE_INT32 : header_dtype;
            numeric_cfg[1:0] = header_dtype;
            numeric_cfg[3:2] = NPU_DTYPE_RESERVED;
            numeric_cfg[5:4] = NPU_DTYPE_RESERVED;
            numeric_cfg[7:6] = dst_dtype;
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
                      (payload[12:0] == 13'd0) &&
                      (!payload[13] || header_dtype == NPU_DTYPE_INT16) &&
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

    desc_flat_o[448 +: 32] = numeric_cfg;
    desc_flat_o[16'h4c * 8 +: 32] = function_mode;
    if (command_opcode == 6'd30 || command_opcode == 6'd42)
      desc_flat_o[16'h5c * 8 +: 32] = 32'd4;
    else if (command_opcode != 6'd31 && command_opcode != 6'd37 &&
             command_opcode != 6'd38 && command_opcode != 6'd39 &&
             command_opcode != 6'd40 && command_opcode != 6'd49 &&
             command_opcode != 6'd51 && command_opcode != 6'd41 &&
             command_opcode != 6'd43 && command_opcode != 6'd47)
      desc_flat_o[16'h5c * 8 +: 32] = storage_bytes(length, dst_dtype);
    desc_flat_o[16'h6c * 8 +: 32] = mask_mode;
  end
endmodule
