    // CModel 的非均匀 896 维全局 RMS 与 raw-SiLU 向量，逐 bit 比较。
    // 没有预生成 fixture 时保持通用回归；验收必须传 precision_vectors。
    begin : hardware_float_reference_cases
      string vector_file;
      logic [31:0] words [0:3613];
      integer pass_index, slice_index, count, start_index, index;
      integer measured_cycles, address_region, base_offset;
      if ($value$plusargs("precision_vectors=%s", vector_file)) begin
        $readmemh(vector_file, words);
        for (address_region = 0; address_region < 2; address_region++) begin
        base_offset = address_region * 1048576;
        for (index = 0; index < 896; index++) begin
          l1_put32((base_offset+'h20000) + index * 4, words[index]);
          l1_put32((base_offset+'h22000) + index * 4, words[896 + index]);
          l1_put32((base_offset+'h24000) + index * 4, 32'hdead_beef);
        end
        for (pass_index = 0; pass_index < 2; pass_index++) begin
          for (slice_index = 0; slice_index < 4; slice_index++) begin
            start_index = slice_index * 256;
            count = slice_index == 3 ? 128 : 256;
            setup_fp_task(NPU_COMPLEX_NORM, 32'd6,
              (64'(base_offset)+64'h20000) + 64'(start_index * 4),
              (64'(base_offset)+64'h22000) + 64'(start_index * 4), 64'd0,
              (64'(base_offset)+64'h24000) + 64'(start_index * 4), 32'(count),
              32'h3f80_0000, 32'h3f80_0000, 32'd0,
              32'h3f80_0000, 32'h3586_37bd);
            put32('h38, 32'h0001_308a);
            put32('h50, 32'(count * 4));
            put32('h54, 32'(count * 4));
            put32('h5c, 32'(count * 4));
            put8('hac, pass_index == 0
                ? (slice_index == 3 ? 8'd2 : 8'd1)
                : (slice_index == 3 ? 8'd6 : 8'd5));
            put8('haf, 8'd1);
            submit_and_measure(NPU_STATUS_SUCCESS, measured_cycles);
            $display("RTL_CMODEL_RMS896_SLICE pass=%0d slice=%0d cycles=%0d", pass_index, slice_index, measured_cycles);
            if (done_progress != (pass_index == 0 ? 0 : 64'(count)))
              $fatal(1, "RTL/CModel RMS896 slice progress mismatch");
          end
        end
        for (index = 0; index < 896; index++)
          if (l1_get32((base_offset+'h24000) + index * 4) !== words[1792 + index])
            $fatal(1, "RTL/CModel RMS896 bit mismatch index=%0d got=%08x expected=%08x",
                index, l1_get32((base_offset+'h24000) + index * 4), words[1792 + index]);
        for (index = 0; index < 7; index++)
          l1_put32((base_offset+'h28000) + index * 4, words[2688 + index]);
        setup_fp_task(NPU_COMPLEX_ACT, 32'd3, (64'(base_offset)+64'h28000), 64'd0,
            64'd0, (64'(base_offset)+64'h28200), 32'd7, 32'h3f80_0000,
            32'd0, 32'd0, 32'h3f80_0000, 32'd0);
        put32('h38, 32'h0001_3082);
        put32('h50, 32'd32); put32('h5c, 32'd32);
        put32('h94, 32'hff7f_ffff); put32('h98, 32'h7f7f_ffff);
        put8('haf, 8'd1);
        submit_and_measure(NPU_STATUS_SUCCESS, measured_cycles);
        for (index = 0; index < 7; index++)
          if (l1_get32((base_offset+'h28200) + index * 4) !== words[2695 + index])
            $fatal(1, "RTL/CModel raw SiLU bit mismatch index=%0d got=%08x expected=%08x",
                index, l1_get32((base_offset+'h28200) + index * 4), words[2695 + index]);
        // 非平凡 absmax/clip，覆盖 MUL->MUL->RECIP->MUL->RNE 的每次舍入。
        for (index = 0; index < 896; index++)
          l1_put32((base_offset+'h20000) + index * 4, words[index]);
        for (index = 0; index < 16; index++)
          l1_put32((base_offset+'h26000) + index * 4, 32'd0);
        l1_put32((base_offset+'h26000), 32'h5354_344d);
        l1_put32((base_offset+'h26004), 32'd2); l1_put32((base_offset+'h2600c), 32'd1);
        l1_put32((base_offset+'h26014), 32'h3f7a_e148); // FP32 0.98
        setup_fp_task(NPU_COMPLEX_DYNAMIC_A8, 32'd24,
            (64'(base_offset)+64'h20000), (64'(base_offset)+64'h26000), 64'd0, (64'(base_offset)+64'h28000), 32'd896,
            32'd0, 32'd0, 32'd0, 32'd0, 32'd0);
        put32('h38, 32'h0001_1046);
        put32('h50, 32'd3584); put32('h54, 32'd64); put32('h5c, 32'd896);
        submit_and_measure(NPU_STATUS_SUCCESS, measured_cycles);
        for (index = 0; index < 896; index++)
          if (l1.mem[(base_offset+'h28000) + index] !== words[2702 + index][7:0])
            $fatal(1, "RTL/CModel dynamic A8 bit mismatch index=%0d got=%02x expected=%02x",
                index, l1.mem[(base_offset+'h28000) + index], words[2702 + index][7:0]);
        for (index = 0; index < 8; index++)
          if (l1_get32((base_offset+'h26000) + index * 4) !== words[3598 + index])
            $fatal(1, "RTL/CModel dynamic A8 state mismatch word=%0d", index);
        $display("RTL_CMODEL_HARDWARE_FLOAT_REFERENCE_PASS RMS896 SILU7 A8_896 base=%h",base_offset);
        end
      end
    end
