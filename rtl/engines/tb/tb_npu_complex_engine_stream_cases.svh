// Included only by COMPLEX_PIPELINED_TEST; use the enclosing L1 and oracle.
  task automatic check_long_online_pv;
begin
      integer long_cycles;
      put32('h38,32'h0000_108f);
      put32('h44,32'd128); put32('h48,32'd128);
      put32('h50,32'd256); put32('h54,32'd128);
      put32('hac,32'd127); put64('h10,64'h10000);
      for(integer score=0;score<128;score++) begin
        l1_put16('h500+score*2,16'd0);
        for(integer lane=0;lane<64;lane++)
          l1_put16('h10000+score*128+lane*2,16'(lane-32+(score%8)));
      end
      for(integer mode=0;mode<3;mode++) begin
        put8('h9f,8'(mode));
        submit_and_measure(NPU_STATUS_SUCCESS,long_cycles);
        $display("ONLINE_PV_LONG128 mode=%0d cycles=%0d",
                 mode,long_cycles);
      end
      for(integer lane=0;lane<64;lane++) begin
        logic[31:0] expected_lane;
        expected_lane=fp32_mul(fp32_from_int(64'(lane*2-57)),32'h3f00_0000);
        if(l1_get32('h8010+lane*4)!=expected_lane)
          $fatal(1,"long128 PV lane=%0d result=%h expected=%h",lane,
                 l1_get32('h8010+lane*4),expected_lane);
      end
      $display("ONLINE_PV_ALL64_LONG128_PASS");
    end
  endtask

  task automatic check_long_mixed;
    integer long_cycles;
    // Long stream: preserve every output while exposing slot residency limits.
    for (int kind = 0; kind < 3; kind++) begin
      for (int row = 0; row < 4; row++) begin
        for (int lane = 0; lane < 256; lane++) begin
          if (kind == 0) begin
            l1_put32('h40000 + row*1024 + lane*4, 32'h3f800000);
            l1_put32('h44000 + row*1024 + lane*4, 32'h40000000);
            l1_put32('h48000 + row*1024 + lane*4, 32'h40400000);
          end else begin
            l1_put16('h40000 + row*512 + lane*2, kind==1 ? 16'h3c00 : 16'd16);
            l1_put16('h44000 + row*512 + lane*2, kind==1 ? 16'h4000 : 16'd32);
            l1_put16('h48000 + row*512 + lane*2, kind==1 ? 16'h4200 : 16'd48);
          end
        end
      end
      setup_fp_task(NPU_COMPLEX_MIXED_FMA, 32'd21,
        64'h40000,64'h44000,64'd0,64'h48000,32'd256,
        32'd0,32'd0,32'd0,32'd0,32'd0);
      put32('h38, kind==0 ? 32'h108a : 32'h10cf);
      put32('h40,32'd4);
      put32('h50, kind==0 ? 32'd1024 : 32'd512);
      put32('h54, kind==0 ? 32'd1024 : 32'd512);
      put32('h5c, kind==0 ? 32'd1024 : 32'd512);
      if(kind==2) put32('hac,32'h0213);
      submit_and_measure(NPU_STATUS_SUCCESS,long_cycles);
      if(done_progress != 1024) $fatal(1,"long mixed progress=%0d",done_progress);
      for (int row = 0; row < 4; row++)
        for (int lane = 0; lane < 256; lane++)
          if (kind==0) begin
            if(l1_get32('h48000+row*1024+lane*4)!=32'h40a00000)
              $fatal(1,"long FP32 mixed row=%0d lane=%0d",row,lane);
          end else if({l1.mem['h48001+row*512+lane*2],l1.mem['h48000+row*512+lane*2]} !=
                         (kind==1 ? 16'h4500 : 16'd80))
              $fatal(1,"long FP16 mixed kind=%0d row=%0d lane=%0d",kind,row,lane);
      $display("COMPLEX_LONG_MIXED kind=%0d rows=4 length=256 cycles=%0d",kind,long_cycles);
    end
  endtask
