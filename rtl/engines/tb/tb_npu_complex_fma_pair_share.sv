module tb_npu_complex_fma_pair_share;
  logic clk=0, reset_n=0, clear=0;
  always #5 clk=~clk;
  logic [3:0] sv, sr, mv, mr;
  logic [255:0] sa,sb,sc,result;
  logic [23:0] tags,rtags;
  logic [1:0] pv,pr,rv,rr;
  logic [127:0] pa,pb,pc,rd;
  logic [45:0] pt,rt;
  integer sent=0, received=0, cycles=0, pair_sent=0;
  integer wp[2]='{0,0}, rp[2]='{0,0};
  logic [63:0] data_q[2][128];
  logic [22:0] tag_q[2][128];
  integer delay_q[2][128];
  logic [31:0] rng=32'h937481ab;
  logic [1:0] ready_bits;
  integer goal=96;
  logic final_run=0;
  logic steady=0;
  npu_complex_fma_pair_share dut (
    .clk_i(clk), .reset_n(reset_n), .clear_i(clear),
    .s_valid_i(sv), .s_ready_o(sr), .s_a_i(sa),.s_b_i(sb),.s_c_i(sc),
    .s_tag_i(tags),.m_valid_o(mv),.m_ready_i(mr),.m_result_o(result),.m_tag_o(rtags),
    .p_valid_o(pv),.p_ready_i(pr),.p_a_o(pa),.p_b_o(pb),.p_c_o(pc),.p_tag_o(pt),
    .r_valid_i(rv),.r_ready_o(rr),.r_result_i(rd),.r_tag_i(rt)
  );
  always_comb begin
    sv={4{sent<goal && (steady || rng[0])}};
    for (integer lane=0;lane<4;lane++) begin
      sa[lane*64 +:64]=64'(sent*16+lane+1);
      sb[lane*64 +:64]=64'(sent*7+lane+3);
      sc[lane*64 +:64]=64'(sent*11+lane+9);
      tags[lane*6 +:6]=6'(sent*4+lane);
    end
    mr=steady ? 4'b1111 : rng[8:5];
    for (integer port_index=0;port_index<2;port_index++) begin
      pr[port_index]=(steady || ready_bits[port_index]) && wp[port_index]-rp[port_index]<96;
      rv[port_index]=wp[port_index]>rp[port_index] &&
          delay_q[port_index][rp[port_index]%128]==0;
      rd[port_index*64 +:64]=data_q[port_index][rp[port_index]%128];
      rt[port_index*23 +:23]=tag_q[port_index][rp[port_index]%128];
    end
  end
  always @(negedge clk) if (reset_n) begin
    rng={rng[30:0],rng[31]^rng[21]^rng[1]^rng[0]};
    ready_bits=rng[4:3];
  end
  always @(posedge clk) if (reset_n && !clear) begin
    cycles=cycles+1;
    if ((&sv)&&(&sr)) sent<=sent+1;
    if ((&pv)&&(&pr)) begin
      for (integer port_index=0;port_index<2;port_index++) begin
        integer group_index, lane_index;
        group_index=pair_sent/2;
        lane_index=(pair_sent%2)*2+port_index;
        assert(pa[port_index*64 +:64]==64'(group_index*16+lane_index+1));
        assert(pb[port_index*64 +:64]==64'(group_index*7+lane_index+3));
        assert(pc[port_index*64 +:64]==64'(group_index*11+lane_index+9));
        assert(pt[port_index*23 +:6]==6'(group_index*4+lane_index));
        assert(pt[port_index*23+6]==1'(pair_sent%2));
        data_q[port_index][wp[port_index]%128]<=pa[port_index*64 +:64]+
            pb[port_index*64 +:64]+pc[port_index*64 +:64];
        tag_q[port_index][wp[port_index]%128]<=pt[port_index*23 +:23];
        delay_q[port_index][wp[port_index]%128]<=steady ? 0 : integer'(rng[12:10])+port_index;
        wp[port_index]<=wp[port_index]+1;
      end
      pair_sent<=pair_sent+1;
    end
    if ((&mv)&&(&mr)) begin
      for (integer lane=0;lane<4;lane++) begin
        assert(result[lane*64 +:64]==64'(received*34+lane*3+13))
          else $fatal(1,"result mismatch group=%0d lane=%0d",received,lane);
        assert(rtags[lane*6 +:6]==6'(received*4+lane))
          else $fatal(1,"tag mismatch group=%0d lane=%0d",received,lane);
      end
      received<=received+1;
    end
    for (integer port_index=0;port_index<2;port_index++) begin
      if(rv[port_index]&&rr[port_index]) rp[port_index]<=rp[port_index]+1;
      else if(wp[port_index]>rp[port_index]&&delay_q[port_index][rp[port_index]%128]>0)
        delay_q[port_index][rp[port_index]%128]<=delay_q[port_index][rp[port_index]%128]-1;
    end
    if (received+1==goal && ((&mv)&&(&mr))) begin
      assert(pair_sent==2*goal && sent==goal);
      $display("PAIR_SHARE_RANDOM_PASS groups=%0d pairs=%0d cycles=%0d",received+1,pair_sent,cycles);
      if (final_run) $finish;
    end
    if(cycles>20000) $fatal(1,"serializer timeout sent=%0d received=%0d",sent,received);
  end
  initial begin
    ready_bits=0;
    steady=$test$plusargs("steady");
    repeat(3) @(negedge clk);
    reset_n=1;
    wait(received==goal);
    // Reset the test source/sinks at a task boundary, then clear after a
    // phase-zero response is cached with a physical pair still outstanding.
    @(negedge clk);
    clear=1;
    sent=0; received=0; pair_sent=0;
    for(integer port_index=0;port_index<2;port_index++) begin
      wp[port_index]=0; rp[port_index]=0;
    end
    @(negedge clk); clear=0;
    wait(dut.g_pair.first_valid_q);
    @(negedge clk); clear=1;
    sent=0; received=0; pair_sent=0;
    for(integer port_index=0;port_index<2;port_index++) begin
      wp[port_index]=0; rp[port_index]=0;
    end
    @(negedge clk);
    assert(!dut.g_pair.first_valid_q && !dut.g_pair.request_valid_q)
      else $fatal(1,"clear did not flush the private group state");
    goal=32; final_run=1; clear=0;
    $display("PAIR_SHARE_CLEAR_IN_FLIGHT_PASS");
  end
endmodule
