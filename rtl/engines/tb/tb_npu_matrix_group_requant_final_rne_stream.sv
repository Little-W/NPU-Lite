module tb_npu_matrix_group_requant_final_rne_stream;
  logic clk=0,reset_n=0;
  always #5 clk=~clk;
  logic old_start=0,new_start=0,old_ready,new_ready,old_valid,new_valid;
  logic signed [94:0] old_raw,new_raw,raw[0:511];
  logic [7:0] old_shift,new_shift,shift[0:511];
  logic signed [15:0] old_code,new_code,code[0:511];
  logic old_sat,new_sat,old_err,new_err,sat[0:511];
  integer got=0,cycles=0,first_cycle,last_cycle;
  npu_matrix_group_requant_final_rne reference_rne(.clk_i(clk),.reset_n,.start_i(old_start),
    .raw_i(old_raw),.output_shift_i(old_shift),.ready_o(old_ready),.result_valid_o(old_valid),
    .code_o(old_code),.saturated_o(old_sat),.overflow_o(old_err));
  npu_matrix_group_requant_final_rne #(.PIPELINED(1)) stream_rne(.clk_i(clk),.reset_n,.start_i(new_start),
    .raw_i(new_raw),.output_shift_i(new_shift),.ready_o(new_ready),.result_valid_o(new_valid),
    .code_o(new_code),.saturated_o(new_sat),.overflow_o(new_err));
  always @(negedge clk)begin
    cycles++;
    if(new_valid)begin
      if(got>=512 || new_code!==code[got] || new_sat!==sat[got] || new_err)
        $fatal(1,"RNE stream mismatch item=%0d got=%0d expected=%0d sat=%0d/%0d",got,new_code,code[got],new_sat,sat[got]);
      if(got==0)first_cycle=cycles;
      last_cycle=cycles;got++;
    end
  end
  initial begin
    old_raw=0;new_raw=0;old_shift=0;new_shift=0;
    for(integer i=0;i<512;i++)begin
      raw[i]={31'($urandom),$urandom,$urandom};shift[i]=8'(i%256);
      if(i<128)raw[i]=95'sd1<<<(i%94);
      if(i>=128 && i<256)raw[i]=-(95'sd1<<<(i%94));
      if(i>=256 && i<384)begin
        shift[i]=8'(i%80+1);
        raw[i]=(95'sd3<<<shift[i])+(95'sd1<<<(shift[i]-1));
        if(i[0])raw[i]=-raw[i];
      end
    end
    repeat(2)@(negedge clk);reset_n=1;
    for(integer i=0;i<512;i++)begin
      @(negedge clk);old_raw=raw[i];old_shift=shift[i];old_start=1;
      @(negedge clk);old_start=0;
      while(!old_valid)@(negedge clk);
      code[i]=old_code;sat[i]=old_sat;
      if(old_err)$fatal(1,"unexpected reference error");
      @(negedge clk);
    end
    for(integer i=0;i<512;i++)begin
      @(posedge clk);#1;
      if(!new_ready)$fatal(1,"RNE pipeline blocked");
      new_raw=raw[i];new_shift=shift[i];new_start=1;
    end
    @(posedge clk);#1;new_start=0;
    repeat(6)@(negedge clk);
    if(got!=512 || last_cycle-first_cycle!=511)$fatal(1,"RNE stream lost throughput got=%0d span=%0d",got,last_cycle-first_cycle);
    $display("FINAL_RNE_STREAM_PASS results=%0d output_interval=1",got);$finish;
  end
endmodule
