// 对照独立生成的 IEEE 精确值/RNE golden，连续发射并核对每拍 tag 与完整输出。
module tb_npu_complex_float_to_fixed_word;
  logic clk=0,reset_n=0,clear=0,valid=0,half_mode=0;
  logic [4:0] fraction;
  logic [63:0] data,result;
  logic [31:0] tag,result_tag;
  logic result_valid;
  logic [133:0] vectors[700000];
  integer count,sent=0,received=0,cycles=0,first_result=-1,last_result=-1;
  string vector_file;
  npu_complex_float_to_fixed_word_pipeline #(.TAG_W(32)) dut(
    .clk_i(clk),.reset_n,.clear_i(clear),.valid_i(valid),.fp16_i(half_mode),
    .fraction_bits_i(fraction),.data_i(data),.tag_i(tag),
    .valid_o(result_valid),.data_o(result),.tag_o(result_tag));
  always #5 clk=~clk;
  always @(posedge clk)if(reset_n)begin
    cycles++;
    if(result_valid)begin
      if(result_tag!=32'(received) || result!==vectors[received][63:0])
        $fatal(1,"word conversion index=%0d tag=%0d actual=%016x expected=%016x control=%02x input=%016x",
          received,result_tag,result,vectors[received][63:0],vectors[received][133:128],vectors[received][127:64]);
      if(first_result<0)first_result=cycles;
      if(last_result>=0 && cycles!=last_result+1)$fatal(1,"word conversion output bubble");
      last_result=cycles;received++;
    end
  end
  initial begin
    if(!$value$plusargs("vectors=%s",vector_file) || !$value$plusargs("count=%d",count) || count<1 || count>700000)
      $fatal(1,"vectors and valid count required");
    $readmemh(vector_file,vectors,0,count-1);
    repeat(4)@(negedge clk);reset_n=1;
    for(sent=0;sent<count;sent++)begin
      @(negedge clk);valid=1;half_mode=vectors[sent][133];
      fraction=vectors[sent][132:128];data=vectors[sent][127:64];tag=32'(sent);
    end
    @(negedge clk);valid=0;
    repeat(6)@(negedge clk);
    if(received!=count || last_result-first_result+1!=count)$fatal(1,"pipeline did not drain");
    // 清除未完成的转换，不允许旧 tag 在下一次任务中返回。
    @(negedge clk);valid=1;tag=32'hdeadbeef;
    @(negedge clk);clear=1;valid=0;
    @(negedge clk);clear=0;
    repeat(5)begin @(negedge clk);if(result_valid)$fatal(1,"clear leaked an old conversion");end
    $display("COMPLEX_FLOAT_FIXED_WORD_PASS beats=%0d issue_interval=1 output_interval=1",received);
    $finish;
  end
endmodule
