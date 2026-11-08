module tb_npu_complex_exact_requant_pipeline;
  logic clk=0,reset_n=0,valid=0;
  always #2.5 clk=~clk;
  logic [31:0] x,scale;
  logic signed [31:0] zero_point;
  logic [6:0] tag;
  wire done,exceptional;
  wire signed [33:0] result;
  wire [6:0] result_tag;
  npu_complex_exact_requant_pipeline dut(
    .clk_i(clk),.reset_n,.valid_i(valid),.value_i(x),.scale_i(scale),
    .zero_point_i(zero_point),.tag_i(tag),.valid_o(done),
    .exceptional_o(exceptional),.value_o(result),.tag_o(result_tag));
  integer lo[0:30000],hi[0:30000],expected[0:30000],error[0:30000];
  logic [6:0] tags[0:30000];
  integer fd,fields,head=0,tail=0,checked=0,canceled=0,cycle=0;
  integer a,b,c,d,e;
  longint signed clamped;
  bit eof=0,reset_tested=0,full_rate=0;
  string filename;
  initial begin
    reset_tested=$test$plusargs("skip_reset");
    full_rate=$test$plusargs("continuous");
    if(!$value$plusargs("vectors=%s",filename))$fatal(1,"missing vectors");
    fd=$fopen(filename,"r");if(fd==0)$fatal(1,"cannot open vectors");
    repeat(4)@(negedge clk);reset_n=1;
    while(!eof || head!=tail)begin
      @(negedge clk);cycle++;
      if(done)begin
        if(head==tail)$fatal(1,"ghost result after reset");
        if(exceptional!==1'(error[head]) || result_tag!==tags[head])$fatal(1,"invalid/tag mismatch %0d",head);
        clamped=64'($signed(result));
        if(clamped<64'(lo[head]))clamped=64'(lo[head]);
        if(clamped>64'(hi[head]))clamped=64'(hi[head]);
        if(!exceptional && clamped!=64'(expected[head]))$fatal(1,"QFR2 code %0d expected=%0d actual=%0d",head,expected[head],clamped);
        head++;checked++;
      end
      valid=0;
      if(!reset_tested && tail>=500)begin
        reset_n=0;canceled=tail-head;head=tail;reset_tested=1;
        repeat(3)@(negedge clk);reset_n=1;
      end else if(!eof && (full_rate || (cycle%7!=2 && cycle%7!=5)))begin
        fields=$fscanf(fd,"%h %h %d %d %d %d %d\n",x,scale,zero_point,a,b,c,d);
        if(fields==7)begin
          tag=7'(tail);tags[tail]=tag;lo[tail]=a;hi[tail]=b;expected[tail]=c;error[tail]=d;
          tail++;valid=1;
        end else eof=1;
      end
      if(cycle>100000)$fatal(1,"QFR2 pipeline timed out");
    end
    if(checked+canceled!=tail || !reset_tested)$fatal(1,"coverage mismatch");
    $display("PASS QFR2 pipeline checked=%0d reset_canceled=%0d accepted=%0d continuous=%0d",checked,canceled,tail,full_rate);
    $finish;
  end
endmodule
