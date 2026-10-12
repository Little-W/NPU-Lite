module tb_npu_unsigned_round_shift;
  logic [56:0] magnitude;
  logic [7:0] shift;
  wire [6:0] quotient;
  wire upper,guard,sticky;
  logic [56:0] golden_shift;
  logic golden_guard,golden_sticky;
  logic [63:0] rng=64'h59148badfde90213;
  integer checks=0;
  npu_unsigned_round_shift dut(.magnitude_i(magnitude),.shift_i(shift),
    .quotient_o(quotient),.upper_nonzero_o(upper),.guard_o(guard),.sticky_o(sticky));
  task automatic check(input logic [56:0] value,input logic [7:0] amount);
    magnitude=value;shift=amount; #1;
    golden_shift=amount>=57 ? 57'd0 : value>>amount;
    golden_guard=0;golden_sticky=0;
    if(amount!=0 && amount<=57)begin
      golden_guard=value[amount-1];
      for(integer b=0;b<57;b++)if(b<int'(amount)-1)golden_sticky|=value[b];
    end
    if({upper,quotient,guard,sticky}!==
       {(|golden_shift[56:7]),golden_shift[6:0],golden_guard,golden_sticky})
      $fatal(1,"shift mismatch value=%h amount=%d",value,amount);
    checks++;
  endtask
  initial begin
    for(integer amount=0;amount<256;amount++)begin
      check(0,8'(amount));check('1,8'(amount));
      for(integer bit_index=0;bit_index<57;bit_index++)begin
        check(57'd1<<bit_index,8'(amount));
        check((57'd1<<bit_index)-1,8'(amount));
      end
    end
    for(integer sample=0;sample<200000;sample++)begin
      rng=rng^(rng<<13);rng=rng^(rng>>7);rng=rng^(rng<<17);
      check(rng[56:0],rng[63:56]);
    end
    $display("ROUND_SHIFT_PASS checks=%0d",checks);$finish;
  end
endmodule
