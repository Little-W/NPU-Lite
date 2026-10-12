// 三操作数压缩为 sum/carry；不作进位传播，结果满足模 2^WIDTH 的 a+b+c。
module npu_carry_save_adder #(parameter int WIDTH=64)(
 input wire [WIDTH-1:0] a_i,b_i,c_i,
 output wire [WIDTH-1:0] sum_o,carry_o
);
 assign sum_o=a_i^b_i^c_i;
 assign carry_o=((a_i&b_i)|(a_i&c_i)|(b_i&c_i))<<1;
endmodule
