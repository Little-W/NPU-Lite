// INT16乘六位有符号2的幂：结果正规且有效位不超过16，精确编码FP32，无舍入。
package npu_complex_scaled_i16_pkg;
  function automatic [31:0] scaled_i16_to_fp32(
    input logic [15:0] value,input logic [5:0] exponent
  );
    logic [15:0] magnitude;
    logic [3:0] highest;
    logic [31:0] shifted;
    logic signed [8:0] exp_field;
    begin
      magnitude=value[15] ? ~value+16'd1 : value;
      highest=0;
      for(integer b=0;b<16;b=b+1)if(magnitude[b])highest=4'(b);
      shifted={16'd0,magnitude} << (23-highest);
      exp_field=9'sd127+$signed({5'd0,highest})+$signed({{3{exponent[5]}},exponent});
      scaled_i16_to_fp32=value==0 ? 32'd0 : {value[15],exp_field[7:0],shifted[22:0]};
    end
  endfunction
endpackage
