// 两份小型列参数寄存器：当前组读取、下一组写入互不覆盖。
// 每列 47 bit = Q31 multiplier + shift + signed zero-point；不保存任何张量。
module npu_matrix_group_profile_buffer (
  input logic clk_i,reset_n,
  input logic read_bank_i,write_bank_i,
  input logic [15:0] capture_mask_i,
  input logic [0:1][46:0] capture_data_i,
  output logic [0:15][46:0] read_data_o
);
  for(genvar column=0;column<16;column++)begin:g_column
    logic [46:0] value_q[0:1];
    for(genvar bank=0;bank<2;bank++)begin:g_bank
      always_ff @(posedge clk_i or negedge reset_n)
        if(!reset_n)value_q[bank]<='0;
        else if(capture_mask_i[column] && write_bank_i==1'(bank))
          value_q[bank]<=capture_data_i[column%2];
    end
    assign read_data_o[column]=value_q[read_bank_i];
  end
endmodule
