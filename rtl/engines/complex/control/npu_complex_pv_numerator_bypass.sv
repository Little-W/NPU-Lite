// 同步read-first分子RAM的RAW旁路。允许先读取下一行V，再等待前一行分子退休。
// 当前退休结果优先；若读RAM与写回同拍，或请求被反压，则保存旁路值直到下一次读。
module npu_complex_pv_numerator_bypass #(
  parameter int LANES=4, parameter int SLOT_BITS=6-$clog2(LANES)
) (
  input logic clk_i,reset_n,clear_i,
  input logic read_i,input logic [SLOT_BITS-1:0] read_slot_i,
  input logic operand_valid_i,input logic [SLOT_BITS-1:0] operand_slot_i,
  input logic operand_pending_i,
  input logic retire_i,input logic [SLOT_BITS-1:0] retire_slot_i,
  input logic [LANES-1:0][31:0] retire_data_i,
  output logic operand_ready_o,bypass_valid_o,
  output logic [LANES-1:0][31:0] bypass_data_o
);
  logic saved_valid_q;
  logic [LANES-1:0][31:0] saved_data_q;
  wire live=retire_i && retire_slot_i==operand_slot_i;
  assign operand_ready_o=!operand_pending_i || live;
  assign bypass_valid_o=live || saved_valid_q;
  assign bypass_data_o=live ? retire_data_i : saved_data_q;
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)saved_valid_q<=0;
    else if(clear_i)saved_valid_q<=0;
    else if(read_i)saved_valid_q<=retire_i && retire_slot_i==read_slot_i;
    else if(live && operand_valid_i)saved_valid_q<=1;
  end
  always_ff @(posedge clk_i)
    if((read_i && retire_i && retire_slot_i==read_slot_i) ||
        (!read_i && live && operand_valid_i))saved_data_q<=retire_data_i;
endmodule
