// 外置128位部分和：低64位返回时保存符号，上64位只校验全零/全一扩展。
// 保留单拍响应节拍；不增加寻址、存储端口或状态，不在未读取低字时使用旧符号。
module npu_matrix_group_requant_high_word_check(
 input wire clk_i, input wire low_capture_i,high_check_i,
 input wire [63:0] response_i, output wire invalid_o
);
 logic low_sign_q;
 always_ff @(posedge clk_i)if(low_capture_i)low_sign_q<=response_i[63];
 assign invalid_o=high_check_i && response_i!={64{low_sign_q}};
endmodule
