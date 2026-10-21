// 两个独立 1R1W bank：256-bit fetch 一拍写入两条 cmd128，调度侧每拍读一条。
// 指令的绝对序号与指令一起保存，跳过和循环不能依赖容易同时更新的计数器差值。
module npu_program_command_store #(
  parameter int unsigned COMMANDS=16,
  localparam int PTR_W=(COMMANDS<=1)?1:$clog2(COMMANDS),
  localparam int ROWS=COMMANDS/2,
  localparam int ROW_W=(ROWS<=1)?1:$clog2(ROWS)
)(
  input logic clk_i,
  input logic [1:0] write_count_i,
  input logic [PTR_W-1:0] write_slot_i,
  input logic [255:0] write_data_i,input logic [31:0] write_index_i,
  input logic read_valid_i,input logic [PTR_W-1:0] read_slot_i,
  output logic [127:0] read_data_o,output logic [31:0] read_index_o
);
  logic read_bank_q;
  logic [159:0] bank_data[2];
  initial if(COMMANDS<2 || COMMANDS%2!=0)$fatal(1,"command store requires an even capacity");
  always_ff @(posedge clk_i)if(read_valid_i)read_bank_q<=read_slot_i[0];
  assign {read_index_o,read_data_o}=bank_data[read_bank_q];
  for(genvar bank=0;bank<2;bank++)begin:g_bank
    wire second_word=write_slot_i[0]!=1'(bank);
    wire [PTR_W:0] next_slot={1'b0,write_slot_i}+{{PTR_W{1'b0}},second_word};
    wire [PTR_W:0] wrapped_slot=next_slot>=(PTR_W+1)'(COMMANDS)
      ? next_slot-(PTR_W+1)'(COMMANDS) : next_slot;
    npu_sync_sdp_ram #(.WIDTH(160),.DEPTH(ROWS),.BLOCK_RAM(1)) u_ram(
      .clk_i,.write_valid_i(write_count_i>{1'b0,second_word}),
      .write_addr_i(ROW_W'(wrapped_slot>>1)),
      .write_data_i({write_index_i+32'(second_word),write_data_i[second_word*128+:128]}),
      .read_valid_i(read_valid_i && read_slot_i[0]==1'(bank)),
      .read_addr_i(ROW_W'(read_slot_i>>1)),.read_data_o(bank_data[bank]));
  end
endmodule
