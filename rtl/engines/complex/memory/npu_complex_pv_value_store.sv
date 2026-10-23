// PV单行输入存储：beat解包→寄存→精确INT16/FP32转换→四bank同步RAM。
// 覆盖保护按四通道事务授权，可在旧V已被计算流水接收后安全复用对应槽位。
module npu_complex_pv_value_store (
  input logic clk_i,reset_n,clear_i,
  input logic int16_i,
  input logic [5:0] exponent_i,
  input logic beat_valid_i,
  output logic beat_ready_o,
  input logic [63:0] beat_data_i,
  input logic [2:0] beat_byte_offset_i,
  input logic [5:0] beat_first_lane_i,
  input logic overwrite_guard_i,
  input logic [4:0] consumed_quads_i,
  input logic scalar_write_valid_i,
  input logic [5:0] scalar_write_lane_i,
  input logic [31:0] scalar_write_data_i,
  input logic read_valid_i,
  input logic [3:0] read_addr_i,
  output logic [3:0][31:0] read_data_o,
  output logic write_pending_o
);
  logic pending_q;
  logic [3:0] valid_q;
  logic [3:0][5:0] lane_q;
  logic [3:0][31:0] raw_q;
  wire [2:0] in_beat=int16_i ? 3'd4-{1'b0,beat_byte_offset_i[2:1]} :
      3'd2-{2'b0,beat_byte_offset_i[2]};
  wire [6:0] remaining=7'd64-{1'b0,beat_first_lane_i};
  wire [2:0] count=remaining<{4'd0,in_beat} ? remaining[2:0] : in_beat;
  logic [3:0] bank_valid;
  logic [3:0][5:0] bank_lane;
  logic [3:0][31:0] bank_raw;
  wire [6:0] last_lane={1'b0,beat_first_lane_i}+{4'd0,count}-7'd1;
  wire intake=beat_valid_i && beat_ready_o;
  assign beat_ready_o=!clear_i && (!overwrite_guard_i ||
      {1'b0,last_lane[5:2]}<consumed_quads_i);
  assign write_pending_o=pending_q;

  always_comb begin
    for(integer bank=0;bank<4;bank=bank+1)begin
      logic [1:0] delta;
      logic [2:0] offset;
      delta=2'(bank)-beat_first_lane_i[1:0];
      offset=beat_byte_offset_i+(int16_i ? {delta,1'b0} : {delta[0],2'b00});
      bank_valid[bank]={1'b0,delta}<count;
      bank_lane[bank]=beat_first_lane_i+{4'd0,delta};
      bank_raw[bank]=int16_i ? {16'd0,16'(beat_data_i >> {offset[2:1],4'b0000})} :
          (offset[2] ? beat_data_i[63:32] : beat_data_i[31:0]);
    end
  end
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)pending_q<=0;
    else pending_q<=!clear_i && intake;
  always_ff @(posedge clk_i)if(intake)begin
    valid_q<=bank_valid;lane_q<=bank_lane;raw_q<=bank_raw;
  end
  for(genvar bank=0;bank<4;bank=bank+1)begin:g_bank
    wire scalar_write=scalar_write_valid_i && scalar_write_lane_i[1:0]==2'(bank);
    // 不增加读级数或改变覆盖信用，只固定为同步BRAM载荷。
    npu_sync_sdp_ram #(.WIDTH(32),.DEPTH(16),.BLOCK_RAM(1'b1)) u_values(
      .clk_i,.write_valid_i(!clear_i && (scalar_write || (pending_q && valid_q[bank]))),
      .write_addr_i(scalar_write ? scalar_write_lane_i[5:2] : lane_q[bank][5:2]),
      .write_data_i(scalar_write ? scalar_write_data_i :
          (int16_i ? npu_complex_scaled_i16_pkg::scaled_i16_to_fp32(raw_q[bank][15:0],exponent_i) : raw_q[bank])),
      .read_valid_i,.read_addr_i,.read_data_o(read_data_o[bank]));
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && intake)begin
    assert(beat_byte_offset_i[0]==0 && (int16_i || beat_byte_offset_i[1:0]==0))
      else $fatal(1,"PV value beat is not element aligned");
  end
`endif
endmodule
