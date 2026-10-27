// PV行缓存：每拍最多接收一个64/128-bit beat，转换后写入4/8个独立单写单读bank。
// 覆盖信用以实际计算lane组计数，保证下一行不能覆盖尚未同步读取的旧V。
module npu_complex_pv_value_store #(
  parameter int LANES=4,
  parameter int DATA_W=64,
  parameter int BANK_BITS=$clog2(LANES),
  parameter int SLOT_BITS=6-BANK_BITS
)(
  input logic clk_i,reset_n,clear_i,
  input logic int16_i,
  input logic [5:0] exponent_i,
  input logic beat_valid_i,
  input logic beat_narrow_i,
  output logic beat_ready_o,
  input logic [DATA_W-1:0] beat_data_i,
  input logic [$clog2(DATA_W/8)-1:0] beat_byte_offset_i,
  input logic [5:0] beat_first_lane_i,
  input logic overwrite_guard_i,
  input logic [4:0] consumed_quads_i,
  input logic scalar_write_valid_i,
  input logic [5:0] scalar_write_lane_i,
  input logic [31:0] scalar_write_data_i,
  input logic read_valid_i,
  input logic [SLOT_BITS-1:0] read_addr_i,
  output logic [LANES-1:0][31:0] read_data_o,
  output logic write_pending_o
);
  localparam int OFFSET_BITS=$clog2(DATA_W/8);
  logic pending_q;
  logic [LANES-1:0] valid_q,bank_valid;
  logic [LANES-1:0][5:0] lane_q,bank_lane;
  logic [LANES-1:0][31:0] raw_q,bank_raw;
  wire [4:0] beat_bytes=(DATA_W==128 && beat_narrow_i) ? 5'd8 : 5'(DATA_W/8);
  wire [4:0] in_beat=int16_i ? (beat_bytes>>1)-(5'(beat_byte_offset_i)>>1) :
      (beat_bytes>>2)-(5'(beat_byte_offset_i)>>2);
  wire [6:0] remaining=7'd64-{1'b0,beat_first_lane_i};
  wire [4:0] count=remaining<7'(in_beat) ? remaining[4:0] : in_beat;
  wire [6:0] last_lane={1'b0,beat_first_lane_i}+7'(count)-7'd1;
  wire intake=beat_valid_i && beat_ready_o;
  assign beat_ready_o=!clear_i && (!overwrite_guard_i ||
      5'(last_lane[5:BANK_BITS])<consumed_quads_i);
  assign write_pending_o=pending_q;
  always_comb begin
    for(integer bank=0;bank<LANES;bank=bank+1)begin
      logic [BANK_BITS-1:0] delta;
      logic [OFFSET_BITS:0] offset;
      delta=BANK_BITS'(bank)-beat_first_lane_i[BANK_BITS-1:0];
      offset=(OFFSET_BITS+1)'(beat_byte_offset_i)+
          ((OFFSET_BITS+1)'(delta) << (int16_i ? 1 : 2));
      bank_valid[bank]=5'(delta)<count;
      bank_lane[bank]=beat_first_lane_i+6'(delta);
      bank_raw[bank]=int16_i ? {16'd0,16'(beat_data_i >> (offset*8))} :
          32'(beat_data_i >> (offset*8));
    end
  end
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)pending_q<=0;
    else pending_q<=!clear_i && intake;
  // pending_q是唯一提交有效位，载荷可逐拍捕获而不依赖全局ready链。
  // 下一沿的RAM写仍只消费intake对应的数据，不复位或提前发布无效载荷。
  always_ff @(posedge clk_i)begin
    valid_q<=bank_valid;lane_q<=bank_lane;raw_q<=bank_raw;
  end
  for(genvar bank=0;bank<LANES;bank=bank+1)begin:g_bank
    wire scalar_write=scalar_write_valid_i && scalar_write_lane_i[BANK_BITS-1:0]==BANK_BITS'(bank);
    npu_sync_sdp_ram #(.WIDTH(32),.DEPTH(64/LANES),.BLOCK_RAM(1'b1)) u_values(
      .clk_i,.write_valid_i(!clear_i && (scalar_write || (pending_q && valid_q[bank]))),
      .write_addr_i(scalar_write ? scalar_write_lane_i[5:BANK_BITS] : lane_q[bank][5:BANK_BITS]),
      .write_data_i(scalar_write ? scalar_write_data_i :
          (int16_i ? npu_complex_scaled_i16_pkg::scaled_i16_to_fp32(raw_q[bank][15:0],exponent_i) : raw_q[bank])),
      .read_valid_i,.read_addr_i,.read_data_o(read_data_o[bank]));
  end
  initial if((LANES!=4 && LANES!=8) || (DATA_W!=64 && DATA_W!=128) || DATA_W/16>LANES)
    $fatal(1,"invalid PV bank/beat geometry");
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && intake)begin
    assert(beat_byte_offset_i[0]==0 && (int16_i || beat_byte_offset_i[1:0]==0))
      else $fatal(1,"PV value beat is not element aligned");
  end
`endif
endmodule
