// 有符号INT8定宽归约树：每级只做两输入加法，每拍可接收一个完整beat。
// 载荷不复位，valid在clear/复位时清空；输出无反压，由调用方保证每拍可消费。
module npu_signed_byte_sum_pipeline #(
  parameter int BYTES=32,
  localparam int STAGES=$clog2(BYTES),
  localparam int SUM_BITS=8+STAGES
)(
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i,input logic [BYTES*8-1:0] s_data_i,
  output logic m_valid_o,output logic signed [SUM_BITS-1:0] m_sum_o
);
  logic [STAGES-1:0] valid_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)valid_q<='0;
    else if(clear_i)valid_q<='0;
    else valid_q<={valid_q[STAGES-2:0],s_valid_i};
  for(genvar level=0;level<STAGES;level++)begin:g_level
    localparam int WIDTH=9+level;
    localparam int COUNT=BYTES>>(level+1);
    logic signed [WIDTH-1:0] sum_q[COUNT];
    for(genvar entry=0;entry<COUNT;entry++)begin:g_entry
      if(level==0)begin:g_first
        always_ff @(posedge clk_i)if(s_valid_i && !clear_i)
          sum_q[entry]<=$signed(s_data_i[entry*16+:8])+$signed(s_data_i[entry*16+8+:8]);
      end else begin:g_follow
        always_ff @(posedge clk_i)if(valid_q[level-1] && !clear_i)
          sum_q[entry]<=g_level[level-1].sum_q[2*entry]+g_level[level-1].sum_q[2*entry+1];
      end
    end
  end
  assign m_valid_o=valid_q[STAGES-1];
  assign m_sum_o=g_level[STAGES-1].sum_q[0];
  initial if(BYTES<4 || BYTES>128 || (BYTES&(BYTES-1))!=0)
    $fatal(1,"byte sum requires a power-of-two byte count in [4,128]");
endmodule
