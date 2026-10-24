// split-K各plane独立计算后做精确加法树；不缩放、不舍入，保持公开低WIDTH位合同。
// 每一级为标准寄存器，统一CE在输出反压时保持全部载荷与tag，稳态II=1。
module npu_matrix_plane_reduce_pipeline #(
  parameter int unsigned PLANES=8,COLUMNS=16,WIDTH=48,TAG_WIDTH=12,
  localparam int unsigned LEVELS=$clog2(PLANES)
)(
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i,output logic s_ready_o,
  input logic [PLANES*COLUMNS*WIDTH-1:0] s_data_i,
  input logic [TAG_WIDTH-1:0] s_tag_i,
  output logic m_valid_o,input logic m_ready_i,
  output logic [COLUMNS*WIDTH-1:0] m_data_o,
  output logic [TAG_WIDTH-1:0] m_tag_o
);
  logic [LEVELS-1:0] valid_q;
  logic [TAG_WIDTH-1:0] tags_q[LEVELS];
  wire advance=!valid_q[LEVELS-1] || m_ready_i;
  assign s_ready_o=advance && !clear_i;
  assign m_valid_o=valid_q[LEVELS-1] && !clear_i;
  assign m_tag_o=tags_q[LEVELS-1];
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)valid_q<='0;
    else if(clear_i)valid_q<='0;
    else if(advance)begin
      valid_q[0]<=s_valid_i;
      for(integer l=1;l<LEVELS;l++)valid_q[l]<=valid_q[l-1];
    end
  end
  always_ff @(posedge clk_i)if(advance)begin
    tags_q[0]<=s_tag_i;
    for(integer l=1;l<LEVELS;l++)tags_q[l]<=tags_q[l-1];
  end
  for(genvar level=0;level<LEVELS;level++)begin:g_level
    localparam int COUNT=PLANES>>(level+1);
    logic [WIDTH-1:0] sum_q[COUNT][COLUMNS];
    for(genvar i=0;i<COUNT;i++)begin:g_pair
      for(genvar c=0;c<COLUMNS;c++)begin:g_column
        wire [WIDTH-1:0] lhs,rhs;
        if(level==0)begin:g_input
          assign lhs=s_data_i[((2*i)*COLUMNS+c)*WIDTH+:WIDTH];
          assign rhs=s_data_i[((2*i+1)*COLUMNS+c)*WIDTH+:WIDTH];
        end else begin:g_previous
          assign lhs=g_level[level-1].sum_q[2*i][c];
          assign rhs=g_level[level-1].sum_q[2*i+1][c];
        end
        always_ff @(posedge clk_i)if(advance)sum_q[i][c]<=lhs+rhs;
      end
    end
  end
  for(genvar c=0;c<COLUMNS;c++)assign m_data_o[c*WIDTH+:WIDTH]=g_level[LEVELS-1].sum_q[0][c];
  initial if(PLANES<2 || (PLANES&(PLANES-1))!=0 || WIDTH<2 || COLUMNS<1 || TAG_WIDTH<1)
    $fatal(1,"plane reduction requires a power-of-two plane count");
endmodule
