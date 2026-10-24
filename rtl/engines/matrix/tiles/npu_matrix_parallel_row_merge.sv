// 同一物理PE组的M/K分配：低row_log2位选择输出行，其余plane位分担K。
// 三层精确48-bit加法；不同输出行绝不相加，统一CE保持载荷/tag与反压一致。
module npu_matrix_parallel_row_merge (
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i,output logic s_ready_o,input logic [1:0] row_log2_i,
  input logic [8*16*48-1:0] s_data_i,
  output logic m_valid_o,input logic m_ready_i,
  output logic [8*16*48-1:0] m_data_o
);
  logic [2:0] valid_q;
  logic [1:0] rows_q[3];
  logic [8*16*48-1:0] data_q[3];
  wire advance=!valid_q[2] || m_ready_i;
  assign s_ready_o=advance && !clear_i;
  assign m_valid_o=valid_q[2] && !clear_i;
  assign m_data_o=data_q[2];
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)valid_q<=0;
    else if(clear_i)valid_q<=0;
    else if(advance)valid_q<={valid_q[1:0],s_valid_i};
  always_ff @(posedge clk_i)if(advance)begin
    rows_q[0]<=row_log2_i;rows_q[1]<=rows_q[0];rows_q[2]<=rows_q[1];
  end
  for(genvar level=0;level<3;level++)begin:g_level
    localparam int DIST=4>>level;
    for(genvar p=0;p<8;p++)begin:g_plane
      for(genvar c=0;c<16;c++)begin:g_column
        wire [47:0] left,right;
        wire add;
        if(level==0)begin:g_input
          assign left=s_data_i[(p*16+c)*48+:48];
          if(p<DIST)assign right=s_data_i[((p+DIST)*16+c)*48+:48];
          else assign right=0;
          assign add=row_log2_i<3;
        end else begin:g_registered
          assign left=data_q[level-1][(p*16+c)*48+:48];
          if(p<DIST)assign right=data_q[level-1][((p+DIST)*16+c)*48+:48];
          else assign right=0;
          assign add=rows_q[level-1]<(3-level);
        end
        always_ff @(posedge clk_i)if(advance)
          data_q[level][(p*16+c)*48+:48]<=p<DIST && add ? left+right : left;
      end
    end
  end
endmodule
