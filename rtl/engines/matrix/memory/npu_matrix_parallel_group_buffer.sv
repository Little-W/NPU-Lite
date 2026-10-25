// 通用M=1、K128、N<=16的W4A8输入组：A128B、B1024B，保持既有K-major packed-W4 ABI。
// 两个context交替使用；八个B bank并行读K分段，逐列转置只接线，不重新编码W4。
module npu_matrix_parallel_group_buffer (
  input logic clk_i,reset_n,clear_i,
  input logic load_valid_i,load_weights_i,load_context_i,
  input logic [4:0] load_index_i,input logic [255:0] load_data_i,
  output logic [1:0] loaded_o,
  input logic packet_valid_i,output logic packet_ready_o,
  input logic packet_context_i,packet_half_i,
  input logic [11:0] packet_tag_i,input logic [15:0] packet_columns_i,
  output npu_matrix_parallel_pkg::parallel_step_t packet_o,
  input logic packet_ready_i
);
  import npu_matrix_parallel_pkg::*;
  logic [3:0] a_valid_q[2];
  logic [15:0] b_valid_q[2];
  logic lower_valid_q,lower_context_q;
  logic [3:0] lower_chunk_q;
  logic [255:0] lower_q;
  wire b_write=load_valid_i && load_weights_i && load_index_i[0] && !clear_i;
  wire request=packet_valid_i && packet_ready_o;
  logic read_valid_q,read_half_q;
  logic [11:0] read_tag_q;
  logic [15:0] read_columns_q;
  logic [127:0] a_data[8];
  logic [511:0] b_data[8];
  parallel_step_t assembled,head;
  logic fifo_ready,fifo_valid;
  logic [1:0] reserved_q;
  wire consume=fifo_valid && packet_ready_i && !clear_i;
  // 每个bank的偶/奇chunk分别服务K的前/后半。前半就绪即可进入PE流水，
  // 可与后半最后一拍B写入重叠；读写落在不同half地址，不覆盖已发出的操作数。
  wire half_loaded=(&a_valid_q[packet_context_i]) &&
      ((b_valid_q[packet_context_i] & (packet_half_i ? 16'haaaa : 16'h5555)) ==
                                   (packet_half_i ? 16'haaaa : 16'h5555));
  // 消费和新RAM读可同拍；信用涵盖RAM读寄存与FIFO，载荷容量仍保持两项。
  assign packet_ready_o=!clear_i && (reserved_q<2 || consume) && half_loaded &&
      !(load_valid_i && !load_weights_i && load_index_i==0 && load_context_i==packet_context_i);
  assign packet_o={fifo_valid && !clear_i,head[$bits(parallel_step_t)-2:0]};
  for(genvar context_index=0;context_index<2;context_index++)
    assign loaded_o[context_index]=(&a_valid_q[context_index]) && (&b_valid_q[context_index]);

  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      a_valid_q[0]<=0;a_valid_q[1]<=0;b_valid_q[0]<=0;b_valid_q[1]<=0;
      lower_valid_q<=0;read_valid_q<=0;reserved_q<=0;
    end else if(clear_i)begin
      a_valid_q[0]<=0;a_valid_q[1]<=0;b_valid_q[0]<=0;b_valid_q[1]<=0;
      lower_valid_q<=0;read_valid_q<=0;reserved_q<=0;
    end else begin
      read_valid_q<=request;
      case({request,consume})
        2'b10:reserved_q<=reserved_q+1'b1;
        2'b01:reserved_q<=reserved_q-1'b1;
        default:begin end
      endcase
      if(load_valid_i)begin
        if(!load_weights_i)begin
          if(load_index_i==0)begin
            a_valid_q[load_context_i]<=4'b0001;b_valid_q[load_context_i]<=0;
          end else a_valid_q[load_context_i][load_index_i[1:0]]<=1;
        end else if(!load_index_i[0])begin
          lower_valid_q<=1;lower_context_q<=load_context_i;lower_chunk_q<=load_index_i[4:1];
        end else begin
          lower_valid_q<=0;b_valid_q[load_context_i][load_index_i[4:1]]<=1;
        end
      end
    end
  end
  always_ff @(posedge clk_i)begin
    if(load_valid_i && load_weights_i && !load_index_i[0])lower_q<=load_data_i;
    if(request)begin
      read_half_q<=packet_half_i;read_tag_q<=packet_tag_i;read_columns_q<=packet_columns_i;
    end
  end
  for(genvar bank=0;bank<8;bank++)begin:g_bank
    // 一个A拍含两个完整K16分段；B的两个拍合为K8×N16，再写入对应plane/half。
    npu_sync_sdp_ram #(.WIDTH(128),.DEPTH(2),.BLOCK_RAM(1)) u_a(
      .clk_i,.write_valid_i(load_valid_i && !load_weights_i && !clear_i && load_index_i[1:0]==2'(bank/2)),
      .write_addr_i(load_context_i),.write_data_i(load_data_i[(bank%2)*128+:128]),
      .read_valid_i(request),.read_addr_i(packet_context_i),.read_data_o(a_data[bank]));
    npu_sync_sdp_ram #(.WIDTH(512),.DEPTH(4),.BLOCK_RAM(1)) u_b(
      .clk_i,.write_valid_i(b_write && load_index_i[4:2]==3'(bank)),
      .write_addr_i({load_context_i,load_index_i[1]}),.write_data_i({load_data_i,lower_q}),
      .read_valid_i(request),.read_addr_i({packet_context_i,packet_half_i}),.read_data_o(b_data[bank]));
    assign assembled.a[bank*64+:64]=read_half_q ? a_data[bank][127:64] : a_data[bank][63:0];
    for(genvar c=0;c<16;c++)
      for(genvar k=0;k<8;k++)
        assign assembled.b[(bank*16+c)*32+k*4+:4]=b_data[bank][k*64+c*4+:4];
  end
  assign assembled.valid=1'b1;
  assign assembled.first=!read_half_q;
  assign assembled.last=read_half_q;
  assign assembled.tag=read_tag_q;
  assign assembled.plane_mask=8'hff;
  assign assembled.column_mask=read_columns_q;
  // 信用包含同步RAM读寄存与输出FIFO，不能只以FIFO空位判断新读是否安全。
  npu_sync_fifo #(.WIDTH($bits(parallel_step_t)),.DEPTH(2),.CUT_READY(1),.REGISTER_STORAGE(1)) u_packets(
    .clk_i,.reset_n,.clear_i,.s_valid_i(read_valid_q),.s_ready_o(fifo_ready),.s_data_i(assembled),
    .m_valid_o(fifo_valid),.m_ready_i(packet_ready_i && !clear_i),.m_data_o(head),.empty_after_o());
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && !clear_i)begin
    if(b_write)assert(lower_valid_q && lower_context_q==load_context_i && lower_chunk_q==load_index_i[4:1])
      else $fatal(1,"parallel B burst half mismatch");
    if(load_valid_i && !load_weights_i)assert(load_index_i<4)
      else $fatal(1,"parallel A index out of range");
    if(read_valid_q)assert(fifo_ready)else $fatal(1,"parallel synchronous read exceeded FIFO credit");
    assert(reserved_q<=2)else $fatal(1,"parallel buffer credit overflow");
  end
`endif
endmodule
