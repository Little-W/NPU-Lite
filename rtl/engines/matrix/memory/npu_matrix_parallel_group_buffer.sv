// K128/N16 W4A8组缓存：按原K-major格式直接装载，不重新编码权重。
// 每个plane用一个1024-bit、双context的1R1W RAM，保存两个K8半组。
// 宽返回可同时写多个独立plane；256-bit兼容口只在集齐四拍后提交一个plane。
module npu_matrix_parallel_group_buffer #(
  parameter int DATA_W=256,
  localparam int A_PARTS=(1024+DATA_W-1)/DATA_W
)(
  input logic clk_i,reset_n,clear_i,
  input logic load_valid_i,load_weights_i,load_context_i,
  input logic [4:0] load_index_i,input logic [DATA_W-1:0] load_data_i,
  output logic [1:0] loaded_o,
  input logic packet_valid_i,output logic packet_ready_o,
  input logic packet_context_i,packet_half_i,
  input logic [11:0] packet_tag_i,input logic [15:0] packet_columns_i,
  output npu_matrix_parallel_pkg::parallel_step_t packet_o,
  input logic packet_ready_i
);
  import npu_matrix_parallel_pkg::*;
  logic [7:0] a_valid_q[2],b_valid_q[2];
  logic [1023:0] assembly_q;
  wire request=packet_valid_i && packet_ready_o;
  logic read_valid_q,read_half_q;
  logic [11:0] read_tag_q;
  logic [15:0] read_columns_q;
  wire [127:0] a_data[8];
  wire [1023:0] b_data[8];
  parallel_step_t assembled,head;
  logic fifo_ready,fifo_valid;
  logic [1:0] reserved_q;
  wire consume=fifo_valid && packet_ready_i && !clear_i;
  wire complete=(&a_valid_q[packet_context_i]) && (&b_valid_q[packet_context_i]);
  // 同context重新装载A时撤销旧组，禁止读写同一BRAM行依赖厂商碰撞模式。
  assign packet_ready_o=complete && (reserved_q<2 || consume) && !clear_i &&
      !(load_valid_i && !load_weights_i && load_index_i==0 && load_context_i==packet_context_i);
  assign packet_o={fifo_valid && !clear_i,head[$bits(parallel_step_t)-2:0]};
  for(genvar context_index=0;context_index<2;context_index++)
    assign loaded_o[context_index]=(&a_valid_q[context_index]) && (&b_valid_q[context_index]);
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      a_valid_q[0]<=0;a_valid_q[1]<=0;b_valid_q[0]<=0;b_valid_q[1]<=0;
      read_valid_q<=0;reserved_q<=0;
    end else if(clear_i)begin
      a_valid_q[0]<=0;a_valid_q[1]<=0;b_valid_q[0]<=0;b_valid_q[1]<=0;
      read_valid_q<=0;reserved_q<=0;
    end else begin
      read_valid_q<=request;
      case({request,consume})
        2'b10:reserved_q<=reserved_q+1'b1;
        2'b01:reserved_q<=reserved_q-1'b1;
        default:begin end
      endcase
      if(load_valid_i && !load_weights_i && load_index_i==0)begin
        a_valid_q[load_context_i]<=0;b_valid_q[load_context_i]<=0;
      end
      for(integer bank=0;bank<8;bank++)begin
        if(load_valid_i && !load_weights_i && int'(load_index_i)==(bank*128)/DATA_W)
          a_valid_q[load_context_i][bank]<=1;
        if(load_valid_i && load_weights_i &&
            ((int'(load_index_i)*DATA_W)/1024 <= bank) &&
            (((int'(load_index_i)+1)*DATA_W)/1024 > bank))
          b_valid_q[load_context_i][bank]<=1;
      end
    end
  end
  if(DATA_W<1024)begin:g_assembly
    always_ff @(posedge clk_i)
      if(load_valid_i && load_weights_i)
        assembly_q[(int'(load_index_i)%(1024/DATA_W))*DATA_W+:DATA_W]<=load_data_i;
  end
  always_ff @(posedge clk_i)if(request)begin
    read_half_q<=packet_half_i;read_tag_q<=packet_tag_i;read_columns_q<=packet_columns_i;
  end
  for(genvar bank=0;bank<8;bank++)begin:g_bank
    wire a_write=load_valid_i && !load_weights_i && !clear_i && int'(load_index_i)==(bank*128)/DATA_W;
    wire b_write=load_valid_i && load_weights_i && !clear_i &&
        ((int'(load_index_i)*DATA_W)/1024<=bank) &&
        (((int'(load_index_i)+1)*DATA_W)/1024>bank);
    wire [1023:0] b_word;
    if(DATA_W>=1024)begin:g_wide
      assign b_word=load_data_i[(bank%(DATA_W/1024))*1024+:1024];
    end else begin:g_narrow
      // 仅末段触发写RAM，其余段已在assembly寄存器中。
      assign b_word={load_data_i,assembly_q[1024-DATA_W-1:0]};
    end
    npu_sync_sdp_ram #(.WIDTH(128),.DEPTH(2),.BLOCK_RAM(1)) u_a(
      .clk_i,.write_valid_i(a_write),.write_addr_i(load_context_i),
      .write_data_i(load_data_i[(bank*128)%DATA_W+:128]),
      .read_valid_i(request),.read_addr_i(packet_context_i),.read_data_o(a_data[bank]));
    npu_sync_sdp_ram #(.WIDTH(1024),.DEPTH(2),.BLOCK_RAM(1)) u_b(
      .clk_i,.write_valid_i(b_write),.write_addr_i(load_context_i),.write_data_i(b_word),
      .read_valid_i(request),.read_addr_i(packet_context_i),.read_data_o(b_data[bank]));
    wire [511:0] b_half=read_half_q ? b_data[bank][1023:512] : b_data[bank][511:0];
    assign assembled.a[bank*64+:64]=read_half_q ? a_data[bank][127:64] : a_data[bank][63:0];
    for(genvar c=0;c<16;c++)for(genvar k=0;k<8;k++)
      assign assembled.b[(bank*16+c)*32+k*4+:4]=b_half[k*64+c*4+:4];
  end
  assign assembled.valid=1;assign assembled.first=!read_half_q;assign assembled.last=read_half_q;
  assign assembled.tag=read_tag_q;assign assembled.plane_mask=8'hff;assign assembled.column_mask=read_columns_q;
  npu_sync_fifo #(.WIDTH($bits(parallel_step_t)),.DEPTH(2),.CUT_READY(1),.REGISTER_STORAGE(1)) u_packets(
    .clk_i,.reset_n,.clear_i,.s_valid_i(read_valid_q),.s_ready_o(fifo_ready),.s_data_i(assembled),
    .m_valid_o(fifo_valid),.m_ready_i(packet_ready_i && !clear_i),.m_data_o(head),.empty_after_o());
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && !clear_i)begin
    if(load_valid_i && !load_weights_i)assert(int'(load_index_i)<A_PARTS)else $fatal(1,"A index out of range");
    if(read_valid_q)assert(fifo_ready)else $fatal(1,"parallel operand credit overflow");
    assert(reserved_q<=2)else $fatal(1,"parallel operand credit overflow");
  end
`endif
  initial if(DATA_W<256 || DATA_W>4096 || (DATA_W&(DATA_W-1))!=0)$fatal(1,"bad group bus width");
endmodule
