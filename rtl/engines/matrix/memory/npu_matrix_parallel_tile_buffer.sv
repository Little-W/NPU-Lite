// 通用Direct tile的有界操作数缓存。八个plane复用同一份B，按M行数分配剩余K并行度。
// A为八bank 64x32，B为八bank 512x2；每bank仅一写一读，显式BRAM而非多端口复制。
module npu_matrix_parallel_tile_buffer (
  input logic clk_i,reset_n,clear_i,
  input logic [4:0] rows_i,columns_i,input logic [1:0] row_log2_i,dtype_i,
  input logic w4a8_i,compact_a_i,
  input logic load_valid_i,load_weights_i,input logic [3:0] load_group_i,
  input logic [1:0] load_beat_i,input logic [255:0] load_data_i,
  input logic packet_valid_i,output logic packet_ready_o,
  input logic row_block_i,input logic [3:0] step_i,
  input logic [4:0] chunk_groups_i,input logic [12:0] chunk_base_i,k_i,
  input logic [11:0] tag_i,
  output npu_matrix_parallel_pkg::parallel_step_t packet_o,input logic packet_ready_i
);
  import npu_engine_pkg::*;
  import npu_matrix_parallel_pkg::*;
  wire [1:0] split_log2=2'd3-row_log2_i;
  wire [3:0] row_mask=(4'd1<<row_log2_i)-1'b1;
  wire [1:0] row_byte_shift=!compact_a_i || w4a8_i ? 2'd3 :
      dtype_i==NPU_DTYPE_INT8 ? 2'd2 : 2'd1;
  wire request=packet_valid_i && packet_ready_o;
  logic [255:0] b_lower_q;
  wire [63:0] a_data[8];
  wire [511:0] b_data[8];
  logic [3:0] group_q[8];
  logic [7:0] mask_q;
  logic [12:0] base_q,k_q;
  logic [1:0] dtype_q;
  logic w4_q,first_q,last_q,read_valid_q;
  logic [11:0] tag_q;
  logic [15:0] columns_q;
  logic [1:0] reserved_q;
  logic fifo_valid,fifo_ready;
  parallel_step_t assembled,head;
  wire consume=fifo_valid && packet_ready_i && !clear_i;
  // 当前拍输出被消费时同步回收信用；否则两项信用会周期性变为110发射。
  // 输出valid/数据来自已注册FIFO，consume不依赖本拍RAM请求，不形成组合环。
  assign packet_ready_o=(reserved_q<2 || consume) && !clear_i;
  assign packet_o={fifo_valid && !clear_i,head[$bits(parallel_step_t)-2:0]};
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin reserved_q<=0;read_valid_q<=0;end
    else if(clear_i)begin reserved_q<=0;read_valid_q<=0;end
    else begin
      read_valid_q<=request;
      case({request,consume})
        2'b10:reserved_q<=reserved_q+1'b1;
        2'b01:reserved_q<=reserved_q-1'b1;
        default:begin end
      endcase
    end
  always_ff @(posedge clk_i)begin
    if(load_valid_i && load_weights_i && !load_beat_i[0])b_lower_q<=load_data_i;
    if(request)begin
      base_q<=chunk_base_i;k_q<=k_i;dtype_q<=dtype_i;w4_q<=w4a8_i;tag_q<=tag_i;
      columns_q<=16'hffff>>(16-columns_i);first_q<=step_i==0;
      last_q<=({1'b0,step_i}+1'b1)<<split_log2 >= chunk_groups_i;
      for(integer p=0;p<8;p++)begin
        group_q[p]<=4'((step_i<<split_log2)+(p>>row_log2_i));
        mask_q[p]<=({row_block_i,3'b000}+(p&row_mask))<rows_i &&
            (({1'b0,step_i}<<split_log2)+(p>>row_log2_i))<chunk_groups_i;
      end
    end
  end
  for(genvar p=0;p<8;p++)begin:g_bank
    wire [3:0] local_row=4'(p)&row_mask;
    wire [7:0] byte0={4'd0,local_row}<<row_byte_shift;
    wire [7:0] byte1=({4'd0,local_row}+8'd8)<<row_byte_shift;
    wire hit0={1'b0,local_row}<rows_i && byte0[7:5]==load_beat_i;
    wire hit1=({1'b0,local_row}+5'd8)<rows_i && byte1[7:5]==load_beat_i;
    wire half=hit1;
    // 行起点只可能按2/4/8 byte对齐；先选择对应64-bit窗，再取实际元素位宽。
    wire [255:0] shifted=load_data_i>>(8*(half ? byte1[4:0] : byte0[4:0]));
    wire [63:0] a_write=w4a8_i ? shifted[63:0] : dtype_i==NPU_DTYPE_INT8 ?
        {32'd0,shifted[31:0]} : {48'd0,shifted[15:0]};
    wire [3:0] group_index=4'((step_i<<split_log2)+(p>>row_log2_i));
    npu_sync_sdp_ram #(.WIDTH(64),.DEPTH(32),.BLOCK_RAM(1)) u_a(
      .clk_i,.write_valid_i(load_valid_i && !load_weights_i && (hit0 || hit1) && !clear_i),
      .write_addr_i({half,load_group_i}),.write_data_i(a_write),
      .read_valid_i(request),.read_addr_i({row_block_i,group_index}),.read_data_o(a_data[p]));
    npu_sync_sdp_ram #(.WIDTH(512),.DEPTH(2),.BLOCK_RAM(1)) u_b(
      .clk_i,.write_valid_i(load_valid_i && load_weights_i && load_group_i[2:0]==3'(p) &&
          (dtype_i==NPU_DTYPE_INT16 || load_beat_i[0]) && !clear_i),
      .write_addr_i(load_group_i[3]),.write_data_i(dtype_i==NPU_DTYPE_INT16 ?
          {256'd0,load_data_i} : {load_data_i,b_lower_q}),
      .read_valid_i(request),.read_addr_i(1'((step_i<<split_log2)>>3)),.read_data_o(b_data[p]));
    wire [511:0] selected_b=b_data[group_q[p][2:0]];
    for(genvar e=0;e<8;e++)begin:g_activation
      wire [15:0] element=(({3'd0,base_q}+{12'd0,group_q[p]})<<(w4_q ? 3 : 2))+16'(e);
      assign assembled.a[p*64+e*8+:8]=dtype_q==NPU_DTYPE_INT16 ?
          a_data[p][e*8+:8] : element<{3'd0,k_q} ? a_data[p][e*8+:8] : 8'd0;
    end
    for(genvar c=0;c<16;c++)begin:g_column
      wire [31:0] w4_word={selected_b[7*64+c*4+:4],selected_b[6*64+c*4+:4],
          selected_b[5*64+c*4+:4],selected_b[4*64+c*4+:4],selected_b[3*64+c*4+:4],
          selected_b[2*64+c*4+:4],selected_b[1*64+c*4+:4],selected_b[c*4+:4]};
      wire [31:0] w8_word={selected_b[3*128+c*8+:8],selected_b[2*128+c*8+:8],
          selected_b[128+c*8+:8],selected_b[c*8+:8]};
      assign assembled.b[(p*16+c)*32+:32]=w4_q ? w4_word : dtype_q==NPU_DTYPE_INT8 ?
          w8_word : {16'd0,selected_b[c*16+:16]};
    end
  end
  assign assembled.valid=1;assign assembled.first=first_q;assign assembled.last=last_q;
  assign assembled.tag=tag_q;assign assembled.plane_mask=mask_q;assign assembled.column_mask=columns_q;
  npu_sync_fifo #(.WIDTH($bits(parallel_step_t)),.DEPTH(2),.CUT_READY(1),.REGISTER_STORAGE(1)) u_packets(
    .clk_i,.reset_n,.clear_i,.s_valid_i(read_valid_q),.s_ready_o(fifo_ready),.s_data_i(assembled),
    .m_valid_o(fifo_valid),.m_ready_i(packet_ready_i && !clear_i),.m_data_o(head),.empty_after_o());
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && !clear_i)begin
    if(read_valid_q)assert(fifo_ready)else $fatal(1,"tile operand RAM credit overflow");
    assert(reserved_q<=2)else $fatal(1,"tile operand credit overflow");
  end
`endif
endmodule
