// 4×4 INT16重排：读取下一tile的同时写出上一tile；计算仅为连线重排。
// 两项256-bit寄存FIFO隔离L1读写背压，不推断大LUT RAM。
module npu_dma_l1_transpose_pipeline (
  input logic clk_i,reset_n,start_i,
  input npu_engine_pkg::npu_dma_l1_transpose_cmd_t cmd_i,
  output logic done_o,
  output logic [7:0] status_o,
  output logic [47:0] fault_addr_o,
  output logic [63:0] progress_o,
  output npu_engine_pkg::npu_dma_l1_read_req_t read_req_o,
  input logic read_req_ready_i,
  input npu_engine_pkg::npu_dma_l1_read_rsp_t read_rsp_i,
  output logic read_rsp_ready_o,
  output npu_engine_pkg::npu_dma_l1_write_req_t write_req_o,
  input logic write_req_ready_i,
  input npu_engine_pkg::npu_dma_l1_write_rsp_t write_rsp_i,
  output logic write_rsp_ready_o
);
  import npu_engine_pkg::*;
  typedef enum logic [1:0] {IDLE,RUN,DRAIN} state_t;
  state_t state_q;
  logic [18:0] total_q,reads_q,writes_q;
  logic [3:0] read_pending_q,write_pending_q;
  logic [1:0] collect_q,emit_q;
  logic [191:0] partial_q;
  logic [7:0] status_q;
  logic [47:0] fault_q;
  wire [20:0] read_address,write_address,read_retire,write_retire;
  wire read_fire=read_req_o.valid && read_req_ready_i;
  wire write_fire=write_req_o.valid && write_req_ready_i;
  wire read_rsp_fire=read_rsp_i.valid && read_rsp_ready_o;
  wire write_rsp_fire=write_rsp_i.valid && write_rsp_ready_o;
  wire read_error=read_rsp_fire && read_rsp_i.status!=0;
  wire write_error=write_rsp_fire && write_rsp_i.status!=0;
  wire fifo_ready,fifo_valid,fifo_empty_after;
  wire [255:0] tile;
  wire fifo_pop=write_fire && emit_q==3;
  wire fifo_push=read_rsp_fire && collect_q==3 && read_rsp_i.status==0 &&
    status_q==NPU_STATUS_SUCCESS && !write_error;
  npu_sync_fifo #(.WIDTH(256),.DEPTH(2),.CUT_READY(1'b1),.REGISTER_STORAGE(1'b1)) u_tiles(
    .clk_i,.reset_n,.clear_i(start_i || read_error || write_error),
    .s_valid_i(fifo_push),.s_ready_o(fifo_ready),.s_data_i({read_rsp_i.data,partial_q}),
    .m_valid_o(fifo_valid),.m_ready_i(fifo_pop),.m_data_o(tile),.empty_after_o(fifo_empty_after));
  for(genvar cursor=0;cursor<4;cursor++)begin:g_cursor
    localparam bit DESTINATION=cursor==1 || cursor==3;
    wire advance=cursor==0 ? read_fire : cursor==1 ? write_fire : cursor==2 ? read_rsp_fire : write_rsp_fire;
    wire [20:0] address;
    npu_dma_l1_transpose_cursor #(.DESTINATION(DESTINATION)) u_cursor(
      .clk_i,.reset_n,.start_i(start_i && state_q==IDLE),.step_i(advance),
      .base_i(DESTINATION ? cmd_i.dst_base : cmd_i.src_base),
      .row_stride_i(DESTINATION ? cmd_i.dst_row_stride : cmd_i.src_row_stride),
      .tile_columns_i(cmd_i.tile_columns),.address_o(address));
    if(cursor==0)assign read_address=address;
    if(cursor==1)assign write_address=address;
    if(cursor==2)assign read_retire=address;
    if(cursor==3)assign write_retire=address;
  end
  assign read_req_o.valid=state_q==RUN && status_q==NPU_STATUS_SUCCESS && reads_q<total_q &&
    (read_pending_q<8 || read_rsp_fire) && (reads_q-writes_q<8 || write_fire);
  assign read_req_o.addr=read_address;
  assign read_rsp_ready_o=state_q!=IDLE && (collect_q!=3 || fifo_ready ||
    status_q!=NPU_STATUS_SUCCESS || (read_rsp_i.valid && read_rsp_i.status!=0));
  assign write_req_o.valid=state_q==RUN && status_q==NPU_STATUS_SUCCESS && fifo_valid &&
    writes_q<total_q && (write_pending_q<8 || write_rsp_fire);
  assign write_req_o.addr=write_address;
  assign write_req_o.strb=8'hff;
  for(genvar row=0;row<4;row++)begin:g_transpose
    assign write_req_o.data[row*16+:16]=tile[row*64+{emit_q,4'b0000}+:16];
  end
  assign write_rsp_ready_o=state_q!=IDLE;
  assign status_o=status_q;
  assign fault_addr_o=fault_q;
  assign progress_o={42'd0,(writes_q-19'(write_pending_q)),3'b000};
  assign done_o=state_q==DRAIN && read_pending_q==0 && write_pending_q==0 && fifo_empty_after;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin
      state_q<=IDLE;total_q<=0;reads_q<=0;writes_q<=0;read_pending_q<=0;write_pending_q<=0;
      collect_q<=0;emit_q<=0;partial_q<=0;status_q<=NPU_STATUS_SUCCESS;fault_q<=0;
    end else if(start_i && state_q==IDLE)begin
      state_q<=RUN;total_q<=cmd_i.beat_count;reads_q<=0;writes_q<=0;
      read_pending_q<=0;write_pending_q<=0;collect_q<=0;emit_q<=0;
      status_q<=NPU_STATUS_SUCCESS;fault_q<=0;
    end else if(state_q!=IDLE)begin
      if(read_fire)reads_q<=reads_q+1'b1;
      if(write_fire)begin writes_q<=writes_q+1'b1;emit_q<=emit_q+1'b1;end
      if(read_rsp_fire)begin
        collect_q<=collect_q+1'b1;
        if(collect_q!=3)partial_q[collect_q*64+:64]<=read_rsp_i.data;
      end
      case({read_fire,read_rsp_fire})
        2'b10:read_pending_q<=read_pending_q+1'b1;
        2'b01:read_pending_q<=read_pending_q-1'b1;
        default:begin end
      endcase
      case({write_fire,write_rsp_fire})
        2'b10:write_pending_q<=write_pending_q+1'b1;
        2'b01:write_pending_q<=write_pending_q-1'b1;
        default:begin end
      endcase
      // 出错后停止发射并清空未写数据，仍接收全部已接受请求的响应，再交还引擎。
      if(read_error)begin state_q<=DRAIN;status_q<=memory_status_to_task(read_rsp_i.status);fault_q<={27'd0,read_retire};end
      if(write_error)begin state_q<=DRAIN;status_q<=memory_status_to_task(write_rsp_i.status);fault_q<={27'd0,write_retire};end
      if(state_q==RUN && reads_q==total_q && writes_q==total_q &&
         read_pending_q==0 && write_pending_q==0 && fifo_empty_after)state_q<=DRAIN;
      if(done_o)state_q<=IDLE;
    end
endmodule
