// 保留 64-bit 描述符/兼容访问，DDR 侧使用原生宽拍；数据按原顺序返回。
// 普通数据 DMA 不经过此适配器，避免宽数据回落成每拍 64 bit。
module npu_mif_narrow_adapter #(
  parameter int unsigned DATA_W=256,
  parameter int unsigned BUFFER_DEPTH=16,
  localparam int unsigned BYTES=DATA_W/8,SHIFT=$clog2(BYTES),LANES=DATA_W/64,
  localparam int unsigned LANE_W=LANES<=1?1:$clog2(LANES)
)(
  input logic clk_i,reset_n,
  input logic req_valid_i,output logic req_ready_o,input logic req_write_i,
  input logic [47:0] req_addr_i,input logic [63:0] req_wdata_i,
  input logic [7:0] req_wstrb_i,req_burst_len_i,
  output logic rsp_valid_o,input logic rsp_ready_i,
  output logic [63:0] rsp_rdata_o,output logic [2:0] rsp_status_o,
  output logic wide_req_valid_o,input logic wide_req_ready_i,output logic wide_req_write_o,
  output logic [47:0] wide_req_addr_o,output logic [DATA_W-1:0] wide_req_wdata_o,
  output logic [BYTES-1:0] wide_req_wstrb_o,output logic [7:0] wide_req_burst_len_o,
  input logic wide_rsp_valid_i,output logic wide_rsp_ready_o,
  input logic [DATA_W-1:0] wide_rsp_rdata_i,input logic [2:0] wide_rsp_status_i,
  output logic idle_o
);
  import npu_rtl_pkg::*;
  if(DATA_W==64)begin:g_bypass
    assign wide_req_valid_o=req_valid_i;
    assign req_ready_o=wide_req_ready_i;
    assign wide_req_write_o=req_write_i;
    assign wide_req_addr_o=req_addr_i;
    assign wide_req_wdata_o=req_wdata_i;
    assign wide_req_wstrb_o=req_wstrb_i;
    assign wide_req_burst_len_o=req_burst_len_i;
    assign rsp_valid_o=wide_rsp_valid_i;
    assign wide_rsp_ready_o=rsp_ready_i;
    assign rsp_rdata_o=wide_rsp_rdata_i;
    assign rsp_status_o=wide_rsp_status_i;
    // 直通配置的整条空闲状态由调用方 master/仲裁器给出。
    assign idle_o=!req_valid_i && !wide_rsp_valid_i;
  end else begin:g_wide
    typedef enum logic [2:0] {IDLE,SEND,READ,WRITE_RESPONSE,LOCAL_ERROR} state_t;
    state_t state_q;
    logic write_q;
    logic [47:0] addr_q;
    logic [DATA_W-1:0] data_q;
    logic [BYTES-1:0] strb_q;
    logic [7:0] burst_q;
    logic [8:0] words_left_q;
    logic [LANE_W-1:0] lane_q;
    logic head_valid,head_ready,input_ready;
    logic [DATA_W+2:0] head;
    wire accept=req_valid_i && req_ready_o;
    wire [12:0] logical_bytes=({5'b0,req_burst_len_i}+13'd1)<<3;
    wire [13:0] page_end={2'b0,req_addr_i[11:0]}+14'(logical_bytes);
    wire [13:0] physical_beats=(14'(logical_bytes)+14'(req_addr_i & 48'(BYTES-1))+14'(BYTES-1))>>SHIFT;
    wire invalid=req_addr_i[2:0]!=0 || page_end>4096 ||
      (req_write_i && req_burst_len_i!=0);
    assign req_ready_o=state_q==IDLE;
    assign idle_o=state_q==IDLE;
    assign wide_req_valid_o=state_q==SEND;
    assign wide_req_write_o=write_q;
    assign wide_req_addr_o=addr_q;
    assign wide_req_wdata_o=data_q;
    assign wide_req_wstrb_o=strb_q;
    assign wide_req_burst_len_o=burst_q;
    assign wide_rsp_ready_o=(state_q==READ || state_q==WRITE_RESPONSE) && input_ready;
    assign rsp_valid_o=state_q==LOCAL_ERROR ||
      ((state_q==READ || state_q==WRITE_RESPONSE) && head_valid);
    assign rsp_status_o=state_q==LOCAL_ERROR ? NPU_MEM_ADDR : head[DATA_W+:3];
    assign rsp_rdata_o=state_q==READ ? head[lane_q*64+:64] : 64'd0;
    assign head_ready=rsp_valid_o && rsp_ready_i &&
      (state_q==WRITE_RESPONSE || words_left_q==1 || lane_q==LANE_W'(LANES-1));
    npu_sync_fifo #(.WIDTH(DATA_W+3),.DEPTH(BUFFER_DEPTH),.CUT_READY(1),
      .BLOCK_RAM(1)) u_read_buffer(
      .clk_i,.reset_n,.clear_i(accept),
      .s_valid_i(wide_rsp_valid_i && (state_q==READ || state_q==WRITE_RESPONSE)),
      .s_ready_o(input_ready),.s_data_i({wide_rsp_status_i,wide_rsp_rdata_i}),
      .m_valid_o(head_valid),.m_ready_i(head_ready),.m_data_o(head),.empty_after_o());
    always_ff @(posedge clk_i or negedge reset_n)begin
      if(!reset_n)begin
        state_q<=IDLE;write_q<=0;addr_q<=0;data_q<='0;strb_q<='0;burst_q<=0;
        words_left_q<=0;lane_q<=0;
      end else begin
        if(accept)begin
          write_q<=req_write_i;
          addr_q<=req_addr_i & ~48'(BYTES-1);
          data_q<=DATA_W'(req_wdata_i)<<(integer'((req_addr_i>>3)&48'(LANES-1))*64);
          strb_q<=BYTES'(req_wstrb_i)<<(integer'((req_addr_i>>3)&48'(LANES-1))*8);
          burst_q<=req_write_i ? 8'd0 : 8'(physical_beats-1'b1);
          words_left_q<={1'b0,req_burst_len_i}+9'd1;
          lane_q<=LANE_W'((req_addr_i>>3)&48'(LANES-1));
          state_q<=invalid ? LOCAL_ERROR : SEND;
        end
        if(state_q==SEND && wide_req_ready_i)
          state_q<=write_q ? WRITE_RESPONSE : READ;
        if(wide_rsp_valid_i && wide_rsp_ready_o && wide_rsp_status_i==NPU_MEM_ADDR)begin
          // master 在发出 AXI 前拒绝整个请求时，只返回一次错误确认。
          words_left_q<=1;lane_q<=0;
        end
        if(rsp_valid_o && rsp_ready_i)begin
          if(state_q==LOCAL_ERROR || state_q==WRITE_RESPONSE || words_left_q==1)
            state_q<=IDLE;
          else begin
            words_left_q<=words_left_q-1'b1;
            lane_q<=lane_q==LANE_W'(LANES-1) ? '0 : lane_q+1'b1;
          end
        end
      end
    end
  end
  initial if(!(DATA_W==64 || DATA_W==128 || DATA_W==256))
    $fatal(1,"MIF adapter DATA_W must be 64, 128 or 256");
endmodule
