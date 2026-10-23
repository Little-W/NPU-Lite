// 对齐、非重叠的INT16/INT32一维转换：读FIFO→符号扩展/饱和打包→写寄存器。
// 不含浮点或重量化；窄化只执行既有DMA convert_mode=2的有符号饱和。
// 发生错误后停止产生新事务，保持已呈现但未接受的请求，排空所有已接受响应。
module npu_dma_l1_convert_pipeline (
  input logic clk_i,reset_n,start_i,
  input npu_engine_pkg::npu_dma_l1_copy_cmd_t cmd_i,
  input logic widen_i,
  input logic [4:0] max_outstanding_i,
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
  logic widen_q,half_q,output_valid_q,read_held_q;
  logic [31:0] half_data_q;
  logic [63:0] output_data_q;
  logic [20:0] src_q,dst_q;
  logic [17:0] read_total_q,write_total_q,read_issued_q,read_retired_q;
  logic [17:0] write_issued_q,write_retired_q,write_good_q;
  logic [2:0] read_pending_q,write_pending_q,limit_q;
  logic [7:0] status_q;
  logic [47:0] fault_q;
  logic fifo_ready,fifo_valid,fifo_empty_after;
  logic [63:0] fifo_data;
  wire read_fire=read_req_o.valid && read_req_ready_i;
  wire read_return=read_rsp_i.valid && read_rsp_ready_o;
  wire write_fire=write_req_o.valid && write_req_ready_i;
  wire write_return=write_rsp_i.valid && write_rsp_ready_o;
  wire read_error=read_return && read_rsp_i.status!=0;
  wire write_error=write_return && write_rsp_i.status!=0;
  wire healthy=state_q==RUN && status_q==NPU_STATUS_SUCCESS && !read_error && !write_error;
  wire output_room=!output_valid_q || write_fire;
  wire format_take=healthy && fifo_valid && (widen_q ? output_room : (!half_q || output_room));
  wire format_emit=format_take && (widen_q || half_q);
  wire fifo_pop=status_q!=NPU_STATUS_SUCCESS || (format_take && (!widen_q || half_q));
  wire fifo_push=read_return && read_rsp_i.status==0 && status_q==NPU_STATUS_SUCCESS && !write_error;

  // 饱和与旧逐元素DMA完全相同；INT32位型按有符号整数解释。
  function automatic [15:0] narrow(input logic signed [31:0] v);
    if(v>32'sd32767)narrow=16'h7fff;
    else if(v< -32'sd32768)narrow=16'h8000;
    else narrow=v[15:0];
  endfunction
  wire [31:0] narrowed={narrow($signed(fifo_data[63:32])),narrow($signed(fifo_data[31:0]))};
  wire [31:0] widen_half=half_q ? fifo_data[63:32] : fifo_data[31:0];
  wire [63:0] widened={{16{widen_half[31]}},widen_half[31:16],
                       {16{widen_half[15]}},widen_half[15:0]};
  npu_sync_fifo #(.WIDTH(64),.DEPTH(4),.REGISTER_STORAGE(1),.CUT_READY(1)) u_payload(
    .clk_i,.reset_n,.clear_i(start_i),
    .s_valid_i(fifo_push),.s_ready_o(fifo_ready),.s_data_i(read_rsp_i.data),
    .m_valid_o(fifo_valid),.m_ready_i(fifo_pop),.m_data_o(fifo_data),.empty_after_o(fifo_empty_after));

  assign read_req_o.valid=state_q!=IDLE && (read_held_q ||
      (state_q==RUN && status_q==NPU_STATUS_SUCCESS && read_issued_q<read_total_q &&
       read_pending_q<limit_q && fifo_ready));
  assign read_req_o.addr=src_q+{read_issued_q,3'b000};
  assign read_rsp_ready_o=state_q!=IDLE && read_pending_q!=0 &&
      (fifo_ready || read_rsp_i.status!=0 || status_q!=NPU_STATUS_SUCCESS);
  assign write_req_o.valid=state_q!=IDLE && output_valid_q && write_pending_q<limit_q;
  assign write_req_o.addr=dst_q+{write_issued_q,3'b000};
  assign write_req_o.data=output_data_q;
  assign write_req_o.strb=8'hff;
  assign write_rsp_ready_o=state_q!=IDLE && write_pending_q!=0;
  assign status_o=status_q;assign fault_addr_o=fault_q;
  assign progress_o={43'd0,write_good_q,3'b000};
  assign done_o=state_q==DRAIN && read_pending_q==0 && write_pending_q==0 &&
      !read_held_q && !output_valid_q && fifo_empty_after;

  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      state_q<=IDLE;widen_q<=0;half_q<=0;half_data_q<=0;
      output_valid_q<=0;output_data_q<=0;read_held_q<=0;
      src_q<=0;dst_q<=0;read_total_q<=0;write_total_q<=0;
      read_issued_q<=0;read_retired_q<=0;write_issued_q<=0;write_retired_q<=0;write_good_q<=0;
      read_pending_q<=0;write_pending_q<=0;limit_q<=1;
      status_q<=NPU_STATUS_SUCCESS;fault_q<=0;
    end else if(start_i && state_q==IDLE)begin
      state_q<=RUN;widen_q<=widen_i;half_q<=0;output_valid_q<=0;read_held_q<=0;
      src_q<=cmd_i.src_base;dst_q<=cmd_i.dst_base;
      read_total_q<=cmd_i.beat_count;
      write_total_q<=widen_i ? cmd_i.beat_count<<1 : cmd_i.beat_count>>1;
      limit_q<=max_outstanding_i>4 ? 3'd4 : max_outstanding_i[2:0];
      read_issued_q<=0;read_retired_q<=0;write_issued_q<=0;write_retired_q<=0;write_good_q<=0;
      read_pending_q<=0;write_pending_q<=0;status_q<=NPU_STATUS_SUCCESS;fault_q<=0;
    end else if(state_q!=IDLE)begin
      read_held_q<=read_req_o.valid && !read_req_ready_i;
      if(read_fire)read_issued_q<=read_issued_q+1'b1;
      if(read_return)read_retired_q<=read_retired_q+1'b1;
      if(write_fire)begin write_issued_q<=write_issued_q+1'b1;output_valid_q<=0;end
      if(write_return)begin
        write_retired_q<=write_retired_q+1'b1;
        if(write_rsp_i.status==0)write_good_q<=write_good_q+1'b1;
      end
      case({read_fire,read_return})
        2'b10:read_pending_q<=read_pending_q+1'b1;
        2'b01:read_pending_q<=read_pending_q-1'b1;
        default:begin end
      endcase
      case({write_fire,write_return})
        2'b10:write_pending_q<=write_pending_q+1'b1;
        2'b01:write_pending_q<=write_pending_q-1'b1;
        default:begin end
      endcase
      if(format_take)begin
        half_q<=!half_q;
        if(!widen_q && !half_q)half_data_q<=narrowed;
      end
      if(format_emit)begin
        output_valid_q<=1;
        output_data_q<=widen_q ? widened : {narrowed,half_data_q};
      end
      if(read_error || write_error)begin
        state_q<=DRAIN;half_q<=0;
        if(status_q==NPU_STATUS_SUCCESS)begin
          status_q<=memory_status_to_task(read_error ? read_rsp_i.status : write_rsp_i.status);
          fault_q<=read_error ? {27'd0,src_q}+{27'd0,read_retired_q,3'b000} :
              {27'd0,dst_q}+{27'd0,write_retired_q,3'b000};
        end
      end
      if(state_q==RUN && read_issued_q==read_total_q && write_issued_q==write_total_q &&
          read_pending_q==0 && write_pending_q==0 && !output_valid_q && fifo_empty_after)
        state_q<=DRAIN;
      if(done_o)state_q<=IDLE;
    end
  end
`ifndef SYNTHESIS
  logic read_blocked_q,write_blocked_q;
  logic [20:0] held_read_addr_q;
  logic [92:0] held_write_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin read_blocked_q<=0;write_blocked_q<=0;end
    else begin
      if(read_blocked_q)assert(read_req_o.valid && read_req_o.addr==held_read_addr_q)
        else $fatal(1,"L1 conversion read changed under backpressure");
      if(write_blocked_q)assert(write_req_o.valid &&
          {write_req_o.addr,write_req_o.data,write_req_o.strb}==held_write_q)
        else $fatal(1,"L1 conversion write changed under backpressure");
      read_blocked_q<=read_req_o.valid && !read_req_ready_i;held_read_addr_q<=read_req_o.addr;
      write_blocked_q<=write_req_o.valid && !write_req_ready_i;
      held_write_q<={write_req_o.addr,write_req_o.data,write_req_o.strb};
      if(state_q!=IDLE)begin
        assert(read_pending_q<=limit_q && write_pending_q<=limit_q)
          else $fatal(1,"L1 conversion credit overflow");
        assert(read_retired_q<=read_issued_q && write_retired_q<=write_issued_q)
          else $fatal(1,"L1 conversion retired an unaccepted request");
      end
      if(start_i)assert(state_q==IDLE && cmd_i.beat_count!=0 && max_outstanding_i!=0 &&
          (widen_i || !cmd_i.beat_count[0]))else $fatal(1,"invalid L1 conversion admission");
    end
`endif
endmodule
