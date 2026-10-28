// 仅用于物理核验，保留完整fabric/银行/请求与返回端口；不改变生产访问延迟。
module npu_l1_timing_context #(
  parameter int L1_BYTES=2097152,L1_BANKS=64,MATRIX_READ_DATA_W=4096,
  parameter bit MATRIX_W4A8_ONLY=0,MATRIX_PARALLEL_READ_ENABLE=1,
    COMPLEX_PARALLEL_READ_ENABLE=1,NATIVE_DMA_ENABLE=1,
  parameter int NATIVE_DATA_W=256,
  parameter bit USE_MMCM=1
)(input wire clk_i,reset_n,output wire [63:0] activity_o);
  wire core_clk,clock_locked;
  if(USE_MMCM)begin:g_mmcm
    npu_ooc_clock_context u_clock(.clk_i,.reset_n,.clk_o(core_clk),.locked_o(clock_locked));
  end else begin:g_direct_clock
    assign core_clk=clk_i;assign clock_locked=1'b1;
  end
  typedef struct packed {
    logic  pv_read_valid_i;
    logic [20:0] pv_read_addr_i;
    logic  pv_read_rsp_ready_i;
    logic  matrix_read_valid_i;
    logic [20:0] matrix_read_addr_i;
    logic [MATRIX_READ_DATA_W/64-1:0] matrix_read_mask_i;
    logic  matrix_read_rsp_ready_i;
    logic  wide_read_valid_i;
    logic [20:0] wide_read_addr_i;
    logic  wide_read_rsp_ready_i;
    logic  wide_write_valid_i;
    logic [20:0] wide_write_addr_i;
    logic [NATIVE_DATA_W-1:0] wide_write_data_i;
    logic [NATIVE_DATA_W/8-1:0] wide_write_strb_i;
    logic  wide_write_rsp_ready_i;
    logic  fe_req_valid_i;
    logic  fe_req_write_i;
    logic [20:0] fe_req_addr_i;
    logic [63:0] fe_req_wdata_i;
    logic [7:0] fe_req_wstrb_i;
    logic  fe_rsp_ready_i;
    logic  dma_req_valid_i;
    logic  dma_req_write_i;
    logic [20:0] dma_req_addr_i;
    logic [63:0] dma_req_wdata_i;
    logic [7:0] dma_req_wstrb_i;
    logic  dma_rsp_ready_i;
    logic [1:0] mv_req_valid_i;
    logic [1:0] mv_req_write_i;
    logic [41:0] mv_req_addr_i;
    logic [127:0] mv_req_wdata_i;
    logic [15:0] mv_req_wstrb_i;
    logic [1:0] mv_rsp_ready_i;
    logic  complex_req_valid_i;
    logic  complex_req_write_i;
    logic [20:0] complex_req_addr_i;
    logic [63:0] complex_req_wdata_i;
    logic [7:0] complex_req_wstrb_i;
    logic  complex_rsp_ready_i;
    logic  dma_copy_req_valid_i;
    logic [20:0] dma_copy_req_addr_i;
    logic [63:0] dma_copy_req_wdata_i;
    logic [7:0] dma_copy_req_wstrb_i;
    logic  dma_copy_rsp_ready_i;
    logic  complex_write_req_valid_i;
    logic [20:0] complex_write_req_addr_i;
    logic [63:0] complex_write_req_wdata_i;
    logic [7:0] complex_write_req_wstrb_i;
    logic  complex_write_rsp_ready_i;
    logic  panel_req_valid_i;
    logic  panel_req_write_i;
    logic  panel_req_b_only_i;
    logic  panel_req_compact_a_i;
    logic [1:0] panel_req_dtype_i;
    logic [20:0] panel_req_a_base_i;
    logic [20:0] panel_req_b_base_i;
    logic [20:0] panel_req_c_base_i;
    logic [14:0] panel_req_group_i;
    logic [2:0] panel_req_pair_i;
    logic [16*64-1:0] panel_req_wdata_i;
    logic  panel_rsp_ready_i;
  } stimulus_t;
  typedef struct packed {
    logic  pv_read_ready_o;
    logic  pv_read_rsp_valid_o;
    logic [127:0] pv_read_rsp_data_o;
    logic [2:0] pv_read_rsp_status_o;
    logic  matrix_read_ready_o;
    logic  matrix_read_rsp_valid_o;
    logic [MATRIX_READ_DATA_W-1:0] matrix_read_rsp_data_o;
    logic [2:0] matrix_read_rsp_status_o;
    logic  wide_read_ready_o;
    logic  wide_read_rsp_valid_o;
    logic [NATIVE_DATA_W-1:0] wide_read_rsp_data_o;
    logic [2:0] wide_read_rsp_status_o;
    logic  wide_write_ready_o;
    logic  wide_write_rsp_valid_o;
    logic [2:0] wide_write_rsp_status_o;
    logic  wide_write_pending_o;
    logic  fe_req_ready_o;
    logic  fe_rsp_valid_o;
    logic [63:0] fe_rsp_rdata_o;
    logic [2:0] fe_rsp_status_o;
    logic  dma_req_ready_o;
    logic  dma_rsp_valid_o;
    logic [63:0] dma_rsp_rdata_o;
    logic [2:0] dma_rsp_status_o;
    logic [1:0] mv_req_ready_o;
    logic [1:0] mv_rsp_valid_o;
    logic [127:0] mv_rsp_rdata_o;
    logic [5:0] mv_rsp_status_o;
    logic  complex_req_ready_o;
    logic  complex_rsp_valid_o;
    logic [63:0] complex_rsp_rdata_o;
    logic [2:0] complex_rsp_status_o;
    logic  dma_copy_req_ready_o;
    logic  dma_copy_rsp_valid_o;
    logic [2:0] dma_copy_rsp_status_o;
    logic  complex_write_req_ready_o;
    logic  complex_write_rsp_valid_o;
    logic [2:0] complex_write_rsp_status_o;
    logic  panel_req_ready_o;
    logic  panel_rsp_valid_o;
    logic [32*64-1:0] panel_rsp_rdata_o;
    logic [2:0] panel_rsp_status_o;
    logic [6:0] write_pending_o;
    logic  panel_write_pending_o;
    logic  l1_idle_o;
    logic  any_req_fire_o;
  } response_t;
  localparam int INPUT_BITS=$bits(stimulus_t),OUTPUT_BITS=$bits(response_t);
  (* dont_touch="true" *) logic [INPUT_BITS-1:0] input_q;
  stimulus_t i;
  response_t o;
  assign i=stimulus_t'(input_q);
  wire [OUTPUT_BITS-1:0] result_bits=o;
  (* ASYNC_REG="TRUE" *) logic [1:0] reset_release_q=0;
  logic [63:0] seed_q,activity_q,digest;
  (* IOB="TRUE" *) logic [63:0] output_q;
  assign activity_o=output_q;
  always_ff @(posedge core_clk)begin
    reset_release_q<=(!reset_n || !clock_locked) ? 2'b00 : {reset_release_q[0],1'b1};
    if(!reset_release_q[1])begin input_q<=0;seed_q<=64'h123456789abcdef1;activity_q<=0;end
    else begin
      seed_q<={seed_q[62:0],seed_q[63]^seed_q[62]^seed_q[60]^seed_q[59]};
      for(integer b=0;b<INPUT_BITS;b++)input_q[b]<=input_q[(b+1)%INPUT_BITS]^seed_q[b%64];
      activity_q<={activity_q[62:0],activity_q[63]}^digest;
    end
    output_q<=activity_q;
  end
  always_comb begin
    digest=0;
    for(integer b=0;b<OUTPUT_BITS;b++)digest[b%64]^=result_bits[b];
  end
  (* dont_touch="true" *) npu_l1_client_fabric #(
    .L1_BYTES(L1_BYTES),.L1_BANKS(L1_BANKS),.MATRIX_READ_DATA_W(MATRIX_READ_DATA_W),
    .MATRIX_W4A8_ONLY(MATRIX_W4A8_ONLY),.MATRIX_PARALLEL_READ_ENABLE(MATRIX_PARALLEL_READ_ENABLE),
    .COMPLEX_PARALLEL_READ_ENABLE(COMPLEX_PARALLEL_READ_ENABLE),
    .NATIVE_DMA_ENABLE(NATIVE_DMA_ENABLE),.NATIVE_DATA_W(NATIVE_DATA_W)) u_fabric (
    .pv_read_valid_i(i.pv_read_valid_i),
    .pv_read_ready_o(o.pv_read_ready_o),
    .pv_read_addr_i(i.pv_read_addr_i),
    .pv_read_rsp_valid_o(o.pv_read_rsp_valid_o),
    .pv_read_rsp_ready_i(i.pv_read_rsp_ready_i),
    .pv_read_rsp_data_o(o.pv_read_rsp_data_o),
    .pv_read_rsp_status_o(o.pv_read_rsp_status_o),
    .matrix_read_valid_i(i.matrix_read_valid_i),
    .matrix_read_ready_o(o.matrix_read_ready_o),
    .matrix_read_addr_i(i.matrix_read_addr_i),
    .matrix_read_mask_i(i.matrix_read_mask_i),
    .matrix_read_rsp_valid_o(o.matrix_read_rsp_valid_o),
    .matrix_read_rsp_ready_i(i.matrix_read_rsp_ready_i),
    .matrix_read_rsp_data_o(o.matrix_read_rsp_data_o),
    .matrix_read_rsp_status_o(o.matrix_read_rsp_status_o),
    .wide_read_valid_i(i.wide_read_valid_i),
    .wide_read_ready_o(o.wide_read_ready_o),
    .wide_read_addr_i(i.wide_read_addr_i),
    .wide_read_rsp_valid_o(o.wide_read_rsp_valid_o),
    .wide_read_rsp_ready_i(i.wide_read_rsp_ready_i),
    .wide_read_rsp_data_o(o.wide_read_rsp_data_o),
    .wide_read_rsp_status_o(o.wide_read_rsp_status_o),
    .wide_write_valid_i(i.wide_write_valid_i),
    .wide_write_ready_o(o.wide_write_ready_o),
    .wide_write_addr_i(i.wide_write_addr_i),
    .wide_write_data_i(i.wide_write_data_i),
    .wide_write_strb_i(i.wide_write_strb_i),
    .wide_write_rsp_valid_o(o.wide_write_rsp_valid_o),
    .wide_write_rsp_ready_i(i.wide_write_rsp_ready_i),
    .wide_write_rsp_status_o(o.wide_write_rsp_status_o),
    .wide_write_pending_o(o.wide_write_pending_o),
    .clk_i(core_clk),
    .reset_n(reset_release_q[1]),
    .fe_req_valid_i(i.fe_req_valid_i),
    .fe_req_ready_o(o.fe_req_ready_o),
    .fe_req_write_i(i.fe_req_write_i),
    .fe_req_addr_i(i.fe_req_addr_i),
    .fe_req_wdata_i(i.fe_req_wdata_i),
    .fe_req_wstrb_i(i.fe_req_wstrb_i),
    .fe_rsp_valid_o(o.fe_rsp_valid_o),
    .fe_rsp_ready_i(i.fe_rsp_ready_i),
    .fe_rsp_rdata_o(o.fe_rsp_rdata_o),
    .fe_rsp_status_o(o.fe_rsp_status_o),
    .dma_req_valid_i(i.dma_req_valid_i),
    .dma_req_ready_o(o.dma_req_ready_o),
    .dma_req_write_i(i.dma_req_write_i),
    .dma_req_addr_i(i.dma_req_addr_i),
    .dma_req_wdata_i(i.dma_req_wdata_i),
    .dma_req_wstrb_i(i.dma_req_wstrb_i),
    .dma_rsp_valid_o(o.dma_rsp_valid_o),
    .dma_rsp_ready_i(i.dma_rsp_ready_i),
    .dma_rsp_rdata_o(o.dma_rsp_rdata_o),
    .dma_rsp_status_o(o.dma_rsp_status_o),
    .mv_req_valid_i(i.mv_req_valid_i),
    .mv_req_ready_o(o.mv_req_ready_o),
    .mv_req_write_i(i.mv_req_write_i),
    .mv_req_addr_i(i.mv_req_addr_i),
    .mv_req_wdata_i(i.mv_req_wdata_i),
    .mv_req_wstrb_i(i.mv_req_wstrb_i),
    .mv_rsp_valid_o(o.mv_rsp_valid_o),
    .mv_rsp_ready_i(i.mv_rsp_ready_i),
    .mv_rsp_rdata_o(o.mv_rsp_rdata_o),
    .mv_rsp_status_o(o.mv_rsp_status_o),
    .complex_req_valid_i(i.complex_req_valid_i),
    .complex_req_ready_o(o.complex_req_ready_o),
    .complex_req_write_i(i.complex_req_write_i),
    .complex_req_addr_i(i.complex_req_addr_i),
    .complex_req_wdata_i(i.complex_req_wdata_i),
    .complex_req_wstrb_i(i.complex_req_wstrb_i),
    .complex_rsp_valid_o(o.complex_rsp_valid_o),
    .complex_rsp_ready_i(i.complex_rsp_ready_i),
    .complex_rsp_rdata_o(o.complex_rsp_rdata_o),
    .complex_rsp_status_o(o.complex_rsp_status_o),
    .dma_copy_req_valid_i(i.dma_copy_req_valid_i),
    .dma_copy_req_ready_o(o.dma_copy_req_ready_o),
    .dma_copy_req_addr_i(i.dma_copy_req_addr_i),
    .dma_copy_req_wdata_i(i.dma_copy_req_wdata_i),
    .dma_copy_req_wstrb_i(i.dma_copy_req_wstrb_i),
    .dma_copy_rsp_valid_o(o.dma_copy_rsp_valid_o),
    .dma_copy_rsp_ready_i(i.dma_copy_rsp_ready_i),
    .dma_copy_rsp_status_o(o.dma_copy_rsp_status_o),
    .complex_write_req_valid_i(i.complex_write_req_valid_i),
    .complex_write_req_ready_o(o.complex_write_req_ready_o),
    .complex_write_req_addr_i(i.complex_write_req_addr_i),
    .complex_write_req_wdata_i(i.complex_write_req_wdata_i),
    .complex_write_req_wstrb_i(i.complex_write_req_wstrb_i),
    .complex_write_rsp_valid_o(o.complex_write_rsp_valid_o),
    .complex_write_rsp_ready_i(i.complex_write_rsp_ready_i),
    .complex_write_rsp_status_o(o.complex_write_rsp_status_o),
    .panel_req_valid_i(i.panel_req_valid_i),
    .panel_req_ready_o(o.panel_req_ready_o),
    .panel_req_write_i(i.panel_req_write_i),
    .panel_req_b_only_i(i.panel_req_b_only_i),
    .panel_req_compact_a_i(i.panel_req_compact_a_i),
    .panel_req_dtype_i(i.panel_req_dtype_i),
    .panel_req_a_base_i(i.panel_req_a_base_i),
    .panel_req_b_base_i(i.panel_req_b_base_i),
    .panel_req_c_base_i(i.panel_req_c_base_i),
    .panel_req_group_i(i.panel_req_group_i),
    .panel_req_pair_i(i.panel_req_pair_i),
    .panel_req_wdata_i(i.panel_req_wdata_i),
    .panel_rsp_valid_o(o.panel_rsp_valid_o),
    .panel_rsp_ready_i(i.panel_rsp_ready_i),
    .panel_rsp_rdata_o(o.panel_rsp_rdata_o),
    .panel_rsp_status_o(o.panel_rsp_status_o),
    .write_pending_o(o.write_pending_o),
    .panel_write_pending_o(o.panel_write_pending_o),
    .l1_idle_o(o.l1_idle_o),
    .any_req_fire_o(o.any_req_fire_o)
  );
endmodule
