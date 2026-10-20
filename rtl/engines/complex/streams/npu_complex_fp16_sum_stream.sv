// FP16 SUM 兼容入口：同宽输出保留旧规则，FP32 输出选择精确宽归约。
module npu_complex_fp16_sum_stream (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          clear_i,
  input  logic          wide_accum_i,
  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [20:0]   src_base_i,
  input  logic [20:0]   dst_base_i,
  input  logic [20:0]   src_row_stride_i,
  input  logic [20:0]   dst_row_stride_i,
  input  logic [8:0]    length_i,
  input  logic [5:0]    rows_i,
  input  logic [2:0]    slice_role_i,
  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,
  output logic          write_intent_o,
  output logic [20:0]   write_intent_addr_o,
  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i,
  output logic          fma0_req_valid_o,
  input  logic          fma0_req_ready_i,
  output logic [63:0]   fma0_req_a_o,
  output logic [63:0]   fma0_req_b_o,
  output logic [63:0]   fma0_req_c_o,
  output logic [22:0]   fma0_req_tag_o,
  input  logic          fma0_rsp_valid_i,
  output logic          fma0_rsp_ready_o,
  input  logic [63:0]   fma0_rsp_result_i,
  input  logic [22:0]   fma0_rsp_tag_i,
  output logic          fma1_req_valid_o,
  input  logic          fma1_req_ready_i,
  output logic [63:0]   fma1_req_a_o,
  output logic [63:0]   fma1_req_b_o,
  output logic [63:0]   fma1_req_c_o,
  output logic [22:0]   fma1_req_tag_o,
  input  logic          fma1_rsp_valid_i,
  output logic          fma1_rsp_ready_o,
  input  logic [63:0]   fma1_rsp_result_i,
  input  logic [22:0]   fma1_rsp_tag_i
);

  // busy/width 在任务握手时锁定；跨片事务期间禁止切换数值模式。
  // fault 由包装层返回格式错误，同时清除两条子通路的旧统计。
  logic busy_q,wide_q,fault_q,slice_active_q,slice_wide_q;
  logic [2:0] role_q;
  wire selected=busy_q?wide_q:wide_accum_i;
  wire mismatch=task_valid_i&&task_ready_o&&slice_active_q&&(wide_accum_i!=slice_wide_q);
  wire  narrow_task_ready_o,wide_task_ready_o;
  wire  narrow_done_valid_o,wide_done_valid_o;
  wire [7:0] narrow_done_status_o,wide_done_status_o;
  wire [47:0] narrow_done_fault_addr_o,wide_done_fault_addr_o;
  wire [63:0] narrow_done_progress_o,wide_done_progress_o;
  wire  narrow_write_intent_o,wide_write_intent_o;
  wire [20:0] narrow_write_intent_addr_o,wide_write_intent_addr_o;
  wire  narrow_l1_req_valid_o,wide_l1_req_valid_o;
  wire  narrow_l1_req_write_o,wide_l1_req_write_o;
  wire [20:0] narrow_l1_req_addr_o,wide_l1_req_addr_o;
  wire [63:0] narrow_l1_req_wdata_o,wide_l1_req_wdata_o;
  wire [7:0] narrow_l1_req_wstrb_o,wide_l1_req_wstrb_o;
  wire  narrow_l1_rsp_ready_o,wide_l1_rsp_ready_o;
  wire  narrow_fma0_req_valid_o,wide_fma0_req_valid_o;
  wire [63:0] narrow_fma0_req_a_o,wide_fma0_req_a_o;
  wire [63:0] narrow_fma0_req_b_o,wide_fma0_req_b_o;
  wire [63:0] narrow_fma0_req_c_o,wide_fma0_req_c_o;
  wire [22:0] narrow_fma0_req_tag_o,wide_fma0_req_tag_o;
  wire  narrow_fma0_rsp_ready_o,wide_fma0_rsp_ready_o;
  wire  narrow_fma1_req_valid_o,wide_fma1_req_valid_o;
  wire [63:0] narrow_fma1_req_a_o,wide_fma1_req_a_o;
  wire [63:0] narrow_fma1_req_b_o,wide_fma1_req_b_o;
  wire [63:0] narrow_fma1_req_c_o,wide_fma1_req_c_o;
  wire [22:0] narrow_fma1_req_tag_o,wide_fma1_req_tag_o;
  wire  narrow_fma1_rsp_ready_o,wide_fma1_rsp_ready_o;
  assign task_ready_o=!busy_q&&(selected?wide_task_ready_o:narrow_task_ready_o);
  assign done_valid_o=busy_q&&(fault_q||(selected?wide_done_valid_o:narrow_done_valid_o));
  assign done_status_o=fault_q?npu_engine_pkg::NPU_STATUS_BAD_DESC:(selected?wide_done_status_o:narrow_done_status_o);
  assign done_fault_addr_o=fault_q?'0:(selected?wide_done_fault_addr_o:narrow_done_fault_addr_o);
  assign done_progress_o=fault_q?'0:(selected?wide_done_progress_o:narrow_done_progress_o);
  assign write_intent_o=fault_q?'0:(selected?wide_write_intent_o:narrow_write_intent_o);
  assign write_intent_addr_o=fault_q?'0:(selected?wide_write_intent_addr_o:narrow_write_intent_addr_o);
  assign l1_req_valid_o=fault_q?'0:(selected?wide_l1_req_valid_o:narrow_l1_req_valid_o);
  assign l1_req_write_o=fault_q?'0:(selected?wide_l1_req_write_o:narrow_l1_req_write_o);
  assign l1_req_addr_o=fault_q?'0:(selected?wide_l1_req_addr_o:narrow_l1_req_addr_o);
  assign l1_req_wdata_o=fault_q?'0:(selected?wide_l1_req_wdata_o:narrow_l1_req_wdata_o);
  assign l1_req_wstrb_o=fault_q?'0:(selected?wide_l1_req_wstrb_o:narrow_l1_req_wstrb_o);
  assign l1_rsp_ready_o=fault_q?'0:(selected?wide_l1_rsp_ready_o:narrow_l1_rsp_ready_o);
  assign fma0_req_valid_o=fault_q?'0:(selected?wide_fma0_req_valid_o:narrow_fma0_req_valid_o);
  assign fma0_req_a_o=fault_q?'0:(selected?wide_fma0_req_a_o:narrow_fma0_req_a_o);
  assign fma0_req_b_o=fault_q?'0:(selected?wide_fma0_req_b_o:narrow_fma0_req_b_o);
  assign fma0_req_c_o=fault_q?'0:(selected?wide_fma0_req_c_o:narrow_fma0_req_c_o);
  assign fma0_req_tag_o=fault_q?'0:(selected?wide_fma0_req_tag_o:narrow_fma0_req_tag_o);
  assign fma0_rsp_ready_o=fault_q?'0:(selected?wide_fma0_rsp_ready_o:narrow_fma0_rsp_ready_o);
  assign fma1_req_valid_o=fault_q?'0:(selected?wide_fma1_req_valid_o:narrow_fma1_req_valid_o);
  assign fma1_req_a_o=fault_q?'0:(selected?wide_fma1_req_a_o:narrow_fma1_req_a_o);
  assign fma1_req_b_o=fault_q?'0:(selected?wide_fma1_req_b_o:narrow_fma1_req_b_o);
  assign fma1_req_c_o=fault_q?'0:(selected?wide_fma1_req_c_o:narrow_fma1_req_c_o);
  assign fma1_req_tag_o=fault_q?'0:(selected?wide_fma1_req_tag_o:narrow_fma1_req_tag_o);
  assign fma1_rsp_ready_o=fault_q?'0:(selected?wide_fma1_rsp_ready_o:narrow_fma1_rsp_ready_o);
  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) begin busy_q<=0;wide_q<=0;fault_q<=0;slice_active_q<=0;slice_wide_q<=0;role_q<=0;end
    else if(clear_i) begin busy_q<=0;fault_q<=0;slice_active_q<=0;end
    else begin
      if(task_valid_i&&task_ready_o) begin busy_q<=1;wide_q<=wide_accum_i;fault_q<=mismatch;role_q<=slice_role_i;end
      if(done_valid_o&&done_ready_i) begin
        busy_q<=0;fault_q<=0;
        if(done_status_o==npu_engine_pkg::NPU_STATUS_SUCCESS&&role_q==1) begin slice_active_q<=1;slice_wide_q<=wide_q;end
        else slice_active_q<=0;
      end
    end
  end
  npu_complex_fp16_narrow_sum_stream u_narrow (
    .clear_i(clear_i||mismatch),
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i&&!busy_q&&!mismatch&&!selected),
    .task_ready_o(narrow_task_ready_o),
    .desc_valid_i(desc_valid_i),
    .src_base_i(src_base_i),
    .dst_base_i(dst_base_i),
    .src_row_stride_i(src_row_stride_i),
    .dst_row_stride_i(dst_row_stride_i),
    .length_i(length_i),
    .rows_i(rows_i),
    .slice_role_i(slice_role_i),
    .done_valid_o(narrow_done_valid_o),
    .done_ready_i(done_ready_i&&busy_q&&!fault_q&&!selected),
    .done_status_o(narrow_done_status_o),
    .done_fault_addr_o(narrow_done_fault_addr_o),
    .done_progress_o(narrow_done_progress_o),
    .write_intent_o(narrow_write_intent_o),
    .write_intent_addr_o(narrow_write_intent_addr_o),
    .l1_req_valid_o(narrow_l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i&&!fault_q&&!selected),
    .l1_req_write_o(narrow_l1_req_write_o),
    .l1_req_addr_o(narrow_l1_req_addr_o),
    .l1_req_wdata_o(narrow_l1_req_wdata_o),
    .l1_req_wstrb_o(narrow_l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i&&!fault_q&&!selected),
    .l1_rsp_ready_o(narrow_l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .fma0_req_valid_o(narrow_fma0_req_valid_o),
    .fma0_req_ready_i(fma0_req_ready_i),
    .fma0_req_a_o(narrow_fma0_req_a_o),
    .fma0_req_b_o(narrow_fma0_req_b_o),
    .fma0_req_c_o(narrow_fma0_req_c_o),
    .fma0_req_tag_o(narrow_fma0_req_tag_o),
    .fma0_rsp_valid_i(fma0_rsp_valid_i&&!fault_q&&!selected),
    .fma0_rsp_ready_o(narrow_fma0_rsp_ready_o),
    .fma0_rsp_result_i(fma0_rsp_result_i),
    .fma0_rsp_tag_i(fma0_rsp_tag_i),
    .fma1_req_valid_o(narrow_fma1_req_valid_o),
    .fma1_req_ready_i(fma1_req_ready_i),
    .fma1_req_a_o(narrow_fma1_req_a_o),
    .fma1_req_b_o(narrow_fma1_req_b_o),
    .fma1_req_c_o(narrow_fma1_req_c_o),
    .fma1_req_tag_o(narrow_fma1_req_tag_o),
    .fma1_rsp_valid_i(fma1_rsp_valid_i&&!fault_q&&!selected),
    .fma1_rsp_ready_o(narrow_fma1_rsp_ready_o),
    .fma1_rsp_result_i(fma1_rsp_result_i),
    .fma1_rsp_tag_i(fma1_rsp_tag_i)
  );
  npu_complex_fp16_wide_sum_stream u_wide (
    .clear_i(clear_i||mismatch),
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i&&!busy_q&&!mismatch&&selected),
    .task_ready_o(wide_task_ready_o),
    .desc_valid_i(desc_valid_i),
    .src_base_i(src_base_i),
    .dst_base_i(dst_base_i),
    .src_row_stride_i(src_row_stride_i),
    .dst_row_stride_i(dst_row_stride_i),
    .length_i(length_i),
    .rows_i(rows_i),
    .slice_role_i(slice_role_i),
    .done_valid_o(wide_done_valid_o),
    .done_ready_i(done_ready_i&&busy_q&&!fault_q&&selected),
    .done_status_o(wide_done_status_o),
    .done_fault_addr_o(wide_done_fault_addr_o),
    .done_progress_o(wide_done_progress_o),
    .write_intent_o(wide_write_intent_o),
    .write_intent_addr_o(wide_write_intent_addr_o),
    .l1_req_valid_o(wide_l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i&&!fault_q&&selected),
    .l1_req_write_o(wide_l1_req_write_o),
    .l1_req_addr_o(wide_l1_req_addr_o),
    .l1_req_wdata_o(wide_l1_req_wdata_o),
    .l1_req_wstrb_o(wide_l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i&&!fault_q&&selected),
    .l1_rsp_ready_o(wide_l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i)
  );
  assign wide_fma0_req_valid_o='0;
  assign wide_fma0_req_a_o='0;
  assign wide_fma0_req_b_o='0;
  assign wide_fma0_req_c_o='0;
  assign wide_fma0_req_tag_o='0;
  assign wide_fma0_rsp_ready_o='0;
  assign wide_fma1_req_valid_o='0;
  assign wide_fma1_req_a_o='0;
  assign wide_fma1_req_b_o='0;
  assign wide_fma1_req_c_o='0;
  assign wide_fma1_req_tag_o='0;
  assign wide_fma1_rsp_ready_o='0;
endmodule
