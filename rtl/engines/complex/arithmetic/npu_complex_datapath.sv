module npu_complex_datapath (
  input  logic                 clk_i,
  input  logic                 reset_n,
  input  logic                 task_start_i,
  input  logic                 external_write_hazard_i,

  input  logic                 mem_req_valid_i,
  output logic                 mem_req_ready_o,
  input  logic                 mem_req_write_i,
  input  logic [2:0]           mem_req_kind_i,
  input  logic [20:0]          mem_req_addr_i,
  input  logic [53:0]          input_word_i,
  input  logic [1:0]           mem_req_dtype_i,
  input  logic signed [31:0]   mem_req_value_i,
  output logic                 mem_rsp_valid_o,
  input  logic                 mem_rsp_ready_i,
  output logic [2:0]           mem_rsp_status_o,
  // 该输出只供引擎侧 INT8 SiLU 查表旁路使用；标量操作数在本模块内保留 32 位。
  output logic signed [7:0]    mem_rsp_element_o,
  output logic [31:0]          metadata_rsp_value_o,
  output logic                 mem_rsp_mask_nonzero_o,

  output logic signed [31:0]   src0_value_o,
  output logic signed [31:0]   src1_value_o,
  output logic signed [31:0]   src2_value_o,
  output logic                 mask_value_o,

  input  logic                 math_req_valid_i,
  output logic                 math_req_ready_o,
  input  logic [3:0]           math_operation_i,
  input  logic [31:0]          math_operand0_i,
  input  logic [31:0]          math_operand1_i,
  output logic                 math_rsp_valid_o,
  input  logic                 math_rsp_ready_i,
  output logic [31:0]          math_rsp_result_o,

  output logic                 fp_alu_req_valid_o,
  input  logic                 fp_alu_req_ready_i,
  output logic [1:0]           fp_alu_operation_o,
  output logic [31:0]          fp_alu_operand0_o,
  output logic [31:0]          fp_alu_operand1_o,
  input  logic                 fp_alu_rsp_valid_i,
  output logic                 fp_alu_rsp_ready_o,
  input  logic [31:0]          fp_alu_rsp_result_i,

  output logic                 l1_req_valid_o,
  input  logic                 l1_req_ready_i,
  output logic                 l1_req_write_o,
  output logic [20:0]          l1_req_addr_o,
  output logic [63:0]          l1_req_wdata_o,
  output logic [7:0]           l1_req_wstrb_o,
  input  logic                 l1_rsp_valid_i,
  output logic                 l1_rsp_ready_o,
  input  logic [63:0]          l1_rsp_rdata_i,
  input  logic [2:0]           l1_rsp_status_i
);

  import npu_engine_pkg::*;

  localparam logic [2:0] MEM_REQ_VLEN  = 3'd0;
  localparam logic [2:0] MEM_REQ_MASK  = 3'd1;
  localparam logic [2:0] MEM_REQ_SRC0  = 3'd2;
  localparam logic [2:0] MEM_REQ_SRC1  = 3'd3;
  localparam logic [2:0] MEM_REQ_SRC2  = 3'd4;

  logic                 pending_valid_q;
  logic [2:0]           pending_kind_q;
  logic [2:0]           pending_lane_q;
  logic [1:0]           pending_dtype_q;

  // One task-local beat per input stream. Reads reuse adjacent INT8/INT16
  // lanes; writes invalidate matching words so in-place operations remain
  // ordered. Task boundaries and external writes drop cache ownership;
  // a read crossing an external write cannot refill a stale beat. Accepted
  // hits retain their original data until the consumer takes the response.
  logic [2:0] cache_valid_q, cache_hit_bits;
  logic [17:0] cache_word_q [3];
  logic [63:0] cache_data_q [3];
  logic pending_hit_q, pending_write_q;
  logic pending_cacheable_q;
  logic [17:0] pending_word_q;
  logic [63:0] memory_response_data;
  logic signed [63:0] loaded_element;
  wire cache_hit = |cache_hit_bits;
  wire response_hit = pending_hit_q;
  wire [2:0] response_kind = pending_kind_q;
  wire [2:0] response_lane = pending_lane_q;
  wire [1:0] response_dtype = pending_dtype_q;
  wire memory_request_accept = mem_req_valid_i && mem_req_ready_o;
  wire memory_response_accept = mem_rsp_valid_o && mem_rsp_ready_i;

  for (genvar slot = 0; slot < 3; slot++) begin : g_input_cache
    assign cache_hit_bits[slot] = cache_valid_q[slot] && !mem_req_write_i
        && !external_write_hazard_i && !task_start_i
        && mem_req_kind_i == 3'(slot + 2)
        && input_word_i[slot*18 +: 18] == cache_word_q[slot];
    always_ff @(posedge clk_i) begin
      if (memory_response_accept && !response_hit && !pending_write_q
          && pending_cacheable_q && !external_write_hazard_i && !task_start_i
          && mem_rsp_status_o == 0 && pending_kind_q == 3'(slot + 2)) begin
        cache_word_q[slot] <= pending_word_q;
        cache_data_q[slot] <= l1_rsp_rdata_i;
      end
    end
  end
  always_ff @(posedge clk_i)
    if (memory_request_accept) pending_word_q <= mem_req_addr_i[20:3];

  assign mem_req_ready_o = !pending_valid_q && (cache_hit || l1_req_ready_i);
  // Cache hits are returned from the registered pending record on the next
  // cycle.  The former same-cycle hit response formed a combinational loop
  // from controller request/state logic through cache lookup and back into
  // controller response/error/next-state logic.
  assign mem_rsp_valid_o = pending_valid_q &&
      (pending_hit_q || l1_rsp_valid_i);
  assign mem_rsp_status_o = response_hit ? 3'd0 : l1_rsp_status_i;
  always_comb begin
    memory_response_data = l1_rsp_rdata_i;
    if (response_hit) begin
      memory_response_data = '0;
      for (int slot = 0; slot < 3; slot++)
        if (response_kind == 3'(slot + 2)) memory_response_data |= cache_data_q[slot];
    end
  end
  // QPARAM/VLEN (INT32) and MASK (one byte) never use the operand cache.
  // Their validation path uses only the accepted L1 response lane, so
  // external cache invalidation cannot enter mask or length decisions.
  wire [63:0] unused_metadata_word = l1_rsp_rdata_i >> {pending_lane_q, 3'b000};
  assign metadata_rsp_value_o = unused_metadata_word[31:0];

  assign loaded_element = load_element(
    memory_response_data, response_lane, response_dtype
  );
  assign mem_rsp_element_o = loaded_element[7:0];
  assign mem_rsp_mask_nonzero_o =
    unused_metadata_word[7:0] != 0;

  assign l1_req_valid_o = mem_req_valid_i && !pending_valid_q && !cache_hit;
  assign l1_req_write_o = mem_req_write_i;
  assign l1_req_addr_o = {mem_req_addr_i[20:3], 3'b000};
  assign l1_req_wdata_o = mem_req_write_i ? store_element_data(
    64'd0, mem_req_value_i, mem_req_addr_i[2:0], mem_req_dtype_i
  ) : 64'd0;
  assign l1_req_wstrb_o = mem_req_write_i ? store_element_strb(
    mem_req_addr_i[2:0], mem_req_dtype_i
  ) : 8'd0;
  assign l1_rsp_ready_o = mem_rsp_ready_i && pending_valid_q && !pending_hit_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      pending_valid_q <= 1'b0;
      pending_hit_q <= 1'b0;
      pending_write_q <= 1'b0;
      pending_cacheable_q <= 1'b0;
      cache_valid_q <= '0;
      pending_kind_q <= MEM_REQ_VLEN;
      pending_lane_q <= 3'd0;
      pending_dtype_q <= NPU_DTYPE_INT8;
      src0_value_o <= 32'sd0;
      src1_value_o <= 32'sd0;
      src2_value_o <= 32'sd0;
      mask_value_o <= 1'b1;
    end else begin
      if (memory_request_accept) begin
        pending_valid_q <= 1'b1;
        pending_hit_q <= cache_hit;
        pending_write_q <= mem_req_write_i;
        pending_cacheable_q <= !external_write_hazard_i && !task_start_i;
        pending_kind_q <= mem_req_kind_i;
        pending_lane_q <= mem_req_addr_i[2:0];
        pending_dtype_q <= mem_req_dtype_i;
      end
      if (memory_response_accept) begin
        pending_valid_q <= 1'b0;
        if (mem_rsp_status_o == 0) begin
          case (response_kind)
            MEM_REQ_MASK:
              mask_value_o <= mem_rsp_mask_nonzero_o;
            MEM_REQ_SRC0:
              src0_value_o <= loaded_element[31:0];
            MEM_REQ_SRC1:
              src1_value_o <= loaded_element[31:0];
            MEM_REQ_SRC2:
              src2_value_o <= loaded_element[31:0];
            default: begin end
          endcase
        end
      end
      for (int slot = 0; slot < 3; slot++) begin
        if (memory_response_accept && !response_hit && !pending_write_q
            && pending_cacheable_q && !external_write_hazard_i && !task_start_i
            && mem_rsp_status_o == 0 && pending_kind_q == 3'(slot + 2))
          cache_valid_q[slot] <= 1'b1;
        if (memory_request_accept && mem_req_write_i
            && mem_req_addr_i[20:3] == cache_word_q[slot])
          cache_valid_q[slot] <= 1'b0;
      end
      if (task_start_i || external_write_hazard_i) begin
        cache_valid_q <= '0;
        pending_cacheable_q <= 1'b0;
      end
    end
  end

  npu_complex_math_dispatch u_math_seq (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .req_valid_i(math_req_valid_i),
    .req_ready_o(math_req_ready_o),
    .operation_i(math_operation_i),
    .operand0_i(math_operand0_i),
    .operand1_i(math_operand1_i),
    .rsp_valid_o(math_rsp_valid_o),
    .rsp_ready_i(math_rsp_ready_i),
    .result_o(math_rsp_result_o),
    .alu_req_valid_o(fp_alu_req_valid_o),
    .alu_req_ready_i(fp_alu_req_ready_i),
    .alu_operation_o(fp_alu_operation_o),
    .alu_operand0_o(fp_alu_operand0_o),
    .alu_operand1_o(fp_alu_operand1_o),
    .alu_rsp_valid_i(fp_alu_rsp_valid_i),
    .alu_rsp_ready_o(fp_alu_rsp_ready_o),
    .alu_rsp_result_i(fp_alu_rsp_result_i)
  );

endmodule
