module npu_complex_datapath (
  input  logic                 clk_i,
  input  logic                 reset_n,

  input  logic                 mem_req_valid_i,
  output logic                 mem_req_ready_o,
  input  logic                 mem_req_write_i,
  input  logic [2:0]           mem_req_kind_i,
  input  logic [19:0]          mem_req_addr_i,
  input  logic [1:0]           mem_req_dtype_i,
  input  logic signed [31:0]   mem_req_value_i,
  output logic                 mem_rsp_valid_o,
  input  logic                 mem_rsp_ready_i,
  output logic [2:0]           mem_rsp_status_o,
  output logic signed [63:0]   mem_rsp_element_o,
  output logic                 mem_rsp_mask_nonzero_o,

  output logic signed [63:0]   src0_value_o,
  output logic signed [63:0]   src1_value_o,
  output logic signed [63:0]   src2_value_o,
  output logic                 mask_value_o,

  input  logic                 math_req_valid_i,
  output logic                 math_req_ready_o,
  input  logic [3:0]           math_operation_i,
  input  logic [31:0]          math_operand0_i,
  input  logic [31:0]          math_operand1_i,
  output logic                 math_rsp_valid_o,
  input  logic                 math_rsp_ready_i,
  output logic [31:0]          math_rsp_result_o,

  output logic                 l1_req_valid_o,
  input  logic                 l1_req_ready_i,
  output logic                 l1_req_write_o,
  output logic [19:0]          l1_req_addr_o,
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

  wire memory_request_accept = mem_req_valid_i && l1_req_ready_i;
  wire memory_response_accept =
    l1_rsp_valid_i && mem_rsp_ready_i && pending_valid_q;

  assign mem_req_ready_o = l1_req_ready_i;
  assign mem_rsp_valid_o = l1_rsp_valid_i;
  assign mem_rsp_status_o = l1_rsp_status_i;
  assign mem_rsp_element_o = load_element(
    l1_rsp_rdata_i, pending_lane_q, pending_dtype_q
  );
  assign mem_rsp_mask_nonzero_o =
    l1_rsp_rdata_i[pending_lane_q * 8 +: 8] != 0;

  assign l1_req_valid_o = mem_req_valid_i;
  assign l1_req_write_o = mem_req_write_i;
  assign l1_req_addr_o = {mem_req_addr_i[19:3], 3'b000};
  assign l1_req_wdata_o = mem_req_write_i ? store_element_data(
    64'd0, mem_req_value_i, mem_req_addr_i[2:0], mem_req_dtype_i
  ) : 64'd0;
  assign l1_req_wstrb_o = mem_req_write_i ? store_element_strb(
    mem_req_addr_i[2:0], mem_req_dtype_i
  ) : 8'd0;
  assign l1_rsp_ready_o = mem_rsp_ready_i;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      pending_valid_q <= 1'b0;
      pending_kind_q <= MEM_REQ_VLEN;
      pending_lane_q <= 3'd0;
      pending_dtype_q <= NPU_DTYPE_INT8;
      src0_value_o <= 64'sd0;
      src1_value_o <= 64'sd0;
      src2_value_o <= 64'sd0;
      mask_value_o <= 1'b1;
    end else begin
      if (memory_request_accept) begin
        pending_valid_q <= 1'b1;
        pending_kind_q <= mem_req_kind_i;
        pending_lane_q <= mem_req_addr_i[2:0];
        pending_dtype_q <= mem_req_dtype_i;
      end
      if (memory_response_accept) begin
        pending_valid_q <= 1'b0;
        if (l1_rsp_status_i == 0) begin
          case (pending_kind_q)
            MEM_REQ_MASK:
              mask_value_o <= mem_rsp_mask_nonzero_o;
            MEM_REQ_SRC0:
              src0_value_o <= mem_rsp_element_o;
            MEM_REQ_SRC1:
              src1_value_o <= mem_rsp_element_o;
            MEM_REQ_SRC2:
              src2_value_o <= mem_rsp_element_o;
            default: begin end
          endcase
        end
      end
    end
  end

  npu_complex_math_seq u_math_seq (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .req_valid_i(math_req_valid_i),
    .req_ready_o(math_req_ready_o),
    .operation_i(math_operation_i),
    .operand0_i(math_operand0_i),
    .operand1_i(math_operand1_i),
    .rsp_valid_o(math_rsp_valid_o),
    .rsp_ready_i(math_rsp_ready_i),
    .result_o(math_rsp_result_o)
  );

endmodule
