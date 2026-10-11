module npu_complex_mem_request_encode (
  input  npu_complex_mem_request_pkg::npu_complex_mem_request_inputs_t input_i,
  output npu_complex_mem_request_pkg::npu_complex_mem_request_t output_o
);
  import npu_complex_mem_request_pkg::*;
  import npu_engine_pkg::*;

  localparam logic [2:0] MEM_REQ_VLEN   = 3'd0;
  localparam logic [2:0] MEM_REQ_MASK   = 3'd1;
  localparam logic [2:0] MEM_REQ_SRC0   = 3'd2;
  localparam logic [2:0] MEM_REQ_SRC1   = 3'd3;
  localparam logic [2:0] MEM_REQ_SRC2   = 3'd4;
  localparam logic [2:0] MEM_REQ_WRITE  = 3'd5;
  localparam logic [2:0] MEM_REQ_QPARAM = 3'd6;

  always_comb begin
    output_o = '0;
    output_o.kind = MEM_REQ_VLEN;
    output_o.dtype = NPU_DTYPE_INT8;
    output_o.response_ready = input_i.response_wait;

    if (input_i.qparam_req) begin
      output_o.valid = 1'b1;
      output_o.kind = MEM_REQ_QPARAM;
      output_o.addr = input_i.qparam_addr;
      output_o.dtype = NPU_DTYPE_INT32;
    end else if (input_i.lut_preload) begin
      // QLT1 表按 32-bit word 顺序读取；outstanding 时停发请求但接收响应。
      output_o.valid = !input_i.lut_preload_outstanding;
      output_o.response_ready = 1'b1;
      output_o.kind = MEM_REQ_QPARAM;
      output_o.addr = input_i.lut_table_addr + {12'd0, input_i.lut_word, 2'b00};
      output_o.dtype = NPU_DTYPE_INT32;
    end else if (input_i.vlen_req) begin
      output_o.valid = 1'b1;
      output_o.kind = MEM_REQ_VLEN;
      output_o.addr = input_i.vlen_addr;
      output_o.dtype = NPU_DTYPE_INT32;
    end else if (input_i.mask_req) begin
      output_o.valid = 1'b1;
      output_o.kind = MEM_REQ_MASK;
      output_o.addr = input_i.mask_addr;
      output_o.dtype = NPU_DTYPE_INT8;
    end else if (input_i.src0_req) begin
      output_o.valid = 1'b1;
      output_o.kind = MEM_REQ_SRC0;
      output_o.addr = input_i.src0_addr;
      output_o.dtype = input_i.src0_dtype;
      output_o.response_ready = 1'b1;
    end else if (input_i.src1_req) begin
      output_o.valid = 1'b1;
      output_o.kind = MEM_REQ_SRC1;
      output_o.addr = input_i.src1_addr;
      output_o.dtype = input_i.src1_dtype;
      output_o.response_ready = 1'b1;
    end else if (input_i.src2_req) begin
      output_o.valid = 1'b1;
      output_o.kind = MEM_REQ_SRC2;
      output_o.addr = input_i.src2_addr;
      output_o.dtype = input_i.src2_dtype;
      output_o.response_ready = 1'b1;
    end else if (input_i.write_req) begin
      output_o.valid = !input_i.dst_addr[20] && !input_i.packed_int4_defer;
      output_o.write = 1'b1;
      output_o.kind = MEM_REQ_WRITE;
      output_o.addr = input_i.dst_addr[19:0];
      output_o.dtype = input_i.packed_int4_dst ? NPU_DTYPE_INT8 : input_i.dst_dtype;
      if (input_i.packed_int4_dst)
        output_o.value = input_i.col_lsb
          ? {24'd0, input_i.result[3:0], input_i.int4_low_result}
          : {24'd0, 4'd0, input_i.result[3:0]};
      else
        output_o.value = input_i.result;
    end
  end
endmodule
