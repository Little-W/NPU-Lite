// 测试专用：冻结 58af639 的块式 Q31 参考，不进入生产 RTL 文件表。
/*
 * Packed integer post-operation stream for compiler-generated Transformer
 * tiles.  Two Q31 lanes accept two adjacent values every cycle.  QADD
 * schedules its two input scales and final output scale through the same
 * pair of pipelines; QMUL and REQUANT use one pass.  L1 traffic is issued in
 * 64-bit beats and results are packed before writeback.
 *
 * The compatibility controller remains responsible for short, broadcast,
 * strided, INT4 and otherwise irregular descriptors.  This stream only owns
 * aligned one-row tiles whose length is a whole output beat.
 */
module npu_quant_block_reference (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input  logic [7:0]    opcode_i,
  input  logic [1:0]    src0_dtype_i,
  input  logic [1:0]    src1_dtype_i,
  input  logic [1:0]    dst_dtype_i,
  input  logic [20:0]   src0_base_i,
  input  logic [20:0]   src1_base_i,
  input  logic [20:0]   dst_base_i,
  input  logic [20:0]   qparams_base_i,
  input  logic [8:0]    length_i,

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
  input  logic [2:0]    l1_rsp_status_i
);
  import npu_engine_pkg::*;

  localparam logic [31:0] QADD_MAGIC     = 32'h3144_4151;
  localparam logic [31:0] QMUL_MAGIC     = 32'h314c_4d51;
  localparam logic [31:0] QREQUANT_MAGIC = 32'h3151_5251;

  typedef enum logic [2:0] {
    ST_IDLE, ST_QPARAM, ST_QCHECK, ST_LOAD, ST_COMPUTE, ST_WRITE, ST_DONE
  } state_t;
  state_t state_q;

  logic [7:0] opcode_q;
  logic qadd_active_q;
  logic [1:0] src0_dtype_q, src1_dtype_q, dst_dtype_q;
  logic [20:0] src0_base_q, src1_base_q, dst_base_q, qparams_base_q;
  logic [8:0] length_q, block_base_q;
  logic [31:0] qparam_q [0:15];
  logic [63:0] src0_word_q [0:3];
  logic [63:0] src1_word_q [0:3];
  logic signed [31:0] output_q [0:7];

  logic [3:0] qparam_issue_q, qparam_rsp_q;
  logic [3:0] load_issue_q, load_rsp_q;
  logic [5:0] compute_issue_q, compute_rsp_q;
  logic write_issued_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;
  logic error_q;

  wire task_start = task_valid_i && task_ready_o;
  wire qadd_mode = qadd_active_q;
  wire qmul_mode = opcode_q == NPU_COMPLEX_MUL_RESCALE;
  wire requant_mode = opcode_q == NPU_COMPLEX_REQUANTIZE;
  wire [3:0] block_elements = dst_dtype_q == NPU_DTYPE_INT8 ? 4'd8 : 4'd4;
  wire [5:0] block_elements_compute = {2'd0, block_elements};
  wire [8:0] block_elements_length = {5'd0, block_elements};

  function automatic logic [3:0] source_beats(
    input logic [1:0] dtype,
    input logic [3:0] elements
  );
    begin
      case (dtype)
        NPU_DTYPE_INT8:  source_beats = 4'd1;
        NPU_DTYPE_INT16: source_beats = {1'b0, elements[3:2]} +
                                       {3'd0, |elements[1:0]};
        default:         source_beats = {1'b0, elements[3:1]} +
                                       {3'd0, elements[0]};
      endcase
    end
  endfunction

  wire [3:0] src0_beats = source_beats(src0_dtype_q, block_elements);
  wire [3:0] src1_beats = (qadd_mode || qmul_mode)
      ? source_beats(src1_dtype_q, block_elements) : 4'd0;
  wire [4:0] total_load_beats = {1'b0, src0_beats} +
                                {1'b0, src1_beats};
  wire [5:0] total_compute_ops = qadd_mode
      ? block_elements_compute * 3 : block_elements_compute;
  wire qadd_issue_dependency_ready = !qadd_mode ? 1'b1 :
      compute_issue_q < block_elements_compute ? 1'b1 :
      // 两个输入的缩放相互独立，可连续发射；最终求和仅等待本对元素的两个结果。
      // 返回顺序与发射顺序一致，故计数阈值精确标记第二输入该对元素已提交。
      compute_issue_q < (block_elements_compute << 1)
        ? 1'b1 : scaled_read_ready_q && compute_rsp_q >= (compute_issue_q-block_elements_compute+6'd2);

  function automatic logic [2:0] dtype_bytes_local(input logic [1:0] dtype);
    begin
      case (dtype)
        NPU_DTYPE_INT8:  dtype_bytes_local = 3'd1;
        NPU_DTYPE_INT16: dtype_bytes_local = 3'd2;
        default:         dtype_bytes_local = 3'd4;
      endcase
    end
  endfunction

  wire [2:0] src0_bytes = dtype_bytes_local(src0_dtype_q);
  wire [2:0] src1_bytes = dtype_bytes_local(src1_dtype_q);
  wire [2:0] dst_bytes = dtype_bytes_local(dst_dtype_q);
  // The destination beat defines the block element count.  A widening
  // INT8-to-INT16 requant therefore advances the source by four bytes per
  // block.  Keep the L1 request beat aligned and select the required half
  // from the returned word instead of issuing an illegal address such as
  // base+4.
  wire [20:0] block_src0_byte_addr = src0_base_q +
      20'(block_base_q * src0_bytes);
  wire [20:0] block_src0_addr = {block_src0_byte_addr[20:3], 3'b000};
  wire [2:0] src0_element_offset =
      src0_dtype_q == NPU_DTYPE_INT8 ? block_src0_byte_addr[2:0] :
      src0_dtype_q == NPU_DTYPE_INT16 ? {1'b0, block_src0_byte_addr[2:1]} :
                                        {2'b00, block_src0_byte_addr[2]};
  wire [20:0] block_src1_addr = src1_base_q +
      20'(block_base_q * src1_bytes);
  wire [20:0] block_dst_addr = dst_base_q +
      20'(block_base_q * dst_bytes);

  wire [255:0] src0_flat = {
    src0_word_q[3], src0_word_q[2], src0_word_q[1], src0_word_q[0]
  };
  wire [255:0] src1_flat = {
    src1_word_q[3], src1_word_q[2], src1_word_q[1], src1_word_q[0]
  };

  function automatic logic signed [31:0] unpack_element(
    input logic [255:0] words,
    input logic [1:0] dtype,
    input logic [2:0] index
  );
    begin
      case (dtype)
        NPU_DTYPE_INT8:
          unpack_element = {{24{words[index*8 + 7]}},
                            words[index*8 +: 8]};
        NPU_DTYPE_INT16:
          unpack_element = {{16{words[index*16 + 15]}},
                            words[index*16 +: 16]};
        default:
          unpack_element = words[index*32 +: 32];
      endcase
    end
  endfunction

  logic [1:0] issue_phase;
  logic [2:0] issue_element [0:1];
  always_comb begin
    issue_phase = 2'd2;
    issue_element[0] = compute_issue_q[2:0];
    issue_element[1] = compute_issue_q[2:0] + 3'd1;
    if (qadd_mode) begin
      if (compute_issue_q < block_elements_compute) begin
        issue_phase = 2'd0;
      end else if (compute_issue_q < (block_elements_compute << 1)) begin
        issue_phase = 2'd1;
        issue_element[0] = compute_issue_q[2:0] - block_elements[2:0];
        issue_element[1] = compute_issue_q[2:0] - block_elements[2:0] +
                           3'd1;
      end else begin
        issue_phase = 2'd2;
      end
    end
  end

  // 每个源的两条邻接INT32结果打包成64位，单1R1W BRAM即可供两lane求和。
  wire [1:0] scaled_read_pair = issue_phase==2 && q31_req_valid
      ? (issue_element[0][2:1]+2'd1) : issue_phase==2 ? issue_element[0][2:1] : 2'd0;
  wire [63:0] scaled_read0,scaled_read1;
  logic scaled_read_ready_q;
  wire [5:0] prefetched_element = {3'd0,issue_element[0]} +
      (issue_phase==2 && q31_req_valid ? 6'd2 : 6'd0);
  // 只把已在前一拍提交的字作为同步RAM预取有效；同址写/读不依赖新数据旁路。
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)scaled_read_ready_q<=0;
    else scaled_read_ready_q<=state_q==ST_COMPUTE && qadd_mode && issue_phase==2 &&
      compute_rsp_q>=block_elements_compute+prefetched_element+6'd2;
  end

  npu_sync_sdp_ram #(.WIDTH(64),.DEPTH(4),.BLOCK_RAM(1'b1)) u_scaled0(
    .clk_i(clk_i),.write_valid_i(q31_rsp_valid_q && q31_rsp_tag_q[0][4:3]==0),
    .write_addr_i(q31_rsp_tag_q[0][2:1]),.write_data_i({q31_rsp_result_q[1],q31_rsp_result_q[0]}),
    .read_valid_i(state_q==ST_COMPUTE),.read_addr_i(scaled_read_pair),.read_data_o(scaled_read0));
  npu_sync_sdp_ram #(.WIDTH(64),.DEPTH(4),.BLOCK_RAM(1'b1)) u_scaled1(
    .clk_i(clk_i),.write_valid_i(q31_rsp_valid_q && q31_rsp_tag_q[0][4:3]==1),
    .write_addr_i(q31_rsp_tag_q[0][2:1]),.write_data_i({q31_rsp_result_q[1],q31_rsp_result_q[0]}),
    .read_valid_i(state_q==ST_COMPUTE),.read_addr_i(scaled_read_pair),.read_data_o(scaled_read1));
  logic signed [31:0] issue_src0 [0:1];
  logic signed [31:0] issue_src1 [0:1];
  logic signed [31:0] q31_req_value [0:1];
  logic signed [31:0] q31_req_multiplier [0:1];
  logic signed [5:0] q31_req_shift [0:1];
  always_comb begin
    for (int lane = 0; lane < 2; lane++) begin
      issue_src0[lane] = unpack_element(
          src0_flat, src0_dtype_q,
          issue_element[lane] + src0_element_offset);
      issue_src1[lane] = unpack_element(
          src1_flat, src1_dtype_q, issue_element[lane]);
      q31_req_value[lane] = issue_src0[lane];
      q31_req_multiplier[lane] = $signed(qparam_q[2]);
      q31_req_shift[lane] = $signed(qparam_q[3][5:0]);
      if (qadd_mode) begin
        case (issue_phase)
          2'd0: begin
            q31_req_value[lane] =
                $signed(issue_src0[lane]) + $signed(qparam_q[1]);
            q31_req_multiplier[lane] = $signed(qparam_q[4]);
            q31_req_shift[lane] = $signed(qparam_q[7][5:0]);
                   end
          2'd1: begin
            q31_req_value[lane] =
                $signed(issue_src1[lane]) + $signed(qparam_q[2]);
            q31_req_multiplier[lane] = $signed(qparam_q[5]);
            q31_req_shift[lane] = $signed(qparam_q[8][5:0]);
          end
          default: begin
            q31_req_value[lane] =
                $signed(scaled_read0[lane*32 +: 32]) +
                $signed(scaled_read1[lane*32 +: 32]);
            q31_req_multiplier[lane] = $signed(qparam_q[6]);
            q31_req_shift[lane] = $signed(qparam_q[9][5:0]);
          end
        endcase
      end else if (qmul_mode) begin
        // QMul's centered operands are captured before multiplication below.
        // Keeping the product out of this decode/unpack cone avoids chaining
        // a variable-width input mux and a 32x32 product in one cycle.
        // QMUL 第一中心值与其他操作的输入互斥，共用 input_value 寄存级。
        q31_req_value[lane] = $signed(issue_src0[lane]) + $signed(qparam_q[1]);
        q31_req_multiplier[lane] = $signed(qparam_q[4]);
        q31_req_shift[lane] = $signed(qparam_q[5][5:0]);
      end
    end
  end

  wire q31_req_valid = state_q == ST_COMPUTE &&
                       compute_issue_q < total_compute_ops &&
                       qadd_issue_dependency_ready;
  logic [4:0] q31_req_tag [0:1];
  logic q31_input_valid_q, q31_mul_valid_q, q31_s0_valid_q;
  logic q31_s1_valid_q;
  logic q31_s2_valid_q, q31_rsp_valid_q;
  // 保留QMUL乘法前后FF，避免DSP内部短保持路径；Q31时序/舍入顺序不变。
  (* dont_touch="true" *) logic signed [31:0] q31_input_value_q [0:1];
  logic [4:0] q31_input_left_shift_q [0:1];
  // 路由和 qparams 校验限制 QMUL 为 INT8/INT16：INT8 中心值范围 [-256,255]，
  // INT16 的零点必须为零。17 位精确覆盖两者，低 32 位乘积合同保持不变。
  (* dont_touch="true" *) logic signed [16:0] q31_input_center1_q [0:1];
  logic signed [31:0] q31_input_multiplier_q [0:1];
  logic signed [5:0] q31_input_shift_q [0:1];
  logic [4:0] q31_input_tag_q [0:1];
  (* dont_touch="true" *) logic signed [31:0] q31_mul_value_q [0:1];
  logic signed [31:0] q31_mul_multiplier_q [0:1];
  logic signed [5:0] q31_mul_shift_q [0:1];
  logic [4:0] q31_mul_tag_q [0:1];
  logic q31_s1_saturate_q [0:1];
  logic signed [31:0] q31_s0_value_q [0:1];
  logic signed [31:0] q31_s0_multiplier_q [0:1];
  logic [4:0] q31_s0_exponent_q [0:1];
  logic [4:0] q31_s1_exponent_q [0:1];
  logic [4:0] q31_s2_exponent_q [0:1];
  logic [4:0] q31_s0_tag_q [0:1];
  logic [4:0] q31_s1_tag_q [0:1];
  logic [4:0] q31_s2_tag_q [0:1];
  logic [4:0] q31_rsp_tag_q [0:1];
  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [62:0] q31_product_q [0:1];
  /* verilator lint_on UNUSEDSIGNAL */
  logic signed [31:0] q31_high_q [0:1];
  logic signed [31:0] q31_rsp_result_q [0:1];

  function automatic logic signed [31:0] round_divide_by_pot(
    input logic signed [31:0] value,
    input logic [4:0] exponent
  );
    logic signed [31:0] quotient;
    logic [31:0] remainder_mask;
    logic [31:0] remainder;
    logic [31:0] threshold;
    logic increment;
    begin
      quotient = value >>> exponent;
      remainder_mask = (32'd1 << exponent) - 32'd1;
      remainder = $unsigned(value) & remainder_mask;
      threshold = (remainder_mask >> 1) + {31'd0, value[31]};
      increment = remainder > threshold;
      round_divide_by_pot = quotient + $signed({31'd0, increment});
    end
  endfunction

  logic signed [31:0] q31_high_next [0:1];
  logic signed [31:0] q31_input_product [0:1];
  logic signed [31:0] q31_mul_value_next [0:1];
  always_comb begin
    for (int lane = 0; lane < 2; lane++) begin
      q31_req_tag[lane] = {issue_phase, issue_element[lane]};
      q31_high_next[lane] = q31_s1_saturate_q[lane]
          ? 32'sh7fff_ffff
          : $signed(q31_product_q[lane][62:31]) +
            $signed({31'd0, q31_product_q[lane][30]});
      q31_input_product[lane] =
          $signed(q31_input_value_q[lane][16:0]) * q31_input_center1_q[lane];
      q31_mul_value_next[lane] = q31_mul_shift_q[lane] > 0
          ? q31_mul_value_q[lane] <<< q31_mul_shift_q[lane][4:0]
          : q31_mul_value_q[lane];
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      q31_input_valid_q <= 1'b0;
      q31_mul_valid_q <= 1'b0;
      q31_s0_valid_q <= 1'b0;
      q31_s1_valid_q <= 1'b0;
      q31_s2_valid_q <= 1'b0;
      q31_rsp_valid_q <= 1'b0;
      for (int lane = 0; lane < 2; lane++) begin
        q31_input_value_q[lane] <= 32'sd0;
        q31_input_left_shift_q[lane] <= 5'd0;
        q31_input_center1_q[lane] <= 17'sd0;
        q31_input_multiplier_q[lane] <= 32'sd0;
        q31_input_shift_q[lane] <= 6'sd0;
        q31_input_tag_q[lane] <= 5'd0;
        q31_mul_value_q[lane] <= 32'sd0;
        q31_mul_multiplier_q[lane] <= 32'sd0;
        q31_mul_shift_q[lane] <= 6'sd0;
        q31_mul_tag_q[lane] <= 5'd0;
        q31_s1_saturate_q[lane] <= 1'b0;
        q31_s0_value_q[lane] <= 32'sd0;
        q31_s0_multiplier_q[lane] <= 32'sd0;
        q31_s0_exponent_q[lane] <= 5'd0;
        q31_s1_exponent_q[lane] <= 5'd0;
        q31_s2_exponent_q[lane] <= 5'd0;
        q31_s0_tag_q[lane] <= 5'd0;
        q31_s1_tag_q[lane] <= 5'd0;
        q31_s2_tag_q[lane] <= 5'd0;
        q31_rsp_tag_q[lane] <= 5'd0;
        q31_product_q[lane] <= 63'sd0;
        q31_high_q[lane] <= 32'sd0;
        q31_rsp_result_q[lane] <= 32'sd0;
      end
    end else if (state_q != ST_COMPUTE) begin
      q31_input_valid_q <= 1'b0;
      q31_mul_valid_q <= 1'b0;
      q31_s0_valid_q <= 1'b0;
      q31_s1_valid_q <= 1'b0;
      q31_s2_valid_q <= 1'b0;
      q31_rsp_valid_q <= 1'b0;
    end else begin
      q31_input_valid_q <= q31_req_valid;
      q31_mul_valid_q <= q31_input_valid_q;
      q31_s0_valid_q <= q31_mul_valid_q;
      q31_s1_valid_q <= q31_s0_valid_q;
      q31_s2_valid_q <= q31_s1_valid_q;
      q31_rsp_valid_q <= q31_s2_valid_q;
      for (int lane = 0; lane < 2; lane++) begin
        if (q31_req_valid) begin
          q31_input_value_q[lane] <= q31_req_value[lane];
          q31_input_left_shift_q[lane] <=
              qadd_mode && issue_phase != 2'd2
                  ? qparam_q[10][4:0] : 5'd0;
          q31_input_center1_q[lane] <=
              17'($signed(issue_src1[lane]) + $signed(qparam_q[2]));
          q31_input_multiplier_q[lane] <= q31_req_multiplier[lane];
          q31_input_shift_q[lane] <= q31_req_shift[lane];
          q31_input_tag_q[lane] <= q31_req_tag[lane];
        end
        if (q31_input_valid_q) begin
          // QMUL 乘积与 QADD/REQUANT 输入在同一指令内互斥，共用一个载荷寄存级。
          q31_mul_value_q[lane] <= qmul_mode ? q31_input_product[lane] :
              (q31_input_left_shift_q[lane] != 0
                ? q31_input_value_q[lane] <<< q31_input_left_shift_q[lane]
                : q31_input_value_q[lane]);
          q31_mul_multiplier_q[lane] <= q31_input_multiplier_q[lane];
          q31_mul_shift_q[lane] <= q31_input_shift_q[lane];
          q31_mul_tag_q[lane] <= q31_input_tag_q[lane];
        end
        if (q31_mul_valid_q) begin
          q31_s0_value_q[lane] <= q31_mul_value_next[lane];
          q31_s0_multiplier_q[lane] <= q31_mul_multiplier_q[lane];
          q31_s0_exponent_q[lane] <= q31_mul_shift_q[lane] > 0
              ? 5'd0 : 5'(-q31_mul_shift_q[lane]);
          q31_s0_tag_q[lane] <= q31_mul_tag_q[lane];
        end
        if (q31_s0_valid_q) begin
          q31_product_q[lane] <=
              63'($signed(q31_s0_value_q[lane]) *
                  $signed(q31_s0_multiplier_q[lane]));
          q31_s1_saturate_q[lane] <=
              q31_s0_value_q[lane] == 32'sh8000_0000 &&
              q31_s0_multiplier_q[lane] == 32'sh8000_0000;
          q31_s1_exponent_q[lane] <= q31_s0_exponent_q[lane];
          q31_s1_tag_q[lane] <= q31_s0_tag_q[lane];
        end
        if (q31_s1_valid_q) begin
          q31_high_q[lane] <= q31_high_next[lane];
          q31_s2_exponent_q[lane] <= q31_s1_exponent_q[lane];
          q31_s2_tag_q[lane] <= q31_s1_tag_q[lane];
        end
        if (q31_s2_valid_q) begin
          q31_rsp_result_q[lane] <= round_divide_by_pot(
              q31_high_q[lane], q31_s2_exponent_q[lane]);
          q31_rsp_tag_q[lane] <= q31_s2_tag_q[lane];
        end
      end
    end
  end

  logic signed [32:0] q31_with_offset [0:1];
  logic signed [31:0] q31_clamped [0:1];
  always_comb begin
    for (int lane = 0; lane < 2; lane++) begin
      q31_with_offset[lane] =
          $signed({q31_rsp_result_q[lane][31], q31_rsp_result_q[lane]}) +
          $signed({qparam_q[qadd_mode ? 3 : (qmul_mode ? 3 : 1)][31],
                   qparam_q[qadd_mode ? 3 : (qmul_mode ? 3 : 1)]});
      if (q31_with_offset[lane] < $signed({
            qparam_q[qadd_mode ? 11 : (qmul_mode ? 6 : 4)][31],
            qparam_q[qadd_mode ? 11 : (qmul_mode ? 6 : 4)]}))
        q31_clamped[lane] = $signed(qparam_q[qadd_mode ? 11 :
                                            (qmul_mode ? 6 : 4)]);
      else if (q31_with_offset[lane] > $signed({
            qparam_q[qadd_mode ? 12 : (qmul_mode ? 7 : 5)][31],
            qparam_q[qadd_mode ? 12 : (qmul_mode ? 7 : 5)]}))
        q31_clamped[lane] = $signed(qparam_q[qadd_mode ? 12 :
                                            (qmul_mode ? 7 : 5)]);
      else
        q31_clamped[lane] = q31_with_offset[lane][31:0];
    end
  end

  logic [63:0] packed_output;
  always_comb begin
    packed_output = 64'd0;
    if (dst_dtype_q == NPU_DTYPE_INT8) begin
      for (int lane = 0; lane < 8; lane++)
        packed_output[lane*8 +: 8] = output_q[lane][7:0];
    end else begin
      for (int lane = 0; lane < 4; lane++)
        packed_output[lane*16 +: 16] = output_q[lane][15:0];
    end
  end

  wire qparam_request = state_q == ST_QPARAM && !error_q &&
                        qparam_issue_q < 4'd8;
  wire load_request = state_q == ST_LOAD && !error_q &&
                      {1'b0, load_issue_q} < total_load_beats;
  wire write_request = state_q == ST_WRITE && !error_q && !write_issued_q;
  wire [2:0] load_issue_src1_index =
      load_issue_q[2:0] - src0_beats[2:0];
  wire [2:0] load_rsp_src1_index = load_rsp_q[2:0] - src0_beats[2:0];
  assign l1_req_valid_o = qparam_request || load_request || write_request;
  assign l1_req_write_o = write_request;
  assign l1_req_addr_o = qparam_request
      ? qparams_base_q + {13'd0, qparam_issue_q[2:0], 3'b000}
      : load_request
        ? (load_issue_q < src0_beats
            ? block_src0_addr + {13'd0, load_issue_q[2:0], 3'b000}
            : block_src1_addr +
              {13'd0, load_issue_src1_index, 3'b000})
        : block_dst_addr;
  assign l1_req_wdata_o = write_request ? packed_output : 64'd0;
  assign l1_req_wstrb_o = write_request ? 8'hff : 8'd0;
  assign l1_rsp_ready_o = state_q == ST_QPARAM || state_q == ST_LOAD ||
                          state_q == ST_WRITE;
  assign write_intent_o = l1_req_valid_o && l1_req_write_o;
  assign write_intent_addr_o = l1_req_addr_o;
  wire request_fire = l1_req_valid_o && l1_req_ready_i;
  wire response_fire = l1_rsp_valid_i && l1_rsp_ready_o;
  wire [4:0] qparam_issue_after_fire = {1'b0, qparam_issue_q} +
      {4'd0, request_fire};
  wire [4:0] qparam_rsp_after_fire = {1'b0, qparam_rsp_q} +
      {4'd0, response_fire};
  wire [4:0] load_issue_after_fire = {1'b0, load_issue_q} +
      {4'd0, request_fire};
  wire [4:0] load_rsp_after_fire = {1'b0, load_rsp_q} +
      {4'd0, response_fire};

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic fits_signed_dtype(
    input logic signed [31:0] value,
    input logic [1:0] dtype
  );
    begin
      case (dtype)
        NPU_DTYPE_INT8:
          fits_signed_dtype = value[31:7] == {25{value[7]}};
        NPU_DTYPE_INT16:
          fits_signed_dtype = value[31:15] == {17{value[15]}};
        default:
          fits_signed_dtype = 1'b1;
      endcase
    end
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  function automatic logic fits_shifted_zero_point(
    input logic signed [31:0] value,
    input logic [1:0] dtype
  );
    begin
      case (dtype)
        NPU_DTYPE_INT8:
          fits_shifted_zero_point =
              (fits_signed_dtype(value, dtype) && value != -32'sd128) ||
              value == 32'sd128;
        NPU_DTYPE_INT16:
          fits_shifted_zero_point =
              (fits_signed_dtype(value, dtype) && value != -32'sd32768) ||
              value == 32'sd32768;
        default:
          fits_shifted_zero_point = 1'b0;
      endcase
    end
  endfunction

  wire qparams_valid =
      (qadd_mode && qparam_q[0] == QADD_MAGIC &&
       qparam_q[13] == 0 && qparam_q[14] == 0 && qparam_q[15] == 0 &&
       $signed(qparam_q[4]) >= 0 && $signed(qparam_q[5]) >= 0 &&
       $signed(qparam_q[6]) >= 0 &&
       $signed(qparam_q[7]) >= -31 && $signed(qparam_q[7]) <= 0 &&
       $signed(qparam_q[8]) >= -31 && $signed(qparam_q[8]) <= 0 &&
       $signed(qparam_q[9]) >= -31 && $signed(qparam_q[9]) <= 0 &&
       ($signed(qparam_q[7]) != 0 ||
        $signed(qparam_q[4]) <= 32'sh4000_0000) &&
       ($signed(qparam_q[8]) != 0 ||
        $signed(qparam_q[5]) <= 32'sh4000_0000) &&
       qparam_q[10] ==
          (src0_dtype_q == NPU_DTYPE_INT16 ? 32'd15 : 32'd20) &&
       fits_shifted_zero_point($signed(qparam_q[1]), src0_dtype_q) &&
       fits_shifted_zero_point($signed(qparam_q[2]), src0_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[3]), src0_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[11]), src0_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[12]), src0_dtype_q) &&
       $signed(qparam_q[11]) <= $signed(qparam_q[12])) ||
      (qmul_mode && qparam_q[0] == QMUL_MAGIC &&
       $signed(qparam_q[4]) >= 0 &&
       qparam_q[8] == 0 && qparam_q[9] == 0 && qparam_q[10] == 0 &&
       qparam_q[11] == 0 && qparam_q[12] == 0 && qparam_q[13] == 0 &&
       qparam_q[14] == 0 && qparam_q[15] == 0 &&
       $signed(qparam_q[5]) >= -31 &&
       (src0_dtype_q == NPU_DTYPE_INT8
          ? (fits_shifted_zero_point($signed(qparam_q[1]), src0_dtype_q) &&
             fits_shifted_zero_point($signed(qparam_q[2]), src0_dtype_q) &&
             fits_signed_dtype($signed(qparam_q[3]), src0_dtype_q) &&
             $signed(qparam_q[5]) <= 15)
          : (qparam_q[1] == 0 && qparam_q[2] == 0 &&
             qparam_q[3] == 0 && $signed(qparam_q[5]) <= 0)) &&
       fits_signed_dtype($signed(qparam_q[6]), src0_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[7]), src0_dtype_q) &&
       $signed(qparam_q[6]) <= $signed(qparam_q[7])) ||
      (requant_mode && qparam_q[0] == QREQUANT_MAGIC &&
       $signed(qparam_q[2]) >= 0 &&
       qparam_q[6] == 0 && qparam_q[7] == 0 && qparam_q[8] == 0 &&
       qparam_q[9] == 0 && qparam_q[10] == 0 && qparam_q[11] == 0 &&
       qparam_q[12] == 0 && qparam_q[13] == 0 && qparam_q[14] == 0 &&
       qparam_q[15] == 0 &&
       $signed(qparam_q[3]) >= -31 &&
       (src0_dtype_q == NPU_DTYPE_INT8
          ? $signed(qparam_q[3]) <= 23
          : src0_dtype_q == NPU_DTYPE_INT16
            ? $signed(qparam_q[3]) <= 15
            : $signed(qparam_q[3]) <= 0) &&
       fits_signed_dtype($signed(qparam_q[1]), dst_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[4]), dst_dtype_q) &&
       fits_signed_dtype($signed(qparam_q[5]), dst_dtype_q) &&
       $signed(qparam_q[4]) <= $signed(qparam_q[5]));

  assign task_ready_o = state_q == ST_IDLE;
  assign done_valid_o = state_q == ST_DONE;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;
  assign done_progress_o = progress_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      opcode_q <= 8'd0;
      qadd_active_q <= 1'b0;
      src0_dtype_q <= NPU_DTYPE_INT8;
      src1_dtype_q <= NPU_DTYPE_INT8;
      dst_dtype_q <= NPU_DTYPE_INT8;
      src0_base_q <= 20'd0;
      src1_base_q <= 20'd0;
      dst_base_q <= 20'd0;
      qparams_base_q <= 20'd0;
      length_q <= 9'd0;
      block_base_q <= 9'd0;
      qparam_issue_q <= 4'd0;
      qparam_rsp_q <= 4'd0;
      load_issue_q <= 4'd0;
      load_rsp_q <= 4'd0;
      compute_issue_q <= 6'd0;
      compute_rsp_q <= 6'd0;
      write_issued_q <= 1'b0;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= 64'd0;
      error_q <= 1'b0;
      for (int index = 0; index < 16; index++) qparam_q[index] <= 32'd0;
      for (int index = 0; index < 4; index++) begin
        src0_word_q[index] <= 64'd0;
        src1_word_q[index] <= 64'd0;
      end
      for (int index = 0; index < 8; index++) begin
        output_q[index] <= 32'sd0;
      end
    end else begin
      if (task_start) begin
        opcode_q <= opcode_i;
        qadd_active_q <= opcode_i == NPU_COMPLEX_ADD_RESCALE;
        src0_dtype_q <= src0_dtype_i;
        src1_dtype_q <= src1_dtype_i;
        dst_dtype_q <= dst_dtype_i;
        src0_base_q <= src0_base_i;
        src1_base_q <= src1_base_i;
        dst_base_q <= dst_base_i;
        qparams_base_q <= qparams_base_i;
        length_q <= length_i;
        block_base_q <= 9'd0;
        qparam_issue_q <= 4'd0;
        qparam_rsp_q <= 4'd0;
        load_issue_q <= 4'd0;
        load_rsp_q <= 4'd0;
        compute_issue_q <= 6'd0;
        compute_rsp_q <= 6'd0;
        write_issued_q <= 1'b0;
        status_q <= desc_valid_i ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
        fault_addr_q <= 48'd0;
        progress_q <= 64'd0;
        error_q <= !desc_valid_i;
        state_q <= desc_valid_i ? ST_QPARAM : ST_DONE;
      end else begin
        case (state_q)
          ST_QPARAM: begin
            if (request_fire) qparam_issue_q <= qparam_issue_q + 1'b1;
            if (response_fire) begin
              qparam_rsp_q <= qparam_rsp_q + 1'b1;
              if (l1_rsp_status_i != 0) begin
                if (!error_q) begin
                  status_q <= memory_status_to_task(l1_rsp_status_i);
                  fault_addr_q <= {28'd0, qparams_base_q +
                      {13'd0, qparam_rsp_q[2:0], 3'b000}};
                end
                error_q <= 1'b1;
              end else if (!error_q) begin
                qparam_q[{qparam_rsp_q[2:0], 1'b0}] <= l1_rsp_rdata_i[31:0];
                qparam_q[{qparam_rsp_q[2:0], 1'b1}] <= l1_rsp_rdata_i[63:32];
              end
              if (error_q || l1_rsp_status_i != 0) begin
                if (qparam_rsp_after_fire == qparam_issue_after_fire)
                  state_q <= ST_DONE;
              end else if (qparam_rsp_after_fire == 5'd8) begin
                state_q <= ST_QCHECK;
              end
            end
          end

          ST_QCHECK: begin
            if (!qparams_valid) begin
              status_q <= NPU_STATUS_BAD_DESC;
              fault_addr_q <= {28'd0, qparams_base_q};
              state_q <= ST_DONE;
            end else begin
              load_issue_q <= 4'd0;
              load_rsp_q <= 4'd0;
              state_q <= ST_LOAD;
            end
          end

          ST_LOAD: begin
            if (request_fire) load_issue_q <= load_issue_q + 1'b1;
            if (response_fire) begin
              load_rsp_q <= load_rsp_q + 1'b1;
              if (l1_rsp_status_i != 0) begin
                if (!error_q) begin
                  status_q <= memory_status_to_task(l1_rsp_status_i);
                  fault_addr_q <= {28'd0,
                      load_rsp_q < src0_beats
                        ? block_src0_addr +
                          {13'd0, load_rsp_q[2:0], 3'b000}
                        : block_src1_addr +
                          {13'd0, load_rsp_src1_index, 3'b000}};
                end
                error_q <= 1'b1;
              end else if (!error_q) begin
                if (load_rsp_q < src0_beats)
                  src0_word_q[load_rsp_q[1:0]] <= l1_rsp_rdata_i;
                else
                  src1_word_q[load_rsp_src1_index[1:0]] <=
                      l1_rsp_rdata_i;
              end
              if (error_q || l1_rsp_status_i != 0) begin
                if (load_rsp_after_fire == load_issue_after_fire)
                  state_q <= ST_DONE;
              end else if (load_rsp_after_fire == total_load_beats) begin
                  compute_issue_q <= 6'd0;
                  compute_rsp_q <= 6'd0;
                  state_q <= ST_COMPUTE;
              end
            end
          end

          ST_COMPUTE: begin
            if (q31_req_valid) compute_issue_q <= compute_issue_q + 6'd2;
            if (q31_rsp_valid_q) begin
              compute_rsp_q <= compute_rsp_q + 6'd2;
              for (int lane = 0; lane < 2; lane++) begin
                case (q31_rsp_tag_q[lane][4:3])
                  2'd0, 2'd1: begin end // 已由打包RAM接收
                  default: output_q[q31_rsp_tag_q[lane][2:0]] <=
                               q31_clamped[lane];
                endcase
              end
              if (compute_rsp_q + 6'd2 == total_compute_ops) begin
                write_issued_q <= 1'b0;
                state_q <= ST_WRITE;
              end
            end
          end

          ST_WRITE: begin
            if (request_fire) write_issued_q <= 1'b1;
            if (response_fire) begin
              if (l1_rsp_status_i != 0) begin
                status_q <= memory_status_to_task(l1_rsp_status_i);
                fault_addr_q <= {28'd0, block_dst_addr};
                state_q <= ST_DONE;
              end else begin
                progress_q <= progress_q + {60'd0, block_elements};
                if (block_base_q + block_elements_length == length_q) begin
                  status_q <= NPU_STATUS_SUCCESS;
                  state_q <= ST_DONE;
                end else begin
                  block_base_q <= block_base_q + block_elements_length;
                  load_issue_q <= 4'd0;
                  load_rsp_q <= 4'd0;
                  state_q <= ST_LOAD;
                end
              end
            end
          end

          ST_DONE: if (done_ready_i) state_q <= ST_IDLE;
          default: state_q <= ST_IDLE;
        endcase
      end
    end
  end

endmodule
