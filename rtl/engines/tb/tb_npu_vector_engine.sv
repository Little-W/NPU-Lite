module tb_npu_vector_engine #(
  parameter bit FAST_MUL_ENABLE = 1'b1
);
  import npu_engine_pkg::*;

  logic clk;
  logic reset_n;
  logic task_valid;
  logic task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic done_valid;
  logic done_ready;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;
  logic l1_req_valid;
  logic l1_req_ready;
  logic l1_mem_req_valid;
  logic l1_mem_req_ready;
  logic l1_req_write;
  logic [19:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid;
  logic l1_rsp_ready;
  logic l1_mem_rsp_valid;
  logic l1_mem_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;
  logic fast_pair_req_valid;
  logic fast_pair_req_ready;
  logic [19:0] fast_pair_src0_addr;
  logic [19:0] fast_pair_src1_addr;
  logic fast_pair_src0_rsp_valid;
  logic fast_pair_src0_rsp_ready;
  logic [63:0] fast_pair_src0_rsp_rdata;
  logic [2:0] fast_pair_src0_rsp_status;
  logic fast_pair_src1_rsp_valid;
  logic fast_pair_src1_rsp_ready;
  logic [63:0] fast_pair_src1_rsp_rdata;
  logic [2:0] fast_pair_src1_rsp_status;
  logic l1_pause_enable;
  logic [15:0] l1_pause_lfsr_q;
  logic pe_req_valid;
  logic pe_req_ready;
  logic [10:0] pe_req_local_tag;
  logic pe_req_elementwise;
  logic [1:0] pe_req_dtype_a;
  logic [1:0] pe_req_dtype_b;
  logic [3:0] pe_req_group_enable;
  logic [255:0] pe_req_operand_a;
  logic [255:0] pe_req_operand_b;
  logic pe_rsp_valid;
  logic [10:0] pe_rsp_local_tag;
  logic pe_rsp_elementwise;
  logic [1:0] pe_rsp_dtype_a;
  logic [1:0] pe_rsp_dtype_b;
  logic [3:0] pe_rsp_group_enable;
  logic pe_rsp_pair_valid;
  logic pe_rsp_error;
  logic [255:0] pe_rsp_dot_contributions;
  logic [4:0] pe_rsp_element_count;
  logic [511:0] pe_rsp_elements;
  logic pe_array_req_valid;
  logic pe_array_req_ready;
  logic pe_accept_enable;
  logic pe_hold_active;
  logic [10:0] pe_hold_local_tag;
  logic pe_hold_elementwise;
  logic [1:0] pe_hold_dtype_a;
  logic [1:0] pe_hold_dtype_b;
  logic [3:0] pe_hold_group_enable;
  logic [255:0] pe_hold_operand_a;
  logic [255:0] pe_hold_operand_b;
  integer address_check_count;
  integer address_check_before;
  integer l1_request_count;
  integer l1_request_before;
  integer pe_request_count;
  integer pe_response_count;
  integer pe_request_before;
  integer pe_backpressure_cycles;
  integer pe_backpressure_before;
  integer l1_pause_cycle_count;
  integer l1_pause_cycle_before;

  localparam logic [4:0] VECTOR_ST_ADDR_CHECK = 5'd27;
  localparam logic [4:0] VECTOR_ST_MUL_POST = 5'd14;
  localparam logic [4:0] VECTOR_ST_FAST_MUL_WAIT = 5'd20;

  npu_vector_engine #(
    .FAST_MUL_ENABLE(FAST_MUL_ENABLE)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .done_valid_o(done_valid),
    .done_ready_i(done_ready),
    .done_status_o(done_status),
    .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .l1_req_valid_o(l1_req_valid),
    .l1_req_ready_i(l1_req_ready),
    .l1_req_write_o(l1_req_write),
    .l1_req_addr_o(l1_req_addr),
    .l1_req_wdata_o(l1_req_wdata),
    .l1_req_wstrb_o(l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid),
    .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata),
    .l1_rsp_status_i(l1_rsp_status),
    .fast_pair_req_valid_o(fast_pair_req_valid),
    .fast_pair_req_ready_i(fast_pair_req_ready),
    .fast_pair_src0_addr_o(fast_pair_src0_addr),
    .fast_pair_src1_addr_o(fast_pair_src1_addr),
    .fast_pair_src0_rsp_valid_i(fast_pair_src0_rsp_valid),
    .fast_pair_src0_rsp_ready_o(fast_pair_src0_rsp_ready),
    .fast_pair_src0_rsp_rdata_i(fast_pair_src0_rsp_rdata),
    .fast_pair_src0_rsp_status_i(fast_pair_src0_rsp_status),
    .fast_pair_src1_rsp_valid_i(fast_pair_src1_rsp_valid),
    .fast_pair_src1_rsp_ready_o(fast_pair_src1_rsp_ready),
    .fast_pair_src1_rsp_rdata_i(fast_pair_src1_rsp_rdata),
    .fast_pair_src1_rsp_status_i(fast_pair_src1_rsp_status),
    .pe_req_valid_o(pe_req_valid),
    .pe_req_ready_i(pe_req_ready),
    .pe_req_local_tag_o(pe_req_local_tag),
    .pe_req_elementwise_o(pe_req_elementwise),
    .pe_req_dtype_a_o(pe_req_dtype_a),
    .pe_req_dtype_b_o(pe_req_dtype_b),
    .pe_req_group_enable_o(pe_req_group_enable),
    .pe_req_operand_a_o(pe_req_operand_a),
    .pe_req_operand_b_o(pe_req_operand_b),
    .pe_rsp_valid_i(pe_rsp_valid),
    .pe_rsp_local_tag_i(pe_rsp_local_tag),
    .pe_rsp_elementwise_i(pe_rsp_elementwise),
    .pe_rsp_dtype_a_i(pe_rsp_dtype_a),
    .pe_rsp_dtype_b_i(pe_rsp_dtype_b),
    .pe_rsp_group_enable_i(pe_rsp_group_enable),
    .pe_rsp_pair_valid_i(pe_rsp_pair_valid),
    .pe_rsp_error_i(pe_rsp_error),
    .pe_rsp_dot_contributions_i(pe_rsp_dot_contributions),
    .pe_rsp_element_count_i(pe_rsp_element_count),
    .pe_rsp_elements_i(pe_rsp_elements)
  );

  assign pe_array_req_valid = pe_req_valid && pe_accept_enable;
  assign pe_req_ready = pe_array_req_ready && pe_accept_enable;
  assign l1_mem_req_valid =
    l1_req_valid &&
    (!l1_pause_enable || l1_pause_lfsr_q[1:0] != 2'd0);
  assign l1_req_ready =
    l1_mem_req_ready &&
    (!l1_pause_enable || l1_pause_lfsr_q[1:0] != 2'd0);
  assign l1_rsp_valid =
    l1_mem_rsp_valid &&
    (!l1_pause_enable || l1_pause_lfsr_q[1:0] != 2'd0);
  assign l1_mem_rsp_ready =
    l1_rsp_ready &&
    (!l1_pause_enable || l1_pause_lfsr_q[1:0] != 2'd0);
  assign fast_pair_req_ready =
    !fast_pair_src0_rsp_valid && !fast_pair_src1_rsp_valid &&
    (!l1_pause_enable || l1_pause_lfsr_q[1:0] != 2'd0);
  assign fast_pair_src0_rsp_status = 3'd0;
  assign fast_pair_src1_rsp_status = 3'd0;

  tb_npu_vector_pe_model pe_array (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(pe_array_req_valid),
    .req_ready_o(pe_array_req_ready),
    .req_local_tag_i(pe_req_local_tag),
    .req_elementwise_i(pe_req_elementwise),
    .req_dtype_a_i(pe_req_dtype_a),
    .req_dtype_b_i(pe_req_dtype_b),
    .req_group_enable_i(pe_req_group_enable),
    .req_operand_a_i(pe_req_operand_a),
    .req_operand_b_i(pe_req_operand_b),
    .rsp_valid_o(pe_rsp_valid),
    .rsp_local_tag_o(pe_rsp_local_tag),
    .rsp_elementwise_o(pe_rsp_elementwise),
    .rsp_dtype_a_o(pe_rsp_dtype_a),
    .rsp_dtype_b_o(pe_rsp_dtype_b),
    .rsp_group_enable_o(pe_rsp_group_enable),
    .rsp_pair_valid_o(pe_rsp_pair_valid),
    .rsp_error_o(pe_rsp_error),
    .rsp_dot_contributions_o(pe_rsp_dot_contributions),
    .rsp_element_count_o(pe_rsp_element_count),
    .rsp_elements_o(pe_rsp_elements)
  );

  npu_single_beat_memory_model #(
    .ADDR_W(20),
    .MEM_BYTES(1048576)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(l1_mem_req_valid),
    .req_ready_o(l1_mem_req_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .req_burst_len_i(8'd0),
    .rsp_valid_o(l1_mem_rsp_valid),
    .rsp_ready_i(l1_mem_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status)
  );

  function automatic logic [63:0] read_l1_beat(
    input logic [19:0] address
  );
    for (integer byte_lane = 0; byte_lane < 8; byte_lane++)
      read_l1_beat[byte_lane*8 +: 8] =
        l1.mem[int'(address) + byte_lane];
  endfunction

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      fast_pair_src0_rsp_valid <= 1'b0;
      fast_pair_src1_rsp_valid <= 1'b0;
      fast_pair_src0_rsp_rdata <= 64'd0;
      fast_pair_src1_rsp_rdata <= 64'd0;
    end else begin
      if (fast_pair_src0_rsp_valid && fast_pair_src0_rsp_ready)
        fast_pair_src0_rsp_valid <= 1'b0;
      if (fast_pair_src1_rsp_valid && fast_pair_src1_rsp_ready)
        fast_pair_src1_rsp_valid <= 1'b0;
      if (fast_pair_req_valid && fast_pair_req_ready) begin
        fast_pair_src0_rsp_valid <= 1'b1;
        fast_pair_src1_rsp_valid <= 1'b1;
        fast_pair_src0_rsp_rdata <= read_l1_beat(fast_pair_src0_addr);
        fast_pair_src1_rsp_rdata <= read_l1_beat(fast_pair_src1_addr);
      end
    end
  end

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n)
      l1_pause_lfsr_q <= 16'h1ace;
    else
      l1_pause_lfsr_q <= {
        l1_pause_lfsr_q[14:0],
        l1_pause_lfsr_q[15] ^ l1_pause_lfsr_q[13] ^
        l1_pause_lfsr_q[12] ^ l1_pause_lfsr_q[10]
      };
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n)
      l1_request_count <= 0;
    else begin
      if (l1_req_valid && l1_req_ready)
        l1_request_count <= l1_request_count + 1;
      if (fast_pair_req_valid && fast_pair_req_ready)
        l1_request_count <= l1_request_count + 2;
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n)
      l1_pause_cycle_count <= 0;
    else if (l1_pause_enable &&
             l1_pause_lfsr_q[1:0] == 2'd0)
      l1_pause_cycle_count <= l1_pause_cycle_count + 1;
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      pe_request_count <= 0;
      pe_response_count <= 0;
      pe_backpressure_cycles <= 0;
      pe_hold_active <= 1'b0;
    end else begin
      if (pe_req_valid && !pe_req_ready) begin
        pe_backpressure_cycles <= pe_backpressure_cycles + 1;
        if (!pe_hold_active) begin
          pe_hold_active <= 1'b1;
          pe_hold_local_tag <= pe_req_local_tag;
          pe_hold_elementwise <= pe_req_elementwise;
          pe_hold_dtype_a <= pe_req_dtype_a;
          pe_hold_dtype_b <= pe_req_dtype_b;
          pe_hold_group_enable <= pe_req_group_enable;
          pe_hold_operand_a <= pe_req_operand_a;
          pe_hold_operand_b <= pe_req_operand_b;
        end else if (pe_req_local_tag != pe_hold_local_tag ||
                     pe_req_elementwise != pe_hold_elementwise ||
                     pe_req_dtype_a != pe_hold_dtype_a ||
                     pe_req_dtype_b != pe_hold_dtype_b ||
                     pe_req_group_enable != pe_hold_group_enable ||
                     pe_req_operand_a != pe_hold_operand_a ||
                     pe_req_operand_b != pe_hold_operand_b) begin
          $fatal(1, "Vector PE request changed while backpressured");
        end
      end else begin
        pe_hold_active <= 1'b0;
      end

      if (pe_req_valid && pe_req_ready)
        pe_request_count <= pe_request_count + 1;

      if (pe_rsp_valid) begin
        pe_response_count <= pe_response_count + 1;
        if (dut.u_controller.state_q != VECTOR_ST_MUL_POST &&
            dut.u_controller.state_q != VECTOR_ST_FAST_MUL_WAIT)
          $fatal(1, "Vector PE response arrived outside wait state");
      end
    end
  end

  task automatic put8(input integer offset, input logic [7:0] value);
    desc[offset * 8 +: 8] = value;
  endtask

  task automatic put16(input integer offset, input logic [15:0] value);
    desc[offset * 8 +: 16] = value;
  endtask

  task automatic put32(input integer offset, input logic [31:0] value);
    desc[offset * 8 +: 32] = value;
  endtask

  task automatic put64(input integer offset, input logic [63:0] value);
    desc[offset * 8 +: 64] = value;
  endtask

  function automatic logic signed [31:0] read_s32(input integer address);
    return $signed({
      l1.mem[address + 3],
      l1.mem[address + 2],
      l1.mem[address + 1],
      l1.mem[address]
    });
  endfunction

  task automatic put_s32(
    input integer address,
    input logic signed [31:0] value
  );
    begin
      l1.mem[address] = value[7:0];
      l1.mem[address + 1] = value[15:8];
      l1.mem[address + 2] = value[23:16];
      l1.mem[address + 3] = value[31:24];
    end
  endtask

  task automatic put_s16(
    input integer address,
    input logic signed [15:0] value
  );
    begin
      l1.mem[address] = value[7:0];
      l1.mem[address + 1] = value[15:8];
    end
  endtask

  task automatic put_s4(
    input logic [19:0] base_address,
    input logic [20:0] element_index,
    input logic signed [3:0] value
  );
    logic [19:0] byte_address;
    logic [3:0] nibble_value;
    begin
      byte_address = base_address + element_index[20:1];
      nibble_value = value;
      if (element_index[0])
        l1.mem[byte_address] =
          (l1.mem[byte_address] & 8'h0f) | {nibble_value, 4'd0};
      else
        l1.mem[byte_address] =
          (l1.mem[byte_address] & 8'hf0) | {4'd0, nibble_value};
    end
  endtask

  task automatic setup_int8_vector_task(
    input logic [7:0] task_opcode,
    input logic [63:0] dst_address,
    input logic [31:0] task_numeric_cfg,
    input logic [31:0] task_flags,
    input logic [63:0] src2_address,
    input logic [63:0] mask_address,
    input logic signed [31:0] task_scalar0,
    input logic signed [31:0] task_scalar1,
    input logic [7:0] task_compare_mode,
    input logic [7:0] task_mask_mode
  );
    begin
      opcode = task_opcode;
      desc = '0;
      put8('h00, 8'h01);
      put8('h01, 8'h03);
      put16('h02, 16'd192);
      put64('h08, 64'h100);
      put64('h10, 64'h120);
      put64('h18, src2_address);
      put64('h20, dst_address);
      put64('h28, mask_address);
      put32('h38, task_numeric_cfg);
      put32('h40, 32'd1);
      put32('h44, 32'd4);
      put32('h48, 32'd4);
      put32('h4c, task_flags);
      put32('h50, task_numeric_cfg[1:0] == NPU_DTYPE_INT16 ?
                    32'd2 : 32'd1);
      put32('h54, task_numeric_cfg[1:0] == NPU_DTYPE_INT16 ?
                    32'd8 : 32'd4);
      put32('h58, task_numeric_cfg[3:2] == NPU_DTYPE_INT16 ?
                    32'd2 : 32'd1);
      put32('h5c, task_numeric_cfg[3:2] == NPU_DTYPE_INT16 ?
                    32'd8 : 32'd4);
      put32('h60, 32'd4);
      put32('h64, 32'd16);
      put32('h68, task_numeric_cfg[7:6] == NPU_DTYPE_INT32 ?
                    32'd4 :
                    (task_numeric_cfg[7:6] == NPU_DTYPE_INT16 ?
                     32'd2 : 32'd1));
      put32('h6c, task_numeric_cfg[7:6] == NPU_DTYPE_INT32 ?
                    32'd16 :
                    (task_numeric_cfg[7:6] == NPU_DTYPE_INT16 ?
                     32'd8 : 32'd4));
      put32('h70, task_scalar0);
      put32('h74, task_scalar1);
      put8('h78, 8'd0);
      put8('h79, task_compare_mode);
      put8('h7a, 8'd0);
      put8('h7b, task_mask_mode);
      if (task_mask_mode == 8'd1) begin
        put32('h90, 32'd1);
        put32('h94, 32'd4);
      end
    end
  endtask

  function automatic logic [31:0] dtype_elem_stride(
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT4:  return 32'd1;
      NPU_DTYPE_INT8:  return 32'd1;
      NPU_DTYPE_INT16: return 32'd2;
      NPU_DTYPE_INT32: return 32'd4;
      default:         return 32'd0;
    endcase
  endfunction

  function automatic logic [31:0] packed_bytes(
    input logic [31:0] element_count,
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT4:  return (element_count + 1) >> 1;
      NPU_DTYPE_INT8:  return element_count;
      NPU_DTYPE_INT16: return element_count << 1;
      NPU_DTYPE_INT32: return element_count << 2;
      default:         return 32'd0;
    endcase
  endfunction

  task automatic setup_pe_mul_task(
    input logic [7:0] task_opcode,
    input logic [63:0] src0_address,
    input logic [63:0] src1_address,
    input logic [63:0] src2_address,
    input logic [63:0] dst_address,
    input logic [1:0] task_src0_dtype,
    input logic [1:0] task_src1_dtype,
    input logic [31:0] task_length,
    input logic [31:0] task_flags,
    input logic signed [31:0] task_scalar0,
    input logic signed [31:0] task_scalar1
  );
    logic [31:0] task_numeric_cfg;
    begin
      task_numeric_cfg = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        task_src1_dtype,
        task_src0_dtype
      };
      opcode = task_opcode;
      desc = '0;
      put8('h00, 8'h01);
      put8('h01, 8'h03);
      put16('h02, 16'd192);
      put64('h08, src0_address);
      put64('h10, src1_address);
      put64('h18, src2_address);
      put64('h20, dst_address);
      put32('h38, task_numeric_cfg);
      put32('h40, 32'd1);
      put32('h44, task_length);
      put32('h48, task_length);
      put32('h4c, task_flags);
      put32('h50, dtype_elem_stride(task_src0_dtype));
      put32('h54, packed_bytes(task_length, task_src0_dtype));
      put32('h58, dtype_elem_stride(task_src1_dtype));
      put32('h5c, packed_bytes(task_length, task_src1_dtype));
      put32('h60, 32'd4);
      put32('h64, task_length << 2);
      put32('h68, 32'd4);
      put32('h6c, task_length << 2);
      put32('h70, task_scalar0);
      put32('h74, task_scalar1);
      put8('h78, 8'd0);
      put8('h79, 8'd0);
      put8('h7a, 8'd0);
      put8('h7b, 8'd0);
    end
  endtask

  task automatic submit_and_expect_result(
    input logic [7:0] expected_status,
    input logic [47:0] expected_fault_addr
  );
    integer timeout;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!task_ready)
        $fatal(1, "vector task_ready timeout");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 10000) begin
        @(posedge clk);
        if (dut.u_controller.state_q == VECTOR_ST_ADDR_CHECK)
          address_check_count = address_check_count + 1;
        if (dut.u_controller.state_q == VECTOR_ST_ADDR_CHECK) begin
          if (l1_req_valid)
            $fatal(1, "address preparation issued an L1 request");
        end
        timeout = timeout + 1;
      end
      if (!done_valid)
        $fatal(1, "vector done timeout");
      if (done_status !== expected_status)
        $fatal(
          1,
          "vector opcode %02x cfg %08x flags %08x status %02x expected %02x fault %012x",
          opcode,
          desc['h38 * 8 +: 32],
          desc['h4c * 8 +: 32],
          done_status,
          expected_status,
          expected_fault_addr
        );
      if (done_fault_addr !== expected_fault_addr)
        $fatal(
          1,
          "vector fault address %012x expected %012x dst=%09x high=%0b",
          done_fault_addr,
          expected_fault_addr,
          dut.u_controller.element_dst_addr_q,
          |desc[319:276]
        );
    end
  endtask

  task automatic submit_and_expect(input logic [7:0] expected_status);
    submit_and_expect_result(expected_status, 48'd0);
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    opcode = NPU_VECTOR_ADD;
    command_id = 12'h101;
    desc = '0;
    address_check_count = 0;
    l1_request_count = 0;
    pe_request_count = 0;
    pe_response_count = 0;
    pe_backpressure_cycles = 0;
    l1_pause_cycle_count = 0;
    pe_accept_enable = 1'b1;
    pe_hold_active = 1'b0;
    l1_pause_enable = 1'b0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    l1.mem['h100] = 8'h01;
    l1.mem['h101] = 8'h02;
    l1.mem['h102] = 8'hfd;
    l1.mem['h103] = 8'h04;
    l1.mem['h120] = 8'h05;
    l1.mem['h121] = 8'hfe;
    l1.mem['h122] = 8'h07;
    l1.mem['h123] = 8'h08;

    put8('h00, 8'h01);
    put8('h01, 8'h03);
    put16('h02, 16'd192);
    put64('h08, 64'h100);
    put64('h10, 64'h120);
    put64('h20, 64'h140);
    put32('h38, 32'h0000_0045);
    put32('h40, 32'd1);
    put32('h44, 32'd4);
    put32('h48, 32'd4);
    put32('h50, 32'd1);
    put32('h54, 32'd4);
    put32('h58, 32'd1);
    put32('h5c, 32'd4);
    put32('h68, 32'd1);
    put32('h6c, 32'd4);
    put8('h7a, 8'd0);

    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "vector progress %0d expected 4", done_progress);
    if ($signed(l1.mem['h140]) != 6 ||
        $signed(l1.mem['h141]) != 0 ||
        $signed(l1.mem['h142]) != 4 ||
        $signed(l1.mem['h143]) != 12)
      $fatal(1, "vector ADD data mismatch: %0d %0d %0d %0d",
             $signed(l1.mem['h140]), $signed(l1.mem['h141]),
             $signed(l1.mem['h142]), $signed(l1.mem['h143]));

    // A signed 33-bit intermediate is the exact range required by 32-bit
    // add/sub.  Exercise both extremes before narrowing that datapath.
    put_s32('h1800, 32'sh7fff_ffff);
    put_s32('h1804, 32'sh8000_0000);
    put_s32('h1808, 32'sh7fff_ffff);
    put_s32('h180c, 32'sh8000_0000);
    put_s32('h1820, 32'sd1);
    put_s32('h1824, -32'sd1);
    put_s32('h1828, 32'sh7fff_ffff);
    put_s32('h182c, 32'sh8000_0000);
    desc = '0;
    opcode = NPU_VECTOR_ADD;
    put8('h00, 8'h01);
    put8('h01, 8'h03);
    put16('h02, 16'd192);
    put64('h08, 64'h1800);
    put64('h10, 64'h1820);
    put64('h20, 64'h1840);
    put32('h38, 32'h0000_008a);
    put32('h40, 32'd1);
    put32('h44, 32'd4);
    put32('h48, 32'd4);
    put32('h50, 32'd4);
    put32('h54, 32'd16);
    put32('h58, 32'd4);
    put32('h5c, 32'd16);
    put32('h68, 32'd4);
    put32('h6c, 32'd16);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (read_s32('h1840) != 32'sh7fff_ffff ||
        read_s32('h1844) != 32'sh8000_0000 ||
        read_s32('h1848) != 32'sh7fff_ffff ||
        read_s32('h184c) != 32'sh8000_0000)
      $fatal(1, "vector INT32 saturating ADD extremes mismatch");

    put8('h7a, 8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (read_s32('h1840) != 32'sh8000_0000 ||
        read_s32('h1844) != 32'sh7fff_ffff ||
        read_s32('h1848) != -32'sd2 ||
        read_s32('h184c) != 32'sd0)
      $fatal(1, "vector INT32 wrapping ADD extremes mismatch");

    desc['h38 * 8 + 8 +: 2] = 2'd1;
    submit_and_expect(NPU_STATUS_BAD_DESC);

    desc = '0;
    opcode = NPU_VECTOR_ADD;
    put8('h00, 8'h01);
    put8('h01, 8'h03);
    put16('h02, 16'd192);
    put64('h08, 64'h200);
    put64('h10, 64'h220);
    put64('h20, 64'h240);
    put32('h38, 32'h0000_0000);
    put32('h40, 32'd1);
    put32('h44, 32'd5);
    put32('h48, 32'd5);
    put32('h50, 32'd1);
    put32('h54, 32'd3);
    put32('h58, 32'd1);
    put32('h5c, 32'd3);
    put32('h68, 32'd1);
    put32('h6c, 32'd3);
    put8('h7a, 8'd0);
    l1.mem['h200] = 8'h87;
    l1.mem['h201] = 8'h87;
    l1.mem['h202] = 8'h05;
    l1.mem['h220] = 8'h87;
    l1.mem['h221] = 8'hf1;
    l1.mem['h222] = 8'h05;
    l1.mem['h240] = 8'ha5;
    l1.mem['h241] = 8'ha5;
    l1.mem['h242] = 8'ha5;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (l1.mem['h240] != 8'h87 ||
        l1.mem['h241] != 8'h87 ||
        l1.mem['h242] != 8'h07)
      $fatal(1, "packed INT4 ADD mismatch: %02x %02x %02x",
             l1.mem['h240], l1.mem['h241], l1.mem['h242]);

    put8('h7a, 8'd2);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (l1.mem['h240] != 8'h0e ||
        l1.mem['h241] != 8'h78 ||
        l1.mem['h242] != 8'h0a)
      $fatal(1, "packed INT4 wrap mismatch: %02x %02x %02x",
             l1.mem['h240], l1.mem['h241], l1.mem['h242]);

    // Packed INT4 resets to the low nibble at every row.  The final row may
    // use valid_length < length, and an odd tail always clears its pad nibble.
    put32('h40, 32'd2);
    put32('h44, 32'd3);
    put32('h48, 32'd1);
    put32('h54, 32'd2);
    put32('h5c, 32'd2);
    put32('h6c, 32'd2);
    put8('h7a, 8'd0);
    l1.mem['h200] = 8'h78;
    l1.mem['h201] = 8'h0f;
    l1.mem['h202] = 8'ha3;
    l1.mem['h220] = 8'h11;
    l1.mem['h221] = 8'h0e;
    l1.mem['h222] = 8'hbb;
    l1.mem['h240] = 8'ha5;
    l1.mem['h241] = 8'ha5;
    l1.mem['h242] = 8'ha5;
    l1.mem['h243] = 8'ha5;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4 ||
        l1.mem['h240] != 8'h79 ||
        l1.mem['h241] != 8'h0d ||
        l1.mem['h242] != 8'h0e ||
        l1.mem['h243] != 8'ha5)
      $fatal(1,
        "packed INT4 multirow/tail mismatch progress=%0d data=%02x %02x %02x %02x",
        done_progress, l1.mem['h240], l1.mem['h241],
        l1.mem['h242], l1.mem['h243]);

    // A masked keep writes the two nibbles atomically after the high element.
    // This checks that a kept low nibble can share a byte with a computed high.
    put64('h08, 64'h1400);
    put64('h10, 64'h1420);
    put64('h20, 64'h1440);
    put64('h28, 64'h1460);
    put32('h40, 32'd1);
    put32('h44, 32'd4);
    put32('h48, 32'd4);
    put32('h4c, 32'd3);
    put32('h54, 32'd2);
    put32('h5c, 32'd2);
    put32('h6c, 32'd2);
    put8('h7b, 8'd1);
    put32('h90, 32'd1);
    put32('h94, 32'd4);
    l1.mem['h1400] = 8'h43;
    l1.mem['h1401] = 8'hde;
    l1.mem['h1420] = 8'h11;
    l1.mem['h1421] = 8'h11;
    l1.mem['h1440] = 8'h12;
    l1.mem['h1441] = 8'hc7;
    l1.mem['h1460] = 8'd0;
    l1.mem['h1461] = 8'd1;
    l1.mem['h1462] = 8'd0;
    l1.mem['h1463] = 8'd1;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4 ||
        l1.mem['h1440] != 8'h52 ||
        l1.mem['h1441] != 8'he7)
      $fatal(1, "packed INT4 masked keep mismatch");

    put32('h38, 32'h0000_0045);
    put8('h7a, 8'd0);
    put8('h7c, 8'd1);
    submit_and_expect(NPU_STATUS_BAD_DESC);

    setup_int8_vector_task(
      NPU_VECTOR_SUB, 64'h280, 32'h0000_0045, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h280]) != -4 ||
        $signed(l1.mem['h281]) != 4 ||
        $signed(l1.mem['h282]) != -10 ||
        $signed(l1.mem['h283]) != -4)
      $fatal(1, "vector SUB mismatch");

    setup_int8_vector_task(
      NPU_VECTOR_MAX, 64'h290, 32'h0000_0045, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h290]) != 5 ||
        $signed(l1.mem['h291]) != 2 ||
        $signed(l1.mem['h292]) != 7 ||
        $signed(l1.mem['h293]) != 8)
      $fatal(1, "vector MAX mismatch");

    setup_int8_vector_task(
      NPU_VECTOR_MIN, 64'h2a0, 32'h0000_0045, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h2a0]) != 1 ||
        $signed(l1.mem['h2a1]) != -2 ||
        $signed(l1.mem['h2a2]) != -3 ||
        $signed(l1.mem['h2a3]) != 4)
      $fatal(1, "vector MIN mismatch");

    setup_int8_vector_task(
      NPU_VECTOR_CMP, 64'h2b0, 32'h0000_0045, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd2, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (l1.mem['h2b0] != 1 || l1.mem['h2b1] != 0 ||
        l1.mem['h2b2] != 1 || l1.mem['h2b3] != 1)
      $fatal(1, "vector CMP mismatch");

    l1.mem['h1e0] = 8'd0;
    l1.mem['h1e1] = 8'd1;
    l1.mem['h1e2] = 8'd0;
    l1.mem['h1e3] = 8'd1;
    setup_int8_vector_task(
      NPU_VECTOR_SELECT, 64'h2c0, 32'h0000_0045, 32'd1,
      64'd0, 64'h1e0, 32'sd0, 32'sd0, 8'd0, 8'd1
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h2c0]) != 1 ||
        $signed(l1.mem['h2c1]) != -2 ||
        $signed(l1.mem['h2c2]) != -3 ||
        $signed(l1.mem['h2c3]) != 8)
      $fatal(1, "vector SELECT mismatch");

    setup_int8_vector_task(
      NPU_VECTOR_CLAMP, 64'h2d0, 32'h0000_0045, 32'd0,
      64'd0, 64'd0, -32'sd1, 32'sd2, 8'd0, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h2d0]) != 1 ||
        $signed(l1.mem['h2d1]) != 2 ||
        $signed(l1.mem['h2d2]) != -1 ||
        $signed(l1.mem['h2d3]) != 2)
      $fatal(1, "vector CLAMP mismatch: %0d %0d %0d %0d",
             $signed(l1.mem['h2d0]), $signed(l1.mem['h2d1]),
             $signed(l1.mem['h2d2]), $signed(l1.mem['h2d3]));

    setup_int8_vector_task(
      NPU_VECTOR_RELU, 64'h2e0, 32'h0000_0045, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h2e0]) != 1 ||
        $signed(l1.mem['h2e1]) != 2 ||
        $signed(l1.mem['h2e2]) != 0 ||
        $signed(l1.mem['h2e3]) != 4)
      $fatal(1, "vector RELU mismatch");
    if (pe_request_count != 0)
      $fatal(1, "lightweight Vector operations issued a PE request");

    setup_int8_vector_task(
      NPU_VECTOR_MUL, 64'h300, 32'h0000_0085, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (read_s32('h300) != 5 || read_s32('h304) != -4 ||
        read_s32('h308) != -21 || read_s32('h30c) != 32)
      $fatal(1, "vector MUL mismatch");

    put_s32('h340, 32'sd10);
    put_s32('h344, 32'sd20);
    put_s32('h348, 32'sd30);
    put_s32('h34c, 32'sd40);
    setup_int8_vector_task(
      NPU_VECTOR_FMA, 64'h380, 32'h0000_00a5, 32'd0,
      64'h340, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (read_s32('h380) != 15 || read_s32('h384) != 16 ||
        read_s32('h388) != 9 || read_s32('h38c) != 72)
      $fatal(1, "vector FMA mismatch");

    setup_int8_vector_task(
      NPU_VECTOR_MUL, 64'h400, 32'h0000_0085, 32'd4,
      64'd0, 64'd0, 32'sd70000, 32'sd0, 8'd0, 8'd0
    );
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (pe_request_count - pe_request_before != 12)
      $fatal(1, "scalar broadcast MUL PE request count mismatch");
    if (read_s32('h400) != 70000 ||
        read_s32('h404) != 140000 ||
        read_s32('h408) != -210000 ||
        read_s32('h40c) != 280000)
      $fatal(1, "vector scalar MUL mismatch");

    l1.mem['h100] = 8'h2c;
    l1.mem['h101] = 8'h01;
    l1.mem['h102] = 8'h38;
    l1.mem['h103] = 8'hff;
    l1.mem['h104] = 8'hf8;
    l1.mem['h105] = 8'h7f;
    l1.mem['h106] = 8'h08;
    l1.mem['h107] = 8'h80;
    l1.mem['h120] = 8'h9c;
    l1.mem['h121] = 8'hff;
    l1.mem['h122] = 8'h32;
    l1.mem['h123] = 8'h00;
    l1.mem['h124] = 8'h0a;
    l1.mem['h125] = 8'h00;
    l1.mem['h126] = 8'hf6;
    l1.mem['h127] = 8'hff;
    setup_int8_vector_task(
      NPU_VECTOR_ADD, 64'h3c0, 32'h0000_00ff, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed({l1.mem['h3c1], l1.mem['h3c0]}) != 16'sd200 ||
        $signed({l1.mem['h3c3], l1.mem['h3c2]}) != -16'sd150 ||
        $signed({l1.mem['h3c5], l1.mem['h3c4]}) != 16'sd32767 ||
        $signed({l1.mem['h3c7], l1.mem['h3c6]}) != -16'sd32768)
      $fatal(1, "vector INT16 ADD mismatch: %0d %0d %0d %0d",
             $signed({l1.mem['h3c1], l1.mem['h3c0]}),
             $signed({l1.mem['h3c3], l1.mem['h3c2]}),
             $signed({l1.mem['h3c5], l1.mem['h3c4]}),
             $signed({l1.mem['h3c7], l1.mem['h3c6]}));

    l1.mem['h500] = 8'd1;
    l1.mem['h501] = 8'd2;
    l1.mem['h502] = 8'd3;
    l1.mem['h504] = 8'd4;
    l1.mem['h505] = 8'd5;
    l1.mem['h520] = 8'd2;
    l1.mem['h521] = 8'd3;
    l1.mem['h522] = 8'd4;
    l1.mem['h524] = 8'd6;
    l1.mem['h525] = 8'd7;
    put_s32('h540, 32'sd10);
    put_s32('h544, 32'sd20);
    put_s32('h548, 32'sd30);
    put_s32('h550, 32'sd40);
    put_s32('h554, 32'sd50);
    l1.mem['h5c0] = 8'd1;
    l1.mem['h5c1] = 8'd1;
    l1.mem['h5c2] = 8'd1;
    l1.mem['h5c3] = 8'd0;
    l1.mem['h5c4] = 8'd1;
    l1.mem['h5c5] = 8'd1;
    l1.mem['h5c6] = 8'd0;

    desc = '0;
    opcode = NPU_VECTOR_FMA;
    put8('h00, 8'h01);
    put8('h01, 8'h03);
    put16('h02, 16'd192);
    put64('h08, 64'h500);
    put64('h10, 64'h520);
    put64('h18, 64'h540);
    put64('h20, 64'h580);
    put64('h28, 64'h5c0);
    put32('h38, 32'h0000_00a5);
    put32('h40, 32'd2);
    put32('h44, 32'd3);
    put32('h48, 32'd2);
    put32('h4c, 32'd1);
    put32('h50, 32'd1);
    put32('h54, 32'd4);
    put32('h58, 32'd1);
    put32('h5c, 32'd4);
    put32('h60, 32'd4);
    put32('h64, 32'd16);
    put32('h68, 32'd4);
    put32('h6c, 32'd16);
    put8('h7a, 8'd0);
    put8('h7b, 8'd1);
    put32('h90, 32'd1);
    put32('h94, 32'd4);
    l1_pause_enable = 1'b1;
    l1_pause_cycle_before = l1_pause_cycle_count;
    address_check_before = address_check_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 5)
      $fatal(1, "vector address-check progress %0d expected 5",
             done_progress);
    if (address_check_count - address_check_before != 5)
      $fatal(1, "address check count %0d expected 5",
             address_check_count - address_check_before);
    if (read_s32('h580) != 12 || read_s32('h584) != 26 ||
        read_s32('h588) != 42 || read_s32('h590) != 64 ||
        read_s32('h594) != 85)
      $fatal(1, "vector registered-address FMA mismatch");

    l1.mem['h1100] = 8'd10;
    l1.mem['h1105] = 8'd20;
    l1.mem['h1120] = 8'd1;
    l1.mem['h1123] = 8'd2;
    l1.mem['h1126] = 8'd3;
    l1.mem['h1160] = 8'ha5;
    l1.mem['h1162] = 8'ha5;
    l1.mem['h1164] = 8'ha5;
    l1.mem['h1169] = 8'ha5;
    l1.mem['h116b] = 8'ha5;
    l1.mem['h116d] = 8'ha5;
    desc = '0;
    opcode = NPU_VECTOR_ADD;
    put8('h00, 8'h01);
    put8('h01, 8'h03);
    put16('h02, 16'd192);
    put64('h08, 64'h1100);
    put64('h10, 64'h1120);
    put64('h20, 64'h1160);
    put32('h38, 32'h0000_0055);
    put32('h40, 32'd2);
    put32('h44, 32'd3);
    put32('h48, 32'd2);
    put32('h50, 32'd13);
    put32('h54, 32'd5);
    put32('h58, 32'd3);
    put32('h5c, 32'd11);
    put32('h68, 32'd2);
    put32('h6c, 32'd9);
    put8('h78, 8'h0e);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h1160]) != 11 ||
        $signed(l1.mem['h1162]) != 12 ||
        $signed(l1.mem['h1164]) != 13 ||
        $signed(l1.mem['h1169]) != 21 ||
        $signed(l1.mem['h116b]) != 22 ||
        l1.mem['h116d] != 8'ha5)
      $fatal(1, "vector cursor broadcast/stride mismatch");

    l1.mem['h1190] = 8'd1;
    l1.mem['h1192] = 8'd2;
    l1.mem['h1194] = 8'd3;
    l1.mem['h119a] = 8'd4;
    l1.mem['h119c] = 8'd5;
    put64('h10, 64'h1190);
    put64('h20, 64'h11c0);
    put32('h58, 32'd2);
    put32('h5c, 32'd10);
    put32('h68, 32'd1);
    put32('h6c, 32'd5);
    put8('h78, 8'h01);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed(l1.mem['h11c0]) != 11 ||
        $signed(l1.mem['h11c1]) != 12 ||
        $signed(l1.mem['h11c2]) != 13 ||
        $signed(l1.mem['h11c5]) != 14 ||
        $signed(l1.mem['h11c6]) != 15)
      $fatal(1, "vector cursor scalar broadcast mismatch");
    if (l1_pause_cycle_count == l1_pause_cycle_before)
      $fatal(1, "vector cursor test did not inject an L1 pause");
    l1_pause_enable = 1'b0;

    put_s16('h800, -16'sd32768);
    put_s16('h802, -16'sd123);
    put_s16('h804, 16'sd234);
    put_s16('h806, 16'sd32767);
    put_s16('h820, -16'sd1);
    put_s16('h822, 16'sd200);
    put_s16('h824, -16'sd300);
    put_s16('h826, 16'sd2);
    setup_pe_mul_task(
      NPU_VECTOR_MUL,
      64'h800, 64'h820, 64'd0, 64'h840,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16,
      32'd4, 32'd0, 32'sd0, 32'sd0
    );
    pe_request_before = pe_request_count;
    pe_backpressure_before = pe_backpressure_cycles;
    pe_accept_enable = 1'b0;
    fork
      begin
        wait (pe_req_valid);
        repeat (4) @(posedge clk);
        pe_accept_enable = 1'b1;
      end
      begin
        submit_and_expect(NPU_STATUS_SUCCESS);
      end
    join
    if (pe_request_count - pe_request_before !=
        (FAST_MUL_ENABLE ? 1 : 4))
      $fatal(1, "INT16 MUL request count mismatch");
    if (pe_backpressure_cycles - pe_backpressure_before < 3)
      $fatal(1, "Vector PE request backpressure was not exercised");
    if (read_s32('h840) != 32'sd32768 ||
        read_s32('h844) != -32'sd24600 ||
        read_s32('h848) != -32'sd70200 ||
        read_s32('h84c) != 32'sd65534)
      $fatal(1, "INT16 MUL mismatch");

    for (integer lane = 0; lane < 16; lane++) begin
      put_s4('h1300, lane[20:0], 4'(lane - 8));
      put_s4('h1320, lane[20:0], 4'((lane % 5) - 2));
    end
    setup_pe_mul_task(
      NPU_VECTOR_MUL,
      64'h1300, 64'h1320, 64'd0, 64'h1340,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4,
      32'd16, 32'd0, 32'sd0, 32'sd0
    );
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (pe_request_count - pe_request_before !=
        (FAST_MUL_ENABLE ? 1 : 16))
      $fatal(1, "packed INT4 MUL request count mismatch");
    for (integer lane = 0; lane < 16; lane++) begin
      if (read_s32('h1340 + lane * 4) !=
          (lane - 8) * ((lane % 5) - 2))
        $fatal(1, "packed INT4 MUL lane %0d mismatch", lane);
    end

    // Seventeen elements force one full 64-bit packed beat plus one odd tail.
    // The high padding nibble in each source tail must not become an output.
    for (integer byte_index = 0; byte_index < 16; byte_index++) begin
      l1.mem['h1500 + byte_index] = 8'd0;
      l1.mem['h1520 + byte_index] = 8'd0;
    end
    for (integer lane = 0; lane < 17; lane++) begin
      put_s4('h1500, lane[20:0], 4'((lane % 8) - 4));
      put_s4('h1520, lane[20:0], 4'((lane % 3) - 1));
    end
    l1.mem['h1508][7:4] = 4'h7;
    l1.mem['h1528][7:4] = 4'h8;
    setup_pe_mul_task(
      NPU_VECTOR_MUL,
      64'h1500, 64'h1520, 64'd0, 64'h1540,
      NPU_DTYPE_INT4, NPU_DTYPE_INT4,
      32'd17, 32'd0, 32'sd0, 32'sd0
    );
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 17 ||
        pe_request_count - pe_request_before !=
        (FAST_MUL_ENABLE ? 2 : 17))
      $fatal(1, "packed INT4 partial-beat accounting mismatch");
    for (integer lane = 0; lane < 17; lane++) begin
      if (read_s32('h1540 + lane * 4) !=
          ((lane % 8) - 4) * ((lane % 3) - 1))
        $fatal(1, "packed INT4 partial-beat lane %0d mismatch", lane);
    end

    for (integer lane = 0; lane < 8; lane++) begin
      l1.mem['h880 + lane] = 8'(lane + 1);
      l1.mem['h8a0 + lane] =
        8'((lane[0] ? lane + 1 : -(lane + 1)));
    end
    setup_pe_mul_task(
      NPU_VECTOR_MUL,
      64'h880, 64'h8a0, 64'd0, 64'h8c0,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8,
      32'd8, 32'd0, 32'sd0, 32'sd0
    );
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (pe_request_count - pe_request_before !=
        (FAST_MUL_ENABLE ? 1 : 8))
      $fatal(1, "INT8 MUL request count mismatch");
    for (integer lane = 0; lane < 8; lane++) begin
      if (read_s32('h8c0 + lane * 4) !=
          (lane + 1) * (lane[0] ? lane + 1 : -(lane + 1)))
        $fatal(1, "INT8 MUL lane %0d mismatch", lane);
    end

    for (integer lane = 0; lane < 7; lane++) begin
      l1.mem['h1200 + lane] = 8'(lane + 2);
      l1.mem['h1220 + lane] = 8'(lane + 3);
    end
    for (integer byte_index = 0; byte_index < 32; byte_index++)
      l1.mem['h1240 + byte_index] = 8'ha5;
    setup_pe_mul_task(
      NPU_VECTOR_MUL,
      64'h1200, 64'h1220, 64'd0, 64'h1240,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8,
      32'd7, 32'd0, 32'sd0, 32'sd0
    );
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (pe_request_count - pe_request_before !=
        (FAST_MUL_ENABLE ? 1 : 7))
      $fatal(1, "odd INT8 MUL request count mismatch");
    for (integer lane = 0; lane < 7; lane++) begin
      if (read_s32('h1240 + lane * 4) !=
          (lane + 2) * (lane + 3))
        $fatal(1, "odd INT8 MUL lane %0d mismatch", lane);
    end
    if (l1.mem['h125c] != 8'ha5 ||
        l1.mem['h125d] != 8'ha5 ||
        l1.mem['h125e] != 8'ha5 ||
        l1.mem['h125f] != 8'ha5)
      $fatal(1, "odd INT8 MUL changed disabled write bytes");

    l1.mem['h990] = 8'h80;
    l1.mem['h991] = 8'hf9;
    l1.mem['h992] = 8'h00;
    l1.mem['h993] = 8'h03;
    l1.mem['h994] = 8'h0c;
    l1.mem['h995] = 8'h7f;
    l1.mem['h996] = 8'hd3;
    l1.mem['h997] = 8'h05;
    l1.mem['h9a0] = 8'h78;
    l1.mem['h9a1] = 8'h1f;
    l1.mem['h9a2] = 8'hd2;
    l1.mem['h9a3] = 8'hb4;
    l1.mem['ha00] = 8'h78;
    l1.mem['ha01] = 8'h1f;
    l1.mem['ha02] = 8'hd2;
    l1.mem['ha03] = 8'hb4;
    l1.mem['ha20] = 8'h80;
    l1.mem['ha21] = 8'hf9;
    l1.mem['ha22] = 8'h00;
    l1.mem['ha23] = 8'h03;
    l1.mem['ha24] = 8'h0c;
    l1.mem['ha25] = 8'h7f;
    l1.mem['ha26] = 8'hd3;
    l1.mem['ha27] = 8'h05;
    put_s16('hb00, 16'sd300);
    put_s16('hb02, -16'sd400);
    put_s16('hb04, 16'sd32767);
    put_s16('hb06, -16'sd32768);
    put_s16('hb20, 16'sd2);
    put_s16('hb22, -16'sd3);
    put_s16('hb24, 16'sd1);
    put_s16('hb26, -16'sd1);
    put_s32('hb40, 32'sd5);
    put_s32('hb44, 32'sd6);
    put_s32('hb48, 32'sd7);
    put_s32('hb4c, 32'sd8);
    setup_pe_mul_task(
      NPU_VECTOR_FMA,
      64'hb00, 64'hb20, 64'hb40, 64'hb80,
      NPU_DTYPE_INT16, NPU_DTYPE_INT16,
      32'd4, 32'd0, 32'sd0, 32'sd0
    );
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (pe_request_count - pe_request_before != 4)
      $fatal(1, "INT16 FMA request count mismatch");
    if (read_s32('hb80) != 32'sd605 ||
        read_s32('hb84) != 32'sd1206 ||
        read_s32('hb88) != 32'sd32774 ||
        read_s32('hb8c) != 32'sd32776)
      $fatal(1, "INT16 shared-PE FMA mismatch");

    setup_pe_mul_task(
      NPU_VECTOR_MUL,
      64'hb00, 64'ha20, 64'd0, 64'hd00,
      NPU_DTYPE_INT16, NPU_DTYPE_INT8,
      32'd1, 32'd0, 32'sd0, 32'sd0
    );
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_DTYPE_UNSUPPORTED);
    if (pe_request_count != pe_request_before)
      $fatal(1, "unsupported PE dtype pair issued a request");

    l1.mem['he00] = 8'd2;
    l1.mem['he01] = 8'hfd;
    l1.mem['he02] = 8'd4;
    l1.mem['he03] = 8'hfb;
    l1.mem['he20] = 8'd6;
    l1.mem['he21] = 8'd7;
    l1.mem['he22] = 8'hf8;
    l1.mem['he23] = 8'hf7;
    put_s32('he40, 32'sd10);
    put_s32('he44, 32'sd20);
    put_s32('he48, 32'sd30);
    put_s32('he4c, 32'sd40);
    l1.mem['he60] = 8'd1;
    l1.mem['he61] = 8'd0;
    l1.mem['he62] = 8'd1;
    l1.mem['he63] = 8'd0;
    setup_int8_vector_task(
      NPU_VECTOR_FMA, 64'he80, 32'h0000_00a5, 32'd1,
      64'he40, 64'he60, 32'sd0, 32'sd0, 8'd0, 8'd1
    );
    put64('h08, 64'he00);
    put64('h10, 64'he20);
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (pe_request_count - pe_request_before != 2)
      $fatal(1, "masked FMA issued an unexpected PE request count");
    if (read_s32('he80) != 32'sd22 ||
        read_s32('he84) != 32'sd0 ||
        read_s32('he88) != -32'sd2 ||
        read_s32('he8c) != 32'sd0)
      $fatal(1, "masked shared-PE FMA mismatch");

    setup_pe_mul_task(
      NPU_VECTOR_MUL,
      64'he00, 64'he20, 64'd0, 64'hf00,
      NPU_DTYPE_INT8, NPU_DTYPE_INT8,
      32'd4, 32'd4, -32'sd70000, 32'sd0
    );
    pe_request_before = pe_request_count;
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (pe_request_count - pe_request_before != 12)
      $fatal(1, "negative scalar broadcast request count mismatch");
    if (read_s32('hf00) != -32'sd140000 ||
        read_s32('hf04) != 32'sd210000 ||
        read_s32('hf08) != -32'sd280000 ||
        read_s32('hf0c) != 32'sd350000)
      $fatal(1, "negative scalar shared-PE MUL mismatch");

    setup_int8_vector_task(
      NPU_VECTOR_RELU, 64'h680, 32'h0000_0045, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    put32('h44, 32'd2);
    put32('h48, 32'd2);
    put32('h50, 32'h0010_0000);
    l1_request_before = l1_request_count;
    submit_and_expect_result(NPU_STATUS_ADDR_FAULT, 48'h0010_0100);
    if (l1_request_count - l1_request_before != 2)
      $fatal(1, "out-of-range element issued an L1 request");

    setup_int8_vector_task(
      NPU_VECTOR_RELU, 64'h700, 32'h0000_00aa, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    put64('h08, 64'h105);
    put32('h44, 32'd1);
    put32('h48, 32'd1);
    put32('h50, 32'd4);
    put32('h54, 32'd4);
    put32('h68, 32'd4);
    put32('h6c, 32'd4);
    l1_request_before = l1_request_count;
    submit_and_expect_result(NPU_STATUS_ADDR_FAULT, 48'h105);
    if (l1_request_count != l1_request_before)
      $fatal(1, "cross-beat element issued an L1 request");

    setup_int8_vector_task(
      NPU_VECTOR_MUL, 64'h000f_fff8, 32'h0000_0085, 32'd0,
      64'd0, 64'd0, 32'sd0, 32'sd0, 8'd0, 8'd0
    );
    l1_request_before = l1_request_count;
    submit_and_expect_result(NPU_STATUS_ADDR_FAULT, 48'h0010_0000);
    if (l1_request_count - l1_request_before !=
        (FAST_MUL_ENABLE ? 3 : 8))
      $fatal(1, "out-of-range MUL issued an unexpected L1 request");
    if (pe_response_count != pe_request_count)
      $fatal(
        1, "Vector PE request/response count differs: %0d/%0d",
        pe_request_count, pe_response_count
      );

    $display(
      "tb_npu_vector_engine PASS pe_requests=%0d",
      pe_request_count
    );
    $finish;
  end

  initial begin
    #2ms;
    $fatal(1, "tb_npu_vector_engine global timeout");
  end
endmodule
