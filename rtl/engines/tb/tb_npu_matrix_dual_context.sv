module tb_npu_matrix_dual_context;
  import npu_engine_pkg::*;

  localparam integer MEM_BYTES = 131072;
  localparam integer TASK0_A = 'h0100;
  localparam integer TASK0_B = 'h1000;
  localparam integer TASK0_C = 'h3000;
  localparam integer TASK1_A = 'h4000;
  localparam integer TASK1_B = 'h8000;
  localparam integer TASK1_C = 'hc000;
  localparam integer LOCAL_A = 'h19000;
  localparam integer LOCAL_B = 'h1a000;
  localparam integer LOCAL_C = 'h1b000;
  localparam integer DTYPE_A = 'h1c000;
  localparam integer DTYPE_B = 'h1c100;
  localparam integer DTYPE_C = 'h1c200;

  logic clk;
  logic reset_n;

  logic task_valid;
  logic task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;

  logic done_valid;
  logic done_ready;
  logic [11:0] done_command_id;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;

  logic pe_req_valid;
  logic pe_req_ready;
  logic pe_array_req_valid;
  logic pe_array_req_ready;
  logic pe_gate_open;
  logic local_overlap_pe_hold;
  logic [10:0] pe_req_tag;
  logic pe_req_elementwise;
  logic [1:0] pe_req_dtype_a;
  logic [1:0] pe_req_dtype_b;
  logic [3:0] pe_req_group_enable;
  logic [255:0] pe_req_operand_a;
  logic [255:0] pe_req_operand_b;
  logic pe_rsp_valid;
  logic [10:0] pe_rsp_tag;
  logic pe_rsp_elementwise;
  logic [1:0] pe_rsp_dtype_a;
  logic [1:0] pe_rsp_dtype_b;
  logic [3:0] pe_rsp_group_enable;
  logic pe_rsp_pair_valid;
  logic pe_rsp_error;
  logic [255:0] pe_rsp_dot_contributions;
  logic [4:0] pe_rsp_element_count;
  logic [511:0] pe_rsp_elements;

  logic l1_req_valid;
  logic l1_req_ready;
  logic l1_req_write;
  logic [19:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid;
  logic l1_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;

  logic task_accept_valid;
  logic task_accept_context;
  logic [1:0] context_active;
  logic [11:0] context0_command_id;
  logic [11:0] context1_command_id;
  logic [1:0] context_pe_req_valid;
  logic [1:0] context_pe_accept;
  logic [1:0] context_l1_read_valid;
  logic [1:0] context_l1_write_valid;
  logic [1:0] context_l1_accept;
  logic [3:0] pe_outstanding;
  logic [3:0] l1_outstanding;
  logic protocol_error;
  logic pending_write_hazard;

  integer accept_count;
  integer done_count;
  logic accepted_context [0:15];
  logic [11:0] accepted_id [0:15];
  logic [11:0] completed_id [0:15];
  logic [7:0] completed_status [0:15];
  logic [63:0] completed_progress [0:15];
  integer context_pe_accept_count [0:1];
  integer context_l1_accept_count [0:1];
  integer local_overlap_progress_count;
  integer gemm_overlap_progress_count;
  logic saw_two_resident;
  logic saw_task0_write_task1_work;
  logic saw_local_psum_matrix_overlap;
  logic saw_local_psum_progress_during_overlap;
  logic saw_gemm_progress_during_overlap;
  logic saw_l1_conflict;
  logic saw_pe_conflict;
  logic saw_scalar_int4;
  logic saw_scalar_int8;
  logic saw_scalar_int16;

  always #5 clk = ~clk;

  npu_matrix_dual_context #(
    .PE_OWNER_DEPTH(8),
    .L1_OWNER_DEPTH(8),
    .BASE_MUL_ROWS(8),
    .BASE_MUL_COLS(8)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .protocol_error_clear_i(1'b0),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .done_valid_o(done_valid),
    .done_ready_i(done_ready),
    .done_command_id_o(done_command_id),
    .done_status_o(done_status),
    .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .pe_req_valid_o(pe_req_valid),
    .pe_req_ready_i(pe_req_ready),
    .pe_req_tag_o(pe_req_tag),
    .pe_req_elementwise_o(pe_req_elementwise),
    .pe_req_dtype_a_o(pe_req_dtype_a),
    .pe_req_dtype_b_o(pe_req_dtype_b),
    .pe_req_group_enable_o(pe_req_group_enable),
    .pe_req_operand_a_o(pe_req_operand_a),
    .pe_req_operand_b_o(pe_req_operand_b),
    .pe_rsp_valid_i(pe_rsp_valid),
    .pe_rsp_tag_i(pe_rsp_tag),
    .pe_rsp_elementwise_i(pe_rsp_elementwise),
    .pe_rsp_dtype_a_i(pe_rsp_dtype_a),
    .pe_rsp_dtype_b_i(pe_rsp_dtype_b),
    .pe_rsp_group_enable_i(pe_rsp_group_enable),
    .pe_rsp_pair_valid_i(pe_rsp_pair_valid),
    .pe_rsp_error_i(pe_rsp_error),
    .pe_rsp_dot_contributions_i(pe_rsp_dot_contributions),
    .pe_rsp_element_count_i(pe_rsp_element_count),
    .pe_rsp_elements_i(pe_rsp_elements),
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
    .pending_write_query_valid_i(1'b0),
    .pending_write_query_addr_i(20'd0),
    .pending_write_hazard_o(pending_write_hazard),
    .task_accept_valid_o(task_accept_valid),
    .task_accept_context_o(task_accept_context),
    .context_active_o(context_active),
    .context0_command_id_o(context0_command_id),
    .context1_command_id_o(context1_command_id),
    .context_pe_req_valid_o(context_pe_req_valid),
    .context_pe_accept_o(context_pe_accept),
    .context_l1_read_valid_o(context_l1_read_valid),
    .context_l1_write_valid_o(context_l1_write_valid),
    .context_l1_accept_o(context_l1_accept),
    .pe_outstanding_o(pe_outstanding),
    .l1_outstanding_o(l1_outstanding),
    .protocol_error_o(protocol_error)
  );

  wire unused_pending_write_hazard = pending_write_hazard;

  npu_shared_mac_pe_array #(
    .CLIENT_TAG_W(11),
    .BASE_MUL_ROWS(8),
    .BASE_MUL_COLS(8)
  ) u_pe (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(pe_array_req_valid),
    .req_ready_o(pe_array_req_ready),
    .req_client_tag_i(pe_req_tag),
    .req_elementwise_i(pe_req_elementwise),
    .req_dtype_a_i(pe_req_dtype_a),
    .req_dtype_b_i(pe_req_dtype_b),
    .req_group_enable_i(pe_req_group_enable),
    .req_operand_a_i(pe_req_operand_a),
    .req_operand_b_i(pe_req_operand_b),
    .rsp_valid_o(pe_rsp_valid),
    .rsp_client_tag_o(pe_rsp_tag),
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

  assign pe_array_req_valid =
    pe_req_valid && pe_gate_open && !local_overlap_pe_hold;
  assign pe_req_ready =
    pe_array_req_ready && pe_gate_open && !local_overlap_pe_hold;

  npu_pipelined_memory_model #(
    .ADDR_W(20),
    .MEM_BYTES(MEM_BYTES),
    .QUEUE_DEPTH(16),
    .RESPONSE_LATENCY(3)
  ) u_l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .stall_mode_i(1'b1),
    .req_valid_i(l1_req_valid),
    .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status)
  );

  function automatic logic [2047:0] build_gemm_desc(
    input integer a_base,
    input integer b_base,
    input integer c_base,
    input integer m_size,
    input integer n_size,
    input integer k_size
  );
    logic [2047:0] value;
    begin
      value = '0;
      value['h00 * 8 +: 8] = 8'h01;
      value['h01 * 8 +: 8] = 8'h02;
      value['h02 * 8 +: 16] = 16'd256;
      value['h08 * 8 +: 64] = 64'(a_base);
      value['h10 * 8 +: 64] = 64'(b_base);
      value['h20 * 8 +: 64] = 64'(c_base);
      value['h38 * 8 +: 32] = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT8,
        NPU_DTYPE_INT8
      };
      value['h40 * 8 +: 32] = 32'(m_size);
      value['h44 * 8 +: 32] = 32'(n_size);
      value['h48 * 8 +: 32] = 32'(k_size);
      value['h4c * 8 +: 32] = 32'd1;
      value['h50 * 8 +: 32] =
        32'(m_size % 8 == 0 ? 8 : m_size % 8);
      value['h54 * 8 +: 32] =
        32'(n_size % 8 == 0 ? 8 : n_size % 8);
      value['h58 * 8 +: 32] =
        32'(k_size % 16 == 0 ? 16 : k_size % 16);
      value['h5c * 8 +: 32] = 32'h0000_0080;
      value['h60 * 8 +: 32] = 32'(k_size);
      value['h64 * 8 +: 32] = 32'(n_size);
      value['h68 * 8 +: 32] = 32'(n_size * 4);
      value['h80 * 8 +: 64] = 64'(m_size * n_size * 4);
      value['h90 * 8 +: 8] = 8'd0;
      value['h91 * 8 +: 8] = 8'd2;
      value['h92 * 8 +: 8] = 8'd4;
      build_gemm_desc = value;
    end
  endfunction

  function automatic logic [2047:0] build_scalar_gemm_desc(
    input logic [1:0] operand_dtype,
    input logic [7:0] a_pack,
    input logic [7:0] b_pack,
    input integer operand_bytes
  );
    logic [2047:0] value;
    begin
      value = '0;
      value['h00 * 8 +: 8] = 8'h01;
      value['h01 * 8 +: 8] = 8'h02;
      value['h02 * 8 +: 16] = 16'd256;
      value['h08 * 8 +: 64] = 64'(DTYPE_A);
      value['h10 * 8 +: 64] = 64'(DTYPE_B);
      value['h20 * 8 +: 64] = 64'(DTYPE_C);
      value['h38 * 8 +: 32] = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        operand_dtype,
        operand_dtype
      };
      value['h40 * 8 +: 32] = 32'd1;
      value['h44 * 8 +: 32] = 32'd1;
      value['h48 * 8 +: 32] = 32'd1;
      value['h4c * 8 +: 32] = 32'd1;
      value['h50 * 8 +: 32] = 32'd1;
      value['h54 * 8 +: 32] = 32'd1;
      value['h58 * 8 +: 32] = 32'd1;
      value['h5c * 8 +: 32] = 32'h0000_0080;
      value['h60 * 8 +: 32] = 32'(operand_bytes);
      value['h64 * 8 +: 32] = 32'(operand_bytes);
      value['h68 * 8 +: 32] = 32'd4;
      value['h80 * 8 +: 64] = 64'd4;
      value['h90 * 8 +: 8] = a_pack;
      value['h91 * 8 +: 8] = b_pack;
      value['h92 * 8 +: 8] = 8'd4;
      build_scalar_gemm_desc = value;
    end
  endfunction

  function automatic logic [2047:0] build_zero_local_desc(
    input integer c_base
  );
    logic [2047:0] value;
    begin
      value = '0;
      value['h00 * 8 +: 8] = 8'h01;
      value['h01 * 8 +: 8] = 8'h02;
      value['h02 * 8 +: 16] = 16'd256;
      value['h20 * 8 +: 64] = 64'(c_base);
      value['h38 * 8 +: 32] = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT8,
        NPU_DTYPE_INT8
      };
      value['h40 * 8 +: 32] = 32'd1;
      value['h44 * 8 +: 32] = 32'd1;
      value['h48 * 8 +: 32] = 32'd0;
      value['h4c * 8 +: 32] = 32'd1;
      value['h68 * 8 +: 32] = 32'd4;
      value['h80 * 8 +: 64] = 64'd4;
      value['h92 * 8 +: 8] = 8'd4;
      build_zero_local_desc = value;
    end
  endfunction

  function automatic logic [2047:0] build_accum_desc(
    input integer a_base,
    input integer b_base,
    input integer c_base
  );
    logic [2047:0] value;
    begin
      value = '0;
      value['h00 * 8 +: 8] = 8'h01;
      value['h01 * 8 +: 8] = 8'h02;
      value['h02 * 8 +: 16] = 16'd256;
      value['h08 * 8 +: 64] = 64'(a_base);
      value['h10 * 8 +: 64] = 64'(b_base);
      value['h18 * 8 +: 64] = 64'(c_base);
      value['h20 * 8 +: 64] = 64'(c_base);
      value['h38 * 8 +: 32] = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT8,
        NPU_DTYPE_INT8
      };
      value['h40 * 8 +: 32] = 32'd1;
      value['h44 * 8 +: 32] = 32'd1;
      value['h48 * 8 +: 32] = 32'd1;
      value['h4c * 8 +: 32] = 32'd1;
      value['h50 * 8 +: 32] = 32'd1;
      value['h54 * 8 +: 32] = 32'd1;
      value['h58 * 8 +: 32] = 32'd1;
      value['h5c * 8 +: 32] = 32'h0000_0040;
      value['h60 * 8 +: 32] = 32'd1;
      value['h64 * 8 +: 32] = 32'd1;
      value['h68 * 8 +: 32] = 32'd4;
      value['h80 * 8 +: 64] = 64'd4;
      value['h88 * 8 +: 64] = 64'd4;
      value['h90 * 8 +: 8] = 8'd0;
      value['h91 * 8 +: 8] = 8'd2;
      value['h92 * 8 +: 8] = 8'd4;
      build_accum_desc = value;
    end
  endfunction

  function automatic integer tiled_b_offset(
    input integer k_index,
    input integer column,
    input integer n_size
  );
    integer n_tiles;
    begin
      n_tiles = (n_size + 7) / 8;
      return
        (((k_index / 16) * n_tiles + (column / 8)) * 128) +
        ((k_index % 16) * 8) +
        (column % 8);
    end
  endfunction

  function automatic logic signed [31:0] read_i32(
    input integer address
  );
    return $signed({
      u_l1.mem[address + 3],
      u_l1.mem[address + 2],
      u_l1.mem[address + 1],
      u_l1.mem[address]
    });
  endfunction

  task automatic write_i32(
    input integer address,
    input logic signed [31:0] value
  );
    begin
      u_l1.mem[address] = value[7:0];
      u_l1.mem[address + 1] = value[15:8];
      u_l1.mem[address + 2] = value[23:16];
      u_l1.mem[address + 3] = value[31:24];
    end
  endtask

  task automatic submit_task(
    input logic [7:0] task_opcode,
    input logic [11:0] task_id,
    input logic [2047:0] task_desc
  );
    integer timeout;
    integer accepts_before;
    logic handshake_seen;
    begin
      accepts_before = accept_count;
      @(negedge clk);
      opcode = task_opcode;
      command_id = task_id;
      desc = task_desc;
      task_valid = 1'b1;
      timeout = 0;
      handshake_seen = 1'b0;
      while (!handshake_seen && timeout < 2000) begin
        @(posedge clk);
        handshake_seen = task_ready;
        @(negedge clk);
        timeout++;
      end
      task_valid = 1'b0;
      if (!handshake_seen || accept_count != accepts_before + 1)
        $fatal(1, "task accept timeout id=%h", task_id);
    end
  endtask

  task automatic wait_for_done_count(
    input integer expected_count
  );
    integer timeout;
    begin
      timeout = 0;
      while (done_count < expected_count && timeout < 1000000) begin
        @(posedge clk);
        timeout++;
      end
      @(negedge clk);
      if (done_count != expected_count) begin
        $display(
          "dual timeout active=%b ids=%h/%h outer_state=%0d scalar_state=%0d PE=%b/%b L1=%b/%b outstanding=%0d/%0d",
          context_active,
          context0_command_id,
          context1_command_id,
          dut.u_outer_context.state_q,
          dut.u_scalar_context.state_q,
          context_pe_req_valid,
          context_pe_accept,
          {context_l1_write_valid[0], context_l1_read_valid[0]},
          {context_l1_write_valid[1], context_l1_read_valid[1]},
          pe_outstanding,
          l1_outstanding
        );
        $fatal(
          1,
          "completion timeout got=%0d expected=%0d",
          done_count,
          expected_count
        );
      end
    end
  endtask

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      pe_gate_open <= 1'b0;
      accept_count <= 0;
      done_count <= 0;
      context_pe_accept_count[0] <= 0;
      context_pe_accept_count[1] <= 0;
      context_l1_accept_count[0] <= 0;
      context_l1_accept_count[1] <= 0;
      local_overlap_progress_count <= 0;
      gemm_overlap_progress_count <= 0;
      saw_two_resident <= 1'b0;
      saw_task0_write_task1_work <= 1'b0;
      saw_local_psum_matrix_overlap <= 1'b0;
      saw_local_psum_progress_during_overlap <= 1'b0;
      saw_gemm_progress_during_overlap <= 1'b0;
      saw_l1_conflict <= 1'b0;
      saw_pe_conflict <= 1'b0;
      saw_scalar_int4 <= 1'b0;
      saw_scalar_int8 <= 1'b0;
      saw_scalar_int16 <= 1'b0;
    end else begin
      if (&context_pe_req_valid)
        pe_gate_open <= 1'b1;

      if (task_accept_valid) begin
        if (accept_count >= 16)
          $fatal(1, "too many accepted tasks");
        accepted_context[accept_count] <= task_accept_context;
        accepted_id[accept_count] <= command_id;
        accept_count <= accept_count + 1;
      end

      if (done_valid && done_ready) begin
        if (done_count >= 16)
          $fatal(1, "too many task completions");
        completed_id[done_count] <= done_command_id;
        completed_status[done_count] <= done_status;
        completed_progress[done_count] <= done_progress;
        done_count <= done_count + 1;
      end

      if (context_active == 2'b11)
        saw_two_resident <= 1'b1;
      if (
        context_l1_write_valid[0] &&
        (
          context_l1_read_valid[1] ||
          context_pe_req_valid[1]
        )
      )
        saw_task0_write_task1_work <= 1'b1;
      if (
        context_active == 2'b11 &&
        context0_command_id == 12'h202 &&
        context1_command_id == 12'h204
      ) begin
        saw_local_psum_matrix_overlap <= 1'b1;
        if (context_pe_accept[0] || context_l1_accept[0]) begin
          saw_local_psum_progress_during_overlap <= 1'b1;
          local_overlap_progress_count <=
            local_overlap_progress_count + 1;
        end
        if (context_pe_accept[1] || context_l1_accept[1]) begin
          saw_gemm_progress_during_overlap <= 1'b1;
          gemm_overlap_progress_count <=
            gemm_overlap_progress_count + 1;
        end
      end
      if (&context_l1_read_valid)
        saw_l1_conflict <= 1'b1;
      if (&context_pe_req_valid)
        saw_pe_conflict <= 1'b1;

      if (context_pe_accept[1]) begin
        case (context1_command_id)
          12'h210:
            if (
              dut.context_pe_req_dtype_a[1] ==
                NPU_DTYPE_INT4 &&
              dut.context_pe_req_dtype_b[1] ==
                NPU_DTYPE_INT4
            )
              saw_scalar_int4 <= 1'b1;
          12'h211:
            if (
              dut.context_pe_req_dtype_a[1] ==
                NPU_DTYPE_INT8 &&
              dut.context_pe_req_dtype_b[1] ==
                NPU_DTYPE_INT8
            )
              saw_scalar_int8 <= 1'b1;
          12'h212:
            if (
              dut.context_pe_req_dtype_a[1] ==
                NPU_DTYPE_INT16 &&
              dut.context_pe_req_dtype_b[1] ==
                NPU_DTYPE_INT16
            )
              saw_scalar_int16 <= 1'b1;
          default: begin end
        endcase
      end

      for (integer ctx = 0; ctx < 2; ctx++) begin
        if (context_pe_accept[ctx])
          context_pe_accept_count[ctx] <=
            context_pe_accept_count[ctx] + 1;
        if (context_l1_accept[ctx])
          context_l1_accept_count[ctx] <=
            context_l1_accept_count[ctx] + 1;
      end
    end
  end

  initial begin : run_test
    integer address;
    logic completed_201;
    logic completed_202;
    logic completed_203;
    logic completed_204;
    logic completed_205;
    logic second_handshake_seen;
    logic [2047:0] invalid_zero_desc;
    integer accepts_before_second;
    integer accepts_before_accum_block;
    integer second_accept_timeout;
    integer invalid_zero_timeout;

    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    opcode = NPU_MATRIX_GEMM;
    command_id = 12'd0;
    desc = '0;
    done_ready = 1'b1;
    local_overlap_pe_hold = 1'b0;

    repeat (5) @(posedge clk);
    reset_n = 1'b1;
    @(negedge clk);

    for (address = 0; address < MEM_BYTES; address++)
      u_l1.mem[address] = 8'd0;

    for (integer row = 0; row < 4; row++)
      for (integer k_index = 0; k_index < 16; k_index++)
        u_l1.mem[TASK0_A + row * 16 + k_index] = 8'd1;
    for (integer k_index = 0; k_index < 16; k_index++)
      for (integer column = 0; column < 16; column++)
        u_l1.mem[
          TASK0_B + tiled_b_offset(k_index, column, 16)
        ] = 8'd5;

    for (integer row = 0; row < 4; row++)
      for (integer k_index = 0; k_index < 64; k_index++)
        u_l1.mem[TASK1_A + row * 64 + k_index] = 8'd2;
    for (integer k_index = 0; k_index < 64; k_index++)
      for (integer column = 0; column < 16; column++)
        u_l1.mem[
          TASK1_B + tiled_b_offset(k_index, column, 16)
        ] = 8'd3;

    submit_task(
      NPU_MATRIX_GEMM,
      12'h101,
      build_gemm_desc(
        TASK0_A, TASK0_B, TASK0_C, 4, 16, 16
      )
    );
    submit_task(
      NPU_MATRIX_GEMM,
      12'h102,
      build_gemm_desc(
        TASK1_A, TASK1_B, TASK1_C, 4, 16, 64
      )
    );

    if (
      accepted_id[0] != 12'h101 ||
      accepted_context[0] != 1'b0 ||
      accepted_id[1] != 12'h102 ||
      accepted_context[1] != 1'b1
    )
      $fatal(
        1,
        "normal task routing mismatch ids=%h/%h contexts=%0d/%0d",
        accepted_id[0],
        accepted_id[1],
        accepted_context[0],
        accepted_context[1]
      );

    wait_for_done_count(2);
    if (
      completed_id[0] != 12'h101 ||
      completed_id[1] != 12'h102
    )
      $fatal(
        1,
        "completion id mismatch got=%h/%h",
        completed_id[0],
        completed_id[1]
      );
    if (
      completed_status[0] != NPU_STATUS_SUCCESS ||
      completed_status[1] != NPU_STATUS_SUCCESS ||
      completed_progress[0] != 64'd64 ||
      completed_progress[1] != 64'd64
    )
      $fatal(
        1,
        "completion payload mismatch status=%h/%h progress=%0d/%0d",
        completed_status[0],
        completed_status[1],
        completed_progress[0],
        completed_progress[1]
      );
    for (integer row = 0; row < 4; row++)
      for (integer column = 0; column < 16; column++)
        if (read_i32(TASK0_C + (row * 16 + column) * 4) != 80)
          $fatal(
            1,
            "task0 result mismatch row=%0d col=%0d got=%0d",
            row,
            column,
            read_i32(TASK0_C + (row * 16 + column) * 4)
          );
    for (integer row = 0; row < 4; row++)
      for (integer column = 0; column < 16; column++)
        if (read_i32(TASK1_C + (row * 16 + column) * 4) != 384)
          $fatal(
            1,
            "task1 result mismatch row=%0d col=%0d got=%0d",
            row,
            column,
            read_i32(TASK1_C + (row * 16 + column) * 4)
          );
    if (!saw_two_resident)
      $fatal(1, "two Matrix tasks were never resident together");
    if (!saw_task0_write_task1_work)
      $fatal(
        1,
        "task0 C write never overlapped task1 operand or PE work"
      );
    if (!saw_l1_conflict || !saw_pe_conflict)
      $fatal(
        1,
        "fair routers saw no conflict L1=%0b PE=%0b",
        saw_l1_conflict,
        saw_pe_conflict
      );
    if (
      context_pe_accept_count[0] == 0 ||
      context_pe_accept_count[1] == 0 ||
      context_l1_accept_count[0] == 0 ||
      context_l1_accept_count[1] == 0
    )
      $fatal(
        1,
        "both contexts did not make progress PE=%0d/%0d L1=%0d/%0d",
        context_pe_accept_count[0],
        context_pe_accept_count[1],
        context_l1_accept_count[0],
        context_l1_accept_count[1]
      );

    u_l1.mem[LOCAL_A] = 8'd2;
    u_l1.mem[LOCAL_B] = 8'd3;
    write_i32(LOCAL_C, 32'sd99);

    submit_task(
      NPU_MATRIX_GEMM_ZERO_LOCAL,
      12'h201,
      build_zero_local_desc(LOCAL_C)
    );
    wait_for_done_count(3);

    u_l1.mem[DTYPE_A] = 8'h02;
    u_l1.mem[DTYPE_B] = 8'h03;
    write_i32(DTYPE_C, 32'sd0);
    submit_task(
      NPU_MATRIX_GEMM,
      12'h210,
      build_scalar_gemm_desc(
        NPU_DTYPE_INT4, 8'd1, 8'd3, 1
      )
    );
    wait_for_done_count(4);
    if (read_i32(DTYPE_C) != 6)
      $fatal(
        1,
        "scalar INT4 GEMM result mismatch got=%0d expected=6",
        read_i32(DTYPE_C)
      );

    u_l1.mem[DTYPE_A] = 8'h04;
    u_l1.mem[DTYPE_B] = 8'h05;
    write_i32(DTYPE_C, 32'sd0);
    submit_task(
      NPU_MATRIX_GEMM,
      12'h211,
      build_scalar_gemm_desc(
        NPU_DTYPE_INT8, 8'd0, 8'd2, 1
      )
    );
    wait_for_done_count(5);
    if (read_i32(DTYPE_C) != 20)
      $fatal(
        1,
        "scalar INT8 GEMM result mismatch got=%0d expected=20",
        read_i32(DTYPE_C)
      );

    u_l1.mem[DTYPE_A] = 8'h06;
    u_l1.mem[DTYPE_A + 1] = 8'h00;
    u_l1.mem[DTYPE_B] = 8'h07;
    u_l1.mem[DTYPE_B + 1] = 8'h00;
    write_i32(DTYPE_C, 32'sd0);
    submit_task(
      NPU_MATRIX_GEMM,
      12'h212,
      build_scalar_gemm_desc(
        NPU_DTYPE_INT16, 8'd5, 8'd6, 2
      )
    );
    wait_for_done_count(6);
    if (read_i32(DTYPE_C) != 42)
      $fatal(
        1,
        "scalar INT16 GEMM result mismatch got=%0d expected=42",
        read_i32(DTYPE_C)
      );
    if (
      !saw_scalar_int4 ||
      !saw_scalar_int8 ||
      !saw_scalar_int16
    )
      $fatal(
        1,
        "scalar dtype coverage missing INT4/INT8/INT16=%0b/%0b/%0b",
        saw_scalar_int4,
        saw_scalar_int8,
        saw_scalar_int16
      );

    local_overlap_pe_hold = 1'b1;
    submit_task(
      NPU_MATRIX_GEMM_ACCUM_HOLD,
      12'h202,
      build_accum_desc(LOCAL_A, LOCAL_B, LOCAL_C)
    );
    submit_task(
      NPU_MATRIX_GEMM,
      12'h204,
      build_gemm_desc(
        TASK1_A, TASK1_B, TASK1_C, 4, 16, 64
      )
    );

    /*
     * Keep both active tasks at the shared PE, then present another outer
     * GEMM.  The retained local partial sum reserves context0, so this task
     * must wait for context1 instead of being accepted by context0.
     */
    @(negedge clk);
    opcode = NPU_MATRIX_GEMM;
    command_id = 12'h205;
    desc = build_gemm_desc(
      TASK0_A, TASK0_B, TASK0_C, 4, 16, 16
    );
    task_valid = 1'b1;
    accepts_before_second = accept_count;
    repeat (8) begin
      @(posedge clk);
      if (task_ready)
        $fatal(
          1,
          "second GEMM accepted while context1 was occupied"
        );
      @(negedge clk);
      if (accept_count != accepts_before_second)
        $fatal(1, "blocked GEMM changed the accept count");
      if (!dut.context_local_psum_valid[0])
        $fatal(1, "local partial sum was lost while GEMM waited");
      if (
        context_active != 2'b11 ||
        context0_command_id != 12'h202 ||
        context1_command_id != 12'h204
      )
        $fatal(
          1,
          "unexpected residents while second GEMM waited"
        );
    end

    local_overlap_pe_hold = 1'b0;
    second_handshake_seen = 1'b0;
    second_accept_timeout = 0;
    while (
      !second_handshake_seen &&
      second_accept_timeout < 1000000
    ) begin
      @(posedge clk);
      second_handshake_seen = task_ready;
      @(negedge clk);
      second_accept_timeout++;
    end
    task_valid = 1'b0;
    if (
      !second_handshake_seen ||
      accept_count != accepts_before_second + 1
    )
      $fatal(1, "second GEMM did not enter context1");

    wait_for_done_count(9);
    if (!saw_local_psum_matrix_overlap)
      $fatal(
        1,
        "local partial-sum task did not overlap an independent GEMM"
      );
    if (
      !saw_local_psum_progress_during_overlap ||
      !saw_gemm_progress_during_overlap ||
      local_overlap_progress_count == 0 ||
      gemm_overlap_progress_count == 0
    )
      $fatal(
        1,
        "overlap made no progress local=%0d GEMM=%0d flags=%0b/%0b",
        local_overlap_progress_count,
        gemm_overlap_progress_count,
        saw_local_psum_progress_during_overlap,
        saw_gemm_progress_during_overlap
      );
    submit_task(
      NPU_MATRIX_GEMM_ACCUM,
      12'h203,
      build_accum_desc(LOCAL_A, LOCAL_B, LOCAL_C)
    );
    wait_for_done_count(10);

    if (
      accepted_context[2] != 1'b0 ||
      accepted_context[3] != 1'b1 ||
      accepted_context[4] != 1'b1 ||
      accepted_context[5] != 1'b1 ||
      accepted_context[6] != 1'b0 ||
      accepted_context[7] != 1'b1 ||
      accepted_context[8] != 1'b1 ||
      accepted_context[9] != 1'b0
    )
      $fatal(
        1,
        "local/GEMM routing mismatch contexts=%0d/%0d/%0d/%0d/%0d/%0d/%0d/%0d",
        accepted_context[2],
        accepted_context[3],
        accepted_context[4],
        accepted_context[5],
        accepted_context[6],
        accepted_context[7],
        accepted_context[8],
        accepted_context[9]
      );

    completed_201 =
      completed_id[2] == 12'h201 &&
      completed_status[2] == NPU_STATUS_SUCCESS;
    completed_202 = 1'b0;
    completed_203 = 1'b0;
    completed_204 = 1'b0;
    completed_205 = 1'b0;
    for (integer index = 6; index < 10; index++) begin
      if (
        completed_status[index] != NPU_STATUS_SUCCESS
      )
        $fatal(
          1,
          "local/GEMM completion failed index=%0d status=%h",
          index,
          completed_status[index]
        );
      case (completed_id[index])
        12'h201: completed_201 = 1'b1;
        12'h202: completed_202 = 1'b1;
        12'h203: completed_203 = 1'b1;
        12'h204: completed_204 = 1'b1;
        12'h205: completed_205 = 1'b1;
        default:
          $fatal(
            1,
            "unexpected local/GEMM completion id=%h",
            completed_id[index]
          );
      endcase
    end
    if (
      !completed_201 ||
      !completed_202 ||
      !completed_203 ||
      !completed_204 ||
      !completed_205
    )
      $fatal(
        1,
        "missing local/GEMM completion flags=%0b/%0b/%0b/%0b/%0b",
        completed_201,
        completed_202,
        completed_203,
        completed_204,
        completed_205
      );
    if (read_i32(LOCAL_C) != 12)
      $fatal(
        1,
        "local psum final result mismatch got=%0d expected=12",
        read_i32(LOCAL_C)
      );

    /*
     * Keep an invalid ZERO_LOCAL resident at its completion interface.  Its
     * local storage flag remains clear.  An outer-format ACCUM must still
     * wait for the Outer context instead of entering the Scalar context.
     */
    done_ready = 1'b0;
    invalid_zero_desc = build_zero_local_desc(LOCAL_C);
    invalid_zero_desc[7:0] = 8'h00;
    submit_task(
      NPU_MATRIX_GEMM_ZERO_LOCAL,
      12'h220,
      invalid_zero_desc
    );
    invalid_zero_timeout = 0;
    while (
      !done_valid &&
      invalid_zero_timeout < 2000
    ) begin
      @(posedge clk);
      invalid_zero_timeout++;
    end
    @(negedge clk);
    if (
      !done_valid ||
      done_command_id != 12'h220 ||
      done_status != NPU_STATUS_BAD_DESC ||
      dut.context_local_psum_valid[0]
    )
      $fatal(
        1,
        "invalid ZERO_LOCAL did not remain without local psum"
      );

    opcode = NPU_MATRIX_GEMM_ACCUM;
    command_id = 12'h221;
    desc = build_accum_desc(LOCAL_A, LOCAL_B, LOCAL_C);
    task_valid = 1'b1;
    accepts_before_accum_block = accept_count;
    repeat (4) begin
      @(posedge clk);
      if (task_ready)
        $fatal(
          1,
          "outer-format ACCUM entered Scalar while Outer was active"
        );
      @(negedge clk);
      if (
        accept_count != accepts_before_accum_block ||
        context_active != 2'b01
      )
        $fatal(
          1,
          "blocked ACCUM changed the active contexts"
        );
    end
    task_valid = 1'b0;
    done_ready = 1'b1;
    wait_for_done_count(11);
    if (
      completed_id[10] != 12'h220 ||
      completed_status[10] != NPU_STATUS_BAD_DESC
    )
      $fatal(
        1,
        "invalid ZERO_LOCAL completion mismatch id=%h status=%h",
        completed_id[10],
        completed_status[10]
      );

    repeat (10) @(posedge clk);
    if (protocol_error)
      $fatal(1, "dual Matrix protocol error");
    if (pe_outstanding != 0 || l1_outstanding != 0)
      $fatal(
        1,
        "requests remain outstanding PE=%0d L1=%0d",
        pe_outstanding,
        l1_outstanding
      );
    if (context_active != 0)
      $fatal(1, "Matrix contexts remain active");

    $display(
      "DUAL_MATRIX_PASS PE=%0d/%0d L1=%0d/%0d overlap=%0b psum=%0b progress=%0d/%0d",
      context_pe_accept_count[0],
      context_pe_accept_count[1],
      context_l1_accept_count[0],
      context_l1_accept_count[1],
      saw_task0_write_task1_work,
      saw_local_psum_matrix_overlap,
      local_overlap_progress_count,
      gemm_overlap_progress_count
    );
    $finish;
  end

  initial begin
    #20ms;
    $fatal(1, "tb_npu_matrix_dual_context global timeout");
  end

  wire unused_done_fault = ^done_fault_addr;
  wire unused_context_ids = ^{
    context0_command_id,
    context1_command_id
  };
  wire unused_context1_write = context_l1_write_valid[1];

endmodule
