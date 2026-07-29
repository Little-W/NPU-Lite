`timescale 1ns/1ps

module tb_npu_matrix_multi_dtype_outer_engine;

  import npu_engine_pkg::*;

  localparam integer MEM_BYTES = 65536;
  localparam integer A_BASE = 'h1000;
  localparam integer B_BASE = 'h4000;
  localparam integer C_BASE = 'hc000;
  localparam integer BASE_MUL_ROWS = 16;
  localparam integer BASE_MUL_COLS = 16;
  localparam integer GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4);
  localparam integer GROUP_OPERAND_W = GROUP_COUNT * 64;
  localparam integer PE_REQUEST_PAYLOAD_W =
    11 + 1 + 2 + 2 + GROUP_COUNT + 2 * GROUP_OPERAND_W;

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
  logic l1_req_write;
  logic [19:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid;
  logic l1_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;
  logic monitor_c_reads;
  integer c_read_count;
  logic task_supported;
  logic pe_req_valid;
  logic pe_req_ready;
  logic pe_array_req_ready;
  logic pe_request_enable;
  logic [10:0] pe_req_local_tag;
  logic pe_req_elementwise;
  logic [1:0] pe_req_dtype_a;
  logic [1:0] pe_req_dtype_b;
  logic [GROUP_COUNT-1:0] pe_req_group_enable;
  logic [GROUP_OPERAND_W-1:0] pe_req_operand_a;
  logic [GROUP_OPERAND_W-1:0] pe_req_operand_b;
  logic pe_rsp_valid;
  logic [10:0] pe_rsp_local_tag;
  logic pe_rsp_elementwise;
  logic [1:0] pe_rsp_dtype_a;
  logic [1:0] pe_rsp_dtype_b;
  logic [GROUP_COUNT-1:0] pe_rsp_group_enable;
  logic pe_rsp_pair_valid;
  logic pe_rsp_error;
  logic [GROUP_OPERAND_W-1:0] pe_rsp_dot_contributions;
  logic [4:0] pe_rsp_element_count;
  logic [511:0] pe_rsp_elements;
  integer pe_request_count;
  integer pe_response_count;
  logic pe_request_outstanding;
  logic [10:0] expected_pe_response_tag;
  logic [PE_REQUEST_PAYLOAD_W-1:0] pe_request_payload;
  logic [PE_REQUEST_PAYLOAD_W-1:0] stalled_request_payload;

  assign pe_req_ready =
    pe_array_req_ready && pe_request_enable;
  assign pe_request_payload = {
    pe_req_local_tag,
    pe_req_elementwise,
    pe_req_dtype_a,
    pe_req_dtype_b,
    pe_req_group_enable,
    pe_req_operand_a,
    pe_req_operand_b
  };

  npu_matrix_multi_dtype_outer_engine #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .task_supported_o(task_supported),
    .local_psum_valid_o(),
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
    .pe_rsp_elements_i(pe_rsp_elements),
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
    .l1_rsp_status_i(l1_rsp_status)
  );

  npu_shared_mac_pe_array #(
    .CLIENT_TAG_W(11),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) pe_array (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(pe_req_valid && pe_request_enable),
    .req_ready_o(pe_array_req_ready),
    .req_client_tag_i(pe_req_local_tag),
    .req_elementwise_i(pe_req_elementwise),
    .req_dtype_a_i(pe_req_dtype_a),
    .req_dtype_b_i(pe_req_dtype_b),
    .req_group_enable_i(pe_req_group_enable),
    .req_operand_a_i(pe_req_operand_a),
    .req_operand_b_i(pe_req_operand_b),
    .rsp_valid_o(pe_rsp_valid),
    .rsp_client_tag_o(pe_rsp_local_tag),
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
    .MEM_BYTES(MEM_BYTES)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(l1_req_valid),
    .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .req_burst_len_i(8'd0),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status)
  );

  always #5 clk = ~clk;

  always @(posedge clk)
    if (
      monitor_c_reads &&
      l1_req_valid && l1_req_ready && !l1_req_write &&
      l1_req_addr >= C_BASE
    )
      c_read_count++;

  always @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      pe_request_count <= 0;
      pe_response_count <= 0;
      pe_request_outstanding <= 1'b0;
      expected_pe_response_tag <= 11'd0;
    end else begin
      if (pe_req_valid && pe_req_ready) begin
        if (pe_request_outstanding)
          $fatal(1, "outer path issued more than one PE request");
        pe_request_count <= pe_request_count + 1;
        pe_request_outstanding <= 1'b1;
        expected_pe_response_tag <= pe_req_local_tag;
      end
      if (pe_rsp_valid) begin
        if (
          !pe_request_outstanding ||
          pe_rsp_local_tag != expected_pe_response_tag
        )
          $fatal(
            1,
            "PE response tag/order error got=%h expected=%h outstanding=%0b",
            pe_rsp_local_tag,
            expected_pe_response_tag,
            pe_request_outstanding
          );
        pe_response_count <= pe_response_count + 1;
        pe_request_outstanding <= 1'b0;
      end
    end
  end

  task automatic put8(
    input integer byte_offset,
    input logic [7:0] value
  );
    desc[byte_offset * 8 +: 8] = value;
  endtask

  task automatic put16(
    input integer byte_offset,
    input logic [15:0] value
  );
    desc[byte_offset * 8 +: 16] = value;
  endtask

  task automatic put32(
    input integer byte_offset,
    input logic [31:0] value
  );
    desc[byte_offset * 8 +: 32] = value;
  endtask

  task automatic put64(
    input integer byte_offset,
    input logic [63:0] value
  );
    desc[byte_offset * 8 +: 64] = value;
  endtask

  function automatic integer packed_byte_offset(
    input logic [1:0] dtype,
    input integer element
  );
    case (dtype)
      NPU_DTYPE_INT16: return element * 2;
      NPU_DTYPE_INT8:  return element;
      default:         return element / 2;
    endcase
  endfunction

  function automatic integer tiled_b_byte_offset(
    input logic [1:0] dtype,
    input integer row,
    input integer col,
    input integer n_size
  );
    integer element_index;
    integer n_tiles;
    begin
      n_tiles = (n_size + 7) / 8;
      element_index =
        ((((row / 16) * n_tiles + (col / 8)) * 16 +
          (row % 16)) * 8) + (col % 8);
      if (dtype == NPU_DTYPE_INT4)
        return element_index / 2;
      if (dtype == NPU_DTYPE_INT8)
        return element_index;
      return element_index * 2;
    end
  endfunction

  function automatic integer a_value(
    input logic [1:0] dtype,
    input integer row,
    input integer k
  );
    integer raw;
    begin
      raw = ((row * 7 + k * 5 + 3) % 9) - 4;
      if (dtype == NPU_DTYPE_INT4)
        return raw;
      return raw * 3;
    end
  endfunction

  function automatic integer b_value(
    input logic [1:0] dtype,
    input integer k,
    input integer col
  );
    integer raw;
    begin
      raw = ((k * 3 + col * 5 + 1) % 7) - 3;
      if (dtype == NPU_DTYPE_INT16)
        return raw * 5;
      return raw;
    end
  endfunction

  function automatic integer old_c_value(
    input integer row,
    input integer col
  );
    return row * 11 - col * 3 + 7;
  endfunction

  task automatic write_packed_value(
    input integer address,
    input logic [1:0] dtype,
    input logic element_odd,
    input integer value
  );
    begin
      case (dtype)
        NPU_DTYPE_INT16: begin
          l1.mem[address] = value[7:0];
          l1.mem[address + 1] = value[15:8];
        end
        NPU_DTYPE_INT8:
          l1.mem[address] = value[7:0];
        default:
          if (element_odd)
            l1.mem[address][7:4] = value[3:0];
          else
            l1.mem[address][3:0] = value[3:0];
      endcase
    end
  endtask

  task automatic write_s32(
    input integer address,
    input integer value
  );
    begin
      l1.mem[address] = value[7:0];
      l1.mem[address + 1] = value[15:8];
      l1.mem[address + 2] = value[23:16];
      l1.mem[address + 3] = value[31:24];
    end
  endtask

  function automatic integer read_s32(input integer address);
    logic [31:0] value;
    begin
      value = {
        l1.mem[address + 3],
        l1.mem[address + 2],
        l1.mem[address + 1],
        l1.mem[address]
      };
      return $signed(value);
    end
  endfunction

  function automatic integer read_packed_value(
    input integer address,
    input logic [1:0] dtype,
    input logic element_odd
  );
    logic signed [15:0] value16;
    logic signed [7:0] value8;
    logic signed [3:0] value4;
    begin
      case (dtype)
        NPU_DTYPE_INT16: begin
          value16 = {l1.mem[address + 1], l1.mem[address]};
          return value16;
        end
        NPU_DTYPE_INT8: begin
          value8 = l1.mem[address];
          return value8;
        end
        default: begin
          value4 =
            element_odd
              ? l1.mem[address][7:4]
              : l1.mem[address][3:0];
          return value4;
        end
      endcase
    end
  endfunction

  function automatic integer requant_reference(
    input integer value,
    input integer shift,
    input logic [1:0] dtype
  );
    integer magnitude;
    integer quotient;
    integer remainder;
    integer halfway;
    integer rounded;
    integer minimum;
    integer maximum;
    begin
      magnitude = value < 0 ? -value : value;
      if (shift == 0) begin
        quotient = magnitude;
        remainder = 0;
        halfway = 0;
      end else begin
        quotient = magnitude >> shift;
        remainder = magnitude & ((1 << shift) - 1);
        halfway = 1 << (shift - 1);
        if (
          remainder > halfway ||
          (remainder == halfway && quotient[0])
        )
          quotient++;
      end
      rounded = value < 0 ? -quotient : quotient;
      case (dtype)
        NPU_DTYPE_INT4: begin
          minimum = -8;
          maximum = 7;
        end
        NPU_DTYPE_INT8: begin
          minimum = -128;
          maximum = 127;
        end
        default: begin
          minimum = -32768;
          maximum = 32767;
        end
      endcase
      if (rounded < minimum)
        return minimum;
      if (rounded > maximum)
        return maximum;
      return rounded;
    end
  endfunction

  task automatic build_desc(
    input logic [1:0] dtype,
    input integer m_size,
    input integer n_size,
    input integer k_size
  );
    integer a_stride;
    integer b_stride;
    integer numeric;
    begin
      case (dtype)
        NPU_DTYPE_INT16: begin
          a_stride = k_size * 2;
          b_stride = n_size * 2;
        end
        NPU_DTYPE_INT8: begin
          a_stride = k_size;
          b_stride = n_size;
        end
        default: begin
          a_stride = (k_size + 1) / 2;
          b_stride = (n_size + 1) / 2;
        end
      endcase

      desc = '0;
      opcode = NPU_MATRIX_GEMM_ACCUM;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'(A_BASE));
      put64('h10, 64'(B_BASE));
      put64('h18, 64'(C_BASE));
      put64('h20, 64'(C_BASE));
      numeric = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        dtype,
        dtype
      };
      put32('h38, numeric);
      put32('h40, m_size);
      put32('h44, n_size);
      put32('h48, k_size);
      put32('h4c, 32'd1);
      put32('h50, m_size % 8 == 0 ? 8 : m_size % 8);
      put32('h54, n_size % 8 == 0 ? 8 : n_size % 8);
      put32('h58, k_size % 16 == 0 ? 16 : k_size % 16);
      put32('h5c, 32'h0000_0040);
      put32('h60, a_stride);
      put32('h64, b_stride);
      put32('h68, n_size * 4);
      put64('h80, 64'(m_size * n_size * 4));
      put64('h88, 64'(m_size * n_size * 4));
      case (dtype)
        NPU_DTYPE_INT16: begin
          put8('h90, 8'd5);
          put8('h91, 8'd6);
        end
        NPU_DTYPE_INT8: begin
          put8('h90, 8'd0);
          put8('h91, 8'd2);
        end
        default: begin
          put8('h90, 8'd1);
          put8('h91, 8'd3);
        end
      endcase
      put8('h92, 8'd4);
    end
  endtask

  task automatic build_gemm_desc(
    input logic [1:0] dtype,
    input integer m_size,
    input integer n_size,
    input integer k_size,
    input integer shift
  );
    integer a_stride;
    integer b_stride;
    integer c_stride;
    integer numeric;
    begin
      case (dtype)
        NPU_DTYPE_INT16: begin
          a_stride = k_size * 2;
          b_stride = n_size * 2;
          c_stride = n_size * 2;
        end
        NPU_DTYPE_INT8: begin
          a_stride = k_size;
          b_stride = n_size;
          c_stride = n_size;
        end
        default: begin
          a_stride = (k_size + 1) / 2;
          b_stride = (n_size + 1) / 2;
          c_stride = (n_size + 1) / 2;
        end
      endcase

      desc = '0;
      opcode = NPU_MATRIX_GEMM;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'(A_BASE));
      put64('h10, 64'(B_BASE));
      put64('h20, 64'(C_BASE));
      numeric = {
        24'd0,
        dtype,
        NPU_DTYPE_INT32,
        dtype,
        dtype
      };
      put32('h38, numeric);
      put32('h40, m_size);
      put32('h44, n_size);
      put32('h48, k_size);
      put32('h4c, 32'd1);
      put32('h50, m_size % 8 == 0 ? 8 : m_size % 8);
      put32('h54, n_size % 8 == 0 ? 8 : n_size % 8);
      put32('h58, k_size % 16 == 0 ? 16 : k_size % 16);
      put32('h5c, 32'h0000_00a0);
      put32('h60, a_stride);
      put32('h64, b_stride);
      put32('h68, c_stride);
      case (dtype)
        NPU_DTYPE_INT16: begin
          put8('h90, 8'd5);
          put8('h91, 8'd6);
          put8('h92, 8'd5);
        end
        NPU_DTYPE_INT8: begin
          put8('h90, 8'd0);
          put8('h91, 8'd2);
          put8('h92, 8'd0);
        end
        default: begin
          put8('h90, 8'd1);
          put8('h91, 8'd3);
          put8('h92, 8'd1);
        end
      endcase
      put32('h9c, 32'd1);
      put8('ha4, 8'd1);
      put8('ha6, 8'd8);
      put32('ha8, 32'd8);
      put8('hb0, 8'd1);
      put8('hb1, shift);
    end
  endtask

  task automatic build_zero_local_desc(
    input integer m_size,
    input integer n_size
  );
    integer numeric;
    begin
      desc = '0;
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h20, 64'(C_BASE));
      numeric = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT8,
        NPU_DTYPE_INT8
      };
      put32('h38, numeric);
      put32('h40, m_size);
      put32('h44, n_size);
      put32('h48, 32'd0);
      put32('h4c, 32'd1);
      put32('h68, n_size * 4);
      put8('h92, 8'd4);
    end
  endtask

  task automatic submit_task;
    integer timeout;
    begin
      timeout = 0;
      while (!task_ready && timeout < 100) begin
        @(posedge clk);
        timeout++;
      end
      if (!task_ready)
        $fatal(1, "task ready timeout");
      @(negedge clk);
      if (!task_supported)
        $fatal(1, "test submitted an unsupported descriptor");
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 400000) begin
        @(posedge clk);
        timeout++;
      end
      if (!done_valid)
        $fatal(1, "task completion timeout");
      if (done_status != NPU_STATUS_SUCCESS)
        $fatal(
          1,
          "task status=%0d fault=%h desc=%0b accum=%0b gemm32=%0b gemm_narrow=%0b",
          done_status,
          done_fault_addr,
          dut.incoming_desc_valid,
          dut.incoming_accum_valid,
          dut.incoming_gemm_int32_valid,
          dut.incoming_gemm_narrow_valid
        );
      @(posedge clk);
    end
  endtask

  task automatic run_case(
    input logic [1:0] dtype,
    input integer m_size,
    input integer n_size,
    input integer k_size,
    input string label
  );
    integer address;
    integer expected;
    begin
      for (integer byte_index = A_BASE;
           byte_index < MEM_BYTES; byte_index++)
        l1.mem[byte_index] = 8'd0;

      for (integer row = 0; row < m_size; row++)
        for (integer k = 0; k < k_size; k++) begin
          address =
            A_BASE + row *
            (dtype == NPU_DTYPE_INT16 ? k_size * 2 :
             dtype == NPU_DTYPE_INT8 ? k_size :
             (k_size + 1) / 2) +
            packed_byte_offset(dtype, k);
          write_packed_value(
            address, dtype, k[0], a_value(dtype, row, k)
          );
        end

      for (integer k = 0; k < k_size; k++)
        for (integer col = 0; col < n_size; col++) begin
          address =
            B_BASE +
            tiled_b_byte_offset(dtype, k, col, n_size);
          write_packed_value(
            address, dtype, col[0], b_value(dtype, k, col)
          );
        end

      for (integer row = 0; row < m_size; row++)
        for (integer col = 0; col < n_size; col++)
          write_s32(
            C_BASE + (row * n_size + col) * 4,
            old_c_value(row, col)
          );

      build_desc(dtype, m_size, n_size, k_size);
      submit_task();

      if (
        k_size >
          (dtype == NPU_DTYPE_INT16 ? 1 :
           dtype == NPU_DTYPE_INT8 ? 2 : 4) &&
        dut.response_load_overlap_count_q == 0
      )
        $fatal(
          1,
          "%s did not overlap a partial-sum update with the next K-step load",
          label
        );

      if (done_progress != 64'(m_size * n_size))
        $fatal(
          1, "%s progress=%0d expected=%0d",
          label, done_progress, m_size * n_size
        );

      for (integer row = 0; row < m_size; row++) begin
        for (integer col = 0; col < n_size; col++) begin
          expected = old_c_value(row, col);
          for (integer k = 0; k < k_size; k++)
            expected +=
              a_value(dtype, row, k) *
              b_value(dtype, k, col);
          address = C_BASE + (row * n_size + col) * 4;
          if (read_s32(address) != expected)
            $fatal(
              1,
              "%s row=%0d col=%0d got=%0d expected=%0d",
              label, row, col, read_s32(address), expected
            );
        end
      end

      $display(
        "%s PASS dtype=%0d M=%0d N=%0d K=%0d cycles=%0d slots=%0d useful=%0d overlap=%0d",
        label, dtype, m_size, n_size, k_size,
        dut.compute_cycle_count,
        dut.base_multiplier_slot_count,
        dut.useful_product_count,
        dut.response_load_overlap_count_q
      );
    end
  endtask

  task automatic run_gemm_case(
    input logic [1:0] dtype,
    input integer m_size,
    input integer n_size,
    input integer k_size,
    input integer shift,
    input string label
  );
    integer a_stride;
    integer c_stride;
    integer address;
    integer expected;
    begin
      a_stride =
        dtype == NPU_DTYPE_INT16 ? k_size * 2 :
        dtype == NPU_DTYPE_INT8 ? k_size :
        (k_size + 1) / 2;
      c_stride =
        dtype == NPU_DTYPE_INT16 ? n_size * 2 :
        dtype == NPU_DTYPE_INT8 ? n_size :
        (n_size + 1) / 2;

      for (integer byte_index = A_BASE;
           byte_index < MEM_BYTES; byte_index++)
        l1.mem[byte_index] = 8'd0;

      for (integer row = 0; row < m_size; row++)
        for (integer k = 0; k < k_size; k++) begin
          address =
            A_BASE + row * a_stride +
            packed_byte_offset(dtype, k);
          write_packed_value(
            address, dtype, k[0], a_value(dtype, row, k)
          );
        end

      for (integer k = 0; k < k_size; k++)
        for (integer col = 0; col < n_size; col++) begin
          address =
            B_BASE +
            tiled_b_byte_offset(dtype, k, col, n_size);
          write_packed_value(
            address, dtype, col[0], b_value(dtype, k, col)
          );
        end

      build_gemm_desc(
        dtype, m_size, n_size, k_size, shift
      );
      submit_task();

      if (done_progress != 64'(m_size * n_size))
        $fatal(
          1, "%s progress=%0d expected=%0d",
          label, done_progress, m_size * n_size
        );

      for (integer row = 0; row < m_size; row++) begin
        for (integer col = 0; col < n_size; col++) begin
          expected = 0;
          for (integer k = 0; k < k_size; k++)
            expected +=
              a_value(dtype, row, k) *
              b_value(dtype, k, col);
          expected =
            requant_reference(expected, shift, dtype);
          address =
            C_BASE + row * c_stride +
            packed_byte_offset(dtype, col);
          if (
            read_packed_value(address, dtype, col[0]) != expected
          )
            $fatal(
              1,
              "%s row=%0d col=%0d got=%0d expected=%0d",
              label, row, col,
              read_packed_value(address, dtype, col[0]),
              expected
            );
        end
      end

      $display(
        "%s PASS dtype=%0d M=%0d N=%0d K=%0d shift=%0d",
        label, dtype, m_size, n_size, k_size, shift
      );
    end
  endtask

  task automatic run_psum_bypass_case(
    input logic [1:0] dtype,
    input string label
  );
    localparam integer M_SIZE = 2;
    localparam integer N_SIZE = 5;
    localparam integer K_SIZE = 17;
    integer a_stride;
    integer address;
    integer expected;
    begin
      a_stride =
        dtype == NPU_DTYPE_INT16 ? K_SIZE * 2 :
        dtype == NPU_DTYPE_INT8 ? K_SIZE :
        (K_SIZE + 1) / 2;
      for (integer byte_index = A_BASE;
           byte_index < MEM_BYTES; byte_index++)
        l1.mem[byte_index] = 8'd0;

      for (integer row = 0; row < M_SIZE; row++)
        for (integer k = 0; k < K_SIZE; k++) begin
          address =
            A_BASE + row * a_stride +
            packed_byte_offset(dtype, k);
          write_packed_value(
            address, dtype, k[0], a_value(dtype, row, k)
          );
        end
      for (integer k = 0; k < K_SIZE; k++)
        for (integer col = 0; col < N_SIZE; col++) begin
          address =
            B_BASE +
            tiled_b_byte_offset(
              dtype, k, col, N_SIZE
            );
          write_packed_value(
            address, dtype, col[0], b_value(dtype, k, col)
          );
        end
      for (integer row = 0; row < M_SIZE; row++)
        for (integer col = 0; col < N_SIZE; col++)
          write_s32(
            C_BASE + (row * N_SIZE + col) * 4,
            32'h1234_0000 + row * N_SIZE + col
          );

      build_zero_local_desc(M_SIZE, N_SIZE);
      submit_task();
      build_desc(
        dtype, M_SIZE, N_SIZE, K_SIZE
      );
      c_read_count = 0;
      monitor_c_reads = 1'b1;
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_task();
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_task();

      for (integer row = 0; row < M_SIZE; row++)
        for (integer col = 0; col < N_SIZE; col++) begin
          address = C_BASE + (row * N_SIZE + col) * 4;
          expected = 32'h1234_0000 + row * N_SIZE + col;
          if (read_s32(address) != expected)
            $fatal(
              1,
              "%s HOLD wrote C row=%0d col=%0d got=%0d expected=%0d",
              label, row, col, read_s32(address), expected
            );
        end

      opcode = NPU_MATRIX_GEMM_ACCUM;
      submit_task();
      monitor_c_reads = 1'b0;
      if (c_read_count != 0)
        $fatal(
          1, "%s partial-sum sequence issued %0d C reads",
          label, c_read_count
        );

      for (integer row = 0; row < M_SIZE; row++) begin
        for (integer col = 0; col < N_SIZE; col++) begin
          expected = 0;
          for (integer k = 0; k < K_SIZE; k++)
            expected +=
              a_value(dtype, row, k) *
              b_value(dtype, k, col);
          expected *= 3;
          address = C_BASE + (row * N_SIZE + col) * 4;
          if (read_s32(address) != expected)
            $fatal(
              1,
              "%s partial-sum row=%0d col=%0d got=%0d expected=%0d",
              label, row, col, read_s32(address), expected
            );
        end
      end
      $display(
        "%s HOLD/final internal partial-sum PASS dtype=%0d C_reads=%0d",
        label, dtype, c_read_count
      );
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    opcode = NPU_MATRIX_GEMM_ACCUM;
    command_id = 12'd0;
    desc = '0;
    done_ready = 1'b1;
    monitor_c_reads = 1'b0;
    c_read_count = 0;
    pe_request_enable = 1'b0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    fork
      begin
        wait (pe_req_valid);
        @(negedge clk);
        stalled_request_payload = pe_request_payload;
        repeat (4) begin
          @(posedge clk);
          #1;
          if (
            !pe_req_valid ||
            pe_request_payload !== stalled_request_payload
          )
            $fatal(
              1,
              "PE request changed while request ready was low"
            );
        end
        @(negedge clk);
        pe_request_enable = 1'b1;
      end
      begin
        run_case(
          NPU_DTYPE_INT16, 1, 5, 3,
          "INT16 M1 tails with request stall"
        );
      end
    join
    run_case(
      NPU_DTYPE_INT16, 1, 16, 3,
      "INT16 M1 full group row"
    );
    run_case(
      NPU_DTYPE_INT16, 16, 1, 3,
      "INT16 N1 full group column"
    );
    run_case(NPU_DTYPE_INT16, 5, 7, 17, "INT16 M5 tails");
    run_case(
      NPU_DTYPE_INT8, 1, 32, 5,
      "INT8 M1 full group row"
    );
    run_case(NPU_DTYPE_INT8, 1, 9, 5, "INT8 M1 tails");
    run_case(NPU_DTYPE_INT8, 5, 5, 17, "INT8 M5 tails");
    run_case(
      NPU_DTYPE_INT4, 1, 64, 9,
      "INT4 M1 full group row"
    );
    run_case(NPU_DTYPE_INT4, 1, 17, 9, "INT4 M1 cross N blocks");
    run_case(NPU_DTYPE_INT4, 5, 7, 17, "INT4 M5 tails");
    run_gemm_case(
      NPU_DTYPE_INT16, 1, 5, 3, 2, "INT16 GEMM narrow"
    );
    run_gemm_case(
      NPU_DTYPE_INT8, 5, 5, 17, 3, "INT8 GEMM narrow"
    );
    run_gemm_case(
      NPU_DTYPE_INT4, 1, 17, 9, 2, "INT4 GEMM narrow"
    );
    run_psum_bypass_case(
      NPU_DTYPE_INT16, "INT16"
    );
    run_psum_bypass_case(
      NPU_DTYPE_INT8, "INT8"
    );
    run_psum_bypass_case(
      NPU_DTYPE_INT4, "INT4"
    );
    if (pe_request_count == 0 ||
        pe_response_count != pe_request_count)
      $fatal(
        1,
        "outer PE traffic mismatch requests=%0d responses=%0d",
        pe_request_count, pe_response_count
      );

    $display("tb_npu_matrix_multi_dtype_outer_engine PASS");
    $finish;
  end

endmodule
