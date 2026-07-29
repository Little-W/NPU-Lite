module tb_npu_matrix_engine;
  import npu_engine_pkg::*;

  localparam int unsigned BASE_MUL_ROWS = 8;
  localparam int unsigned BASE_MUL_COLS = 8;
  localparam logic [4:0] MATRIX_ST_EP_MUL = 5'd16;
  localparam logic [4:0] MATRIX_ST_EP_ABS = 5'd24;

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
  logic task_outer_supported;
  logic local_psum_valid;
  integer pe_request_count;
  integer pe_response_count;
  logic saw_scalar_int16;
  logic saw_scalar_int8;
  logic saw_scalar_int4;
  logic saw_scalar_int8_int4;
  logic saw_outer_int16;
  logic saw_outer_int8;
  logic saw_outer_int4;

  npu_matrix_engine #(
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
    .task_outer_supported_o(task_outer_supported),
    .local_psum_valid_o(local_psum_valid),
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
    .req_valid_i(pe_req_valid),
    .req_ready_o(pe_req_ready),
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

  wire unused_matrix_status = ^{
    task_outer_supported,
    local_psum_valid
  };

  npu_single_beat_memory_model #(
    .ADDR_W(20),
    .MEM_BYTES(4096)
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

  always @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      pe_request_count <= 0;
      pe_response_count <= 0;
      saw_scalar_int16 <= 1'b0;
      saw_scalar_int8 <= 1'b0;
      saw_scalar_int4 <= 1'b0;
      saw_scalar_int8_int4 <= 1'b0;
      saw_outer_int16 <= 1'b0;
      saw_outer_int8 <= 1'b0;
      saw_outer_int4 <= 1'b0;
    end else begin
      if (pe_req_valid && pe_req_ready) begin
        pe_request_count <= pe_request_count + 1;
        if (pe_req_elementwise) begin
          case ({pe_req_dtype_a, pe_req_dtype_b})
            {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
              saw_scalar_int16 <= 1'b1;
            {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:
              saw_scalar_int8 <= 1'b1;
            {NPU_DTYPE_INT4, NPU_DTYPE_INT4}:
              saw_scalar_int4 <= 1'b1;
            {NPU_DTYPE_INT8, NPU_DTYPE_INT4}:
              saw_scalar_int8_int4 <= 1'b1;
            default: begin end
          endcase
        end else begin
          case (pe_req_dtype_a)
            NPU_DTYPE_INT16: saw_outer_int16 <= 1'b1;
            NPU_DTYPE_INT8:  saw_outer_int8 <= 1'b1;
            NPU_DTYPE_INT4:  saw_outer_int4 <= 1'b1;
            default: begin end
          endcase
        end
      end
      if (pe_rsp_valid)
        pe_response_count <= pe_response_count + 1;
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

  function automatic logic signed [15:0] read_s16(input integer address);
    return $signed({
      l1.mem[address + 1],
      l1.mem[address]
    });
  endfunction

  function automatic logic signed [31:0] read_s8(
    input logic [11:0] address
  );
    return $signed({
      {24{l1.mem[address][7]}},
      l1.mem[address]
    });
  endfunction

  function automatic integer fast_a_value(
    input integer batch,
    input integer row,
    input integer col
  );
    return ((batch + row + col) % 7) - 3;
  endfunction

  function automatic integer fast_b_value(
    input integer batch,
    input integer row,
    input integer col
  );
    return ((batch + 2 * row + 3 * col) % 5) - 2;
  endfunction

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

  task automatic write_packed_value(
    input integer address,
    input logic [1:0] dtype,
    input logic element_odd,
    input logic signed [15:0] value
  );
    logic [15:0] value16;
    logic [7:0] value8;
    logic [3:0] value4;
    begin
      value16 = 16'(value);
      value8 = 8'(value);
      value4 = 4'(value);
      case (dtype)
        NPU_DTYPE_INT16: begin
          l1.mem[address] = value16[7:0];
          l1.mem[address + 1] = value16[15:8];
        end
        NPU_DTYPE_INT8:
          l1.mem[address] = value8;
        default: begin
          if (element_odd)
            l1.mem[address][7:4] = value4;
          else
            l1.mem[address][3:0] = value4;
        end
      endcase
    end
  endtask

  task automatic run_fixed_square_fallback_case(
    input logic [1:0] dtype,
    input logic [7:0] b_pack,
    input logic [7:0] test_opcode,
    input integer batches
  );
    integer logical_n;
    integer a_base_addr;
    integer b_base_addr;
    integer c_base_addr;
    integer a_batch_bytes;
    integer b_batch_bytes;
    integer c_batch_bytes;
    logic [7:0] a_pack;
    integer last_mn;
    integer expected;
    integer before_count;
    integer address;
    integer numeric;
    begin
      case (dtype)
        NPU_DTYPE_INT16: begin
          logical_n = 4;
          a_pack = 5;
        end
        NPU_DTYPE_INT8: begin
          logical_n = 8;
          a_pack = 0;
        end
        default: begin
          logical_n = 16;
          a_pack = 1;
        end
      endcase

      a_base_addr = 'h800;
      b_base_addr = 'ha00;
      c_base_addr = 'h200;
      a_batch_bytes = 'h100;
      b_batch_bytes = 'h100;
      c_batch_bytes = logical_n * logical_n * 4;
      last_mn = logical_n == 16 ? 8 : logical_n;

      for (int byte_index = 'h800;
           byte_index < 'h1000;
           byte_index++)
        l1.mem[byte_index] = 8'd0;

      for (int batch = 0; batch < batches; batch++) begin
        for (int row = 0; row < logical_n; row++) begin
          for (int col = 0; col < logical_n; col++) begin
            address =
              a_base_addr + batch * a_batch_bytes + row * 8 +
              packed_byte_offset(dtype, col);
            write_packed_value(
              address, dtype, col[0],
              16'(fast_a_value(batch, row, col))
            );
            address =
              b_base_addr + batch * b_batch_bytes +
              tiled_b_byte_offset(dtype, row, col, logical_n);
            write_packed_value(
              address, dtype, col[0],
              16'(fast_b_value(batch, row, col))
            );
          end
        end
      end

      desc = '0;
      opcode = test_opcode;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'(a_base_addr));
      put64('h10, 64'(b_base_addr));
      put64('h20, 64'(c_base_addr));
      numeric = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        dtype,
        dtype
      };
      put32('h38, numeric);
      put32('h40, logical_n);
      put32('h44, logical_n);
      put32('h48, logical_n);
      put32('h4c, batches);
      put32('h50, last_mn);
      put32('h54, last_mn);
      put32('h58, logical_n);
      put32('h5c, 32'h0000_0080);
      put32('h60, 32'd8);
      put32('h64, 32'd8);
      put32('h68, logical_n * 4);
      put64('h70, 64'(a_batch_bytes));
      put64('h78, 64'(b_batch_bytes));
      put64('h80, 64'(c_batch_bytes));
      put8('h90, a_pack);
      put8('h91, b_pack);
      put8('h92, 8'd4);
      put8('h93, 8'd0);
      put8('h94, 8'd0);
      put8('h95, 8'd0);

      before_count = dut.multi_dtype_outer_task_count_q;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (
        test_opcode == NPU_MATRIX_GEMM &&
        dut.multi_dtype_outer_task_count_q != before_count + 1
      )
        $fatal(1, "fixed square GEMM did not use multi-dtype outer path");
      if (
        test_opcode != NPU_MATRIX_GEMM &&
        dut.multi_dtype_outer_task_count_q != before_count
      )
        $fatal(
          1,
          "fixed square BMM unexpectedly used multi-dtype outer path"
        );
      if (done_progress != 64'(batches * logical_n * logical_n))
        $fatal(1, "fixed square progress %0d expected %0d",
               done_progress, batches * logical_n * logical_n);

      for (int batch = 0; batch < batches; batch++) begin
        for (int row = 0; row < logical_n; row++) begin
          for (int col = 0; col < logical_n; col++) begin
            expected = 0;
            for (int k = 0; k < logical_n; k++)
              expected +=
                fast_a_value(batch, row, k) *
                fast_b_value(batch, k, col);
            address =
              c_base_addr + batch * c_batch_bytes +
              row * logical_n * 4 + col * 4;
            if (read_s32(address) != expected)
              $fatal(
                1,
                "fixed square dtype=%0d batch=%0d row=%0d col=%0d got=%0d expected=%0d",
                dtype, batch, row, col,
                read_s32(address), expected
              );
          end
        end
      end

      $display(
        "fixed square path PASS: dtype=%0d size=%0d batches=%0d",
        dtype, logical_n, batches
      );
    end
  endtask

  task automatic run_outer_wrapper_case;
    logic [11:0] address;
    integer expected;
    integer before_count;
    begin
      for (int byte_index = 'h700;
           byte_index < 'hc00;
           byte_index++)
        l1.mem[byte_index] = 8'd0;

      for (int row = 0; row < 2; row++) begin
        for (int k = 0; k < 17; k++)
          l1.mem['h700 + row * 17 + k] =
            8'(fast_a_value(0, row, k));
      end
      for (int k = 0; k < 17; k++) begin
        for (int col = 0; col < 10; col++) begin
          address = 12'(
            'h800 +
            tiled_b_byte_offset(NPU_DTYPE_INT8, k, col, 10)
          );
          l1.mem[address] = 8'(fast_b_value(0, k, col));
        end
      end

      desc = '0;
      opcode = NPU_MATRIX_GEMM;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'h700);
      put64('h10, 64'h800);
      put64('h20, 64'hb00);
      put32('h38, 32'h0000_1065);
      put32('h40, 32'd2);
      put32('h44, 32'd10);
      put32('h48, 32'd17);
      put32('h4c, 32'd1);
      put32('h50, 32'd2);
      put32('h54, 32'd2);
      put32('h58, 32'd1);
      put32('h5c, 32'h0000_00a0);
      put32('h60, 32'd17);
      put32('h64, 32'd10);
      put32('h68, 32'd16);
      put32('h6c, 32'd4);
      put64('h70, 64'd34);
      put64('h78, 64'd512);
      put64('h80, 64'd32);
      put8('h90, 8'd0);
      put8('h91, 8'd2);
      put8('h92, 8'd0);
      put8('h93, 8'd0);
      put8('h94, 8'd0);
      put8('h95, 8'd0);
      put32('h9c, 32'd1);
      put8('ha4, 8'd1);
      put8('ha6, 8'd8);
      put32('ha8, 32'd8);
      put8('hb0, 8'd1);
      put8('hb1, 8'd0);

      before_count = dut.multi_dtype_outer_task_count_q;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (
        dut.multi_dtype_outer_task_count_q != before_count + 1
      )
        $fatal(
          1,
          "eligible INT8 GEMM did not use multi-dtype outer path"
        );
      if (done_progress != 20)
        $fatal(1, "outer progress %0d expected 20", done_progress);
      for (int row = 0; row < 2; row++) begin
        for (int col = 0; col < 10; col++) begin
          expected = 0;
          for (int k = 0; k < 17; k++)
            expected +=
              fast_a_value(0, row, k) *
              fast_b_value(0, k, col);
          if (
            read_s8(12'('hb00 + row * 16 + col)) != expected
          )
            $fatal(
              1,
              "outer row=%0d col=%0d got=%0d expected=%0d",
              row, col,
              read_s8(12'('hb00 + row * 16 + col)),
              expected
            );
        end
      end
      $display("outer wrapper selection PASS");
    end
  endtask

  task automatic run_scalar_tiled_b_case;
    integer address;
    integer expected;
    begin
      for (int byte_index = 'h500;
           byte_index < 'h780;
           byte_index++)
        l1.mem[byte_index] = 8'd0;

      l1.mem['h500] = 8'd2;
      l1.mem['h501] = 8'hfd;
      l1.mem['h510] = 8'hff;
      l1.mem['h511] = 8'd4;
      for (int batch = 0; batch < 2; batch++) begin
        for (int col = 0; col < 9; col++) begin
          address =
            'h520 + batch * 'h100 +
            tiled_b_byte_offset(NPU_DTYPE_INT8, 0, col, 9);
          write_packed_value(
            address, NPU_DTYPE_INT8, 1'b0,
            16'(col + 1 + batch)
          );
          address =
            'h520 + batch * 'h100 +
            tiled_b_byte_offset(NPU_DTYPE_INT8, 1, col, 9);
          write_packed_value(
            address, NPU_DTYPE_INT8, 1'b0,
            16'(2 * col - 4 - batch)
          );
        end
      end

      desc = '0;
      opcode = NPU_MATRIX_BMM;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'h500);
      put64('h10, 64'h520);
      put64('h20, 64'h700);
      put32('h38, 32'h0000_0085);
      put32('h40, 32'd1);
      put32('h44, 32'd9);
      put32('h48, 32'd2);
      put32('h4c, 32'd2);
      put32('h50, 32'd1);
      put32('h54, 32'd1);
      put32('h58, 32'd2);
      put32('h5c, 32'h0000_0080);
      put32('h60, 32'd2);
      put32('h64, 32'd9);
      put32('h68, 32'd36);
      put64('h70, 64'h10);
      put64('h78, 64'h100);
      put64('h80, 64'h40);
      put8('h90, 8'd0);
      put8('h91, 8'd2);
      put8('h92, 8'd4);
      put8('h93, 8'd0);
      put8('h94, 8'd0);
      put8('h95, 8'd0);

      submit_and_expect(NPU_STATUS_SUCCESS);
      if (dut.multi_dtype_outer_task_count_q != 0)
        $fatal(
          1,
          "scalar tiled-B case unexpectedly used multi-dtype outer path"
        );
      if (done_progress != 18)
        $fatal(1, "scalar tiled-B progress %0d expected 18",
               done_progress);
      for (int batch = 0; batch < 2; batch++) begin
        for (int col = 0; col < 9; col++) begin
          expected = batch == 0 ? 14 - 4 * col : 7 * col - 22;
          address = 'h700 + batch * 'h40 + col * 4;
          if (read_s32(address) != expected)
            $fatal(
              1,
              "scalar tiled-B batch=%0d col=%0d got=%0d expected=%0d",
              batch, col, read_s32(address), expected
            );
        end
      end
    end
  endtask

  task automatic run_scalar_tiled_rollover_case(
    input logic [1:0] dtype,
    input logic [7:0] a_pack,
    input logic [7:0] b_pack
  );
    integer a_stride;
    integer b_stride;
    integer address;
    integer expected;
    integer before_count;
    integer numeric;
    begin
      case (dtype)
        NPU_DTYPE_INT16: begin
          a_stride = 34;
          b_stride = 18;
        end
        NPU_DTYPE_INT8: begin
          a_stride = 17;
          b_stride = 9;
        end
        default: begin
          a_stride = 9;
          b_stride = 5;
        end
      endcase

      for (int byte_index = 'h700;
           byte_index < 'hc40;
           byte_index++)
        l1.mem[byte_index] = 8'd0;

      for (int k = 0; k < 17; k++) begin
        address = 'h700 + packed_byte_offset(dtype, k);
        write_packed_value(
          address, dtype, k[0], 16'((k % 7) - 3)
        );
        for (int col = 0; col < 9; col++) begin
          address =
            'h800 + tiled_b_byte_offset(dtype, k, col, 9);
          write_packed_value(
            address, dtype, col[0],
            16'(((3 * k + 2 * col) % 5) - 2)
          );
        end
      end

      desc = '0;
      opcode = NPU_MATRIX_GEMM;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'h700);
      put64('h10, 64'h800);
      put64('h20, 64'hc00);
      numeric = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        dtype,
        dtype
      };
      put32('h38, numeric);
      put32('h40, 32'd1);
      put32('h44, 32'd9);
      put32('h48, 32'd17);
      put32('h4c, 32'd1);
      put32('h50, 32'd1);
      put32('h54, 32'd1);
      put32('h58, 32'd1);
      put32('h5c, 32'h0000_0080);
      put32('h60, a_stride);
      put32('h64, b_stride);
      put32('h68, 32'd36);
      put8('h90, a_pack);
      put8('h91, b_pack);
      put8('h92, 8'd4);
      put8('h93, 8'd0);
      put8('h94, 8'd0);
      put8('h95, 8'd0);

      before_count = dut.multi_dtype_outer_task_count_q;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (
        dut.multi_dtype_outer_task_count_q != before_count + 1
      )
        $fatal(
          1,
          "tiled rollover case did not use multi-dtype outer path"
        );
      if (done_progress != 9)
        $fatal(1, "tiled rollover progress %0d expected 9",
               done_progress);
      for (int col = 0; col < 9; col++) begin
        expected = 0;
        for (int k = 0; k < 17; k++)
          expected +=
            ((k % 7) - 3) *
            (((3 * k + 2 * col) % 5) - 2);
        address = 'hc00 + col * 4;
        if (read_s32(address) != expected)
          $fatal(
            1,
            "tiled rollover dtype=%0d col=%0d got=%0d expected=%0d",
            dtype, col, read_s32(address), expected
          );
      end
    end
  endtask

  task automatic run_scalar_transpose_int4_case;
    integer before_count;
    begin
      for (int byte_index = 'h500;
           byte_index < 'h600;
           byte_index++)
        l1.mem[byte_index] = 8'd0;

      l1.mem['h500] = 8'hf1;
      l1.mem['h501] = 8'h02;
      l1.mem['h502] = 8'h23;
      l1.mem['h520] = 8'h01;
      l1.mem['h521] = 8'h02;
      l1.mem['h522] = 8'hf2;
      l1.mem['h523] = 8'h01;
      l1.mem['h524] = 8'h30;
      l1.mem['h525] = 8'h01;

      desc = '0;
      opcode = NPU_MATRIX_GEMM;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'h500);
      put64('h10, 64'h520);
      put64('h20, 64'h580);
      put32('h38, 32'h0000_0080);
      put32('h40, 32'd2);
      put32('h44, 32'd3);
      put32('h48, 32'd3);
      put32('h4c, 32'd1);
      put32('h50, 32'd2);
      put32('h54, 32'd3);
      put32('h58, 32'd3);
      put32('h5c, 32'h0000_0083);
      put32('h60, 32'd1);
      put32('h64, 32'd2);
      put32('h68, 32'd12);
      put8('h90, 8'd1);
      put8('h91, 8'd1);
      put8('h92, 8'd4);
      put8('h93, 8'd0);
      put8('h94, 8'd0);
      put8('h95, 8'd0);

      before_count = dut.multi_dtype_outer_task_count_q;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (dut.multi_dtype_outer_task_count_q != before_count)
        $fatal(
          1,
          "transpose case unexpectedly used multi-dtype outer path"
        );
      if (done_progress != 6)
        $fatal(1, "transpose progress %0d expected 6",
               done_progress);
      if (read_s32('h580) != 7 ||
          read_s32('h584) != 3 ||
          read_s32('h588) != 9 ||
          read_s32('h58c) != 3 ||
          read_s32('h590) != 0 ||
          read_s32('h594) != 2)
        $fatal(
          1,
          "transpose INT4 mismatch: %0d %0d %0d %0d %0d %0d",
          read_s32('h580), read_s32('h584),
          read_s32('h588), read_s32('h58c),
          read_s32('h590), read_s32('h594)
        );
    end
  endtask

  task automatic run_requant_int16_case(
    input integer k_count,
    input logic signed [15:0] fixed_a,
    input logic signed [15:0] fixed_b,
    input logic use_random_data,
    input logic [31:0] seed,
    input logic signed [7:0] shift_value,
    input logic require_large_accumulator,
    input string case_name
  );
    logic [31:0] numeric;
    logic [31:0] random_state;
    logic signed [15:0] a_sample;
    logic signed [15:0] b_sample;
    logic signed [31:0] product_term;
    logic signed [63:0] accumulator;
    logic signed [127:0] expected_product;
    logic [127:0] expected_magnitude;
    logic signed [127:0] expected_scaled;
    logic signed [15:0] expected_output;
    integer timeout;
    integer mul_cycles;
    logic saw_first_phase;
    logic saw_second_phase;
    logic saw_product;
    begin
      for (int byte_index = 'h100;
           byte_index < 'h508;
           byte_index++)
        l1.mem[byte_index] = 8'd0;

      random_state = seed;
      accumulator = 64'sd0;
      for (int k_index = 0; k_index < k_count; k_index++) begin
        if (use_random_data) begin
          random_state =
            random_state * 32'd1664525 + 32'd1013904223;
          a_sample = $signed(random_state[15:0]);
          random_state =
            random_state * 32'd1664525 + 32'd1013904223;
          b_sample = $signed(random_state[15:0]);
        end else begin
          a_sample = fixed_a;
          b_sample = fixed_b;
        end
        write_packed_value(
          'h100 + 2 * k_index,
          NPU_DTYPE_INT16,
          1'b0,
          a_sample
        );
        write_packed_value(
          'h200 + 2 * k_index,
          NPU_DTYPE_INT16,
          1'b0,
          b_sample
        );
        product_term = a_sample * b_sample;
        accumulator =
          accumulator +
          $signed({{32{product_term[31]}}, product_term});
      end

      if (require_large_accumulator &&
          !(accumulator >= 64'sd4294967296 ||
            accumulator <= -64'sd4294967296))
        $fatal(
          1,
          "%s accumulator %0d does not exercise high word",
          case_name,
          accumulator
        );

      l1.mem['h500] = 8'hff;
      l1.mem['h501] = 8'hff;
      l1.mem['h502] = 8'hff;
      l1.mem['h503] = 8'hff;
      l1.mem['h504] = shift_value;

      desc = '0;
      opcode = NPU_MATRIX_GEMM;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'h100);
      put64('h10, 64'h200);
      put64('h20, 64'h400);
      put64('h30, 64'h500);
      numeric = 32'd0;
      numeric[1:0] = NPU_DTYPE_INT16;
      numeric[3:2] = NPU_DTYPE_INT16;
      numeric[5:4] = NPU_DTYPE_INT32;
      numeric[7:6] = NPU_DTYPE_INT16;
      numeric[11:10] = 2'd1;
      put32('h38, numeric);
      put32('h40, 32'd1);
      put32('h44, 32'd1);
      put32('h48, k_count);
      put32('h4c, 32'd1);
      put32('h50, 32'd1);
      put32('h54, 32'd1);
      put32(
        'h58,
        (k_count % 16) == 0 ? 32'd16 : 32'(k_count % 16)
      );
      put32('h5c, 32'h0000_00a0);
      put32('h60, 32'(2 * k_count));
      put32('h64, 32'd2);
      put32('h68, 32'd2);
      put8('h90, 8'd5);
      put8('h91, 8'd5);
      put8('h92, 8'd5);
      put8('h93, 8'd0);
      put8('h94, 8'd0);
      put8('h95, 8'd0);
      put32('h9c, 32'd1);
      put32('ha0, 32'd0);
      put8('ha4, 8'd1);
      put8('ha5, 8'd0);
      put8('ha6, 8'd8);
      put32('ha8, 32'd8);

      expected_product =
        $signed({{64{accumulator[63]}}, accumulator}) *
        $signed({95'd0, 1'b0, 32'hffff_ffff});
      expected_magnitude =
        expected_product < 0 ?
        $unsigned(-expected_product) :
        $unsigned(expected_product);
      expected_scaled =
        expected_product < 0 ?
        -$signed(expected_magnitude >> shift_value) :
        $signed(expected_magnitude >> shift_value);
      if (expected_scaled > 128'sd32767)
        expected_output = 16'sd32767;
      else if (expected_scaled < -128'sd32768)
        expected_output = -16'sd32768;
      else
        expected_output = expected_scaled[15:0];

      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!task_ready)
        $fatal(1, "%s task_ready timeout", case_name);
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;

      timeout = 0;
      mul_cycles = 0;
      saw_first_phase = 1'b0;
      saw_second_phase = 1'b0;
      saw_product = 1'b0;
      while (!done_valid && timeout < 20000) begin
        @(negedge clk);
        timeout = timeout + 1;
        if (
          dut.g_scalar_engine.u_scalar_engine.state_q ==
          MATRIX_ST_EP_MUL
        ) begin
          mul_cycles = mul_cycles + 1;
          if (
            dut.g_scalar_engine.u_scalar_engine
              .requant_mul_phase_q
          )
            saw_second_phase = 1'b1;
          else
            saw_first_phase = 1'b1;
        end
        if (
          dut.g_scalar_engine.u_scalar_engine.state_q ==
          MATRIX_ST_EP_ABS
        ) begin
          saw_product = 1'b1;
          if (
            $signed(
              dut.g_scalar_engine.u_scalar_engine.requant_product_q
            ) !==
              expected_product)
            $fatal(
              1,
              "%s product got=%032x expected=%032x",
              case_name,
              dut.g_scalar_engine.u_scalar_engine.requant_product_q,
              expected_product
            );
        end
      end
      if (!done_valid)
        $fatal(1, "%s completion timeout", case_name);
      if (done_status !== NPU_STATUS_SUCCESS)
        $fatal(
          1,
          "%s status %02x expected success",
          case_name,
          done_status
        );
      if (done_progress !== 64'd1)
        $fatal(
          1,
          "%s progress %0d expected 1",
          case_name,
          done_progress
        );
      if (!(saw_first_phase && saw_second_phase &&
            saw_product && mul_cycles == 2))
        $fatal(
          1,
          "%s multiply phases first=%0d second=%0d product=%0d cycles=%0d",
          case_name,
          saw_first_phase,
          saw_second_phase,
          saw_product,
          mul_cycles
        );
      if (read_s16('h400) !== expected_output)
        $fatal(
          1,
          "%s output got=%0d expected=%0d accumulator=%0d",
          case_name,
          read_s16('h400),
          expected_output,
          accumulator
        );
      if (use_random_data &&
          (accumulator >= 64'sd4294967296 ||
           accumulator <= -64'sd4294967296))
        requant_random_high_count =
          requant_random_high_count + 1;
    end
  endtask

  task automatic submit_and_expect(input logic [7:0] expected_status);
    integer timeout;
    begin
      timeout = 0;
      while (!task_ready && timeout < 1000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!task_ready)
        $fatal(1, "matrix task_ready timeout");
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 250000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!done_valid)
        $fatal(1, "matrix done timeout");
      if (done_status !== expected_status)
        $fatal(1, "matrix status %02x expected %02x",
               done_status, expected_status);
      if (done_fault_addr !== 48'd0)
        $fatal(1, "matrix unexpected fault address %012x",
               done_fault_addr);
    end
  endtask

  integer requant_random_high_count;

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    opcode = NPU_MATRIX_GEMM;
    command_id = 12'h301;
    desc = '0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    l1.mem['h100] = 8'd1;
    l1.mem['h101] = 8'd2;
    l1.mem['h102] = 8'd3;
    l1.mem['h103] = 8'd4;
    l1.mem['h120] = 8'd5;
    l1.mem['h121] = 8'd6;
    l1.mem['h122] = 8'd7;
    l1.mem['h123] = 8'd8;

    put8('h00, 8'h01);
    put8('h01, 8'h02);
    put16('h02, 16'd256);
    put64('h08, 64'h100);
    put64('h10, 64'h120);
    put64('h20, 64'h200);
    put32('h38, 32'h0000_0085);
    put32('h40, 32'd2);
    put32('h44, 32'd2);
    put32('h48, 32'd2);
    put32('h4c, 32'd1);
    put32('h50, 32'd2);
    put32('h54, 32'd2);
    put32('h58, 32'd2);
    put32('h5c, 32'h0000_0080);
    put32('h60, 32'd2);
    put32('h64, 32'd2);
    put32('h68, 32'd8);
    put8('h90, 8'd0);
    put8('h91, 8'd0);
    put8('h92, 8'd4);
    put8('h93, 8'd0);
    put8('h94, 8'd0);
    put8('h95, 8'd0);

    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 4)
      $fatal(1, "matrix progress %0d expected 4", done_progress);
    if (read_s32('h200) != 19 ||
        read_s32('h204) != 22 ||
        read_s32('h208) != 43 ||
        read_s32('h20c) != 50)
      $fatal(1, "matrix GEMM mismatch: %0d %0d %0d %0d",
             read_s32('h200), read_s32('h204),
             read_s32('h208), read_s32('h20c));

    desc['h38 * 8 + 8 +: 2] = 2'd1;
    submit_and_expect(NPU_STATUS_BAD_DESC);

    desc['h38 * 8 + 8 +: 2] = 2'd0;
    put8('h90, 8'd7);
    submit_and_expect(NPU_STATUS_BAD_DESC);

    l1.mem['h300] = 8'hf8;
    l1.mem['h301] = 8'h02;
    l1.mem['h320] = 8'he1;
    l1.mem['h321] = 8'h4d;
    l1.mem['h322] = 8'hf5;
    desc = '0;
    opcode = NPU_MATRIX_GEMM;
    put8('h00, 8'h01);
    put8('h01, 8'h02);
    put16('h02, 16'd256);
    put64('h08, 64'h300);
    put64('h10, 64'h320);
    put64('h20, 64'h380);
    put32('h38, 32'h0000_0080);
    put32('h40, 32'd1);
    put32('h44, 32'd2);
    put32('h48, 32'd3);
    put32('h4c, 32'd1);
    put32('h50, 32'd1);
    put32('h54, 32'd2);
    put32('h58, 32'd3);
    put32('h5c, 32'h0000_0080);
    put32('h60, 32'd2);
    put32('h64, 32'd1);
    put32('h68, 32'd8);
    put8('h90, 8'd1);
    put8('h91, 8'd1);
    put8('h92, 8'd4);
    put8('h93, 8'd0);
    put8('h94, 8'd0);
    put8('h95, 8'd0);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (done_progress != 2)
      $fatal(1, "matrix INT4 progress %0d expected 2",
             done_progress);
    if (read_s32('h380) != 5 || read_s32('h384) != 10)
      $fatal(1, "matrix INT4 GEMM mismatch: %0d %0d",
             read_s32('h380), read_s32('h384));

    l1.mem['h400] = 8'hfe;
    l1.mem['h401] = 8'h03;
    l1.mem['h420] = 8'hf4;
    l1.mem['h421] = 8'h00;
    l1.mem['h422] = 8'h00;
    l1.mem['h423] = 8'h00;
    l1.mem['h424] = 8'h2d;
    desc = '0;
    put8('h00, 8'h01);
    put8('h01, 8'h02);
    put16('h02, 16'd256);
    put64('h08, 64'h400);
    put64('h10, 64'h420);
    put64('h20, 64'h480);
    put32('h38, 32'h0000_0081);
    put32('h40, 32'd1);
    put32('h44, 32'd2);
    put32('h48, 32'd2);
    put32('h4c, 32'd1);
    put32('h50, 32'd1);
    put32('h54, 32'd2);
    put32('h58, 32'd2);
    put32('h5c, 32'h0000_0080);
    put32('h60, 32'd2);
    put32('h64, 32'd0);
    put32('h68, 32'd8);
    put8('h90, 8'd0);
    put8('h91, 8'd3);
    put8('h92, 8'd4);
    put8('h93, 8'd0);
    put8('h94, 8'd0);
    put8('h95, 8'd0);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if (read_s32('h480) != -17 || read_s32('h484) != 8)
      $fatal(1, "matrix INT8xINT4 GEMM mismatch: %0d %0d",
             read_s32('h480), read_s32('h484));

    run_scalar_tiled_b_case();
    run_scalar_tiled_rollover_case(
      NPU_DTYPE_INT4, 8'd1, 8'd3
    );
    run_scalar_tiled_rollover_case(
      NPU_DTYPE_INT8, 8'd0, 8'd2
    );
    run_scalar_tiled_rollover_case(
      NPU_DTYPE_INT16, 8'd5, 8'd6
    );
    run_scalar_transpose_int4_case();

    l1.mem['h600] = 8'h02;
    l1.mem['h601] = 8'h00;
    l1.mem['h602] = 8'hfd;
    l1.mem['h603] = 8'hff;
    l1.mem['h620] = 8'h04;
    l1.mem['h621] = 8'h00;
    l1.mem['h622] = 8'hff;
    l1.mem['h623] = 8'hff;
    l1.mem['h630] = 8'hfe;
    l1.mem['h631] = 8'hff;
    l1.mem['h632] = 8'h05;
    l1.mem['h633] = 8'h00;
    l1.mem['h680] = 8'h01;
    l1.mem['h681] = 8'h00;
    l1.mem['h682] = 8'h00;
    l1.mem['h683] = 8'h00;
    l1.mem['h684] = 8'h00;
    l1.mem['h685] = 8'h00;
    l1.mem['h686] = 8'h00;
    l1.mem['h687] = 8'h00;
    desc = '0;
    opcode = NPU_MATRIX_GEMM;
    put8('h00, 8'h01);
    put8('h01, 8'h02);
    put16('h02, 16'd256);
    put64('h08, 64'h600);
    put64('h10, 64'h620);
    put64('h20, 64'h660);
    put64('h30, 64'h680);
    put32('h38, 32'h0000_00cf);
    put32('h40, 32'd1);
    put32('h44, 32'd2);
    put32('h48, 32'd2);
    put32('h4c, 32'd1);
    put32('h50, 32'd1);
    put32('h54, 32'd2);
    put32('h58, 32'd2);
    put32('h5c, 32'h0000_00a0);
    put32('h60, 32'd4);
    put32('h64, 32'd4);
    put32('h68, 32'd4);
    put8('h90, 8'd5);
    put8('h91, 8'd6);
    put8('h92, 8'd5);
    put8('h93, 8'd0);
    put8('h94, 8'd0);
    put8('h95, 8'd0);
    put32('h9c, 32'd1);
    put32('ha0, 32'd0);
    put8('ha4, 8'd1);
    put8('ha5, 8'd0);
    put8('ha6, 8'd8);
    put32('ha8, 32'd8);
    submit_and_expect(NPU_STATUS_SUCCESS);
    if ($signed({l1.mem['h661], l1.mem['h660]}) != 16'sd14 ||
        $signed({l1.mem['h663], l1.mem['h662]}) != -16'sd17)
      $fatal(1, "matrix INT16 pack5/pack6 mismatch: %0d %0d",
             $signed({l1.mem['h661], l1.mem['h660]}),
             $signed({l1.mem['h663], l1.mem['h662]}));

    run_outer_wrapper_case();
    run_fixed_square_fallback_case(
      NPU_DTYPE_INT16, 8'd6, NPU_MATRIX_BMM, 2
    );
    run_fixed_square_fallback_case(
      NPU_DTYPE_INT16, 8'd6, NPU_MATRIX_GEMM, 1
    );
    run_fixed_square_fallback_case(
      NPU_DTYPE_INT8, 8'd2, NPU_MATRIX_GEMM, 1
    );
    run_fixed_square_fallback_case(
      NPU_DTYPE_INT4, 8'd3, NPU_MATRIX_GEMM, 1
    );

    requant_random_high_count = 0;
    run_requant_int16_case(
      1, 16'sd0, 16'sd1, 1'b0, 32'd0,
      8'sd0, 1'b0, "requant zero input"
    );
    run_requant_int16_case(
      1, 16'sd1, 16'sd1, 1'b0, 32'd0,
      8'sd31, 1'b0, "requant one input"
    );
    run_requant_int16_case(
      1, -16'sd1, 16'sd1, 1'b0, 32'd0,
      8'sd31, 1'b0, "requant negative input"
    );
    run_requant_int16_case(
      5, 16'sd32767, 16'sd32767, 1'b0, 32'd0,
      8'sd50, 1'b1, "requant positive high-word accumulator"
    );
    run_requant_int16_case(
      5, -16'sd32768, 16'sd32767, 1'b0, 32'd0,
      8'sd50, 1'b1, "requant negative high-word accumulator"
    );
    for (int random_case = 0; random_case < 32; random_case++)
      run_requant_int16_case(
        64, 16'sd0, 16'sd0, 1'b1,
        32'h3141_5926 ^ (32'(random_case) * 32'h9e37_79b9),
        8'sd50, 1'b0,
        $sformatf("requant random reference %0d", random_case)
      );
    if (requant_random_high_count < 4)
      $fatal(
        1,
        "random references exercised only %0d large accumulators",
        requant_random_high_count
      );
    if (pe_request_count == 0 ||
        pe_response_count != pe_request_count)
      $fatal(
        1,
        "matrix PE traffic mismatch requests=%0d responses=%0d",
        pe_request_count, pe_response_count
      );
    if (!(saw_scalar_int16 && saw_scalar_int8 &&
          saw_scalar_int4 && saw_scalar_int8_int4 &&
          saw_outer_int16 && saw_outer_int8 &&
          saw_outer_int4))
      $fatal(
        1,
        "matrix PE coverage scalar=%b%b%b%b outer=%b%b%b",
        saw_scalar_int16, saw_scalar_int8,
        saw_scalar_int4, saw_scalar_int8_int4,
        saw_outer_int16, saw_outer_int8, saw_outer_int4
      );

    $display("tb_npu_matrix_engine PASS");
    $finish;
  end

  initial begin
    #2ms;
    $fatal(1, "tb_npu_matrix_engine global timeout");
  end
endmodule
