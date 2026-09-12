module tb_npu_matrix_engine;
  import npu_engine_pkg::*;

  localparam int unsigned BASE_MUL_ROWS = 8;
  localparam int unsigned BASE_MUL_COLS = 8;
  localparam logic [5:0] MATRIX_ST_EP_MUL = 6'd16;
  localparam logic [5:0] MATRIX_ST_EP_ABS = 6'd22;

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
  logic matrix_pe_issue;
  logic task_outer_supported;
  logic local_psum_valid;
  logic panel_req_valid;
  logic panel_req_write;
  logic panel_req_b_only;
  logic panel_req_compact_a;
  logic [1:0] panel_req_dtype;
  logic [19:0] panel_req_a_base;
  logic [19:0] panel_req_b_base;
  logic [19:0] panel_req_c_base;
  logic [14:0] panel_req_group;
  logic [2:0] panel_req_pair;
  logic [16*64-1:0] panel_req_wdata;
  logic panel_rsp_ready;
  wire panel_req_ready = 1'b0;
  wire panel_rsp_valid = 1'b0;
  wire [32*64-1:0] panel_rsp_rdata = '0;
  wire [2:0] panel_rsp_status = '0;
  integer pe_request_count;
  integer pe_response_count;
  integer last_submit_cycles;
  integer last_requant_cycles;
  logic saw_scalar_int16;
  logic saw_scalar_int8;
  logic saw_outer_int16;
  logic saw_outer_int8;
  logic monitor_c_access;
  logic [19:0] monitor_c_base;
  logic [19:0] monitor_c_limit;
  integer c_access_count;
  logic [127:0] inline_cmd;
  logic inline_decode_valid;
  logic [3:0] inline_decode_engine;
  logic [7:0] inline_decode_opcode;
  logic [2047:0] inline_decode_desc;

  npu_inline_desc_decode inline_decoder (
    .cmd_i(inline_cmd),
    .input_base_i(48'd0),
    .weight_base_i(48'd0),
    .work_base_i(48'd0),
    .output_base_i(48'd0),
    .kv_base_i(48'd0),
    .param_l1_base_i(20'd0),
    .valid_o(inline_decode_valid),
    .engine_o(inline_decode_engine),
    .opcode_o(inline_decode_opcode),
    .desc_flat_o(inline_decode_desc)
  );

  npu_matrix_engine #(
    .OUTER_ENABLE(1'b1),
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
    .matrix_pe_issue_o(matrix_pe_issue),
    /* verilator lint_off PINCONNECTEMPTY */
    .matrix_compute_window_cycles_o(),
    .matrix_active_step_cycles_o(),
    .matrix_active_pe_slots_o(),
    .matrix_available_pe_slots_o(),
    .shared_pe_req_valid_i(1'b0),
    .shared_pe_req_ready_o(),
    .shared_pe_req_local_tag_i(11'd0),
    .shared_pe_req_elementwise_i(1'b1),
    .shared_pe_req_dtype_a_i(NPU_DTYPE_INT8),
    .shared_pe_req_dtype_b_i(NPU_DTYPE_INT8),
    .shared_pe_req_group_enable_i(4'b0001),
    .shared_pe_req_operand_a_i(256'd0),
    .shared_pe_req_operand_b_i(256'd0),
    .shared_pe_rsp_valid_o(),
    .shared_pe_rsp_local_tag_o(),
    .shared_pe_rsp_elementwise_o(),
    .shared_pe_rsp_dtype_a_o(),
    .shared_pe_rsp_dtype_b_o(),
    .shared_pe_rsp_group_enable_o(),
    .shared_pe_rsp_pair_valid_o(),
    .shared_pe_rsp_error_o(),
    .shared_pe_rsp_dot_contributions_o(),
    .shared_pe_rsp_element_count_o(),
    .shared_pe_rsp_elements_o(),
    /* verilator lint_on PINCONNECTEMPTY */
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
    .panel_req_valid_o(panel_req_valid),
    .panel_req_ready_i(panel_req_ready),
    .panel_req_write_o(panel_req_write),
    .panel_req_b_only_o(panel_req_b_only),
    .panel_req_compact_a_o(panel_req_compact_a),
    .panel_req_dtype_o(panel_req_dtype),
    .panel_req_a_base_o(panel_req_a_base),
    .panel_req_b_base_o(panel_req_b_base),
    .panel_req_c_base_o(panel_req_c_base),
    .panel_req_group_o(panel_req_group),
    .panel_req_pair_o(panel_req_pair),
    .panel_req_wdata_o(panel_req_wdata),
    .panel_rsp_valid_i(panel_rsp_valid),
    .panel_rsp_ready_o(panel_rsp_ready),
    .panel_rsp_rdata_i(panel_rsp_rdata),
    .panel_rsp_status_i(panel_rsp_status)
  );

  wire unused_matrix_status = ^{
    task_outer_supported,
    local_psum_valid,
    matrix_pe_issue,
    panel_req_valid,
    panel_req_write,
    panel_req_b_only,
    panel_req_compact_a,
    panel_req_dtype,
    panel_req_a_base,
    panel_req_b_base,
    panel_req_c_base,
    panel_req_group,
    panel_req_pair,
    panel_req_wdata,
    panel_rsp_ready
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
      saw_outer_int16 <= 1'b0;
      saw_outer_int8 <= 1'b0;
      c_access_count <= 0;
    end else begin
      if (dut.scalar_pe_req_valid &&
          dut.multi_dtype_outer_array_uop_ready &&
          dut.active_path_q == 3'd1) begin
        pe_request_count <= pe_request_count + 1;
        if (dut.scalar_pe_req_elementwise) begin
          case ({dut.scalar_pe_req_dtype_a, dut.scalar_pe_req_dtype_b})
            {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
              saw_scalar_int16 <= 1'b1;
            {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:
              saw_scalar_int8 <= 1'b1;
            default: begin end
          endcase
        end else begin
          case (dut.scalar_pe_req_dtype_a)
            NPU_DTYPE_INT16: saw_outer_int16 <= 1'b1;
            NPU_DTYPE_INT8:  saw_outer_int8 <= 1'b1;
            default: begin end
          endcase
        end
      end
      if (dut.multi_dtype_outer_array_uop_rsp_valid)
        pe_response_count <= pe_response_count + 1;
      if (
        monitor_c_access &&
        l1_req_valid && l1_req_ready &&
        l1_req_addr >= monitor_c_base &&
        l1_req_addr < monitor_c_limit
      )
        c_access_count <= c_access_count + 1;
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
      default:         return 0;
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
      if (dtype == NPU_DTYPE_INT8)
        return element_index;
      if (dtype == NPU_DTYPE_INT16)
        return element_index * 2;
      return 0;
    end
  endfunction

  task automatic write_packed_value(
    input integer address,
    input logic [1:0] dtype,
    input logic signed [15:0] value
  );
    logic [15:0] value16;
    logic [7:0] value8;
    begin
      value16 = 16'(value);
      value8 = 8'(value);
      case (dtype)
        NPU_DTYPE_INT16: begin
          l1.mem[address] = value16[7:0];
          l1.mem[address + 1] = value16[15:8];
        end
        NPU_DTYPE_INT8:
          l1.mem[address] = value8;
        default: begin end
      endcase
    end
  endtask

  task automatic run_fixed_square_fallback_case(
    input logic [1:0] dtype,
    input logic [7:0] b_pack,
    input logic [7:0] test_opcode,
    input integer batches,
    input integer k_size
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
    integer a_stride;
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
      a_stride =
        dtype == NPU_DTYPE_INT16 ? k_size * 2 : k_size;

      for (int byte_index = 'h800;
           byte_index < 'h1000;
           byte_index++)
        l1.mem[byte_index] = 8'd0;

      for (int batch = 0; batch < batches; batch++) begin
        for (int row = 0; row < logical_n; row++) begin
          for (int col = 0; col < k_size; col++) begin
            address =
              a_base_addr + batch * a_batch_bytes + row * a_stride +
              packed_byte_offset(dtype, col);
            write_packed_value(
              address, dtype,
              16'(fast_a_value(batch, row, col))
            );
          end
        end
        for (int row = 0; row < k_size; row++) begin
          for (int col = 0; col < logical_n; col++) begin
            address =
              b_base_addr + batch * b_batch_bytes +
              tiled_b_byte_offset(dtype, row, col, logical_n);
            write_packed_value(
              address, dtype,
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
      put32('h48, k_size);
      put32('h4c, batches);
      put32('h50, last_mn);
      put32('h54, last_mn);
      put32('h58, k_size % 16 == 0 ? 16 : k_size % 16);
      put32('h5c, 32'h0000_0080);
      put32('h60, a_stride);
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
      if (dut.multi_dtype_outer_task_count_q != before_count)
        $fatal(1, "disabled outer-product array accepted a task");
      if (done_progress != 64'(batches * logical_n * logical_n))
        $fatal(1, "fixed square progress %0d expected %0d",
               done_progress, batches * logical_n * logical_n);

      for (int batch = 0; batch < batches; batch++) begin
        for (int row = 0; row < logical_n; row++) begin
          for (int col = 0; col < logical_n; col++) begin
            expected = 0;
            for (int k = 0; k < k_size; k++)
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
        "fixed square path PASS: dtype=%0d size=%0d k=%0d batches=%0d",
        dtype, logical_n, k_size, batches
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
        dut.multi_dtype_outer_task_count_q != before_count
      )
        $fatal(
          1,
          "ordinary GEMM unexpectedly selected the 0x46 panel path"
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
      $display("scalar fallback selection PASS");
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
            address, NPU_DTYPE_INT8,
            16'(col + 1 + batch)
          );
          address =
            'h520 + batch * 'h100 +
            tiled_b_byte_offset(NPU_DTYPE_INT8, 1, col, 9);
          write_packed_value(
            address, NPU_DTYPE_INT8,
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
          address, dtype, 16'((k % 7) - 3)
        );
        for (int col = 0; col < 9; col++) begin
          address =
            'h800 + tiled_b_byte_offset(dtype, k, col, 9);
          write_packed_value(
            address, dtype,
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
        dut.multi_dtype_outer_task_count_q != before_count
      )
        $fatal(
          1,
          "disabled outer engine unexpectedly accepted rollover task"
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

  task automatic build_local_psum_desc(
    input logic [1:0] dtype,
    input integer a_base_addr,
    input integer b_base_addr,
    input integer c_base_addr,
    input integer m_size,
    input integer n_size,
    input integer k_size,
    input logic [7:0] overflow
  );
    integer element_bytes;
    integer numeric;
    begin
      element_bytes = dtype == NPU_DTYPE_INT16 ? 2 : 1;
      numeric = {
        24'd0,
        NPU_DTYPE_INT32,
        NPU_DTYPE_INT32,
        dtype,
        dtype
      };
      desc = '0;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'(a_base_addr));
      put64('h10, 64'(b_base_addr));
      put64('h18, 64'(c_base_addr));
      put64('h20, 64'(c_base_addr));
      put32('h38, numeric);
      put32('h40, m_size);
      put32('h44, n_size);
      put32('h48, k_size);
      put32('h4c, 32'd1);
      put32('h50, m_size);
      put32('h54, n_size);
      put32('h58, k_size);
      put32('h5c, 32'h0000_0040);
      put32('h60, k_size * element_bytes);
      put32('h64, n_size * element_bytes);
      put32('h68, n_size * 4);
      put64('h70, 64'(m_size * k_size * element_bytes));
      put64('h78, 64'(k_size * n_size * element_bytes));
      put64('h80, 64'(m_size * n_size * 4));
      put64('h88, 64'(m_size * n_size * 4));
      put8('h90, dtype == NPU_DTYPE_INT16 ? 8'd5 : 8'd0);
      put8('h91, dtype == NPU_DTYPE_INT16 ? 8'd5 : 8'd0);
      put8('h92, 8'd4);
      put8('h93, 8'd0);
      put8('h94, overflow);
      put8('h95, 8'd0);
    end
  endtask

  task automatic run_local_psum_case(input logic [1:0] dtype);
    localparam integer A_BASE = 'h100;
    localparam integer B_BASE = 'h200;
    localparam integer C_BASE = 'h600;
    localparam integer M_SIZE = 2;
    localparam integer N_SIZE = 2;
    localparam integer K_SIZE = 3;
    integer element_bytes;
    integer address;
    integer expected;
    integer c_access_before;
    integer c_access_after;
    integer hold_cycles;
    integer final_accum_cycles;
    begin
      element_bytes = dtype == NPU_DTYPE_INT16 ? 2 : 1;
      for (int byte_index = A_BASE;
           byte_index < C_BASE + 'h40;
           byte_index++)
        l1.mem[byte_index] = 8'd0;
      for (int row = 0; row < M_SIZE; row++) begin
        for (int k = 0; k < K_SIZE; k++) begin
          address =
            A_BASE + (row * K_SIZE + k) * element_bytes;
          write_packed_value(
            address, dtype, 16'(row + k + 1)
          );
        end
      end
      for (int k = 0; k < K_SIZE; k++) begin
        for (int col = 0; col < N_SIZE; col++) begin
          address =
            B_BASE + (k * N_SIZE + col) * element_bytes;
          write_packed_value(
            address, dtype, 16'(2 * k - col + 1)
          );
        end
      end
      for (int byte_index = C_BASE;
           byte_index < C_BASE + M_SIZE * N_SIZE * 4;
           byte_index++)
        l1.mem[byte_index] = 8'ha5;

      @(negedge clk);
      monitor_c_base = 20'(C_BASE);
      monitor_c_limit = 20'(C_BASE + 'h40);
      monitor_c_access = 1'b1;
      c_access_before = c_access_count;

      build_local_psum_desc(
        dtype, A_BASE, B_BASE, C_BASE,
        M_SIZE, N_SIZE, 0, 0
      );
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (!local_psum_valid)
        $fatal(1, "ZERO_LOCAL did not establish local state");
      if (done_progress != M_SIZE * N_SIZE)
        $fatal(1, "ZERO_LOCAL progress mismatch");
      if (c_access_count != c_access_before)
        $fatal(1, "ZERO_LOCAL accessed C memory");

      build_local_psum_desc(
        dtype, A_BASE, B_BASE, C_BASE,
        M_SIZE, N_SIZE, 0, 0
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_BAD_SHAPE);
      if (!local_psum_valid || c_access_count != c_access_before)
        $fatal(1, "zero-K HOLD changed local state or accessed C");

      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (!local_psum_valid)
        $fatal(1, "ZERO_LOCAL did not restore local state");

      build_local_psum_desc(
        dtype, A_BASE, B_BASE, C_BASE,
        M_SIZE + 1, N_SIZE, K_SIZE, 0
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_BAD_DESC);
      if (!local_psum_valid || c_access_count != c_access_before)
        $fatal(1, "shape mismatch changed local state or accessed C");

      build_local_psum_desc(
        dtype, A_BASE, B_BASE, C_BASE,
        M_SIZE, N_SIZE, 0, 0
      );
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      submit_and_expect(NPU_STATUS_SUCCESS);

      build_local_psum_desc(
        dtype, A_BASE, B_BASE, C_BASE + 'h40,
        M_SIZE, N_SIZE, K_SIZE, 0
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_BAD_DESC);
      if (!local_psum_valid || c_access_count != c_access_before)
        $fatal(1, "C address mismatch changed local state or accessed C");

      build_local_psum_desc(
        dtype, A_BASE, B_BASE, C_BASE,
        M_SIZE, N_SIZE, 0, 0
      );
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      submit_and_expect(NPU_STATUS_SUCCESS);

      build_local_psum_desc(
        dtype, A_BASE, B_BASE, C_BASE,
        M_SIZE, N_SIZE, K_SIZE, 0
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_SUCCESS);
      hold_cycles = last_submit_cycles;
      if (!local_psum_valid || done_progress != M_SIZE * N_SIZE)
        $fatal(1, "first HOLD did not retain local state");
      if (c_access_count != c_access_before)
        $fatal(1, "first HOLD accessed C memory");

      submit_and_expect(NPU_STATUS_SUCCESS);
      if (!local_psum_valid || done_progress != M_SIZE * N_SIZE)
        $fatal(1, "second HOLD did not retain local state");
      if (c_access_count != c_access_before)
        $fatal(1, "second HOLD accessed C memory");
      for (int byte_index = C_BASE;
           byte_index < C_BASE + M_SIZE * N_SIZE * 4;
           byte_index++) begin
        if (l1.mem[byte_index] != 8'ha5)
          $fatal(1, "HOLD modified C byte %0d", byte_index);
      end

      opcode = NPU_MATRIX_GEMM_ACCUM;
      submit_and_expect(NPU_STATUS_SUCCESS);
      final_accum_cycles = last_submit_cycles;
      if (local_psum_valid)
        $fatal(1, "final ACCUM did not clear local state");
      c_access_after = c_access_count;
      if (c_access_after <= c_access_before)
        $fatal(1, "final ACCUM did not write C memory");
      for (int row = 0; row < M_SIZE; row++) begin
        for (int col = 0; col < N_SIZE; col++) begin
          expected = 0;
          for (int k = 0; k < K_SIZE; k++)
            expected +=
              (row + k + 1) * (2 * k - col + 1);
          expected = expected * 3;
          address = C_BASE + (row * N_SIZE + col) * 4;
          if (read_s32(address) != expected)
            $fatal(
              1,
              "local psum dtype=%0d row=%0d col=%0d got=%0d expected=%0d",
              dtype, row, col, read_s32(address), expected
            );
        end
      end
      monitor_c_access = 1'b0;
      $display(
        "local psum sequence PASS dtype=%0d hold_cycles=%0d final_cycles=%0d",
        dtype, hold_cycles, final_accum_cycles
      );
    end
  endtask

  task automatic run_local_psum_overflow_case;
    localparam integer A_BASE = 'h300;
    localparam integer B_BASE = 'h380;
    localparam integer C_BASE = 'h700;
    localparam logic signed [63:0] DOT_VALUE =
      64'sd3 * 64'sd32767 * 64'sd32767;
    logic signed [31:0] wrapped_value;
    integer c_access_after_saturate;
    begin
      for (int index = 0; index < 3; index++) begin
        write_packed_value(
          A_BASE + index * 2, NPU_DTYPE_INT16, 16'sd32767
        );
        write_packed_value(
          B_BASE + index * 2, NPU_DTYPE_INT16, 16'sd32767
        );
      end
      @(negedge clk);
      monitor_c_base = 20'(C_BASE);
      monitor_c_limit = 20'(C_BASE + 'h20);
      monitor_c_access = 1'b1;
      build_local_psum_desc(
        NPU_DTYPE_INT16, A_BASE, B_BASE, C_BASE,
        1, 1, 0, 0
      );
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      submit_and_expect(NPU_STATUS_SUCCESS);
      build_local_psum_desc(
        NPU_DTYPE_INT16, A_BASE, B_BASE, C_BASE,
        1, 1, 3, 0
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_SUCCESS);
      opcode = NPU_MATRIX_GEMM_ACCUM;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (read_s32(C_BASE) != 32'sh7fff_ffff)
        $fatal(1, "saturating local psum overflow mismatch");
      if (local_psum_valid)
        $fatal(1, "saturating final ACCUM retained local state");
      c_access_after_saturate = c_access_count;

      build_local_psum_desc(
        NPU_DTYPE_INT16, A_BASE, B_BASE, C_BASE,
        1, 1, 0, 1
      );
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      submit_and_expect(NPU_STATUS_SUCCESS);
      build_local_psum_desc(
        NPU_DTYPE_INT16, A_BASE, B_BASE, C_BASE,
        1, 1, 3, 1
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_NUMERIC_EXCEPTION);
      if (!local_psum_valid)
        $fatal(1, "first-element overflow invalidated clean local state");
      if (c_access_count != c_access_after_saturate)
        $fatal(1, "overflow exception unexpectedly accessed C");

      build_local_psum_desc(
        NPU_DTYPE_INT16, A_BASE, B_BASE, C_BASE,
        1, 1, 0, 2
      );
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      submit_and_expect(NPU_STATUS_SUCCESS);
      build_local_psum_desc(
        NPU_DTYPE_INT16, A_BASE, B_BASE, C_BASE,
        1, 1, 3, 2
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_SUCCESS);
      opcode = NPU_MATRIX_GEMM_ACCUM;
      submit_and_expect(NPU_STATUS_SUCCESS);
      wrapped_value = 32'(DOT_VALUE);
      if (read_s32(C_BASE) != 32'(wrapped_value + wrapped_value))
        $fatal(
          1,
          "wrapping local psum got=%0d expected=%0d",
          read_s32(C_BASE), 32'(wrapped_value + wrapped_value)
        );
      if (local_psum_valid)
        $fatal(1, "wrapping final ACCUM retained local state");
      monitor_c_access = 1'b0;
      $display("local psum overflow modes PASS");
    end
  endtask

  task automatic run_local_psum_midtask_fault_case;
    localparam integer A_BASE = 'h100;
    localparam integer FAULT_A_BASE = 'hff8;
    localparam integer B_BASE = 'h200;
    localparam integer C_BASE = 'h780;
    integer c_access_before;
    begin
      for (int row = 0; row < 2; row++) begin
        for (int k = 0; k < 3; k++)
          write_packed_value(
            A_BASE + row * 3 + k,
            NPU_DTYPE_INT8,
            16'(row + k + 1)
          );
      end
      for (int k = 0; k < 3; k++) begin
        for (int col = 0; col < 2; col++)
          write_packed_value(
            B_BASE + k * 2 + col,
            NPU_DTYPE_INT8,
            16'(k + col + 1)
          );
      end
      for (int k = 0; k < 3; k++)
        write_packed_value(
          FAULT_A_BASE + k,
          NPU_DTYPE_INT8,
          16'(k + 2)
        );

      @(negedge clk);
      monitor_c_base = 20'(C_BASE);
      monitor_c_limit = 20'(C_BASE + 'h20);
      monitor_c_access = 1'b1;
      c_access_before = c_access_count;

      build_local_psum_desc(
        NPU_DTYPE_INT8, A_BASE, B_BASE, C_BASE,
        2, 2, 0, 0
      );
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      submit_and_expect(NPU_STATUS_SUCCESS);
      build_local_psum_desc(
        NPU_DTYPE_INT8, A_BASE, B_BASE, C_BASE,
        2, 2, 3, 0
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (!local_psum_valid)
        $fatal(1, "first HOLD did not create valid local data");

      build_local_psum_desc(
        NPU_DTYPE_INT8, FAULT_A_BASE, B_BASE, C_BASE,
        2, 2, 3, 0
      );
      put32('h60, 32'd8);
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_ADDR_FAULT);
      if (done_fault_addr != 48'h0000_0000_1000)
        $fatal(
          1,
          "mid-task fault address %012x expected 000000001000",
          done_fault_addr
        );
      if (done_progress == 0 || done_progress >= 4)
        $fatal(
          1,
          "mid-task fault did not follow partial local updates progress=%0d",
          done_progress
        );
      if (local_psum_valid)
        $fatal(1, "failed HOLD left partially updated local state valid");
      if (c_access_count != c_access_before)
        $fatal(1, "failed HOLD accessed C memory");

      build_local_psum_desc(
        NPU_DTYPE_INT8, A_BASE, B_BASE, C_BASE,
        2, 2, 3, 0
      );
      opcode = NPU_MATRIX_GEMM_ACCUM_HOLD;
      submit_and_expect(NPU_STATUS_BAD_DESC);
      if (c_access_count != c_access_before)
        $fatal(1, "HOLD after invalidation accessed C memory");
      monitor_c_access = 1'b0;
      $display("local psum mid-task fault invalidation PASS");
    end
  endtask

  task automatic run_scalar_int4_unsupported_case;
    begin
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
      put32('h44, 32'd1);
      put32('h48, 32'd1);
      put32('h4c, 32'd1);
      put32('h50, 32'd1);
      put32('h54, 32'd1);
      put32('h58, 32'd1);
      put32('h5c, 32'h0000_0080);
      put32('h60, 32'd1);
      put32('h64, 32'd1);
      put32('h68, 32'd4);
      put8('h90, 8'd0);
      put8('h91, 8'd0);
      put8('h92, 8'd4);
      /* Packed INT4 Matrix commands use opcode 0x46 and the common Direct
       * array.  The ordinary scalar controller deliberately has no separate
       * byte/nibble addressing path. */
      submit_and_expect(NPU_STATUS_DTYPE_UNSUPPORTED);
    end
  endtask

  task automatic run_scalar_single_product_case(
    input logic [1:0] a_dtype,
    input logic [1:0] b_dtype,
    input logic signed [15:0] a_value,
    input logic signed [15:0] b_value,
    input string case_name
  );
    logic [31:0] numeric;
    integer expected;
    begin
      l1.mem['h300] = a_dtype == NPU_DTYPE_INT4
        ? {4'd0, a_value[3:0]} : a_value[7:0];
      l1.mem['h301] = a_dtype == NPU_DTYPE_INT16
        ? a_value[15:8] : 8'd0;
      l1.mem['h320] = b_dtype == NPU_DTYPE_INT4
        ? {4'd0, b_value[3:0]} : b_value[7:0];
      l1.mem['h321] = b_dtype == NPU_DTYPE_INT16
        ? b_value[15:8] : 8'd0;
      for (integer byte_index = 'h380;
           byte_index < 'h384; byte_index++)
        l1.mem[byte_index] = 8'd0;

      numeric = 32'd0;
      numeric[1:0] = a_dtype;
      numeric[3:2] = b_dtype;
      numeric[7:6] = NPU_DTYPE_INT32;
      desc = '0;
      opcode = NPU_MATRIX_GEMM;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, 64'h300);
      put64('h10, 64'h320);
      put64('h20, 64'h380);
      put32('h38, numeric);
      put32('h40, 32'd1);
      put32('h44, 32'd1);
      put32('h48, 32'd1);
      put32('h4c, 32'd1);
      put32('h50, 32'd1);
      put32('h54, 32'd1);
      put32('h58, 32'd1);
      put32('h5c, 32'h0000_0080);
      put32('h60, a_dtype == NPU_DTYPE_INT16 ? 32'd2 : 32'd1);
      put32('h64, b_dtype == NPU_DTYPE_INT16 ? 32'd2 : 32'd1);
      put32('h68, 32'd4);
      put8(
        'h90,
        a_dtype == NPU_DTYPE_INT4 ? 8'd1 :
        a_dtype == NPU_DTYPE_INT16 ? 8'd5 : 8'd0
      );
      put8(
        'h91,
        b_dtype == NPU_DTYPE_INT4 ? 8'd1 :
        b_dtype == NPU_DTYPE_INT16 ? 8'd5 : 8'd0
      );
      put8('h92, 8'd4);
      if (a_dtype == NPU_DTYPE_INT4 || b_dtype == NPU_DTYPE_INT4) begin
        submit_and_expect(NPU_STATUS_DTYPE_UNSUPPORTED);
        $display(
          "SCALAR_INT4_DIRECT_ONLY_PASS %s dtype=%0d/%0d",
          case_name, a_dtype, b_dtype
        );
      end else begin
        submit_and_expect(NPU_STATUS_SUCCESS);
        expected = $signed(a_value) * $signed(b_value);
        if (read_s32('h380) != expected)
          $fatal(
            1,
            "%s dtype=%0d/%0d got=%0d expected=%0d",
            case_name, a_dtype, b_dtype, read_s32('h380), expected
          );
        $display(
          "SCALAR_TASK_CYCLES %s dtype=%0d/%0d cycles=%0d",
          case_name, a_dtype, b_dtype, last_submit_cycles
        );
      end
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
          a_sample
        );
        write_packed_value(
          'h200 + 2 * k_index,
          NPU_DTYPE_INT16,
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
      last_requant_cycles = timeout;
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
      last_submit_cycles = timeout;
      if (done_status !== expected_status)
        $fatal(1, "matrix status %02x expected %02x",
               done_status, expected_status);
      if (expected_status != NPU_STATUS_ADDR_FAULT &&
          done_fault_addr !== 48'd0)
        $fatal(1, "matrix unexpected fault address %012x",
               done_fault_addr);
    end
  endtask

  task automatic run_mqr4_phase_dispatch_case;
    integer before_mqr4_count;
    integer before_outer_count;
    integer phase;
    logic [2047:0] saved_desc;
    logic [7:0] saved_opcode;
    logic [11:0] saved_command_id;
    begin
      saved_desc = desc;
      saved_opcode = opcode;
      saved_command_id = command_id;
      desc = '0;
      opcode = NPU_MATRIX_MQR4_GEMM;
      put8('h00, 8'd2);
      put8('h01, 8'd2);
      put16('h02, 16'd256);
      put64('h08, 64'h0000_0100);
      put64('h10, 64'h0000_0500);
      put64('h18, 64'h0000_0900);
      put64('h20, 64'h0000_0a00);
      put64('h28, 64'h0000_0b00);
      put64('h30, 64'h0000_0c00);
      put64('h90, 64'h0000_0d00);
      put64('h98, 64'h0000_0d40);
      put64('ha0, 64'h0000_0d80);
      put32('h40, 32'd1);
      put32('h44, 32'd32);
      put32('h48, 32'd256);
      put32('h50, 32'd0);
      put32('h54, 32'd16);
      put64('h60, 64'd1024);
      put64('h68, 64'd1024);
      put64('h70, 64'd512);
      put64('h78, 64'd64);
      put64('h80, 64'd256);
      put64('h88, 64'd256);
      put64('hb8, 64'h0000_0e00);
      put32('hc0, 32'd64);
      put32('hc4, 32'd2);
      put64('hc8, 64'h0000_0e40);
      put32('hd0, 32'd64);
      put32('hd4, 32'd32);
      put8('hd8, 8'd0);

      #1;
      if (task_outer_supported)
        $fatal(1, "MQR4 incorrectly advertised as a Direct-array candidate");
      before_mqr4_count = dut.mqr4_task_count_q;
      before_outer_count = dut.multi_dtype_outer_task_count_q;
      for (phase = 0; phase < 4; phase++) begin
        put32('h58, phase);
        put32('h5c, phase == 0 ? 32'd1 : phase == 3 ? 32'd2 : 32'd0);
        submit_and_expect(NPU_STATUS_DTYPE_UNSUPPORTED);
        if (done_progress != 64'd16)
          $fatal(1, "MQR4 phase=%0d progress=%0d expected 16",
                 phase, done_progress);
      end
      if (dut.mqr4_task_count_q != before_mqr4_count + 4)
        $fatal(1, "MQR4 phase tasks did not use dedicated route");
      if (dut.multi_dtype_outer_task_count_q != before_outer_count)
        $fatal(1, "MQR4 phase task entered Direct controller");

      put32('h58, 32'd4);
      submit_and_expect(NPU_STATUS_BAD_DESC);
      if (dut.mqr4_task_count_q != before_mqr4_count + 5)
        $fatal(1, "bad MQR4 descriptor bypassed dedicated route");
      @(posedge clk);
      #1;
      if (dut.active_path_q != 3'd0)
        $fatal(1, "MQR4 route did not return to idle path=%0d ctrl=%0d done=%0b ready=%0b",
               dut.active_path_q, dut.u_mqr4_controller.state_q,
               dut.mqr4_done_valid, done_ready);
      $display("MQR4 phase dispatch fail-closed skeleton PASS");
      desc = saved_desc;
      opcode = saved_opcode;
      command_id = saved_command_id;
    end
  endtask

  task automatic run_inline_direct_int4_decode_case;
    logic [79:0] payload;
    begin
      payload = {
        14'h004, 14'h008, 14'h00c,
        6'd15, 6'd15, 14'd16, 11'd0, 1'b1
      };
      inline_cmd = 128'd0;
      inline_cmd[127:122] = 6'd35;
      inline_cmd[121:112] = 10'h331;
      inline_cmd[111:88] = 24'hff_ffff;
      inline_cmd[81:80] = NPU_DTYPE_INT4;
      inline_cmd[79:0] = payload;
      #1;
      if (!inline_decode_valid ||
          inline_decode_engine != 4'd2 ||
          inline_decode_opcode != NPU_MATRIX_DIRECT_GEMM)
        $fatal(1, "inline packed INT4 Direct decode failed");
      if (inline_decode_desc[448 +: 2] != NPU_DTYPE_INT4 ||
          inline_decode_desc[16'h48 * 8 +: 32] != 32'd17 ||
          inline_decode_desc[16'h58 * 8 +: 32] != 32'd16 ||
          inline_decode_desc[16'h60 * 8 +: 32] != 32'd256 ||
          inline_decode_desc[16'h64 * 8 +: 32] != 32'd256 ||
          inline_decode_desc[16'h90 * 8 +: 8] != 8'd7 ||
          inline_decode_desc[16'h91 * 8 +: 8] != 8'd8 ||
          inline_decode_desc[16'h92 * 8 +: 8] != 8'd11 ||
          !inline_decode_desc[16'h5c * 8 + 6])
        $fatal(1, "inline packed INT4 Direct descriptor fields invalid");

      inline_cmd[37:32] = 6'd0;
      inline_cmd[25:12] = 14'd31;
      inline_cmd[1] = 1'b1;
      inline_cmd[0] = 1'b0;
      #1;
      if (!inline_decode_valid ||
          !inline_decode_desc[16'h5c * 8 + 8] ||
          inline_decode_desc[16'h60 * 8 +: 32] != 32'd16)
        $fatal(1, "inline compact-A INT4 Direct decode failed");
      inline_cmd[25:12] = 14'd16;
      #1;
      if (!inline_decode_valid ||
          inline_decode_desc[16'h48 * 8 +: 32] != 32'd17 ||
          inline_decode_desc[16'h60 * 8 +: 32] != 32'd16)
        $fatal(1, "inline compact-A INT4 tail group decode failed");
      inline_cmd[1] = 1'b0;

      /* INT4 K=511 is the largest safe four-lane accumulation, while K=512
       * must be split in software and chained through accumulate_c. */
      inline_cmd[25:12] = 14'd510;
      #1;
      if (!inline_decode_valid)
        $fatal(1, "inline packed INT4 Direct K=511 rejected");
      inline_cmd[25:12] = 14'd511;
      #1;
      if (inline_decode_valid)
        $fatal(1, "inline packed INT4 Direct K=512 accepted");

      /* The ordinary Matrix instruction remains INT8/INT16 only. */
      payload = {
        14'h004, 14'h008, 14'h00c, 12'd0,
        6'd0, 6'd0, 6'd0,
        1'b0, NPU_DTYPE_INT32, 5'd0
      };
      inline_cmd = 128'd0;
      inline_cmd[127:122] = 6'd14;
      inline_cmd[121:112] = 10'h332;
      inline_cmd[111:88] = 24'hff_ffff;
      inline_cmd[81:80] = NPU_DTYPE_INT4;
      inline_cmd[79:0] = payload;
      #1;
      if (inline_decode_valid)
        $fatal(1, "ordinary inline Matrix unexpectedly accepted INT4");
      $display("inline packed INT4 Direct-only decode boundary PASS");
    end
  endtask

  task automatic run_inline_zero_case;
    integer pe_request_before;
    logic [2047:0] saved_desc;
    logic [7:0] saved_opcode;
    logic [11:0] saved_command_id;
    begin
      saved_desc = desc;
      saved_opcode = opcode;
      saved_command_id = command_id;
      inline_cmd = 128'd0;
      inline_cmd[127:122] = 6'd15;
      inline_cmd[121:112] = 10'h330;
      inline_cmd[111:104] = 8'hff;
      inline_cmd[103:96] = 8'hff;
      inline_cmd[95:88] = 8'hff;
      inline_cmd[81:80] = NPU_DTYPE_INT8;
      inline_cmd[79:66] = 14'd0;
      inline_cmd[65:52] = 14'd0;
      inline_cmd[51:38] = 14'h00c;
      inline_cmd[37:26] = 12'd0;
      inline_cmd[25:20] = 6'd1;
      inline_cmd[19:14] = 6'd2;
      inline_cmd[13:8] = 6'd0;
      inline_cmd[7] = 1'b0;
      inline_cmd[6:5] = NPU_DTYPE_INT32;
      inline_cmd[4:0] = 5'd0;
      #1;
      if (!inline_decode_valid ||
          inline_decode_engine != 4'd2 ||
          inline_decode_opcode != NPU_MATRIX_GEMM_ZERO)
        $fatal(1, "inline zero instruction decode failed");
      if (inline_decode_desc[448 +: 2] != NPU_DTYPE_INT8 ||
          inline_decode_desc[450 +: 2] != NPU_DTYPE_INT8 ||
          inline_decode_desc[452 +: 2] != NPU_DTYPE_INT8 ||
          inline_decode_desc[454 +: 2] != NPU_DTYPE_INT32)
        $fatal(1, "inline zero instruction dtype fields are invalid");

      for (integer byte_index = 'h300;
           byte_index < 'h318; byte_index++)
        l1.mem[byte_index] = 8'ha5;

      desc = inline_decode_desc;
      opcode = inline_decode_opcode;
      command_id = 12'h330;
      pe_request_before = pe_request_count;
      submit_and_expect(NPU_STATUS_SUCCESS);
      if (done_progress != 64'd6)
        $fatal(1, "inline zero progress %0d expected 6", done_progress);
      if (pe_request_count != pe_request_before)
        $fatal(1, "inline zero unexpectedly issued a PE request");
      for (integer byte_index = 'h300;
           byte_index < 'h318; byte_index++) begin
        if (l1.mem[byte_index] != 8'd0)
          $fatal(1, "inline zero output byte %0d is nonzero", byte_index);
      end
      desc = saved_desc;
      opcode = saved_opcode;
      command_id = saved_command_id;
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
    inline_cmd = 128'd0;
    monitor_c_access = 1'b0;
    monitor_c_base = 20'd0;
    monitor_c_limit = 20'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    opcode = NPU_MATRIX_DIRECT_GEMM;
    #1;
    if (!task_outer_supported)
      $fatal(1, "0x46 capability did not select the unified Direct array");
    opcode = NPU_MATRIX_GEMM;
    #1;
    if (task_outer_supported)
      $fatal(1, "ordinary GEMM incorrectly advertised the 0x46 route");

    run_mqr4_phase_dispatch_case();
    run_inline_direct_int4_decode_case();
    run_inline_zero_case();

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

    run_scalar_int4_unsupported_case();
    run_scalar_single_product_case(
      NPU_DTYPE_INT8, NPU_DTYPE_INT8,
      -16'sd6, 16'sd7, "m1_int8"
    );
    run_scalar_single_product_case(
      NPU_DTYPE_INT16, NPU_DTYPE_INT16,
      16'sd30000, -16'sd2, "m1_int16"
    );
    run_scalar_single_product_case(
      NPU_DTYPE_INT4, NPU_DTYPE_INT8,
      -16'sd3, 16'sd7, "m1_int4_int8"
    );
    run_scalar_single_product_case(
      NPU_DTYPE_INT8, NPU_DTYPE_INT4,
      -16'sd6, -16'sd2, "m1_int8_int4"
    );
    $display("scalar INT4 Direct-only boundary PASS");
    run_scalar_tiled_b_case();
    run_scalar_tiled_rollover_case(
      NPU_DTYPE_INT8, 8'd0, 8'd2
    );
    run_scalar_tiled_rollover_case(
      NPU_DTYPE_INT16, 8'd5, 8'd6
    );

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
      NPU_DTYPE_INT16, 8'd6, NPU_MATRIX_BMM, 2, 4
    );
    run_fixed_square_fallback_case(
      NPU_DTYPE_INT16, 8'd6, NPU_MATRIX_GEMM, 1, 4
    );
    run_fixed_square_fallback_case(
      NPU_DTYPE_INT8, 8'd2, NPU_MATRIX_GEMM, 1, 8
    );
    run_fixed_square_fallback_case(
      NPU_DTYPE_INT8, 8'd2, NPU_MATRIX_GEMM, 1, 16
    );
    run_local_psum_case(NPU_DTYPE_INT8);
    run_local_psum_case(NPU_DTYPE_INT16);
    run_local_psum_midtask_fault_case();
    run_local_psum_overflow_case();
    requant_random_high_count = 0;
    run_requant_int16_case(
      1, 16'sd0, 16'sd1, 1'b0, 32'd0,
      8'sd0, 1'b0, "requant zero input"
    );
    $display(
      "SCALAR_TASK_CYCLES requant_int16_k1 cycles=%0d",
      last_requant_cycles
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
    if (!(saw_scalar_int16 && saw_scalar_int8) ||
        saw_outer_int16 || saw_outer_int8)
      $fatal(
        1,
        "matrix PE coverage scalar=%b%b disabled_outer=%b%b",
        saw_scalar_int16, saw_scalar_int8,
        saw_outer_int16, saw_outer_int8
      );

    $display("tb_npu_matrix_engine PASS");
    $finish;
  end

  initial begin
    #10ms;
    $fatal(1, "tb_npu_matrix_engine global timeout");
  end
endmodule
