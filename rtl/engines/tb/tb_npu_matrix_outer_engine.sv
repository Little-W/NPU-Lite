`timescale 1ns/1ps

module tb_npu_matrix_outer_engine;

  import npu_engine_pkg::*;

  localparam integer MEM_BYTES = 131072;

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
  longint unsigned cycle_count;
  logic track_c_access;
  integer tracked_c_first;
  integer tracked_c_end;
  integer tracked_c_reads;
  integer tracked_c_writes;

  npu_matrix_outer_engine dut (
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
    .l1_rsp_status_i(l1_rsp_status)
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

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_count <= 0;
      tracked_c_reads <= 0;
      tracked_c_writes <= 0;
    end else begin
      cycle_count <= cycle_count + 1;
      if (track_c_access &&
          l1_req_valid && l1_req_ready &&
          l1_req_addr >= tracked_c_first &&
          l1_req_addr < tracked_c_end) begin
        if (l1_req_write)
          tracked_c_writes <= tracked_c_writes + 1;
        else
          tracked_c_reads <= tracked_c_reads + 1;
      end
    end
  end

  task automatic put8(input integer byte_offset, input logic [7:0] value);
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

  function automatic integer tail(
    input integer size,
    input integer tile
  );
    if ((size % tile) == 0)
      return tile;
    return size % tile;
  endfunction

  function automatic integer a_pattern(
    input integer row,
    input integer k
  );
    return ((row * 3 + k * 5) % 15) - 7;
  endfunction

  function automatic integer b_pattern(
    input integer k,
    input integer col
  );
    return ((k * 7 + col * 3) % 13) - 6;
  endfunction

  function automatic integer nearest_even_shift(
    input longint signed value,
    input integer shift
  );
    longint unsigned magnitude;
    longint unsigned quotient;
    longint unsigned remainder;
    longint unsigned halfway;
    longint signed result;
    begin
      magnitude = value < 0 ? -value : value;
      if (shift == 0) begin
        quotient = magnitude;
        remainder = 0;
        halfway = 0;
      end else begin
        quotient = magnitude >> shift;
        remainder = magnitude & ((64'd1 << shift) - 1);
        halfway = 64'd1 << (shift - 1);
        if (remainder > halfway ||
            (remainder == halfway && quotient[0]))
          quotient = quotient + 1;
      end
      result = value < 0 ? -$signed(quotient) : $signed(quotient);
      if (result < -128)
        return -128;
      if (result > 127)
        return 127;
      return result;
    end
  endfunction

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

  task automatic load_inputs(
    input integer a_base,
    input integer b_base,
    input integer m,
    input integer n,
    input integer k
  );
    integer n_tiles;
    integer address;
    integer col;
    begin
      n_tiles = (n + 7) / 8;
      for (int row = 0; row < m; row++)
        for (int kk = 0; kk < k; kk++)
          l1.mem[a_base + row * k + kk] =
            a_pattern(row, kk);

      for (int kk = 0; kk < k; kk++) begin
        for (int tile = 0; tile < n_tiles; tile++) begin
          for (int lane = 0; lane < 8; lane++) begin
            col = tile * 8 + lane;
            address =
              b_base +
              (((kk / 16) * n_tiles + tile) * 128) +
              ((kk % 16) * 8) + lane;
            l1.mem[address] =
              col < n ? b_pattern(kk, col) : 0;
          end
        end
      end
    end
  endtask

  task automatic build_desc(
    input logic [7:0] test_opcode,
    input integer a_base,
    input integer b_base,
    input integer c_base,
    input integer m,
    input integer n,
    input integer k,
    input integer shift
  );
    integer c_bytes;
    begin
      desc = '0;
      opcode = test_opcode;
      c_bytes =
        test_opcode == NPU_MATRIX_GEMM
          ? ((n + 7) / 8) * 8
          : ((n + 1) / 2) * 8;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h08, a_base);
      put64('h10, b_base);
      if (test_opcode == NPU_MATRIX_GEMM_ACCUM ||
          test_opcode == NPU_MATRIX_GEMM_ACCUM_HOLD)
        put64('h18, c_base);
      put64('h20, c_base);
      put32(
        'h38,
        test_opcode == NPU_MATRIX_GEMM
          ? 32'h0000_1065
          : 32'h0000_10a5
      );
      put32('h40, m);
      put32('h44, n);
      put32('h48, k);
      put32('h4c, 1);
      put32('h50, tail(m, 8));
      put32('h54, tail(n, 8));
      put32('h58, tail(k, 16));
      put32(
        'h5c,
        test_opcode == NPU_MATRIX_GEMM
          ? 32'h0000_00a0
          : 32'h0000_0040
      );
      put32('h60, k);
      put32('h64, n);
      put32('h68, c_bytes);
      put64('h70, m * k);
      put64('h78, ((k + 15) / 16) * ((n + 7) / 8) * 128);
      put64('h80, m * c_bytes);
      if (test_opcode == NPU_MATRIX_GEMM_ACCUM ||
          test_opcode == NPU_MATRIX_GEMM_ACCUM_HOLD)
        put64('h88, m * c_bytes);
      put8('h90, 8'd0);
      put8('h91, 8'd2);
      put8(
        'h92,
        test_opcode == NPU_MATRIX_GEMM ? 8'd0 : 8'd4
      );
      put8('h93, 8'd0);
      put8('h94, 8'd0);
      put8('h95, 8'd0);
      if (test_opcode == NPU_MATRIX_GEMM) begin
        put32('h9c, 32'd1);
        put8('ha4, 8'd1);
        put8('ha6, 8'd8);
        put32('ha8, 32'd8);
        put8('hb0, 8'd1);
        put8('hb1, shift);
      end
    end
  endtask

  task automatic build_local_zero_desc(
    input integer c_base,
    input integer m,
    input integer n
  );
    integer c_bytes;
    begin
      desc = '0;
      opcode = NPU_MATRIX_GEMM_ZERO_LOCAL;
      c_bytes = ((n + 1) / 2) * 8;
      put8('h00, 8'h01);
      put8('h01, 8'h02);
      put16('h02, 16'd256);
      put64('h20, c_base);
      put32('h38, 32'h0000_0080);
      put32('h40, m);
      put32('h44, n);
      put32('h48, 0);
      put32('h4c, 1);
      put32('h50, tail(m, 8));
      put32('h54, tail(n, 8));
      put32('h58, 0);
      put32('h5c, 0);
      put32('h68, c_bytes);
      put64('h80, m * c_bytes);
      put8('h92, 8'd4);
    end
  endtask

  task automatic submit(
    output longint unsigned elapsed_cycles
  );
    longint unsigned start_cycle;
    integer timeout;
    begin
      while (!task_ready)
        @(posedge clk);
      @(negedge clk);
      task_valid = 1'b1;
      start_cycle = cycle_count;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 200000) begin
        @(posedge clk);
        timeout++;
      end
      if (!done_valid)
        $fatal(1, "outer engine timeout");
      elapsed_cycles = cycle_count - start_cycle;
      if (done_status != NPU_STATUS_SUCCESS)
        $fatal(
          1, "outer status=%02x fault=%012x",
          done_status, done_fault_addr
        );
      @(posedge clk);
    end
  endtask

  task automatic submit_tracked(
    output longint unsigned elapsed_cycles,
    output longint unsigned accepted_cycle,
    output longint unsigned completed_cycle
  );
    integer timeout;
    begin
      while (!task_ready)
        @(posedge clk);
      @(negedge clk);
      task_valid = 1'b1;
      accepted_cycle = cycle_count;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 200000) begin
        @(posedge clk);
        timeout++;
      end
      if (!done_valid)
        $fatal(1, "tracked outer engine timeout");
      completed_cycle = cycle_count;
      elapsed_cycles = completed_cycle - accepted_cycle;
      if (done_status != NPU_STATUS_SUCCESS)
        $fatal(
          1, "tracked outer status=%02x fault=%012x",
          done_status, done_fault_addr
        );
      @(posedge clk);
    end
  endtask

  task automatic run_gemm_case(
    input integer m,
    input integer n,
    input integer k,
    input integer shift,
    input integer a_base,
    input integer b_base,
    input integer c_base,
    input string case_name
  );
    longint signed accumulator;
    longint unsigned elapsed;
    integer expected;
    integer c_row_bytes;
    begin
      load_inputs(a_base, b_base, m, n, k);
      c_row_bytes = ((n + 7) / 8) * 8;
      for (int address = c_base;
           address < c_base + m * c_row_bytes + 16;
           address++)
        l1.mem[address] = 8'ha5;
      build_desc(
        NPU_MATRIX_GEMM, a_base, b_base, c_base,
        m, n, k, shift
      );
      submit(elapsed);
      if (done_progress != m * n)
        $fatal(
          1, "%s progress=%0d expected=%0d",
          case_name, done_progress, m * n
        );
      for (int row = 0; row < m; row++) begin
        for (int col = 0; col < n; col++) begin
          accumulator = 0;
          for (int kk = 0; kk < k; kk++)
            accumulator +=
              a_pattern(row, kk) * b_pattern(kk, col);
          expected = nearest_even_shift(accumulator, shift);
          if ($signed(
                l1.mem[c_base + row * c_row_bytes + col]
              ) != expected)
            $fatal(
              1,
              "%s row=%0d col=%0d got=%0d expected=%0d acc=%0d",
              case_name, row, col,
              $signed(
                l1.mem[c_base + row * c_row_bytes + col]
              ),
              expected, accumulator
            );
        end
      end
      $display(
        "%s PASS cycles=%0d M=%0d N=%0d K=%0d",
        case_name, elapsed, m, n, k
      );
    end
  endtask

  task automatic run_psum_bypass_case;
    localparam integer M = 4;
    localparam integer N = 16;
    localparam integer K0 = 17;
    localparam integer K1 = 13;
    localparam integer A0 = 'h0100;
    localparam integer B0 = 'h1000;
    localparam integer A1 = 'h3000;
    localparam integer B1 = 'h4000;
    localparam integer C0 = 'h7000;
    integer c_row_bytes;
    integer expected;
    longint signed accumulator;
    longint unsigned elapsed;
    longint unsigned zero_accept;
    longint unsigned zero_done;
    longint unsigned hold_accept;
    longint unsigned hold_done;
    longint unsigned final_accept;
    longint unsigned final_done;
    begin
      c_row_bytes = ((N + 1) / 2) * 8;
      load_inputs(A0, B0, M, N, K0);
      load_inputs(A1, B1, M, N, K1);
      for (int row = 0; row < M; row++)
        for (int col = 0; col < N; col++)
          write_s32(
            C0 + row * c_row_bytes + col * 4,
            32'h1234_0000 + row * N + col
          );

      tracked_c_first = C0;
      tracked_c_end = C0 + M * c_row_bytes;
      tracked_c_reads = 0;
      tracked_c_writes = 0;
      track_c_access = 1'b1;
      build_local_zero_desc(C0, M, N);
      submit_tracked(
        elapsed, zero_accept, zero_done
      );
      if (tracked_c_reads != 0 || tracked_c_writes != 0)
        $fatal(
          1,
          "GEMM_ZERO_LOCAL touched C in L1 reads=%0d writes=%0d",
          tracked_c_reads, tracked_c_writes
        );

      tracked_c_reads = 0;
      tracked_c_writes = 0;
      build_desc(
        NPU_MATRIX_GEMM_ACCUM_HOLD,
        A0, B0, C0, M, N, K0, 0
      );
      submit_tracked(
        elapsed, hold_accept, hold_done
      );
      if (tracked_c_reads != 0 || tracked_c_writes != 0)
        $fatal(
          1,
          "GEMM_ACCUM_HOLD touched C in L1 reads=%0d writes=%0d",
          tracked_c_reads, tracked_c_writes
        );
      for (int row = 0; row < M; row++)
        for (int col = 0; col < N; col++)
          if (read_s32(
                C0 + row * c_row_bytes + col * 4
              ) != 32'h1234_0000 + row * N + col)
            $fatal(
              1,
              "GEMM_ACCUM_HOLD changed C row=%0d col=%0d",
              row, col
            );

      tracked_c_reads = 0;
      tracked_c_writes = 0;
      build_desc(
        NPU_MATRIX_GEMM_ACCUM,
        A1, B1, C0, M, N, K1, 0
      );
      submit_tracked(
        elapsed, final_accept, final_done
      );
      track_c_access = 1'b0;
      if (tracked_c_reads != 0)
        $fatal(
          1,
          "final GEMM_ACCUM read C from L1 reads=%0d",
          tracked_c_reads
        );
      if (tracked_c_writes != M * ((N + 1) / 2))
        $fatal(
          1,
          "final GEMM_ACCUM C writes=%0d expected=%0d",
          tracked_c_writes, M * ((N + 1) / 2)
        );
      if (hold_accept - zero_done > 2 ||
          final_accept - hold_done > 2)
        $fatal(
          1,
          "bypass task gap increased zero_hold=%0d hold_final=%0d",
          hold_accept - zero_done,
          final_accept - hold_done
        );

      for (int row = 0; row < M; row++) begin
        for (int col = 0; col < N; col++) begin
          accumulator = 0;
          for (int kk = 0; kk < K0; kk++)
            accumulator +=
              a_pattern(row, kk) * b_pattern(kk, col);
          for (int kk = 0; kk < K1; kk++)
            accumulator +=
              a_pattern(row, kk) * b_pattern(kk, col);
          expected = accumulator;
          if (read_s32(
                C0 + row * c_row_bytes + col * 4
              ) != expected)
            $fatal(
              1,
              "PSUM bypass row=%0d col=%0d got=%0d expected=%0d",
              row, col,
              read_s32(
                C0 + row * c_row_bytes + col * 4
              ),
              expected
            );
        end
      end
      $display(
        "PSUM_BYPASS PASS zero_hold_gap=%0d hold_final_gap=%0d final_c_reads=%0d final_c_writes=%0d",
        hold_accept - zero_done,
        final_accept - hold_done,
        tracked_c_reads,
        tracked_c_writes
      );
    end
  endtask

  task automatic run_accum_case(
    input integer m,
    input integer n,
    input integer k,
    input integer a_base,
    input integer b_base,
    input integer c_base
  );
    longint signed accumulator;
    longint signed expected;
    longint unsigned elapsed;
    integer old_value;
    integer c_row_bytes;
    begin
      load_inputs(a_base, b_base, m, n, k);
      c_row_bytes = ((n + 1) / 2) * 8;
      for (int row = 0; row < m; row++)
        for (int col = 0; col < n; col++) begin
          old_value = row * 19 + col * 7 - 40;
          write_s32(
            c_base + row * c_row_bytes + col * 4,
            old_value
          );
        end
      build_desc(
        NPU_MATRIX_GEMM_ACCUM, a_base, b_base, c_base,
        m, n, k, 0
      );
      submit(elapsed);
      if (done_progress != m * n)
        $fatal(
          1, "GEMM_ACCUM progress=%0d expected=%0d",
          done_progress, m * n
        );
      for (int row = 0; row < m; row++) begin
        for (int col = 0; col < n; col++) begin
          accumulator = 0;
          for (int kk = 0; kk < k; kk++)
            accumulator +=
              a_pattern(row, kk) * b_pattern(kk, col);
          old_value = row * 19 + col * 7 - 40;
          expected = accumulator + old_value;
          if (read_s32(
                c_base + row * c_row_bytes + col * 4
              ) != expected)
            $fatal(
              1,
              "GEMM_ACCUM row=%0d col=%0d got=%0d expected=%0d",
              row, col,
              read_s32(
                c_base + row * c_row_bytes + col * 4
              ),
              expected
            );
        end
      end
      $display(
        "GEMM_ACCUM PASS cycles=%0d M=%0d N=%0d K=%0d",
        elapsed, m, n, k
      );
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    opcode = NPU_MATRIX_GEMM;
    command_id = 12'h123;
    desc = '0;
    track_c_access = 1'b0;
    tracked_c_first = 0;
    tracked_c_end = 0;
    for (int address = 0; address < MEM_BYTES; address++)
      l1.mem[address] = 8'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    run_gemm_case(
      2, 10, 17, 2,
      'h0100, 'h1000, 'h3000,
      "GEMM KT rollover and N tail"
    );
    run_accum_case(
      2, 9, 17,
      'h0100, 'h1000, 'h4000
    );
    run_gemm_case(
      4, 64, 64, 5,
      'h0100, 'h1000, 'h3000,
      "GEMM Transformer projection"
    );
    run_accum_case(
      4, 64, 64,
      'h0100, 'h1000, 'h4000
    );
    run_psum_bypass_case();

    $display("tb_npu_matrix_outer_engine PASS");
    $finish;
  end

endmodule
