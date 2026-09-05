module tb_npu_matrix_vector_engine;
  import npu_engine_pkg::*;

  logic clk;
  logic reset_n;

  logic matrix_task_valid;
  logic matrix_task_ready;
  logic [7:0] matrix_opcode;
  logic [11:0] matrix_command_id;
  logic [2047:0] matrix_desc;
  logic matrix_done_valid;
  logic matrix_done_ready;
  logic [11:0] matrix_done_command_id;
  logic [7:0] matrix_done_status;
  logic [47:0] matrix_done_fault_addr;
  logic [63:0] matrix_done_progress;

  logic vector_task_valid;
  logic vector_task_ready;
  logic [7:0] vector_opcode;
  logic [11:0] vector_command_id;
  logic [2047:0] vector_desc;
  logic vector_done_valid;
  logic vector_done_ready;
  logic [7:0] vector_done_status;
  logic [47:0] vector_done_fault_addr;
  logic [63:0] vector_done_progress;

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
  logic memory_req_ready;
  logic request_stall;

  logic panel_req_valid;
  logic panel_req_write;
  logic [1:0] panel_req_dtype;
  logic [19:0] panel_req_a_base;
  logic [19:0] panel_req_b_base;
  logic [19:0] panel_req_c_base;
  logic [14:0] panel_req_group;
  logic [2:0] panel_req_pair;
  logic [16*64-1:0] panel_req_wdata;
  logic panel_rsp_ready;

  logic [31:0] bypass_hit_count;
  logic [31:0] vector_l1_count;
  logic [3:0] l1_outstanding;
  logic [3:0] bypass_occupancy;
  logic protocol_error;
  logic [31:0] matrix_pe_grant_count;
  logic [31:0] vector_pe_grant_count;
  logic [31:0] matrix_pe_wait_cycle_count;
  logic [31:0] vector_pe_wait_cycle_count;
  logic [31:0] pe_conflict_cycle_count;
  logic [31:0] pe_idle_cycle_count;

  integer matrix_done_count;
  integer vector_done_count;
  logic [63:0] cycle_count;
  logic [7:0] matrix_last_status;
  logic [7:0] vector_last_status;
  logic [63:0] matrix_last_progress;
  logic [63:0] vector_last_progress;

  npu_matrix_vector_engine #(
    .L1_PORTS(1),
    .RESPONSE_TAG_DEPTH(8),
    .BYPASS_ENTRIES(8),
    .PE_ISSUE_INTERVAL(32)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .matrix_task_valid_i(matrix_task_valid),
    .matrix_task_ready_o(matrix_task_ready),
    .matrix_opcode_i(matrix_opcode),
    .matrix_command_id_i(matrix_command_id),
    .matrix_desc_i(matrix_desc),
    .matrix_done_valid_o(matrix_done_valid),
    .matrix_done_ready_i(matrix_done_ready),
    .matrix_done_command_id_o(matrix_done_command_id),
    .matrix_done_status_o(matrix_done_status),
    .matrix_done_fault_addr_o(matrix_done_fault_addr),
    .matrix_done_progress_o(matrix_done_progress),
    .vector_task_valid_i(vector_task_valid),
    .vector_task_ready_o(vector_task_ready),
    .vector_opcode_i(vector_opcode),
    .vector_command_id_i(vector_command_id),
    .vector_desc_i(vector_desc),
    .vector_done_valid_o(vector_done_valid),
    .vector_done_ready_i(vector_done_ready),
    .vector_done_status_o(vector_done_status),
    .vector_done_fault_addr_o(vector_done_fault_addr),
    .vector_done_progress_o(vector_done_progress),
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
    .panel_req_ready_i(1'b0),
    .panel_req_write_o(panel_req_write),
    .panel_req_dtype_o(panel_req_dtype),
    .panel_req_a_base_o(panel_req_a_base),
    .panel_req_b_base_o(panel_req_b_base),
    .panel_req_c_base_o(panel_req_c_base),
    .panel_req_group_o(panel_req_group),
    .panel_req_pair_o(panel_req_pair),
    .panel_req_wdata_o(panel_req_wdata),
    .panel_rsp_valid_i(1'b0),
    .panel_rsp_ready_o(panel_rsp_ready),
    .panel_rsp_rdata_i('0),
    .panel_rsp_status_i(3'd0),
    .protocol_error_clear_i(1'b0),
    .bypass_clear_i(1'b0),
    .external_write_valid_i(1'b0),
    .external_write_addr_i(20'd0),
    .external_write_byte_mask_i(8'd0),
    .external_write_hazard_valid_i(1'b0),
    .external_write_hazard_addr_i(20'd0),
    .external_write_hazard_all_i(1'b0),
    .bypass_hit_count_o(bypass_hit_count),
    .vector_l1_count_o(vector_l1_count),
    .l1_outstanding_o(l1_outstanding),
    .bypass_occupancy_o(bypass_occupancy),
    .protocol_error_o(protocol_error),
    .matrix_pe_grant_count_o(matrix_pe_grant_count),
    .vector_pe_grant_count_o(vector_pe_grant_count),
    .matrix_pe_wait_cycle_count_o(
      matrix_pe_wait_cycle_count
    ),
    .vector_pe_wait_cycle_count_o(
      vector_pe_wait_cycle_count
    ),
    .pe_conflict_cycle_count_o(pe_conflict_cycle_count),
    .pe_idle_cycle_count_o(pe_idle_cycle_count)
  );

  npu_single_beat_memory_model #(
    .ADDR_W(20),
    .MEM_BYTES(8192)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(l1_req_valid && !request_stall),
    .req_ready_o(memory_req_ready),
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

  assign l1_req_ready = memory_req_ready && !request_stall;

  wire unused_panel_outputs = ^{
    panel_req_valid, panel_req_write, panel_req_dtype,
    panel_req_a_base, panel_req_b_base, panel_req_c_base,
    panel_req_group, panel_req_pair, panel_req_wdata,
    panel_rsp_ready
  };

  always #5 clk = ~clk;

  initial begin : check_default_array_parameter_forwarding
    if (dut.GROUP_COUNT != 16)
      $fatal(1, "Default Matrix/Vector array dimensions are incorrect");
  end

  function automatic logic [2047:0] build_matrix_desc;
    logic [2047:0] value;
    begin
      value = '0;
      value[8'h00 * 8 +: 8] = 8'h01;
      value[8'h01 * 8 +: 8] = 8'h02;
      value[8'h02 * 8 +: 16] = 16'd256;
      value[8'h08 * 8 +: 64] = 64'h100;
      value[8'h10 * 8 +: 64] = 64'h200;
      value[8'h20 * 8 +: 64] = 64'h300;
      value[8'h38 * 8 +: 32] = 32'h0000_00a5;
      value[8'h40 * 8 +: 32] = 32'd1;
      value[8'h44 * 8 +: 32] = 32'd2;
      value[8'h48 * 8 +: 32] = 32'd16;
      value[8'h4c * 8 +: 32] = 32'd1;
      value[8'h50 * 8 +: 32] = 32'd1;
      value[8'h54 * 8 +: 32] = 32'd2;
      value[8'h58 * 8 +: 32] = 32'd16;
      value[8'h5c * 8 +: 32] = 32'd0;
      value[8'h60 * 8 +: 32] = 32'd16;
      value[8'h64 * 8 +: 32] = 32'd2;
      value[8'h68 * 8 +: 32] = 32'd8;
      value[8'h70 * 8 +: 64] = 64'd16;
      value[8'h78 * 8 +: 64] = 64'd32;
      value[8'h80 * 8 +: 64] = 64'd8;
      value[8'h90 * 8 +: 8] = 8'd0;
      value[8'h91 * 8 +: 8] = 8'd0;
      value[8'h92 * 8 +: 8] = 8'd4;
      build_matrix_desc = value;
    end
  endfunction

  function automatic logic [2047:0] build_vector_mul_desc;
    logic [2047:0] value;
    begin
      value = '0;
      value[8'h00 * 8 +: 8] = 8'h01;
      value[8'h01 * 8 +: 8] = 8'h03;
      value[8'h02 * 8 +: 16] = 16'd192;
      value[8'h08 * 8 +: 64] = 64'h500;
      value[8'h10 * 8 +: 64] = 64'h600;
      value[8'h20 * 8 +: 64] = 64'h700;
      value[8'h38 * 8 +: 32] = 32'h0000_00a5;
      value[8'h40 * 8 +: 32] = 32'd1;
      value[8'h44 * 8 +: 32] = 32'd64;
      value[8'h48 * 8 +: 32] = 32'd64;
      value[8'h50 * 8 +: 32] = 32'd1;
      value[8'h54 * 8 +: 32] = 32'd64;
      value[8'h58 * 8 +: 32] = 32'd1;
      value[8'h5c * 8 +: 32] = 32'd64;
      value[8'h68 * 8 +: 32] = 32'd4;
      value[8'h6c * 8 +: 32] = 32'd256;
      build_vector_mul_desc = value;
    end
  endfunction

  function automatic logic [2047:0] build_vector_add_desc;
    logic [2047:0] value;
    begin
      value = '0;
      value[8'h00 * 8 +: 8] = 8'h01;
      value[8'h01 * 8 +: 8] = 8'h03;
      value[8'h02 * 8 +: 16] = 16'd192;
      value[8'h08 * 8 +: 64] = 64'h300;
      value[8'h10 * 8 +: 64] = 64'h400;
      value[8'h20 * 8 +: 64] = 64'h480;
      value[8'h38 * 8 +: 32] = 32'h0000_00aa;
      value[8'h40 * 8 +: 32] = 32'd1;
      value[8'h44 * 8 +: 32] = 32'd2;
      value[8'h48 * 8 +: 32] = 32'd2;
      value[8'h50 * 8 +: 32] = 32'd4;
      value[8'h54 * 8 +: 32] = 32'd8;
      value[8'h58 * 8 +: 32] = 32'd4;
      value[8'h5c * 8 +: 32] = 32'd8;
      value[8'h68 * 8 +: 32] = 32'd4;
      value[8'h6c * 8 +: 32] = 32'd8;
      build_vector_add_desc = value;
    end
  endfunction

  function automatic logic [2047:0] build_vector_int4_mul_desc;
    logic [2047:0] value;
    begin
      value = '0;
      value[8'h00 * 8 +: 8] = 8'h01;
      value[8'h01 * 8 +: 8] = 8'h03;
      value[8'h02 * 8 +: 16] = 16'd192;
      value[8'h08 * 8 +: 64] = 64'h900;
      value[8'h10 * 8 +: 64] = 64'h920;
      value[8'h20 * 8 +: 64] = 64'h940;
      value[8'h38 * 8 +: 32] = 32'h0000_00a0;
      value[8'h40 * 8 +: 32] = 32'd1;
      value[8'h44 * 8 +: 32] = 32'd16;
      value[8'h48 * 8 +: 32] = 32'd16;
      value[8'h50 * 8 +: 32] = 32'd1;
      value[8'h54 * 8 +: 32] = 32'd8;
      value[8'h58 * 8 +: 32] = 32'd1;
      value[8'h5c * 8 +: 32] = 32'd8;
      value[8'h68 * 8 +: 32] = 32'd4;
      value[8'h6c * 8 +: 32] = 32'd64;
      build_vector_int4_mul_desc = value;
    end
  endfunction

  function automatic logic signed [31:0] read_i32(
    input integer address
  );
    return $signed({
      l1.mem[address + 3],
      l1.mem[address + 2],
      l1.mem[address + 1],
      l1.mem[address]
    });
  endfunction

  task automatic write_i32(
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

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_count <= 64'd0;
      matrix_done_count <= 0;
      vector_done_count <= 0;
      matrix_last_status <= NPU_STATUS_SUCCESS;
      vector_last_status <= NPU_STATUS_SUCCESS;
      matrix_last_progress <= 64'd0;
      vector_last_progress <= 64'd0;
    end else begin
      cycle_count <= cycle_count + 1'b1;
      if (matrix_done_valid && matrix_done_ready) begin
        if (matrix_done_command_id != 12'h101)
          $fatal(
            1,
            "unexpected Matrix completion command_id=%03h",
            matrix_done_command_id
          );
        matrix_done_count <= matrix_done_count + 1;
        matrix_last_status <= matrix_done_status;
        matrix_last_progress <= matrix_done_progress;
      end
      if (vector_done_valid && vector_done_ready) begin
        vector_done_count <= vector_done_count + 1;
        vector_last_status <= vector_done_status;
        vector_last_progress <= vector_done_progress;
      end
    end
  end

  initial begin : run_test
    integer timeout;
    logic [31:0] bypass_hits_before;
    logic [63:0] concurrent_start_cycle;
    logic [63:0] concurrent_elapsed_cycles;

    clk = 1'b0;
    reset_n = 1'b0;
    matrix_task_valid = 1'b0;
    vector_task_valid = 1'b0;
    matrix_done_ready = 1'b1;
    vector_done_ready = 1'b1;
    matrix_opcode = NPU_MATRIX_GEMM;
    vector_opcode = NPU_VECTOR_MUL;
    matrix_command_id = 12'h101;
    vector_command_id = 12'h201;
    matrix_desc = build_matrix_desc();
    vector_desc = build_vector_mul_desc();
    request_stall = 1'b0;

    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    for (integer address = 0; address < 8192; address++)
      l1.mem[address] = 8'd0;
    for (integer index = 0; index < 16; index++) begin
      l1.mem['h100 + index] = 8'd1;
      l1.mem['h200 + index * 2] = 8'd1;
      l1.mem['h201 + index * 2] = 8'd2;
    end
    for (integer index = 0; index < 64; index++) begin
      l1.mem['h500 + index] = 8'(index - 31);
      l1.mem['h600 + index] = 8'(index + 1);
    end
    write_i32('h400, 32'sd3);
    write_i32('h404, 32'sd4);

    timeout = 0;
    while (
      (!matrix_task_ready || !vector_task_ready) &&
      timeout < 100
    ) begin
      @(posedge clk);
      timeout++;
    end
    if (!matrix_task_ready || !vector_task_ready)
      $fatal(1, "both controllers were not ready together");

    @(negedge clk);
    concurrent_start_cycle = cycle_count;
    matrix_task_valid = 1'b1;
    vector_task_valid = 1'b1;
    @(negedge clk);
    matrix_task_valid = 1'b0;
    vector_task_valid = 1'b0;

    /*
     * Stop the first Matrix output write after it has entered the new request
     * FIFO but before the real L1 accepts it.  A queued write must not create
     * a bypass entry or a hit before its successful response is returned.
     */
    timeout = 0;
    while (
      !(
        l1_req_valid &&
        l1_req_write &&
        l1_req_addr[19:3] == 17'(20'h00300 >> 3)
      ) &&
      timeout < 20000
    ) begin
      @(negedge clk);
      timeout++;
    end
    if (timeout == 20000)
      $fatal(1, "Matrix output write did not reach the request FIFO");
    request_stall = 1'b1;
    bypass_hits_before = bypass_hit_count;
    repeat (4) begin
      @(posedge clk);
      if (bypass_occupancy != 0)
        $fatal(1, "queued Matrix write created an early bypass entry");
      if (bypass_hit_count != bypass_hits_before)
        $fatal(1, "queued Matrix write created an early bypass hit");
    end
    @(negedge clk);
    request_stall = 1'b0;

    timeout = 0;
    while (
      (matrix_done_count < 1 || vector_done_count < 1) &&
      timeout < 20000
    ) begin
      @(posedge clk);
      timeout++;
    end
    if (matrix_done_count != 1 || vector_done_count != 1)
      $fatal(
        1,
        "completion timeout Matrix=%0d Vector=%0d",
        matrix_done_count,
        vector_done_count
      );
    concurrent_elapsed_cycles = cycle_count - concurrent_start_cycle;
    if (
      matrix_last_status != NPU_STATUS_SUCCESS ||
      vector_last_status != NPU_STATUS_SUCCESS
    )
      $fatal(
        1,
        "completion status Matrix=%02x Vector=%02x",
        matrix_last_status,
        vector_last_status
      );
    if (matrix_last_progress != 2 || vector_last_progress != 64)
      $fatal(
        1,
        "completion progress Matrix=%0d Vector=%0d",
        matrix_last_progress,
        vector_last_progress
      );
    if (
      matrix_done_fault_addr != 0 ||
      vector_done_fault_addr != 0
    )
      $fatal(1, "unexpected task fault address");
    if (matrix_pe_grant_count == 0 || vector_pe_grant_count == 0)
      $fatal(
        1,
        "Matrix unified array or Vector multiplier was not used M=%0d V=%0d",
        matrix_pe_grant_count,
        vector_pe_grant_count
      );
    if (pe_conflict_cycle_count != 0)
      $fatal(
        1,
        "independent Matrix/Vector compute paths reported a false conflict: %0d",
        pe_conflict_cycle_count
      );
    if (matrix_pe_wait_cycle_count != 0)
      $fatal(
        1,
        "unified Matrix array reported a false request wait M=%0d V=%0d",
        matrix_pe_wait_cycle_count,
        vector_pe_wait_cycle_count
      );
    if (read_i32('h300) != 16 || read_i32('h304) != 32)
      $fatal(
        1,
        "Matrix result mismatch got %0d %0d",
        read_i32('h300),
        read_i32('h304)
      );
    if (bypass_occupancy == 0)
      $fatal(1, "Matrix output was not retained for Vector");

    bypass_hits_before = bypass_hit_count;
    vector_opcode = NPU_VECTOR_ADD;
    vector_command_id = 12'h202;
    vector_desc = build_vector_add_desc();
    timeout = 0;
    while (!vector_task_ready && timeout < 100) begin
      @(posedge clk);
      timeout++;
    end
    if (!vector_task_ready)
      $fatal(1, "Vector controller did not return ready");
    @(negedge clk);
    vector_task_valid = 1'b1;
    @(negedge clk);
    vector_task_valid = 1'b0;

    timeout = 0;
    while (vector_done_count < 2 && timeout < 2000) begin
      @(posedge clk);
      timeout++;
    end
    if (vector_done_count != 2)
      $fatal(1, "Vector bypass consumer completion timeout");
    if (vector_last_status != NPU_STATUS_SUCCESS)
      $fatal(1, "Vector bypass consumer status %02x",
             vector_last_status);
    if (vector_last_progress != 2)
      $fatal(1, "Vector bypass consumer progress %0d",
             vector_last_progress);
    if (bypass_hit_count <= bypass_hits_before)
      $fatal(
        1,
        "Vector did not use Matrix bypass before=%0d after=%0d",
        bypass_hits_before,
        bypass_hit_count
      );
    if (read_i32('h480) != 19 || read_i32('h484) != 36)
      $fatal(
        1,
        "Vector bypass result mismatch got %0d %0d",
        read_i32('h480),
        read_i32('h484)
      );

    // Exercise the complete Vector -> arbiter -> shared PE -> Vector return
    // route with sixteen packed signed INT4 products in one PE request.
    for (integer lane = 0; lane < 16; lane++) begin
      if (lane[0]) begin
        l1.mem['h900 + lane / 2][7:4] = 4'(lane - 8);
        l1.mem['h920 + lane / 2][7:4] = 4'((lane % 5) - 2);
      end else begin
        l1.mem['h900 + lane / 2][3:0] = 4'(lane - 8);
        l1.mem['h920 + lane / 2][3:0] = 4'((lane % 5) - 2);
      end
    end
    vector_opcode = NPU_VECTOR_MUL;
    vector_command_id = 12'h203;
    vector_desc = build_vector_int4_mul_desc();
    timeout = 0;
    while (!vector_task_ready && timeout < 100) begin
      @(posedge clk);
      timeout++;
    end
    if (!vector_task_ready)
      $fatal(1, "Packed INT4 Vector controller did not return ready");
    @(negedge clk);
    vector_task_valid = 1'b1;
    @(negedge clk);
    vector_task_valid = 1'b0;
    timeout = 0;
    while (vector_done_count < 3 && timeout < 2000) begin
      @(posedge clk);
      timeout++;
    end
    if (vector_done_count != 3 ||
        vector_last_status != NPU_STATUS_SUCCESS ||
        vector_last_progress != 16)
      $fatal(1, "Packed INT4 Vector context completion mismatch");
    for (integer lane = 0; lane < 16; lane++) begin
      if (read_i32('h940 + lane * 4) !=
          (lane - 8) * ((lane % 5) - 2))
        $fatal(1, "Packed INT4 Vector context lane %0d mismatch", lane);
    end
    if (protocol_error)
      $fatal(1, "merged memory path protocol error");
    if (l1_outstanding != 0)
      $fatal(1, "L1 responses remain outstanding: %0d",
             l1_outstanding);
    if (vector_l1_count == 0 || pe_idle_cycle_count == 0)
      $fatal(
        1,
        "performance counters were not active L1=%0d idle=%0d",
        vector_l1_count,
        pe_idle_cycle_count
      );

    $display(
      "MV_ENGINE_CONCURRENT cycles=%0d grants=%0d/%0d conflicts=%0d matrix_wait=%0d vector_wait=%0d",
      concurrent_elapsed_cycles,
      matrix_pe_grant_count,
      vector_pe_grant_count,
      pe_conflict_cycle_count,
      matrix_pe_wait_cycle_count,
      vector_pe_wait_cycle_count
    );
    $display(
      "MV engine PASS independent_grants=%0d/%0d conflicts=%0d bypass=%0d",
      matrix_pe_grant_count,
      vector_pe_grant_count,
      pe_conflict_cycle_count,
      bypass_hit_count
    );
    $finish;
  end

  initial begin
    #5ms;
    $fatal(1, "tb_npu_matrix_vector_engine global timeout");
  end

endmodule
