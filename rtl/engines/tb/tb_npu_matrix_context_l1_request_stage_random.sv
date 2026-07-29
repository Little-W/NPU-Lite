`timescale 1ns/1ps

module tb_npu_matrix_context_l1_request_stage_random;

  localparam int REQUESTS_PER_CONTEXT = 64;
  localparam int TOTAL_REQUESTS = REQUESTS_PER_CONTEXT * 2;

  logic clk;
  logic reset_n;

  logic c0_req_valid;
  logic c0_req_ready;
  logic c0_req_write;
  logic [19:0] c0_req_addr;
  logic [63:0] c0_req_wdata;
  logic [7:0] c0_req_wstrb;
  logic c0_rsp_valid;
  logic c0_rsp_ready;
  logic [63:0] c0_rsp_rdata;
  logic [2:0] c0_rsp_status;

  logic c1_req_valid;
  logic c1_req_ready;
  logic c1_req_write;
  logic [19:0] c1_req_addr;
  logic [63:0] c1_req_wdata;
  logic [7:0] c1_req_wstrb;
  logic c1_rsp_valid;
  logic c1_rsp_ready;
  logic [63:0] c1_rsp_rdata;
  logic [2:0] c1_rsp_status;

  logic c0_issue_valid;
  logic c0_issue_write;
  logic c0_issue_accept;
  logic c1_issue_valid;
  logic c1_issue_write;
  logic c1_issue_accept;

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
  logic [3:0] outstanding;
  logic protocol_error;
  logic pending_write_hazard;

  logic response_owner [0:TOTAL_REQUESTS-1];
  logic [63:0] response_data [0:TOTAL_REQUESTS-1];
  integer response_head;
  integer response_tail;
  integer source_count [0:1];
  integer issue_count [0:1];
  integer response_count [0:1];
  logic producer_done [0:1];

  logic [15:0] request_lfsr;
  logic [15:0] response_lfsr;
  logic [15:0] consumer_lfsr;
  logic [4:0] warmup_count;
  logic response_gate;

  logic stalled_request_q;
  logic stalled_request_write_q;
  logic [19:0] stalled_request_addr_q;
  logic [63:0] stalled_request_wdata_q;
  logic [7:0] stalled_request_wstrb_q;
  logic saw_request_stall;
  logic saw_response_stall;
  logic saw_both_buffered;
  logic saw_full_pop [0:1];
  logic saw_owner_switch;
  logic previous_owner_valid_q;
  logic previous_owner_q;

  function automatic logic request_write_value(
    input integer context_id,
    input integer request_index
  );
    return ((request_index + context_id) % 3) != 0;
  endfunction

  function automatic logic [19:0] request_addr_value(
    input integer context_id,
    input integer request_index
  );
    return 20'((context_id * 2048) + (request_index * 8));
  endfunction

  function automatic logic [63:0] request_data_value(
    input integer context_id,
    input integer request_index
  );
    return {
      8'hc0 | 8'(context_id),
      8'h3c,
      16'(request_index),
      16'((request_index * 17) ^ (context_id * 16'h55aa)),
      16'h5aa5 ^ 16'(request_index)
    };
  endfunction

  function automatic logic [7:0] request_strobe_value(
    input integer context_id,
    input integer request_index
  );
    return request_write_value(context_id, request_index) ?
      8'hff : 8'h00;
  endfunction

  npu_matrix_context_l1_request_stage #(
    .REQUEST_DEPTH(2),
    .OWNER_DEPTH(8)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .protocol_error_clear_i(1'b0),
    .context0_req_valid_i(c0_req_valid),
    .context0_req_ready_o(c0_req_ready),
    .context0_req_write_i(c0_req_write),
    .context0_req_addr_i(c0_req_addr),
    .context0_req_wdata_i(c0_req_wdata),
    .context0_req_wstrb_i(c0_req_wstrb),
    .context0_rsp_valid_o(c0_rsp_valid),
    .context0_rsp_ready_i(c0_rsp_ready),
    .context0_rsp_rdata_o(c0_rsp_rdata),
    .context0_rsp_status_o(c0_rsp_status),
    .context1_req_valid_i(c1_req_valid),
    .context1_req_ready_o(c1_req_ready),
    .context1_req_write_i(c1_req_write),
    .context1_req_addr_i(c1_req_addr),
    .context1_req_wdata_i(c1_req_wdata),
    .context1_req_wstrb_i(c1_req_wstrb),
    .context1_rsp_valid_o(c1_rsp_valid),
    .context1_rsp_ready_i(c1_rsp_ready),
    .context1_rsp_rdata_o(c1_rsp_rdata),
    .context1_rsp_status_o(c1_rsp_status),
    .context0_issue_valid_o(c0_issue_valid),
    .context0_issue_write_o(c0_issue_write),
    .context0_issue_accept_o(c0_issue_accept),
    .context1_issue_valid_o(c1_issue_valid),
    .context1_issue_write_o(c1_issue_write),
    .context1_issue_accept_o(c1_issue_accept),
    .pending_write_query_valid_i(1'b0),
    .pending_write_query_addr_i(20'd0),
    .pending_write_hazard_o(pending_write_hazard),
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
    .outstanding_o(outstanding),
    .protocol_error_o(protocol_error)
  );

  assign l1_req_ready =
    warmup_count >= 8 &&
    (request_lfsr[0] || request_lfsr[3]);
  assign response_gate =
    response_lfsr[0] || response_lfsr[2];
  assign l1_rsp_valid =
    response_head < response_tail && response_gate;
  assign l1_rsp_rdata =
    response_head < response_tail ?
      response_data[response_head] : 64'd0;
  assign l1_rsp_status = 3'd0;

  initial clk = 1'b0;
  always #5 clk = ~clk;

  always @(negedge clk or negedge reset_n) begin
    if (!reset_n) begin
      request_lfsr <= 16'h4d35;
      response_lfsr <= 16'ha671;
      consumer_lfsr <= 16'h39e5;
      warmup_count <= 5'd0;
      c0_rsp_ready <= 1'b0;
      c1_rsp_ready <= 1'b0;
    end else begin
      request_lfsr <= {
        request_lfsr[14:0],
        request_lfsr[15] ^ request_lfsr[13] ^
        request_lfsr[12] ^ request_lfsr[10]
      };
      response_lfsr <= {
        response_lfsr[14:0],
        response_lfsr[15] ^ response_lfsr[14] ^
        response_lfsr[12] ^ response_lfsr[3]
      };
      consumer_lfsr <= {
        consumer_lfsr[14:0],
        consumer_lfsr[15] ^ consumer_lfsr[13] ^
        consumer_lfsr[12] ^ consumer_lfsr[10]
      };
      if (warmup_count < 5'h1f)
        warmup_count <= warmup_count + 1'b1;
      c0_rsp_ready <= consumer_lfsr[0] || consumer_lfsr[5];
      c1_rsp_ready <= consumer_lfsr[1] || consumer_lfsr[7];
    end
  end

  task automatic drive_context0;
    integer request_index;
    integer gap_count;
    begin
      c0_req_valid = 1'b0;
      wait (reset_n);
      for (
        request_index = 0;
        request_index < REQUESTS_PER_CONTEXT;
        request_index++
      ) begin
        gap_count =
          request_index < 4 ? 0 :
          ((request_index * 5 + 1) % 4);
        repeat (gap_count) @(negedge clk);
        c0_req_write =
          request_write_value(0, request_index);
        c0_req_addr =
          request_addr_value(0, request_index);
        c0_req_wdata =
          request_data_value(0, request_index);
        c0_req_wstrb =
          request_strobe_value(0, request_index);
        c0_req_valid = 1'b1;
        do @(posedge clk); while (!c0_req_ready);
        @(negedge clk);
        c0_req_valid = 1'b0;
      end
      producer_done[0] = 1'b1;
    end
  endtask

  task automatic drive_context1;
    integer request_index;
    integer gap_count;
    begin
      c1_req_valid = 1'b0;
      wait (reset_n);
      for (
        request_index = 0;
        request_index < REQUESTS_PER_CONTEXT;
        request_index++
      ) begin
        gap_count =
          request_index < 4 ? 0 :
          ((request_index * 7 + 2) % 5);
        repeat (gap_count) @(negedge clk);
        c1_req_write =
          request_write_value(1, request_index);
        c1_req_addr =
          request_addr_value(1, request_index);
        c1_req_wdata =
          request_data_value(1, request_index);
        c1_req_wstrb =
          request_strobe_value(1, request_index);
        c1_req_valid = 1'b1;
        do @(posedge clk); while (!c1_req_ready);
        @(negedge clk);
        c1_req_valid = 1'b0;
      end
      producer_done[1] = 1'b1;
    end
  endtask

  always @(posedge clk or negedge reset_n) begin : monitor
    integer owner;
    integer request_index;
    integer response_owner_value;

    if (!reset_n) begin
      source_count[0] <= 0;
      source_count[1] <= 0;
      issue_count[0] <= 0;
      issue_count[1] <= 0;
      response_count[0] <= 0;
      response_count[1] <= 0;
      response_head <= 0;
      response_tail <= 0;
      stalled_request_q <= 1'b0;
      stalled_request_write_q <= 1'b0;
      stalled_request_addr_q <= 20'd0;
      stalled_request_wdata_q <= 64'd0;
      stalled_request_wstrb_q <= 8'd0;
      saw_request_stall <= 1'b0;
      saw_response_stall <= 1'b0;
      saw_both_buffered <= 1'b0;
      saw_full_pop[0] <= 1'b0;
      saw_full_pop[1] <= 1'b0;
      saw_owner_switch <= 1'b0;
      previous_owner_valid_q <= 1'b0;
      previous_owner_q <= 1'b0;
    end else begin
      if (
        c0_req_ready !==
          (dut.u_context0_buffer.count_q < 2)
      )
        $fatal(1, "context0 ready does not match local occupancy");
      if (
        c1_req_ready !==
          (dut.u_context1_buffer.count_q < 2)
      )
        $fatal(1, "context1 ready does not match local occupancy");

      if (
        dut.u_context0_buffer.count_q == 2 &&
        dut.buffered_req_valid[0] &&
        dut.buffered_req_ready[0]
      ) begin
        saw_full_pop[0] <= 1'b1;
        if (c0_req_ready)
          $fatal(1, "context0 exposed a same-cycle full FIFO pop");
      end
      if (
        dut.u_context1_buffer.count_q == 2 &&
        dut.buffered_req_valid[1] &&
        dut.buffered_req_ready[1]
      ) begin
        saw_full_pop[1] <= 1'b1;
        if (c1_req_ready)
          $fatal(1, "context1 exposed a same-cycle full FIFO pop");
      end

      if (stalled_request_q) begin
        if (
          !l1_req_valid ||
          l1_req_write !== stalled_request_write_q ||
          l1_req_addr !== stalled_request_addr_q ||
          l1_req_wdata !== stalled_request_wdata_q ||
          l1_req_wstrb !== stalled_request_wstrb_q
        )
          $fatal(
            1,
            "L1 request changed while stalled old=%0b/%h/%h/%h new=%0b/%h/%h/%h valid=%0b ready=%0b",
            stalled_request_write_q,
            stalled_request_addr_q,
            stalled_request_wdata_q,
            stalled_request_wstrb_q,
            l1_req_write,
            l1_req_addr,
            l1_req_wdata,
            l1_req_wstrb,
            l1_req_valid,
            l1_req_ready
          );
      end
      stalled_request_q <= l1_req_valid && !l1_req_ready;
      if (l1_req_valid && !l1_req_ready) begin
        stalled_request_write_q <= l1_req_write;
        stalled_request_addr_q <= l1_req_addr;
        stalled_request_wdata_q <= l1_req_wdata;
        stalled_request_wstrb_q <= l1_req_wstrb;
        saw_request_stall <= 1'b1;
      end

      if (
        (response_head < response_tail && !response_gate) ||
        (l1_rsp_valid && !l1_rsp_ready)
      )
        saw_response_stall <= 1'b1;
      if (c0_issue_valid && c1_issue_valid)
        saw_both_buffered <= 1'b1;

      if (c0_req_valid && c0_req_ready)
        source_count[0] <= source_count[0] + 1;
      if (c1_req_valid && c1_req_ready)
        source_count[1] <= source_count[1] + 1;

      if (l1_req_valid && l1_req_ready) begin
        owner = l1_req_addr[11] ? 1 : 0;
        request_index = issue_count[owner];
        if (request_index >= REQUESTS_PER_CONTEXT)
          $fatal(1, "context%0d issued too many requests", owner);
        if (
          l1_req_write !==
            request_write_value(owner, request_index) ||
          l1_req_addr !==
            request_addr_value(owner, request_index) ||
          l1_req_wdata !==
            request_data_value(owner, request_index) ||
          l1_req_wstrb !==
            request_strobe_value(owner, request_index)
        )
          $fatal(
            1,
            "context%0d request %0d mismatch",
            owner,
            request_index
          );
        response_owner[response_tail] <= 1'(owner);
        response_data[response_tail] <=
          {32'hface_cafe, 31'(response_tail), 1'(owner)};
        response_tail <= response_tail + 1;
        issue_count[owner] <= request_index + 1;
        if (
          previous_owner_valid_q &&
          previous_owner_q != 1'(owner)
        )
          saw_owner_switch <= 1'b1;
        previous_owner_valid_q <= 1'b1;
        previous_owner_q <= 1'(owner);
      end

      if (l1_rsp_valid) begin
        response_owner_value =
          response_owner[response_head] ? 1 : 0;
        if (response_owner_value == 0) begin
          if (!c0_rsp_valid || c1_rsp_valid)
            $fatal(1, "response was not routed to context0");
          if (
            c0_rsp_rdata !== response_data[response_head] ||
            c0_rsp_status != 0
          )
            $fatal(1, "context0 response mismatch");
        end else begin
          if (!c1_rsp_valid || c0_rsp_valid)
            $fatal(1, "response was not routed to context1");
          if (
            c1_rsp_rdata !== response_data[response_head] ||
            c1_rsp_status != 0
          )
            $fatal(1, "context1 response mismatch");
        end
        if (l1_rsp_ready) begin
          response_count[response_owner_value] <=
            response_count[response_owner_value] + 1;
          response_head <= response_head + 1;
        end
      end

      if (protocol_error)
        $fatal(1, "request stage reported a protocol error");
    end
  end

  initial begin : run_test
    integer timeout;

    reset_n = 1'b0;
    c0_req_valid = 1'b0;
    c0_req_write = 1'b0;
    c0_req_addr = 20'd0;
    c0_req_wdata = 64'd0;
    c0_req_wstrb = 8'd0;
    c1_req_valid = 1'b0;
    c1_req_write = 1'b0;
    c1_req_addr = 20'd0;
    c1_req_wdata = 64'd0;
    c1_req_wstrb = 8'd0;
    producer_done[0] = 1'b0;
    producer_done[1] = 1'b0;

    repeat (5) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;

    fork
      drive_context0();
      drive_context1();
    join_none

    timeout = 0;
    while (
      (
        !producer_done[0] ||
        !producer_done[1] ||
        response_head != TOTAL_REQUESTS
      ) &&
      timeout < 100000
    ) begin
      @(posedge clk);
      timeout++;
    end

    if (
      !producer_done[0] ||
      !producer_done[1] ||
      response_head != TOTAL_REQUESTS
    )
      $fatal(
        1,
        "random test timeout source=%0d/%0d issue=%0d/%0d response=%0d",
        source_count[0],
        source_count[1],
        issue_count[0],
        issue_count[1],
        response_head
      );
    if (
      source_count[0] != REQUESTS_PER_CONTEXT ||
      source_count[1] != REQUESTS_PER_CONTEXT ||
      issue_count[0] != REQUESTS_PER_CONTEXT ||
      issue_count[1] != REQUESTS_PER_CONTEXT ||
      response_count[0] != REQUESTS_PER_CONTEXT ||
      response_count[1] != REQUESTS_PER_CONTEXT
    )
      $fatal(1, "random request or response count mismatch");
    if (
      !saw_request_stall ||
      !saw_response_stall ||
      !saw_both_buffered ||
      !saw_full_pop[0] ||
      !saw_full_pop[1] ||
      !saw_owner_switch
    )
      $fatal(
        1,
        "coverage missing req/rsp/both/full0/full1/switch=%0b/%0b/%0b/%0b/%0b/%0b",
        saw_request_stall,
        saw_response_stall,
        saw_both_buffered,
        saw_full_pop[0],
        saw_full_pop[1],
        saw_owner_switch
      );
    if (
      outstanding != 0 ||
      dut.u_context0_buffer.count_q != 0 ||
      dut.u_context1_buffer.count_q != 0
    )
      $fatal(1, "request stage did not drain");

    $display(
      "MATRIX_CONTEXT_L1_REQUEST_STAGE_RANDOM_PASS requests=%0d responses=%0d",
      issue_count[0] + issue_count[1],
      response_head
    );
    $finish;
  end

  wire unused_issue_observability = ^{
    c0_issue_write,
    c0_issue_accept,
    c1_issue_write,
    c1_issue_accept,
    pending_write_hazard
  };

  initial begin
    #2ms;
    $fatal(
      1,
      "tb_npu_matrix_context_l1_request_stage_random timeout"
    );
  end

endmodule
