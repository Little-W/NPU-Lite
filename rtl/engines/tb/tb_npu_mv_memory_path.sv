`timescale 1ns/1ps

module tb_npu_mv_memory_path;

  logic clk_i;
  logic reset_n;
  logic protocol_error_clear_i;

  logic matrix_req_valid_i;
  logic matrix_req_ready_o;
  logic matrix_req_write_i;
  logic [19:0] matrix_req_addr_i;
  logic [63:0] matrix_req_wdata_i;
  logic [7:0] matrix_req_wstrb_i;
  logic matrix_pending_write_hazard_i;
  logic matrix_rsp_valid_o;
  logic matrix_rsp_ready_i;
  logic [63:0] matrix_rsp_rdata_o;
  logic [2:0] matrix_rsp_status_o;

  logic vector_req_valid_i;
  logic vector_req_ready_o;
  logic vector_req_write_i;
  logic [19:0] vector_req_addr_i;
  logic [63:0] vector_req_wdata_i;
  logic [7:0] vector_req_wstrb_i;
  logic vector_rsp_valid_o;
  logic vector_rsp_ready_i;
  logic [63:0] vector_rsp_rdata_o;
  logic [2:0] vector_rsp_status_o;

  logic l1_req_valid_o;
  logic l1_req_ready_i;
  logic l1_req_write_o;
  logic [19:0] l1_req_addr_o;
  logic [63:0] l1_req_wdata_o;
  logic [7:0] l1_req_wstrb_o;
  logic l1_rsp_valid_i;
  logic l1_rsp_ready_o;
  logic [63:0] l1_rsp_rdata_i;
  logic [2:0] l1_rsp_status_i;

  logic bypass_clear_i;
  logic external_write_valid_i;
  logic [19:0] external_write_addr_i;
  logic [7:0] external_write_byte_mask_i;
  logic external_write_hazard_valid_i;
  logic [19:0] external_write_hazard_addr_i;
  logic external_write_hazard_all_i;
  logic [31:0] bypass_hit_count_o;
  logic [31:0] vector_l1_count_o;
  logic [1:0] outstanding_o;
  logic [2:0] bypass_occupancy_o;
  logic protocol_error_o;

  int l1_request_count;

  npu_mv_memory_path #(
    .L1_PORTS(1),
    .RESPONSE_TAG_DEPTH(2),
    .BYPASS_ENTRIES(4)
  ) dut (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .matrix_req_valid_i(matrix_req_valid_i),
    .matrix_req_ready_o(matrix_req_ready_o),
    .matrix_req_write_i(matrix_req_write_i),
    .matrix_req_addr_i(matrix_req_addr_i),
    .matrix_req_wdata_i(matrix_req_wdata_i),
    .matrix_req_wstrb_i(matrix_req_wstrb_i),
    .matrix_pending_write_hazard_i(
      matrix_pending_write_hazard_i
    ),
    .matrix_rsp_valid_o(matrix_rsp_valid_o),
    .matrix_rsp_ready_i(matrix_rsp_ready_i),
    .matrix_rsp_rdata_o(matrix_rsp_rdata_o),
    .matrix_rsp_status_o(matrix_rsp_status_o),
    .vector_req_valid_i(vector_req_valid_i),
    .vector_req_ready_o(vector_req_ready_o),
    .vector_req_write_i(vector_req_write_i),
    .vector_req_addr_i(vector_req_addr_i),
    .vector_req_wdata_i(vector_req_wdata_i),
    .vector_req_wstrb_i(vector_req_wstrb_i),
    .vector_rsp_valid_o(vector_rsp_valid_o),
    .vector_rsp_ready_i(vector_rsp_ready_i),
    .vector_rsp_rdata_o(vector_rsp_rdata_o),
    .vector_rsp_status_o(vector_rsp_status_o),
    .l1_req_valid_o(l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i),
    .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .bypass_clear_i(bypass_clear_i),
    .external_write_valid_i(external_write_valid_i),
    .external_write_addr_i(external_write_addr_i),
    .external_write_byte_mask_i(external_write_byte_mask_i),
    .external_write_hazard_valid_i(
      external_write_hazard_valid_i
    ),
    .external_write_hazard_addr_i(
      external_write_hazard_addr_i
    ),
    .external_write_hazard_all_i(external_write_hazard_all_i),
    .bypass_hit_count_o(bypass_hit_count_o),
    .vector_l1_count_o(vector_l1_count_o),
    .outstanding_o(outstanding_o),
    .bypass_occupancy_o(bypass_occupancy_o),
    .protocol_error_o(protocol_error_o)
  );

  initial clk_i = 1'b0;
  always #5 clk_i = ~clk_i;

  always_ff @(posedge clk_i) begin
    if (!reset_n)
      l1_request_count <= 0;
    else if (l1_req_valid_o && l1_req_ready_i)
      l1_request_count <= l1_request_count + 1;
  end

  task automatic issue_matrix_request(
    input logic write,
    input logic [19:0] addr,
    input logic [63:0] data,
    input logic [7:0] strb
  );
    begin
      @(negedge clk_i);
      matrix_req_valid_i = 1'b1;
      matrix_req_write_i = write;
      matrix_req_addr_i = addr;
      matrix_req_wdata_i = data;
      matrix_req_wstrb_i = strb;
      do @(posedge clk_i); while (!matrix_req_ready_o);
      @(negedge clk_i);
      matrix_req_valid_i = 1'b0;
      do @(posedge clk_i);
      while (!(l1_req_valid_o && l1_req_ready_i));
      if (
        l1_req_write_o != write ||
        l1_req_addr_o != addr ||
        l1_req_wdata_o != data ||
        l1_req_wstrb_o != strb
      )
        $fatal(1, "Matrix request changed on the real L1 port");
    end
  endtask

  task automatic issue_vector_request(
    input logic write,
    input logic [19:0] addr,
    input logic [63:0] data,
    input logic [7:0] strb
  );
    begin
      @(negedge clk_i);
      vector_req_valid_i = 1'b1;
      vector_req_write_i = write;
      vector_req_addr_i = addr;
      vector_req_wdata_i = data;
      vector_req_wstrb_i = strb;
      do @(posedge clk_i); while (!vector_req_ready_o);
      @(negedge clk_i);
      vector_req_valid_i = 1'b0;
    end
  endtask

  task automatic send_l1_response(
    input logic [63:0] data,
    input logic [2:0] status
  );
    begin
      @(negedge clk_i);
      l1_rsp_valid_i = 1'b1;
      l1_rsp_rdata_i = data;
      l1_rsp_status_i = status;
      do @(posedge clk_i); while (!l1_rsp_ready_o);
      @(negedge clk_i);
      l1_rsp_valid_i = 1'b0;
    end
  endtask

  task automatic complete_vector_l1(
    input logic [63:0] data,
    input logic [2:0] status
  );
    begin
      @(negedge clk_i);
      l1_rsp_valid_i = 1'b1;
      l1_rsp_rdata_i = data;
      l1_rsp_status_i = status;
      do @(posedge clk_i); while (!l1_rsp_ready_o);
      if (
        !vector_rsp_valid_o ||
        vector_rsp_rdata_o !== data ||
        vector_rsp_status_o !== status
      )
        $fatal(
          1,
          "Vector response mismatch valid=%b outstanding=%0d got=%h/%0d expected=%h/%0d",
          vector_rsp_valid_o,
          outstanding_o,
          vector_rsp_rdata_o,
          vector_rsp_status_o,
          data,
          status
        );
      @(negedge clk_i);
      l1_rsp_valid_i = 1'b0;
    end
  endtask

  initial begin
    reset_n = 1'b0;
    protocol_error_clear_i = 1'b0;
    matrix_req_valid_i = 1'b0;
    matrix_req_write_i = 1'b0;
    matrix_req_addr_i = 20'd0;
    matrix_req_wdata_i = 64'd0;
    matrix_req_wstrb_i = 8'd0;
    matrix_pending_write_hazard_i = 1'b0;
    matrix_rsp_ready_i = 1'b1;
    vector_req_valid_i = 1'b0;
    vector_req_write_i = 1'b0;
    vector_req_addr_i = 20'd0;
    vector_req_wdata_i = 64'd0;
    vector_req_wstrb_i = 8'd0;
    vector_rsp_ready_i = 1'b1;
    l1_req_ready_i = 1'b1;
    l1_rsp_valid_i = 1'b0;
    l1_rsp_rdata_i = 64'd0;
    l1_rsp_status_i = 3'd0;
    bypass_clear_i = 1'b0;
    external_write_valid_i = 1'b0;
    external_write_addr_i = 20'd0;
    external_write_byte_mask_i = 8'hff;
    external_write_hazard_valid_i = 1'b0;
    external_write_hazard_addr_i = 20'd0;
    external_write_hazard_all_i = 1'b0;

    repeat (4) @(posedge clk_i);
    @(negedge clk_i);
    reset_n = 1'b1;

    /*
     * Two successful partial Matrix writes make a complete beat.  The
     * following Vector read must be answered internally.
     */
    issue_matrix_request(
      1'b1, 20'h00100, 64'h0000_0000_4433_2211, 8'h0f
    );
    send_l1_response(64'd0, 3'd0);
    issue_matrix_request(
      1'b1, 20'h00100, 64'h8877_6655_0000_0000, 8'hf0
    );
    send_l1_response(64'd0, 3'd0);

    if (bypass_occupancy_o != 1)
      $fatal(1, "Expected one complete/partial cached beat");

    begin
      int request_count_before;
      request_count_before = l1_request_count;
      vector_rsp_ready_i = 1'b0;
      issue_vector_request(1'b0, 20'h00100, 64'd0, 8'd0);
      repeat (3) @(posedge clk_i);
      if (
        !vector_rsp_valid_o ||
        vector_rsp_rdata_o !== 64'h8877_6655_4433_2211
      )
        $fatal(1, "Internal Matrix-to-Vector response was not stable");
      if (l1_request_count != request_count_before)
        $fatal(1, "Bypass hit unexpectedly issued an L1 request");
      vector_rsp_ready_i = 1'b1;
      @(posedge clk_i);
    end

    /*
     * An external writer invalidates the cached beat.  The next read must
     * use L1 and return the memory response.
     */
    @(negedge clk_i);
    external_write_valid_i = 1'b1;
    external_write_addr_i = 20'h00100;
    @(posedge clk_i);
    @(negedge clk_i);
    external_write_valid_i = 1'b0;

    issue_vector_request(1'b0, 20'h00100, 64'd0, 8'd0);
    complete_vector_l1(64'h0123_4567_89ab_cdef, 3'd0);

    /*
     * A failed Matrix write is not inserted.  A subsequent read therefore
     * reaches L1.
     */
    issue_matrix_request(
      1'b1, 20'h00200, 64'hfeed_face_cafe_beef, 8'hff
    );
    send_l1_response(64'd0, 3'd2);
    issue_vector_request(1'b0, 20'h00200, 64'd0, 8'd0);
    complete_vector_l1(64'h1111_2222_3333_4444, 3'd0);

    /*
     * A Vector write also invalidates a previously filled beat.
     */
    issue_matrix_request(
      1'b1, 20'h00300, 64'h1020_3040_5060_7080, 8'hff
    );
    send_l1_response(64'd0, 3'd0);
    issue_vector_request(
      1'b1, 20'h00300, 64'haaaa_bbbb_cccc_dddd, 8'hff
    );
    complete_vector_l1(64'd0, 3'd0);
    issue_vector_request(1'b0, 20'h00300, 64'd0, 8'd0);
    complete_vector_l1(64'h9999_8888_7777_6666, 3'd0);

    /*
     * A Vector write accepted in one cycle and an external write reported
     * in the following cycle must invalidate two different cached beats.
     */
    issue_matrix_request(
      1'b1, 20'h00310, 64'h1111_2222_3333_4444, 8'hff
    );
    send_l1_response(64'd0, 3'd0);
    issue_matrix_request(
      1'b1, 20'h00320, 64'h5555_6666_7777_8888, 8'hff
    );
    send_l1_response(64'd0, 3'd0);
    issue_vector_request(
      1'b1, 20'h00310, 64'haaaa_bbbb_cccc_dddd, 8'hff
    );
    external_write_valid_i = 1'b1;
    external_write_addr_i = 20'h00320;
    external_write_byte_mask_i = 8'hff;
    @(posedge clk_i);
    @(negedge clk_i);
    external_write_valid_i = 1'b0;
    send_l1_response(64'd0, 3'd0);
    issue_vector_request(1'b0, 20'h00310, 64'd0, 8'd0);
    complete_vector_l1(64'h0123_0123_0123_0123, 3'd0);
    issue_vector_request(1'b0, 20'h00320, 64'd0, 8'd0);
    complete_vector_l1(64'h4567_4567_4567_4567, 3'd0);

    /*
     * A newer external write makes an older pending Matrix write ineligible
     * for a later cache fill.
     */
    issue_matrix_request(
      1'b1, 20'h00400, 64'h1111_1111_1111_1111, 8'hff
    );
    @(negedge clk_i);
    external_write_valid_i = 1'b1;
    external_write_addr_i = 20'h00400;
    @(posedge clk_i);
    @(negedge clk_i);
    external_write_valid_i = 1'b0;
    send_l1_response(64'd0, 3'd0);
    issue_vector_request(1'b0, 20'h00400, 64'd0, 8'd0);
    complete_vector_l1(64'h2222_2222_2222_2222, 3'd0);

    /*
     * Two outstanding Matrix writes to the same beat leave only the newer
     * write eligible.  The first response must not reinsert old data.
     */
    issue_matrix_request(
      1'b1, 20'h00500, 64'h3333_3333_3333_3333, 8'hff
    );
    issue_matrix_request(
      1'b1, 20'h00500, 64'h4444_4444_4444_4444, 8'hff
    );
    send_l1_response(64'd0, 3'd0);
    send_l1_response(64'd0, 3'd0);
    vector_rsp_ready_i = 1'b0;
    issue_vector_request(1'b0, 20'h00500, 64'd0, 8'd0);
    repeat (2) @(posedge clk_i);
    if (
      !vector_rsp_valid_o ||
      vector_rsp_rdata_o !== 64'h4444_4444_4444_4444
    )
      $fatal(1, "Newer pending Matrix write did not win");
    vector_rsp_ready_i = 1'b1;
    @(posedge clk_i);

    /*
     * A cache hit following an earlier L1 miss is forwarded to L1.  This
     * keeps Vector responses in request order when more than one request is
     * outstanding.
     */
    issue_matrix_request(
      1'b1, 20'h00600, 64'h5555_5555_5555_5555, 8'hff
    );
    send_l1_response(64'd0, 3'd0);
    issue_vector_request(1'b0, 20'h00608, 64'd0, 8'd0);
    issue_vector_request(1'b0, 20'h00600, 64'd0, 8'd0);
    complete_vector_l1(64'h6666_6666_6666_6666, 3'd0);
    complete_vector_l1(64'h7777_7777_7777_7777, 3'd0);

    vector_rsp_ready_i = 1'b0;
    issue_vector_request(1'b0, 20'h00600, 64'd0, 8'd0);
    repeat (2) @(posedge clk_i);
    if (
      !vector_rsp_valid_o ||
      vector_rsp_rdata_o !== 64'h5555_5555_5555_5555
    )
      $fatal(1, "Cache did not serve read after ordered responses");
    vector_rsp_ready_i = 1'b1;
    @(posedge clk_i);

    /*
     * A Matrix write waiting in an upstream context FIFO also blocks a
     * local response.  The read must reach L1 until that write has entered
     * the shared memory path.
     */
    begin
      int request_count_before;
      request_count_before = l1_request_count;
      @(negedge clk_i);
      matrix_pending_write_hazard_i = 1'b1;
      vector_req_valid_i = 1'b1;
      vector_req_write_i = 1'b0;
      vector_req_addr_i = 20'h00600;
      @(posedge clk_i);
      if (!vector_req_ready_o)
        $fatal(1, "Vector input holder did not accept request");
      @(negedge clk_i);
      vector_req_valid_i = 1'b0;
      repeat (2) begin
        @(posedge clk_i);
        if (l1_request_count != request_count_before)
          $fatal(1, "paused Vector request reached L1");
      end
      @(negedge clk_i);
      matrix_pending_write_hazard_i = 1'b0;
      matrix_req_valid_i = 1'b1;
      matrix_req_write_i = 1'b1;
      matrix_req_addr_i = 20'h00600;
      matrix_req_wdata_i = 64'haaaa_aaaa_aaaa_aaaa;
      matrix_req_wstrb_i = 8'hff;
      @(posedge clk_i);
      if (!matrix_req_ready_o || vector_req_ready_o)
        $fatal(1, "released Matrix write did not precede Vector");
      @(negedge clk_i);
      matrix_req_valid_i = 1'b0;
    end
    send_l1_response(64'd0, 3'd0);
    complete_vector_l1(64'haaaa_aaaa_aaaa_aaaa, 3'd0);

    /*
     * A Matrix write already presented to this module also wins over a
     * same-beat Vector read.  This keeps request order after the upstream
     * FIFO releases its head entry.
     */
    @(negedge clk_i);
    matrix_req_valid_i = 1'b1;
    matrix_req_write_i = 1'b1;
    matrix_req_addr_i = 20'h00700;
    matrix_req_wdata_i = 64'hbbbb_bbbb_bbbb_bbbb;
    matrix_req_wstrb_i = 8'hff;
    vector_req_valid_i = 1'b1;
    vector_req_write_i = 1'b0;
    vector_req_addr_i = 20'h00700;
    @(posedge clk_i);
    if (!matrix_req_ready_o || !vector_req_ready_o)
      $fatal(1, "independent request holders did not accept requests");
    @(negedge clk_i);
    matrix_req_valid_i = 1'b0;
    vector_req_valid_i = 1'b0;
    do @(posedge clk_i);
    while (!(l1_req_valid_o && l1_req_ready_i));
    if (
      !l1_req_write_o ||
      l1_req_addr_o != 20'h00700
    )
      $fatal(1, "Matrix write was not issued first");
    do @(posedge clk_i);
    while (!(l1_req_valid_o && l1_req_ready_i));
    if (
      l1_req_write_o ||
      l1_req_addr_o != 20'h00700
    )
      $fatal(1, "Vector read was not issued after Matrix write");
    send_l1_response(64'd0, 3'd0);
    complete_vector_l1(64'hbbbb_bbbb_bbbb_bbbb, 3'd0);

    /*
     * A Matrix write that enters while a cached Vector read is already
     * waiting delays that local response for one clock.  The Matrix address
     * is captured first, so the live Matrix address generator is not part of
     * the Vector control calculation.  The Vector read still receives the
     * correct cached word after that one-clock interlock.
     */
    @(negedge clk_i);
    vector_rsp_ready_i = 1'b0;
    vector_req_valid_i = 1'b1;
    vector_req_write_i = 1'b0;
    vector_req_addr_i = 20'h00700;
    @(posedge clk_i);
    if (!vector_req_ready_o)
      $fatal(1, "Vector request holder did not accept cached read");
    @(negedge clk_i);
    vector_req_valid_i = 1'b0;
    matrix_req_valid_i = 1'b1;
    matrix_req_write_i = 1'b1;
    matrix_req_addr_i = 20'h00780;
    matrix_req_wdata_i = 64'hcccc_cccc_cccc_cccc;
    matrix_req_wstrb_i = 8'hff;
    @(posedge clk_i);
    if (!matrix_req_ready_o || vector_rsp_valid_o)
      $fatal(1, "Matrix interlock did not delay the Vector cache response");
    @(negedge clk_i);
    matrix_req_valid_i = 1'b0;
    do @(posedge clk_i);
    while (!(l1_req_valid_o && l1_req_ready_i));
    if (!l1_req_write_o || l1_req_addr_o != 20'h00780)
      $fatal(1, "Matrix write did not issue during Vector interlock");
    send_l1_response(64'd0, 3'd0);
    if (
      !vector_rsp_valid_o ||
      vector_rsp_rdata_o !== 64'hbbbb_bbbb_bbbb_bbbb
    )
      $fatal(1, "Cache was not restored after Matrix request registration");
    vector_rsp_ready_i = 1'b1;
    @(posedge clk_i);

    /*
     * A live external write request to the same beat disables a local hit
     * without depending on the L1 ready signal.
     */
    @(negedge clk_i);
    external_write_hazard_valid_i = 1'b1;
    external_write_hazard_addr_i = 20'h00600;
    issue_vector_request(1'b0, 20'h00600, 64'd0, 8'd0);
    external_write_hazard_valid_i = 1'b0;
    complete_vector_l1(64'h8888_8888_8888_8888, 3'd0);

    /*
     * Multiple raw external write candidates disable every local hit for
     * the cycle; the selected L1 writer is snooped after its handshake.
     */
    external_write_hazard_all_i = 1'b1;
    issue_vector_request(1'b0, 20'h00600, 64'd0, 8'd0);
    external_write_hazard_all_i = 1'b0;
    complete_vector_l1(64'h9999_9999_9999_9999, 3'd0);

    if (bypass_hit_count_o != 32'd4)
      $fatal(
        1,
        "Bypass hit count mismatch: %0d",
        bypass_hit_count_o
      );
    if (vector_l1_count_o != 32'd14)
      $fatal(
        1,
        "Forwarded Vector request count mismatch: %0d",
        vector_l1_count_o
      );
    if (outstanding_o != 0)
      $fatal(1, "Outstanding L1 response tags remain");

    send_l1_response(64'd0, 3'd0);
    if (!protocol_error_o)
      $fatal(1, "Unsolicited response did not set protocol error");
    @(negedge clk_i);
    protocol_error_clear_i = 1'b1;
    @(posedge clk_i);
    @(negedge clk_i);
    protocol_error_clear_i = 1'b0;
    if (protocol_error_o)
      $fatal(1, "Protocol error clear did not take effect");

    $display(
      "MV memory path PASS bypass_hits=%0d vector_l1=%0d",
      bypass_hit_count_o,
      vector_l1_count_o
    );
    $finish;
  end

  initial begin
    #20000;
    $fatal(1, "Timeout");
  end

endmodule
