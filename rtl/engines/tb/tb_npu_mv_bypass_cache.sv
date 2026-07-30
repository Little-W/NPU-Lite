`timescale 1ns/1ps

module tb_npu_mv_bypass_cache;

  localparam int unsigned ENTRIES = 4;

  logic clk_i;
  logic reset_n;
  logic matrix_write_valid_i;
  logic [19:0] matrix_write_addr_i;
  logic [63:0] matrix_write_data_i;
  logic [7:0] matrix_write_strb_i;
  logic matrix_request_write_valid_i;
  logic [19:0] matrix_request_write_addr_i;
  logic [7:0] matrix_request_write_byte_mask_i;
  logic lookup_valid_i;
  logic [19:0] lookup_addr_i;
  logic [7:0] lookup_byte_mask_i;
  logic lookup_consume_i;
  logic lookup_hit_o;
  logic [63:0] lookup_data_o;
  logic [7:0] lookup_valid_bytes_o;
  logic clear_i;
  logic external_write_valid_i;
  logic [19:0] external_write_addr_i;
  logic [7:0] external_write_byte_mask_i;
  logic vector_write_valid_i;
  logic [19:0] vector_write_addr_i;
  logic [7:0] vector_write_byte_mask_i;
  logic [$clog2(ENTRIES + 1)-1:0] occupancy_o;

  npu_mv_bypass_cache #(
    .ENTRIES(ENTRIES)
  ) dut (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .matrix_write_valid_i(matrix_write_valid_i),
    .matrix_write_addr_i(matrix_write_addr_i),
    .matrix_write_data_i(matrix_write_data_i),
    .matrix_write_strb_i(matrix_write_strb_i),
    .matrix_request_write_valid_i(matrix_request_write_valid_i),
    .matrix_request_write_addr_i(matrix_request_write_addr_i),
    .matrix_request_write_byte_mask_i(
      matrix_request_write_byte_mask_i
    ),
    .lookup_valid_i(lookup_valid_i),
    .lookup_addr_i(lookup_addr_i),
    .lookup_byte_mask_i(lookup_byte_mask_i),
    .lookup_consume_i(lookup_consume_i),
    .lookup_hit_o(lookup_hit_o),
    .lookup_data_o(lookup_data_o),
    .lookup_valid_bytes_o(lookup_valid_bytes_o),
    .clear_i(clear_i),
    .external_write_valid_i(external_write_valid_i),
    .external_write_addr_i(external_write_addr_i),
    .external_write_byte_mask_i(external_write_byte_mask_i),
    .vector_write_valid_i(vector_write_valid_i),
    .vector_write_addr_i(vector_write_addr_i),
    .vector_write_byte_mask_i(vector_write_byte_mask_i),
    .occupancy_o(occupancy_o)
  );

  initial clk_i = 1'b0;
  always #5 clk_i = ~clk_i;

  task automatic fail(input string message);
    begin
      $display("FAIL: %s", message);
      $fatal(1);
    end
  endtask

  task automatic reset_dut;
    begin
      matrix_write_valid_i = 1'b0;
      matrix_write_addr_i = 20'd0;
      matrix_write_data_i = 64'd0;
      matrix_write_strb_i = 8'd0;
      matrix_request_write_valid_i = 1'b0;
      matrix_request_write_addr_i = 20'd0;
      matrix_request_write_byte_mask_i = 8'd0;
      lookup_valid_i = 1'b0;
      lookup_addr_i = 20'd0;
      lookup_byte_mask_i = 8'd0;
      lookup_consume_i = 1'b0;
      clear_i = 1'b0;
      external_write_valid_i = 1'b0;
      external_write_addr_i = 20'd0;
      external_write_byte_mask_i = 8'hff;
      vector_write_valid_i = 1'b0;
      vector_write_addr_i = 20'd0;
      vector_write_byte_mask_i = 8'hff;
      reset_n = 1'b0;
      repeat (3) @(posedge clk_i);
      @(negedge clk_i);
      reset_n = 1'b1;
      @(posedge clk_i);
      #1;
      if (occupancy_o != 0)
        fail("reset did not clear cache");
    end
  endtask

  task automatic write_beat(
    input logic [19:0] address,
    input logic [63:0] data,
    input logic [7:0] strobe
  );
    begin
      @(negedge clk_i);
      matrix_write_valid_i = 1'b1;
      matrix_write_addr_i = address;
      matrix_write_data_i = data;
      matrix_write_strb_i = strobe;
      @(posedge clk_i);
      #1;
      matrix_write_valid_i = 1'b0;
      matrix_write_strb_i = 8'd0;
    end
  endtask

  task automatic check_lookup(
    input logic [19:0] address,
    input logic [7:0] byte_mask,
    input logic expected_hit,
    input logic [63:0] expected_data,
    input logic [7:0] expected_valid_bytes,
    input logic consume
  );
    begin
      @(negedge clk_i);
      lookup_valid_i = 1'b1;
      lookup_addr_i = address;
      lookup_byte_mask_i = byte_mask;
      lookup_consume_i = consume;
      #1;
      if (lookup_hit_o != expected_hit)
        fail("lookup hit result was incorrect");
      if (lookup_data_o != expected_data)
        fail("lookup data was incorrect");
      if (lookup_valid_bytes_o != expected_valid_bytes)
        fail("lookup byte-valid mask was incorrect");
      @(posedge clk_i);
      #1;
      lookup_valid_i = 1'b0;
      lookup_byte_mask_i = 8'd0;
      lookup_consume_i = 1'b0;
    end
  endtask

  initial begin
    reset_dut();

    /*
     * Partial Matrix writes to addresses within the same beat merge by byte
     * enable.  The first half alone cannot satisfy a full-beat lookup.
     */
    write_beat(
      20'h00103, 64'h0000_0000_4433_2211, 8'h0f
    );
    if (occupancy_o != 1)
      fail("first write did not allocate one entry");
    check_lookup(
      20'h00107, 8'hff, 1'b0,
      64'h0000_0000_4433_2211, 8'h0f, 1'b0
    );

    /*
     * A fill becomes visible after the clock edge.  The lookup therefore
     * sees the preceding partial entry during the fill cycle.
     */
    @(negedge clk_i);
    matrix_write_valid_i = 1'b1;
    matrix_write_addr_i = 20'h00100;
    matrix_write_data_i = 64'h8877_6655_0000_0000;
    matrix_write_strb_i = 8'hf0;
    lookup_valid_i = 1'b1;
    lookup_addr_i = 20'h00104;
    lookup_byte_mask_i = 8'hff;
    lookup_consume_i = 1'b1;
    #1;
    if (lookup_hit_o ||
        lookup_data_o != 64'h0000_0000_4433_2211 ||
        lookup_valid_bytes_o != 8'h0f)
      fail("fill was visible before its capture edge");
    @(posedge clk_i);
    #1;
    matrix_write_valid_i = 1'b0;
    matrix_write_strb_i = 8'd0;
    lookup_valid_i = 1'b0;
    lookup_consume_i = 1'b0;
    if (occupancy_o != 1)
      fail("merged entry was not retained after the fill");
    check_lookup(
      20'h00104, 8'hff, 1'b1,
      64'h8877_6655_4433_2211, 8'hff, 1'b1
    );

    /*
     * Same-address write forwarding updates only selected bytes and remains
     * visible after the edge.
     */
    write_beat(
      20'h00180, 64'h1122_3344_5566_7788, 8'hff
    );
    @(negedge clk_i);
    matrix_write_valid_i = 1'b1;
    matrix_write_addr_i = 20'h00183;
    matrix_write_data_i = 64'h0000_0000_aabb_0000;
    matrix_write_strb_i = 8'h0c;
    lookup_valid_i = 1'b1;
    lookup_addr_i = 20'h00187;
    lookup_byte_mask_i = 8'hff;
    lookup_consume_i = 1'b0;
    #1;
    if (!lookup_hit_o ||
        lookup_data_o != 64'h1122_3344_5566_7788 ||
        lookup_valid_bytes_o != 8'hff)
      fail("same-cycle write changed the registered lookup state");
    @(posedge clk_i);
    #1;
    matrix_write_valid_i = 1'b0;
    matrix_write_strb_i = 8'd0;
    lookup_valid_i = 1'b0;
    check_lookup(
      20'h00187, 8'hff, 1'b1,
      64'h1122_3344_aabb_7788, 8'hff, 1'b0
    );

    /*
     * Consumption is byte granular.  Consumed low bytes miss afterward,
     * while the remaining bytes are still available.
     */
    check_lookup(
      20'h00180, 8'h03, 1'b1,
      64'h1122_3344_aabb_7788, 8'hff, 1'b1
    );
    check_lookup(
      20'h00180, 8'h03, 1'b0,
      64'h1122_3344_aabb_7788, 8'hfc, 1'b0
    );
    check_lookup(
      20'h00180, 8'hfc, 1'b1,
      64'h1122_3344_aabb_7788, 8'hfc, 1'b0
    );

    /*
     * External writes invalidate a matching entry before lookup.  If an
     * external writer and Matrix report the same beat together, invalidation
     * wins and the Matrix fill is discarded.
     */
    @(negedge clk_i);
    external_write_valid_i = 1'b1;
    external_write_addr_i = 20'h00184;
    lookup_valid_i = 1'b1;
    lookup_addr_i = 20'h00180;
    lookup_byte_mask_i = 8'hfc;
    #1;
    if (lookup_hit_o || lookup_valid_bytes_o != 0)
      fail("external write did not invalidate before lookup");
    @(posedge clk_i);
    #1;
    external_write_valid_i = 1'b0;
    lookup_valid_i = 1'b0;

    write_beat(
      20'h00200, 64'haaaa_bbbb_cccc_dddd, 8'hff
    );
    @(negedge clk_i);
    external_write_valid_i = 1'b1;
    external_write_addr_i = 20'h00206;
    matrix_write_valid_i = 1'b1;
    matrix_write_addr_i = 20'h00201;
    matrix_write_data_i = 64'h0123_4567_89ab_cdef;
    matrix_write_strb_i = 8'hff;
    lookup_valid_i = 1'b1;
    lookup_addr_i = 20'h00207;
    lookup_byte_mask_i = 8'hff;
    #1;
    if (lookup_hit_o || lookup_valid_bytes_o != 0)
      fail("external invalidation did not win same-beat write race");
    @(posedge clk_i);
    #1;
    external_write_valid_i = 1'b0;
    matrix_write_valid_i = 1'b0;
    lookup_valid_i = 1'b0;

    /*
     * Invalidation and fill of different beats both take effect.
     */
    write_beat(
      20'h00240, 64'h1111_1111_1111_1111, 8'hff
    );
    @(negedge clk_i);
    external_write_valid_i = 1'b1;
    external_write_addr_i = 20'h00244;
    matrix_write_valid_i = 1'b1;
    matrix_write_addr_i = 20'h00280;
    matrix_write_data_i = 64'h2222_2222_2222_2222;
    matrix_write_strb_i = 8'hff;
    lookup_valid_i = 1'b1;
    lookup_addr_i = 20'h00287;
    lookup_byte_mask_i = 8'hff;
    #1;
    if (lookup_hit_o || lookup_valid_bytes_o != 0)
      fail("new fill was visible before its capture edge");
    @(posedge clk_i);
    #1;
    external_write_valid_i = 1'b0;
    matrix_write_valid_i = 1'b0;
    lookup_valid_i = 1'b0;
    check_lookup(
      20'h00287, 8'hff, 1'b1,
      64'h2222_2222_2222_2222, 8'hff, 1'b0
    );
    check_lookup(
      20'h00240, 8'hff, 1'b0, 64'd0, 8'd0, 1'b0
    );

    /*
     * Accepting a Matrix request invalidates old bytes immediately.  Its
     * later successful response is still allowed to populate the cache.
     */
    @(negedge clk_i);
    matrix_request_write_valid_i = 1'b1;
    matrix_request_write_addr_i = 20'h002c0;
    matrix_request_write_byte_mask_i = 8'hff;
    @(posedge clk_i);
    #1;
    matrix_request_write_valid_i = 1'b0;
    matrix_request_write_byte_mask_i = 8'd0;
    write_beat(
      20'h002c0, 64'h1234_5678_9abc_def0, 8'hff
    );
    check_lookup(
      20'h002c0, 8'hff, 1'b1,
      64'h1234_5678_9abc_def0, 8'hff, 1'b0
    );

    /*
     * A newer Matrix request can be accepted in the same cycle that an
     * older response fills the same beat.  The new request removes only
     * the byte lanes it will replace.
     */
    @(negedge clk_i);
    matrix_write_valid_i = 1'b1;
    matrix_write_addr_i = 20'h002d0;
    matrix_write_data_i = 64'h8877_6655_4433_2211;
    matrix_write_strb_i = 8'hff;
    matrix_request_write_valid_i = 1'b1;
    matrix_request_write_addr_i = 20'h002d0;
    matrix_request_write_byte_mask_i = 8'h0f;
    lookup_valid_i = 1'b1;
    lookup_addr_i = 20'h002d0;
    lookup_byte_mask_i = 8'hf0;
    #1;
    if (lookup_hit_o || lookup_valid_bytes_o != 0)
      fail("response fill was visible before its capture edge");
    @(posedge clk_i);
    #1;
    matrix_write_valid_i = 1'b0;
    matrix_write_strb_i = 8'd0;
    matrix_request_write_valid_i = 1'b0;
    matrix_request_write_byte_mask_i = 8'd0;
    lookup_valid_i = 1'b0;

    check_lookup(
      20'h002d0, 8'hf0, 1'b1,
      64'h8877_6655_4433_2211, 8'hf0, 1'b0
    );
    check_lookup(
      20'h002d0, 8'h0f, 1'b0,
      64'h8877_6655_4433_2211, 8'hf0, 1'b0
    );

    write_beat(
      20'h002d0, 64'h0000_0000_ddcc_bbaa, 8'h0f
    );
    check_lookup(
      20'h002d0, 8'hff, 1'b1,
      64'h8877_6655_ddcc_bbaa, 8'hff, 1'b0
    );

    /*
     * A full-beat newer request removes an older same-cycle response fill.
     */
    @(negedge clk_i);
    matrix_write_valid_i = 1'b1;
    matrix_write_addr_i = 20'h002e0;
    matrix_write_data_i = 64'hffff_eeee_dddd_cccc;
    matrix_write_strb_i = 8'hff;
    matrix_request_write_valid_i = 1'b1;
    matrix_request_write_addr_i = 20'h002e0;
    matrix_request_write_byte_mask_i = 8'hff;
    lookup_valid_i = 1'b1;
    lookup_addr_i = 20'h002e0;
    lookup_byte_mask_i = 8'hff;
    #1;
    if (lookup_hit_o || lookup_valid_bytes_o != 0)
      fail("response fill was visible before its capture edge");
    @(posedge clk_i);
    #1;
    matrix_write_valid_i = 1'b0;
    matrix_write_strb_i = 8'd0;
    matrix_request_write_valid_i = 1'b0;
    matrix_request_write_byte_mask_i = 8'd0;
    lookup_valid_i = 1'b0;
    check_lookup(
      20'h002e0, 8'hff, 1'b0, 64'd0, 8'd0, 1'b0
    );

    /*
     * Replacement is deterministic after all entries are occupied.
     */
    clear_i = 1'b1;
    @(posedge clk_i);
    #1;
    clear_i = 1'b0;
    write_beat(20'h00300, 64'h0000_0000_0000_0001, 8'hff);
    write_beat(20'h00308, 64'h0000_0000_0000_0002, 8'hff);
    write_beat(20'h00310, 64'h0000_0000_0000_0003, 8'hff);
    write_beat(20'h00318, 64'h0000_0000_0000_0004, 8'hff);
    if (occupancy_o != ENTRIES)
      fail("cache did not reach full occupancy");
    write_beat(20'h00320, 64'h0000_0000_0000_0005, 8'hff);
    check_lookup(
      20'h00300, 8'hff, 1'b0, 64'd0, 8'd0, 1'b0
    );
    check_lookup(
      20'h00320, 8'hff, 1'b1,
      64'h0000_0000_0000_0005, 8'hff, 1'b0
    );

    /*
     * clear_i dominates a concurrent query and releases every entry.
     */
    @(negedge clk_i);
    clear_i = 1'b1;
    lookup_valid_i = 1'b1;
    lookup_addr_i = 20'h00320;
    lookup_byte_mask_i = 8'hff;
    #1;
    if (lookup_hit_o || lookup_valid_bytes_o != 0)
      fail("clear did not dominate lookup");
    @(posedge clk_i);
    #1;
    clear_i = 1'b0;
    lookup_valid_i = 1'b0;
    if (occupancy_o != 0)
      fail("clear did not release all entries");

    $display("tb_npu_mv_bypass_cache PASS");
    $finish;
  end

endmodule
