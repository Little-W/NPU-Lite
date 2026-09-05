module npu_mv_memory_path #(
  parameter int unsigned RESPONSE_TAG_DEPTH = 2,
  parameter int unsigned L1_PORTS = 2,
  parameter int unsigned BYPASS_ENTRIES = 8,
  localparam int unsigned TAG_COUNT_W =
    (RESPONSE_TAG_DEPTH <= 1) ? 1 :
    $clog2(L1_PORTS * RESPONSE_TAG_DEPTH + 1),
  localparam int unsigned MATRIX_META_PTR_W =
    (RESPONSE_TAG_DEPTH <= 1) ? 1 :
    $clog2(RESPONSE_TAG_DEPTH),
  localparam int unsigned BYPASS_COUNT_W =
    (BYPASS_ENTRIES <= 1) ? 1 : $clog2(BYPASS_ENTRIES + 1)
) (
  input  logic                       clk_i,
  input  logic                       reset_n,
  input  logic                       protocol_error_clear_i,

  input  logic                       matrix_req_valid_i,
  output logic                       matrix_req_ready_o,
  input  logic                       matrix_req_write_i,
  input  logic [19:0]                matrix_req_addr_i,
  input  logic [63:0]                matrix_req_wdata_i,
  input  logic [7:0]                 matrix_req_wstrb_i,
  input  logic                       matrix_pending_write_hazard_i,
  output logic                       matrix_rsp_valid_o,
  input  logic                       matrix_rsp_ready_i,
  output logic [63:0]                matrix_rsp_rdata_o,
  output logic [2:0]                 matrix_rsp_status_o,

  input  logic                       vector_req_valid_i,
  output logic                       vector_req_ready_o,
  input  logic                       vector_req_write_i,
  input  logic [19:0]                vector_req_addr_i,
  input  logic [63:0]                vector_req_wdata_i,
  input  logic [7:0]                 vector_req_wstrb_i,
  output logic                       vector_rsp_valid_o,
  input  logic                       vector_rsp_ready_i,
  output logic [63:0]                vector_rsp_rdata_o,
  output logic [2:0]                 vector_rsp_status_o,

  output logic [L1_PORTS*1-1:0] l1_req_valid_o,
  input  logic [L1_PORTS*1-1:0] l1_req_ready_i,
  output logic [L1_PORTS*1-1:0] l1_req_write_o,
  output logic [L1_PORTS*20-1:0] l1_req_addr_o,
  output logic [L1_PORTS*64-1:0] l1_req_wdata_o,
  output logic [L1_PORTS*8-1:0] l1_req_wstrb_o,
  input  logic [L1_PORTS*1-1:0] l1_rsp_valid_i,
  output logic [L1_PORTS*1-1:0] l1_rsp_ready_o,
  input  logic [L1_PORTS*64-1:0] l1_rsp_rdata_i,
  input  logic [L1_PORTS*3-1:0] l1_rsp_status_i,

  input  logic                       bypass_clear_i,
  input  logic                       external_write_valid_i,
  input  logic [19:0]                external_write_addr_i,
  input  logic [7:0]                 external_write_byte_mask_i,
  input  logic                       external_write_hazard_valid_i,
  input  logic [19:0]                external_write_hazard_addr_i,
  input  logic                       external_write_hazard_all_i,

  output logic [31:0]                bypass_hit_count_o,
  output logic [31:0]                vector_l1_count_o,
  output logic [TAG_COUNT_W-1:0]     outstanding_o,
  output logic [BYPASS_COUNT_W-1:0]  bypass_occupancy_o,
  output logic                       protocol_error_o
);

  logic arb_vector_req_valid;
  logic arb_vector_req_ready;
  logic arb_vector_rsp_valid;
  logic arb_vector_rsp_ready;
  logic [63:0] arb_vector_rsp_rdata;
  logic [2:0] arb_vector_rsp_status;
  logic arb_protocol_error;

  logic matrix_hold_valid_q;
  logic matrix_hold_write_q;
  logic [19:0] matrix_hold_addr_q;
  logic [63:0] matrix_hold_wdata_q;
  logic [7:0] matrix_hold_wstrb_q;
  logic matrix_path_req_ready;
  logic matrix_input_accept;

  logic vector_hold_valid_q;
  logic vector_hold_write_q;
  logic [19:0] vector_hold_addr_q;
  logic [63:0] vector_hold_wdata_q;
  logic [7:0] vector_hold_wstrb_q;
  logic vector_hold_force_l1_q;
  logic vector_path_req_ready;
  logic vector_input_accept;
  logic vector_request_accept;

  logic bypass_lookup_hit;
  logic [63:0] bypass_lookup_data;
  logic [7:0] bypass_lookup_valid_bytes;
  logic local_rsp_valid_q;
  logic [63:0] local_rsp_data_q;
  logic local_rsp_available;
  logic local_read_accept;
  logic vector_forward_accept;

  logic matrix_meta_write_q [0:RESPONSE_TAG_DEPTH-1];
  logic matrix_meta_fill_q [0:RESPONSE_TAG_DEPTH-1];
  logic [19:0] matrix_meta_addr_q [0:RESPONSE_TAG_DEPTH-1];
  logic [63:0] matrix_meta_data_q [0:RESPONSE_TAG_DEPTH-1];
  logic [7:0] matrix_meta_strb_q [0:RESPONSE_TAG_DEPTH-1];
  logic [MATRIX_META_PTR_W-1:0] matrix_meta_head_q;
  logic [MATRIX_META_PTR_W-1:0] matrix_meta_tail_q;
  logic [TAG_COUNT_W-1:0] matrix_meta_count_q;
  logic matrix_request_accept;
  logic matrix_response_accept;
  logic matrix_cache_fill;
  logic vector_write_accept;
  logic vector_forward_response_accept;
  logic [TAG_COUNT_W-1:0] vector_forward_count_q;
  logic vector_write_invalidate_q;
  logic [19:0] vector_write_invalidate_addr_q;
  logic [7:0] vector_write_invalidate_mask_q;
  logic bypass_read_allowed;
  logic local_protocol_error_q;
  logic matrix_write_order_hazard;
  logic matrix_meta_write_hazard;

  function automatic logic [MATRIX_META_PTR_W-1:0]
    next_matrix_meta_ptr(
      input logic [MATRIX_META_PTR_W-1:0] current
    );
    if (current == MATRIX_META_PTR_W'(RESPONSE_TAG_DEPTH - 1))
      return '0;
    return current + 1'b1;
  endfunction

  assign local_rsp_available =
    !local_rsp_valid_q ||
    (local_rsp_valid_q && vector_rsp_ready_i);

  /*
   * Each engine writes into a one-entry request holder.  The ready returned
   * to an engine depends only on that holder's valid bit; cache lookup,
   * invalidation, arbitration, and downstream backpressure begin after the
   * request has been registered.
   */
  assign matrix_req_ready_o = !matrix_hold_valid_q;
  assign vector_req_ready_o = !vector_hold_valid_q;
  assign matrix_input_accept =
    matrix_req_valid_i && matrix_req_ready_o;
  assign vector_input_accept =
    vector_req_valid_i && vector_req_ready_o;

  /*
   * A cache entry is used only after all eight bytes in the requested L1
   * beat have been written by Matrix.  The existing engine request port
   * carries an aligned beat address and does not expose the element byte
   * lanes, so accepting a partially valid beat here would be unsafe.  A
   * Matrix write accepted in this cycle is conservatively treated as a
   * hazard for a Vector read.  Its address is not compared before the
   * Matrix request holder captures it; this keeps the Matrix address
   * generator out of the Vector control path.  The affected Vector read
   * uses the normal L1 request on that cycle and may use the cache again
   * after the write is recorded.
   */
  always_comb begin
    matrix_meta_write_hazard = 1'b0;
    for (int offset = 0; offset < RESPONSE_TAG_DEPTH; offset++) begin
      int index;
      index = int'(matrix_meta_head_q) + offset;
      if (index >= RESPONSE_TAG_DEPTH) index = index - RESPONSE_TAG_DEPTH;
      if (offset < int'(matrix_meta_count_q) && matrix_meta_write_q[index]
          && matrix_meta_addr_q[index][19:3] == vector_hold_addr_q[19:3])
        matrix_meta_write_hazard = 1'b1;
    end
  end

  assign matrix_write_order_hazard =
    matrix_pending_write_hazard_i ||
    (L1_PORTS == 2 && matrix_meta_write_hazard) ||
    (
      matrix_hold_valid_q &&
      matrix_hold_write_q &&
      matrix_hold_addr_q[19:3] == vector_hold_addr_q[19:3]
    ) ||
    (
      matrix_input_accept &&
      matrix_req_write_i
    );

  assign bypass_read_allowed =
    bypass_lookup_hit &&
    vector_forward_count_q == 0 &&
    !vector_hold_force_l1_q &&
    !matrix_write_order_hazard &&
    !external_write_hazard_all_i &&
    !(
      external_write_hazard_valid_i &&
      external_write_hazard_addr_i[19:3] ==
        vector_hold_addr_q[19:3]
    );

  npu_mv_bypass_cache #(
    .ENTRIES(BYPASS_ENTRIES)
  ) u_bypass_cache (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .matrix_write_valid_i(matrix_cache_fill),
    .matrix_write_addr_i(matrix_meta_addr_q[matrix_meta_head_q]),
    .matrix_write_data_i(matrix_meta_data_q[matrix_meta_head_q]),
    .matrix_write_strb_i(matrix_meta_strb_q[matrix_meta_head_q]),
    .matrix_request_write_valid_i(
      matrix_request_accept && matrix_hold_write_q
    ),
    .matrix_request_write_addr_i(matrix_hold_addr_q),
    .matrix_request_write_byte_mask_i(matrix_hold_wstrb_q),
    .lookup_valid_i(vector_hold_valid_q && !vector_hold_write_q),
    .lookup_addr_i(vector_hold_addr_q),
    .lookup_byte_mask_i(8'hff),
    .lookup_consume_i(1'b0),
    .lookup_hit_o(bypass_lookup_hit),
    .lookup_data_o(bypass_lookup_data),
    .lookup_valid_bytes_o(bypass_lookup_valid_bytes),
    .clear_i(bypass_clear_i || external_write_hazard_all_i),
    .external_write_valid_i(external_write_valid_i),
    .external_write_addr_i(external_write_addr_i),
    .external_write_byte_mask_i(external_write_byte_mask_i),
    .vector_write_valid_i(vector_write_invalidate_q),
    .vector_write_addr_i(vector_write_invalidate_addr_q),
    .vector_write_byte_mask_i(vector_write_invalidate_mask_q),
    .occupancy_o(bypass_occupancy_o)
  );

  assign arb_vector_req_valid =
    vector_hold_valid_q &&
    !matrix_write_order_hazard &&
    (vector_hold_write_q || !bypass_read_allowed);

  assign vector_path_req_ready =
    matrix_write_order_hazard ? 1'b0 :
    (!vector_hold_write_q && bypass_read_allowed) ?
      local_rsp_available : arb_vector_req_ready;

  assign local_read_accept =
    vector_hold_valid_q &&
    !vector_hold_write_q &&
    bypass_read_allowed &&
    vector_path_req_ready;

  assign vector_forward_accept =
    arb_vector_req_valid && arb_vector_req_ready;
  assign vector_write_accept =
    vector_forward_accept && vector_hold_write_q;
  assign vector_request_accept =
    local_read_accept || vector_forward_accept;
  assign vector_forward_response_accept =
    arb_vector_rsp_valid && arb_vector_rsp_ready;

  /*
   * A locally generated response has priority.  A Vector engine issues one
   * memory operation at a time, so a local response and an L1 response
   * cannot both belong to live Vector operations.
   */
  always_comb begin
    if (local_rsp_valid_q) begin
      vector_rsp_valid_o = 1'b1;
      vector_rsp_rdata_o = local_rsp_data_q;
      vector_rsp_status_o = 3'd0;
      arb_vector_rsp_ready = 1'b0;
    end else begin
      vector_rsp_valid_o = arb_vector_rsp_valid;
      vector_rsp_rdata_o = arb_vector_rsp_rdata;
      vector_rsp_status_o = arb_vector_rsp_status;
      arb_vector_rsp_ready = vector_rsp_ready_i;
    end
  end

  if (L1_PORTS == 1) begin : g_serial_l1
  npu_mv_l1_arbiter #(
    .TAG_DEPTH(RESPONSE_TAG_DEPTH)
  ) u_l1_arbiter (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .matrix_req_valid_i(matrix_hold_valid_q),
    .matrix_req_ready_o(matrix_path_req_ready),
    .matrix_req_write_i(matrix_hold_write_q),
    .matrix_req_addr_i(matrix_hold_addr_q),
    .matrix_req_wdata_i(matrix_hold_wdata_q),
    .matrix_req_wstrb_i(matrix_hold_wstrb_q),
    .matrix_rsp_valid_o(matrix_rsp_valid_o),
    .matrix_rsp_ready_i(matrix_rsp_ready_i),
    .matrix_rsp_rdata_o(matrix_rsp_rdata_o),
    .matrix_rsp_status_o(matrix_rsp_status_o),
    .vector_req_valid_i(arb_vector_req_valid),
    .vector_req_ready_o(arb_vector_req_ready),
    .vector_req_write_i(vector_hold_write_q),
    .vector_req_addr_i(vector_hold_addr_q),
    .vector_req_wdata_i(vector_hold_wdata_q),
    .vector_req_wstrb_i(vector_hold_wstrb_q),
    .vector_rsp_valid_o(arb_vector_rsp_valid),
    .vector_rsp_ready_i(arb_vector_rsp_ready),
    .vector_rsp_rdata_o(arb_vector_rsp_rdata),
    .vector_rsp_status_o(arb_vector_rsp_status),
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
    .outstanding_o(outstanding_o),
    .protocol_error_o(arb_protocol_error)
  );
  end else begin : g_parallel_l1
    wire matrix_credit = matrix_meta_count_q < TAG_COUNT_W'(RESPONSE_TAG_DEPTH)
                         || matrix_response_accept;
    wire vector_credit = vector_forward_count_q < TAG_COUNT_W'(RESPONSE_TAG_DEPTH)
                         || vector_forward_response_accept;
    assign l1_req_valid_o = {arb_vector_req_valid && vector_credit,
                             matrix_hold_valid_q && matrix_credit};
    assign l1_req_write_o = {vector_hold_write_q, matrix_hold_write_q};
    assign l1_req_addr_o = {vector_hold_addr_q, matrix_hold_addr_q};
    assign l1_req_wdata_o = {vector_hold_wdata_q, matrix_hold_wdata_q};
    assign l1_req_wstrb_o = {vector_hold_wstrb_q, matrix_hold_wstrb_q};
    assign matrix_path_req_ready = l1_req_ready_i[0] && matrix_credit;
    assign arb_vector_req_ready = l1_req_ready_i[1] && vector_credit;
    assign matrix_rsp_valid_o = l1_rsp_valid_i[0];
    assign matrix_rsp_rdata_o = l1_rsp_rdata_i[0 +: 64];
    assign matrix_rsp_status_o = l1_rsp_status_i[0 +: 3];
    assign arb_vector_rsp_valid = l1_rsp_valid_i[1];
    assign arb_vector_rsp_rdata = l1_rsp_rdata_i[64 +: 64];
    assign arb_vector_rsp_status = l1_rsp_status_i[3 +: 3];
    assign l1_rsp_ready_o = {arb_vector_rsp_ready, matrix_rsp_ready_i};
    assign outstanding_o = matrix_meta_count_q + vector_forward_count_q;
    assign arb_protocol_error = 1'b0;
  end

  assign matrix_request_accept =
    matrix_hold_valid_q && matrix_path_req_ready;
  assign matrix_response_accept =
    matrix_rsp_valid_o && matrix_rsp_ready_i;
  assign matrix_cache_fill =
    matrix_response_accept &&
    matrix_meta_count_q != 0 &&
    matrix_meta_write_q[matrix_meta_head_q] &&
    matrix_meta_fill_q[matrix_meta_head_q] &&
    matrix_rsp_status_o == 3'd0;

  assign protocol_error_o =
    arb_protocol_error || local_protocol_error_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      matrix_hold_valid_q <= 1'b0;
      matrix_hold_write_q <= 1'b0;
      matrix_hold_addr_q <= 20'd0;
      matrix_hold_wdata_q <= 64'd0;
      matrix_hold_wstrb_q <= 8'd0;
      vector_hold_valid_q <= 1'b0;
      vector_hold_write_q <= 1'b0;
      vector_hold_addr_q <= 20'd0;
      vector_hold_wdata_q <= 64'd0;
      vector_hold_wstrb_q <= 8'd0;
      vector_hold_force_l1_q <= 1'b0;
      local_rsp_valid_q <= 1'b0;
      local_rsp_data_q <= 64'd0;
      matrix_meta_head_q <= '0;
      matrix_meta_tail_q <= '0;
      matrix_meta_count_q <= '0;
      vector_forward_count_q <= '0;
      vector_write_invalidate_q <= 1'b0;
      vector_write_invalidate_addr_q <= 20'd0;
      vector_write_invalidate_mask_q <= 8'd0;
      bypass_hit_count_o <= 32'd0;
      vector_l1_count_o <= 32'd0;
      local_protocol_error_q <= 1'b0;
      for (
        integer meta_index = 0;
        meta_index < RESPONSE_TAG_DEPTH;
        meta_index++
      ) begin
        matrix_meta_write_q[meta_index] <= 1'b0;
        matrix_meta_fill_q[meta_index] <= 1'b0;
        matrix_meta_addr_q[meta_index] <= 20'd0;
        matrix_meta_data_q[meta_index] <= 64'd0;
        matrix_meta_strb_q[meta_index] <= 8'd0;
      end
    end else begin
      if (matrix_input_accept) begin
        matrix_hold_valid_q <= 1'b1;
        matrix_hold_write_q <= matrix_req_write_i;
        matrix_hold_addr_q <= matrix_req_addr_i;
        matrix_hold_wdata_q <= matrix_req_wdata_i;
        matrix_hold_wstrb_q <= matrix_req_wstrb_i;
      end else if (matrix_request_accept) begin
        matrix_hold_valid_q <= 1'b0;
      end

      if (vector_input_accept) begin
        vector_hold_valid_q <= 1'b1;
        vector_hold_write_q <= vector_req_write_i;
        vector_hold_addr_q <= vector_req_addr_i;
        vector_hold_wdata_q <= vector_req_wdata_i;
        vector_hold_wstrb_q <= vector_req_wstrb_i;
        vector_hold_force_l1_q <=
          external_write_hazard_all_i ||
          (
            external_write_hazard_valid_i &&
            external_write_hazard_addr_i[19:3] ==
              vector_req_addr_i[19:3]
          );
      end else if (vector_request_accept) begin
        vector_hold_valid_q <= 1'b0;
        vector_hold_force_l1_q <= 1'b0;
      end else if (
        vector_hold_valid_q &&
        (
          external_write_hazard_all_i ||
          (
            external_write_hazard_valid_i &&
            external_write_hazard_addr_i[19:3] ==
              vector_hold_addr_q[19:3]
          )
        )
      ) begin
        vector_hold_force_l1_q <= 1'b1;
      end

      vector_write_invalidate_q <= vector_write_accept;
      if (vector_write_accept) begin
        vector_write_invalidate_addr_q <= vector_hold_addr_q;
        vector_write_invalidate_mask_q <= vector_hold_wstrb_q;
      end

      if (local_rsp_valid_q && vector_rsp_ready_i)
        local_rsp_valid_q <= 1'b0;
      if (protocol_error_clear_i)
        local_protocol_error_q <= 1'b0;
      if (local_read_accept) begin
        local_rsp_valid_q <= 1'b1;
        local_rsp_data_q <= bypass_lookup_data;
        bypass_hit_count_o <= bypass_hit_count_o + 1'b1;
      end

      if (vector_forward_accept)
        vector_l1_count_o <= vector_l1_count_o + 1'b1;

      case ({
        vector_forward_accept,
        vector_forward_response_accept
      })
        2'b10:
          vector_forward_count_q <= vector_forward_count_q + 1'b1;
        2'b01: begin
          if (vector_forward_count_q == 0)
            local_protocol_error_q <= 1'b1;
          else
            vector_forward_count_q <= vector_forward_count_q - 1'b1;
        end
        default: begin end
      endcase

      /*
       * A later write to the same beat prevents every older pending Matrix
       * write from inserting stale data when its response eventually
       * arrives.  The newly accepted Matrix write is marked after this loop
       * and therefore remains eligible.
       */
      for (
        integer invalidate_index = 0;
        invalidate_index < RESPONSE_TAG_DEPTH;
        invalidate_index++
      ) begin
        if (
          matrix_meta_fill_q[invalidate_index] &&
          (
            bypass_clear_i || external_write_hazard_all_i ||
            (
              matrix_request_accept &&
              matrix_hold_write_q &&
              matrix_meta_addr_q[invalidate_index][19:3] ==
                matrix_hold_addr_q[19:3]
            ) ||
            (
              vector_write_accept &&
              matrix_meta_addr_q[invalidate_index][19:3] ==
                vector_hold_addr_q[19:3]
            ) ||
            (
              external_write_valid_i &&
              matrix_meta_addr_q[invalidate_index][19:3] ==
                external_write_addr_i[19:3]
            )
          )
        )
          matrix_meta_fill_q[invalidate_index] <= 1'b0;
      end

      if (matrix_request_accept) begin
        if (
          matrix_meta_count_q == TAG_COUNT_W'(RESPONSE_TAG_DEPTH) &&
          !matrix_response_accept
        )
          local_protocol_error_q <= 1'b1;
        else begin
          matrix_meta_write_q[matrix_meta_tail_q] <=
            matrix_hold_write_q;
          matrix_meta_fill_q[matrix_meta_tail_q] <=
            matrix_hold_write_q && !bypass_clear_i && !external_write_hazard_all_i;
          matrix_meta_addr_q[matrix_meta_tail_q] <=
            matrix_hold_addr_q;
          matrix_meta_data_q[matrix_meta_tail_q] <=
            matrix_hold_wdata_q;
          matrix_meta_strb_q[matrix_meta_tail_q] <=
            matrix_hold_wstrb_q;
          matrix_meta_tail_q <=
            next_matrix_meta_ptr(matrix_meta_tail_q);
        end
      end

      if (matrix_response_accept) begin
        if (matrix_meta_count_q == 0)
          local_protocol_error_q <= 1'b1;
        else
          matrix_meta_head_q <=
            next_matrix_meta_ptr(matrix_meta_head_q);
      end

      case ({matrix_request_accept, matrix_response_accept})
        2'b10: matrix_meta_count_q <= matrix_meta_count_q + 1'b1;
        2'b01: matrix_meta_count_q <= matrix_meta_count_q - 1'b1;
        default: begin end
      endcase
    end
  end

  wire unused_lookup_valid_bytes = ^bypass_lookup_valid_bytes;
  wire unused_external_hazard_low =
    ^external_write_hazard_addr_i[2:0];

  initial begin
    if (L1_PORTS != 1 && L1_PORTS != 2)
      $error("L1_PORTS must be one or two");
    if (RESPONSE_TAG_DEPTH < 2)
      $error("RESPONSE_TAG_DEPTH must be at least two");
    if (BYPASS_ENTRIES < 2)
      $error("BYPASS_ENTRIES must be at least two");
  end

endmodule
