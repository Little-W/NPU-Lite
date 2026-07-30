module npu_mv_bypass_cache #(
  parameter int unsigned ENTRIES = 8,
  localparam int unsigned ENTRY_IDX_W =
    (ENTRIES <= 1) ? 1 : $clog2(ENTRIES),
  localparam int unsigned OCCUPANCY_W =
    (ENTRIES <= 1) ? 1 : $clog2(ENTRIES + 1)
) (
  input  logic                       clk_i,
  input  logic                       reset_n,

  /*
   * matrix_write_valid_i is a snoop of an accepted Matrix write-through
   * request.  Address bits [2:0] are ignored because each entry represents
   * one aligned 64-bit L1 beat.
   */
  input  logic                       matrix_write_valid_i,
  input  logic [19:0]                matrix_write_addr_i,
  input  logic [63:0]                matrix_write_data_i,
  input  logic [7:0]                 matrix_write_strb_i,

  /*
   * A newly accepted Matrix write can target data inserted by an older
   * Matrix response in the same cycle.  This invalidation is applied after
   * the response fill so the newer request always wins.
   */
  input  logic                       matrix_request_write_valid_i,
  input  logic [19:0]                matrix_request_write_addr_i,
  input  logic [7:0]                 matrix_request_write_byte_mask_i,

  input  logic                       lookup_valid_i,
  input  logic [19:0]                lookup_addr_i,
  input  logic [7:0]                 lookup_byte_mask_i,
  input  logic                       lookup_consume_i,
  output logic                       lookup_hit_o,
  output logic [63:0]                lookup_data_o,
  output logic [7:0]                 lookup_valid_bytes_o,

  input  logic                       clear_i,
  input  logic                       external_write_valid_i,
  input  logic [19:0]                external_write_addr_i,
  input  logic [7:0]                 external_write_byte_mask_i,
  input  logic                       vector_write_valid_i,
  input  logic [19:0]                vector_write_addr_i,
  input  logic [7:0]                 vector_write_byte_mask_i,

  output logic [OCCUPANCY_W-1:0]     occupancy_o
);

  logic entry_valid_q [0:ENTRIES-1];
  logic [16:0] entry_tag_q [0:ENTRIES-1];
  logic [63:0] entry_data_q [0:ENTRIES-1];
  logic [7:0] entry_bytes_q [0:ENTRIES-1];
  logic [ENTRY_IDX_W-1:0] replace_q;

  logic entry_valid_d [0:ENTRIES-1];
  logic [16:0] entry_tag_d [0:ENTRIES-1];
  logic [63:0] entry_data_d [0:ENTRIES-1];
  logic [7:0] entry_bytes_d [0:ENTRIES-1];
  logic [ENTRY_IDX_W-1:0] replace_d;

  logic entry_stage_valid [0:ENTRIES-1];
  logic [16:0] entry_stage_tag [0:ENTRIES-1];
  logic [63:0] entry_stage_data [0:ENTRIES-1];
  logic [7:0] entry_stage_bytes [0:ENTRIES-1];
  logic [ENTRY_IDX_W-1:0] replace_stage;
  logic lookup_match_found;
  logic [ENTRY_IDX_W-1:0] lookup_index;

  wire [16:0] matrix_write_tag = matrix_write_addr_i[19:3];
  wire [16:0] matrix_request_write_tag =
    matrix_request_write_addr_i[19:3];
  wire [16:0] lookup_tag = lookup_addr_i[19:3];
  wire [16:0] external_write_tag = external_write_addr_i[19:3];
  wire [16:0] vector_write_tag = vector_write_addr_i[19:3];
  wire unused_address_low_bits = ^{
    matrix_write_addr_i[2:0],
    matrix_request_write_addr_i[2:0],
    lookup_addr_i[2:0],
    external_write_addr_i[2:0],
    vector_write_addr_i[2:0]
  };
  wire [7:0] concurrent_write_mask =
    (
      external_write_valid_i &&
      external_write_tag == matrix_write_tag ?
        external_write_byte_mask_i : 8'd0
    ) |
    (
      vector_write_valid_i &&
      vector_write_tag == matrix_write_tag ?
        vector_write_byte_mask_i : 8'd0
    );
  wire [7:0] matrix_write_effective_strb =
    matrix_write_strb_i & ~concurrent_write_mask;

  function automatic logic [ENTRY_IDX_W-1:0] next_entry(
    input logic [ENTRY_IDX_W-1:0] current
  );
    if (current == ENTRY_IDX_W'(ENTRIES - 1))
      return '0;
    return current + 1'b1;
  endfunction

  /*
   * First form the state visible to lookup from completed transactions.
   * An external write and a Matrix response to the same beat can occur
   * together.  Bytes covered by the external write are excluded from the
   * response fill so older data cannot be returned.
   */
  always_comb begin : build_fill_state
    logic fill_match_found;
    logic fill_invalid_found;
    logic [ENTRY_IDX_W-1:0] fill_match_index;
    logic [ENTRY_IDX_W-1:0] fill_invalid_index;
    logic [ENTRY_IDX_W-1:0] fill_index;

    for (integer entry = 0; entry < ENTRIES; entry++) begin
      entry_stage_valid[entry] = entry_valid_q[entry];
      entry_stage_tag[entry] = entry_tag_q[entry];
      entry_stage_data[entry] = entry_data_q[entry];
      entry_stage_bytes[entry] = entry_bytes_q[entry];
    end
    replace_stage = replace_q;

    fill_match_found = 1'b0;
    fill_invalid_found = 1'b0;
    fill_match_index = '0;
    fill_invalid_index = '0;
    fill_index = '0;

    if (clear_i) begin
      for (integer entry = 0; entry < ENTRIES; entry++) begin
        entry_stage_valid[entry] = 1'b0;
        entry_stage_bytes[entry] = 8'd0;
      end
      replace_stage = '0;
    end else begin
      if (external_write_valid_i) begin
        for (integer entry = 0; entry < ENTRIES; entry++) begin
          if (
            entry_stage_valid[entry] &&
            entry_stage_tag[entry] == external_write_tag
          ) begin
            entry_stage_bytes[entry] =
              entry_stage_bytes[entry] &
              ~external_write_byte_mask_i;
            if (entry_stage_bytes[entry] == 0)
              entry_stage_valid[entry] = 1'b0;
          end
        end
      end
      if (vector_write_valid_i) begin
        for (integer entry = 0; entry < ENTRIES; entry++) begin
          if (
            entry_stage_valid[entry] &&
            entry_stage_tag[entry] == vector_write_tag
          ) begin
            entry_stage_bytes[entry] =
              entry_stage_bytes[entry] &
              ~vector_write_byte_mask_i;
            if (entry_stage_bytes[entry] == 0)
              entry_stage_valid[entry] = 1'b0;
          end
        end
      end

      for (integer entry = 0; entry < ENTRIES; entry++) begin
        if (
          !fill_match_found &&
          entry_stage_valid[entry] &&
          entry_stage_tag[entry] == matrix_write_tag
        ) begin
          fill_match_found = 1'b1;
          fill_match_index = ENTRY_IDX_W'(entry);
        end
        if (!fill_invalid_found && !entry_stage_valid[entry]) begin
          fill_invalid_found = 1'b1;
          fill_invalid_index = ENTRY_IDX_W'(entry);
        end
      end

      fill_index =
        fill_match_found ? fill_match_index :
        fill_invalid_found ? fill_invalid_index : replace_stage;

      if (
        matrix_write_valid_i &&
        matrix_write_effective_strb != 0
      ) begin
        if (!fill_match_found) begin
          entry_stage_valid[fill_index] = 1'b1;
          entry_stage_tag[fill_index] = matrix_write_tag;
          entry_stage_data[fill_index] = 64'd0;
          entry_stage_bytes[fill_index] = 8'd0;
          replace_stage = next_entry(fill_index);
        end
        for (integer byte_lane = 0; byte_lane < 8; byte_lane++) begin
          if (matrix_write_effective_strb[byte_lane])
            entry_stage_data[fill_index][byte_lane * 8 +: 8] =
              matrix_write_data_i[byte_lane * 8 +: 8];
        end
        entry_stage_bytes[fill_index] =
          entry_stage_bytes[fill_index] |
          matrix_write_effective_strb;
      end
    end
  end

  /*
   * Lookup uses only the state captured at the preceding clock edge.
   * Same-cycle fills and state updates take effect on the following lookup.
   * External and Vector writes suppress a matching hit immediately so a
   * request cannot consume bytes that are being invalidated.
   */
  always_comb begin : form_lookup
    lookup_match_found = 1'b0;
    lookup_index = '0;
    lookup_hit_o = 1'b0;
    lookup_data_o = 64'd0;
    lookup_valid_bytes_o = 8'd0;

    for (integer entry = 0; entry < ENTRIES; entry++) begin
      if (
        !lookup_match_found &&
        entry_valid_q[entry] &&
        entry_tag_q[entry] == lookup_tag
      ) begin
        lookup_match_found = 1'b1;
        lookup_index = ENTRY_IDX_W'(entry);
      end
    end

    if (
      lookup_valid_i &&
      lookup_match_found &&
      !clear_i &&
      !(
        external_write_valid_i &&
        external_write_tag == lookup_tag
      ) &&
      !(
        vector_write_valid_i &&
        vector_write_tag == lookup_tag
      )
    ) begin
      lookup_data_o = entry_data_q[lookup_index];
      lookup_valid_bytes_o = entry_bytes_q[lookup_index];
      lookup_hit_o =
        lookup_byte_mask_i != 0 &&
        (entry_bytes_q[lookup_index] & lookup_byte_mask_i) ==
          lookup_byte_mask_i;
    end
  end

  /*
   * Build the registered state after lookup consumption, then apply a
   * newly accepted Matrix write last.  A newer request therefore removes
   * any overlapping bytes inserted by an older response in this cycle.
   */
  always_comb begin : update_registered_state
    logic [7:0] remaining_bytes;

    for (integer entry = 0; entry < ENTRIES; entry++) begin
      entry_valid_d[entry] = entry_stage_valid[entry];
      entry_tag_d[entry] = entry_stage_tag[entry];
      entry_data_d[entry] = entry_stage_data[entry];
      entry_bytes_d[entry] = entry_stage_bytes[entry];
    end
    replace_d = replace_stage;
    remaining_bytes = 8'd0;

    if (
      !clear_i &&
      lookup_valid_i &&
      lookup_consume_i &&
      lookup_hit_o
    ) begin
      remaining_bytes =
        entry_bytes_d[lookup_index] & ~lookup_byte_mask_i;
      entry_bytes_d[lookup_index] = remaining_bytes;
      if (remaining_bytes == 0)
        entry_valid_d[lookup_index] = 1'b0;
    end

    if (!clear_i && matrix_request_write_valid_i) begin
      for (integer entry = 0; entry < ENTRIES; entry++) begin
        if (
          entry_valid_d[entry] &&
          entry_tag_d[entry] == matrix_request_write_tag
        ) begin
          entry_bytes_d[entry] =
            entry_bytes_d[entry] &
            ~matrix_request_write_byte_mask_i;
          if (entry_bytes_d[entry] == 0)
            entry_valid_d[entry] = 1'b0;
        end
      end
    end
  end

  always_comb begin
    occupancy_o = '0;
    for (integer entry = 0; entry < ENTRIES; entry++)
      if (entry_valid_q[entry])
        occupancy_o = occupancy_o + 1'b1;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      replace_q <= '0;
      for (integer entry = 0; entry < ENTRIES; entry++) begin
        entry_valid_q[entry] <= 1'b0;
        entry_tag_q[entry] <= 17'd0;
        entry_data_q[entry] <= 64'd0;
        entry_bytes_q[entry] <= 8'd0;
      end
    end else begin
      replace_q <= replace_d;
      for (integer entry = 0; entry < ENTRIES; entry++) begin
        entry_valid_q[entry] <= entry_valid_d[entry];
        entry_tag_q[entry] <= entry_tag_d[entry];
        entry_data_q[entry] <= entry_data_d[entry];
        entry_bytes_q[entry] <= entry_bytes_d[entry];
      end
    end
  end

  initial begin
    if (ENTRIES < 2)
      $error("ENTRIES must be at least two");
  end

endmodule
