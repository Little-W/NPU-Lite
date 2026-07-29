module npu_matrix_outer_accum_bank (
  input  logic          clk_i,

  input  logic          clear_i,

  input  logic          load_valid_i,
  input  logic [1:0]    load_row_i,
  input  logic [3:0]    load_col_i,
  input  logic [63:0]   load_data_i,

  input  logic          add_valid_i,
  input  logic [1:0]    dtype_i,
  input  logic [2:0]    lanes_per_group_i,
  input  logic [2:0]    col_bundle_count_i,
  input  logic [255:0]  add_segments_i,
  output logic          add_ready_o,
  output logic          add_busy_o,
  output logic          add_last_cycle_o,

  input  logic [1:0]    read_row_i,
  input  logic [3:0]    read_col_i,
  output logic signed [63:0] read_data_o
);

  import npu_engine_pkg::*;

  /*
   * Every supported tile contains no more than sixteen live outputs:
   *
   *   four rows x one column bundle
   *   two rows  x two column bundles
   *   one row   x four column bundles
   *
   * A physical entry is therefore identified by arithmetic group and lane.
   * The logical row/column coordinates are converted only at the load and
   * read ports.  The block update path writes all active entries directly,
   * without a variable-indexed 4 x 16 register array.
   */
  logic signed [63:0] accum_q [0:3][0:3];
  logic [47:0] add_tail_q [0:3];
  logic add_busy_q;
  logic [1:0] add_lane_q;
  logic [1:0] add_dtype_q;
  logic [2:0] add_lanes_q;

  function automatic logic [1:0] position_group(
    input logic [1:0] row_value,
    input logic [3:0] col_value,
    input logic [2:0] bundle_count,
    input logic [2:0] lanes_per_group
  );
    begin
      case (bundle_count)
        3'd1:
          return row_value[1:0];
        3'd2: begin
          case (lanes_per_group)
            3'd1:
              return {row_value[0], col_value[0]};
            3'd2:
              return {row_value[0], col_value[1]};
            default:
              return {row_value[0], col_value[2]};
          endcase
        end
        default: begin
          case (lanes_per_group)
            3'd1:
              return col_value[1:0];
            3'd2:
              return col_value[2:1];
            default:
              return col_value[3:2];
          endcase
        end
      endcase
    end
  endfunction

  function automatic logic [1:0] position_lane(
    input logic [1:0] col_value,
    input logic [2:0] lanes_per_group
  );
    begin
      case (lanes_per_group)
        3'd1:
          return 2'd0;
        3'd2:
          return {1'b0, col_value[0]};
        default:
          return col_value[1:0];
      endcase
    end
  endfunction

  wire [1:0] load_group = position_group(
    load_row_i,
    load_col_i,
    col_bundle_count_i,
    lanes_per_group_i
  );
  wire [1:0] load_lane = position_lane(
    load_col_i[1:0],
    lanes_per_group_i
  );
  wire [1:0] read_group = position_group(
    read_row_i,
    read_col_i,
    col_bundle_count_i,
    lanes_per_group_i
  );
  wire [1:0] read_lane = position_lane(
    read_col_i[1:0],
    lanes_per_group_i
  );
  wire [3:0] read_index = {read_group, read_lane};

  always_comb begin
    case (read_index)
      4'h0: read_data_o = accum_q[0][0];
      4'h1: read_data_o = accum_q[0][1];
      4'h2: read_data_o = accum_q[0][2];
      4'h3: read_data_o = accum_q[0][3];
      4'h4: read_data_o = accum_q[1][0];
      4'h5: read_data_o = accum_q[1][1];
      4'h6: read_data_o = accum_q[1][2];
      4'h7: read_data_o = accum_q[1][3];
      4'h8: read_data_o = accum_q[2][0];
      4'h9: read_data_o = accum_q[2][1];
      4'ha: read_data_o = accum_q[2][2];
      4'hb: read_data_o = accum_q[2][3];
      4'hc: read_data_o = accum_q[3][0];
      4'hd: read_data_o = accum_q[3][1];
      4'he: read_data_o = accum_q[3][2];
      default: read_data_o = accum_q[3][3];
    endcase
  end

  wire lanes_supported =
    lanes_per_group_i == 3'd1 ||
    lanes_per_group_i == 3'd2 ||
    lanes_per_group_i == 3'd4;

  assign add_ready_o =
    !add_busy_q &&
    !clear_i &&
    !load_valid_i &&
    lanes_supported;
  assign add_busy_o = add_busy_q;

  wire add_start = add_valid_i && add_ready_o;
  wire busy_step =
    add_busy_q &&
    !clear_i &&
    !load_valid_i;
  wire add_step = add_start || busy_step;
  wire [1:0] active_add_lane =
    add_busy_q ? add_lane_q : 2'd0;
  wire [1:0] active_add_dtype =
    add_busy_q ? add_dtype_q : dtype_i;
  wire [2:0] active_add_lanes =
    add_busy_q ? add_lanes_q : lanes_per_group_i;
  wire active_add_last =
    {1'b0, active_add_lane} + 1'b1 >= active_add_lanes;

  /*
   * add_last_cycle_o is asserted before the edge that writes the final lane.
   * A caller may change add_segments_i after the accepting edge because all
   * later lanes use add_tail_q.
   */
  assign add_last_cycle_o = add_step && active_add_last;

  always_ff @(posedge clk_i) begin
    if (clear_i) begin
      add_busy_q <= 1'b0;
      add_lane_q <= 2'd0;
      add_dtype_q <= NPU_DTYPE_INT4;
      add_lanes_q <= 3'd1;
      for (integer group = 0; group < 4; group++)
        add_tail_q[group] <= 48'd0;
    end else if (add_start) begin
      add_dtype_q <= dtype_i;
      add_lanes_q <= lanes_per_group_i;
      for (integer group = 0; group < 4; group++)
        add_tail_q[group] <=
          add_segments_i[group * 64 + 16 +: 48];
      if (active_add_last) begin
        add_busy_q <= 1'b0;
        add_lane_q <= 2'd0;
      end else begin
        add_busy_q <= 1'b1;
        add_lane_q <= 2'd1;
      end
    end else if (busy_step) begin
      if (active_add_last) begin
        add_busy_q <= 1'b0;
        add_lane_q <= 2'd0;
      end else begin
        add_lane_q <= add_lane_q + 1'b1;
      end
    end
  end

  /*
   * Four arithmetic groups advance together.  A group owns one 64-bit adder;
   * INT8 and INT4 reuse that adder across two or four lane cycles.
   */
  for (genvar group = 0; group < 4; group++) begin : g_group
    logic signed [63:0] active_accum;
    logic signed [63:0] active_add_value;
    logic signed [63:0] active_sum;

    always_comb begin
      case (active_add_lane)
        2'd0: active_accum = accum_q[group][0];
        2'd1: active_accum = accum_q[group][1];
        2'd2: active_accum = accum_q[group][2];
        default: active_accum = accum_q[group][3];
      endcase

      case (active_add_dtype)
        NPU_DTYPE_INT16:
          active_add_value = $signed(
            add_segments_i[group * 64 +: 64]
          );
        NPU_DTYPE_INT8: begin
          if (active_add_lane == 0)
            active_add_value = {
              {32{add_segments_i[group * 64 + 31]}},
              add_segments_i[group * 64 +: 32]
            };
          else
            active_add_value = {
              {32{add_tail_q[group][47]}},
              add_tail_q[group][47:16]
            };
        end
        default: begin
          case (active_add_lane)
            2'd0:
              active_add_value = {
                {48{add_segments_i[group * 64 + 15]}},
                add_segments_i[group * 64 +: 16]
              };
            2'd1:
              active_add_value = {
                {48{add_tail_q[group][15]}},
                add_tail_q[group][15:0]
              };
            2'd2:
              active_add_value = {
                {48{add_tail_q[group][31]}},
                add_tail_q[group][31:16]
              };
            default:
              active_add_value = {
                {48{add_tail_q[group][47]}},
                add_tail_q[group][47:32]
              };
          endcase
        end
      endcase

      active_sum = active_accum + active_add_value;
    end

    always_ff @(posedge clk_i) begin
      if (clear_i) begin
        accum_q[group][0] <= 64'sd0;
        accum_q[group][1] <= 64'sd0;
        accum_q[group][2] <= 64'sd0;
        accum_q[group][3] <= 64'sd0;
      end else if (load_valid_i && load_group == group) begin
        case (load_lane)
          2'd0: accum_q[group][0] <= $signed(load_data_i);
          2'd1: accum_q[group][1] <= $signed(load_data_i);
          2'd2: accum_q[group][2] <= $signed(load_data_i);
          default: accum_q[group][3] <= $signed(load_data_i);
        endcase
      end else if (add_step) begin
        case (active_add_lane)
          2'd0: accum_q[group][0] <= active_sum;
          2'd1: accum_q[group][1] <= active_sum;
          2'd2: accum_q[group][2] <= active_sum;
          default: accum_q[group][3] <= active_sum;
        endcase
      end
    end
  end

endmodule
