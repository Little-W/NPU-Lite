module npu_matrix_outer_accum_bank #(
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64,
  localparam int unsigned GROUP_INDEX_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT),
  localparam int unsigned ROW_INDEX_W = GROUP_INDEX_W,
  localparam int unsigned COL_INDEX_W =
    (GROUP_COUNT * 4 <= 1) ? 1 : $clog2(GROUP_COUNT * 4),
  localparam int unsigned BUNDLE_COUNT_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT + 1)
) (
  input  logic          clk_i,

  input  logic          clear_i,

  input  logic          load_valid_i,
  input  logic [ROW_INDEX_W-1:0] load_row_i,
  input  logic [COL_INDEX_W-1:0] load_col_i,
  input  logic [63:0]   load_data_i,

  input  logic          add_valid_i,
  input  logic [1:0]    dtype_i,
  input  logic [2:0]    lanes_per_group_i,
  input  logic [BUNDLE_COUNT_W-1:0] col_bundle_count_i,
  input  logic [GROUP_OPERAND_W-1:0] add_segments_i,
  output logic          add_ready_o,
  output logic          add_busy_o,
  output logic          add_last_cycle_o,

  input  logic [ROW_INDEX_W-1:0] read_row_i,
  input  logic [COL_INDEX_W-1:0] read_col_i,
  output logic signed [63:0] read_data_o
);

  import npu_engine_pkg::*;

  /*
   * Every group owns up to four output lanes.  The configured groups are
   * divided between rows and column bundles.
   *
   * A physical entry is therefore identified by arithmetic group and lane.
   * The logical row/column coordinates are converted only at the load and
   * read ports.  The block update path writes all active entries directly.
   */
  logic signed [63:0] accum_q [0:GROUP_COUNT-1][0:3];
  logic [47:0] add_tail_q [0:GROUP_COUNT-1];
  logic add_busy_q;
  logic [1:0] add_lane_q;
  logic [1:0] add_dtype_q;
  logic [2:0] add_lanes_q;

  initial begin : check_accumulator_parameters
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Outer accumulator supports 4 to 16 groups");
    if ((GROUP_COUNT & (GROUP_COUNT - 1)) != 0)
      $fatal(1, "Outer accumulator group count must be a power of 2");
  end

  function automatic logic [GROUP_INDEX_W-1:0] position_group(
    input logic [ROW_INDEX_W-1:0] row_value,
    input logic [COL_INDEX_W-1:0] col_value,
    input logic [BUNDLE_COUNT_W-1:0] bundle_count,
    input logic [2:0] lanes_per_group
  );
    logic [GROUP_INDEX_W-1:0] bundle_index;
    begin
      case (lanes_per_group)
        3'd1:
          bundle_index = GROUP_INDEX_W'(col_value);
        3'd2:
          bundle_index = GROUP_INDEX_W'(col_value >> 1);
        default:
          bundle_index = GROUP_INDEX_W'(col_value >> 2);
      endcase

      case (int'(bundle_count))
        1:
          return row_value;
        2:
          return (row_value << 1) + bundle_index;
        4:
          return (row_value << 2) + bundle_index;
        8:
          return (row_value << 3) + bundle_index;
        16:
          return (row_value << 4) + bundle_index;
        default:
          return '0;
      endcase
    end
  endfunction

/* verilator lint_off UNUSEDSIGNAL */
  function automatic logic [1:0] position_lane(
    input logic [COL_INDEX_W-1:0] col_value,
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
/* verilator lint_on UNUSEDSIGNAL */

  wire [GROUP_INDEX_W-1:0] load_group = position_group(
    load_row_i,
    load_col_i,
    col_bundle_count_i,
    lanes_per_group_i
  );
  wire [1:0] load_lane = position_lane(
    load_col_i,
    lanes_per_group_i
  );
  wire [GROUP_INDEX_W-1:0] read_group = position_group(
    read_row_i,
    read_col_i,
    col_bundle_count_i,
    lanes_per_group_i
  );
  wire [1:0] read_lane = position_lane(
    read_col_i,
    lanes_per_group_i
  );
  always_comb
    read_data_o = accum_q[read_group][read_lane];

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
      for (integer group = 0; group < GROUP_COUNT; group++)
        add_tail_q[group] <= 48'd0;
    end else if (add_start) begin
      add_dtype_q <= dtype_i;
      add_lanes_q <= lanes_per_group_i;
      for (integer group = 0; group < GROUP_COUNT; group++)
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
   * The arithmetic groups advance together.  A group owns one 64-bit adder;
   * INT8 and INT4 reuse that adder across two or four lane cycles.
   */
  for (genvar group = 0;
       group < GROUP_COUNT;
       group++) begin : g_group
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
