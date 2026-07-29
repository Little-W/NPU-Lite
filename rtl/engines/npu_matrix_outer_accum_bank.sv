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

  for (genvar group = 0; group < 4; group++) begin : g_group
    for (genvar lane = 0; lane < 4; lane++) begin : g_lane
      logic signed [63:0] add_value;
      always_comb begin
        case (dtype_i)
          NPU_DTYPE_INT16:
            add_value = $signed(
              add_segments_i[group * 64 +: 64]
            );
          NPU_DTYPE_INT8: begin
            if (lane == 0)
              add_value = {
                {32{add_segments_i[group * 64 + 31]}},
                add_segments_i[group * 64 +: 32]
              };
            else
              add_value = {
                {32{add_segments_i[group * 64 + 63]}},
                add_segments_i[group * 64 + 32 +: 32]
              };
          end
          default: begin
            case (lane)
              0:
                add_value = {
                  {48{add_segments_i[group * 64 + 15]}},
                  add_segments_i[group * 64 +: 16]
                };
              1:
                add_value = {
                  {48{add_segments_i[group * 64 + 31]}},
                  add_segments_i[group * 64 + 16 +: 16]
                };
              2:
                add_value = {
                  {48{add_segments_i[group * 64 + 47]}},
                  add_segments_i[group * 64 + 32 +: 16]
                };
              default:
                add_value = {
                  {48{add_segments_i[group * 64 + 63]}},
                  add_segments_i[group * 64 + 48 +: 16]
                };
            endcase
          end
        endcase
      end

      always_ff @(posedge clk_i) begin
        if (clear_i)
          accum_q[group][lane] <= 64'sd0;
        else if (
          load_valid_i &&
          load_group == group &&
          load_lane == lane
        )
          accum_q[group][lane] <= $signed(load_data_i);
        else if (
          add_valid_i &&
          lane < lanes_per_group_i
        )
          accum_q[group][lane] <=
            accum_q[group][lane] + add_value;
      end
    end
  end

endmodule
