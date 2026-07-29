`timescale 1ns/1ps

module tb_npu_matrix_outer_accum_bank;

  import npu_engine_pkg::*;

  logic clk;
  logic clear;
  logic load_valid;
  logic [1:0] load_row;
  logic [3:0] load_col;
  logic [63:0] load_data;
  logic add_valid;
  logic [1:0] dtype;
  logic [2:0] lanes_per_group;
  logic [2:0] col_bundle_count;
  logic [255:0] add_segments;
  logic add_ready;
  logic add_busy;
  logic add_last_cycle;
  logic [1:0] read_row;
  logic [3:0] read_col;
  logic signed [63:0] read_data;

  npu_matrix_outer_accum_bank #(
    .BASE_MUL_ROWS(8),
    .BASE_MUL_COLS(8)
  ) dut (
    .clk_i(clk),
    .clear_i(clear),
    .load_valid_i(load_valid),
    .load_row_i(load_row),
    .load_col_i(load_col),
    .load_data_i(load_data),
    .add_valid_i(add_valid),
    .dtype_i(dtype),
    .lanes_per_group_i(lanes_per_group),
    .col_bundle_count_i(col_bundle_count),
    .add_segments_i(add_segments),
    .add_ready_o(add_ready),
    .add_busy_o(add_busy),
    .add_last_cycle_o(add_last_cycle),
    .read_row_i(read_row),
    .read_col_i(read_col),
    .read_data_o(read_data)
  );

  always #5 clk = ~clk;

  function automatic logic signed [63:0] integer_to_s64(
    input integer value
  );
    return {{32{value[31]}}, value[31:0]};
  endfunction

  task automatic clear_bank;
    begin
      @(negedge clk);
      clear = 1'b1;
      load_valid = 1'b0;
      add_valid = 1'b0;
      @(posedge clk);
      #1;
      @(negedge clk);
      clear = 1'b0;
    end
  endtask

  task automatic load_output(
    input logic [1:0] row_value,
    input logic [3:0] col_value,
    input logic signed [63:0] data_value
  );
    begin
      @(negedge clk);
      load_row = row_value;
      load_col = col_value;
      load_data = data_value;
      load_valid = 1'b1;
      @(posedge clk);
      #1;
      @(negedge clk);
      load_valid = 1'b0;
    end
  endtask

  task automatic add_block(
    input logic [255:0] segment_value
  );
    integer lane_cycle;
    integer accepted_lanes;
    logic [1:0] accepted_dtype;
    begin
      @(negedge clk);
      if (!add_ready)
        $fatal(1, "accumulator not ready before block add");
      accepted_lanes = {29'd0, lanes_per_group};
      accepted_dtype = dtype;
      add_segments = segment_value;
      add_valid = 1'b1;
      #1;
      if (
        add_last_cycle !==
        (accepted_lanes == 1)
      )
        $fatal(
          1,
          "first lane last=%0b lanes=%0d",
          add_last_cycle,
          lanes_per_group
        );
      @(posedge clk);
      #1;
      add_valid = 1'b0;
      add_segments = ~segment_value;
      dtype =
        accepted_dtype == NPU_DTYPE_INT4
          ? NPU_DTYPE_INT16 : NPU_DTYPE_INT4;
      lanes_per_group = 3'd3;
      for (lane_cycle = 1;
           lane_cycle < accepted_lanes;
           lane_cycle++) begin
        @(negedge clk);
        if (!add_busy || add_ready)
          $fatal(
            1,
            "busy/ready mismatch lane=%0d busy=%0b ready=%0b",
            lane_cycle,
            add_busy,
            add_ready
          );
        if (
          add_last_cycle !==
          (lane_cycle == accepted_lanes - 1)
        )
          $fatal(
            1,
            "last_cycle lane=%0d lanes=%0d value=%0b",
            lane_cycle,
            accepted_lanes,
            add_last_cycle
          );
        @(posedge clk);
        #1;
      end
      if (add_busy)
        $fatal(
          1,
          "accumulator remained busy after lane updates"
        );
      dtype = accepted_dtype;
      lanes_per_group = accepted_lanes[2:0];
      #1;
      if (!add_ready)
        $fatal(1, "accumulator did not return ready");
    end
  endtask

  task automatic expect_output(
    input logic [1:0] row_value,
    input logic [3:0] col_value,
    input logic signed [63:0] expected_value,
    input string test_name
  );
    begin
      read_row = row_value;
      read_col = col_value;
      #1;
      if (read_data !== expected_value)
        $fatal(
          1,
          "%s row=%0d col=%0d got=%0d expected=%0d",
          test_name,
          row_value,
          col_value,
          read_data,
          expected_value
        );
    end
  endtask

  task automatic run_layout_case(
    input logic [1:0] case_dtype,
    input integer case_lanes,
    input integer case_bundles,
    input integer case_rows,
    input integer case_cols,
    input string test_name
  );
    logic [255:0] segments;
    integer row;
    integer col;
    integer group;
    integer lane;
    integer delta;
    integer initial_value;
    begin
      dtype = case_dtype;
      lanes_per_group = case_lanes[2:0];
      col_bundle_count = case_bundles[2:0];
      clear_bank();

      for (row = 0; row < case_rows; row++)
        for (col = 0; col < case_cols; col++) begin
          initial_value =
            5000 + case_dtype * 1000 +
            case_bundles * 100 + row * 16 + col;
          load_output(
            row[1:0],
            col[3:0],
            integer_to_s64(initial_value)
          );
        end

      segments = 256'd0;
      for (group = 0; group < 4; group++)
        for (lane = 0; lane < case_lanes; lane++) begin
          delta = group * 4 + lane + 1;
          if ((group + lane) % 2 != 0)
            delta = -delta;
          case (case_dtype)
            NPU_DTYPE_INT16:
              segments[group * 64 +: 64] =
                integer_to_s64(delta);
            NPU_DTYPE_INT8:
              segments[
                group * 64 + lane * 32 +: 32
              ] = delta[31:0];
            default:
              segments[
                group * 64 + lane * 16 +: 16
              ] = delta[15:0];
          endcase
        end
      add_block(segments);

      for (row = 0; row < case_rows; row++)
        for (col = 0; col < case_cols; col++) begin
          if (case_bundles == 1)
            group = row;
          else if (case_bundles == 2)
            group = row * 2 + col / case_lanes;
          else
            group = col / case_lanes;
          lane = col % case_lanes;
          delta = group * 4 + lane + 1;
          if ((group + lane) % 2 != 0)
            delta = -delta;
          initial_value =
            5000 + case_dtype * 1000 +
            case_bundles * 100 + row * 16 + col;
          expect_output(
            row[1:0],
            col[3:0],
            integer_to_s64(initial_value + delta),
            test_name
          );
        end
    end
  endtask

  initial begin
    logic [255:0] segments;
    integer row;
    integer col;
    integer group;
    integer lane;
    integer delta;
    integer initial_value;

    clk = 1'b0;
    clear = 1'b0;
    load_valid = 1'b0;
    load_row = 2'd0;
    load_col = 4'd0;
    load_data = 64'd0;
    add_valid = 1'b0;
    dtype = NPU_DTYPE_INT16;
    lanes_per_group = 3'd1;
    col_bundle_count = 3'd4;
    add_segments = 256'd0;
    read_row = 2'd0;
    read_col = 4'd0;

    for (lane = 0; lane < 8; lane++) begin
      if (lane != 1 && lane != 2 && lane != 4) begin
        lanes_per_group = lane[2:0];
        #1;
        if (add_ready)
          $fatal(
            1,
            "unsupported lane count accepted lanes=%0d",
            lane
          );
      end
    end
    lanes_per_group = 3'd1;

    /*
     * INT16 with one matrix row uses four groups as four output columns.
     * Only three columns are checked to model a short final N tile.
     */
    clear_bank();
    for (col = 0; col < 3; col++)
      load_output(
        2'd0,
        col[3:0],
        integer_to_s64(100 + col)
      );

    segments = 256'd0;
    for (group = 0; group < 4; group++) begin
      delta = group[0] ? -(group + 3) : group + 3;
      segments[group * 64 +: 64] = integer_to_s64(delta);
    end
    add_block(segments);
    for (col = 0; col < 3; col++) begin
      delta = col[0] ? -(col + 3) : col + 3;
      expect_output(
        2'd0,
        col[3:0],
        integer_to_s64(100 + col + delta),
        "INT16 first add"
      );
    end

    add_block(segments);
    for (col = 0; col < 3; col++) begin
      delta = col[0] ? -(col + 3) : col + 3;
      expect_output(
        2'd0,
        col[3:0],
        integer_to_s64(100 + col + 2 * delta),
        "INT16 second add"
      );
    end

    /*
     * INT8 with two matrix rows uses two groups per row and two output
     * columns per group.  Sequential loads represent local partial sums.
     */
    dtype = NPU_DTYPE_INT8;
    lanes_per_group = 3'd2;
    col_bundle_count = 3'd2;
    clear_bank();
    for (row = 0; row < 2; row++)
      for (col = 0; col < 3; col++) begin
        initial_value = 200 + row * 16 + col;
        load_output(
          row[1:0],
          col[3:0],
          integer_to_s64(initial_value)
        );
      end

    segments = 256'd0;
    for (group = 0; group < 4; group++) begin
      segments[group * 64 +: 32] = 32'sd20 + group;
      segments[group * 64 + 32 +: 32] = -(32'sd30 + group);
    end
    add_block(segments);
    for (row = 0; row < 2; row++)
      for (col = 0; col < 3; col++) begin
        group = row * 2 + (col >> 1);
        lane = col & 1;
        delta = lane == 0 ? 20 + group : -(30 + group);
        initial_value = 200 + row * 16 + col;
        expect_output(
          row[1:0],
          col[3:0],
          integer_to_s64(initial_value + delta),
          "INT8 load then add"
        );
      end

    /*
     * INT4 with four matrix rows assigns one group to each row and four
     * lanes to adjacent columns.  Three columns model a short final N tile.
     */
    dtype = NPU_DTYPE_INT4;
    lanes_per_group = 3'd4;
    col_bundle_count = 3'd1;
    clear_bank();
    for (row = 0; row < 4; row++)
      for (col = 0; col < 3; col++) begin
        initial_value = 1000 + row * 32 + col;
        load_output(
          row[1:0],
          col[3:0],
          integer_to_s64(initial_value)
        );
      end

    segments = 256'd0;
    for (group = 0; group < 4; group++)
      for (lane = 0; lane < 4; lane++) begin
        delta = group * 4 + lane + 1;
        if (lane[0])
          delta = -delta;
        segments[group * 64 + lane * 16 +: 16] =
          delta[15:0];
      end
    add_block(segments);
    add_block(segments);
    for (row = 0; row < 4; row++)
      for (col = 0; col < 3; col++) begin
        delta = row * 4 + col + 1;
        if (col[0])
          delta = -delta;
        initial_value = 1000 + row * 32 + col;
        expect_output(
          row[1:0],
          col[3:0],
          integer_to_s64(initial_value + 2 * delta),
          "INT4 two adds"
        );
      end

    clear_bank();
    for (row = 0; row < 4; row++)
      for (col = 0; col < 4; col++)
        expect_output(
          row[1:0],
          col[3:0],
          64'sd0,
          "tile clear"
        );

    /*
     * Sweep every row/column group arrangement.  Each case checks a short
     * final N tile where the arrangement has more than one output column.
     */
    run_layout_case(
      NPU_DTYPE_INT16, 1, 1, 4, 1,
      "INT16 four-row layout"
    );
    run_layout_case(
      NPU_DTYPE_INT16, 1, 2, 2, 1,
      "INT16 two-row tail"
    );
    run_layout_case(
      NPU_DTYPE_INT16, 1, 4, 1, 3,
      "INT16 one-row tail"
    );
    run_layout_case(
      NPU_DTYPE_INT8, 2, 1, 4, 1,
      "INT8 four-row tail"
    );
    run_layout_case(
      NPU_DTYPE_INT8, 2, 2, 2, 3,
      "INT8 two-row tail"
    );
    run_layout_case(
      NPU_DTYPE_INT8, 2, 4, 1, 7,
      "INT8 one-row tail"
    );
    run_layout_case(
      NPU_DTYPE_INT4, 4, 1, 4, 3,
      "INT4 four-row tail"
    );
    run_layout_case(
      NPU_DTYPE_INT4, 4, 2, 2, 7,
      "INT4 two-row tail"
    );
    run_layout_case(
      NPU_DTYPE_INT4, 4, 4, 1, 15,
      "INT4 one-row tail"
    );

    $display("tb_npu_matrix_outer_accum_bank PASS");
    $finish;
  end

endmodule
