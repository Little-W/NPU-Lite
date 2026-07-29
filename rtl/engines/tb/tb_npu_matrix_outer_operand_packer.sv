`timescale 1ns/1ps

module tb_npu_matrix_outer_operand_packer;

  import npu_engine_pkg::*;

  localparam integer RANDOM_CASES_PER_LAYOUT = 128;

  logic [1:0] dtype;
  logic [2:0] col_bundle_count;
  logic [255:0] a_local;
  logic [1023:0] b_local;
  logic [255:0] operand_a;
  logic [255:0] operand_b;
  logic [31:0] rng_state;
  integer checked_cases;
  integer checked_fields;
  integer tail_cases;
  integer vector_matrix_cases;

  npu_matrix_outer_operand_packer dut (
    .dtype_i(dtype),
    .col_bundle_count_i(col_bundle_count),
    .a_local_i(a_local),
    .b_local_i(b_local),
    .operand_a_o(operand_a),
    .operand_b_o(operand_b)
  );

  function automatic logic [1:0] dtype_for_index(
    input integer index
  );
    case (index)
      0: return NPU_DTYPE_INT16;
      1: return NPU_DTYPE_INT8;
      default: return NPU_DTYPE_INT4;
    endcase
  endfunction

  function automatic integer lanes_for_dtype(
    input logic [1:0] dtype_value
  );
    case (dtype_value)
      NPU_DTYPE_INT16: return 1;
      NPU_DTYPE_INT8: return 2;
      default: return 4;
    endcase
  endfunction

  function automatic logic [31:0] next_random(
    input logic [31:0] state
  );
    return state * 32'd1664525 + 32'd1013904223;
  endfunction

  task automatic randomize_inputs;
    integer word_index;
    begin
      for (word_index = 0; word_index < 8; word_index++) begin
        rng_state = next_random(rng_state);
        a_local[word_index * 32 +: 32] = rng_state;
      end
      for (word_index = 0; word_index < 32; word_index++) begin
        rng_state = next_random(rng_state);
        b_local[word_index * 32 +: 32] = rng_state;
      end
    end
  endtask

  task automatic clear_tail_inputs(
    input integer lanes,
    input integer bundles,
    input integer valid_k,
    input integer valid_cols
  );
    integer active_rows;
    integer active_cols;
    integer row;
    integer k_index;
    integer col;
    begin
      active_rows = 4 / bundles;
      active_cols = bundles * lanes;

      for (row = 0; row < active_rows; row++)
        for (k_index = 0; k_index < lanes; k_index++)
          if (k_index >= valid_k)
            a_local[
              (row * 4 + k_index) * 16 +: 16
            ] = 16'd0;

      for (k_index = 0; k_index < lanes; k_index++)
        for (col = 0; col < active_cols; col++)
          if (k_index >= valid_k || col >= valid_cols)
            b_local[
              (k_index * 16 + col) * 16 +: 16
            ] = 16'd0;
    end
  endtask

  task automatic build_reference(
    input logic [1:0] dtype_value,
    input integer bundles,
    output logic [255:0] expected_a,
    output logic [255:0] expected_b
  );
    integer lanes;
    integer group;
    integer row;
    integer bundle;
    integer col;
    integer k_index;
    integer field_index;
    integer local_col;
    begin
      lanes = lanes_for_dtype(dtype_value);
      expected_a = 256'd0;
      expected_b = 256'd0;

      for (group = 0; group < 4; group++) begin
        if (bundles == 1) begin
          row = group;
          bundle = 0;
        end else if (bundles == 2) begin
          row = group / 2;
          bundle = group % 2;
        end else begin
          row = 0;
          bundle = group;
        end

        for (col = 0; col < lanes; col++)
          for (k_index = 0; k_index < lanes; k_index++) begin
            field_index = col * lanes + k_index;
            local_col = bundle * lanes + col;
            case (dtype_value)
              NPU_DTYPE_INT16: begin
                expected_a[
                  group * 64 + field_index * 16 +: 16
                ] = a_local[
                  (row * 4 + k_index) * 16 +: 16
                ];
                expected_b[
                  group * 64 + field_index * 16 +: 16
                ] = b_local[
                  (k_index * 16 + local_col) * 16 +: 16
                ];
              end
              NPU_DTYPE_INT8: begin
                expected_a[
                  group * 64 + field_index * 8 +: 8
                ] = a_local[
                  (row * 4 + k_index) * 16 +: 8
                ];
                expected_b[
                  group * 64 + field_index * 8 +: 8
                ] = b_local[
                  (k_index * 16 + local_col) * 16 +: 8
                ];
              end
              default: begin
                expected_a[
                  group * 64 + field_index * 4 +: 4
                ] = a_local[
                  (row * 4 + k_index) * 16 +: 4
                ];
                expected_b[
                  group * 64 + field_index * 4 +: 4
                ] = b_local[
                  (k_index * 16 + local_col) * 16 +: 4
                ];
              end
            endcase
          end
      end
    end
  endtask

  task automatic compare_fields(
    input logic [1:0] dtype_value,
    input integer bundles,
    input integer iteration,
    input logic [255:0] expected_a,
    input logic [255:0] expected_b
  );
    integer lanes;
    integer field_count;
    integer group;
    integer field_index;
    begin
      lanes = lanes_for_dtype(dtype_value);
      field_count = lanes * lanes;

      for (group = 0; group < 4; group++) begin
        for (field_index = 0;
             field_index < field_count;
             field_index++) begin
          case (dtype_value)
            NPU_DTYPE_INT16: begin
              if (
                operand_a[
                  group * 64 + field_index * 16 +: 16
                ] !== expected_a[
                  group * 64 + field_index * 16 +: 16
                ]
              )
                $fatal(
                  1,
                  "A mismatch dtype=%0d bundles=%0d iter=%0d group=%0d field=%0d got=%h expected=%h",
                  dtype_value,
                  bundles,
                  iteration,
                  group,
                  field_index,
                  operand_a[
                    group * 64 + field_index * 16 +: 16
                  ],
                  expected_a[
                    group * 64 + field_index * 16 +: 16
                  ]
                );
              if (
                operand_b[
                  group * 64 + field_index * 16 +: 16
                ] !== expected_b[
                  group * 64 + field_index * 16 +: 16
                ]
              )
                $fatal(
                  1,
                  "B mismatch dtype=%0d bundles=%0d iter=%0d group=%0d field=%0d got=%h expected=%h",
                  dtype_value,
                  bundles,
                  iteration,
                  group,
                  field_index,
                  operand_b[
                    group * 64 + field_index * 16 +: 16
                  ],
                  expected_b[
                    group * 64 + field_index * 16 +: 16
                  ]
                );
            end
            NPU_DTYPE_INT8: begin
              if (
                operand_a[
                  group * 64 + field_index * 8 +: 8
                ] !== expected_a[
                  group * 64 + field_index * 8 +: 8
                ]
              )
                $fatal(
                  1,
                  "A mismatch dtype=%0d bundles=%0d iter=%0d group=%0d field=%0d got=%h expected=%h",
                  dtype_value,
                  bundles,
                  iteration,
                  group,
                  field_index,
                  operand_a[
                    group * 64 + field_index * 8 +: 8
                  ],
                  expected_a[
                    group * 64 + field_index * 8 +: 8
                  ]
                );
              if (
                operand_b[
                  group * 64 + field_index * 8 +: 8
                ] !== expected_b[
                  group * 64 + field_index * 8 +: 8
                ]
              )
                $fatal(
                  1,
                  "B mismatch dtype=%0d bundles=%0d iter=%0d group=%0d field=%0d got=%h expected=%h",
                  dtype_value,
                  bundles,
                  iteration,
                  group,
                  field_index,
                  operand_b[
                    group * 64 + field_index * 8 +: 8
                  ],
                  expected_b[
                    group * 64 + field_index * 8 +: 8
                  ]
                );
            end
            default: begin
              if (
                operand_a[
                  group * 64 + field_index * 4 +: 4
                ] !== expected_a[
                  group * 64 + field_index * 4 +: 4
                ]
              )
                $fatal(
                  1,
                  "A mismatch dtype=%0d bundles=%0d iter=%0d group=%0d field=%0d got=%h expected=%h",
                  dtype_value,
                  bundles,
                  iteration,
                  group,
                  field_index,
                  operand_a[
                    group * 64 + field_index * 4 +: 4
                  ],
                  expected_a[
                    group * 64 + field_index * 4 +: 4
                  ]
                );
              if (
                operand_b[
                  group * 64 + field_index * 4 +: 4
                ] !== expected_b[
                  group * 64 + field_index * 4 +: 4
                ]
              )
                $fatal(
                  1,
                  "B mismatch dtype=%0d bundles=%0d iter=%0d group=%0d field=%0d got=%h expected=%h",
                  dtype_value,
                  bundles,
                  iteration,
                  group,
                  field_index,
                  operand_b[
                    group * 64 + field_index * 4 +: 4
                  ],
                  expected_b[
                    group * 64 + field_index * 4 +: 4
                  ]
                );
            end
          endcase
          checked_fields = checked_fields + 2;
        end

        if (
          operand_a[group * 64 +: 64] !==
          expected_a[group * 64 +: 64] ||
          operand_b[group * 64 +: 64] !==
          expected_b[group * 64 +: 64]
        )
          $fatal(
            1,
            "group padding mismatch dtype=%0d bundles=%0d iter=%0d group=%0d A=%h/%h B=%h/%h",
            dtype_value,
            bundles,
            iteration,
            group,
            operand_a[group * 64 +: 64],
            expected_a[group * 64 +: 64],
            operand_b[group * 64 +: 64],
            expected_b[group * 64 +: 64]
          );
      end
    end
  endtask

  initial begin
    logic [255:0] expected_a;
    logic [255:0] expected_b;
    integer dtype_index;
    integer bundle_index;
    integer iteration;
    integer lanes;
    integer bundles;
    integer active_cols;
    integer valid_k;
    integer valid_cols;

    dtype = NPU_DTYPE_INT16;
    col_bundle_count = 3'd1;
    a_local = 256'd0;
    b_local = 1024'd0;
    rng_state = 32'h83d1_6f29;
    checked_cases = 0;
    checked_fields = 0;
    tail_cases = 0;
    vector_matrix_cases = 0;

    for (dtype_index = 0;
         dtype_index < 3;
         dtype_index++)
      for (bundle_index = 0;
           bundle_index < 3;
           bundle_index++) begin
        dtype = dtype_for_index(dtype_index);
        lanes = lanes_for_dtype(dtype);
        bundles = 1 << bundle_index;
        col_bundle_count = bundles[2:0];
        active_cols = bundles * lanes;

        for (iteration = 0;
             iteration < RANDOM_CASES_PER_LAYOUT;
             iteration++) begin
          randomize_inputs();
          case (iteration % 3)
            0: begin
              valid_k = lanes;
              valid_cols = active_cols;
            end
            1: begin
              valid_k = lanes > 1 ? lanes - 1 : 1;
              valid_cols =
                active_cols > 1 ? active_cols - 1 : 1;
            end
            default: begin
              valid_k = 1;
              valid_cols = 1;
            end
          endcase

          if (
            valid_k != lanes ||
            valid_cols != active_cols
          ) begin
            clear_tail_inputs(
              lanes,
              bundles,
              valid_k,
              valid_cols
            );
            tail_cases = tail_cases + 1;
          end

          build_reference(
            dtype,
            bundles,
            expected_a,
            expected_b
          );
          #1;
          compare_fields(
            dtype,
            bundles,
            iteration,
            expected_a,
            expected_b
          );
          checked_cases = checked_cases + 1;
          if (bundles == 4)
            vector_matrix_cases = vector_matrix_cases + 1;
        end
      end

    if (
      checked_cases != 9 * RANDOM_CASES_PER_LAYOUT ||
      tail_cases == 0 ||
      vector_matrix_cases !=
        3 * RANDOM_CASES_PER_LAYOUT
    )
      $fatal(
        1,
        "coverage counters cases=%0d tails=%0d vector_matrix=%0d",
        checked_cases,
        tail_cases,
        vector_matrix_cases
      );

    $display(
      "tb_npu_matrix_outer_operand_packer PASS cases=%0d fields=%0d tails=%0d vector_matrix=%0d",
      checked_cases,
      checked_fields,
      tail_cases,
      vector_matrix_cases
    );
    $finish;
  end

endmodule
