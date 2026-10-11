/* 各 lane 配置与 dtype 共用定宽响应；独立按位写回模型校验尾列和未更新区域。 */
module matrix_quant_output_width_case #(
  parameter int unsigned LANES = 2
) (output logic done_o, output logic [31:0] checks_o);
  import npu_engine_pkg::*;

  logic [1023:0] chunk;
  logic signed [LANES*32-1:0] result;
  logic compact;
  logic [1:0] dtype;
  logic [2:0] pair_index;
  logic [4:0] columns;
  logic [3:0] response;
  logic [1023:0] actual;
  logic [1023:0] expected;
  logic [31:0] random_state;
  integer bits_per_element;
  integer lane_index;
  integer destination;

  npu_matrix_direct_quant_output_pack #(.ROW_REQUANT_LANES(LANES)) dut (
    .chunk_data_i(chunk), .quant_result_i(result), .compact_row_i(compact),
    .output_dtype_i(dtype), .output_pair_i(pair_index), .logical_n_i(columns),
    .response_count_i(response), .chunk_data_o(actual)
  );

  initial begin
    done_o = 1'b0;
    checks_o = 0;
    random_state = 32'h6912a54b ^ LANES;
    if ($bits(dut.quant_result_i) != LANES*32)
      $fatal(1, "quant response port capacity does not match LANES");
    for (integer n = 0; n <= 16; n++) begin
      columns = 5'(n);
      for (integer format_index = 0; format_index < 4; format_index++) begin
        dtype = 2'(format_index);
        // dtype 的 ABI 编码不是按位宽排序，按 package 的实际语义选择元素位数。
        case (dtype)
          NPU_DTYPE_INT4: bits_per_element = 4;
          NPU_DTYPE_INT8: bits_per_element = 8;
          NPU_DTYPE_INT16: bits_per_element = 16;
          default: bits_per_element = 32;
        endcase
        for (integer compact_index = 0; compact_index < 2; compact_index++) begin
          compact = 1'(compact_index);
          for (integer output_pair = 0; output_pair < 8; output_pair++) begin
            pair_index = 3'(output_pair);
            for (integer response_index = 0; response_index < 16; response_index++) begin
              response = 4'(response_index);
              for (integer word_index = 0; word_index < 32+LANES; word_index++) begin
                random_state ^= random_state << 13;
                random_state ^= random_state >> 17;
                random_state ^= random_state << 5;
                if (word_index < 32)
                  chunk[word_index*32 +: 32] = random_state;
                else
                  result[(word_index-32)*32 +: 32] = random_state;
              end
              expected = chunk;
              if (compact) begin
                // 分片响应只覆盖对应列，其他列及面板剩余位应保持原值。
                for (integer column = 0; column < n; column++) begin
                  if (column / LANES == response_index) begin
                    lane_index = column % LANES;
                    for (integer bit_index = 0; bit_index < bits_per_element; bit_index++)
                      expected[column*bits_per_element+bit_index] =
                        result[lane_index*32+bit_index];
                  end
                end
              end else begin
                // 行内已有内容向低位移动一对元素，新的一对放到最高位；
                // 不存在的 lane 或尾列填零，使用逐位模型避免复刻 DUT 拼接式。
                for (integer row = 0; row < 16; row++) begin
                  for (integer bit_index = 0; bit_index < 64; bit_index++) begin
                    destination = row*64 + bit_index;
                    if (bit_index < 64-2*bits_per_element)
                      expected[destination] = chunk[destination+2*bits_per_element];
                    else begin
                      lane_index = row*2 +
                        ((bit_index-(64-2*bits_per_element))/bits_per_element);
                      if (lane_index < LANES &&
                          output_pair*2 + lane_index%2 < n)
                        expected[destination] = result[lane_index*32 +
                          (bit_index-(64-2*bits_per_element))%bits_per_element];
                      else
                        expected[destination] = 1'b0;
                    end
                  end
                end
              end
              #1;
              if (actual !== expected)
                $fatal(1, "pack mismatch lanes=%0d n=%0d dtype=%0d compact=%0d pair=%0d rsp=%0d",
                  LANES, n, format_index, compact_index, output_pair, response_index);
              checks_o++;
            end
          end
        end
      end
    end
    $display("MATRIX_QUANT_WIDTH_PASS lanes=%0d response_bits=%0d", LANES, LANES*32);
    done_o = 1'b1;
  end
endmodule

module tb_npu_matrix_quant_output_width;
  logic [4:0] done;
  logic [4:0][31:0] checks;
  matrix_quant_output_width_case #(.LANES(2)) case2 (.done_o(done[0]), .checks_o(checks[0]));
  matrix_quant_output_width_case #(.LANES(4)) case4 (.done_o(done[1]), .checks_o(checks[1]));
  matrix_quant_output_width_case #(.LANES(8)) case8 (.done_o(done[2]), .checks_o(checks[2]));
  matrix_quant_output_width_case #(.LANES(16)) case16 (.done_o(done[3]), .checks_o(checks[3]));
  matrix_quant_output_width_case #(.LANES(32)) case32 (.done_o(done[4]), .checks_o(checks[4]));
  initial begin
    wait (&done);
    #1;
    for (integer config_index = 0; config_index < 5; config_index++)
      if (checks[config_index] != 17408)
        $fatal(1, "incomplete pack checks config=%0d actual=%0d", config_index, checks[config_index]);
    $display("MATRIX_QUANT_WIDTH_ALL_PASS checks=%0d", checks[0]+checks[1]+checks[2]+checks[3]+checks[4]);
    $finish;
  end
endmodule
