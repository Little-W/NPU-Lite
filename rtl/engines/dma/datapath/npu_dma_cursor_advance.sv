// DMA ND、分段和转置操作共用的下一步地址游标选择器。
// 仅组合判定推进动作，游标寄存器仍由 datapath 的状态更新通路统一管理。
module npu_dma_cursor_advance (
  input  logic [7:0]  opcode_i,
  input  logic [31:0] inner_index_i,
  input  logic [31:0] shape_inner_i,
  input  logic [8:0]  gather_block_index_i,
  input  logic [15:0] segment_count_i,
  input  logic [15:0] segment_index_i,
  input  logic [15:0] segment_byte_i,
  input  logic [15:0] segment_bytes_i,
  input  logic [31:0] transpose_col_i,
  input  logic [31:0] transpose_row_i,
  input  logic [31:0] shape0_i,
  input  logic [31:0] shape1_i,
  input  logic [2:0]  advance_dim_i,
  input  logic [31:0] advance_index_i,
  input  logic [31:0] shape_advance_i,
  input  logic [7:0]  rank_i,
  output logic [1:0]  advance_action_o
);
  localparam logic [1:0] ADVANCE_PREP   = 2'd0;
  localparam logic [1:0] ADVANCE_AGAIN  = 2'd1;
  localparam logic [1:0] ADVANCE_DONE   = 2'd2;
  localparam logic [1:0] ADVANCE_GATHER = 2'd3;

  always_comb begin
    advance_action_o = ADVANCE_AGAIN;
    case (opcode_i)
      npu_engine_pkg::NPU_DMA_GATHER_ND,
      npu_engine_pkg::NPU_DMA_SCATTER_ND: begin
        if (inner_index_i + 32'd1 < shape0_i)
          advance_action_o = ADVANCE_PREP;
        else if ({7'd0, gather_block_index_i} + 16'd1 < segment_count_i)
          advance_action_o = ADVANCE_GATHER;
        else
          advance_action_o = ADVANCE_DONE;
      end
      npu_engine_pkg::NPU_DMA_PACK,
      npu_engine_pkg::NPU_DMA_SPLIT: begin
        if (segment_byte_i + 16'd1 < segment_bytes_i)
          advance_action_o = ADVANCE_PREP;
        else if (segment_index_i + 16'd1 < segment_count_i)
          advance_action_o = ADVANCE_PREP;
        else
          advance_action_o = ADVANCE_DONE;
      end
      npu_engine_pkg::NPU_DMA_TRANSPOSE_2D: begin
        if (transpose_col_i + 32'd1 < shape1_i)
          advance_action_o = ADVANCE_PREP;
        else if (transpose_row_i + 32'd1 < shape0_i)
          advance_action_o = ADVANCE_PREP;
        else
          advance_action_o = ADVANCE_DONE;
      end
      default: begin
        if (advance_dim_i == 3'd7) begin
          if (inner_index_i + 32'd1 < shape_inner_i)
            advance_action_o = ADVANCE_PREP;
          else if (rank_i == 8'd1)
            advance_action_o = ADVANCE_DONE;
          else
            advance_action_o = ADVANCE_AGAIN;
        end else if (advance_index_i + 32'd1 < shape_advance_i) begin
          advance_action_o = ADVANCE_PREP;
        end else if (advance_dim_i == 3'd0) begin
          advance_action_o = ADVANCE_DONE;
        end else begin
          advance_action_o = ADVANCE_AGAIN;
        end
      end
    endcase
  end
endmodule
