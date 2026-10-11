module npu_matrix_group_requant_store_pack (
  input  npu_matrix_group_requant_store_pack_pkg::npu_matrix_group_requant_store_pack_req_t req_i,
  output npu_matrix_group_requant_store_pack_pkg::npu_matrix_group_requant_store_pack_rsp_t rsp_o
);
  import npu_matrix_group_requant_store_pack_pkg::*;

  always_comb begin
    rsp_o = '0;
    for (int lane = 0; lane < 4; lane++) begin
      if ((req_i.beat * 4 + lane) < req_i.tile_columns) begin
        rsp_o.output_data[lane*16 +: 16] =
          req_i.output_codes[(req_i.beat*4+lane)*16 +: 16];
        rsp_o.output_strobe[lane*2 +: 2] = 2'b11;
      end
    end
    for (int lane = 0; lane < 8; lane++) begin
      if (lane < req_i.tile_columns) begin
        rsp_o.shift_data0[lane*8 +: 8] = req_i.common_shifts[lane*8 +: 8];
        rsp_o.shift_strobe0[lane] = 1'b1;
      end
      if (lane + 8 < req_i.tile_columns) begin
        rsp_o.shift_data1[lane*8 +: 8] =
          req_i.common_shifts[(lane+8)*8 +: 8];
        rsp_o.shift_strobe1[lane] = 1'b1;
      end
    end
  end
endmodule
