`timescale 1ns/1ps
// 直接从原生cmd128前端进入宽tile准入，防止手写descriptor遗漏前端默认位。
module tb_npu_matrix_parallel_native_decode;
  logic [127:0] cmd;
  logic native_valid,eligible;
  logic [3:0] engine;
  logic [7:0] opcode;
  logic [2047:0] desc;
  integer cases=0;
  integer rows,columns,k;
  logic [1:0] dtype;
  logic w4;
  npu_inline_desc_decode u_native(
    .cmd_i(cmd),.input_base_i(48'd0),.weight_base_i(48'd0),.work_base_i(48'd0),
    .output_base_i(48'd0),.kv_base_i(48'd0),.param_l1_base_i(21'd0),
    .valid_o(native_valid),.engine_o(engine),.opcode_o(opcode),.desc_flat_o(desc));
  npu_matrix_parallel_tile_decode u_wide(
    .opcode_i(opcode),.desc_i(desc),.result_only_i(1'b0),.w4_only_i(1'b0),
    .eligible_o(eligible),.rows_o(),.columns_o(),.k_o(),.dtype_o(),.w4_o(),
    .compact_c_o(),.compact_a_o(),.accumulate_o(),.a_stride_o(),.a_beats_o(),.groups_o());
  initial begin
    cmd=0;
    for(integer precision=0;precision<3;precision++)begin
      dtype=precision==2 ? 2'd3 : 2'd1;
      w4=precision==0;
      for(integer r=0;r<7;r++)begin
        rows=r<5 ? 1<<r : r==5 ? 3 : 9;
        for(integer c=0;c<3;c++)begin
          columns=c==0 ? 1 : c==1 ? 7 : 16;
          for(integer length_case=0;length_case<5;length_case++)begin
            case(length_case)
              0:k=1;1:k=65;2:k=128;3:k=129;default:k=4864;
            endcase
            for(integer compact=0;compact<2;compact++)
              for(integer accumulate=0;accumulate<2;accumulate++)begin
                cmd=0;cmd[127:122]=6'd35;cmd[81:80]=dtype;
                cmd[79:66]=14'('h1000>>6);
                cmd[65:52]=14'('ha0000>>6);
                cmd[51:38]=14'('hf0000>>6);
                cmd[35:32]=4'(rows-1);cmd[29:26]=4'(columns-1);
                cmd[25:12]=14'(k-1);
                cmd[3]=w4;cmd[2]=rows==1;cmd[1]=1'(compact);cmd[0]=1'(accumulate);
                #1;
                if(!native_valid || !eligible || !desc[460])
                  $fatal(1,"native shared tile rejected M/N/K=%0d/%0d/%0d precision=%0d compact=%0d accum=%0d numeric=%h",
                    rows,columns,k,precision,compact,accumulate,desc[448+:32]);
                cases++;
              end
          end
        end
      end
    end
    $display("MATRIX_SHARED_NATIVE_CMD128_PASS cases=%0d",cases);
    $finish;
  end
endmodule
