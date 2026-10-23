// 测试专用：检查量化流水逐拍推进及 QADD 两个独立输入阶段连续发射。
// 有效计算跨度包括内部等待；不把填充/排空或数据依赖空泡排除后宣称利用率达标。
module npu_complex_quant_pipeline_monitor (
  input wire clk_i,reset_n,qadd_mode,qmul_mode,
  input wire [2:0] state_q,
  input wire [9:0] compute_issue_q,row_elements,
  input wire q31_req_valid,q31_rsp_valid_q,source_ready_q,
  input wire [1:0] issue_phase,
  input wire [7:0] issue_element [0:1],
  input wire [9:0] q31_rsp_tag_q [0:1],
  input wire signed [31:0] issue_src0 [0:1],issue_src1 [0:1],
  input wire [31:0] qparam_q [0:15]
);
  localparam logic [2:0] COMPUTE = 3'd4;
  logic [5:0] valid_history;
  logic [255:0] scaled0_ready,scaled1_ready;
  integer issues,cycles;
  logic computing;
  always @(posedge clk_i) begin
    if(!reset_n || state_q!=COMPUTE) begin
      if(reset_n && computing)
        $display("QUANT_COMPUTE_PIPELINE issues=%0d cycles=%0d issue_util_percent=%0.3f",issues,cycles,100.0*issues/cycles);
      valid_history='0;scaled0_ready='0;scaled1_ready='0;
      issues=0;cycles=0;computing=0;
    end else begin
      if(q31_rsp_valid_q !== valid_history[5])
        $fatal(1,"quant pipeline inserted or lost a valid beat");
      valid_history={valid_history[4:0],q31_req_valid};
      cycles=cycles+1;computing=1;
      if(qadd_mode && source_ready_q && compute_issue_q<(row_elements<<1) && !q31_req_valid)
        $fatal(1,"independent QADD input scales must issue without a bubble");
      if(q31_req_valid) begin
        issues=issues+1;
        for(integer lane=0;lane<2;lane++) begin
          if(qadd_mode && issue_phase==2 &&
             !(scaled0_ready[issue_element[lane]] && scaled1_ready[issue_element[lane]]))
            $fatal(1,"QADD final scale read an uncommitted input");
          if(qmul_mode &&
             (($signed(issue_src0[lane])+$signed(qparam_q[1])) !=
                $signed(17'($signed(issue_src0[lane])+$signed(qparam_q[1]))) ||
              ($signed(issue_src1[lane])+$signed(qparam_q[2])) !=
                $signed(17'($signed(issue_src1[lane])+$signed(qparam_q[2])))))
            $fatal(1,"QMUL centered operand does not fit 17 signed bits");
        end
      end
      if(q31_rsp_valid_q) for(integer lane=0;lane<2;lane++) begin
        case(q31_rsp_tag_q[lane][9:8])
          0: scaled0_ready[q31_rsp_tag_q[lane][7:0]]=1;
          1: scaled1_ready[q31_rsp_tag_q[lane][7:0]]=1;
          default: begin end
        endcase
      end
    end
  end
endmodule
bind npu_complex_quant_stream npu_complex_quant_pipeline_monitor u_quant_pipeline_monitor(.*);
