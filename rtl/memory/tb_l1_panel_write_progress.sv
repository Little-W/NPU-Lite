`timescale 1ns/1ps
// 连续面板/原生读取或面板写入row0；普通请求分别访问row0、row1。
// 同址请求应等待，不同行请求必须继续；预约结束后同址请求恢复。
module tb_l1_panel_write_progress;
  wire [5:0] done;
  l1_panel_write_case #(.BANKS(16)) u_16(done[0]);
  l1_panel_write_case #(.BANKS(64)) u_64(done[1]);
  l1_panel_write_case #(.BANKS(16),.USE_NATIVE(1)) u_native_16(done[2]);
  l1_panel_write_case #(.BANKS(64),.USE_NATIVE(1)) u_native_64(done[3]);
  l1_panel_write_case #(.BANKS(16),.READ_INSTEAD_OF_WRITE(1)) u_read_16(done[4]);
  l1_panel_write_case #(.BANKS(64),.READ_INSTEAD_OF_WRITE(1)) u_read_64(done[5]);
  initial begin wait(&done);$display("L1_PANEL_WRITE_PROGRESS_PASS");$finish;end
  initial begin #20000;$fatal(1,"panel write progress timeout");end
endmodule

module l1_panel_write_case #(parameter int BANKS=64,parameter bit USE_NATIVE=0,
  READ_INSTEAD_OF_WRITE=0)(output logic done_o);
  import npu_rtl_pkg::*;
  logic clk=0,reset_n=0,panel_valid=0;
  always #2.5 clk=~clk;
  logic [1:0] valid=0;
  wire [1:0] ready,response,pending;
  wire [5:0] status;
  wire panel_ready,panel_response,native_response,idle;
  wire [2:0] panel_status,native_status;
  integer writes[2]='{0,0};
  integer panels=0,natives=0;
  npu_l1buf #(.CLIENTS(2),.BANKS(BANKS),.L1_BYTES(4096),
    .NATIVE_READ_ENABLE(USE_NATIVE),.NATIVE_READ_DATA_W(BANKS*64)) dut (
    .clk_i(clk),.reset_n,.req_valid_i(valid),.req_ready_o(ready),
    .req_write_i({2{!READ_INSTEAD_OF_WRITE}}),
    .req_addr_i({21'(BANKS*8),21'd0}),.req_wdata_i({64'h2222,64'h1111}),
    .req_wstrb_i(16'hffff),.rsp_valid_o(response),.rsp_ready_i(2'b11),
    .rsp_rdata_o(),.rsp_status_o(status),.write_pending_o(pending),
    .native_req_valid_i(panel_valid && USE_NATIVE),.native_req_ready_o(),.native_req_addr_i(21'd0),
    .native_req_mask_i({BANKS{1'b1}}),.native_rsp_valid_o(native_response),.native_rsp_ready_i(1'b1),
    .native_rsp_data_o(),.native_rsp_status_o(native_status),
    .panel_req_valid_i(panel_valid && !USE_NATIVE),.panel_req_ready_o(panel_ready),
    .panel_req_write_i(READ_INSTEAD_OF_WRITE),.panel_req_b_only_i(1'b0),.panel_req_compact_a_i(1'b0),
    .panel_req_dtype_i(READ_INSTEAD_OF_WRITE ? NPU_DTYPE_INT32 : NPU_DTYPE_INT4),.panel_req_a_base_i(21'd0),
    .panel_req_b_base_i(21'd0),.panel_req_c_base_i(21'd0),
    .panel_req_group_i(15'd0),.panel_req_pair_i(3'd0),.panel_req_wdata_i(1024'd0),
    .panel_rsp_valid_o(panel_response),.panel_rsp_ready_i(1'b1),
    .panel_rsp_rdata_o(),.panel_rsp_status_o(panel_status),
    .panel_write_pending_o(),.l1_idle_o(idle));
  always @(posedge clk)if(reset_n)begin
    for(integer c=0;c<2;c++)if(response[c])begin
      assert(status[c*3+:3]==0)else $fatal(1,"ordinary write status");
      writes[c]++;
    end
    if(panel_response)begin
      assert(panel_status==0)else $fatal(1,"panel read status");
      panels++;
    end
    if(native_response)begin
      assert(native_status==0)else $fatal(1,"native read status");
      natives++;
    end
  end
  initial begin
    done_o=0;repeat(4)@(negedge clk);reset_n=1;
    @(negedge clk);panel_valid=1;valid=2'b11;
    repeat(384)@(negedge clk);
    $display("L1_PANEL_WRITE_PROGRESS banks=%0d native=%0d ordinary_read=%0d cycles=384 alias_ops=%0d independent_ops=%0d panels=%0d native_reads=%0d",
      BANKS,USE_NATIVE,READ_INSTEAD_OF_WRITE,writes[0],writes[1],panels,natives);
    assert((USE_NATIVE ? natives>=300 : panels>=150 && writes[0]==0) && writes[1]>=320)
      else $fatal(1,"panel reservation blocked feasible independent write");
    panel_valid=0;
    repeat(32)@(negedge clk);
    assert(writes[0]>0)else $fatal(1,"alias writer did not resume after panel drained");
    valid=0;wait(idle);@(negedge clk);
    assert(pending==0)else $fatal(1,"write completion did not drain");
    done_o=1;
  end
endmodule
