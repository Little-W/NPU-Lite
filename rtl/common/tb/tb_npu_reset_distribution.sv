module tb_npu_reset_distribution;
  logic clk;
  initial begin clk=0; forever #5 clk=~clk; end
  logic reset_n;
  wire [14:0] branches;
  wire ready;
  npu_reset_distribution #(.BRANCHES(15)) dut (
    .clk_i(clk), .reset_n, .reset_n_o(branches), .ready_o(ready));
  task automatic check_release;
    @(negedge clk); reset_n=1;
    for (integer edge_index=1;edge_index<=3;edge_index++) begin
      @(posedge clk); #1;
      assert(branches=={15{edge_index==3}} && ready==(edge_index==3))
        else $fatal(1,"wrong reset release edge %0d",edge_index);
    end
    repeat(7) begin
      @(posedge clk); #1;
      assert(&branches && ready) else $fatal(1,"released reset dropped");
    end
  endtask
  initial begin
    reset_n=0;
    #1; reset_n=1; #1; reset_n=0; #1;
    assert(branches==0 && !ready) else $fatal(1,"initial async assertion");
    repeat(8) begin
      check_release();
      // 非时钟沿断言，检查窄复位脉冲无需等待下一个时钟沿。
      #2; reset_n=0; #1;
      assert(branches==0 && !ready) else $fatal(1,"reset did not assert asynchronously");
    end
    // 同步释放的中途再次复位，旧的同步级不能使后一次释放提前。
    for(integer interrupted_edge=1;interrupted_edge<=2;interrupted_edge++) begin
      @(negedge clk); reset_n=1;
      repeat(interrupted_edge)begin
        @(posedge clk); #1;
        assert(branches==0 && !ready) else $fatal(1,"early interrupted release");
      end
      #2; reset_n=0; #1;
      assert(branches==0 && !ready) else $fatal(1,"interrupted assertion");
      check_release();
      #2; reset_n=0; #1;
    end
    $display("RESET_DISTRIBUTION_PASS branches=15 releases=10 interrupted=2 edges=3");
    $finish;
  end
endmodule
