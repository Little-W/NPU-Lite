module tb_npu_sync_fifo;
  logic [8:0] done;
  npu_fifo_test_case #(.DEPTH(1), .WIDTH(7)) u_one (.done_o(done[0]));
  npu_fifo_test_case #(.DEPTH(2), .WIDTH(64)) u_two (.done_o(done[1]));
  npu_fifo_test_case #(.DEPTH(3), .WIDTH(13)) u_three (.done_o(done[2]));
  npu_fifo_test_case #(.DEPTH(5), .WIDTH(32)) u_five (.done_o(done[3]));
  npu_fifo_test_case #(.DEPTH(16), .WIDTH(64)) u_sixteen (.done_o(done[4]));
  npu_fifo_test_case #(.DEPTH(255), .WIDTH(19)) u_odd_ram (.done_o(done[5]));
  npu_fifo_test_case #(.DEPTH(512), .WIDTH(64)) u_ram (.done_o(done[6]));
  npu_fifo_test_case #(
    .DEPTH(2), .WIDTH(1024), .CIRCULAR_DEPTH2(1'b1)
  ) u_wide_circular (.done_o(done[7]));
  npu_fifo_test_case #(
    .DEPTH(4), .WIDTH(168), .REGISTER_STORAGE(1'b1)
  ) u_rope_output (.done_o(done[8]));
  initial begin
    wait (&done);
    $display("tb_npu_sync_fifo PASS all 9 configurations");
    $finish;
  end
  initial begin
    #1000000;
    $fatal(1, "FIFO test timeout");
  end
endmodule
