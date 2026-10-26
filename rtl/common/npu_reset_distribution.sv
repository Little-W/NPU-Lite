// 单时钟域分区复位：异步置位、两拍同步后由每个分区的独立FF释放。
// 分区末级不得合并，否则会重新形成一个驱动全核的高扇出复位网。
// 所有分区同拍释放；客户端须用ready_o阻止释放完成前的事务握手。
module npu_reset_distribution #(
  parameter int unsigned BRANCHES = 1
) (
  input logic clk_i,
  input logic reset_n,
  output wire [BRANCHES-1:0] reset_n_o,
  output wire ready_o
);
  (* ASYNC_REG="TRUE" *) logic [1:0] release_sync_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if (!reset_n) release_sync_q <= 2'b00;
    else release_sync_q <= {release_sync_q[0], 1'b1};

  for (genvar branch = 0; branch < BRANCHES; branch++) begin : g_branch
    (* KEEP="TRUE", DONT_TOUCH="TRUE" *) logic released_q;
    always_ff @(posedge clk_i or negedge reset_n)
      if (!reset_n) released_q <= 1'b0;
      else released_q <= release_sync_q[1];
    assign reset_n_o[branch] = released_q;
  end
  // 末级输出的逻辑值相同，禁止在ready路径另建高扇出全分区归约。
  assign ready_o = reset_n && reset_n_o[0];
  initial if (BRANCHES < 1) $fatal(1, "reset distribution needs a branch");
endmodule
