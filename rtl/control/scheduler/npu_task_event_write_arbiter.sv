// Event 表为单写端口；候选优先级与旧 scheduler 写仲裁保持一致。
module npu_task_event_write_arbiter (
  input  npu_task_scheduler_pkg::npu_task_event_write_req_t request_i [4],
  output logic valid_o,
  output logic [7:0] address_o,
  output logic [18:0] entry_o,
  output logic rearm_grant_o,
  output logic publish_grant_o
);
  always_comb begin
    valid_o = 1'b0;
    address_o = '0;
    entry_o = npu_task_scheduler_pkg::EVENT_RESET_ENTRY;
    rearm_grant_o = 1'b0;
    publish_grant_o = 1'b0;

    if (request_i[0].valid) begin
      valid_o = 1'b1;
      address_o = request_i[0].address;
      entry_o = request_i[0].entry;
    end else if (request_i[1].valid) begin
      valid_o = 1'b1;
      address_o = request_i[1].address;
      entry_o = request_i[1].entry;
      rearm_grant_o = 1'b1;
    end else if (request_i[2].valid) begin
      valid_o = 1'b1;
      address_o = request_i[2].address;
      entry_o = request_i[2].entry;
      rearm_grant_o = 1'b1;
    end else if (request_i[3].valid) begin
      valid_o = 1'b1;
      address_o = request_i[3].address;
      entry_o = request_i[3].entry;
      publish_grant_o = 1'b1;
    end
  end
endmodule
