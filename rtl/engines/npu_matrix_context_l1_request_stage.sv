module npu_matrix_context_l1_request_stage #(
  parameter int unsigned REQUEST_DEPTH = 2,
  parameter int unsigned OWNER_DEPTH = 8,
  localparam int unsigned OWNER_COUNT_W =
    (OWNER_DEPTH <= 1) ? 1 : $clog2(OWNER_DEPTH + 1)
) (
  input  logic                       clk_i,
  input  logic                       reset_n,
  input  logic                       protocol_error_clear_i,

  input  logic                       context0_req_valid_i,
  output logic                       context0_req_ready_o,
  input  logic                       context0_req_write_i,
  input  logic [19:0]                context0_req_addr_i,
  input  logic [63:0]                context0_req_wdata_i,
  input  logic [7:0]                 context0_req_wstrb_i,
  output logic                       context0_rsp_valid_o,
  input  logic                       context0_rsp_ready_i,
  output logic [63:0]                context0_rsp_rdata_o,
  output logic [2:0]                 context0_rsp_status_o,

  input  logic                       context1_req_valid_i,
  output logic                       context1_req_ready_o,
  input  logic                       context1_req_write_i,
  input  logic [19:0]                context1_req_addr_i,
  input  logic [63:0]                context1_req_wdata_i,
  input  logic [7:0]                 context1_req_wstrb_i,
  output logic                       context1_rsp_valid_o,
  input  logic                       context1_rsp_ready_i,
  output logic [63:0]                context1_rsp_rdata_o,
  output logic [2:0]                 context1_rsp_status_o,

  output logic                       context0_issue_valid_o,
  output logic                       context0_issue_write_o,
  output logic                       context0_issue_accept_o,
  output logic                       context1_issue_valid_o,
  output logic                       context1_issue_write_o,
  output logic                       context1_issue_accept_o,

  input  logic                       pending_write_query_valid_i,
  input  logic [19:0]                pending_write_query_addr_i,
  output logic                       pending_write_hazard_o,

  output logic                       l1_req_valid_o,
  input  logic                       l1_req_ready_i,
  output logic                       l1_req_write_o,
  output logic [19:0]                l1_req_addr_o,
  output logic [63:0]                l1_req_wdata_o,
  output logic [7:0]                 l1_req_wstrb_o,
  input  logic                       l1_rsp_valid_i,
  output logic                       l1_rsp_ready_o,
  input  logic [63:0]                l1_rsp_rdata_i,
  input  logic [2:0]                 l1_rsp_status_i,

  output logic [OWNER_COUNT_W-1:0]   outstanding_o,
  output logic                       protocol_error_o
);

  logic buffered_req_valid [0:1];
  logic buffered_req_ready [0:1];
  logic buffered_req_write [0:1];
  logic [19:0] buffered_req_addr [0:1];
  logic [63:0] buffered_req_wdata [0:1];
  logic [7:0] buffered_req_wstrb [0:1];
  logic buffered_write_hazard [0:1];

  /*
   * Both source-side ready outputs come from registered FIFO occupancy.
   * Neither output observes the owner router, the other context, or the
   * downstream request ready signal in the same cycle.
   */
  npu_mv_l1_request_fifo #(
    .DEPTH(REQUEST_DEPTH)
  ) u_context0_buffer (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .s_valid_i(context0_req_valid_i),
    .s_ready_o(context0_req_ready_o),
    .s_write_i(context0_req_write_i),
    .s_addr_i(context0_req_addr_i),
    .s_wdata_i(context0_req_wdata_i),
    .s_wstrb_i(context0_req_wstrb_i),
    .m_valid_o(buffered_req_valid[0]),
    .m_ready_i(buffered_req_ready[0]),
    .m_write_o(buffered_req_write[0]),
    .m_addr_o(buffered_req_addr[0]),
    .m_wdata_o(buffered_req_wdata[0]),
    .m_wstrb_o(buffered_req_wstrb[0]),
    .pending_write_query_valid_i(pending_write_query_valid_i),
    .pending_write_query_addr_i(pending_write_query_addr_i),
    .pending_write_hazard_o(buffered_write_hazard[0])
  );

  npu_mv_l1_request_fifo #(
    .DEPTH(REQUEST_DEPTH)
  ) u_context1_buffer (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .s_valid_i(context1_req_valid_i),
    .s_ready_o(context1_req_ready_o),
    .s_write_i(context1_req_write_i),
    .s_addr_i(context1_req_addr_i),
    .s_wdata_i(context1_req_wdata_i),
    .s_wstrb_i(context1_req_wstrb_i),
    .m_valid_o(buffered_req_valid[1]),
    .m_ready_i(buffered_req_ready[1]),
    .m_write_o(buffered_req_write[1]),
    .m_addr_o(buffered_req_addr[1]),
    .m_wdata_o(buffered_req_wdata[1]),
    .m_wstrb_o(buffered_req_wstrb[1]),
    .pending_write_query_valid_i(pending_write_query_valid_i),
    .pending_write_query_addr_i(pending_write_query_addr_i),
    .pending_write_hazard_o(buffered_write_hazard[1])
  );

  npu_matrix_context_l1_router #(
    .OWNER_DEPTH(OWNER_DEPTH)
  ) u_owner_router (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .context0_req_valid_i(buffered_req_valid[0]),
    .context0_req_ready_o(buffered_req_ready[0]),
    .context0_req_write_i(buffered_req_write[0]),
    .context0_req_addr_i(buffered_req_addr[0]),
    .context0_req_wdata_i(buffered_req_wdata[0]),
    .context0_req_wstrb_i(buffered_req_wstrb[0]),
    .context0_rsp_valid_o(context0_rsp_valid_o),
    .context0_rsp_ready_i(context0_rsp_ready_i),
    .context0_rsp_rdata_o(context0_rsp_rdata_o),
    .context0_rsp_status_o(context0_rsp_status_o),
    .context1_req_valid_i(buffered_req_valid[1]),
    .context1_req_ready_o(buffered_req_ready[1]),
    .context1_req_write_i(buffered_req_write[1]),
    .context1_req_addr_i(buffered_req_addr[1]),
    .context1_req_wdata_i(buffered_req_wdata[1]),
    .context1_req_wstrb_i(buffered_req_wstrb[1]),
    .context1_rsp_valid_o(context1_rsp_valid_o),
    .context1_rsp_ready_i(context1_rsp_ready_i),
    .context1_rsp_rdata_o(context1_rsp_rdata_o),
    .context1_rsp_status_o(context1_rsp_status_o),
    .l1_req_valid_o(l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i),
    .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .outstanding_o(outstanding_o),
    .protocol_error_o(protocol_error_o)
  );

  assign context0_issue_valid_o = buffered_req_valid[0];
  assign context0_issue_write_o = buffered_req_write[0];
  assign context0_issue_accept_o =
    buffered_req_valid[0] && buffered_req_ready[0];
  assign context1_issue_valid_o = buffered_req_valid[1];
  assign context1_issue_write_o = buffered_req_write[1];
  assign context1_issue_accept_o =
    buffered_req_valid[1] && buffered_req_ready[1];
  assign pending_write_hazard_o =
    buffered_write_hazard[0] || buffered_write_hazard[1];

endmodule
