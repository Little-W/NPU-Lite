module npu_mv_shared_mac_controller #(
  parameter int unsigned ISSUE_INTERVAL = 1,
  localparam int unsigned ISSUE_INTERVAL_W =
    (ISSUE_INTERVAL <= 1) ? 1 : $clog2(ISSUE_INTERVAL)
) (
  input  logic clk_i,
  input  logic reset_n,

  input  logic matrix_req_valid_i,
  input  logic vector_req_valid_i,
  input  logic datapath_req_ready_i,

  output logic issue_valid_o,
  output logic grant_owner_o,
  output logic matrix_req_ready_o,
  output logic vector_req_ready_o,

  output logic [31:0] matrix_grant_count_o,
  output logic [31:0] vector_grant_count_o,
  output logic [31:0] matrix_wait_cycle_count_o,
  output logic [31:0] vector_wait_cycle_count_o,
  output logic [31:0] request_conflict_cycle_count_o,
  output logic [31:0] pe_idle_cycle_count_o
);

  localparam logic OWNER_MATRIX = 1'b0;
  localparam logic OWNER_VECTOR = 1'b1;

  logic next_owner_q;
  logic grant_valid;
  logic issue_enable;
  logic request_accept;
  logic [ISSUE_INTERVAL_W-1:0] issue_cooldown_q;

  initial begin : check_controller_parameters
    if (ISSUE_INTERVAL == 0)
      $fatal(1, "ISSUE_INTERVAL must be positive");
  end

  assign issue_enable = issue_cooldown_q == 0;

  always_comb begin
    grant_valid = 1'b0;
    grant_owner_o = next_owner_q;
    if (matrix_req_valid_i && vector_req_valid_i) begin
      grant_valid = 1'b1;
      grant_owner_o = next_owner_q;
    end else if (matrix_req_valid_i) begin
      grant_valid = 1'b1;
      grant_owner_o = OWNER_MATRIX;
    end else if (vector_req_valid_i) begin
      grant_valid = 1'b1;
      grant_owner_o = OWNER_VECTOR;
    end
  end

  assign issue_valid_o = grant_valid && issue_enable;
  assign matrix_req_ready_o =
    issue_valid_o && grant_owner_o == OWNER_MATRIX &&
    datapath_req_ready_i;
  assign vector_req_ready_o =
    issue_valid_o && grant_owner_o == OWNER_VECTOR &&
    datapath_req_ready_i;
  assign request_accept = issue_valid_o && datapath_req_ready_i;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      next_owner_q <= OWNER_MATRIX;
      issue_cooldown_q <= '0;
      matrix_grant_count_o <= 32'd0;
      vector_grant_count_o <= 32'd0;
      matrix_wait_cycle_count_o <= 32'd0;
      vector_wait_cycle_count_o <= 32'd0;
      request_conflict_cycle_count_o <= 32'd0;
      pe_idle_cycle_count_o <= 32'd0;
    end else begin
      if (issue_cooldown_q != 0)
        issue_cooldown_q <= issue_cooldown_q - 1'b1;

      if (request_accept) begin
        next_owner_q <= ~grant_owner_o;
        if (ISSUE_INTERVAL > 1)
          issue_cooldown_q <=
            ISSUE_INTERVAL_W'(ISSUE_INTERVAL - 1);
        if (grant_owner_o == OWNER_MATRIX)
          matrix_grant_count_o <= matrix_grant_count_o + 1'b1;
        else
          vector_grant_count_o <= vector_grant_count_o + 1'b1;
      end

      if (matrix_req_valid_i && !matrix_req_ready_o)
        matrix_wait_cycle_count_o <=
          matrix_wait_cycle_count_o + 1'b1;
      if (vector_req_valid_i && !vector_req_ready_o)
        vector_wait_cycle_count_o <=
          vector_wait_cycle_count_o + 1'b1;
      if (matrix_req_valid_i && vector_req_valid_i)
        request_conflict_cycle_count_o <=
          request_conflict_cycle_count_o + 1'b1;
      if (!request_accept)
        pe_idle_cycle_count_o <= pe_idle_cycle_count_o + 1'b1;
    end
  end

endmodule
