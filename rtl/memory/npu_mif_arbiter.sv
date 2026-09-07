`timescale 1ns/1ps

/*
 * Share one non-pipelined MIF master between two request sources.  Ownership
 * is held until the complete response transaction has been consumed, so a
 * multi-beat read can never be split between clients.
 */
module npu_mif_arbiter (
  input  logic        clk_i,
  input  logic        reset_n,

  input  logic        client0_req_valid_i,
  output logic        client0_req_ready_o,
  input  logic        client0_req_write_i,
  input  logic [47:0] client0_req_addr_i,
  input  logic [63:0] client0_req_wdata_i,
  input  logic [7:0]  client0_req_wstrb_i,
  input  logic [7:0]  client0_req_burst_len_i,
  output logic        client0_rsp_valid_o,
  input  logic        client0_rsp_ready_i,
  output logic [63:0] client0_rsp_rdata_o,
  output logic [2:0]  client0_rsp_status_o,

  input  logic        client1_req_valid_i,
  output logic        client1_req_ready_o,
  input  logic        client1_req_write_i,
  input  logic [47:0] client1_req_addr_i,
  input  logic [63:0] client1_req_wdata_i,
  input  logic [7:0]  client1_req_wstrb_i,
  input  logic [7:0]  client1_req_burst_len_i,
  output logic        client1_rsp_valid_o,
  input  logic        client1_rsp_ready_i,
  output logic [63:0] client1_rsp_rdata_o,
  output logic [2:0]  client1_rsp_status_o,

  output logic        mif_req_valid_o,
  input  logic        mif_req_ready_i,
  output logic        mif_req_write_o,
  output logic [47:0] mif_req_addr_o,
  output logic [63:0] mif_req_wdata_o,
  output logic [7:0]  mif_req_wstrb_o,
  output logic [7:0]  mif_req_burst_len_o,
  input  logic        mif_rsp_valid_i,
  output logic        mif_rsp_ready_o,
  input  logic [63:0] mif_rsp_rdata_i,
  input  logic [2:0]  mif_rsp_status_i
);
  import npu_rtl_pkg::*;

  logic active_q;
  logic owner_q;
  logic last_owner_q;
  logic [8:0] responses_remaining_q;
  logic grant_client0;
  logic grant_client1;
  logic request_fire;
  logic response_fire;
  logic response_is_last;

  assign grant_client0 = !active_q && client0_req_valid_i
                       && (!client1_req_valid_i || last_owner_q);
  assign grant_client1 = !active_q && client1_req_valid_i
                       && (!client0_req_valid_i || !last_owner_q);

  assign mif_req_valid_o = grant_client0 || grant_client1;
  assign mif_req_write_o = grant_client1
                         ? client1_req_write_i : client0_req_write_i;
  assign mif_req_addr_o = grant_client1
                        ? client1_req_addr_i : client0_req_addr_i;
  assign mif_req_wdata_o = grant_client1
                         ? client1_req_wdata_i : client0_req_wdata_i;
  assign mif_req_wstrb_o = grant_client1
                         ? client1_req_wstrb_i : client0_req_wstrb_i;
  assign mif_req_burst_len_o = grant_client1
                             ? client1_req_burst_len_i
                             : client0_req_burst_len_i;

  assign client0_req_ready_o = grant_client0 && mif_req_ready_i;
  assign client1_req_ready_o = grant_client1 && mif_req_ready_i;
  assign request_fire = mif_req_valid_o && mif_req_ready_i;

  assign client0_rsp_valid_o = active_q && !owner_q && mif_rsp_valid_i;
  assign client1_rsp_valid_o = active_q && owner_q && mif_rsp_valid_i;
  assign client0_rsp_rdata_o = mif_rsp_rdata_i;
  assign client1_rsp_rdata_o = mif_rsp_rdata_i;
  assign client0_rsp_status_o = mif_rsp_status_i;
  assign client1_rsp_status_o = mif_rsp_status_i;
  assign mif_rsp_ready_o = active_q
                         && (owner_q
                             ? client1_rsp_ready_i
                             : client0_rsp_ready_i);
  assign response_fire = mif_rsp_valid_i && mif_rsp_ready_o;

  /*
   * The MIF master returns one internal response when its address check
   * rejects a request.  All accepted AXI reads still return every requested
   * beat, including beats carrying SLVERR/DECERR/PROTOCOL status.
   */
  assign response_is_last = (responses_remaining_q == 9'd1)
                          || (mif_rsp_status_i == NPU_MEM_ADDR);

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_q <= 1'b0;
      owner_q <= 1'b0;
      last_owner_q <= 1'b1;
      responses_remaining_q <= 9'd0;
    end else begin
      if (request_fire) begin
        active_q <= 1'b1;
        owner_q <= grant_client1;
        last_owner_q <= grant_client1;
        responses_remaining_q <= mif_req_write_o
          ? 9'd1 : ({1'b0, mif_req_burst_len_o} + 9'd1);
      end

      if (response_fire) begin
        if (response_is_last) begin
          active_q <= 1'b0;
          responses_remaining_q <= 9'd0;
        end else begin
          responses_remaining_q <= responses_remaining_q - 1'b1;
        end
      end
    end
  end

endmodule
