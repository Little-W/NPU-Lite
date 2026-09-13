`timescale 1ns/1ps

/*
 * Materialize descriptor-only cmd128 operations before TaskScheduler
 * admission.  The source command remains held by CFE while this unit reads
 * the 256-byte descriptor, so a successful command response means both the
 * command and its complete descriptor have entered the scheduler together.
 */
module npu_external_desc_loader (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          abort_i,

  input  logic          cmd_valid_i,
  output logic          cmd_ready_o,
  input  logic [127:0]  cmd_i,
  output logic          cmd_valid_o,
  input  logic          cmd_ready_i,
  output logic [127:0]  cmd_o,
  output logic          desc_present_o,
  output logic          desc_valid_o,
  output logic [2047:0] desc_flat_o,

  output logic          mif_req_valid_o,
  input  logic          mif_req_ready_i,
  output logic          mif_req_write_o,
  output logic [47:0]   mif_req_addr_o,
  output logic [63:0]   mif_req_wdata_o,
  output logic [7:0]    mif_req_wstrb_o,
  output logic [7:0]    mif_req_burst_len_o,
  input  logic          mif_rsp_valid_i,
  output logic          mif_rsp_ready_o,
  input  logic [63:0]   mif_rsp_rdata_i,
  input  logic [2:0]    mif_rsp_status_i,

  output logic          idle_o
);
  import npu_rtl_pkg::*;

  typedef enum logic [2:0] {
    LOAD_IDLE,
    LOAD_REQUEST,
    LOAD_RESPONSE,
    LOAD_OUTPUT,
    LOAD_ABORT_DRAIN
  } load_state_e;

  load_state_e state_q;
  logic [127:0] command_q;
  logic [47:0] descriptor_base_q;
  logic [5:0] beat_index_q;
  logic [5:0] response_beats_q;
  logic [5:0] request_beats;
  logic [9:0] beats_to_4k;
  logic [47:0] request_addr;
  logic failed_q;
  logic [2047:0] descriptor_q;
  logic command_is_external;
  logic command_address_valid;
  logic request_fire;
  logic response_fire;
  logic response_last;
  logic output_fire;

  assign command_is_external = cmd_i[127:122] == 6'd48 ||
                               cmd_i[127:122] == 6'd49 ||
                               cmd_i[127:122] == 6'd50;
  assign command_address_valid = cmd_i[79:64] == 16'd0 &&
                                 cmd_i[63:40] == 24'd0 &&
                                 cmd_i[5:0] == 6'd0;

  /* Stream the complete 256-byte descriptor unless a 4 KiB boundary splits it. */
  assign request_addr = descriptor_base_q +
                        ({42'd0, beat_index_q} << 3);
  assign beats_to_4k = 10'((13'd4096 - {1'b0,
                                        request_addr[11:0]}) >> 3);
  always_comb begin
    request_beats = 6'd32;
    if ((6'd32 - beat_index_q) < request_beats)
      request_beats = 6'd32 - beat_index_q;
    if (beats_to_4k < 10'(request_beats))
      request_beats = 6'(beats_to_4k);
  end

  always_comb begin
    cmd_ready_o = 1'b0;
    cmd_valid_o = 1'b0;
    cmd_o = cmd_i;
    desc_present_o = 1'b0;
    desc_valid_o = 1'b0;
    desc_flat_o = 2048'd0;

    if (state_q == LOAD_IDLE && !command_is_external) begin
      cmd_ready_o = cmd_ready_i;
      cmd_valid_o = cmd_valid_i;
    end else if (state_q == LOAD_OUTPUT) begin
      cmd_ready_o = cmd_ready_i;
      cmd_valid_o = cmd_valid_i;
      cmd_o = command_q;
      desc_present_o = 1'b1;
      desc_valid_o = !failed_q;
      desc_flat_o = descriptor_q;
    end
  end

  assign mif_req_valid_o = state_q == LOAD_REQUEST && !abort_i;
  assign mif_req_write_o = 1'b0;
  assign mif_req_addr_o = request_addr;
  assign mif_req_wdata_o = 64'd0;
  assign mif_req_wstrb_o = 8'd0;
  assign mif_req_burst_len_o = {2'd0, request_beats} - 1'b1;
  assign mif_rsp_ready_o = state_q == LOAD_RESPONSE ||
                           state_q == LOAD_ABORT_DRAIN;
  assign request_fire = mif_req_valid_o && mif_req_ready_i;
  assign response_fire = mif_rsp_valid_i && mif_rsp_ready_o;
  assign response_last = response_beats_q == 6'd1 ||
                         mif_rsp_status_i == NPU_MEM_ADDR;
  assign output_fire = cmd_valid_o && cmd_ready_i;
  assign idle_o = state_q == LOAD_IDLE;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= LOAD_IDLE;
      command_q <= 128'd0;
      descriptor_base_q <= 48'd0;
      beat_index_q <= 6'd0;
      response_beats_q <= 6'd0;
      failed_q <= 1'b0;
      descriptor_q <= 2048'd0;
    end else begin
      if (abort_i) begin
        failed_q <= 1'b1;
        if (state_q == LOAD_RESPONSE ||
            state_q == LOAD_ABORT_DRAIN) begin
          /*
           * An accepted MIF read owns its complete response burst.  Keep
           * consuming it while abort is asserted; otherwise the arbiter
           * would observe ready, lose beats here, and never release owner.
           */
          state_q <= LOAD_ABORT_DRAIN;
          if (response_fire) begin
            response_beats_q <= response_beats_q - 1'b1;
            if (response_last)
              state_q <= LOAD_IDLE;
          end
        end else begin
          state_q <= LOAD_IDLE;
        end
      end else begin
        unique case (state_q)
          LOAD_IDLE: begin
            if (cmd_valid_i && command_is_external) begin
              command_q <= cmd_i;
              descriptor_base_q <= {8'd0, cmd_i[39:0]};
              beat_index_q <= 6'd0;
              response_beats_q <= 6'd0;
              descriptor_q <= 2048'd0;
              failed_q <= !command_address_valid;
              state_q <= command_address_valid
                ? LOAD_REQUEST : LOAD_OUTPUT;
            end
          end
          LOAD_REQUEST: begin
            if (request_fire) begin
              response_beats_q <= request_beats;
              state_q <= LOAD_RESPONSE;
            end
          end
          LOAD_RESPONSE: begin
            if (response_fire) begin
              if (mif_rsp_status_i == NPU_MEM_OK)
                descriptor_q[beat_index_q * 64 +: 64] <=
                  mif_rsp_rdata_i;
              else
                failed_q <= 1'b1;
              beat_index_q <= beat_index_q + 1'b1;
              response_beats_q <= response_beats_q - 1'b1;
              if (response_last) begin
                if ((beat_index_q == 6'd31) ||
                    (mif_rsp_status_i == NPU_MEM_ADDR))
                  state_q <= LOAD_OUTPUT;
                else
                  state_q <= LOAD_REQUEST;
              end
            end
          end
          LOAD_OUTPUT: begin
            if (output_fire)
              state_q <= LOAD_IDLE;
          end
          LOAD_ABORT_DRAIN: begin
            if (response_fire) begin
              response_beats_q <= response_beats_q - 1'b1;
              if (response_last)
                state_q <= LOAD_IDLE;
            end
          end
          default: state_q <= LOAD_IDLE;
        endcase
      end
    end
  end
endmodule
