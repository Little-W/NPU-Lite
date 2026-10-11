// One-beat, back-pressure-safe AXI4-Stream receiver for DMA_STREAM_RX.
//
// The Ethernet MAC is the AXI4-Stream master.  Each accepted RX beat is held
// in a register until the existing DMA memory interface acknowledges its
// single-beat write, so the stream never forms a combinational path into DDR.
module npu_dma_axis_rx_stream (
  input  logic        clk_i,
  input  logic        reset_n,
  input  logic        start_i,
  input  logic [47:0] dst_addr_i,
  input  logic [20:0] byte_count_i,
  output logic        active_o,
  output logic        done_o,
  output logic        protocol_error_o,
  output logic        bus_error_o,
  output logic [2:0]  bus_error_status_o,
  output logic [47:0] fault_addr_o,

  input  logic [63:0] s_axis_tdata_i,
  input  logic [7:0]  s_axis_tkeep_i,
  input  logic        s_axis_tlast_i,
  input  logic        s_axis_tvalid_i,
  output logic        s_axis_tready_o,

  output logic        mif_req_valid_o,
  input  logic        mif_req_ready_i,
  output logic        mif_req_write_o,
  output logic [47:0] mif_req_addr_o,
  output logic [63:0] mif_req_wdata_o,
  output logic [7:0]  mif_req_wstrb_o,
  output logic [7:0]  mif_req_burst_len_o,
  input  logic        mif_rsp_valid_i,
  output logic        mif_rsp_ready_o,
  input  logic [2:0]  mif_rsp_status_i
);

  logic        active_q;
  logic        beat_valid_q;
  logic        write_wait_q;
  logic [47:0] write_addr_q;
  logic [20:0] bytes_left_q;
  logic [63:0] beat_data_q;
  logic [7:0]  beat_strb_q;
  logic [3:0]  beat_bytes_q;
  logic        done_q;
  logic        protocol_error_q;
  logic        bus_error_q;
  logic [2:0]  bus_error_status_q;
  logic [47:0] fault_addr_q;

  function automatic logic [3:0] keep_bytes(input logic [7:0] keep);
    unique case (keep)
      8'h01: keep_bytes = 4'd1;
      8'h03: keep_bytes = 4'd2;
      8'h07: keep_bytes = 4'd3;
      8'h0f: keep_bytes = 4'd4;
      8'h1f: keep_bytes = 4'd5;
      8'h3f: keep_bytes = 4'd6;
      8'h7f: keep_bytes = 4'd7;
      8'hff: keep_bytes = 4'd8;
      default: keep_bytes = 4'd0;
    endcase
  endfunction

  wire [3:0] accepted_bytes = keep_bytes(s_axis_tkeep_i);
  wire [20:0] accepted_bytes_ext = {17'd0, accepted_bytes};
  wire [20:0] beat_bytes_ext = {17'd0, beat_bytes_q};
  wire axis_fire = s_axis_tvalid_i && s_axis_tready_o;
  wire expected_last = bytes_left_q == accepted_bytes_ext;

  always_comb begin
    active_o = active_q;
    done_o = done_q;
    protocol_error_o = protocol_error_q;
    bus_error_o = bus_error_q;
    bus_error_status_o = bus_error_status_q;
    fault_addr_o = fault_addr_q;

    s_axis_tready_o = active_q && !beat_valid_q && !write_wait_q &&
                       !protocol_error_q && !bus_error_q;
    mif_req_valid_o = active_q && beat_valid_q && !write_wait_q &&
                      !protocol_error_q && !bus_error_q;
    mif_req_write_o = 1'b1;
    mif_req_addr_o = write_addr_q;
    mif_req_wdata_o = beat_data_q;
    mif_req_wstrb_o = beat_strb_q;
    mif_req_burst_len_o = 8'd0;
    mif_rsp_ready_o = active_q && write_wait_q;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_q <= 1'b0;
      beat_valid_q <= 1'b0;
      write_wait_q <= 1'b0;
      write_addr_q <= 48'd0;
      bytes_left_q <= 21'd0;
      beat_data_q <= 64'd0;
      beat_strb_q <= 8'd0;
      beat_bytes_q <= 4'd0;
      done_q <= 1'b0;
      protocol_error_q <= 1'b0;
      bus_error_q <= 1'b0;
      bus_error_status_q <= 3'd0;
      fault_addr_q <= 48'd0;
    end else begin
      done_q <= 1'b0;

      if (start_i) begin
        active_q <= byte_count_i != 0;
        beat_valid_q <= 1'b0;
        write_wait_q <= 1'b0;
        write_addr_q <= dst_addr_i;
        bytes_left_q <= byte_count_i;
        protocol_error_q <= byte_count_i == 0;
        bus_error_q <= 1'b0;
        bus_error_status_q <= 3'd0;
        fault_addr_q <= dst_addr_i;
      end else begin
        if (axis_fire) begin
          if (accepted_bytes == 0 || accepted_bytes_ext > bytes_left_q ||
              s_axis_tlast_i != expected_last) begin
            active_q <= 1'b0;
            protocol_error_q <= 1'b1;
            fault_addr_q <= write_addr_q;
          end else begin
            beat_valid_q <= 1'b1;
            beat_data_q <= s_axis_tdata_i;
            beat_strb_q <= s_axis_tkeep_i;
            beat_bytes_q <= accepted_bytes;
          end
        end

        if (mif_req_valid_o && mif_req_ready_i)
          write_wait_q <= 1'b1;

        if (mif_rsp_valid_i && mif_rsp_ready_o) begin
          write_wait_q <= 1'b0;
          if (mif_rsp_status_i != 0) begin
            active_q <= 1'b0;
            bus_error_q <= 1'b1;
            bus_error_status_q <= mif_rsp_status_i;
            fault_addr_q <= write_addr_q;
          end else if (bytes_left_q == beat_bytes_ext) begin
            active_q <= 1'b0;
            beat_valid_q <= 1'b0;
            done_q <= 1'b1;
          end else begin
            write_addr_q <= write_addr_q + {44'd0, beat_bytes_q};
            bytes_left_q <= bytes_left_q - beat_bytes_ext;
            beat_valid_q <= 1'b0;
          end
        end
      end
    end
  end
endmodule
