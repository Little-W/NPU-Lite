// Ethernet payload to DMA_STREAM_RX command front-end.
//
// The board Ethernet IP is expected to present one UDP payload as AXI4-Stream
// (the Ethernet/IP/UDP headers are removed by the IP).  A payload consists of
// two full header beats followed by the data beats:
//
//   byte  0..3   ASCII "NPU1" (lane 0 first, tdata[31:0] = 32'h3155504e)
//   byte  4       protocol version 1
//   byte  5       flags, currently zero
//   byte  6..7   header length 16, little endian
//   byte  8..13  48-bit destination AREF, little endian
//   byte 14..15  data length, little endian (1..65535)
//   byte 16..    payload bytes
//
// The first two beats are consumed locally.  A one-cycle start pulse and the
// decoded destination/length are emitted when the second header beat is
// accepted; the following beat is the first beat delivered to DMA.  The
// downstream ready signal is the only back-pressure source in PAYLOAD, so no
// combinational path reaches the DDR bus.
module npu_eth_dma_axis_frontend (
  input  logic        clk_i,
  input  logic        reset_n,
  input  logic        dma_ready_i,
  input  logic        s_axis_tvalid_i,
  output logic        s_axis_tready_o,
  input  logic [63:0] s_axis_tdata_i,
  input  logic [7:0]  s_axis_tkeep_i,
  input  logic        s_axis_tlast_i,

  output logic        dma_start_o,
  output logic [47:0] dma_dst_addr_o,
  output logic [20:0] dma_byte_count_o,
  input  logic        dma_active_i,

  output logic        m_axis_tvalid_o,
  input  logic        m_axis_tready_i,
  output logic [63:0] m_axis_tdata_o,
  output logic [7:0]  m_axis_tkeep_o,
  output logic        m_axis_tlast_o,
  output logic        protocol_error_o
);

  typedef enum logic [1:0] {ST_HEADER0, ST_HEADER1, ST_PAYLOAD, ST_DROP} state_t;
  state_t state_q;

  wire input_fire = s_axis_tvalid_i && s_axis_tready_o;
  wire output_fire = m_axis_tvalid_o && m_axis_tready_i;
  wire header0_ok = s_axis_tkeep_i == 8'hff && !s_axis_tlast_i &&
                    s_axis_tdata_i[31:0] == 32'h3155504e &&
                    s_axis_tdata_i[39:32] == 8'd1 &&
                    s_axis_tdata_i[47:40] == 8'd0 &&
                    s_axis_tdata_i[63:48] == 16'h0010;
  wire header1_ok = s_axis_tkeep_i == 8'hff && !s_axis_tlast_i &&
                    s_axis_tdata_i[63:48] != 16'd0 &&
                    s_axis_tdata_i[2:0] == 3'd0;

  always_comb begin
    // Header acceptance is deliberately blocked while another DMA packet is
    // active.  This makes each UDP datagram one independent DMA transaction.
    s_axis_tready_o = 1'b0;
    m_axis_tvalid_o = 1'b0;
    m_axis_tdata_o  = 64'd0;
    m_axis_tkeep_o  = 8'd0;
    m_axis_tlast_o  = 1'b0;
    case (state_q)
      ST_HEADER0: s_axis_tready_o = dma_ready_i && !dma_active_i;
      ST_HEADER1: s_axis_tready_o = 1'b1;
      ST_PAYLOAD: begin
        s_axis_tready_o = m_axis_tready_i;
        m_axis_tvalid_o = s_axis_tvalid_i;
        m_axis_tdata_o  = s_axis_tdata_i;
        m_axis_tkeep_o  = s_axis_tkeep_i;
        m_axis_tlast_o  = s_axis_tlast_i;
      end
      ST_DROP: s_axis_tready_o = 1'b1;
      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q            <= ST_HEADER0;
      dma_start_o        <= 1'b0;
      dma_dst_addr_o     <= 48'd0;
      dma_byte_count_o   <= 21'd0;
      protocol_error_o   <= 1'b0;
    end else begin
      dma_start_o      <= 1'b0;
      protocol_error_o <= 1'b0;
      case (state_q)
        ST_HEADER0: begin
          if (input_fire) begin
            if (header0_ok)
              state_q <= ST_HEADER1;
            else begin
              state_q <= s_axis_tlast_i ? ST_HEADER0 : ST_DROP;
              if (s_axis_tlast_i)
                protocol_error_o <= 1'b1;
            end
          end
        end
        ST_HEADER1: begin
          if (input_fire) begin
            if (header1_ok) begin
              dma_dst_addr_o   <= s_axis_tdata_i[47:0];
              dma_byte_count_o <= {5'd0, s_axis_tdata_i[63:48]};
              dma_start_o      <= 1'b1;
              state_q          <= ST_PAYLOAD;
            end else begin
              protocol_error_o <= 1'b1;
              state_q <= s_axis_tlast_i ? ST_HEADER0 : ST_DROP;
            end
          end
        end
        ST_PAYLOAD: begin
          if (output_fire && s_axis_tlast_i) begin
            state_q <= ST_HEADER0;
          end
        end
        ST_DROP: begin
          if (input_fire && s_axis_tlast_i) begin
            protocol_error_o <= 1'b1;
            state_q          <= ST_HEADER0;
          end
        end
        default: state_q <= ST_HEADER0;
      endcase
    end
  end
endmodule
