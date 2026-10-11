// Minimal IPv4/UDP parser for the board Ethernet MAC AXI4-Stream output.
//
// The Tri-Mode Ethernet MAC emits one byte per beat and keeps the complete
// Ethernet frame (Ethernet II + IPv4 + UDP headers).  This block validates the
// fixed Ethernet/IPv4/UDP fields needed by the NPU transport and forwards only
// UDP payload bytes.  It intentionally has no checksum datapath: the MAC has
// already checked the frame FCS, while the NPU payload header and DMA verify
// destination, length, TKEEP and TLAST.
module npu_eth_udp_axis_parser #(
  parameter logic [15:0] UDP_PORT = 16'd8080
) (
  input  logic       clk_i,
  input  logic       reset_n,
  input  logic [7:0] s_axis_tdata_i,
  input  logic       s_axis_tvalid_i,
  input  logic       s_axis_tlast_i,
  input  logic       s_axis_tuser_i,
  output logic       s_axis_tready_o,
  output logic [7:0] m_axis_tdata_o,
  output logic       m_axis_tvalid_o,
  output logic       m_axis_tlast_o,
  input  logic       m_axis_tready_i,
  output logic       protocol_error_o
);

  typedef enum logic [2:0] {
    ST_WAIT,
    ST_ETH,
    ST_IP_BASE,
    ST_IP_OPTIONS,
    ST_UDP,
    ST_PAYLOAD,
    ST_DROP
  } state_t;

  state_t state_q;
  logic [4:0] eth_count_q;
  logic [4:0] ip_count_q;
  logic [5:0] option_bytes_left_q;
  logic [2:0] udp_count_q;
  logic [3:0] ip_ihl_q;
  logic       eth_ipv4_q;
  logic       ip_udp_q;
  logic [15:0] udp_dst_port_q;
  logic [15:0] udp_length_q;
  logic [7:0] udp_dst_hi_q;
  logic [7:0] udp_len_hi_q;

  wire input_fire = s_axis_tvalid_i && s_axis_tready_o;
  wire output_fire = m_axis_tvalid_o && m_axis_tready_i;
  wire udp_header_valid = (udp_dst_port_q == UDP_PORT) &&
                          (udp_length_q > 16'd8);

  always_comb begin
    s_axis_tready_o = 1'b1;
    m_axis_tvalid_o = 1'b0;
    m_axis_tdata_o  = s_axis_tdata_i;
    m_axis_tlast_o  = 1'b0;
    case (state_q)
      ST_PAYLOAD: begin
        s_axis_tready_o = m_axis_tready_i;
        m_axis_tvalid_o = s_axis_tvalid_i && !s_axis_tuser_i;
        m_axis_tlast_o  = s_axis_tlast_i;
      end
      default: begin
        // Header and dropped-frame bytes are consumed unconditionally.
      end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q             <= ST_WAIT;
      eth_count_q         <= 5'd0;
      ip_count_q          <= 5'd0;
      option_bytes_left_q <= 6'd0;
      udp_count_q         <= 3'd0;
      ip_ihl_q            <= 4'd0;
      eth_ipv4_q          <= 1'b0;
      ip_udp_q            <= 1'b0;
      udp_dst_port_q      <= 16'd0;
      udp_length_q        <= 16'd0;
      udp_dst_hi_q        <= 8'd0;
      udp_len_hi_q        <= 8'd0;
      protocol_error_o    <= 1'b0;
    end else begin
      protocol_error_o <= 1'b0;
      if (input_fire || output_fire) begin
        case (state_q)
          ST_WAIT: begin
            // The first accepted byte is Ethernet destination MAC byte 0.
            eth_count_q <= 5'd1;
            state_q <= s_axis_tlast_i ? ST_WAIT : ST_ETH;
            if (s_axis_tlast_i)
              protocol_error_o <= 1'b1;
          end

          ST_ETH: begin
            if (eth_count_q == 5'd12)
              eth_ipv4_q <= (s_axis_tdata_i == 8'h08);
            else if (eth_count_q == 5'd13)
              eth_ipv4_q <= eth_ipv4_q && (s_axis_tdata_i == 8'h00);

            if (eth_count_q == 5'd13) begin
              ip_count_q <= 5'd0;
              state_q <= eth_ipv4_q && (s_axis_tdata_i == 8'h00)
                       ? ST_IP_BASE : ST_DROP;
              if (!eth_ipv4_q || s_axis_tdata_i != 8'h00)
                protocol_error_o <= s_axis_tlast_i;
            end else
              eth_count_q <= eth_count_q + 1'b1;
            if (s_axis_tlast_i && eth_count_q != 5'd13)
              protocol_error_o <= 1'b1;
          end

          ST_IP_BASE: begin
            if (ip_count_q == 5'd0) begin
              ip_ihl_q <= s_axis_tdata_i[3:0];
              ip_udp_q <= s_axis_tdata_i[7:4] == 4'h4;
            end else if (ip_count_q == 5'd9)
              ip_udp_q <= ip_udp_q && (s_axis_tdata_i == 8'd17);

            if (ip_count_q == 5'd19) begin
              option_bytes_left_q <= (ip_ihl_q >= 4'd5)
                                   ? (({2'd0, ip_ihl_q} - 6'd5) << 2) : 6'd0;
              state_q <= (ip_udp_q &&
                          ip_ihl_q >= 4'd5)
                       ? (((ip_ihl_q - 4'd5) == 0) ? ST_UDP : ST_IP_OPTIONS)
                       : ST_DROP;
              udp_count_q <= 3'd0;
            end else
              ip_count_q <= ip_count_q + 1'b1;
            if (s_axis_tlast_i && ip_count_q != 5'd19)
              protocol_error_o <= 1'b1;
          end

          ST_IP_OPTIONS: begin
            if (option_bytes_left_q <= 6'd1) begin
              option_bytes_left_q <= 6'd0;
              udp_count_q <= 3'd0;
              state_q <= ST_UDP;
            end else
              option_bytes_left_q <= option_bytes_left_q - 1'b1;
            if (s_axis_tlast_i)
              protocol_error_o <= 1'b1;
          end

          ST_UDP: begin
            case (udp_count_q)
              3'd2: udp_dst_hi_q <= s_axis_tdata_i;
              3'd3: begin
                udp_dst_port_q <= {udp_dst_hi_q, s_axis_tdata_i};
              end
              3'd4: udp_len_hi_q <= s_axis_tdata_i;
              3'd5: udp_length_q <= {udp_len_hi_q, s_axis_tdata_i};
              default: begin end
            endcase
            if (udp_count_q == 3'd7) begin
              state_q <= udp_header_valid ? ST_PAYLOAD : ST_DROP;
              if (!udp_header_valid)
                protocol_error_o <= s_axis_tlast_i;
            end else
              udp_count_q <= udp_count_q + 1'b1;
            if (s_axis_tlast_i && udp_count_q != 3'd7)
              protocol_error_o <= 1'b1;
          end

          ST_PAYLOAD: begin
            if (s_axis_tuser_i) begin
              state_q <= s_axis_tlast_i ? ST_WAIT : ST_DROP;
              protocol_error_o <= 1'b1;
            end else if (output_fire && s_axis_tlast_i)
              state_q <= ST_WAIT;
          end

          ST_DROP: begin
            if (s_axis_tlast_i) begin
              state_q <= ST_WAIT;
              protocol_error_o <= 1'b1;
            end
          end

          default: state_q <= ST_WAIT;
        endcase
      end
    end
  end
endmodule
