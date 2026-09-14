module tb_npu_eth_udp_axis_parser;
  logic clk = 1'b0;
  logic reset_n = 1'b0;
  always #5 clk = ~clk;

  logic [7:0] s_data;
  logic s_valid, s_last, s_user, s_ready;
  logic [7:0] m_data;
  logic m_valid, m_last, m_ready = 1'b1;
  logic protocol_error;
  int output_count;

  npu_eth_udp_axis_parser dut (
    .clk_i(clk), .reset_n(reset_n),
    .s_axis_tdata_i(s_data), .s_axis_tvalid_i(s_valid),
    .s_axis_tlast_i(s_last), .s_axis_tuser_i(s_user),
    .s_axis_tready_o(s_ready), .m_axis_tdata_o(m_data),
    .m_axis_tvalid_o(m_valid), .m_axis_tlast_o(m_last),
    .m_axis_tready_i(m_ready), .protocol_error_o(protocol_error)
  );

  always @(posedge clk)
    if (m_valid && m_ready) begin
      if (output_count == 0 && m_data != 8'h4e) $fatal(1, "payload[0]");
      if (output_count == 1 && m_data != 8'h50) $fatal(1, "payload[1]");
      if (output_count == 2 && m_data != 8'h55) $fatal(1, "payload[2]");
      if (output_count == 3 && m_data != 8'h31) begin
        $fatal(1, "payload[3]");
      end
      if (output_count == 3 && !m_last) $fatal(1, "missing TLAST");
      output_count <= output_count + 1;
    end

  task automatic send_byte(input logic [7:0] value, input logic last);
    begin
      @(negedge clk);
      s_data = value;
      s_last = last;
      s_valid = 1'b1;
      do @(negedge clk); while (!s_ready);
      s_valid = 1'b0;
      s_last = 1'b0;
    end
  endtask

  initial begin
    s_data = 0; s_valid = 0; s_last = 0; s_user = 0;
    repeat (3) @(posedge clk);
    reset_n = 1'b1;

    // Ethernet II: destination/source MAC are zero for this parser test,
    // EtherType is IPv4 (0x0800).
    for (int i = 0; i < 12; i++) send_byte(8'h00, 1'b0);
    send_byte(8'h08, 1'b0); send_byte(8'h00, 1'b0);
    // IPv4 header: IHL=5, protocol=UDP, 20 bytes total.
    send_byte(8'h45, 1'b0); send_byte(8'h00, 1'b0);
    send_byte(8'h00, 1'b0); send_byte(8'h20, 1'b0);
    send_byte(8'h00, 1'b0); send_byte(8'h00, 1'b0);
    send_byte(8'h00, 1'b0); send_byte(8'h00, 1'b0);
    send_byte(8'h40, 1'b0); send_byte(8'h11, 1'b0);
    for (int i = 0; i < 10; i++) send_byte(8'h00, 1'b0);
    // UDP: source port 1234, destination 8080, length 12, checksum zero.
    send_byte(8'h04, 1'b0); send_byte(8'hd2, 1'b0);
    send_byte(8'h1f, 1'b0); send_byte(8'h90, 1'b0);
    send_byte(8'h00, 1'b0); send_byte(8'h0c, 1'b0);
    send_byte(8'h00, 1'b0); send_byte(8'h00, 1'b0);
    send_byte(8'h4e, 1'b0); send_byte(8'h50, 1'b0);
    send_byte(8'h55, 1'b0); send_byte(8'h31, 1'b1);

    repeat (4) @(posedge clk);
    if (output_count != 4 || protocol_error) begin
      $display("parser failed count=%0d error=%0d", output_count, protocol_error);
      $fatal(1, "parser failed");
    end
    $display("TB_ETH_UDP_AXIS_PARSER_PASS");
    $finish;
  end
endmodule
