// Single-beat AXI4 (64-bit) to the 512-bit native MIG user interface.
//
// The SoC DMA master is deliberately kept narrow: each accepted MIF write is
// one 64-bit AXI beat.  MIG-7 native UI is one BL8 beat (512 bits here), so the
// bridge places the AXI lane selected by address[5:3] into a zero-filled
// 512-bit word and masks the other bytes.  Only one AXI transaction is kept in
// flight, which also makes read-data ordering explicit and keeps the board
// shell small.  MIG app_addr is a byte address relative to DDR_BASE_ADDR.
module npu_mig_axi64_bridge #(
  parameter int unsigned AXI_ID_WIDTH = 2,
  parameter logic [63:0] DDR_BASE_ADDR = 64'h0000_0010_0000_0000
) (
  input  logic clk_i,
  input  logic reset_n,

  input  logic [AXI_ID_WIDTH-1:0] s_axi_awid_i,
  input  logic [63:0] s_axi_awaddr_i,
  input  logic [7:0] s_axi_awlen_i,
  input  logic [2:0] s_axi_awsize_i,
  input  logic [1:0] s_axi_awburst_i,
  input  logic s_axi_awvalid_i,
  output logic s_axi_awready_o,
  input  logic [63:0] s_axi_wdata_i,
  input  logic [7:0] s_axi_wstrb_i,
  input  logic s_axi_wlast_i,
  input  logic s_axi_wvalid_i,
  output logic s_axi_wready_o,
  output logic [AXI_ID_WIDTH-1:0] s_axi_bid_o,
  output logic [1:0] s_axi_bresp_o,
  output logic s_axi_bvalid_o,
  input  logic s_axi_bready_i,

  input  logic [AXI_ID_WIDTH-1:0] s_axi_arid_i,
  input  logic [63:0] s_axi_araddr_i,
  input  logic [7:0] s_axi_arlen_i,
  input  logic [2:0] s_axi_arsize_i,
  input  logic [1:0] s_axi_arburst_i,
  input  logic s_axi_arvalid_i,
  output logic s_axi_arready_o,
  output logic [AXI_ID_WIDTH-1:0] s_axi_rid_o,
  output logic [63:0] s_axi_rdata_o,
  output logic [1:0] s_axi_rresp_o,
  output logic s_axi_rlast_o,
  output logic s_axi_rvalid_o,
  input  logic s_axi_rready_i,

  output logic [28:0] app_addr_o,
  output logic [2:0] app_cmd_o,
  output logic app_en_o,
  input logic app_rdy_i,
  output logic [511:0] app_wdf_data_o,
  output logic app_wdf_end_o,
  output logic [63:0] app_wdf_mask_o,
  output logic app_wdf_wren_o,
  input logic app_wdf_rdy_i,
  input logic [511:0] app_rd_data_i,
  input logic app_rd_data_valid_i,
  input logic app_rd_data_end_i
);

  localparam logic [1:0] AXI_OKAY = 2'b00;
  localparam logic [1:0] AXI_SLVERR = 2'b10;

  typedef enum logic [2:0] {
    ST_IDLE,
    ST_WRITE_W,
    ST_WRITE_ISSUE,
    ST_WRITE_RESP,
    ST_READ_ISSUE,
    ST_READ_WAIT,
    ST_READ_RESP
  } state_t;

  state_t state_q;
  logic [AXI_ID_WIDTH-1:0] awid_q, arid_q;
  logic [63:0] awaddr_q, araddr_q;
  logic [7:0] awlen_q, arlen_q;
  logic [2:0] awsize_q, arsize_q;
  logic [1:0] awburst_q, arburst_q;
  logic [63:0] wdata_q;
  logic [7:0] wstrb_q;
  logic wlast_q;
  logic write_bad_q, read_bad_q;
  logic [1:0] bresp_q, rresp_q;
  logic [63:0] rdata_q;

  function automatic logic [28:0] relative_mig_addr(input logic [63:0] addr);
    logic [63:0] relative;
    begin
      relative = addr - DDR_BASE_ADDR;
      relative_mig_addr = relative[28:0] & 29'h1fffffc0;
    end
  endfunction

  wire write_issue_fire = state_q == ST_WRITE_ISSUE &&
                          app_rdy_i && app_wdf_rdy_i;
  wire read_issue_fire = state_q == ST_READ_ISSUE && app_rdy_i;

  always_comb begin
    s_axi_awready_o = state_q == ST_IDLE;
    s_axi_wready_o  = state_q == ST_WRITE_W;
    // Give a simultaneous read/write request deterministic write priority.
    s_axi_arready_o = state_q == ST_IDLE && !s_axi_awvalid_i;

    s_axi_bid_o   = awid_q;
    s_axi_bresp_o = bresp_q;
    s_axi_bvalid_o = state_q == ST_WRITE_RESP;

    s_axi_rid_o    = arid_q;
    s_axi_rdata_o  = rdata_q;
    s_axi_rresp_o  = rresp_q;
    s_axi_rlast_o  = 1'b1;
    s_axi_rvalid_o = state_q == ST_READ_RESP;

    app_addr_o      = state_q == ST_READ_ISSUE || state_q == ST_READ_WAIT
                    ? relative_mig_addr(araddr_q)
                    : relative_mig_addr(awaddr_q);
    app_cmd_o       = (state_q == ST_READ_ISSUE || state_q == ST_READ_WAIT)
                    ? 3'b001 : 3'b000;
    // MIG's bank machine can deadlock if a command/data strobe is raised while
    // only one side is ready.  Wait for both ready indications before raising
    // a write strobe; the values remain stable in the issue state.
    app_en_o        = (state_q == ST_WRITE_ISSUE && app_rdy_i && app_wdf_rdy_i) ||
                      (state_q == ST_READ_ISSUE && app_rdy_i && !read_bad_q);
    app_wdf_wren_o  = state_q == ST_WRITE_ISSUE && app_rdy_i && app_wdf_rdy_i;
    app_wdf_end_o   = app_wdf_wren_o;
    app_wdf_data_o  = 512'd0;
    app_wdf_mask_o  = 64'hffff_ffff_ffff_ffff;
    for (int lane_byte = 0; lane_byte < 8; lane_byte++) begin
      app_wdf_data_o[(awaddr_q[5:3] * 64) + lane_byte * 8 +: 8] =
        wdata_q[lane_byte * 8 +: 8];
      app_wdf_mask_o[(awaddr_q[5:3] * 8) + lane_byte] =
        !wstrb_q[lane_byte];
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q   <= ST_IDLE;
      awid_q    <= '0;
      arid_q    <= '0;
      awaddr_q  <= 64'd0;
      araddr_q  <= 64'd0;
      awlen_q   <= 8'd0;
      arlen_q   <= 8'd0;
      awsize_q  <= 3'd0;
      arsize_q  <= 3'd0;
      awburst_q <= 2'd0;
      arburst_q <= 2'd0;
      wdata_q   <= 64'd0;
      wstrb_q   <= 8'd0;
      wlast_q   <= 1'b0;
      write_bad_q <= 1'b0;
      read_bad_q  <= 1'b0;
      bresp_q   <= AXI_OKAY;
      rresp_q   <= AXI_OKAY;
      rdata_q   <= 64'd0;
    end else begin
      case (state_q)
        ST_IDLE: begin
          if (s_axi_awvalid_i && s_axi_awready_o) begin
            awid_q <= s_axi_awid_i;
            awaddr_q <= s_axi_awaddr_i;
            awlen_q <= s_axi_awlen_i;
            awsize_q <= s_axi_awsize_i;
            awburst_q <= s_axi_awburst_i;
            write_bad_q <= (s_axi_awlen_i != 8'd0) ||
                           (s_axi_awsize_i != 3'd3) ||
                           (s_axi_awaddr_i[2:0] != 3'd0) ||
                           (s_axi_awburst_i != 2'b01);
            state_q <= ST_WRITE_W;
          end else if (s_axi_arvalid_i && s_axi_arready_o) begin
            arid_q <= s_axi_arid_i;
            araddr_q <= s_axi_araddr_i;
            arlen_q <= s_axi_arlen_i;
            arsize_q <= s_axi_arsize_i;
            arburst_q <= s_axi_arburst_i;
            read_bad_q <= (s_axi_arlen_i != 8'd0) ||
                          (s_axi_arsize_i != 3'd3) ||
                          (s_axi_araddr_i[2:0] != 3'd0) ||
                          (s_axi_arburst_i != 2'b01);
            state_q <= ST_READ_ISSUE;
          end
        end

        ST_WRITE_W: begin
          if (s_axi_wvalid_i && s_axi_wready_o) begin
            wdata_q <= s_axi_wdata_i;
            wstrb_q <= s_axi_wstrb_i;
            wlast_q <= s_axi_wlast_i;
            bresp_q <= write_bad_q || !s_axi_wlast_i ? AXI_SLVERR : AXI_OKAY;
            state_q <= write_bad_q || !s_axi_wlast_i
                     ? ST_WRITE_RESP : ST_WRITE_ISSUE;
          end
        end

        ST_WRITE_ISSUE: begin
          if (write_issue_fire)
            state_q <= ST_WRITE_RESP;
        end

        ST_WRITE_RESP: begin
          if (s_axi_bvalid_o && s_axi_bready_i)
            state_q <= ST_IDLE;
        end

        ST_READ_ISSUE: begin
          if (read_bad_q) begin
            rdata_q <= 64'd0;
            rresp_q <= AXI_SLVERR;
            state_q <= ST_READ_RESP;
          end else if (read_issue_fire)
            state_q <= ST_READ_WAIT;
        end

        ST_READ_WAIT: begin
          if (app_rd_data_valid_i) begin
            rdata_q <= app_rd_data_i[(araddr_q[5:3] * 64) +: 64];
            rresp_q <= AXI_OKAY;
            state_q <= ST_READ_RESP;
          end
        end

        ST_READ_RESP: begin
          if (s_axi_rvalid_o && s_axi_rready_i)
            state_q <= ST_IDLE;
        end

        default: state_q <= ST_IDLE;
      endcase
    end
  end
endmodule
