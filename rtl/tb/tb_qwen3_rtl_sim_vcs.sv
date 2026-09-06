`timescale 1ns/1ps

module tb_qwen3_rtl_sim_vcs;
    localparam int unsigned OP_READ64 = 1;
    localparam int unsigned OP_WRITE64 = 2;
    localparam int unsigned OP_FIXED_BURST = 3;
    localparam int unsigned OP_TICK = 4;
    localparam int unsigned OP_EXIT = 5;
    localparam int unsigned OP_CONTROL = 6;
    localparam int unsigned OP_PROFILE = 7;
    localparam logic [23:0] CORE_CONTROL = 24'h000040;

    import "DPI-C" function int qwen3_vcs_bridge_init();
    import "DPI-C" function int qwen3_vcs_bridge_next(
        output int unsigned operation,
        output longint unsigned address,
        output longint unsigned value,
        output int unsigned beat_count,
        output byte unsigned strobe
    );
    import "DPI-C" function longint unsigned qwen3_vcs_bridge_beat(
        input int unsigned index
    );
    import "DPI-C" function int qwen3_vcs_bridge_complete(
        input int status,
        input longint unsigned value,
        input longint unsigned cycles,
        input longint unsigned memory_reads,
        input longint unsigned memory_writes,
        input longint unsigned debug_snapshot
    );
    import "DPI-C" function void qwen3_vcs_bridge_finish();

    logic core_clk_i;
    logic reset_n;
    logic [7:0] s_axi_awid_i;
    logic [23:0] s_axi_awaddr_i;
    logic [7:0] s_axi_awlen_i;
    logic [2:0] s_axi_awsize_i;
    logic [1:0] s_axi_awburst_i;
    logic s_axi_awlock_i;
    logic [3:0] s_axi_awcache_i;
    logic [2:0] s_axi_awprot_i;
    logic [3:0] s_axi_awqos_i;
    logic s_axi_awvalid_i;
    logic s_axi_awready_o;
    logic [63:0] s_axi_wdata_i;
    logic [7:0] s_axi_wstrb_i;
    logic s_axi_wlast_i;
    logic s_axi_wvalid_i;
    logic s_axi_wready_o;
    logic [7:0] s_axi_bid_o;
    logic [1:0] s_axi_bresp_o;
    logic s_axi_bvalid_o;
    logic s_axi_bready_i;
    logic [7:0] s_axi_arid_i;
    logic [23:0] s_axi_araddr_i;
    logic [7:0] s_axi_arlen_i;
    logic [2:0] s_axi_arsize_i;
    logic [1:0] s_axi_arburst_i;
    logic s_axi_arlock_i;
    logic [3:0] s_axi_arcache_i;
    logic [2:0] s_axi_arprot_i;
    logic [3:0] s_axi_arqos_i;
    logic s_axi_arvalid_i;
    logic s_axi_arready_o;
    logic [7:0] s_axi_rid_o;
    logic [63:0] s_axi_rdata_o;
    logic [1:0] s_axi_rresp_o;
    logic s_axi_rlast_o;
    logic s_axi_rvalid_o;
    logic s_axi_rready_i;
    logic accept_new_cmd_o;
    logic core_idle_o;
    logic soft_reset_done_o;
    logic protocol_error_o;
    logic [15:0] task_occupancy_o;
    logic [7:0] command_accept_count_o;
    logic [7:0] scheduler_admit_count_o;
    logic [7:0] completion_count_o;
    logic scheduler_command_valid_o;
    logic scheduler_command_ready_o;
    logic [63:0] cycle_count_o;
    logic [63:0] memory_read_count_o;
    logic [63:0] memory_write_count_o;

    npu_rtl_runtime_wrapper dut (.*);

    longint unsigned dma_cycles, matrix_cycles, direct_compute_cycles;
    longint unsigned scalar_issue_cycles;
    always @(posedge core_clk_i) begin
        if (!reset_n) begin
            dma_cycles <= 0;
            matrix_cycles <= 0;
            direct_compute_cycles <= 0;
            scalar_issue_cycles <= 0;
        end else begin
            if (dut.dut.u_task_scheduler.dma_active_q)
                dma_cycles <= dma_cycles + 1;
            if (dut.dut.u_task_scheduler.matrix_active_q)
                matrix_cycles <= matrix_cycles + 1;
            if (dut.dut.u_matrix_vector_engine.u_matrix_engine.g_outer_engine
                .u_multi_dtype_outer_engine.compute_step &&
                dut.dut.u_matrix_vector_engine.u_matrix_engine.g_outer_engine
                .u_multi_dtype_outer_engine.compute_step_ready)
                direct_compute_cycles <= direct_compute_cycles + 1;
            if (dut.dut.u_matrix_vector_engine.u_matrix_engine
                    .scalar_pe_req_valid &&
                dut.dut.u_matrix_vector_engine.u_matrix_engine
                    .multi_dtype_outer_array_uop_ready &&
                dut.dut.u_matrix_vector_engine.u_matrix_engine
                    .active_path_q == 3'd1)
                scalar_issue_cycles <= scalar_issue_cycles + 1;
        end
    end

    always #5 core_clk_i = ~core_clk_i;

    task automatic axi_write_single(
        input logic [23:0] address,
        input logic [63:0] data,
        input logic [7:0] strobe,
        output int status
    );
        @(negedge core_clk_i);
        s_axi_awid_i = 8'h63;
        s_axi_awaddr_i = address;
        s_axi_awlen_i = 8'd0;
        s_axi_awsize_i = 3'd3;
        s_axi_awburst_i = 2'b01;
        s_axi_awlock_i = 1'b0;
        s_axi_awvalid_i = 1'b1;
        do @(posedge core_clk_i); while (!s_axi_awready_o);
        @(negedge core_clk_i);
        s_axi_awvalid_i = 1'b0;
        s_axi_wdata_i = data;
        s_axi_wstrb_i = strobe;
        s_axi_wlast_i = 1'b1;
        s_axi_wvalid_i = 1'b1;
        do @(posedge core_clk_i); while (!s_axi_wready_o);
        @(negedge core_clk_i);
        s_axi_wvalid_i = 1'b0;
        do @(posedge core_clk_i); while (!s_axi_bvalid_o);
        status = (s_axi_bresp_o == 2'b00) ? 0 : -1;
        @(negedge core_clk_i);
        s_axi_bready_i = 1'b1;
        @(posedge core_clk_i);
        @(negedge core_clk_i);
        s_axi_bready_i = 1'b0;
        if ((address == CORE_CONTROL) && data[2]) begin
            do @(posedge core_clk_i); while (!dut.soft_reset_done_o);
            do @(posedge core_clk_i); while (dut.soft_reset_done_o);
        end
    endtask

    task automatic axi_read_single(
        input logic [23:0] address,
        output logic [63:0] data,
        output int status
    );
        @(negedge core_clk_i);
        s_axi_arid_i = 8'h52;
        s_axi_araddr_i = address;
        s_axi_arlen_i = 8'd0;
        s_axi_arsize_i = 3'd3;
        s_axi_arburst_i = 2'b01;
        s_axi_arlock_i = 1'b0;
        s_axi_arvalid_i = 1'b1;
        do @(posedge core_clk_i); while (!s_axi_arready_o);
        @(negedge core_clk_i);
        s_axi_arvalid_i = 1'b0;
        do @(posedge core_clk_i); while (!s_axi_rvalid_o);
        data = s_axi_rdata_o;
        status = (s_axi_rresp_o == 2'b00 && s_axi_rlast_o) ? 0 : -1;
        @(negedge core_clk_i);
        s_axi_rready_i = 1'b1;
        @(posedge core_clk_i);
        @(negedge core_clk_i);
        s_axi_rready_i = 1'b0;
    endtask

    task automatic axi_fixed_burst(
        input logic [23:0] address,
        input int unsigned beat_count,
        output int status
    );
        status = 0;
        @(negedge core_clk_i);
        s_axi_awid_i = 8'h63;
        s_axi_awaddr_i = address;
        s_axi_awlen_i = 8'(beat_count - 1);
        s_axi_awsize_i = 3'd3;
        s_axi_awburst_i = 2'b00;
        s_axi_awlock_i = 1'b0;
        s_axi_awvalid_i = 1'b1;
        do @(posedge core_clk_i); while (!s_axi_awready_o);
        @(negedge core_clk_i);
        s_axi_awvalid_i = 1'b0;
        for (int unsigned index = 0; index < beat_count; index++) begin
            s_axi_wdata_i = qwen3_vcs_bridge_beat(index);
            s_axi_wstrb_i = 8'hff;
            s_axi_wlast_i = (index + 1 == beat_count);
            s_axi_wvalid_i = 1'b1;
            do @(posedge core_clk_i); while (!s_axi_wready_o);
            @(negedge core_clk_i);
            s_axi_wvalid_i = 1'b0;
        end
        do @(posedge core_clk_i); while (!s_axi_bvalid_o);
        status = (s_axi_bresp_o == 2'b00) ? 0 : -1;
        @(negedge core_clk_i);
        s_axi_bready_i = 1'b1;
        @(posedge core_clk_i);
        @(negedge core_clk_i);
        s_axi_bready_i = 1'b0;
    endtask

    // Preserve the same AXI tasks and polling clock edges as the host-driven
    // path. Socket transfers do not advance simulation time.
    task automatic control_request(
        input longint unsigned control_op,
        input longint unsigned argument0,
        input int unsigned beat_count,
        output longint unsigned result,
        output int status
    );
        longint unsigned control_status;
        longint unsigned poll_limit;
        result = 0;
        status = -1;
        if (beat_count != 2 || control_op < 1 || control_op > 3)
            return;
        poll_limit = qwen3_vcs_bridge_beat(1);
        if (poll_limit == 0 || poll_limit > 100000000)
            return;
        axi_write_single(24'h020020, argument0, 8'hff, status);
        if (status != 0) return;
        axi_write_single(24'h020028, qwen3_vcs_bridge_beat(0), 8'hff, status);
        if (status != 0) return;
        axi_write_single(24'h020030, control_op, 8'hff, status);
        if (status != 0) return;
        for (longint unsigned poll_index = 0; poll_index < poll_limit; poll_index++) begin
            axi_read_single(24'h020038, control_status, status);
            if (status != 0) return;
            if (control_status[1]) begin
                if (control_status[15:8] != 0) begin
                    status = -2;
                    return;
                end
                axi_read_single(24'h020040, result, status);
                return;
            end
            @(posedge core_clk_i);
        end
        status = -3;
    endtask

    initial begin
        int bridge_status;
        int operation_status;
        int unsigned operation;
        int unsigned beat_count;
        longint unsigned address;
        longint unsigned value;
        byte unsigned strobe;

        core_clk_i = 1'b0;
        reset_n = 1'b0;
        s_axi_awid_i = '0;
        s_axi_awaddr_i = '0;
        s_axi_awlen_i = '0;
        s_axi_awsize_i = 3'd3;
        s_axi_awburst_i = 2'b01;
        s_axi_awlock_i = 1'b0;
        s_axi_awcache_i = '0;
        s_axi_awprot_i = '0;
        s_axi_awqos_i = '0;
        s_axi_awvalid_i = 1'b0;
        s_axi_wdata_i = '0;
        s_axi_wstrb_i = '0;
        s_axi_wlast_i = 1'b0;
        s_axi_wvalid_i = 1'b0;
        s_axi_bready_i = 1'b0;
        s_axi_arid_i = '0;
        s_axi_araddr_i = '0;
        s_axi_arlen_i = '0;
        s_axi_arsize_i = 3'd3;
        s_axi_arburst_i = 2'b01;
        s_axi_arlock_i = 1'b0;
        s_axi_arcache_i = '0;
        s_axi_arprot_i = '0;
        s_axi_arqos_i = '0;
        s_axi_arvalid_i = 1'b0;
        s_axi_rready_i = 1'b0;
        repeat (8) @(posedge core_clk_i);
        @(negedge core_clk_i);
        reset_n = 1'b1;
        repeat (8) @(posedge core_clk_i);

        bridge_status = qwen3_vcs_bridge_init();
        if (bridge_status != 0)
            $fatal(1, "cannot initialize Qwen3 VCS DPI bridge");

        forever begin
            bridge_status = qwen3_vcs_bridge_next(
                operation, address, value, beat_count, strobe
            );
            if (bridge_status != 0)
                $fatal(1, "Qwen3 VCS DPI request channel failed");
            operation_status = 0;
            case (operation)
                OP_READ64:
                    axi_read_single(24'(address), value, operation_status);
                OP_WRITE64:
                    axi_write_single(
                        24'(address), value, strobe, operation_status
                    );
                OP_FIXED_BURST:
                    axi_fixed_burst(
                        24'(address), beat_count, operation_status
                    );
                OP_TICK:
                    @(posedge core_clk_i);
                OP_CONTROL:
                    control_request(address, value, beat_count, value, operation_status);
                OP_PROFILE: begin
                    case (address)
                        0: value = dma_cycles;
                        1: value = matrix_cycles;
                        2: value = direct_compute_cycles;
                        3: value = scalar_issue_cycles;
                        default: operation_status = -1;
                    endcase
                end
                OP_EXIT: begin
                    bridge_status = qwen3_vcs_bridge_complete(
                        0, 64'd0, cycle_count_o,
                        memory_read_count_o, memory_write_count_o,
                        {19'd0, scheduler_command_ready_o,
                         scheduler_command_valid_o, completion_count_o,
                         scheduler_admit_count_o, command_accept_count_o,
                         protocol_error_o, core_idle_o, accept_new_cmd_o,
                         task_occupancy_o}
                    );
                    qwen3_vcs_bridge_finish();
                    $finish;
                end
                default:
                    operation_status = -1;
            endcase
            bridge_status = qwen3_vcs_bridge_complete(
                operation_status, value, cycle_count_o,
                memory_read_count_o, memory_write_count_o,
                {19'd0, scheduler_command_ready_o,
                 scheduler_command_valid_o, completion_count_o,
                 scheduler_admit_count_o, command_accept_count_o,
                 protocol_error_o, core_idle_o, accept_new_cmd_o,
                 task_occupancy_o}
            );
            if (bridge_status != 0)
                $fatal(1, "Qwen3 VCS DPI response channel failed");
        end
    end

endmodule
