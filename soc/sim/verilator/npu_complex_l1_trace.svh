// 仅诊断编译启用：记录真实 RAM 写入和 Complex 接受/完成时的 L1。
// 不向 RTL 注入结果，不改变访存应答或计算。达到限制后主动结束本次诊断。
`ifdef NPU_SOC_COMPLEX_TRACE
    import "DPI-C" function void npu_complex_trace_command(
        input bit [127:0] command);
    import "DPI-C" function void npu_complex_trace_write(
        input int unsigned address, input longint unsigned data,
        input byte unsigned strobe);
    import "DPI-C" function void npu_complex_trace_begin(
        input bit [2047:0] descriptor, input int unsigned opcode,
        input int unsigned command_id);
    import "DPI-C" function int npu_complex_trace_end(
        input int unsigned status, input longint unsigned progress);
    always @(posedge clk_i) if(reset_n_i) begin
        if(u_dut.u_npu.loaded_cmd_valid && u_dut.u_npu.loaded_cmd_ready)
            npu_complex_trace_command(u_dut.u_npu.loaded_cmd);
        for(int bank=0;bank<16;bank++) begin
            if(u_dut.u_npu.u_engine_cluster.u_l1_fabric.u_l1buf.bank_write_enable_q[bank])
                npu_complex_trace_write(
                    (int'(u_dut.u_npu.u_engine_cluster.u_l1_fabric.u_l1buf.bank_command_q[bank].write_row)*16+bank)*8,
                    u_dut.u_npu.u_engine_cluster.u_l1_fabric.u_l1buf.bank_command_q[bank].wdata,
                    u_dut.u_npu.u_engine_cluster.u_l1_fabric.u_l1buf.bank_command_q[bank].wstrb);
        end
        if(u_dut.u_npu.complex_done_valid && u_dut.u_npu.complex_done_ready)
            if(npu_complex_trace_end(int'(u_dut.u_npu.complex_done_status),
                                    u_dut.u_npu.complex_done_progress)) $finish;
        if(u_dut.u_npu.complex_task_valid && u_dut.u_npu.complex_task_ready)
            npu_complex_trace_begin(u_dut.u_npu.complex_task_desc,
                int'(u_dut.u_npu.complex_task_opcode),int'(u_dut.u_npu.complex_task_command_id));
    end
`endif
