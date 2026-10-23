module tb_npu_complex_pv_numerator_bypass;
  logic clk_i=0,reset_n=0,clear_i=0,read_i=0,operand_valid_i=1;
  always #5 clk_i=~clk_i;
  logic [3:0] read_slot_i=3,operand_slot_i=3,retire_slot_i=0;
  logic operand_pending_i=1,retire_i=0,operand_ready_o,bypass_valid_o;
  logic [3:0][31:0] retire_data_i,bypass_data_o;
  npu_complex_pv_numerator_bypass dut(.*);
  initial begin
    retire_data_i=128'hfedcba98_76543210_87654321_12345678;
    repeat(3)@(negedge clk_i);reset_n=1;read_i=1;
    @(negedge clk_i);read_i=0;
    assert(!operand_ready_o && !bypass_valid_o)else $fatal(1,"pending RAW issued early");
    retire_i=1;retire_slot_i=3;#1;
    assert(operand_ready_o && bypass_valid_o && bypass_data_o==retire_data_i)
      else $fatal(1,"same-cycle retirement was not forwarded");
    @(negedge clk_i);retire_i=0;operand_pending_i=0;
    repeat(9)begin
      retire_data_i=~retire_data_i;@(negedge clk_i);
      assert(operand_ready_o && bypass_valid_o &&
          bypass_data_o==128'hfedcba98_76543210_87654321_12345678)
        else $fatal(1,"forwarded operand changed while consumer stalled");
    end
    read_i=1;read_slot_i=4;retire_i=1;retire_slot_i=4;
    retire_data_i=128'h00000004_00000003_00000002_00000001;
    @(negedge clk_i);read_i=0;retire_i=0;operand_slot_i=4;
    #1;assert(bypass_valid_o && bypass_data_o==128'h00000004_00000003_00000002_00000001)
      else $fatal(1,"read-first same-cycle writeback returned old numerator");
    read_i=1;read_slot_i=5;retire_i=1;retire_slot_i=6;
    @(negedge clk_i);read_i=0;retire_i=0;operand_slot_i=5;operand_pending_i=1;
    #1;assert(!bypass_valid_o && !operand_ready_o)
      else $fatal(1,"unrelated slot bypassed pending numerator");
    clear_i=1;@(negedge clk_i);clear_i=0;operand_pending_i=0;
    #1;assert(!bypass_valid_o && operand_ready_o)else $fatal(1,"clear leaked old bypass");
    $display("PV_NUMERATOR_READ_FIRST_STALL_CLEAR_PASS");$finish;
  end
endmodule
