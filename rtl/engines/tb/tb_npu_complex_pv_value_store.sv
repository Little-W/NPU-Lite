// 用宿主ldexpf核验全部INT16码值/全部六位指数，并检查覆盖保护、首尾解包和clear。
module tb_npu_complex_pv_value_store;
  import "DPI-C" function int unsigned npu_pv_value_i16_reference(input int value,input int exponent);
  logic clk=0,reset_n=0,clear=0,int16_mode=1,valid=0,ready;
  logic [5:0] exponent=0,first=0,scalar_lane=0;
  logic [63:0] data=0;
  logic [2:0] offset=0;
  logic guard=0,scalar_valid=0,read_valid=0,pending;
  logic [4:0] consumed=16;
  logic [31:0] scalar_data=0;
  logic [3:0] read_addr=0;
  logic [3:0][31:0] result;
  logic [31:0] expected[0:63];
  integer checks=0;
  always #5 clk=~clk;
  npu_complex_pv_value_store dut(
    .beat_narrow_i(1'b0),
    .clk_i(clk),.reset_n,.clear_i(clear),.int16_i(int16_mode),.exponent_i(exponent),
    .beat_valid_i(valid),.beat_ready_o(ready),.beat_data_i(data),.beat_byte_offset_i(offset),
    .beat_first_lane_i(first),.overwrite_guard_i(guard),.consumed_quads_i(consumed),
    .scalar_write_valid_i(scalar_valid),.scalar_write_lane_i(scalar_lane),
    .scalar_write_data_i(scalar_data),.read_valid_i(read_valid),.read_addr_i(read_addr),
    .read_data_o(result),.write_pending_o(pending));

  task automatic check_quad(input integer address);
    @(negedge clk);read_valid=1;read_addr=4'(address);
    @(negedge clk);read_valid=0;
    for(integer b=0;b<4;b++)begin
      assert(result[b]===expected[address*4+b])
        else $fatal(1,"value-store addr=%0d bank=%0d got=%h expected=%h",address,b,result[b],expected[address*4+b]);
      checks++;
    end
  endtask
  task automatic send;
    valid=1;
    @(posedge clk);assert(ready)else $fatal(1,"unexpected value-store block");
    @(negedge clk);valid=0;
    @(negedge clk);
  endtask
  initial begin
    repeat(3)@(negedge clk);reset_n=1;
    // Fill all64 words through the distinct scalar write port.
    for(integer lane=0;lane<64;lane++)begin
      scalar_valid=1;scalar_lane=6'(lane);scalar_data=32'hdead0000+32'(lane);
      expected[lane]=scalar_data;@(negedge clk);
    end
    scalar_valid=0;
    for(integer exp=-32;exp<32;exp++)begin
      exponent=6'(exp);first=0;offset=0;int16_mode=1;
      for(integer code=0;code<65536;code+=4)begin
        for(integer b=0;b<4;b++)begin
          data[b*16+:16]=16'(code+b);
          expected[b]=npu_pv_value_i16_reference(code+b,exp);
        end
        send();check_quad(0);
      end
    end
    $display("PV_VALUE_STORE_ALL_I16_EXPONENTS_PASS values=%0d",checks);
    // Unaligned beat heads and row tails: only physically present elements overwrite.
    for(integer mode=0;mode<2;mode++)begin
      int16_mode=1'(mode);exponent=6'(-3);
      for(integer start=0;start<64;start++)begin
        for(integer head=0;head<8;head+=(mode?2:4))begin
          integer elements,bytes;
          bytes=mode?2:4;elements=(8-head)/bytes;
          if(elements>64-start)elements=64-start;
          first=6'(start);offset=3'(head);data=64'h7fc1234580000000;
          for(integer e=0;e<elements;e++)begin
            if(mode)begin
              data[(head+e*bytes)*8+:16]=16'(start*17+e-500);
              expected[start+e]=npu_pv_value_i16_reference(start*17+e-500,-3);
            end else expected[start+e]=32'(data >> ((head+e*bytes)*8));
          end
          send();check_quad(start/4);
          if((start+elements-1)/4!=start/4)check_quad((start+elements-1)/4);
        end
      end
    end
    int16_mode=1;exponent=0;guard=1;consumed=0;first=3;offset=0;
    data=64'h0004000300020001;valid=1;
    repeat(3)begin @(negedge clk);assert(!ready && !pending);end
    consumed=1;repeat(3)begin @(negedge clk);assert(!ready && !pending);end
    // Beat crosses two quads; granting only the first must not overwrite either.
    check_quad(0);check_quad(1);consumed=2;
    @(posedge clk);assert(ready);@(negedge clk);valid=0;@(negedge clk);
    for(integer e=0;e<4;e++)expected[3+e]=npu_pv_value_i16_reference(e+1,0);
    check_quad(0);check_quad(1);
    // A pending conversion is discarded by clear; stored payload has no data reset.
    guard=0;first=0;data=64'h4444333322221111;valid=1;
    @(negedge clk);valid=0;clear=1;
    @(negedge clk);clear=0;
    check_quad(0);
    assert(!pending);
    $display("PV_VALUE_STORE_GUARD_UNALIGNED_CLEAR_PASS checks=%0d",checks);
    $finish;
  end
  initial begin #1000000000;$fatal(1,"value-store timeout");end
endmodule
