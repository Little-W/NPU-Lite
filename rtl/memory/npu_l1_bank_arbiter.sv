`default_nettype none
// 无存储的轮转选择：after_mask是上次提交者之后的编号集合。
// 固定前缀归约产生one-hot，不依赖补码进位链或SV函数展开。
module npu_l1_rr_select #(parameter int CLIENTS=2)(
  input wire logic [CLIENTS-1:0] eligible_i,after_mask_i,
  output logic [CLIENTS-1:0] grant_o
);
  wire [CLIENTS-1:0] tail=eligible_i & after_mask_i;
  wire [CLIENTS-1:0] candidates=(|tail) ? tail : eligible_i;
  for(genvar c=0;c<CLIENTS;c++)begin:g_candidate
    assign grant_o[c]=candidates[c] &&
      !(|(candidates & ((CLIENTS'(1)<<c)-1'b1)));
  end
endmodule

// 每bank独立仲裁。预约条件分别求兼容胜者，再在提交处选择，
// 防止“先选中不可提交者、再取消”饿死其他可并行的客户端。
module npu_l1_bank_arbiter #(
  parameter int CLIENTS=2,ROW_W=8,PANEL_CHUNKS=2,
  parameter bit PANEL_BLOCKS_BOTH=0,
  localparam int CLIENT_W=CLIENTS<=1 ? 1 : $clog2(CLIENTS),
  localparam int CHUNK_W=$clog2(PANEL_CHUNKS)
)(
  input wire logic clk_i,reset_n,
  input wire logic [CLIENTS-1:0] read_eligible_i,write_eligible_i,
  input wire logic [CLIENTS*ROW_W-1:0] rows_i,
  input wire logic [CLIENTS*CLIENTS-1:0] same_row_i,
  input wire logic panel_active_i,panel_write_i,
  input wire logic [CHUNK_W-1:0] panel_chunk_i,
  input wire logic [PANEL_CHUNKS*ROW_W-1:0] panel_rows_i,
  input wire logic native_active_i,
  input wire logic [CLIENTS-1:0] native_same_row_i,
  output logic read_o,write_o,
  output logic [CLIENTS-1:0] read_grant_o,write_grant_o,
  output logic [CLIENT_W-1:0] read_client_o,write_client_o
);
  logic [CLIENTS-1:0] read_after_q,write_after_q;
  initial if(CLIENTS<1 || ROW_W<1 || PANEL_CHUNKS<2 || (PANEL_CHUNKS&(PANEL_CHUNKS-1))!=0)
    $fatal(1,"invalid L1 bank arbiter geometry");
  logic prefer_write_q;
  wire [CLIENTS-1:0] ordinary_read,ordinary_write,native_write;
  wire [PANEL_CHUNKS*CLIENTS-1:0] panel_read,panel_write;
  npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_read(
    .eligible_i(read_eligible_i),.after_mask_i(read_after_q),.grant_o(ordinary_read));
  npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_write(
    .eligible_i(write_eligible_i),.after_mask_i(write_after_q),.grant_o(ordinary_write));
  npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_native_write(
    .eligible_i(write_eligible_i & ~native_same_row_i),
    .after_mask_i(write_after_q),.grant_o(native_write));
  if(!PANEL_BLOCKS_BOTH)begin:g_panel_compatible
    for(genvar chunk=0;chunk<PANEL_CHUNKS;chunk++)begin:g_chunk
      wire [CLIENTS-1:0] different_row;
      for(genvar c=0;c<CLIENTS;c++)begin:g_row
        assign different_row[c]=rows_i[c*ROW_W+:ROW_W]!=panel_rows_i[chunk*ROW_W+:ROW_W];
      end
      // 分别使用已登记的A/B行，不把阶段选择串到比较和RR之前。
      npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_read(
        .eligible_i(read_eligible_i & different_row),.after_mask_i(read_after_q),
        .grant_o(panel_read[chunk*CLIENTS+:CLIENTS]));
      npu_l1_rr_select #(.CLIENTS(CLIENTS)) u_write(
        .eligible_i(write_eligible_i & different_row),.after_mask_i(write_after_q),
        .grant_o(panel_write[chunk*CLIENTS+:CLIENTS]));
    end
  end else begin:g_panel_exclusive
    assign panel_read='0;assign panel_write='0;
  end
  wire [CLIENTS-1:0] alias_readers;
  for(genvar c=0;c<CLIENTS;c++)begin:g_alias
    assign alias_readers[c]=ordinary_read[c] &&
      (|(ordinary_write & same_row_i[c*CLIENTS+:CLIENTS]));
  end
  wire ordinary_conflict=(|alias_readers) && !panel_active_i && !native_active_i;
  always_comb begin
    read_grant_o=ordinary_read;write_grant_o=ordinary_write;
    if(ordinary_conflict)begin
      if(prefer_write_q)read_grant_o='0;
      else write_grant_o='0;
    end
    if(panel_active_i)begin
      read_grant_o=panel_write_i ? panel_read[panel_chunk_i*CLIENTS+:CLIENTS] : '0;
      write_grant_o=panel_write_i ? '0 : panel_write[panel_chunk_i*CLIENTS+:CLIENTS];
    end
    if(native_active_i)begin
      read_grant_o='0;
      // 面板写已占用物理写口；其他情况下使用与原生读不同行的胜者。
      write_grant_o=(panel_active_i && panel_write_i) ? '0 : native_write;
    end
    read_client_o='0;write_client_o='0;
    for(integer c=0;c<CLIENTS;c++)begin
      read_client_o|=CLIENT_W'(c) & {CLIENT_W{read_grant_o[c]}};
      write_client_o|=CLIENT_W'(c) & {CLIENT_W{write_grant_o[c]}};
    end
    read_o=|read_grant_o;write_o=|write_grant_o;
  end
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin read_after_q<='1;write_after_q<='1;prefer_write_q<=0;end
    else begin
      // 只按实际提交更新指针；未获准的候选保留原请求与响应额度。
      for(integer c=0;c<CLIENTS;c++)begin
        if(read_o)read_after_q[c]<=read_grant_o[CLIENTS-1] ||
          (|(read_grant_o & ((CLIENTS'(1)<<c)-1'b1)));
        if(write_o)write_after_q[c]<=write_grant_o[CLIENTS-1] ||
          (|(write_grant_o & ((CLIENTS'(1)<<c)-1'b1)));
      end
      if(ordinary_conflict)prefer_write_q<=!prefer_write_q;
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n)begin
    assert($onehot0(read_grant_o) && $onehot0(write_grant_o))else $fatal(1,"L1 bank multiple grant");
    assert(!(native_active_i && panel_active_i && !panel_write_i))else $fatal(1,"L1 bank double read reservation");
  end
`endif
endmodule
`default_nettype wire
