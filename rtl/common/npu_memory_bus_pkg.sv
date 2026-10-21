// 内部信号分组的最大容量为 256 bit；实际拍宽由模块参数确定。
// 高位补零不改变 AXI size/burst，也不会把有效拍截成窄拍。
package npu_memory_bus_pkg;
  typedef struct packed {
    logic valid,write,rsp_ready;
    logic [47:0] addr;logic [255:0] data;
    logic [31:0] strb;logic [7:0] len;
  } npu_mif_source_t;
  typedef struct packed {
    logic ready,valid;logic [255:0] data;logic [2:0] status;
  } npu_mif_return_t;
  typedef struct packed {
    logic [8-1:0] awid;
    logic [48-1:0] awaddr;
    logic [8-1:0] awlen;
    logic [3-1:0] awsize;
    logic [2-1:0] awburst;
    logic [1-1:0] awlock;
    logic [4-1:0] awcache;
    logic [3-1:0] awprot;
    logic [4-1:0] awqos;
    logic [1-1:0] awvalid;
    logic [256-1:0] wdata;
    logic [32-1:0] wstrb;
    logic [1-1:0] wlast;
    logic [1-1:0] wvalid;
    logic [1-1:0] bready;
    logic [8-1:0] arid;
    logic [48-1:0] araddr;
    logic [8-1:0] arlen;
    logic [3-1:0] arsize;
    logic [2-1:0] arburst;
    logic [1-1:0] arlock;
    logic [4-1:0] arcache;
    logic [3-1:0] arprot;
    logic [4-1:0] arqos;
    logic [1-1:0] arvalid;
    logic [1-1:0] rready;
  } npu_axi_request_t;
  typedef struct packed {
    logic [1-1:0] awready;
    logic [1-1:0] wready;
    logic [8-1:0] bid;
    logic [2-1:0] bresp;
    logic [1-1:0] bvalid;
    logic [1-1:0] arready;
    logic [8-1:0] rid;
    logic [256-1:0] rdata;
    logic [2-1:0] rresp;
    logic [1-1:0] rlast;
    logic [1-1:0] rvalid;
  } npu_axi_response_t;
endpackage
