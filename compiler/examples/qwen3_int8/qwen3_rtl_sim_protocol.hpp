#ifndef QWEN3_RTL_SIM_PROTOCOL_HPP
#define QWEN3_RTL_SIM_PROTOCOL_HPP

#include <cstdint>

namespace qwen3::rtl_sim {

constexpr std::uint32_t kProtocolMagic = 0x4e505552U;
constexpr std::uint32_t kMaxBurstBeats = 16U;

enum class Operation : std::uint32_t {
  kRead64 = 1,
  kWrite64 = 2,
  kFixedBurst = 3,
  kTick = 4,
  kExit = 5,
  // Execute the driver's control-register transaction entirely in VCS.
  // address=control opcode, value=arg0, beats={arg1, poll limit}.
  kControl = 6,
  kProfile = 7, // Read a testbench counter without advancing RTL clocks.
};

struct Request {
  std::uint32_t magic = kProtocolMagic;
  std::uint32_t operation = 0;
  std::uint64_t address = 0;
  std::uint64_t value = 0;
  std::uint64_t beats[kMaxBurstBeats]{};
  std::uint32_t beat_count = 0;
  std::uint8_t strobe = 0;
  std::uint8_t reserved[3]{};
};

struct Response {
  std::uint32_t magic = kProtocolMagic;
  std::int32_t status = 0;
  std::uint64_t value = 0;
  std::uint64_t cycles = 0;
  std::uint64_t memory_reads = 0;
  std::uint64_t memory_writes = 0;
  std::uint64_t debug_snapshot = 0;
};

static_assert(sizeof(Request) == 160);
static_assert(sizeof(Response) == 48);

} // namespace qwen3::rtl_sim

#endif
