#include <cmath>
#include <cstdint>
#include <cstring>

// Independent mathematical oracle; no RTL/CModel conversion helpers are used.
extern "C" unsigned npu_pv_value_i16_reference(int value, int exponent) {
    const float result = std::ldexp(static_cast<float>(static_cast<std::int16_t>(value)), exponent);
    std::uint32_t bits;
    std::memcpy(&bits, &result, sizeof(bits));
    return bits;
}
