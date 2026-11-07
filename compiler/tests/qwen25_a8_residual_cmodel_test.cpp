#define _Static_assert static_assert
#include "npu_cmodel.h"
#include "qwen_hardware_float_ops.hpp"
#include <cmath>
#include <iostream>
int main() {
  qwen3::HardwareFloatOps ops;
  unsigned cases = 0U;
  for (const std::size_t n : {1U, 255U, 256U, 896U, 1792U, 4864U}) {
    for (const float clip : {1.0F, 0.98F}) {
      for (const float magnitude : {0.0F, 0x1p-25F, 0.25F, 16.0F}) {
        std::vector<float> x(n);
        for (std::size_t i=0; i<n; ++i) x[i]=magnitude*static_cast<float>(static_cast<int>((i*7919U+3U)%1021U)-510)/511.0F;
        std::array<std::uint32_t,16> state;
        const auto codes=ops.dynamic_a8(x,clip,state);
        float scale;std::memcpy(&scale,&state[4],4U);
        const auto actual=ops.activation_residual(x,clip);
        for (std::size_t i=0; i<n; ++i) {
          const float expected=std::fma(static_cast<float>(codes[i]),-scale,x[i]);
          if (std::memcmp(&expected,&actual[i],4U)!=0) {
            std::cerr << "residual mismatch n="<<n<<" i="<<i<<"\n";return 1;
          }
        }
        ++cases;
      }
    }
  }
  std::cout << "DMA + FP32_MAC residual exactly matches independent FMA: " << cases << " cases\n";
}
