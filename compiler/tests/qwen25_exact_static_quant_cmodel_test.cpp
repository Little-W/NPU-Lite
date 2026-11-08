#define _Static_assert static_assert
#include "npu_cmodel.h"
#include "qwen_hardware_float_ops.hpp"
#include <iostream>
#include <limits>

int main() {
  qwen3::HardwareFloatOps ops;
  unsigned cases=0;
  for (const unsigned n : {1U,15U,16U,255U,256U,257U,896U,4864U})
    for (const int bits : {8,16})
      for (const float scale : {0.3F,0.5F,0x1p-24F,0x1p-126F,0x1p-140F,16.0F}) {
        std::vector<float> input(n),expected(n);
        const int lower=bits==8 ? -128 : -32768,upper=bits==8 ? 127 : 32767;
        for(unsigned i=0;i<n;++i) {
          input[i]=static_cast<float>((static_cast<int>(i%677U)-338)+0.5)*scale;
          if(i%11U==0 && input[i]!=0.0F)input[i]=std::nextafter(input[i],0.0F);
          const double code=std::max<double>(lower,std::min<double>(upper,
              std::nearbyint(static_cast<double>(input[i])/static_cast<double>(scale))));
          expected[i]=static_cast<float>(code*static_cast<double>(scale));
          if(expected[i]==0.0F)expected[i]=0.0F; // 整数零恢复为规范+0。
        }
        ops.quantize_static(input,scale,bits);
        for(unsigned i=0;i<n;++i)
          if(std::memcmp(&input[i],&expected[i],4U)!=0) {
            std::cerr<<"static quant mismatch n="<<n<<" bits="<<bits<<" scale="<<scale<<" i="<<i<<" actual="<<input[i]<<" expected="<<expected[i]<<"\n";
            return 1;
          }
        ++cases;
      }
  std::vector<float> invalid(16,1.0F);
  invalid[13]=std::numeric_limits<float>::quiet_NaN();
  bool rejected=false;
  try { ops.quantize_static(invalid,0.3F,16); } catch(const std::runtime_error&) { rejected=true; }
  if(!rejected)return 2;
  std::cout<<"PASS actual QFR2 + DMA + FP32_MAC: "<<cases<<" cases, nonfinite rejected\n";
}
