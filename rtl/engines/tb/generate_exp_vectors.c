#include "npu_cmodel.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void emit(uint32_t raw)
{
    float x,y;
    uint32_t expected;
    memcpy(&x,&raw,4);
    y=npu_exp_approx(x);
    memcpy(&expected,&y,4);
    printf("%08x%08x\n",expected,raw);
}
int main(void)
{
    static const uint32_t edges[32]={
        0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,
        0x7f800000,0xff800000,0x7fc00000,0xffc00000,0x7f800001,0xff800001,0x7fffffff,0xffffffff,
        0x41800000,0x417fffff,0x41800001,0xc1800000,0xc17fffff,0xc1800001,0x3f000000,0xbf000000,
        0x3eb17217,0x3eb17218,0x3eb17219,0xbeb17217,0xbeb17218,0xbeb17219,0x7f7fffff,0xff7fffff};
    uint32_t state=0x2538c147;
    for(int i=-16384;i<=16384;i++) {
        float x=(float)i/1024.0f;
        uint32_t raw;
        memcpy(&raw,&x,4);emit(raw);
    }
    for(unsigned i=0;i<32768;i++) {
        state^=state<<13;state^=state>>17;state^=state<<5;emit(state);
    }
    for(unsigned i=0;i<32;i++)emit(edges[i]);
    return 0;
}
