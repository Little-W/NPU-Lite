#include <svdpi.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <array>

namespace {
struct Trace {
    std::vector<std::uint8_t> memory = std::vector<std::uint8_t>(2*1024*1024);
    std::string prefix;
    unsigned limit=32, count=0, opcode=0, command=0;
    bool active=false,pending=false;
    std::uint64_t dst_first=0,dst_last=UINT64_MAX;
    bool armed=true,arm_on_done=false;
    std::uint64_t start_after_dst=UINT64_MAX;
    std::array<std::array<std::uint32_t,4>,1024> commands{};
    std::array<bool,1024> command_seen{};
    Trace() {
        const char *p=std::getenv("NPU_SOC_COMPLEX_TRACE_PREFIX");
        if(p) prefix=p;
        const char *n=std::getenv("NPU_SOC_COMPLEX_TRACE_LIMIT");
        if(n) limit=static_cast<unsigned>(std::strtoul(n,nullptr,10));
        if(limit==0 || limit>1024) throw std::runtime_error("trace limit must be 1..1024");
        const char *first=std::getenv("NPU_SOC_COMPLEX_TRACE_DST_FIRST");
        const char *last=std::getenv("NPU_SOC_COMPLEX_TRACE_DST_LAST");
        if(first)dst_first=std::strtoull(first,nullptr,0);
        if(last)dst_last=std::strtoull(last,nullptr,0);
        if(dst_first>dst_last)throw std::runtime_error("invalid trace destination filter");
        const char *after=std::getenv("NPU_SOC_COMPLEX_TRACE_START_AFTER_DST");
        if(after){start_after_dst=std::strtoull(after,nullptr,0);armed=false;}
    }
    std::string path(const char *suffix) const {
        char number[16];std::snprintf(number,sizeof(number),".%04u",count);
        return prefix+number+suffix;
    }
    void write(const char *suffix,const void *data,std::size_t size) const {
        std::ofstream file(path(suffix),std::ios::binary);
        file.write(static_cast<const char *>(data),static_cast<std::streamsize>(size));
        if(!file) throw std::runtime_error("cannot write Complex trace "+path(suffix));
    }
};
Trace &trace() { static Trace instance;return instance; }
}

extern "C" void npu_complex_trace_command(const svBitVecVal *command)
{
    auto &t=trace();if(t.prefix.empty())return;
    const unsigned id=(command[3]>>16)&1023U;
    for(unsigned word=0;word<4;word++)t.commands[id][word]=command[word];
    t.command_seen[id]=true;
}

extern "C" void npu_complex_trace_write(unsigned address,std::uint64_t data,unsigned char strobe)
{
    auto &t=trace();if(t.prefix.empty())return;
    if(address>t.memory.size()-8)throw std::runtime_error("trace L1 address outside 2 MiB");
    for(unsigned byte=0;byte<8;byte++)if(strobe&(1U<<byte))
        t.memory[address+byte]=static_cast<std::uint8_t>(data>>(byte*8));
}
extern "C" void npu_complex_trace_begin(const svBitVecVal *descriptor,unsigned opcode,unsigned command)
{
    auto &t=trace();if(t.prefix.empty())return;
    if(t.pending)throw std::runtime_error("Complex trace overlap");
    t.pending=true;
    const std::uint64_t destination=std::uint64_t(descriptor[8])|
        (std::uint64_t(descriptor[9])<<32);
    t.arm_on_done=!t.armed && destination==t.start_after_dst;
    if(!t.armed)return;
    if(destination<t.dst_first || destination>t.dst_last)return;
    if(command>=1024 || !t.command_seen[command])
        throw std::runtime_error("Complex trace missing original cmd128");
    t.opcode=opcode;t.command=command;t.active=true;
    t.write(".cmd",t.commands[command].data(),16);
    t.write(".desc",descriptor,256);
    t.write(".before",t.memory.data(),t.memory.size());
}
extern "C" int npu_complex_trace_end(unsigned status,std::uint64_t progress)
{
    auto &t=trace();if(t.prefix.empty())return 0;
    if(!t.pending)throw std::runtime_error("Complex trace completion without task");
    t.pending=false;
    if(t.arm_on_done){t.armed=true;t.arm_on_done=false;}
    if(!t.active)return 0;
    t.write(".after",t.memory.data(),t.memory.size());
    const std::uint32_t info[]={t.opcode,t.command,status,
        static_cast<std::uint32_t>(progress),static_cast<std::uint32_t>(progress>>32)};
    t.write(".info",info,sizeof(info));
    std::printf("SOC_COMPLEX_TRACE index=%u opcode=0x%02x command=%u status=%u progress=%llu\n",
        t.count,t.opcode,t.command,status,static_cast<unsigned long long>(progress));
    std::fflush(stdout);t.active=false;++t.count;
    if(t.count==t.limit) {
        std::printf("SOC_COMPLEX_TRACE_COMPLETE count=%u diagnostic_only=1\n",t.count);
        std::fflush(stdout);return 1;
    }
    return 0;
}
