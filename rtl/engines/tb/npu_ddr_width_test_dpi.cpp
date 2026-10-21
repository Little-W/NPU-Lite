#include <unordered_map>

// 仅测试 DDR 模型的宽拍拆装；数据类型与 longint unsigned 的 DPI 声明一致。
namespace {
std::unordered_map<unsigned long long, unsigned long long> words;
}
extern "C" unsigned long long npu_soc_ddr_read_word(unsigned long long offset)
{
    const auto found = words.find(offset);
    return found == words.end() ? 0ULL : found->second;
}
extern "C" void npu_soc_ddr_write_word(unsigned long long offset,
                                        unsigned long long value)
{
    words[offset] = value;
}
