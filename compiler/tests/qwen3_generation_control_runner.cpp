#include "qwen3_chat_runtime.hpp"

#include <cstdint>

int main()
{
    constexpr std::uint32_t stop0 = 151645U;
    constexpr std::uint32_t stop1 = 151643U;
    constexpr std::uint32_t im_end = 151645U;
    constexpr std::uint32_t think_start = 151667U;
    constexpr std::uint32_t think_end = 151668U;

    if (!qwen3::detail::generation_token_is_terminal(
            stop0, stop0, stop1, im_end, think_start, think_end, false) ||
        !qwen3::detail::generation_token_is_terminal(
            stop1, stop0, stop1, im_end, think_start, think_end, false) ||
        !qwen3::detail::generation_token_is_terminal(
            think_start, stop0, stop1, im_end, think_start, think_end, false) ||
        !qwen3::detail::generation_token_is_terminal(
            think_end, stop0, stop1, im_end, think_start, think_end, false) ||
        qwen3::detail::generation_token_is_terminal(
            14582U, stop0, stop1, im_end, think_start, think_end, false) ||
        qwen3::detail::generation_token_is_terminal(
            think_start, stop0, stop1, im_end, think_start, think_end, true) ||
        qwen3::detail::generation_token_is_terminal(
            think_end, stop0, stop1, im_end, think_start, think_end, true) ||
        !qwen3::detail::generation_token_is_terminal(
            im_end, 1U, 2U, im_end, think_start, think_end, true)) {
        return 1;
    }
    return 0;
}
