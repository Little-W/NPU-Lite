#include "qwen3_chat_runtime.hpp"

#include <cstdint>
#include <string>

int main()
{
    if (qwen3::detail::context_generation_budget(32768U, 32767U, 512U) != 1U ||
        qwen3::detail::context_generation_budget(32768U, 32768U, 512U) != 0U ||
        qwen3::detail::context_generation_budget(32768U, 32769U, 512U) != 0U ||
        qwen3::detail::context_generation_budget(32768U, 30000U, 512U) != 512U ||
        qwen3::detail::context_generation_budget(0U, 0U, 1U) != 0U) {
        return 1;
    }
    const std::vector<std::uint32_t> empty;
    const std::vector<std::uint32_t> prefix{1U, 2U};
    const std::vector<std::uint32_t> prompt{1U, 2U, 3U};
    const std::vector<std::uint32_t> mismatch{1U, 4U};
    const std::vector<std::uint32_t> longer{1U, 2U, 3U, 4U};
    if (!qwen3::detail::cached_tokens_are_prefix(empty, prompt) ||
        !qwen3::detail::cached_tokens_are_prefix(prefix, prompt) ||
        qwen3::detail::cached_tokens_are_prefix(mismatch, prompt) ||
        qwen3::detail::cached_tokens_are_prefix(longer, prompt)) {
        return 1;
    }

    const std::string split_chinese{" \xe5\x80\xbe"};
    if (qwen3::detail::complete_utf8_prefix(
            std::string_view(split_chinese).substr(0U, 2U)) != 1U ||
        qwen3::detail::complete_utf8_prefix(split_chinese) !=
            split_chinese.size() ||
        qwen3::detail::complete_utf8_prefix("plain ASCII") != 11U) {
        return 1;
    }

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
