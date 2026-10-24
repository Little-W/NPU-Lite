#ifndef NPU_TOKEN_BYTES_H
#define NPU_TOKEN_BYTES_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 完整词表的DDR视图。初始化只读固定头部，不扫描或搬运整个词表。 */
typedef struct {
    const uint8_t *records;
    const uint8_t *blob;
    uint64_t blob_bytes;
    uint32_t vocabulary_size;
} npu_token_bytes_t;

int npu_token_bytes_init(npu_token_bytes_t *table, const void *data,
                         uint64_t bytes, uint32_t vocabulary_size);
/* 成功时返回原始字节切片；special长度为0，缺失/越界ID返回失败。 */
int npu_token_bytes_lookup(const npu_token_bytes_t *table, uint32_t token,
                           const uint8_t **data, uint32_t *bytes);
#ifdef __cplusplus
}
#endif
#endif
