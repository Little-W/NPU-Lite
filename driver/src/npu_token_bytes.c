#include "npu_token_bytes.h"

static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t le64(const uint8_t *p)
{
    return (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32);
}

int npu_token_bytes_init(npu_token_bytes_t *table, const void *data,
                         uint64_t bytes, uint32_t vocabulary_size)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t records, blob, payload, total;
    if (table == NULL) return -1;
    table->records = NULL;
    table->blob = NULL;
    table->blob_bytes = 0;
    table->vocabulary_size = 0;
    if (p == NULL || bytes < 64u || le64(p) != UINT64_C(0x00314b4f5455504e) ||
        le32(p + 8) != 1u || le32(p + 12) != 64u ||
        le32(p + 16) != vocabulary_size || vocabulary_size == 0u ||
        vocabulary_size > UINT32_C(1048576) || le32(p + 20) != 8u ||
        le32(p + 24) != 1u || le32(p + 28) != 0u) return -1;
    records = le64(p + 32);
    blob = le64(p + 40);
    payload = le64(p + 48);
    total = le64(p + 56);
    if (records != 64u || blob != records + (uint64_t)vocabulary_size * 8u ||
        total > bytes || blob > total || payload != total - blob ||
        total > UINT32_MAX) return -1;
    table->records = p + records;
    table->blob = p + blob;
    table->blob_bytes = payload;
    table->vocabulary_size = vocabulary_size;
    return 0;
}

int npu_token_bytes_lookup(const npu_token_bytes_t *table, uint32_t token,
                           const uint8_t **data, uint32_t *bytes)
{
    const uint8_t *record;
    uint32_t offset, flags, count;
    if (table == NULL || data == NULL || bytes == NULL || table->records == NULL ||
        token >= table->vocabulary_size) return -1;
    record = table->records + (uint64_t)token * 8u;
    offset = le32(record);
    flags = le32(record + 4);
    count = flags & UINT32_C(0x3fffffff);
    if ((flags & UINT32_C(0x80000000)) == 0u || count > 4096u ||
        ((flags & UINT32_C(0x40000000)) != 0u && count != 0u) ||
        offset > table->blob_bytes || count > table->blob_bytes - offset) return -1;
    *data = table->blob + offset;
    *bytes = count;
    return 0;
}
