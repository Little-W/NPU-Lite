#include "npu_packed_int4.h"

#include "npu_driver.h"

#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                                   \
    do {                                                                   \
        if (!(condition)) {                                                \
            fprintf(stderr, "check failed: %s:%d: %s\n",                 \
                    __FILE__, __LINE__, #condition);                       \
            return 1;                                                      \
        }                                                                  \
    } while (0)

int main(void)
{
    const int8_t values[5] = {-8, -1, 0, 3, 7};
    int8_t unpacked[5] = {0};
    int8_t invalid[1] = {8};
    uint8_t packed[3] = {0xffu, 0xffu, 0xffu};

    CHECK(npu_packed_int4_row_bytes(0u) == 0u);
    CHECK(npu_packed_int4_row_bytes(5u) == 3u);
    CHECK(npu_packed_int4_pack_row(packed, sizeof(packed), values, 5u) ==
          NPU_DRV_OK);
    CHECK(packed[0] == 0xf8u && packed[1] == 0x30u && packed[2] == 0x07u);
    CHECK(npu_packed_int4_unpack_row(unpacked, 5u, packed, sizeof(packed),
                                     5u) == NPU_DRV_OK);
    CHECK(memcmp(values, unpacked, sizeof(values)) == 0);
    CHECK(npu_packed_int4_pack_row(packed, 0u, values, 5u) ==
          NPU_DRV_EINVAL);
    CHECK(npu_packed_int4_pack_row(packed, sizeof(packed), invalid, 1u) ==
          NPU_DRV_ERANGE);
    return 0;
}
