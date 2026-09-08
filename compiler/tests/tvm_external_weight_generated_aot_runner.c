#include "npu_generated_model.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef TEST_GENERATED_INIT_SYMBOL
#error "TEST_GENERATED_INIT_SYMBOL is required"
#endif
#ifndef TEST_GENERATED_RUN_TOKEN_SYMBOL
#error "TEST_GENERATED_RUN_TOKEN_SYMBOL is required"
#endif
#ifndef TEST_GENERATED_DEINIT_SYMBOL
#error "TEST_GENERATED_DEINIT_SYMBOL is required"
#endif
#ifndef TEST_WEIGHT_BYTES
#error "TEST_WEIGHT_BYTES is required"
#endif
#ifndef TEST_WEIGHT_REGION_OFFSET
#error "TEST_WEIGHT_REGION_OFFSET is required"
#endif
#ifndef TEST_WEIGHT_REGION_BYTES
#error "TEST_WEIGHT_REGION_BYTES is required"
#endif

int tvm_npu_test_platform_init(void);
void tvm_npu_test_platform_shutdown(void);
int tvm_npu_test_generated_platform(
    npu_generated_model_platform_t *platform,
    void **workspace,
    size_t *workspace_bytes);
int tvm_npu_test_configure_resident_weights(
    npu_generated_model_platform_t *platform,
    const uint8_t *image,
    size_t image_bytes,
    size_t region_offset,
    size_t region_bytes);
uint64_t tvm_npu_test_copy_bytes(void);

extern int32_t TEST_GENERATED_INIT_SYMBOL(
    npu_generated_model_session_t *session,
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t arena_bytes);
extern int32_t TEST_GENERATED_RUN_TOKEN_SYMBOL(
    npu_generated_model_session_t *session,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count);
extern int32_t TEST_GENERATED_DEINIT_SYMBOL(
    npu_generated_model_session_t *session);

static const int8_t test_input[6] = {7, -3, 2, -5, 4, 9};
static const int32_t expected_output[8] = {
    38, -18, 12, 2, 28, 43, -38, 44,
};
static int32_t test_output[8];

static uint8_t *read_weight_image(const char *path)
{
    uint8_t *image;
    FILE *stream;

    stream = fopen(path, "rb");
    if (stream == (FILE *)0) {
        return (uint8_t *)0;
    }
    image = (uint8_t *)malloc(TEST_WEIGHT_BYTES);
    if (image == (uint8_t *)0 ||
        fread(image, 1u, TEST_WEIGHT_BYTES, stream) != TEST_WEIGHT_BYTES ||
        fgetc(stream) != EOF) {
        free(image);
        image = (uint8_t *)0;
    }
    (void)fclose(stream);
    return image;
}

static int check_output(void)
{
    uint32_t index;

    for (index = 0u; index < 8u; index++) {
        if (test_output[index] != expected_output[index]) {
            (void)fprintf(
                stderr, "output[%u]=%d expected %d\n",
                index, test_output[index], expected_output[index]);
            return -1;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    npu_generated_model_platform_t platform;
    npu_generated_model_session_t session = {0};
    const void *inputs[1] = {test_input};
    void *outputs[1] = {test_output};
    void *workspace = (void *)0;
    size_t workspace_bytes = 0u;
    uint8_t *weight_image;
    uint32_t iteration;
    int32_t status;

    if (argc != 2) {
        return 2;
    }
    weight_image = read_weight_image(argv[1]);
    if (weight_image == (uint8_t *)0 ||
        tvm_npu_test_platform_init() != 0 ||
        tvm_npu_test_generated_platform(
            &platform, &workspace, &workspace_bytes) != 0 ||
        tvm_npu_test_configure_resident_weights(
            &platform, weight_image, TEST_WEIGHT_BYTES,
            TEST_WEIGHT_REGION_OFFSET, TEST_WEIGHT_REGION_BYTES) != 0) {
        free(weight_image);
        return 3;
    }
    free(weight_image);
    status = TEST_GENERATED_INIT_SYMBOL(
        &session, &platform, (uint8_t *)workspace,
        platform.workspace_physical_address, workspace_bytes);
    if (status != NPU_DRV_OK || tvm_npu_test_copy_bytes() != 0u) {
        (void)fprintf(stderr, "resident init returned %d or copied weights\n", status);
        tvm_npu_test_platform_shutdown();
        return 4;
    }
    for (iteration = 0u; iteration < 2u; iteration++) {
        (void)memset(test_output, 0, sizeof(test_output));
        status = TEST_GENERATED_RUN_TOKEN_SYMBOL(
            &session, inputs, 1u, outputs, 1u);
        if (status != NPU_DRV_OK || check_output() != 0) {
            (void)TEST_GENERATED_DEINIT_SYMBOL(&session);
            tvm_npu_test_platform_shutdown();
            return 5;
        }
    }
    status = TEST_GENERATED_DEINIT_SYMBOL(&session);
    tvm_npu_test_platform_shutdown();
    if (status != NPU_DRV_OK) {
        return 6;
    }
    (void)printf("2/2 external-resident weight tokens correct\n");
    return 0;
}
