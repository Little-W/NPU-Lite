/* Independent Fraction vectors are shared by the CModel integer primitive
 * and RTL scoreboard. No floating arithmetic is used in this runner. */
#include "npu_exact_requant.h"
#include <inttypes.h>
#include <stdio.h>

int main(int argc, char **argv)
{
    FILE *input;
    uint32_t x, scale;
    int32_t zero, lower, upper, expected, output;
    unsigned exceptional, checked = 0u;
    int fields;
    if (argc != 2 || !(input = fopen(argv[1], "r"))) return 2;
    while ((fields = fscanf(input, "%" SCNx32 " %" SCNx32 " %" SCNd32
            " %" SCNd32 " %" SCNd32 " %" SCNd32 " %u",
            &x, &scale, &zero, &lower, &upper, &expected, &exceptional)) != EOF) {
        int valid;
        if (fields != 7) { fclose(input); return 3; }
        valid = npu_exact_requant_code(x, scale, zero, &output);
        if (valid) output = output < lower ? lower : output > upper ? upper : output;
        if ((valid != 0) != (exceptional == 0u) || (valid && output != expected)) {
            fprintf(stderr, "QFR2 CModel mismatch at vector %u\n", checked);
            fclose(input); return 1;
        }
        ++checked;
    }
    fclose(input);
    if (!checked) return 4;
    printf("PASS QFR2 CModel integer primitive vectors=%u\n", checked);
    return 0;
}
