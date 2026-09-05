#include <stdint.h>
#include <stddef.h>

#include "../include/utils.h"

uint64_t get_cycle_value()
{
    uint64_t cycle;

#if defined(__riscv_xlen) && (__riscv_xlen == 64)
    cycle = read_csr(cycle);
#else
    cycle = read_csr(cycle);
    cycle += (uint64_t)(read_csr(cycleh)) << 32;
#endif

    return cycle;
}

void busy_wait(uint32_t us)
{
    uint64_t tmp;
    uint32_t count;

    count = us * CPU_FREQ_MHZ;
    tmp = get_cycle_value();

    while (get_cycle_value() < (tmp + count));
}

void global_irq_enable()
{
    asm volatile("csrs  mstatus, %0\n" : : "r"(0x8));
}

void global_irq_disable()
{
    asm volatile("csrc  mstatus, %0\n" : : "r"(0x8));
}

void mtime_irq_enable()
{
    asm volatile("csrs  mie, %0\n" : : "r"(0x80));
}

void mtime_irq_disable()
{
    asm volatile("csrc  mie, %0\n" : : "r"(0x80));
}

#if defined(__riscv_xlen) && (__riscv_xlen == 64)
void *memcpy(void *dst, const void *src, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;

    while (n-- != 0) {
        *d++ = *s++;
    }

    return dst;
}

void *memset(void *dst, int value, size_t n)
{
    volatile unsigned char *p = (volatile unsigned char *)dst;

    while (n-- != 0) {
        *p++ = (unsigned char)value;
    }

    return dst;
}

void *memmove(void *dst, const void *src, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;

    if (d == s || n == 0) {
        return dst;
    }

    if (d < s) {
        while (n-- != 0) {
            *d++ = *s++;
        }
    } else {
        d += n;
        s += n;
        while (n-- != 0) {
            *--d = *--s;
        }
    }

    return dst;
}

int memcmp(const void *a, const void *b, size_t n)
{
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;

    while (n-- != 0) {
        if (*pa != *pb) {
            return (int)*pa - (int)*pb;
        }
        pa++;
        pb++;
    }

    return 0;
}

size_t strlen(const char *s)
{
    const char *p = s;

    while (*p != '\0') {
        p++;
    }

    return (size_t)(p - s);
}

int strcmp(const char *a, const char *b)
{
    while (*a != '\0' && *a == *b) {
        a++;
        b++;
    }

    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

int strncmp(const char *a, const char *b, size_t n)
{
    while (n-- != 0) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;

        if (ca != cb) {
            return (int)ca - (int)cb;
        }
        if (ca == '\0') {
            return 0;
        }
    }

    return 0;
}

char *strcpy(char *dst, const char *src)
{
    char *ret = dst;

    while ((*dst++ = *src++) != '\0') {
    }

    return ret;
}

char *strncpy(char *dst, const char *src, size_t n)
{
    char *ret = dst;

    while (n != 0 && *src != '\0') {
        *dst++ = *src++;
        n--;
    }
    while (n-- != 0) {
        *dst++ = '\0';
    }

    return ret;
}

char *strcat(char *dst, const char *src)
{
    char *ret = dst;

    while (*dst != '\0') {
        dst++;
    }
    while ((*dst++ = *src++) != '\0') {
    }

    return ret;
}
#endif
