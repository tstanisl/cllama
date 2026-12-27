#pragma once

#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static void msg_(const char * fname, int line, const char * level, const char * fmt, ...) {
    fprintf(stderr, "%s:%d: %s: ", fname, line, level);
    va_list va;
    va_start(va, fmt);
    vfprintf(stderr, fmt, va);
    va_end(va);
    fputc('\n', stderr);
}

#define ERR(...) msg_(__FILE__, __LINE__, "error" __VA_OPT__(,) __VA_ARGS__, "")
#define ERR_ON(cnd, ...) (cnd ? ERR(__VA_ARGS__), 1 : 0)
#define ERRSTR strerror(errno)

#define CRIT(...) (msg_(__FILE__, __LINE__, "critical" __VA_OPT__(,) __VA_ARGS__, ""), abort())
#define CRIT_ON(cnd, ...) (cnd ? CRIT(__VA_ARGS__), 1 : 0)

#define INFO(...) msg_(__FILE__, __LINE__, "info" __VA_OPT__(,) __VA_ARGS__, "")

#define ASSERT(...) \
    if (__VA_ARGS__); \
    else (msg_(__FILE__, __LINE__, "assert", "%s", # __VA_ARGS__), abort())

typedef uint64_t u64;
typedef  int64_t i64;
typedef uint32_t u32;
typedef  int32_t i32;
typedef uint16_t u16;
typedef  int16_t i16;
typedef  uint8_t u8;
typedef   int8_t i8;
typedef _Float16 f16;
typedef    float f32;
typedef   double f64;

#define container_of(PTR, TYPE, MEMBER) \
    ((TYPE*)((char*)(1 ? (PTR) : &((TYPE*)0)->MEMBER) - offsetof(TYPE, MEMBER)))

#define ARRAY_SIZE(...) (sizeof(__VA_ARGS__) / sizeof 0[__VA_ARGS__])

#define AUTO __auto_type

#define print(...) \
    printf(_Generic((__VA_ARGS__), \
        u64: "%" PRIu64, \
        i64: "%" PRId64, \
        u32: "%" PRIu32, \
        i32: "%" PRId32, \
        u16: "%" PRIu16, \
        i16: "%" PRId16, \
        u8: "%" PRIu8, \
        i8: "%" PRId8, \
        float: "%f", \
        double: "%f", \
        char*: "%s", \
        const char*: "%s"), \
        (__VA_ARGS__)) \

