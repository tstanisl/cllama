#pragma once

#include <assert.h>
#include <stdint.h>

typedef  int8_t  i8;
typedef uint8_t  u8;
typedef int32_t i32;
typedef int64_t i64;
typedef   float f32;
typedef  double f64;

#define CTENSOR_REP(_i, _N) \
    for (i64 _i = 0, _i ## __rng = (_N); _i < _i ## __rng; ++_i)

#define CTENSOR_RESHAPE(p, IDIMS, ODIMS) \
    ( assert( sizeof(char IDIMS) == sizeof (char ODIMS) ), \
      (void)(0 ? (char(*)IDIMS)0 : (char(*)ODIMS),         \
      (typeof( (*p) IDIMS )(*) ODIMS) (p) )                \


#ifndef CTENSOR_NO_SHORT_NAMES

#define REP CTENSOR_REP
#define RESHAPE CTENSOR_RESHAPE

#endif
