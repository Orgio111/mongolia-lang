#ifndef MONGOLIA_NATIVE_ABI_V1_H
#define MONGOLIA_NATIVE_ABI_V1_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define MN_NATIVE_NORETURN [[noreturn]]
#else
#define MN_NATIVE_NORETURN _Noreturn
#endif

/* Status values are part of the paired private runtime contract. */
enum mn_native_status_v1 {
    MN_NATIVE_OK = 0,
    MN_NATIVE_TRAP = 1,
    MN_NATIVE_ABI_ERROR = 2,
};

/* trap is borrowed for one synchronous call and must point to three int64_t. */
int mn_native_run_v1(int64_t trap[3]);

/* Only generated frames without destructors may call this function. */
MN_NATIVE_NORETURN void mn_fail(int64_t code, int64_t start, int64_t end);

/* Inputs are borrowed; output is disjoint and writable for rows*cols values. */
void mn_matmul_v1(const double *a, const double *b, double *out,
                  int64_t rows, int64_t inner, int64_t cols);

#ifdef __cplusplus
}
#undef MN_NATIVE_NORETURN
#else
#undef MN_NATIVE_NORETURN
#endif

#endif
