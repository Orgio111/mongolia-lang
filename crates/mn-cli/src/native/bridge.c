#include <setjmp.h>
#include <stdint.h>
#include <stdlib.h>

#include "native_abi_v1.h"

/* Only generated frames without destructors can lie between run and fail. */
struct recovery {
    jmp_buf target;
    int64_t *trap;
};
static _Thread_local struct recovery *active;
extern void mn_entry(void);

int mn_native_run_v1(int64_t trap[3]) {
    if (trap == NULL || active != NULL) {
        return MN_NATIVE_ABI_ERROR;
    }
    struct recovery frame;
    struct recovery *previous = active;
    frame.trap = trap;
    trap[0] = 0;
    trap[1] = 0;
    trap[2] = 0;
    active = &frame;
    if (setjmp(frame.target) == 0) {
        mn_entry();
        active = previous;
        return MN_NATIVE_OK;
    }
    active = previous;
    return MN_NATIVE_TRAP;
}

_Noreturn void mn_fail(int64_t code, int64_t start, int64_t end) {
    if (active == NULL || active->trap == NULL) {
        abort();
    }
    active->trap[0] = code;
    active->trap[1] = start;
    active->trap[2] = end;
    longjmp(active->target, 1);
}

/* Opt-in numerical policy for matmul only. Strict mode forbids contraction. */
static inline double accumulate(double sum, double left, double right) {
#ifdef MN_FUSED_MATMUL
    return __builtin_fma(left, right, sum);
#else
    return sum + left * right;
#endif
}

/* Columns are independent. Keep each dot product in increasing k order. */
static inline __attribute__((always_inline))
void four_columns(const double *a, const double *b, double *out, int64_t rows) {
    for (int64_t i = 0; i < rows; ++i) {
        double sums[4] = {0};
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 4; ++j)
                sums[j] = accumulate(sums[j], a[i * 4 + k], b[k * 4 + j]);
        for (int j = 0; j < 4; ++j)
            out[i * 4 + j] = sums[j];
    }
}

#if defined(__x86_64__) && defined(__OPTIMIZE__) && !defined(MN_BASELINE_ONLY)
#define MN_DISPATCH_AVX2
__attribute__((target("avx2")))
static void four_columns_avx2(const double *a, const double *b, double *out, int64_t rows) {
    four_columns(a, b, out, rows);
}
#endif

/* Verified fixed vectors have at most 16 elements each. Inputs may coincide.
   The generated output buffer is always disjoint from both inputs. */
void mn_matmul_v1(const double *a, const double *b, double *out,
                  int64_t rows, int64_t inner, int64_t cols) {
    if (inner == 4 && cols == 4) {
#ifdef MN_DISPATCH_AVX2
        if (__builtin_cpu_supports("avx2")) {
            four_columns_avx2(a, b, out, rows);
            return;
        }
#endif
        four_columns(a, b, out, rows);
        return;
    }
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            double sum = 0.0;
            for (int64_t k = 0; k < inner; ++k)
                sum = accumulate(sum, a[i * inner + k], b[k * cols + j]);
            out[i * cols + j] = sum;
        }
    }
}
