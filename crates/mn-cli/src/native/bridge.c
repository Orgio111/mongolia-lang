#include <setjmp.h>
#include <stdint.h>

/* Only generated frames without destructors can lie between run and fail. */
struct recovery {
    jmp_buf target;
    int64_t *trap;
};
static _Thread_local struct recovery *active;
extern void mn_entry(void);

int mn_native_run_v1(int64_t trap[3]) {
    struct recovery frame;
    struct recovery *previous = active;
    frame.trap = trap;
    active = &frame;
    if (setjmp(frame.target) == 0) {
        mn_entry();
        active = previous;
        return 0;
    }
    active = previous;
    return 1;
}

_Noreturn void mn_fail(int64_t code, int64_t start, int64_t end) {
    active->trap[0] = code;
    active->trap[1] = start;
    active->trap[2] = end;
    longjmp(active->target, 1);
}

/* The verifier admits at most 16 elements in each fixed vector. Borrowed
   row-major buffers come from distinct, naturally aligned generated slots. */
void mn_matmul_v1(const double *a, const double *b, double *out,
                  int64_t rows, int64_t inner, int64_t cols) {
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            double sum = 0.0;
            for (int64_t k = 0; k < inner; ++k)
                sum += a[i * inner + k] * b[k * cols + j];
            out[i * cols + j] = sum;
        }
    }
}
