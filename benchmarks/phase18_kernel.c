/* Test/benchmark client of the private CPU ABI. Compile separately from bridge.c. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void mn_entry(void) {}
void mn_matmul_v1(const double *, const double *, double *, int64_t, int64_t, int64_t);
#ifdef MN_BENCH_BLAS
extern void cblas_dgemm(int, int, int, int, int, int, double, const double *,
                       int, const double *, int, double, double *, int);
#endif

static int verify(void) {
    const double values[] = {0., -0., 1., -7., 0x1p-1074, 0x1p1023,
                             INFINITY, -INFINITY, NAN, 0x1.0000002p0, 0x1.ffffffcp-1};
    double a[16], b[16], out[16];
    int cases = 0;
    for (int m = 1; m <= 16; ++m)
        for (int k = 1; m*k <= 16; ++k)
            for (int n = 1; k*n <= 16 && m*n <= 16; ++n)
                for (int seed = 0; seed < 11; ++seed)
                    for (int alias = 0; alias <= 1; ++alias) {
                        for (int i = 0; i < 16; ++i) {
                            a[i] = values[(i+seed)%11];
                            b[i] = values[(3*i+seed)%11];
                            out[i] = 77.;
                        }
                        const double *right = alias ? a : b;
                        mn_matmul_v1(a, right, out, m, k, n);
                        for (int i = 0; i < m*n; ++i) {
                            double expected = 0.;
                            for (int t = 0; t < k; ++t)
                                expected += a[(i/n)*k+t] * right[t*n+i%n];
                            if (!(isnan(expected) && isnan(out[i])) &&
                                memcmp(&expected, &out[i], sizeof(double))) return 1;
                        }
                        for (int i = m*n; i < 16; ++i)
                            if (out[i] != 77.) return 1;
                        ++cases;
                    }
    printf("%d shape/input cases\n", cases);
    return 0;
}

static double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(2);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* Three disjoint 64 MiB buffers. Allocation and first touch are excluded.
   Stream distinct 4x4 matrices through the same ABI used by linked programs. */
static int stream(void) {
    const size_t count = ((size_t)64 << 20) / sizeof(double);
    double *a = malloc(count * sizeof(*a));
    double *b = malloc(count * sizeof(*b));
    double *out = malloc(count * sizeof(*out));
    int status = 1;
    if (a && b && out) {
        for (size_t i = 0; i < count; ++i) {
            a[i] = (double)(1 + i%16);
            b[i] = (i%5 == 0 && i%16 == 0) ? 2. : 1.;
            out[i] = 0.;
        }
        double start = seconds();
        for (size_t i = 0; i < count; i += 16)
            mn_matmul_v1(a+i, b+i, out+i, 4, 4, 4);
        double elapsed = seconds() - start, checksum = 0.;
        for (size_t i = 0; i < count; ++i) checksum += out[i];
        printf("%.9f %.0f\n", elapsed, checksum);
        status = 0;
    }
    free(out);
    free(b);
    free(a);
    return status;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "stream")) return stream();
    if (argc == 2 && !strcmp(argv[1], "verify")) return verify();
    if (argc != 3) return 2;
    int n = atoi(argv[1]), reps = atoi(argv[2]);
    if (n < 1 || n > 4 || reps < 1) return 2;
    double a[16], b[16], out[16], checksum = 0.;
    for (int i = 0; i < 16; ++i) { a[i] = 1.+i; b[i] = 16.-i; }
    double start = seconds();
    for (int i = 0; i < reps; ++i) {
        a[0] = 1. + (i & 7);
#ifdef MN_BENCH_BLAS
        cblas_dgemm(101,111,111,n,n,n,1.,a,n,b,n,0.,out,n);
#else
        mn_matmul_v1(a,b,out,n,n,n);
#endif
        checksum += out[i % (n*n)];
    }
    printf("%.9f %.0f\n", seconds() - start, checksum);
    return 0;
}
