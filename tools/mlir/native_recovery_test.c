/* Exercise two synchronous invocations of the private native trap boundary. */
#include <assert.h>
#include <stdint.h>

extern int mn_native_run_v1(int64_t trap[3]);
extern _Noreturn void mn_fail(int64_t code, int64_t start, int64_t end);
static int entries;

void mn_entry(void) {
    if (++entries == 1)
        mn_fail(2, 4, 10);
}

int main(void) {
    int64_t first[3] = {0};
    assert(mn_native_run_v1(first) == 1);
    assert(first[0] == 2 && first[1] == 4 && first[2] == 10);
    int64_t second[3] = {0};
    assert(mn_native_run_v1(second) == 0);
    assert(second[0] == 0 && second[1] == 0 && second[2] == 0);
    assert(entries == 2);
    return 0;
}
