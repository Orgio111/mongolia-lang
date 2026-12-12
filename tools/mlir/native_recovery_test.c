/* Exercise the private native ABI boundary from an independent C consumer. */
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "../../crates/mn-cli/src/native/native_abi_v1.h"
static int entries;

void mn_entry(void) {
    if (++entries == 1) {
        mn_fail(2, 4, 10);
    }
    if (entries == 2) {
        int64_t nested[3] = {0};
        assert(mn_native_run_v1(nested) == MN_NATIVE_ABI_ERROR);
    }
}

int main(void) {
    int64_t first[3] = {0};
    assert(mn_native_run_v1(first) == 1);
    assert(first[0] == 2 && first[1] == 4 && first[2] == 10);
    int64_t second[3] = {0};
    assert(mn_native_run_v1(second) == 0);
    assert(second[0] == 0 && second[1] == 0 && second[2] == 0);
    assert(entries == 2);
    assert(mn_native_run_v1(NULL) == MN_NATIVE_ABI_ERROR);
    return 0;
}
