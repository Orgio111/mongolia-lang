#include <cassert>
#include <cstdint>

#include "../../crates/mn-cli/src/native/native_abi_v1.h"

namespace {
int entries = 0;
}

extern "C" void mn_entry() {
    ++entries;
    if (entries == 1) {
        mn_fail(2, 4, 10);
    }
    if (entries == 2) {
        std::int64_t nested[3] = {};
        assert(mn_native_run_v1(nested) == MN_NATIVE_ABI_ERROR);
    }
}

int main() {
    std::int64_t first[3] = {};
    assert(mn_native_run_v1(first) == MN_NATIVE_TRAP);
    assert(first[0] == 2 && first[1] == 4 && first[2] == 10);

    std::int64_t second[3] = {};
    assert(mn_native_run_v1(second) == MN_NATIVE_OK);
    assert(second[0] == 0 && second[1] == 0 && second[2] == 0);
    assert(mn_native_run_v1(nullptr) == MN_NATIVE_ABI_ERROR);
    assert(entries == 2);
}
