#include "mn_runtime.h"

#include <stdio.h>
#include <string.h>

static int check(const char *name, int ok) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    return ok ? 0 : 1;
}

int main(void) {
    int fails = 0;
    void *p = mn_alloc(4, 8);
    fails += check("alloc", p != NULL);
    mn_free(p);
    fails += check("alloc-overflow", mn_alloc((size_t)-1, 2) == NULL);
    fails += check("alloc-zero", mn_alloc(0, 1) != NULL);

    const char *msg = "hello mn";
    fails += check("write", mn_write_file("mn_runtime_test.txt", msg, 8) == 0);
    size_t len = 0;
    char *back = mn_read_file("mn_runtime_test.txt", &len);
    fails += check("read", back != NULL && len == 8 && memcmp(back, msg, 8) == 0);
    mn_free(back);
    fails += check("read-missing", mn_read_file("mn_no_such_file_xyz.bin", NULL) == NULL);

    mn_put_bytes("out\n", 4);
    printf(fails == 0 ? "ALL PASS\n" : "FAILURES %d\n", fails);
    return fails == 0 ? 0 : 1;
}
