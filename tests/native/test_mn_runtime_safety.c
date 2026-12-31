#define _POSIX_C_SOURCE 200809L
#include "../../bootstrap/runtime/mn_runtime.h"

#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int count_open_fds(void) {
    DIR *d = opendir("/proc/self/fd");
    if (!d) {
        return -1;
    }
    int count = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] != '.') {
            count++;
        }
    }
    closedir(d);
    return count;
}

static int check(const char *name, int ok) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    return ok ? 0 : 1;
}

static int test_runtime_fd_cleanup(void) {
    const char *tmp = "/tmp/mn_rt_fd_test.bin";
    int before = count_open_fds();
    for (int i = 0; i < 100; ++i) {
        const char *msg = "mn-fd-check";
        if (mn_write_file(tmp, msg, strlen(msg)) != 0) {
            return 0;
        }
        size_t len = 0;
        char *buf = mn_read_file(tmp, &len);
        if (!buf || len != strlen(msg) || memcmp(buf, msg, len) != 0) {
            mn_free(buf);
            return 0;
        }
        mn_free(buf);
        if (mn_read_file("/tmp/mn_definitely_missing_123456.bin", NULL) != NULL) {
            return 0;
        }
    }
    unlink(tmp);
    int after = count_open_fds();
    return before >= 0 && before == after;
}

static int test_runtime_max_file_size(void) {
    const char *tmp = "/tmp/mn_rt_size_test.bin";
    int before = count_open_fds();
    size_t orig = mn_get_max_file_bytes();
    mn_set_max_file_bytes(1024);

    char data[1025];
    memset(data, 'X', sizeof(data));
    int ok = 1;
    ok &= (mn_write_file(tmp, data, 1024) == 0);
    size_t len = 0;
    char *exact = mn_read_file(tmp, &len);
    ok &= (exact != NULL && len == 1024);
    mn_free(exact);

    ok &= (mn_write_file(tmp, data, 1025) == 0);
    ok &= (mn_read_file(tmp, &len) == NULL);

    unlink(tmp);
    mn_set_max_file_bytes(orig);
    int after = count_open_fds();
    return ok && (before == after);
}

static int test_runtime_truncated_file(void) {
    const char *tmp = "/tmp/mn_rt_trunc_test.bin";
    int before = count_open_fds();
    int ok = 1;
    /* Empty (0-byte) file reads cleanly with NUL terminator. */
    ok &= (mn_write_file(tmp, "", 0) == 0);
    size_t len = 99;
    char *empty = mn_read_file(tmp, &len);
    ok &= (empty != NULL && len == 0 && empty[0] == '\0');
    mn_free(empty);

    /* Short partial file matches exact length. */
    const char *short_msg = "abc";
    ok &= (mn_write_file(tmp, short_msg, 3) == 0);
    char *back = mn_read_file(tmp, &len);
    ok &= (back != NULL && len == 3 && memcmp(back, short_msg, 3) == 0);
    mn_free(back);

    unlink(tmp);
    int after = count_open_fds();
    return ok && (before == after);
}

static int test_runtime_allocation_overflow(void) {
    int ok = 1;
    ok &= (mn_alloc(SIZE_MAX, 2) == NULL);
    ok &= (mn_alloc((SIZE_MAX / 2) + 1, 2) == NULL);
    ok &= (mn_alloc((SIZE_MAX / 4) + 10, 4) == NULL);
    void *p = mn_alloc(8, sizeof(int));
    ok &= (p != NULL);
    ok &= (mn_realloc_checked(p, SIZE_MAX, 2) == NULL);
    ok &= (mn_realloc_checked(p, (SIZE_MAX / 2) + 1, 2) == NULL);
    mn_free(p);
    return ok;
}

static int test_runtime_open_failure_cleanup(void) {
    int before = count_open_fds();
    int ok = 1;
    ok &= (mn_read_file(NULL, NULL) == NULL);
    ok &= (mn_read_file("/tmp/mn_nonexistent_xyz_999.bin", NULL) == NULL);
    ok &= (mn_read_file("/tmp", NULL) == NULL);
    ok &= (mn_write_file(NULL, "x", 1) == -1);
    ok &= (mn_write_file("/tmp/mn_no_such_dir_999/file.bin", "x", 1) == -1);
    ok &= (mn_write_file("/tmp/mn_null_data.bin", NULL, 5) == -1);
    int after = count_open_fds();
    return ok && (before == after);
}

int main(void) {
    int fails = 0;
    fails += check("test_runtime_fd_cleanup", test_runtime_fd_cleanup());
    fails += check("test_runtime_max_file_size", test_runtime_max_file_size());
    fails += check("test_runtime_truncated_file", test_runtime_truncated_file());
    fails += check("test_runtime_allocation_overflow", test_runtime_allocation_overflow());
    fails += check("test_runtime_open_failure_cleanup", test_runtime_open_failure_cleanup());
    printf(fails == 0 ? "ALL_C_RUNTIME_TESTS_PASS\n" : "C_RUNTIME_FAILURES %d\n", fails);
    return fails == 0 ? 0 : 1;
}
