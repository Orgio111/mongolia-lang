/* See mn_runtime.h. Checked-size allocation; no unchecked arithmetic. */
#include "mn_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int mn_argc = 0;
char **mn_argv = NULL;

void *mn_alloc(size_t n, size_t size) {
    if (size != 0 && n > SIZE_MAX / size) {
        return NULL;
    }
    size_t total = n * size;
    if (total == 0) {
        total = 1;
    }
    return malloc(total);
}

void mn_free(void *ptr) { free(ptr); }

char *mn_read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    if (size < 0) {
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    size_t len = (size_t)size;
    char *buf = (char *)mn_alloc(len + 1, 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, len, f);
    fclose(f);
    if (got != len) {
        mn_free(buf);
        return NULL;
    }
    buf[len] = '\0';
    if (out_len) {
        *out_len = len;
    }
    return buf;
}

int mn_write_file(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        return -1;
    }
    size_t put = fwrite(data, 1, len, f);
    int ok = (put == len) && (fclose(f) == 0);
    return ok ? 0 : -1;
}

void mn_put_bytes(const void *data, size_t len) {
    (void)fwrite(data, 1, len, stdout);
}

void mn_exit(int code) {
    fflush(stdout);
    exit(code);
}
