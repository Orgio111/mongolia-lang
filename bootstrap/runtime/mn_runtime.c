/* See mn_runtime.h. Hardened for VXNQR-MN-034 (VXN-071, VXN-072):
   - Unconditional close/fclose on ALL normal and error paths (fixes short-circuit FD leak).
   - Overflow-safe checked allocation and realloc.
   - Explicit max file size cap + regular-file check before allocating.
   - EINTR-safe partial read/write loops. */
#include "mn_runtime.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define MN_POSIX_IO 1
#endif

int mn_argc = 0;
char **mn_argv = NULL;

static size_t g_max_file_bytes = MN_DEFAULT_MAX_FILE_BYTES;

size_t mn_get_max_file_bytes(void) {
    return g_max_file_bytes;
}

void mn_set_max_file_bytes(size_t limit) {
    g_max_file_bytes = (limit == 0) ? MN_DEFAULT_MAX_FILE_BYTES : limit;
}

static int checked_mul_size(size_t n, size_t size, size_t *out) {
    if (size != 0 && n > SIZE_MAX / size) {
        return 0;
    }
    size_t total = n * size;
    if (total > SIZE_MAX / 2) {
        return 0;
    }
    *out = total;
    return 1;
}

void *mn_alloc(size_t n, size_t size) {
    size_t total = 0;
    if (!checked_mul_size(n, size, &total)) {
        return NULL;
    }
    if (total == 0) {
        total = 1;
    }
    return malloc(total);
}

void *mn_realloc_checked(void *ptr, size_t n, size_t size) {
    size_t total = 0;
    if (!checked_mul_size(n, size, &total)) {
        return NULL;
    }
    if (total == 0) {
        total = 1;
    }
    return realloc(ptr, total);
}

void mn_free(void *ptr) { free(ptr); }

char *mn_read_file(const char *path, size_t *out_len) {
    if (path == NULL) {
        return NULL;
    }
    size_t limit = g_max_file_bytes;
    char *buf = NULL;
    size_t len = 0;

#ifdef MN_POSIX_IO
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    int fd = open(path, flags);
    if (fd < 0) {
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return NULL;
    }
    if (S_ISDIR(st.st_mode)) {
        close(fd);
        return NULL;
    }
    size_t cap = 4096;
    if (S_ISREG(st.st_mode)) {
        if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)limit) {
            close(fd);
            return NULL;
        }
        size_t hinted = (size_t)st.st_size;
        if (hinted == SIZE_MAX) {
            close(fd);
            return NULL;
        }
        cap = hinted + 1;
    }
    if (cap == 0) {
        cap = 1;
    }
    buf = (char *)mn_alloc(cap, 1);
    if (!buf) {
        close(fd);
        return NULL;
    }
    for (;;) {
        if (len >= cap - 1) {
            if (len >= limit) {
                /* Check if more bytes remain beyond the limit. */
                char probe = 0;
                ssize_t pn;
                do {
                    pn = read(fd, &probe, 1);
                } while (pn < 0 && errno == EINTR);
                if (pn != 0) {
                    goto fail;
                }
                break;
            }
            size_t new_cap = (cap > SIZE_MAX / 2) ? (limit + 1) : (cap * 2);
            if (new_cap > limit + 1) {
                new_cap = limit + 1;
            }
            if (new_cap <= cap) {
                goto fail;
            }
            char *next = (char *)mn_realloc_checked(buf, new_cap, 1);
            if (!next) {
                goto fail;
            }
            buf = next;
            cap = new_cap;
        }
        size_t want = (cap - 1) - len;
        ssize_t n;
        do {
            n = read(fd, buf + len, want);
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            goto fail;
        }
        if (n == 0) {
            break;
        }
        len += (size_t)n;
        if (len > limit) {
            goto fail;
        }
    }
    close(fd);
    buf[len] = '\0';
    if (out_len) {
        *out_len = len;
    }
    return buf;

fail:
    close(fd);
    mn_free(buf);
    return NULL;
#else
    FILE *f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    if (size < 0 || (uint64_t)size > (uint64_t)limit) {
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    len = (size_t)size;
    if (len == SIZE_MAX) {
        fclose(f);
        return NULL;
    }
    buf = (char *)mn_alloc(len + 1, 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t off = 0;
    while (off < len) {
        size_t got = fread(buf + off, 1, len - off, f);
        if (got == 0) {
            break;
        }
        off += got;
    }
    int close_rc = fclose(f);
    if (off != len || close_rc != 0) {
        mn_free(buf);
        return NULL;
    }
    buf[len] = '\0';
    if (out_len) {
        *out_len = len;
    }
    return buf;
#endif
}

int mn_write_file(const char *path, const void *data, size_t len) {
    if (path == NULL || (len > 0 && data == NULL)) {
        return -1;
    }
#ifdef MN_POSIX_IO
    int flags = O_WRONLY | O_CREAT | O_TRUNC;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    int fd = open(path, flags, 0600);
    if (fd < 0) {
        return -1;
    }
    const unsigned char *p = (const unsigned char *)data;
    size_t off = 0;
    int write_ok = 1;
    while (off < len) {
        ssize_t put;
        do {
            put = write(fd, p + off, len - off);
        } while (put < 0 && errno == EINTR);
        if (put <= 0) {
            write_ok = 0;
            break;
        }
        off += (size_t)put;
    }
    int close_rc = close(fd);
    return (write_ok && close_rc == 0) ? 0 : -1;
#else
    FILE *f = fopen(path, "wb");
    if (!f) {
        return -1;
    }
    const unsigned char *p = (const unsigned char *)data;
    size_t off = 0;
    int write_ok = 1;
    while (off < len) {
        size_t put = fwrite(p + off, 1, len - off, f);
        if (put == 0) {
            write_ok = 0;
            break;
        }
        off += put;
    }
    /* Always call fclose unconditionally (fixes VXN-071 short-circuit leak). */
    int close_rc = fclose(f);
    return (write_ok && close_rc == 0) ? 0 : -1;
#endif
}

void mn_put_bytes(const void *data, size_t len) {
    if (data == NULL && len > 0) {
        return;
    }
    (void)fwrite(data, 1, len, stdout);
}

void mn_exit(int code) {
    fflush(stdout);
    exit(code);
}
