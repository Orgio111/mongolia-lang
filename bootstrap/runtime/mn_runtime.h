/* Minimal checked runtime for the Mongolia bootstrap pipeline (S02-6/7).
   Standalone C11; no Rust dependency. Linked only by the C-emitter output. */
#ifndef MN_RUNTIME_H
#define MN_RUNTIME_H

#include <stddef.h>

/* Allocates n elements of size each; returns NULL on overflow/OOM.
   Caller frees with mn_free. */
void *mn_alloc(size_t n, size_t size);
void mn_free(void *ptr);

/* Reads whole file into a malloc'd buffer (NUL-terminated). Returns byte
   count including terminator slot usage via *out_len; NULL on failure. */
char *mn_read_file(const char *path, size_t *out_len);
/* Writes len bytes to path. Returns 0 on success, -1 on failure. */
int mn_write_file(const char *path, const void *data, size_t len);

/* Byte output to stdout (not NUL-terminated semantics). */
void mn_put_bytes(const void *data, size_t len);

/* Process exit with code; flushes stdio. */
void mn_exit(int code);

/* argc/argv passthrough for the emitted main. */
extern int mn_argc;
extern char **mn_argv;

#endif
