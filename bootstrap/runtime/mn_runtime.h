/* Minimal checked runtime for the Mongolia bootstrap pipeline (S02-6/7).
   Standalone C11; no Rust dependency. Linked only by the C-emitter output. */
#ifndef MN_RUNTIME_H
#define MN_RUNTIME_H

#include <stddef.h>

#define MN_DEFAULT_MAX_FILE_BYTES (32u * 1024u * 1024u)

/* Allocates n elements of size each; returns NULL on overflow/OOM.
   Caller frees with mn_free. */
void *mn_alloc(size_t n, size_t size);
void *mn_realloc_checked(void *ptr, size_t n, size_t size);
void mn_free(void *ptr);

/* Configure/query maximum file size cap enforced by mn_read_file. */
size_t mn_get_max_file_bytes(void);
void mn_set_max_file_bytes(size_t limit);

/* Reads whole file into a malloc'd buffer (NUL-terminated). Enforces max file
   size cap, handles EINTR/partial reads, and guarantees fd/FILE cleanup on all
   paths. Returns NULL on failure. */
char *mn_read_file(const char *path, size_t *out_len);
/* Writes len bytes to path handling partial writes and always closing handle.
   Returns 0 on success, -1 on failure. */
int mn_write_file(const char *path, const void *data, size_t len);

/* Byte output to stdout (not NUL-terminated semantics). */
void mn_put_bytes(const void *data, size_t len);

/* Process exit with code; flushes stdio. */
void mn_exit(int code);

/* argc/argv passthrough for the emitted main. */
extern int mn_argc;
extern char **mn_argv;

#endif
