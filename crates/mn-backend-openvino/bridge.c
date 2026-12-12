#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__clang__)
#    if __has_include(<openvino/c/openvino.h>)
#        include <openvino/c/openvino.h>
#    else
#        define MN_OPENVINO_EDITOR_STUB 1
#    endif
#else
#    include <openvino/c/openvino.h>
#endif

#if defined(MN_OPENVINO_EDITOR_STUB)

typedef int (*mn_ov_cancel_fn)(void *context);

static int mn_ov_unavailable(char *err) {
    if (err != NULL) {
        snprintf(err, 256, "%s", "OpenVINO C SDK header is unavailable");
    }
    return 0;
}

int mn_ov_devices(char *dest, size_t cap, char *err) {
    (void)dest;
    (void)cap;
    return mn_ov_unavailable(err);
}

int mn_ov_session_open(const char *path, const char *device, const char *cache,
                       const int64_t *dims, size_t rank, void **session,
                       char *err) {
    (void)path;
    (void)device;
    (void)cache;
    (void)dims;
    (void)rank;
    (void)session;
    return mn_ov_unavailable(err);
}

int mn_ov_session_infer(void *session, const int64_t *dims, size_t rank,
                        const float *input, size_t count, float *output,
                        size_t capacity, size_t *written, int64_t *shape,
                        size_t *out_rank, char *err, uint64_t timeout_ms,
                        mn_ov_cancel_fn cancel, void *cancel_context) {
    (void)session;
    (void)dims;
    (void)rank;
    (void)input;
    (void)count;
    (void)output;
    (void)capacity;
    (void)written;
    (void)shape;
    (void)out_rank;
    (void)timeout_ms;
    (void)cancel;
    (void)cancel_context;
    return mn_ov_unavailable(err);
}

void mn_ov_session_free(void *session) {
    (void)session;
}

int mn_ov_run_cancelable(const char *path, const char *device, const char *cache,
                         const int64_t *dims, size_t rank, const float *input,
                         size_t count, float *output, size_t capacity,
                         size_t *written, int64_t *shape, size_t *out_rank,
                         char *err, uint64_t timeout_ms,
                         mn_ov_cancel_fn cancel, void *cancel_context) {
    (void)path;
    (void)device;
    (void)cache;
    (void)dims;
    (void)rank;
    (void)input;
    (void)count;
    (void)output;
    (void)capacity;
    (void)written;
    (void)shape;
    (void)out_rank;
    (void)timeout_ms;
    (void)cancel;
    (void)cancel_context;
    return mn_ov_unavailable(err);
}

int mn_ov_run(const char *path, const char *device, const char *cache,
              const int64_t *dims, size_t rank, const float *input, size_t count,
              float *output, size_t capacity, size_t *written, int64_t *shape,
              size_t *out_rank, char *err) {
    return mn_ov_run_cancelable(path, device, cache, dims, rank, input, count,
                                output, capacity, written, shape, out_rank, err,
                                0, NULL, NULL);
}

#else

typedef int (*mn_ov_cancel_fn)(void *context);

#define MN_OV_MAX_ELEMENTS ((size_t)1000000)

typedef struct {
    ov_core_t *core;
    ov_model_t *model;
    ov_compiled_model_t *compiled;
    ov_shape_t expected;
    int64_t *dims;
    size_t rank;
    size_t input_count;
    size_t output_count;
} mn_ov_session_t;

#define CHECK(expr) do { \
    ov_status_e status__ = (expr); \
    if (status__ != OK) { \
        snprintf(err, 256, "%s: %s", #expr, ov_get_error_info(status__)); \
        goto done; \
    } \
} while (0)

#define REQUIRE(condition, message) do { \
    if (!(condition)) { \
        snprintf(err, 256, "%s", message); \
        goto done; \
    } \
} while (0)

static void mn_ov_session_release(mn_ov_session_t *session) {
    if (session == NULL) {
        return;
    }
    if (session->expected.dims != NULL) {
        ov_shape_free(&session->expected);
    }
    if (session->compiled != NULL) {
        ov_compiled_model_free(session->compiled);
    }
    if (session->model != NULL) {
        ov_model_free(session->model);
    }
    if (session->core != NULL) {
        ov_core_free(session->core);
    }
    free(session->dims);
    free(session);
}

static int mn_ov_checked_product(const int64_t *dims, size_t rank,
                                 size_t *product, char *err) {
    size_t result = 1;
    if (product == NULL || err == NULL || rank > 8 || (rank != 0 && dims == NULL)) {
        if (err != NULL) {
            snprintf(err, 256, "%s", "invalid tensor rank or dimensions");
        }
        return 0;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (dims[i] <= 0 || (uint64_t)dims[i] > SIZE_MAX / result) {
            snprintf(err, 256, "%s", "tensor size outside limits");
            return 0;
        }
        result *= (size_t)dims[i];
        if (result > MN_OV_MAX_ELEMENTS) {
            snprintf(err, 256, "%s", "tensor size outside limits");
            return 0;
        }
    }
    *product = result;
    return 1;
}

static int mn_ov_cancel_and_drain(ov_infer_request_t *request, char *err,
                                  const char *message) {
    ov_status_e status = ov_infer_request_cancel(request);
    if (status != OK && status != INFER_CANCELLED) {
        snprintf(err, 256, "ov_infer_request_cancel: %s", ov_get_error_info(status));
        return 0;
    }
    status = ov_infer_request_wait(request);
    if (status != OK && status != INFER_CANCELLED) {
        snprintf(err, 256, "ov_infer_request_wait: %s", ov_get_error_info(status));
        return 0;
    }
    snprintf(err, 256, "%s", message);
    return 0;
}

static int mn_ov_elapsed_ms(const struct timespec *started, uint64_t *elapsed) {
    struct timespec now;
    if (started == NULL || elapsed == NULL || clock_gettime(CLOCK_MONOTONIC, &now) != 0 ||
        now.tv_sec < started->tv_sec ||
        (now.tv_sec == started->tv_sec && now.tv_nsec < started->tv_nsec)) {
        return 0;
    }
    time_t seconds = now.tv_sec - started->tv_sec;
    long nanos = now.tv_nsec - started->tv_nsec;
    if (nanos < 0) {
        if (seconds == 0) {
            return 0;
        }
        --seconds;
        nanos += 1000000000L;
    }
    if ((uintmax_t)seconds > UINT64_MAX / 1000ULL ||
        (uintmax_t)seconds * 1000ULL > UINT64_MAX - (uintmax_t)nanos / 1000000ULL) {
        *elapsed = UINT64_MAX;
    } else {
        *elapsed = (uint64_t)seconds * 1000ULL + (uint64_t)nanos / 1000000ULL;
    }
    return 1;
}

static int mn_ov_wait(ov_infer_request_t *request, uint64_t timeout_ms,
                      const struct timespec *started, mn_ov_cancel_fn cancel,
                      void *cancel_context, char *err) {
    if (timeout_ms != 0 && started == NULL) {
        return mn_ov_cancel_and_drain(request, err, "missing monotonic deadline");
    }
    for (;;) {
        if (cancel != NULL && cancel(cancel_context) != 0) {
            return mn_ov_cancel_and_drain(request, err, "inference cancelled");
        }

        int64_t wait_ms = 25;
        if (timeout_ms != 0) {
            uint64_t elapsed = 0;
            if (!mn_ov_elapsed_ms(started, &elapsed)) {
                return mn_ov_cancel_and_drain(request, err, "monotonic clock unavailable");
            }
            if (elapsed >= timeout_ms) {
                return mn_ov_cancel_and_drain(request, err, "inference timed out");
            }
            uint64_t remaining = timeout_ms - elapsed;
            if (remaining < (uint64_t)wait_ms) {
                wait_ms = (int64_t)remaining;
            }
            if (wait_ms < 1) {
                wait_ms = 1;
            }
        }

        ov_status_e status = ov_infer_request_wait_for(request, wait_ms);
        if (status == OK) {
            return 1;
        }
        if (status == RESULT_NOT_READY) {
            continue;
        }
        if (status == INFER_CANCELLED) {
            snprintf(err, 256, "%s", "inference cancelled");
            return 0;
        }
        snprintf(err, 256, "ov_infer_request_wait_for: %s", ov_get_error_info(status));
        return 0;
    }
}

int mn_ov_devices(char *dest, size_t cap, char *err) {
    ov_core_t *core = NULL;
    ov_available_devices_t list = {0};
    size_t used = 0;
    int ok = 0;
    if (err == NULL) {
        return 0;
    }
    REQUIRE(dest != NULL && cap > 0, "invalid device output buffer");
    CHECK(ov_core_create(&core));
    CHECK(ov_core_get_available_devices(core, &list));
    for (size_t i = 0; i < list.size; ++i) {
        int written = snprintf(dest + used, cap - used, "%s\n", list.devices[i]);
        REQUIRE(written >= 0 && (size_t)written < cap - used,
                "device list too large");
        used += (size_t)written;
    }
    ok = 1;
done:
    ov_available_devices_free(&list);
    if (core != NULL) {
        ov_core_free(core);
    }
    return ok;
}

int mn_ov_session_open(const char *path, const char *device, const char *cache,
                       const int64_t *dims, size_t rank, void **session_out,
                       char *err) {
    mn_ov_session_t *session = NULL;
    ov_output_const_port_t *input = NULL;
    ov_output_const_port_t *output = NULL;
    ov_partial_shape_t declared = {0};
    ov_partial_shape_t concrete = {0};
    ov_element_type_e type;
    int ok = 0;

    if (err == NULL) {
        return 0;
    }
    REQUIRE(path != NULL && device != NULL && dims != NULL && session_out != NULL,
            "invalid session arguments");
    *session_out = NULL;
    REQUIRE(rank > 0 && rank <= 8, "input rank must be 1..8");
    REQUIRE(*path != '\0' && *device != '\0', "empty model or device");
    session = calloc(1, sizeof(*session));
    REQUIRE(session != NULL, "session allocation failed");
    REQUIRE(mn_ov_checked_product(dims, rank, &session->input_count, err),
            "input size outside limits");
    session->rank = rank;
    REQUIRE(rank <= SIZE_MAX / sizeof(*session->dims),
            "session shape allocation overflow");
    session->dims = malloc(rank * sizeof(*session->dims));
    REQUIRE(session->dims != NULL, "session shape allocation failed");
    memcpy(session->dims, dims, rank * sizeof(*dims));

    CHECK(ov_core_create(&session->core));
    CHECK(ov_core_read_model(session->core, path, NULL, &session->model));
    CHECK(ov_model_const_input(session->model, &input));
    CHECK(ov_port_get_element_type(input, &type));
    REQUIRE(type == F32, "input must be f32");
    CHECK(ov_port_get_partial_shape(input, &declared));
    REQUIRE(declared.rank.min == (int64_t)rank &&
                declared.rank.max == (int64_t)rank && declared.dims,
            "rank mismatch or dynamic rank");
    for (size_t i = 0; i < rank; ++i) {
        ov_dimension_t dimension = declared.dims[i];
        REQUIRE(dims[i] > 0 && dims[i] >= dimension.min &&
                    (dimension.max < 0 || dims[i] <= dimension.max),
                "input dimension outside model bounds");
    }
    CHECK(ov_partial_shape_create_static(rank, dims, &concrete));
    CHECK(ov_model_reshape_single_input(session->model, concrete));
    CHECK(ov_model_const_output(session->model, &output));
    CHECK(ov_port_get_element_type(output, &type));
    REQUIRE(type == F32, "output must be f32");
    CHECK(ov_const_port_get_shape(output, &session->expected));
    REQUIRE(session->expected.rank >= 0 && session->expected.rank <= 8,
            "output rank limit");
    REQUIRE(session->expected.rank == 0 || session->expected.dims != NULL,
            "missing output dimensions");
    REQUIRE(mn_ov_checked_product(session->expected.dims,
                                  (size_t)session->expected.rank,
                                  &session->output_count, err),
            "output size outside limits");

    if (cache != NULL && *cache != '\0') {
        CHECK(ov_core_compile_model(session->core, session->model, device, 2,
                                    &session->compiled, "CACHE_DIR", cache));
    } else {
        CHECK(ov_core_compile_model(session->core, session->model, device, 0,
                                    &session->compiled));
    }
    *session_out = session;
    session = NULL;
    ok = 1;
done:
    if (output != NULL) {
        ov_output_const_port_free(output);
    }
    if (input != NULL) {
        ov_output_const_port_free(input);
    }
    if (declared.dims != NULL) {
        ov_partial_shape_free(&declared);
    }
    if (concrete.dims != NULL) {
        ov_partial_shape_free(&concrete);
    }
    mn_ov_session_release(session);
    return ok;
}

int mn_ov_session_infer(void *opaque, const int64_t *dims, size_t rank,
                        const float *input, size_t count, float *output,
                        size_t capacity, size_t *written, int64_t *shape,
                        size_t *out_rank, char *err, uint64_t timeout_ms,
                        mn_ov_cancel_fn cancel, void *cancel_context) {
    mn_ov_session_t *session = (mn_ov_session_t *)opaque;
    ov_infer_request_t *request = NULL;
    ov_tensor_t *input_tensor = NULL;
    ov_tensor_t *output_tensor = NULL;
    ov_shape_t actual = {0};
    ov_element_type_e type;
    size_t bytes = 0;
    size_t expected_bytes;
    void *buffer = NULL;
    struct timespec started;
    int ok = 0;

    if (err == NULL) {
        return 0;
    }
    REQUIRE(session != NULL && dims != NULL && input != NULL && output != NULL &&
                written != NULL && shape != NULL && out_rank != NULL,
            "invalid inference arguments");
    REQUIRE(rank == session->rank, "input rank changed for persistent session");
    for (size_t i = 0; i < rank; ++i) {
        REQUIRE(dims[i] == session->dims[i],
                "input shape changed for persistent session");
    }
    REQUIRE(count == session->input_count, "input element count mismatch");
    REQUIRE(session->output_count <= capacity, "output size exceeds budget");
    REQUIRE(count <= SIZE_MAX / sizeof(float), "input byte size overflow");
    REQUIRE(session->output_count <= SIZE_MAX / sizeof(float),
            "output byte size overflow");
    expected_bytes = session->output_count * sizeof(float);
    if (timeout_ms != 0 && clock_gettime(CLOCK_MONOTONIC, &started) != 0) {
        snprintf(err, 256, "%s", "monotonic clock unavailable");
        return 0;
    }
    if (cancel != NULL && cancel(cancel_context) != 0) {
        snprintf(err, 256, "%s", "inference cancelled");
        return 0;
    }

    CHECK(ov_compiled_model_create_infer_request(session->compiled, &request));
    CHECK(ov_infer_request_get_input_tensor(request, &input_tensor));
    CHECK(ov_tensor_get_byte_size(input_tensor, &bytes));
    REQUIRE(bytes == count * sizeof(float), "input byte count mismatch");
    CHECK(ov_tensor_data(input_tensor, &buffer));
    REQUIRE(buffer != NULL, "missing input storage");
    memcpy(buffer, input, bytes);
    if (timeout_ms != 0) {
        uint64_t elapsed = 0;
        if (!mn_ov_elapsed_ms(&started, &elapsed)) {
            snprintf(err, 256, "%s", "monotonic clock unavailable");
            goto done;
        }
        if (elapsed >= timeout_ms) {
            snprintf(err, 256, "%s", "inference timed out");
            goto done;
        }
    }
    CHECK(ov_infer_request_start_async(request));
    if (!mn_ov_wait(request, timeout_ms, timeout_ms != 0 ? &started : NULL,
                    cancel, cancel_context, err)) {
        goto done;
    }
    CHECK(ov_infer_request_get_output_tensor(request, &output_tensor));
    CHECK(ov_tensor_get_shape(output_tensor, &actual));
    REQUIRE(actual.rank >= 0 && actual.rank <= 8, "output rank limit");
    REQUIRE(actual.rank == 0 || actual.dims != NULL, "missing output dimensions");
    REQUIRE(actual.rank == session->expected.rank, "output rank changed");
    for (int64_t i = 0; i < actual.rank; ++i) {
        REQUIRE(actual.dims[i] == session->expected.dims[i],
                "output shape changed");
    }
    CHECK(ov_tensor_get_element_type(output_tensor, &type));
    REQUIRE(type == F32, "output must be f32");
    CHECK(ov_tensor_get_byte_size(output_tensor, &bytes));
    REQUIRE(bytes == expected_bytes, "output byte count mismatch");
    CHECK(ov_tensor_data(output_tensor, &buffer));
    REQUIRE(buffer != NULL, "missing output storage");
    memcpy(output, buffer, bytes);
    for (int64_t i = 0; i < actual.rank; ++i) {
        shape[i] = actual.dims[i];
    }
    *out_rank = (size_t)actual.rank;
    *written = session->output_count;
    ok = 1;
done:
    if (output_tensor != NULL) {
        ov_tensor_free(output_tensor);
    }
    if (input_tensor != NULL) {
        ov_tensor_free(input_tensor);
    }
    if (request != NULL) {
        ov_infer_request_free(request);
    }
    if (actual.dims != NULL) {
        ov_shape_free(&actual);
    }
    return ok;
}

void mn_ov_session_free(void *opaque) {
    mn_ov_session_release((mn_ov_session_t *)opaque);
}

int mn_ov_run_cancelable(const char *path, const char *device, const char *cache,
                         const int64_t *dims, size_t rank, const float *input,
                         size_t count, float *output, size_t capacity,
                         size_t *written, int64_t *shape, size_t *out_rank,
                         char *err, uint64_t timeout_ms,
                         mn_ov_cancel_fn cancel, void *cancel_context) {
    void *session = NULL;
    if (!mn_ov_session_open(path, device, cache, dims, rank, &session, err)) {
        return 0;
    }
    int ok = mn_ov_session_infer(session, dims, rank, input, count, output,
                                 capacity, written, shape, out_rank, err,
                                 timeout_ms, cancel, cancel_context);
    mn_ov_session_free(session);
    return ok;
}

int mn_ov_run(const char *path, const char *device, const char *cache,
              const int64_t *dims, size_t rank, const float *input, size_t count,
              float *output, size_t capacity, size_t *written, int64_t *shape,
              size_t *out_rank, char *err) {
    return mn_ov_run_cancelable(path, device, cache, dims, rank, input, count,
                                output, capacity, written, shape, out_rank, err,
                                0, NULL, NULL);
}

#endif
