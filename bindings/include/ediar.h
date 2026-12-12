#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int32_t ediar_abi_version(void);
int32_t ediar_set_metallib(const char *path);
void *ediar_open(const char *model_directory, char **error_out);
/* JSON command plus 16 kHz mono float32 PCM. Every returned string is owned.
 * A handle serializes requests. Never close a handle while a request is active.
 * Errors are JSON objects with an "error" member; no exception crosses this ABI.
 */
char *ediar_request(void *engine, const char *json, const float *pcm, int64_t count);
void ediar_string_free(char *string);
void ediar_close(void *engine);
#ifdef __cplusplus
}
#endif
