#include "EDiarizationPrecision.h"
// Public MLX config API from mlx/config.h, pinned by mlx-swift 0.33.1.
// Forward declaration avoids a second MLX build or private header-search paths.
namespace mlx { namespace core { namespace config {
void update(const char* name, int value);
}}}
void ediar_full_precision(void) {
    mlx::core::config::update("MLX_ENABLE_TF32", 0);
}
