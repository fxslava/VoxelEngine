#pragma once
#include <cstdint>

namespace compute::svo {

static constexpr uint32_t VC_MAX_WAVE_LAYERS = 150;
static constexpr uint32_t VC_CHUNK_SIZE      = 32;
static constexpr uint32_t VC_CHUNK_VOL       = 32 * 32 * 32; // 32768
static constexpr uint32_t VC_MAX_CHUNKS      = 256;           // gridX * gridZ <= 256
static constexpr uint32_t VC_MATRIX_SIZE     = VC_MAX_CHUNKS * VC_MAX_WAVE_LAYERS; // 38400

// Зеркало структуры из voxelCompressor.cu — layout должен совпадать побайтово.
struct VcInstanceData {
    float x, y, z, layer;
};

} // namespace compute::svo
