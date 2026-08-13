#pragma once
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <iostream>
#include <string>

// The wire format lives with the engine. These references used to carry their own
// copy of the two structs, which agreed by luck rather than by construction -- and
// named the same field two different things. Pull in the real declarations so a
// change to the format breaks the references at compile time instead of silently
// producing streams the GPU decoder misreads.
#include "compute/cuda/voxelCodec.h"

namespace compute::cpu {

using compute::VoxelBitstreamHeader;
using compute::VoxelChunkTOCEntry;

} // namespace compute::cpu
