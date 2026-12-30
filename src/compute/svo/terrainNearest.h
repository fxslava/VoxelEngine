#pragma once
#include "compute/svo/terrainAuthoring.h"

namespace compute::svo {
// Exact two-sided nearest point in the LOD0 mesh within a short range.
inline constexpr unsigned nearestTerrainPitches=32;
TerrainRay nearestTerrain(const VoxelEditGrid&, const TerrainSampler&, TerrainPoint origin,
                          float radius, TerrainHit&);
}
