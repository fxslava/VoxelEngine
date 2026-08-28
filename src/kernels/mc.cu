#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <device_functions.h>
#include <stdint.h>

#include "svo_sampler.cuh"

struct McVertex {
    float px, py, pz;
    float cr, cg, cb, ca;
    float u, v;
    float nx, ny, nz;
    float tx, ty, tz;
};

struct alignas(8) ShellInstance {
    uint16_t x, y, z;
    uint16_t packedNormal;
};

struct alignas(8) McChunkRequest {
    uint16_t cx, cy, cz;
    uint16_t lod;
};
static_assert(sizeof(McChunkRequest) == 8,
    "McChunkRequest layout mismatch - must match compute/svo/mcContracts.h");

// Mirrors SvoManager::SVO_MAX_LODS. The batched estimate indexes the sampling table by a
// lod carried in a request, so the kernel needs the bound as a constant of its own.
static constexpr uint32_t kMcMaxLodSamplings = 11;

struct alignas(8) McLodSampling {
    const uint32_t* pageTable;
    const uint8_t*  pool;
    const SvoParentCascade* parents;
    uint32_t gridX, gridY, gridZ;
    uint32_t dim;
    uint32_t parentCount;
};
static_assert(sizeof(McLodSampling) == 48,
    "McLodSampling layout mismatch - must match compute/svo/mcContracts.h");

struct alignas(8) McBatchChunk {
    unsigned long long writeVertices;
    uint32_t writeCapacity;
    uint32_t cellBase;
    uint32_t cellCapacity;
    uint16_t cx, cy, cz, lod;
};
static_assert(sizeof(McBatchChunk) == 32,
    "McBatchChunk layout mismatch - must match compute/svo/mcContracts.h");

__constant__ int edgeTable[256] = {
    0x000,0x109,0x203,0x30a,0x406,0x50f,0x605,0x70c,
    0x80c,0x905,0xa0f,0xb06,0xc0a,0xd03,0xe09,0xf00,
    0x190,0x099,0x393,0x29a,0x596,0x49f,0x795,0x69c,
    0x99c,0x895,0xb9f,0xa96,0xd9a,0xc93,0xf99,0xe90,
    0x230,0x339,0x033,0x13a,0x636,0x73f,0x435,0x53c,
    0xa3c,0xb35,0x83f,0x936,0xe3a,0xf33,0xc39,0xd30,
    0x3a0,0x2a9,0x1a3,0x0aa,0x7a6,0x6af,0x5a5,0x4ac,
    0xbac,0xaa5,0x9af,0x8a6,0xfaa,0xea3,0xda9,0xca0,
    0x460,0x569,0x663,0x76a,0x066,0x16f,0x265,0x36c,
    0xc6c,0xd65,0xe6f,0xf66,0x86a,0x963,0xa69,0xb60,
    0x5f0,0x4f9,0x7f3,0x6fa,0x1f6,0x0ff,0x3f5,0x2fc,
    0xdfc,0xcf5,0xfff,0xef6,0x9fa,0x8f3,0xbf9,0xaf0,
    0x650,0x759,0x453,0x55a,0x256,0x35f,0x055,0x15c,
    0xe5c,0xf55,0xc5f,0xd56,0xa5a,0xb53,0x859,0x950,
    0x7c0,0x6c9,0x5c3,0x4ca,0x3c6,0x2cf,0x1c5,0x0cc,
    0xfcc,0xec5,0xdcf,0xcc6,0xbca,0xac3,0x9c9,0x8c0,
    0x8c0,0x9c9,0xac3,0xbca,0xcc6,0xdcf,0xec5,0xfcc,
    0x0cc,0x1c5,0x2cf,0x3c6,0x4ca,0x5c3,0x6c9,0x7c0,
    0x950,0x859,0xb53,0xa5a,0xd56,0xc5f,0xf55,0xe5c,
    0x15c,0x055,0x35f,0x256,0x55a,0x453,0x759,0x650,
    0xaf0,0xbf9,0x8f3,0x9fa,0xef6,0xfff,0xcf5,0xdfc,
    0x2fc,0x3f5,0x0ff,0x1f6,0x6fa,0x7f3,0x4f9,0x5f0,
    0xb60,0xa69,0x963,0x86a,0xf66,0xe6f,0xd65,0xc6c,
    0x36c,0x265,0x16f,0x066,0x76a,0x663,0x569,0x460,
    0xca0,0xda9,0xea3,0xfaa,0x8a6,0x9af,0xaa5,0xbac,
    0x4ac,0x5a5,0x6af,0x7a6,0x0aa,0x1a3,0x2a9,0x3a0,
    0xd30,0xc39,0xf33,0xe3a,0x936,0x83f,0xb35,0xa3c,
    0x53c,0x435,0x73f,0x636,0x13a,0x033,0x339,0x230,
    0xe90,0xf99,0xc93,0xd9a,0xa96,0xb9f,0x895,0x99c,
    0x69c,0x795,0x49f,0x596,0x29a,0x393,0x099,0x190,
    0xf00,0xe09,0xd03,0xc0a,0xb06,0xa0f,0x905,0x80c,
    0x70c,0x605,0x50f,0x406,0x30a,0x203,0x109,0x000
};

__constant__ int triTable[256][16] = {
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 8, 3, 9, 8, 1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8, 3, 1, 2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 2,10, 0, 2, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 8, 3, 2,10, 8,10, 9, 8,-1,-1,-1,-1,-1,-1,-1},
    { 3,11, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0,11, 2, 8,11, 0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 9, 0, 2, 3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1,11, 2, 1, 9,11, 9, 8,11,-1,-1,-1,-1,-1,-1,-1},
    { 3,10, 1,11,10, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0,10, 1, 0, 8,10, 8,11,10,-1,-1,-1,-1,-1,-1,-1},
    { 3, 9, 0, 3,11, 9,11,10, 9,-1,-1,-1,-1,-1,-1,-1},
    { 9, 8,10,10, 8,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 7, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 3, 0, 7, 3, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1, 9, 8, 4, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 1, 9, 4, 7, 1, 7, 3, 1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2,10, 8, 4, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 4, 7, 3, 0, 4, 1, 2,10,-1,-1,-1,-1,-1,-1,-1},
    { 9, 2,10, 9, 0, 2, 8, 4, 7,-1,-1,-1,-1,-1,-1,-1},
    { 2,10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4,-1,-1,-1,-1},
    { 8, 4, 7, 3,11, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11, 4, 7,11, 2, 4, 2, 0, 4,-1,-1,-1,-1,-1,-1,-1},
    { 9, 0, 1, 8, 4, 7, 2, 3,11,-1,-1,-1,-1,-1,-1,-1},
    { 4, 7,11, 9, 4,11, 9,11, 2, 9, 2, 1,-1,-1,-1,-1},
    { 3,10, 1, 3,11,10, 7, 8, 4,-1,-1,-1,-1,-1,-1,-1},
    { 1,11,10, 1, 4,11, 1, 0, 4, 7,11, 4,-1,-1,-1,-1},
    { 4, 7, 8, 9, 0,11, 9,11,10,11, 0, 3,-1,-1,-1,-1},
    { 4, 7,11, 4,11, 9, 9,11,10,-1,-1,-1,-1,-1,-1,-1},
    { 9, 5, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 5, 4, 0, 8, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 5, 4, 1, 5, 0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 8, 5, 4, 8, 3, 5, 3, 1, 5,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2,10, 9, 5, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 0, 8, 1, 2,10, 4, 9, 5,-1,-1,-1,-1,-1,-1,-1},
    { 5, 2,10, 5, 4, 2, 4, 0, 2,-1,-1,-1,-1,-1,-1,-1},
    { 2,10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8,-1,-1,-1,-1},
    { 9, 5, 4, 2, 3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0,11, 2, 0, 8,11, 4, 9, 5,-1,-1,-1,-1,-1,-1,-1},
    { 0, 5, 4, 0, 1, 5, 2, 3,11,-1,-1,-1,-1,-1,-1,-1},
    { 2, 1, 5, 2, 5, 8, 2, 8,11, 4, 8, 5,-1,-1,-1,-1},
    {10, 3,11,10, 1, 3, 9, 5, 4,-1,-1,-1,-1,-1,-1,-1},
    { 4, 9, 5, 0, 8, 1, 8,10, 1, 8,11,10,-1,-1,-1,-1},
    { 5, 4, 0, 5, 0,11, 5,11,10,11, 0, 3,-1,-1,-1,-1},
    { 5, 4, 8, 5, 8,10,10, 8,11,-1,-1,-1,-1,-1,-1,-1},
    { 9, 7, 8, 5, 7, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 3, 0, 9, 5, 3, 5, 7, 3,-1,-1,-1,-1,-1,-1,-1},
    { 0, 7, 8, 0, 1, 7, 1, 5, 7,-1,-1,-1,-1,-1,-1,-1},
    { 1, 5, 3, 3, 5, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 7, 8, 9, 5, 7,10, 1, 2,-1,-1,-1,-1,-1,-1,-1},
    {10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3,-1,-1,-1,-1},
    { 8, 0, 2, 8, 2, 5, 8, 5, 7,10, 5, 2,-1,-1,-1,-1},
    { 2,10, 5, 2, 5, 3, 3, 5, 7,-1,-1,-1,-1,-1,-1,-1},
    { 7, 9, 5, 7, 8, 9, 3,11, 2,-1,-1,-1,-1,-1,-1,-1},
    { 9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7,11,-1,-1,-1,-1},
    { 2, 3,11, 0, 1, 8, 1, 7, 8, 1, 5, 7,-1,-1,-1,-1},
    {11, 2, 1,11, 1, 7, 7, 1, 5,-1,-1,-1,-1,-1,-1,-1},
    { 9, 5, 8, 8, 5, 7,10, 1, 3,10, 3,11,-1,-1,-1,-1},
    { 5, 7, 0, 5, 0, 9, 7,11, 0, 1, 0,10,11,10, 0,-1},
    {11,10, 0,11, 0, 3,10, 5, 0, 8, 0, 7, 5, 7, 0,-1},
    {11,10, 5, 7,11, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {10, 6, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8, 3, 5,10, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 0, 1, 5,10, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 8, 3, 1, 9, 8, 5,10, 6,-1,-1,-1,-1,-1,-1,-1},
    { 1, 6, 5, 2, 6, 1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 6, 5, 1, 2, 6, 3, 0, 8,-1,-1,-1,-1,-1,-1,-1},
    { 9, 6, 5, 9, 0, 6, 0, 2, 6,-1,-1,-1,-1,-1,-1,-1},
    { 5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8,-1,-1,-1,-1},
    { 2, 3,11,10, 6, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11, 0, 8,11, 2, 0,10, 6, 5,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1, 9, 2, 3,11, 5,10, 6,-1,-1,-1,-1,-1,-1,-1},
    { 5,10, 6, 1, 9, 2, 9,11, 2, 9, 8,11,-1,-1,-1,-1},
    { 6, 3,11, 6, 5, 3, 5, 1, 3,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8,11, 0,11, 5, 0, 5, 1, 5,11, 6,-1,-1,-1,-1},
    { 3,11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9,-1,-1,-1,-1},
    { 6, 5, 9, 6, 9,11,11, 9, 8,-1,-1,-1,-1,-1,-1,-1},
    { 5,10, 6, 4, 7, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 3, 0, 4, 7, 3, 6, 5,10,-1,-1,-1,-1,-1,-1,-1},
    { 1, 9, 0, 5,10, 6, 8, 4, 7,-1,-1,-1,-1,-1,-1,-1},
    {10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4,-1,-1,-1,-1},
    { 6, 1, 2, 6, 5, 1, 4, 7, 8,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7,-1,-1,-1,-1},
    { 8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6,-1,-1,-1,-1},
    { 7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9,-1},
    { 3,11, 2, 7, 8, 4,10, 6, 5,-1,-1,-1,-1,-1,-1,-1},
    { 5,10, 6, 4, 7, 2, 4, 2, 0, 2, 7,11,-1,-1,-1,-1},
    { 0, 1, 9, 4, 7, 8, 2, 3,11, 5,10, 6,-1,-1,-1,-1},
    { 9, 2, 1, 9,11, 2, 9, 4,11, 7,11, 4, 5,10, 6,-1},
    { 8, 4, 7, 3,11, 5, 3, 5, 1, 5,11, 6,-1,-1,-1,-1},
    { 5, 1,11, 5,11, 6, 1, 0,11, 7,11, 4, 0, 4,11,-1},
    { 0, 5, 9, 0, 6, 5, 0, 3, 6,11, 6, 3, 8, 4, 7,-1},
    { 6, 5, 9, 6, 9,11, 4, 7, 9, 7,11, 9,-1,-1,-1,-1},
    {10, 4, 9, 6, 4,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4,10, 6, 4, 9,10, 0, 8, 3,-1,-1,-1,-1,-1,-1,-1},
    {10, 0, 1,10, 6, 0, 6, 4, 0,-1,-1,-1,-1,-1,-1,-1},
    { 8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1,10,-1,-1,-1,-1},
    { 1, 4, 9, 1, 2, 4, 2, 6, 4,-1,-1,-1,-1,-1,-1,-1},
    { 3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4,-1,-1,-1,-1},
    { 0, 2, 4, 4, 2, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 8, 3, 2, 8, 2, 4, 4, 2, 6,-1,-1,-1,-1,-1,-1,-1},
    {10, 4, 9,10, 6, 4,11, 2, 3,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8, 2, 2, 8,11, 4, 9,10, 4,10, 6,-1,-1,-1,-1},
    { 3,11, 2, 0, 1, 6, 0, 6, 4, 6, 1,10,-1,-1,-1,-1},
    { 6, 4, 1, 6, 1,10, 4, 8, 1, 2, 1,11, 8,11, 1,-1},
    { 9, 6, 4, 9, 3, 6, 9, 1, 3,11, 6, 3,-1,-1,-1,-1},
    { 8,11, 1, 8, 1, 0,11, 6, 1, 9, 1, 4, 6, 4, 1,-1},
    { 3,11, 6, 3, 6, 0, 0, 6, 4,-1,-1,-1,-1,-1,-1,-1},
    { 6, 4, 8,11, 6, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 7,10, 6, 7, 8,10, 8, 9,10,-1,-1,-1,-1,-1,-1,-1},
    { 0, 7, 3, 0,10, 7, 0, 9,10, 6, 7,10,-1,-1,-1,-1},
    {10, 6, 7, 1,10, 7, 1, 7, 8, 1, 8, 0,-1,-1,-1,-1},
    {10, 6, 7,10, 7, 1, 1, 7, 3,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7,-1,-1,-1,-1},
    { 2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9,-1},
    { 7, 8, 0, 7, 0, 6, 6, 0, 2,-1,-1,-1,-1,-1,-1,-1},
    { 7, 3, 2, 6, 7, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 3,11,10, 6, 8,10, 8, 9, 8, 6, 7,-1,-1,-1,-1},
    { 2, 0, 7, 2, 7,11, 0, 9, 7, 6, 7,10, 9,10, 7,-1},
    { 1, 8, 0, 1, 7, 8, 1,10, 7, 6, 7,10, 2, 3,11,-1},
    {11, 2, 1,11, 1, 7,10, 6, 1, 6, 7, 1,-1,-1,-1,-1},
    { 8, 9, 6, 8, 6, 7, 9, 1, 6,11, 6, 3, 1, 3, 6,-1},
    { 0, 9, 1,11, 6, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 7, 8, 0, 7, 0, 6, 3,11, 0,11, 6, 0,-1,-1,-1,-1},
    { 7,11, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 7, 6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 0, 8,11, 7, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1, 9,11, 7, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 8, 1, 9, 8, 3, 1,11, 7, 6,-1,-1,-1,-1,-1,-1,-1},
    {10, 1, 2, 6,11, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2,10, 3, 0, 8, 6,11, 7,-1,-1,-1,-1,-1,-1,-1},
    { 2, 9, 0, 2,10, 9, 6,11, 7,-1,-1,-1,-1,-1,-1,-1},
    { 6,11, 7, 2,10, 3,10, 8, 3,10, 9, 8,-1,-1,-1,-1},
    { 7, 2, 3, 6, 2, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 7, 0, 8, 7, 6, 0, 6, 2, 0,-1,-1,-1,-1,-1,-1,-1},
    { 2, 7, 6, 2, 3, 7, 0, 1, 9,-1,-1,-1,-1,-1,-1,-1},
    { 1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6,-1,-1,-1,-1},
    {10, 7, 6,10, 1, 7, 1, 3, 7,-1,-1,-1,-1,-1,-1,-1},
    {10, 7, 6, 1, 7,10, 1, 8, 7, 1, 0, 8,-1,-1,-1,-1},
    { 0, 3, 7, 0, 7,10, 0,10, 9, 6,10, 7,-1,-1,-1,-1},
    { 7, 6,10, 7,10, 8, 8,10, 9,-1,-1,-1,-1,-1,-1,-1},
    { 6, 8, 4,11, 8, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 6,11, 3, 0, 6, 0, 4, 6,-1,-1,-1,-1,-1,-1,-1},
    { 8, 6,11, 8, 4, 6, 9, 0, 1,-1,-1,-1,-1,-1,-1,-1},
    { 9, 4, 6, 9, 6, 3, 9, 3, 1,11, 3, 6,-1,-1,-1,-1},
    { 6, 8, 4, 6,11, 8, 2,10, 1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2,10, 3, 0,11, 0, 6,11, 0, 4, 6,-1,-1,-1,-1},
    { 4,11, 8, 4, 6,11, 0, 2, 9, 2,10, 9,-1,-1,-1,-1},
    {10, 9, 3,10, 3, 2, 9, 4, 3,11, 3, 6, 4, 6, 3,-1},
    { 8, 2, 3, 8, 4, 2, 4, 6, 2,-1,-1,-1,-1,-1,-1,-1},
    { 0, 4, 2, 4, 6, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8,-1,-1,-1,-1},
    { 1, 9, 4, 1, 4, 2, 2, 4, 6,-1,-1,-1,-1,-1,-1,-1},
    { 8, 1, 3, 8, 6, 1, 8, 4, 6, 6,10, 1,-1,-1,-1,-1},
    {10, 1, 0,10, 0, 6, 6, 0, 4,-1,-1,-1,-1,-1,-1,-1},
    { 4, 6, 3, 4, 3, 8, 6,10, 3, 0, 3, 9,10, 9, 3,-1},
    {10, 9, 4, 6,10, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 9, 5, 7, 6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8, 3, 4, 9, 5,11, 7, 6,-1,-1,-1,-1,-1,-1,-1},
    { 5, 0, 1, 5, 4, 0, 7, 6,11,-1,-1,-1,-1,-1,-1,-1},
    {11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5,-1,-1,-1,-1},
    { 9, 5, 4,10, 1, 2, 7, 6,11,-1,-1,-1,-1,-1,-1,-1},
    { 6,11, 7, 1, 2,10, 0, 8, 3, 4, 9, 5,-1,-1,-1,-1},
    { 7, 6,11, 5, 4,10, 4, 2,10, 4, 0, 2,-1,-1,-1,-1},
    { 3, 4, 8, 3, 5, 4, 3, 2, 5,10, 5, 2,11, 7, 6,-1},
    { 7, 2, 3, 7, 6, 2, 5, 4, 9,-1,-1,-1,-1,-1,-1,-1},
    { 9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7,-1,-1,-1,-1},
    { 3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0,-1,-1,-1,-1},
    { 6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8,-1},
    { 9, 5, 4,10, 1, 6, 1, 7, 6, 1, 3, 7,-1,-1,-1,-1},
    { 1, 6,10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4,-1},
    { 4, 0,10, 4,10, 5, 0, 3,10, 6,10, 7, 3, 7,10,-1},
    { 7, 6,10, 7,10, 8, 5, 4,10, 4, 8,10,-1,-1,-1,-1},
    { 6, 9, 5, 6,11, 9,11, 8, 9,-1,-1,-1,-1,-1,-1,-1},
    { 3, 6,11, 0, 6, 3, 0, 5, 6, 0, 9, 5,-1,-1,-1,-1},
    { 0,11, 8, 0, 5,11, 0, 1, 5, 5, 6,11,-1,-1,-1,-1},
    { 6,11, 3, 6, 3, 5, 5, 3, 1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2,10, 9, 5,11, 9,11, 8,11, 5, 6,-1,-1,-1,-1},
    { 0,11, 3, 0, 6,11, 0, 9, 6, 5, 6, 9, 1, 2,10,-1},
    {11, 8, 5,11, 5, 6, 8, 0, 5,10, 5, 2, 0, 2, 5,-1},
    { 6,11, 3, 6, 3, 5, 2,10, 3,10, 5, 3,-1,-1,-1,-1},
    { 5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2,-1,-1,-1,-1},
    { 9, 5, 6, 9, 6, 0, 0, 6, 2,-1,-1,-1,-1,-1,-1,-1},
    { 1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8,-1},
    { 1, 5, 6, 2, 1, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 6, 1, 6,10, 3, 8, 6, 5, 6, 9, 8, 9, 6,-1},
    {10, 1, 0,10, 0, 6, 9, 5, 0, 5, 6, 0,-1,-1,-1,-1},
    { 0, 3, 8, 5, 6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {10, 5, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11, 5,10, 7, 5,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11, 5,10,11, 7, 5, 8, 3, 0,-1,-1,-1,-1,-1,-1,-1},
    { 5,11, 7, 5,10,11, 1, 9, 0,-1,-1,-1,-1,-1,-1,-1},
    {10, 7, 5,10,11, 7, 9, 8, 1, 8, 3, 1,-1,-1,-1,-1},
    {11, 1, 2,11, 7, 1, 7, 5, 1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2,11,-1,-1,-1,-1},
    { 9, 7, 5, 9, 2, 7, 9, 0, 2, 2,11, 7,-1,-1,-1,-1},
    { 7, 5, 2, 7, 2,11, 5, 9, 2, 3, 2, 8, 9, 8, 2,-1},
    { 2, 5,10, 2, 3, 5, 3, 7, 5,-1,-1,-1,-1,-1,-1,-1},
    { 8, 2, 0, 8, 5, 2, 8, 7, 5,10, 2, 5,-1,-1,-1,-1},
    { 9, 0, 1, 5,10, 3, 5, 3, 7, 3,10, 2,-1,-1,-1,-1},
    { 9, 8, 2, 9, 2, 1, 8, 7, 2,10, 2, 5, 7, 5, 2,-1},
    { 1, 3, 5, 3, 7, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8, 7, 0, 7, 1, 1, 7, 5,-1,-1,-1,-1,-1,-1,-1},
    { 9, 0, 3, 9, 3, 5, 5, 3, 7,-1,-1,-1,-1,-1,-1,-1},
    { 9, 8, 7, 5, 9, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 5, 8, 4, 5,10, 8,10,11, 8,-1,-1,-1,-1,-1,-1,-1},
    { 5, 0, 4, 5,11, 0, 5,10,11,11, 3, 0,-1,-1,-1,-1},
    { 0, 1, 9, 8, 4,10, 8,10,11,10, 4, 5,-1,-1,-1,-1},
    {10,11, 4,10, 4, 5,11, 3, 4, 9, 4, 1, 3, 1, 4,-1},
    { 2, 5, 1, 2, 8, 5, 2,11, 8, 4, 5, 8,-1,-1,-1,-1},
    { 0, 4,11, 0,11, 3, 4, 5,11, 2,11, 1, 5, 1,11,-1},
    { 0, 2, 5, 0, 5, 9, 2,11, 5, 4, 5, 8,11, 8, 5,-1},
    { 9, 4, 5, 2,11, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 5,10, 3, 5, 2, 3, 4, 5, 3, 8, 4,-1,-1,-1,-1},
    { 5,10, 2, 5, 2, 4, 4, 2, 0,-1,-1,-1,-1,-1,-1,-1},
    { 3,10, 2, 3, 5,10, 3, 8, 5, 4, 5, 8, 0, 1, 9,-1},
    { 5,10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2,-1,-1,-1,-1},
    { 8, 4, 5, 8, 5, 3, 3, 5, 1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 4, 5, 1, 0, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5,-1,-1,-1,-1},
    { 9, 4, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4,11, 7, 4, 9,11, 9,10,11,-1,-1,-1,-1,-1,-1,-1},
    { 0, 8, 3, 4, 9, 7, 9,11, 7, 9,10,11,-1,-1,-1,-1},
    { 1,10,11, 1,11, 4, 1, 4, 0, 7, 4,11,-1,-1,-1,-1},
    { 3, 1, 4, 3, 4, 8, 1,10, 4, 7, 4,11,10,11, 4,-1},
    { 4,11, 7, 9,11, 4, 9, 2,11, 9, 1, 2,-1,-1,-1,-1},
    { 9, 7, 4, 9,11, 7, 9, 1,11, 2,11, 1, 0, 8, 3,-1},
    {11, 7, 4,11, 4, 2, 2, 4, 0,-1,-1,-1,-1,-1,-1,-1},
    {11, 7, 4,11, 4, 2, 8, 3, 4, 3, 2, 4,-1,-1,-1,-1},
    { 2, 9,10, 2, 7, 9, 2, 3, 7, 7, 4, 9,-1,-1,-1,-1},
    { 9,10, 7, 9, 7, 4,10, 2, 7, 8, 7, 0, 2, 0, 7,-1},
    { 3, 7,10, 3,10, 2, 7, 4,10, 1,10, 0, 4, 0,10,-1},
    { 1,10, 2, 8, 7, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 9, 1, 4, 1, 7, 7, 1, 3,-1,-1,-1,-1,-1,-1,-1},
    { 4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1,-1,-1,-1,-1},
    { 4, 0, 3, 7, 4, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 4, 8, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 9,10, 8,10,11, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 0, 9, 3, 9,11,11, 9,10,-1,-1,-1,-1,-1,-1,-1},
    { 0, 1,10, 0,10, 8, 8,10,11,-1,-1,-1,-1,-1,-1,-1},
    { 3, 1,10,11, 3,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 2,11, 1,11, 9, 9,11, 8,-1,-1,-1,-1,-1,-1,-1},
    { 3, 0, 9, 3, 9,11, 1, 2, 9, 2,11, 9,-1,-1,-1,-1},
    { 0, 2,11, 8, 0,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 3, 2,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 3, 8, 2, 8,10,10, 8, 9,-1,-1,-1,-1,-1,-1,-1},
    { 9,10, 2, 0, 9, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 2, 3, 8, 2, 8,10, 0, 1, 8, 1,10, 8,-1,-1,-1,-1},
    { 1,10, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 1, 3, 8, 9, 1, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 9, 1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    { 0, 3, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1}
};

static constexpr uint8_t MC_ISOVALUE = 127u;

__device__ inline void interpVertex(
    float p0x, float p0y, float p0z, float d0,
    float p1x, float p1y, float p1z, float d1,
    float& ox, float& oy, float& oz)
{
    float t = ((float)MC_ISOVALUE - d0) / (d1 - d0 + 1e-6f);
    t = fmaxf(0.0f, fminf(1.0f, t));
    ox = p0x + t * (p1x - p0x);
    oy = p0y + t * (p1y - p0y);
    oz = p0z + t * (p1z - p0z);
}

__device__ inline void normalize3(float& x, float& y, float& z) {
    float inv = rsqrtf(x*x + y*y + z*z + 1e-12f);
    x *= inv; y *= inv; z *= inv;
}

__device__ __forceinline__ uint8_t mcCubeIndex(
    int gx, int gy, int gz,
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    const SvoParentCascade* parents, uint32_t parentCount)
{
    const uint8_t d[8] = {
        getVoxelDensityPlugged(gx,   gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount),
        getVoxelDensityPlugged(gx+1, gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount),
        getVoxelDensityPlugged(gx+1, gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount),
        getVoxelDensityPlugged(gx,   gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount),
        getVoxelDensityPlugged(gx,   gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount),
        getVoxelDensityPlugged(gx+1, gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount),
        getVoxelDensityPlugged(gx+1, gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount),
        getVoxelDensityPlugged(gx,   gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount)
    };

    uint8_t cubeIndex = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (d[i] > MC_ISOVALUE) cubeIndex |= (uint8_t)(1 << i);
    }
    return cubeIndex;
}

__device__ __forceinline__ uint32_t mcVertexCount(uint8_t cubeIndex) {
    if (edgeTable[cubeIndex] == 0) return 0u;
    uint32_t triCount = 0;
    for (int t = 0; triTable[cubeIndex][t] != -1; t += 3) ++triCount;
    return triCount * 3u;
}

__device__ __forceinline__ void mcWarpReduceAdd2(uint32_t& a, uint32_t& b) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
        b += __shfl_down_sync(0xFFFFFFFFu, b, offset);
    }
}

extern "C" __global__ void mc_shell_count_kernel(
    const ShellInstance* __restrict__ instances,
    uint32_t instanceCount,
    const uint32_t* __restrict__ pageTable,
    const uint8_t* __restrict__ lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    uint32_t* __restrict__ out_vertexCounts,
    const SvoParentCascade* __restrict__ parents, uint32_t parentCount)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= instanceCount) return;

    ShellInstance shell = instances[idx];

    const uint8_t cubeIndex = mcCubeIndex(shell.x, shell.y, shell.z,
                                          pageTable, lodPool, gridX, gridY, gridZ, lodDim,
                                          parents, parentCount);

    out_vertexCounts[idx] = mcVertexCount(cubeIndex);
}

// The whole of one cell's marching-cubes output. Shared verbatim by the per-chunk generate
// and the batched one so the two cannot produce different geometry for the same cell.
__device__ __forceinline__ void mcEmitCell(
    ShellInstance shell, uint32_t baseVertIdx,
    const uint32_t* __restrict__ pageTable,
    const uint8_t* __restrict__ lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    McVertex* __restrict__ out_vertices,
    uint32_t* __restrict__ out_indices,
    uint32_t maxOutVertices,
    const SvoParentCascade* __restrict__ parents, uint32_t parentCount)
{
    int gx = shell.x;
    int gy = shell.y;
    int gz = shell.z;

    float fd[8];
    fd[0] = (float)getVoxelDensityPlugged(gx,   gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
    fd[1] = (float)getVoxelDensityPlugged(gx+1, gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
    fd[2] = (float)getVoxelDensityPlugged(gx+1, gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
    fd[3] = (float)getVoxelDensityPlugged(gx,   gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
    fd[4] = (float)getVoxelDensityPlugged(gx,   gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
    fd[5] = (float)getVoxelDensityPlugged(gx+1, gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
    fd[6] = (float)getVoxelDensityPlugged(gx+1, gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
    fd[7] = (float)getVoxelDensityPlugged(gx,   gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);

    uint8_t cubeIndex = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (fd[i] > (float)MC_ISOVALUE) cubeIndex |= (1 << i);
    }

    int edgeMask = edgeTable[cubeIndex];
    if (edgeMask == 0) return;

    float px[8], py[8], pz[8];
    px[0]=gx;   py[0]=gy;   pz[0]=gz;
    px[1]=gx+1; py[1]=gy;   pz[1]=gz;
    px[2]=gx+1; py[2]=gy;   pz[2]=gz+1;
    px[3]=gx;   py[3]=gy;   pz[3]=gz+1;
    px[4]=gx;   py[4]=gy+1; pz[4]=gz;
    px[5]=gx+1; py[5]=gy+1; pz[5]=gz;
    px[6]=gx+1; py[6]=gy+1; pz[6]=gz+1;
    px[7]=gx;   py[7]=gy+1; pz[7]=gz+1;

    const int ev0[12] = {0,1,2,3,4,5,6,7,0,1,2,3};
    const int ev1[12] = {1,2,3,0,5,6,7,4,4,5,6,7};

    float ex[12], ey[12], ez[12];
    #pragma unroll
    for (int e = 0; e < 12; ++e) {
        if (edgeMask & (1 << e)) {
            interpVertex(
                px[ev0[e]], py[ev0[e]], pz[ev0[e]], fd[ev0[e]],
                px[ev1[e]], py[ev1[e]], pz[ev1[e]], fd[ev1[e]],
                ex[e], ey[e], ez[e]);
        }
    }

    float texScale = (float)lodDim;
    uint32_t localOffset = 0;

    for (int t = 0; triTable[cubeIndex][t] != -1; t += 3) {
        int e0 = triTable[cubeIndex][t];
        int e1 = triTable[cubeIndex][t+1];
        int e2 = triTable[cubeIndex][t+2];

        float v0x = ex[e0], v0y = ey[e0], v0z = ez[e0];
        float v1x = ex[e1], v1y = ey[e1], v1z = ez[e1];
        float v2x = ex[e2], v2y = ey[e2], v2z = ez[e2];

        float ax = v1x - v0x, ay = v1y - v0y, az = v1z - v0z;
        float bx = v2x - v0x, by = v2y - v0y, bz = v2z - v0z;
        float nx = ay*bz - az*by;
        float ny = az*bx - ax*bz;
        float nz = ax*by - ay*bx;
        normalize3(nx, ny, nz);

        float tx = 1.0f - nx*nx, ty = -nx*ny, tz = -nx*nz;
        if (tx*tx + ty*ty + tz*tz < 0.01f) {
            tx = -ny*nx; ty = 1.0f - ny*ny; tz = -ny*nz;
        }
        normalize3(tx, ty, tz);

        float au = fabsf(nx), av = fabsf(ny), aw = fabsf(nz);

        float vx[3] = {v0x, v1x, v2x};
        float vy[3] = {v0y, v1y, v2y};
        float vz_[3] = {v0z, v1z, v2z};

        #pragma unroll
        for (int vi = 0; vi < 3; ++vi) {
            float uu, uv;

            if (au >= av && au >= aw) {
                uu = vz_[vi] / texScale;
                uv = vy[vi]  / texScale;
            } else if (av >= au && av >= aw) {
                uu = vx[vi]  / texScale;
                uv = vz_[vi] / texScale;
            } else {
                uu = vx[vi]  / texScale;
                uv = vy[vi]  / texScale;
            }

            McVertex vtx;
            vtx.px = vx[vi]; vtx.py = vy[vi]; vtx.pz = vz_[vi];
            vtx.cr = 1.f; vtx.cg = 1.f; vtx.cb = 1.f; vtx.ca = 1.f;
            vtx.u = uu; vtx.v = uv;
            vtx.nx = nx; vtx.ny = ny; vtx.nz = nz;
            vtx.tx = tx; vtx.ty = ty; vtx.tz = tz;

            uint32_t writeIdx = baseVertIdx + localOffset + vi;
            if (writeIdx < maxOutVertices) {
	            out_vertices[writeIdx] = vtx;

	            if (out_indices) out_indices[writeIdx] = writeIdx;
	        }
        }
        localOffset += 3;
    }
}

extern "C" __global__ void mc_shell_generate_kernel(
    const ShellInstance* __restrict__ instances,
    uint32_t instanceCount,
    const uint32_t* __restrict__ vertexOffsets,
    const uint32_t* __restrict__ pageTable,
    const uint8_t* __restrict__ lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    McVertex* __restrict__ out_vertices,
    uint32_t* __restrict__ out_indices,
    uint32_t maxOutVertices,
    const SvoParentCascade* __restrict__ parents, uint32_t parentCount)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= instanceCount) return;

    mcEmitCell(instances[idx], vertexOffsets[idx],
               pageTable, lodPool, gridX, gridY, gridZ, lodDim,
               out_vertices, out_indices, maxOutVertices, parents, parentCount);
}

// Which chunk owns arena slot `idx`. `cellBase` is ascending with chunkCount+1 entries, so
// the owner is the last entry not past the slot; chunks with an empty slice are skipped by
// construction because no slot ever falls inside one.
__device__ __forceinline__ uint32_t mcOwnerOf(
    const uint32_t* __restrict__ cellBase, uint32_t chunkCount, uint32_t idx)
{
    uint32_t lo = 0, hi = chunkCount;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (cellBase[mid] <= idx) lo = mid; else hi = mid;
    }
    return lo;
}

extern "C" __global__ void mc_batch_count_kernel(
    const ShellInstance* __restrict__ cells,
    const uint32_t* __restrict__ cellBase,
    const uint32_t* __restrict__ cellCounts,
    const McBatchChunk* __restrict__ chunks,
    const McLodSampling* __restrict__ samplings,
    uint32_t chunkCount, uint32_t totalCells,
    uint32_t* __restrict__ out_vertexCounts)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalCells) return;

    const uint32_t owner = mcOwnerOf(cellBase, chunkCount, idx);
    const McBatchChunk c = chunks[owner];

    // A slice is sized by the ESTIMATE and filled by the extract, and the two are a host
    // round-trip apart. Slots the extract did not reach still hold the last batch's cells,
    // so they must count zero rather than be meshed a second time somewhere else.
    if (idx - c.cellBase >= cellCounts[owner]) { out_vertexCounts[idx] = 0u; return; }

    const McLodSampling s = samplings[c.lod];
    const ShellInstance shell = cells[idx];

    out_vertexCounts[idx] = mcVertexCount(
        mcCubeIndex(shell.x, shell.y, shell.z, s.pageTable, s.pool,
                    s.gridX, s.gridY, s.gridZ, (int)s.dim, s.parents, s.parentCount));
}

extern "C" __global__ void mc_batch_generate_kernel(
    const ShellInstance* __restrict__ cells,
    const uint32_t* __restrict__ vertexOffsets,
    const uint32_t* __restrict__ cellBase,
    const uint32_t* __restrict__ cellCounts,
    const McBatchChunk* __restrict__ chunks,
    const McLodSampling* __restrict__ samplings,
    uint32_t chunkCount, uint32_t totalCells)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalCells) return;

    const uint32_t owner = mcOwnerOf(cellBase, chunkCount, idx);
    const McBatchChunk c = chunks[owner];

    if (idx - c.cellBase >= cellCounts[owner]) return;

    // The store can refuse a chunk a block. Refused chunks are kept out of the arena
    // entirely, so this is the belt to that braces -- writing here would be writing to null.
    if (c.writeVertices == 0ull || c.writeCapacity == 0u) return;

    // The scan is one exclusive pass over the whole concatenation, but each chunk writes
    // from the head of its OWN block. Subtracting the offset of the slice's first cell turns
    // the global running total back into an offset within this chunk's block.
    const uint32_t baseVertIdx = vertexOffsets[idx] - vertexOffsets[c.cellBase];

    const McLodSampling s = samplings[c.lod];

    mcEmitCell(cells[idx], baseVertIdx,
               s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, (int)s.dim,
               (McVertex*)c.writeVertices, nullptr, c.writeCapacity,
               s.parents, s.parentCount);
}

extern "C" __global__ void mc_count_active_cells_kernel(
    const ShellInstance* __restrict__ instances,
    uint32_t instanceCount,
    const uint32_t* __restrict__ pageTable,
    const uint8_t* __restrict__ lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    uint32_t* __restrict__ out_counts,
    const SvoParentCascade* __restrict__ parents, uint32_t parentCount)
{
    uint32_t activeCells = 0;
    uint32_t vertexCount = 0;

    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < instanceCount; idx += stride) {
        const ShellInstance shell = instances[idx];
        const uint8_t cubeIndex = mcCubeIndex(shell.x, shell.y, shell.z,
                                              pageTable, lodPool, gridX, gridY, gridZ, lodDim,
                                              parents, parentCount);
        const uint32_t verts = mcVertexCount(cubeIndex);
        if (verts > 0) {
            ++activeCells;
            vertexCount += verts;
        }
    }

    mcWarpReduceAdd2(activeCells, vertexCount);

    if ((threadIdx.x & 31u) == 0u) {
        atomicAdd(&out_counts[0], activeCells);
        atomicAdd(&out_counts[1], vertexCount);
    }
}

// The body both estimate kernels run. Factored so the per-run and the batched entry
// points cannot drift: they differ only in where the sampling state comes from and which
// slot the answer lands in, and a chunk's estimate has to be the same number either way or
// the mesh arena is sized against one thing and filled by another.
__device__ __forceinline__ void mcEstimateChunkBody(
    uint32_t cx, uint32_t cy, uint32_t cz,
    const uint32_t* __restrict__ pageTable,
    const uint8_t* __restrict__ lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    const SvoParentCascade* __restrict__ parents, uint32_t parentCount,
    uint32_t& outActiveCells, uint32_t& outVertices)
{
    const uint32_t pageState = pageTable[(size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx];

    const bool isUniformChunk = svoPageIsSentinel(pageState)
                             && !svoChunkHasPlug(cx, cy, cz, pageTable, gridX, gridY, gridZ,
                                                 (uint32_t)lodDim, parents, parentCount);

    uint32_t activeCells = 0;
    uint32_t vertexCount = 0;

    // Strided by blockDim, so the block may be ANY shape -- which is what lets the batched
    // launch use one block size across cascades whose lodDim differ.
    for (uint32_t lz = threadIdx.y; lz < (uint32_t)lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < (uint32_t)lodDim; lx += blockDim.x) {
            for (uint32_t ly = 0; ly < (uint32_t)lodDim; ++ly) {
                if (isUniformChunk &&
                    lx != (uint32_t)lodDim - 1 &&
                    ly != (uint32_t)lodDim - 1 &&
                    lz != (uint32_t)lodDim - 1) {
                    continue;
                }

                const int gx = (int)(cx * lodDim + lx);
                const int gy = (int)(cy * lodDim + ly);
                const int gz = (int)(cz * lodDim + lz);

                const uint8_t cubeIndex = mcCubeIndex(gx, gy, gz, pageTable, lodPool,
                                                      gridX, gridY, gridZ, lodDim,
                                                      parents, parentCount);
                const uint32_t verts = mcVertexCount(cubeIndex);
                if (verts > 0) {
                    ++activeCells;
                    vertexCount += verts;
                }
            }
        }
    }

    outActiveCells = activeCells;
    outVertices    = vertexCount;
}

extern "C" __global__ void mc_estimate_chunk_cost_kernel(
    const McChunkRequest* __restrict__ requests,
    uint32_t requestOffset, uint32_t requestCount,
    const uint32_t* __restrict__ pageTable,
    const uint8_t* __restrict__ lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    uint32_t* __restrict__ out_activeCells,
    uint32_t* __restrict__ out_vertices,
    const SvoParentCascade* __restrict__ parents, uint32_t parentCount)
{
    __shared__ uint32_t sActiveCells;
    __shared__ uint32_t sVertices;

    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid == 0) { sActiveCells = 0; sVertices = 0; }
    __syncthreads();

    if (blockIdx.x >= requestCount) return;

    const McChunkRequest req = requests[requestOffset + blockIdx.x];

    uint32_t activeCells = 0, vertexCount = 0;
    mcEstimateChunkBody(req.cx, req.cy, req.cz,
                        pageTable, lodPool, gridX, gridY, gridZ, lodDim,
                        parents, parentCount,
                        activeCells, vertexCount);

    mcWarpReduceAdd2(activeCells, vertexCount);

    if ((tid & 31u) == 0u) {
        atomicAdd(&sActiveCells, activeCells);
        atomicAdd(&sVertices, vertexCount);
    }
    __syncthreads();

    if (tid == 0) {
        out_activeCells[requestOffset + blockIdx.x] = sActiveCells;
        out_vertices[requestOffset + blockIdx.x]    = sVertices;
    }
}

// ONE LAUNCH FOR THE WHOLE WAVE. The per-run kernel above takes its cascade's pageTable,
// pool, grid and dim as arguments, which is what forced the host into one launch per
// contiguous LOD run; this one reads them out of the sampling table the mesh quartet
// already uploads, indexed by the request's own lod. Same paradigm as
// mc_batch_count_kernel and mc_batch_generate_kernel, and the same table.
//
// The block shape is fixed by the caller across every cascade in the batch. That is safe
// because the body strides by blockDim rather than assuming it equals lodDim; threads past
// a coarse cascade's dim simply contribute zero to the reduction.
extern "C" __global__ void mc_estimate_batched_kernel(
    const McChunkRequest* __restrict__ requests,
    const McLodSampling* __restrict__ samplings,
    uint32_t requestCount,
    uint32_t* __restrict__ out_activeCells,
    uint32_t* __restrict__ out_vertices)
{
    __shared__ uint32_t sActiveCells;
    __shared__ uint32_t sVertices;

    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid == 0) { sActiveCells = 0; sVertices = 0; }
    __syncthreads();

    if (blockIdx.x >= requestCount) return;

    const McChunkRequest req = requests[blockIdx.x];

    // The per-run kernel had the HOST index the sampling state and pass it in; this one
    // indexes a device table by a lod that came off the request, so the bound has to be
    // re-asserted here or a malformed request reads past the table.
    if (req.lod >= kMcMaxLodSamplings) return;

    const McLodSampling s = samplings[req.lod];

    uint32_t activeCells = 0, vertexCount = 0;
    mcEstimateChunkBody(req.cx, req.cy, req.cz,
                        s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, (int)s.dim,
                        s.parents, s.parentCount,
                        activeCells, vertexCount);

    mcWarpReduceAdd2(activeCells, vertexCount);

    if ((tid & 31u) == 0u) {
        atomicAdd(&sActiveCells, activeCells);
        atomicAdd(&sVertices, vertexCount);
    }
    __syncthreads();

    if (tid == 0) {
        out_activeCells[blockIdx.x] = sActiveCells;
        out_vertices[blockIdx.x]    = sVertices;
    }
}
