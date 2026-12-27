#include <cuda_runtime.h>
#include <device_launch_parameters.h>

__device__ float3 normalize_vec(float3 v) {
    float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len > 1e-6f) {
        v.x /= len;
        v.y /= len;
        v.z /= len;
    }
    return v;
}

extern "C" __global__ void collide_heightmap_kernel(
    float4* positions,
    float4* velocities,
    cudaTextureObject_t heightmap,
    unsigned int count,
    float3 aabbMin,
    float3 aabbMax,
    float heightScale,
    float bounce,
    float friction)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    float4 pos = positions[tid];

    if (pos.w <= 0.0f) return;

    if (pos.x < aabbMin.x || pos.x > aabbMax.x ||
        pos.z < aabbMin.z || pos.z > aabbMax.z)
    {
        return;
    }

    float u = (pos.x - aabbMin.x) / (aabbMax.x - aabbMin.x);
    float v = (pos.z - aabbMin.z) / (aabbMax.z - aabbMin.z);

    float h = tex2DLod<float>(heightmap, u, v, 0.0f);
    float terrainScaleY = aabbMax.y - aabbMin.y;
    float terrainY = aabbMin.y + (h * terrainScaleY);

    if (pos.y <= terrainY) {
        float4 vel = velocities[tid];

        float eps = 0.001f;

        float hL = tex2DLod<float>(heightmap, u - eps, v, 0.0f);
        float hR = tex2DLod<float>(heightmap, u + eps, v, 0.0f);
        float hD = tex2DLod<float>(heightmap, u, v - eps, 0.0f);
        float hU = tex2DLod<float>(heightmap, u, v + eps, 0.0f);

        float dHdx = ((hR - hL) / (2.0f * eps)) * terrainScaleY / (aabbMax.x - aabbMin.x);
        float dHdz = ((hU - hD) / (2.0f * eps)) * terrainScaleY / (aabbMax.z - aabbMin.z);

        float3 normal = make_float3(-dHdx, 1.0f, -dHdz);
        normal = normalize_vec(normal);

        float3 vel3 = make_float3(vel.x, vel.y, vel.z);

        float dotVN = vel3.x * normal.x + vel3.y * normal.y + vel3.z * normal.z;

        if (dotVN < 0.0f) {
            vel3.x -= normal.x * dotVN;
            vel3.y -= normal.y * dotVN;
            vel3.z -= normal.z * dotVN;

            vel3.x -= normal.x * dotVN * bounce;
            vel3.y -= normal.y * dotVN * bounce;
            vel3.z -= normal.z * dotVN * bounce;

            vel.x = vel3.x * friction;
            vel.y = vel3.y * friction;
            vel.z = vel3.z * friction;
        }

        pos.y = terrainY + 0.05f;

        positions[tid] = pos;
        velocities[tid] = vel;
    }
}

// A collision job owns its input, counter and output. Coordinates stay local
// to the page. X is the fastest axis, followed by Z and then Y.
extern "C" __global__ void collision_emit(
    const unsigned char* density, const uint2* cases, unsigned* total,
    float3* vertices, unsigned capacity)
{
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 32 * 32 * 32) return;
    const unsigned x = id & 31, y = id >> 10, z = (id >> 5) & 31;
    // Match computeMesh.hlsl, including the winding and interpolation rule.
    constexpr int3 corners[8] = {
        {0,0,0}, {1,0,0}, {1,0,1}, {0,0,1},
        {0,1,0}, {1,1,0}, {1,1,1}, {0,1,1}
    };
    constexpr uint2 ends[12] = {
        {0,1}, {1,2}, {2,3}, {3,0}, {4,5}, {5,6},
        {6,7}, {7,4}, {0,4}, {1,5}, {2,6}, {3,7}
    };
    unsigned cube = 0;
    float d[8];
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const int3 c = corners[i];
        d[i] = density[((y + c.y) * 33 + z + c.z) * 33 + x + c.x];
        if (d[i] > 127) cube |= 1u << i;
    }
    const uint2 table = cases[cube];
    const unsigned count = table.y >> 28;
    if (!count) return;
    // Even on overflow report the true required size. The worker discards the
    // entire page instead of publishing a prefix with missing triangles.
    const unsigned first = atomicAdd(total, count);
    if (first + count > capacity) return;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned word = i < 8 ? table.x : table.y;
        const uint2 edge = ends[(word >> (4 * (i & 7))) & 15];
        const int3 a = corners[edge.x], b = corners[edge.y];
        const float t = __saturatef((127.f - d[edge.x]) / (d[edge.y] - d[edge.x] + 1e-6f));
        vertices[first + i] = make_float3(x + (a.x + t * (b.x - a.x)),
                                          y + (a.y + t * (b.y - a.y)),
                                          z + (a.z + t * (b.z - a.z)));
    }
}
