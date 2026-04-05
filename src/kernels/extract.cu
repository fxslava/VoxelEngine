#include <cuda_runtime.h>
#include <device_functions.h>
#include <device_launch_parameters.h>

struct RenderParticle {
    float x, y, z, life;
};

extern "C" __global__ void extract_for_render_kernel(
    float4* in_positions,
    RenderParticle* out_render,
    unsigned int* out_count,
    unsigned int max_sim_particles,
    unsigned int max_render_particles,
    unsigned int decimation_factor)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= max_sim_particles) return;

    if (tid % decimation_factor != 0) return;

    float4 pos = in_positions[tid];

    if (pos.w > 0.0f) {
        unsigned int out_idx = atomicAdd(out_count, 1);

        if (out_idx < max_render_particles) {
            RenderParticle rp;
            rp.x = pos.x;
            rp.y = pos.y;
            rp.z = pos.z;
            rp.life = pos.w;
            
            out_render[out_idx] = rp;
        }
    }
}