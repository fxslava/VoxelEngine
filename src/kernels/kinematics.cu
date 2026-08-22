#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <device_functions.h>

extern "C" __global__ void integrate_kinematics_kernel(
    float4* positions,
    float4* velocities,
    unsigned int max_particles,
    float dt,
    float3 gravity)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= max_particles) return;

    float4 pos = positions[tid];

    if (pos.w <= 0.0f) return;

    float4 vel = velocities[tid];

    vel.x += gravity.x * dt;
    vel.y += gravity.y * dt;
    vel.z += gravity.z * dt;

    pos.x += vel.x * dt;
    pos.y += vel.y * dt;
    pos.z += vel.z * dt;

    pos.w -= dt;

    positions[tid] = pos;
    velocities[tid] = vel;
}
