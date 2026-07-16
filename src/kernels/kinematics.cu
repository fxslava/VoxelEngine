#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <device_functions.h> // For IntelliSense's peace of mind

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
    
    // If w <= 0, the particle is dead (inactive)
    if (pos.w <= 0.0f) return;

    float4 vel = velocities[tid];

    // 1. Velocity integration (v = v + g * dt)
    vel.x += gravity.x * dt;
    vel.y += gravity.y * dt;
    vel.z += gravity.z * dt;

    // 2. Position integration (p = p + v * dt)
    pos.x += vel.x * dt;
    pos.y += vel.y * dt;
    pos.z += vel.z * dt;

    // 3. Decrease the lifetime (stored in pos.w)
    pos.w -= dt;

    // Write back
    positions[tid] = pos;
    velocities[tid] = vel;
}