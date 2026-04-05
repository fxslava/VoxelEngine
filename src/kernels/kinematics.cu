#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <device_functions.h> // Для спокойствия IntelliSense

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
    
    // Если w <= 0, частица мертва (не активна)
    if (pos.w <= 0.0f) return;

    float4 vel = velocities[tid];

    // 1. Интеграция скорости (v = v + g * dt)
    vel.x += gravity.x * dt;
    vel.y += gravity.y * dt;
    vel.z += gravity.z * dt;

    // 2. Интеграция позиции (p = p + v * dt)
    pos.x += vel.x * dt;
    pos.y += vel.y * dt;
    pos.z += vel.z * dt;

    // 3. Уменьшаем время жизни (хранится в pos.w)
    pos.w -= dt;

    // 4. Простейшая коллизия с землей (y = 0)
    if (pos.y < 0.0f) {
        pos.y = 0.0f;
        vel.x = 0.0f; vel.y = 0.0f; vel.z = 0.0f; // Остановка
        // Или убиваем частицу сразу: pos.w = 0.0f;
    }

    // Записываем обратно
    positions[tid] = pos;
    velocities[tid] = vel;
}