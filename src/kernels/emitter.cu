#include <cuda_runtime.h>
#include <device_functions.h>
#include <device_launch_parameters.h>

// ═══════════════════════════════════════════════════════════════════
// 1. Murmur3 Finalizer Hash — идеален для перемешивания битов (Лавинный эффект)
// ═══════════════════════════════════════════════════════════════════
__device__ unsigned int murmur_hash(unsigned int k) {
    k ^= k >> 16;
    k *= 0x85ebca6b;
    k ^= k >> 13;
    k *= 0xc2b2ae35;
    k ^= k >> 16;
    return k;
}

// ═══════════════════════════════════════════════════════════════════
// 2. Состояние генератора для текущего потока
// ═══════════════════════════════════════════════════════════════════
struct RngState {
    unsigned int state;
};

// Инициализация сида: Хешируем кадр, прибавляем индекс, хешируем результат.
// Никаких XOR-паттернов, стопроцентно уникальный сид для каждой частицы в любом кадре.
__device__ RngState init_rng(unsigned int index, unsigned int frameSeed) {
    RngState rng;
    rng.state = murmur_hash(murmur_hash(frameSeed) + index);
    return rng;
}

// ═══════════════════════════════════════════════════════════════════
// 3. PCG Генератор (продвигает состояние и выдает случайное число)
// ═══════════════════════════════════════════════════════════════════
__device__ unsigned int rand_pcg(RngState& rng) {
    unsigned int old_state = rng.state;
    // Линейный конгруэнтный шаг для продвижения внутреннего состояния
    rng.state = old_state * 747796405u + 2891336453u;
    
    // Перестановка битов (RXS-M-XS) для выходного значения
    unsigned int word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Возвращает float в диапазоне [0.0, 1.0)
__device__ float random_float(RngState& rng) {
    return (float)rand_pcg(rng) / (float)0xFFFFFFFFu;
}

// Возвращает float в диапазоне [minVal, maxVal)
__device__ float random_range(RngState& rng, float minVal, float maxVal) {
    return minVal + random_float(rng) * (maxVal - minVal);
}

// ═══════════════════════════════════════════════════════════════════
// 4. Ядро Эмиттера
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void emit_particles_kernel(
    float4* positions, 
    float4* velocities, 
    unsigned int* compactedCount,
    unsigned int spawnCount,       
    unsigned int maxParticles,
    float3 areaMin,                
    float3 areaMax,                
    float baseLife,                
    unsigned int frameSeed) 
{
    // [ФИКС] Индекс потока теперь идет вплоть до maxParticles!
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= maxParticles) return;

    unsigned int startOffset = compactedCount ? *compactedCount : 0; 
    unsigned int endOffset = startOffset + spawnCount;

    if (tid < startOffset) {
        // 1. Это живые частицы, заботливо перенесенные CompactionNode. Их не трогаем!
        return;
    } 
    else if (tid >= endOffset) {
        // 2. [ФИКС ПРИЗРАКОВ] Это хвост буфера с мусором из прошлых кадров.
        // Принудительно ставим w = 0, чтобы Extraction и Kinematics их проигнорировали.
        positions[tid].w = 0.0f;
        return;
    }

    // 3. --- ЗДЕСЬ ИДЕТ СПАВН НОВЫХ ЧАСТИЦ (startOffset <= tid < endOffset) ---
    
    // tid идеально совпадает с глобальным индексом слота, сидируем им!
    RngState rng = init_rng(tid, frameSeed); 

    float x = random_range(rng, areaMin.x, areaMax.x);
    float y = random_range(rng, areaMin.y, areaMax.y);
    float z = random_range(rng, areaMin.z, areaMax.z);
    
    float life = baseLife + random_range(rng, -1.0f, 1.0f); 
    positions[tid] = make_float4(x, y, z, life);
    
    float vx = random_range(rng, -2.0f, 2.0f);
    float vy = random_range(rng, -2.0f, 2.0f);
    float vz = random_range(rng, -2.0f, 2.0f);
    velocities[tid] = make_float4(vx, vy, vz, 1.0f);
}