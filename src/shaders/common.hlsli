#ifndef COMMON_HLSLI
#define COMMON_HLSLI

// ==========================================
// BINDLESS DESCRIPTOR HEAPS (Root Signature Slots 3, 4, 5, 6)
// ==========================================
// В DX12 (SM 6.6+) мы используем глобальные массивы для Bindless
// Они мапятся на наши диапазоны DescriptorTable
Texture2D<float4>    Textures[]         : register(t0, space0);
ByteAddressBuffer    RawBuffers[]       : register(t0, space1); // Для вершин
Buffer<uint>         IndexBuffers[]     : register(t0, space2);
RWTexture2D<float4>  RWTextures[]       : register(u0, space0);
RWByteAddressBuffer  RWRawBuffers[]     : register(u0, space1);

// Статический сэмплер из корневой сигнатуры
SamplerState GlobalSampler : register(s0);

// ==========================================
// PUSH CONSTANTS (Root Signature Slot 0)
// ==========================================
// Мапится на 4 x 32-bit константы (b0)
struct PushConstants {
    uint vbIdx;
    uint chunkId;
    uint materialId;
    uint extraData;
};

// ==========================================
// SCENE DATA (Root Signature Slot 1)
// ==========================================
// Мапится на b1 (ConstantBufferView)
// ВАЖНО: Матрицы в HLSL column-major, а в C++ DirectXMath row-major.
// Ты уже делаешь XMMatrixTranspose в C++, поэтому здесь всё сработает идеально.
struct SceneData {
    float4x4 model;
    float4x4 view;
    float4x4 proj;
    float4x4 mvp;
    float4x4 prevMvp; // Для вычисления Velocity в Opaque пассе
    float2   jitter;
    float2   pad;     // Выравнивание до 16 байт
};

// ==========================================
// MATERIAL DATA (Root Signature Slot 2)
// ==========================================
// Мапится на b2 (ConstantBufferView)
struct MaterialData {
    float4 albedoTint;
    float roughness;
    float metallic;
    float emission;
    uint  albedoTexIdx;
    uint  normalTexIdx;
    uint  rmaTexIdx;
    float2 pad;
};

// ==========================================
// GLOBAL BINDINGS
// ==========================================
ConstantBuffer<PushConstants> pushData  : register(b0);
ConstantBuffer<SceneData>     scene     : register(b1);
ConstantBuffer<MaterialData>  material  : register(b2);

// ==========================================
// UTILITY FUNCTIONS
// ==========================================

// Функция для распаковки нормалей/тангенотов, если они сжаты
float3 UnpackNormal(float3 n) {
    return normalize(n * 2.0 - 1.0);
}

// Вычисление вектора скорости для TAA (используется в вершинном шейдере геометрии)
// Возвращает UV-вектор (от -1 до 1), который потом можно сохранить в R16G16_FLOAT
float2 CalculateVelocity(float4 currentClipPos, float4 prevClipPos) {
    float2 currentNDC = currentClipPos.xy / currentClipPos.w;
    float2 prevNDC    = prevClipPos.xy / prevClipPos.w;
    
    // Снимаем Jitter текущего кадра, чтобы сцена не тряслась в буфере скоростей
    currentNDC -= scene.jitter;
    
    // Возвращаем смещение в NDC пространстве
    return currentNDC - prevNDC;
}

#endif // COMMON_HLSLI