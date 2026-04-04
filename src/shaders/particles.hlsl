#include "common.hlsli" // Подключаем глобальные структуры (pushData, scene, bindless-массивы)

struct VSOutput {
    float4 pos : SV_POSITION;
    float2 uv : TEXCOORD0;
    float life : TEXCOORD1; // Передаем жизнь в пиксельный шейдер для затухания
};

// Биллбординг: смещения для 4 вершин квада
static const float2 quadOffsets[6] = {
    float2(-1.0, -1.0), float2(-1.0,  1.0), float2( 1.0, -1.0),
    float2( 1.0, -1.0), float2(-1.0,  1.0), float2( 1.0,  1.0)
};

static const float2 quadUVs[6] = {
    float2(0.0, 1.0), float2(0.0, 0.0), float2(1.0, 1.0),
    float2(1.0, 1.0), float2(0.0, 0.0), float2(1.0, 0.0)
};

VSOutput VSMain(uint vertexID : SV_VertexID) {
    VSOutput output;
    
    // 1 частица = 6 вершин (2 треугольника)
    uint particleID = vertexID / 6;
    uint vertexInQuad = vertexID % 6;

    // Читаем сырые 16 байт (4 x 32-bit) по смещению (ParticleID * 16 байт)
    uint4 rawData = RawBuffers[pushData.vbIdx].Load4(particleID * 16);
    
    // Кастуем биты в float4 (x, y, z, life)
    float4 particleData = asfloat(rawData);
    
    float3 worldPos = particleData.xyz;
    float life = particleData.w; // 1.0 = только родилась, 0.0 = мертва

    // Если частица мертва, коллапсируем её в невидимую точку
    if (life <= 0.0) {
        output.pos = float4(0, 0, 0, 0);
        output.uv = float2(0, 0);
        output.life = 0.0;
        return output;
    }

    // Биллбординг: выравниваем квад по камере
    // Берем векторы Right и Up из матрицы вида
    float3 cameraRight = float3(scene.view[0][0], scene.view[1][0], scene.view[2][0]);
    float3 cameraUp    = float3(scene.view[0][1], scene.view[1][1], scene.view[2][1]);

    // [NEW] Распаковываем размер частицы из универсального поля extraData
    float particleSize = asfloat(pushData.extraData);
    
    float2 offset = quadOffsets[vertexInQuad] * particleSize;
    worldPos += cameraRight * offset.x + cameraUp * offset.y;

    // Переводим мировые координаты в Clip Space (используем view и proj по отдельности)
    float4 viewPos = mul(scene.view, float4(worldPos, 1.0));
    output.pos = mul(scene.proj, viewPos);
    
    output.uv = quadUVs[vertexInQuad];
    output.life = life;

    return output;
}

float4 PSMain(VSOutput input) : SV_Target0 {
    // Рисуем мягкую круглую частицу
    float2 coord = input.uv * 2.0 - 1.0;
    float radius = dot(coord, coord);
    if (radius > 1.0) discard;

    // Делаем края мягкими
    float alpha = 1.0 - radius;
    
    // Цвет: огненные или водяные искры
    float3 color = float3(0.2, 0.6, 1.0); 

    // Fade-out по мере умирания частицы.
    // Так как у нас Additive Blend, мы умножаем цвет на альфу прямо здесь (Premultiplied Alpha)
    return float4(color * alpha * input.life * 2.0, 1.0);
}