#include "common.hlsli" 

struct VSOutput {
    float4 pos : SV_POSITION;
    float2 uv : TEXCOORD0;
    float life : TEXCOORD1; 
};

static const float2 quadOffsets[6] = {
    float2(-1.0, -1.0), float2(-1.0,  1.0), float2( 1.0, -1.0),
    float2( 1.0, -1.0), float2(-1.0,  1.0), float2( 1.0,  1.0)
};

static const float2 quadUVs[6] = {
    float2(0.0, 1.0), float2(0.0, 0.0), float2(1.0, 1.0),
    float2(1.0, 1.0), float2(0.0, 0.0), float2(1.0, 0.0)
};

VSOutput VSMain(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) {
    VSOutput output;
    
    // Бинго! Теперь мы используем ID инстанса для смещения по буферу
    uint particleID = instanceID + chunkId;
    
    // А vertexID всегда будет от 0 до 5, так что % 6 больше не нужен
    uint vertexInQuad = vertexID; 

    // Читаем из сырого буфера по глобальному индексу vbIdx
    float4 particleData = ParticleBuffers[vbIdx][particleID];
    
    float3 worldPos = particleData.xyz;
    float life = particleData.w; 

    // Коллапсируем мертвые частицы
    if (life <= 0.0) {
        output.pos = float4(0, 0, 0, 0);
        output.uv = float2(0, 0);
        output.life = 0.0;
        return output;
    }

    // Биллбординг (глобальная матрица view)
    float3 cameraRight = float3(view[0][0], view[1][0], view[2][0]);
    float3 cameraUp    = float3(view[0][1], view[1][1], view[2][1]);

    // Распаковываем размер из extraData
    float particleSize = asfloat(extraData);
    
    float2 offset = quadOffsets[vertexInQuad] * particleSize;
    worldPos += cameraRight * offset.x + cameraUp * offset.y;

    // Матрицы view и proj напрямую
    float4 viewPos = mul(float4(worldPos, 1.0), view);
    output.pos = mul(viewPos, proj);
    
    output.uv = quadUVs[vertexInQuad];
    output.life = life;

    return output;
}

float4 PSMain(VSOutput input) : SV_Target0 {
    float2 coord = input.uv * 2.0 - 1.0;
    float radius = dot(coord, coord);
    if (radius > 1.0) discard;

    float alpha = 1.0 - radius;
    float3 color = float3(0.2, 0.6, 1.0); 

    // Premultiplied Alpha Blend
    return float4(color * alpha * input.life * 2.0, 1.0);
}