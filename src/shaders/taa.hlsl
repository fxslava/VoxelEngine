// b0: Push Constants
cbuffer TAAParams : register(b0) {
    uint colorIdx;      // Текущий кадр (SceneColor)
    uint velocityIdx;   // GBuffer_Velocity
    uint historyIdx;    // Прошлый кадр (HistoryRead)
    uint outputIdx;     // Куда пишем (HistoryWrite UAV)
};

Texture2D<float4> bindlessTextures[] : register(t0, space0);
RWTexture2D<float4> bindlessUAVs[]   : register(u0, space0);
SamplerState linearSampler           : register(s0);

[numthreads(8, 8, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID) {
    uint width, height;
    bindlessUAVs[outputIdx].GetDimensions(width, height);
    float2 resolution = float2(width, height);

    if (DTid.x >= (uint)resolution.x || DTid.y >= (uint)resolution.y) return;

    int2 pos = DTid.xy;
    float2 uv = (float2(pos) + 0.5f) / resolution;

    // 1. Читаем текущий цвет и скорость
    float3 currentColor = bindlessTextures[colorIdx].Load(int3(pos, 0)).rgb;
    float2 velocity = bindlessTextures[velocityIdx].Load(int3(pos, 0)).rg;

    // 2. Ищем координаты пикселя в ПРОШЛОМ кадре
    float2 historyUV = uv - velocity;

    // 3. Читаем историю (с билинейной интерполяцией)
    float3 historyColor = bindlessTextures[historyIdx].SampleLevel(linearSampler, historyUV, 0).rgb;

    // 4. NEIGHBORHOOD CLAMPING (Отсечение шлейфов)
    // Собираем 3x3 соседей из текущего кадра, чтобы узнать допустимые границы цвета
    float3 minColor = currentColor;
    float3 maxColor = currentColor;
    
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            if (x == 0 && y == 0) continue;
            float3 neighbor = bindlessTextures[colorIdx].Load(int3(pos + int2(x, y), 0)).rgb;
            minColor = min(minColor, neighbor);
            maxColor = max(maxColor, neighbor);
        }
    }

    // Зажимаем цвет истории в границы текущих соседей (убиваем Ghosting)
    historyColor = clamp(historyColor, minColor, maxColor);

    // 5. BLENDING
    // Смешиваем: 10% нового кадра, 90% истории (классическая пропорция TAA)
    // Если вышли за экран - берем 100% нового кадра
    float blendFactor = (historyUV.x < 0.0 || historyUV.x > 1.0 || historyUV.y < 0.0 || historyUV.y > 1.0) ? 1.0 : 0.1;
    
    float3 finalColor = lerp(historyColor, currentColor, blendFactor);

    // 6. Пишем результат
    bindlessUAVs[outputIdx][pos] = float4(finalColor, 1.0f);
}