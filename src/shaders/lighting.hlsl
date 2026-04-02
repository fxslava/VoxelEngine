struct VSOutput {
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD;
};

struct PointLight {
    float3 position;
    float radius;
    float3 color;
    float intensity;
};

// Читаем наш новый контракт!
cbuffer LightParams : register(b1) {
    float4 cameraPos;
    float4 lightDir; 
    float4 lightColor;
    uint albedoTexIdx;
    uint normalTexIdx;
    uint emissiveAoTexIdx;
    uint worldPosTexIdx;
    uint velocityTexIdx;
    uint viewMode;
    uint pointLightsBufferIdx;
    uint pointLightCount;
};

Texture2D bindlessTextures[] : register(t0, space0);
StructuredBuffer<PointLight> bindlessPointLights[] : register(t0, space1);
SamplerState texSampler      : register(s0);

// Генерируем полноэкранный треугольник из воздуха
VSOutput VSMain(uint vertexID : SV_VertexID) {
    VSOutput output;
    output.uv = float2((vertexID << 1) & 2, vertexID & 2);
    output.position = float4(output.uv * 2.0f - 1.0f, 0.0f, 1.0f);
    output.position.y = -output.position.y;
    return output;
}

// === PBR МАТЕМАТИКА ===
static const float PI = 3.14159265359;

float DistributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / (PI * denom * denom);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

float GeometrySmith(float3 N, float3 V, float3 L, float roughness) {
    return GeometrySchlickGGX(max(dot(N, V), 0.0), roughness) * GeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

float3 fresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// === ГЛАВНЫЙ ПАСС ===
float4 PSMain(VSOutput input) : SV_Target {
    // 1. Читаем G-Buffer через Bindless!
    float4 albedoMetal = bindlessTextures[albedoTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 normalRough = bindlessTextures[normalTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 emissiveAo  = bindlessTextures[emissiveAoTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 worldPos    = bindlessTextures[worldPosTexIdx].SampleLevel(texSampler, input.uv, 0);

    float3 albedo = albedoMetal.rgb;
    float metallic = albedoMetal.a;
    float3 N = normalRough.rgb * 2.0 - 1.0;
    float roughness = normalRough.a;
    float3 emissive = emissiveAo.rgb;
    float ao = emissiveAo.a;

    // Пропускаем фон (небо)
    if (dot(normalRough.rgb, normalRough.rgb) < 0.01) return float4(0.05, 0.05, 0.05, 1.0);

    // 2. Вектора
    float3 V = normalize(cameraPos.xyz - worldPos.xyz);
    float3 L = normalize(lightDir.xyz);
    float3 H = normalize(V + L);

    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

    // 3. Вычисляем свет (Directional Light)
    float3 Lo = float3(0.0, 0.0, 0.0);
    float NdotL = max(dot(N, L), 0.0);

    if (NdotL > 0.0) {
        float NDF = DistributionGGX(N, H, roughness);   
        float G   = GeometrySmith(N, V, L, roughness);      
        float3 F  = fresnelSchlick(max(dot(H, V), 0.0), F0);       

        float3 numerator    = NDF * G * F; 
        float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001;
        float3 specular = numerator / denominator;

        float3 kD = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic);
        float3 radiance = lightColor.rgb * lightDir.w;
        
        Lo += (kD * albedo / PI + specular) * radiance * NdotL;
    }

    // --- 2. POINT LIGHTS ---
    for (uint i = 0; i < pointLightCount; ++i) {
        PointLight light = bindlessPointLights[pointLightsBufferIdx][i];

        // Вектор от пикселя до источника света
        float3 L_pl = light.position - worldPos.xyz;
        float distance = length(L_pl);
        
        // Ранний выход (оптимизация)
        if (distance > light.radius) continue;

        L_pl = normalize(L_pl);
        float3 H_pl = normalize(V + L_pl);

        // Мягкое затухание (Falloff) по закону обратных квадратов
        float distanceSquare = distance * distance;
        float radiusSquare = light.radius * light.radius;
        float window = saturate(1.0 - (distanceSquare * distanceSquare) / (radiusSquare * radiusSquare));
        float falloff = (window * window) / (distanceSquare + 0.0001); 

        float3 radiance = light.color * light.intensity * falloff;

        // PBR расчет для текущей лампы
        float NdotL_pl = max(dot(N, L_pl), 0.0);
        if (NdotL_pl > 0.0) {
            float NDF = DistributionGGX(N, H_pl, roughness);
            float G   = GeometrySmith(N, V, L_pl, roughness);      
            float3 F  = fresnelSchlick(max(dot(H_pl, V), 0.0), F0);

            float3 numerator    = NDF * G * F;
            float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL_pl + 0.0001;
            float3 specular = numerator / denominator;

            float3 kD = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic);
            
            // Плюсуем свет этой лампы в общий аккумулятор (Lo)
            Lo += (kD * albedo / PI + specular) * radiance * NdotL_pl;
        }
    }

    // 4. Финализируем пиксель (Ambient + Свет + Свечение)
    float3 ambient = float3(0.03, 0.03, 0.03) * albedo * ao;
    float3 color = ambient + Lo + emissive;

    // === ДЕБАГ РЕЖИМЫ (g_viewMode) ===
    
    // Режим 4: Final Lighting (самый частый, ставим первым для производительности)
    if (viewMode == 4) return float4(color, 1.0);

    // Режим 0: Albedo (Базовый цвет)
    if (viewMode == 0) return float4(albedo, 1.0);

    // Режим 1: Normals (Сдвигаем из [-1, 1] в [0, 1] для красивой RGB картинки)
    if (viewMode == 1) return float4(N * 0.5 + 0.5, 1.0);

    // Режим 2: Emissive / AO (Свечение в RGB, AO в Альфе/Яркости)
    if (viewMode == 2) return float4(emissive + float3(ao, ao, ao) * 0.2, 1.0);

    // Режим 5: Velocity (Увеличиваем векторы, чтобы глазами увидеть движение)
    if (viewMode == 5) {
        float2 vel = bindlessTextures[velocityTexIdx].SampleLevel(texSampler, input.uv, 0).rg;
        return float4(abs(vel.x) * 10.0, abs(vel.y) * 10.0, 0.0, 1.0); 
    }

    return float4(color, 1.0);
}