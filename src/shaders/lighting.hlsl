struct VSOutput {
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD;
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
};

Texture2D bindlessTextures[] : register(t0, space0);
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

    // 4. Финализируем пиксель (Ambient + Свет + Свечение)
    float3 ambient = float3(0.03, 0.03, 0.03) * albedo * ao;
    float3 color = ambient + Lo + emissive;

    // 5. HDR Tonemapping & Gamma Correction
    color = color / (color + float3(1.0, 1.0, 1.0));
    color = pow(color, float3(1.0/2.2, 1.0/2.2, 1.0/2.2));

    return float4(color, 1.0);
}