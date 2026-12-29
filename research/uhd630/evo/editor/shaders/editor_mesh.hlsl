#include "common.hlsli"

struct VSInput
{
    float3 position : POSITION;
    float4 color    : COLOR;
    float2 uv       : TEXCOORD;
    float3 normal   : NORMAL;
    float3 tangent  : TANGENT;
};

struct VSOutput
{
    float4 clipPos      : SV_POSITION;
    float3 worldNormal  : NORMAL;
    float3 worldTangent : TANGENT;
    float2 uv           : TEXCOORD0;
    float4 color        : COLOR0;
};

VSOutput VSMain(VSInput input)
{
    VSOutput output;
    output.clipPos = mul(float4(input.position, 1.0f), mvp);

    output.worldNormal  = normalize(mul(float4(input.normal, 0.0f), model).xyz);
    output.worldTangent = normalize(mul(float4(input.tangent, 0.0f), model).xyz);

    output.uv    = input.uv;
    output.color = input.color;
    return output;
}

static const float3 kKeyDirection  = normalize(float3(-0.45f, -0.80f, -0.40f));
static const float3 kFillDirection = normalize(float3( 0.65f, -0.25f,  0.55f));

static const float3 kKeyColor   = float3(1.00f, 0.97f, 0.92f) * 1.15f;
static const float3 kFillColor  = float3(0.42f, 0.48f, 0.60f) * 0.55f;
static const float3 kSkyColor   = float3(0.34f, 0.38f, 0.45f);
static const float3 kGroundColor = float3(0.13f, 0.12f, 0.11f);

float4 PSMain(VSOutput input) : SV_Target
{
    float3 normal = normalize(input.worldNormal);

    float3 albedo = albedoColor.rgb * input.color.rgb;
    if (albedoTexIdx != 0)
    {
        albedo *= Textures[albedoTexIdx].Sample(texSampler, input.uv).rgb;
    }

    if (normalTexIdx != 0)
    {
        float3 tangent = normalize(input.worldTangent - normal * dot(normal, input.worldTangent));

        if (dot(tangent, tangent) > 0.5f)
        {
            float3 bitangent = cross(normal, tangent);
            float3 tangentNormal = Textures[normalTexIdx].Sample(texSampler, input.uv).xyz * 2.0f - 1.0f;

            normal = normalize(tangentNormal.x * tangent +
                               tangentNormal.y * bitangent +
                               tangentNormal.z * normal);
        }
    }

    float surfaceRoughness = roughness;
    float surfaceMetallic  = metallic;
    if (metalRoughTexIdx != 0)
    {
        float4 packed = Textures[metalRoughTexIdx].Sample(texSampler, input.uv);
        surfaceRoughness *= SelectChannel(packed, roughnessChannel);
        surfaceMetallic  *= SelectChannel(packed, metallicChannel);
    }

    float key  = saturate(dot(normal, -kKeyDirection) * 0.5f + 0.5f);
    float fill = saturate(dot(normal, -kFillDirection));

    float3 ambient = lerp(kGroundColor, kSkyColor, normal.y * 0.5f + 0.5f);

    float3 lit = albedo * (ambient + kKeyColor * key * key + kFillColor * fill);

    float3 halfway = normalize(-kKeyDirection + float3(0.0f, 0.0f, -1.0f));
    float  gloss   = exp2(1.0f + 10.0f * (1.0f - saturate(surfaceRoughness)));
    float  spec    = pow(saturate(dot(normal, halfway)), gloss) * (1.0f - saturate(surfaceRoughness));

    lit += lerp(float3(1.0f, 1.0f, 1.0f), albedo, saturate(surfaceMetallic)) * spec * 0.6f;

    lit += kSkyColor * pow(1.0f - saturate(dot(normal, float3(0.0f, 0.0f, -1.0f))), 4.0f) * 0.25f;

    lit += emissiveColor;

    if (extraData != 0)
    {
        lit = lerp(lit, float3(1.00f, 0.62f, 0.22f), 0.35f);
    }

    return float4(pow(saturate(lit), 1.0f / 2.2f), 1.0f);
}
