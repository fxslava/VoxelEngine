// ============================================================================
// EDITOR VIEWPORT MESH
//
// The one shader the editor viewport uses to show scene geometry. It is
// deliberately NOT pbr.hlsl: that shader writes five G-buffer targets and is
// resolved by a separate lighting pass over a render graph the editor does not
// build. This is a single-target forward shader against the offscreen viewport
// texture, which is the whole reason EditorRenderer can stay a few hundred lines.
//
// The lighting is fixed and lives here rather than in the scene. A DCC viewport
// has to read correctly the moment an asset is dropped in, before anyone has
// placed a light -- so this is a three-source studio rig (key, fill, hemisphere
// ambient) baked into the shader. It is a preview, not the game's shading.
//
// b1 carries SceneData and b2 MaterialData, both from common.hlsli, so the
// editor's constant layouts are the engine's and cannot drift from them.
// ============================================================================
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

    // Normals go through `model` rather than an inverse-transpose. The editor
    // only ever authors uniform scales through the gizmo, and normalising after
    // the transform absorbs those exactly; a non-uniform scale would shear the
    // normal, which is a trade this preview accepts to avoid uploading a second
    // matrix per draw.
    output.worldNormal  = normalize(mul(float4(input.normal, 0.0f), model).xyz);
    output.worldTangent = normalize(mul(float4(input.tangent, 0.0f), model).xyz);

    output.uv    = input.uv;
    output.color = input.color;
    return output;
}

// --- studio rig -------------------------------------------------------------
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

    // Normal mapping, on the same MaterialData slot and with the same zero
    // sentinel pbr.hlsl uses, so a map dropped onto an entity in the Details
    // panel reads identically here and in the game's deferred pass.
    //
    // Gram-Schmidt against the interpolated normal before building the frame:
    // interpolation across a triangle leaves the two very slightly non-
    // perpendicular, and skipping the re-orthogonalisation shows up as a faint
    // gradient across large flat faces.
    if (normalTexIdx != 0)
    {
        float3 tangent = normalize(input.worldTangent - normal * dot(normal, input.worldTangent));

        // A mesh with no authored tangents arrives here with a zero vector, which
        // normalize() turns into NaN and would paint the surface black. Falling
        // back to the geometric normal costs the detail, not the pixel.
        if (dot(tangent, tangent) > 0.5f)
        {
            float3 bitangent = cross(normal, tangent);
            float3 tangentNormal = Textures[normalTexIdx].Sample(texSampler, input.uv).xyz * 2.0f - 1.0f;

            normal = normalize(tangentNormal.x * tangent +
                               tangentNormal.y * bitangent +
                               tangentNormal.z * normal);
        }
    }

    // The packed map is sampled through the same routing the deferred pass uses,
    // which is the point: this is where an artist picks the channels, so what the
    // combos do has to be visible here and not only after pressing Play.
    //
    // The rig is not a BRDF, so these two only steer how tight the highlight
    // reads and how much it takes the base colour's tint -- but they steer it off
    // the same scalars pbr.hlsl resolves, so a wrong channel looks wrong here too.
    float surfaceRoughness = roughness;
    float surfaceMetallic  = metallic;
    if (metalRoughTexIdx != 0)
    {
        float4 packed = Textures[metalRoughTexIdx].Sample(texSampler, input.uv);
        surfaceRoughness *= SelectChannel(packed, roughnessChannel);
        surfaceMetallic  *= SelectChannel(packed, metallicChannel);
    }

    // Wrapped diffuse on the key so the terminator does not fall to pure black
    // on an unlit side -- an editor viewport has to stay readable all the way
    // around an object, which a physically correct N.L does not do.
    float key  = saturate(dot(normal, -kKeyDirection) * 0.5f + 0.5f);
    float fill = saturate(dot(normal, -kFillDirection));

    // Hemisphere ambient: sky above, bounced ground below.
    float3 ambient = lerp(kGroundColor, kSkyColor, normal.y * 0.5f + 0.5f);

    float3 lit = albedo * (ambient + kKeyColor * key * key + kFillColor * fill);

    // A Blinn-Phong lobe on the key light, with the exponent driven off the
    // material. It is the cheapest thing that makes roughness and metallic
    // visible in the viewport at all: without it a mirror and a chalk cube are
    // the same picture, and an artist tuning a material has no feedback.
    //
    // The view direction is the same fixed -Z the rim term below uses, not the
    // real one: this pass binds SceneData and MaterialData and nothing else, so
    // the camera position -- which lives in LightingData at b3 -- is not
    // available to it. Reading an unbound constant buffer would be a garbage
    // highlight rather than no highlight, and the rig is view-independent by
    // design anyway.
    float3 halfway = normalize(-kKeyDirection + float3(0.0f, 0.0f, -1.0f));
    float  gloss   = exp2(1.0f + 10.0f * (1.0f - saturate(surfaceRoughness)));
    float  spec    = pow(saturate(dot(normal, halfway)), gloss) * (1.0f - saturate(surfaceRoughness));

    // Metals tint their highlight with the base colour; dielectrics do not. Off
    // the routed per-texel value, so a packed map's metal mask reads in the
    // viewport rather than only its roughness half.
    lit += lerp(float3(1.0f, 1.0f, 1.0f), albedo, saturate(surfaceMetallic)) * spec * 0.6f;

    // A cheap rim term keeps a silhouette legible against the viewport clear
    // colour, which is close enough in value to a mid-grey asset to lose it.
    lit += kSkyColor * pow(1.0f - saturate(dot(normal, float3(0.0f, 0.0f, -1.0f))), 4.0f) * 0.25f;

    lit += emissiveColor;

    // extraData is the selection flag. Tinting in the shader rather than
    // drawing a second outline pass keeps the editor to one PSO; it reads
    // clearly enough at the scale a viewport selection needs.
    if (extraData != 0)
    {
        lit = lerp(lit, float3(1.00f, 0.62f, 0.22f), 0.35f);
    }

    // The viewport target is UNORM and nothing downstream tone maps it, so the
    // conversion to display space has to happen here.
    return float4(pow(saturate(lit), 1.0f / 2.2f), 1.0f);
}
