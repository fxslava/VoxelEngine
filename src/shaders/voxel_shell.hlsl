#include "common.hlsli"

struct VSOutput {
    float4 position  : SV_POSITION;
    float3 worldPos  : WORLD_POS;
    float3 normal    : NORMAL;
    float3 color     : COLOR;
    float4 currPos   : CURR_POS;
    float4 prevPos   : PREV_POS;
};

// ==========================================
// MESH VERTEX SHADER (Классический VB/IB)
// ==========================================

// Структура для Input Assembler (соответствует Vertex из common.hlsli)
struct VSInputMesh {
    float3 position : POSITION;
    float4 color    : COLOR;
    float2 uv       : TEXCOORD;
    float3 normal   : NORMAL;
    float3 tangent  : TANGENT;
};

VSOutput VSMainMesh(VSInputMesh input) {
    VSOutput output;
    
    // Трансформация позиции
    output.worldPos = mul(float4(input.position, 1.0f), model).xyz;
    output.position = mul(float4(input.position, 1.0f), mvp);
    
    // Трансформация нормали
    output.normal = normalize(mul(input.normal, (float3x3)model));
    
    // Передаем цвет
    output.color = input.color.rgb;
    
    // Для расчета Velocity
    output.currPos = output.position;
    output.prevPos = mul(float4(input.position, 1.0f), prevMvp);
    
    return output;
}

// ==========================================
// PROCEDURAL VOXEL GEOMETRY (Unit Cube 0..1)
// ==========================================
static const float3 positions[8] = {
    float3(0, 0, 0), float3(1, 0, 0), float3(1, 1, 0), float3(0, 1, 0),
    float3(0, 0, 1), float3(1, 0, 1), float3(1, 1, 1), float3(0, 1, 1)
};

static const uint indices[36] = {
    0, 2, 1,  0, 3, 2, // Front  (Z-)
    1, 6, 5,  1, 2, 6, // Right  (X+)
    5, 7, 4,  5, 6, 7, // Back   (Z+)
    4, 3, 0,  4, 7, 3, // Left   (X-)
    3, 6, 2,  3, 7, 6, // Top    (Y+)
    4, 1, 5,  4, 0, 1  // Bottom (Y-)
};

static const float3 normals[6] = {
    float3(0, 0, -1), float3(1, 0, 0), float3(0, 0, 1), 
    float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0)
};

struct ShellInstance {
    uint packed1; // x and y
    uint packed2; // z and color565
};

// Bind our new array (it automatically overlays the others thanks to offset=0 in Root Signature)
StructuredBuffer<ShellInstance> VoxelInstances[] : register(t0, space6);

// ==========================================
// UTILITIES
// ==========================================
float3 UnpackRGB565(uint color565) {
    float r = ((color565 >> 11) & 0x1F) / 31.0f;
    float g = ((color565 >> 5)  & 0x3F) / 63.0f;
    float b = (color565         & 0x1F) / 31.0f;
    return float3(r, g, b);
}

// ==========================================
// VERTEX SHADER
// ==========================================
VSOutput VSMain(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) {
    VSOutput output;

    // 1. Calculate global voxel ID
    uint voxelID = instanceID + chunkId;
    
    // 2. Read the structure directly! No more byte offsets or Load2.
    ShellInstance inst = VoxelInstances[vbIdx][voxelID];

    // 3. Unpack 16-bit data
    uint x = inst.packed1 & 0xFFFF;
    uint y = inst.packed1 >> 16;
    uint z = inst.packed2 & 0xFFFF;
    uint color565 = inst.packed2 >> 16;

    float3 voxelGridPos = float3(x, y, z);
    float3 voxelColor = UnpackRGB565(color565);

    // 4. Get local vertex and cube normal
    uint vIdx = indices[vertexID % 36];
    float3 localPos = voxelGridPos + positions[vIdx];
    float3 localNormal = normals[(vertexID % 36) / 6];

    // 5. Transformations (Model matrix places the voxel grid in the correct scale/location)
    output.worldPos = mul(float4(localPos, 1.0f), model).xyz;
    output.position = mul(float4(localPos, 1.0f), mvp);
    
    output.normal = normalize(mul(localNormal, (float3x3)model));
    output.color = voxelColor;

    output.currPos = output.position;
    output.prevPos = mul(float4(localPos, 1.0f), prevMvp);

    return output;
}

// ==========================================
// PIXEL SHADER
// ==========================================
struct GBufferOutput {
    float4 AlbedoMetallic  : SV_Target0;
    float4 NormalRoughness : SV_Target1; 
    float4 EmissiveAO      : SV_Target2;
    float4 WorldPos        : SV_Target3;
    float2 Velocity        : SV_Target4;
};

GBufferOutput PSMain(VSOutput input) {
    GBufferOutput output;

    // Voxels are matte (roughness = 0.8) and non-metallic
    output.AlbedoMetallic = float4(0.5f, 0.5f, 0.5f, 0.0f);// = float4(input.color, 0.0f); 
    output.NormalRoughness = float4(input.normal * 0.5f + 0.5f, 0.8f);
    
    // No emissive, Ambient Occlusion = 1.0 (AO can be baked into color in the future)
    output.EmissiveAO = float4(0.0f, 0.0f, 0.0f, 1.0f); 
    
    output.WorldPos = float4(input.worldPos, 1.0f);
    
    // IMPORTANT: CalculateVelocity from common.hlsli already inverts Y!
    output.Velocity = CalculateVelocity(input.currPos, input.prevPos);

    return output;
}