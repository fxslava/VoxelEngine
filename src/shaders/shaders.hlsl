cbuffer cbPerObject : register(b0) {
    matrix worldViewProj; // 4x4 Transformation Matrix
};

struct vsInput {
    float3 position : POSITION;
    float4 color : COLOR;
};

struct psInput {
    float4 position : SV_POSITION;
    float4 color : COLOR;
};

psInput VSMain(vsInput input) {
    psInput result;
    // Multiply the vertex position by our transformation matrix
    result.position = mul(float4(input.position, 1.0f), worldViewProj);
    result.color = input.color;
    return result;
}

float4 PSMain(psInput input) : SV_TARGET {
    return input.color;
}