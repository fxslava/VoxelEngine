struct Vertex {
    float3 position;
    float4 color;
    float2 uv;
    float3 normal;
};

StructuredBuffer<Vertex> BindlessVertices[] : register(t0, space1);
StructuredBuffer<uint>   BindlessIndices[]  : register(t0, space2);
RWStructuredBuffer<Vertex> BindlessUAV[]    : register(u0, space0);

cbuffer PushConstants : register(b0) {
    uint inVertIdx;
    uint inIdxIdx; 
    uint outUavIdx;
    uint extraData;
};


[numthreads(32, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint triIndex = dtid.x;
    
    if (triIndex >= 12) return; 

    uint i0 = BindlessIndices[inIdxIdx][triIndex * 3 + 0];
    uint i1 = BindlessIndices[inIdxIdx][triIndex * 3 + 1];
    uint i2 = BindlessIndices[inIdxIdx][triIndex * 3 + 2];

    Vertex v0 = BindlessVertices[inVertIdx][i0];
    Vertex v1 = BindlessVertices[inVertIdx][i1];
    Vertex v2 = BindlessVertices[inVertIdx][i2];

    Vertex m01, m12, m20;
    
    m01.position = (v0.position + v1.position) * 0.5f;
    m01.color    = float4(1, 0, 0, 1);
    m01.uv       = (v0.uv + v1.uv) * 0.5f;

    m12.position = (v1.position + v2.position) * 0.5f;
    m12.color    = float4(0, 1, 0, 1);
    m12.uv       = (v1.uv + v2.uv) * 0.5f;

    m20.position = (v2.position + v0.position) * 0.5f;
    m20.color    = float4(0, 0, 1, 1);
    m20.uv       = (v2.uv + v0.uv) * 0.5f;

    float radius = 1.0f;
    
    v0.position = normalize(v0.position) * radius;
    v1.position = normalize(v1.position) * radius;
    v2.position = normalize(v2.position) * radius;
    
    m01.position = normalize(m01.position) * radius;
    m12.position = normalize(m12.position) * radius;
    m20.position = normalize(m20.position) * radius;

    v0.normal = normalize(v0.position);
    v1.normal = normalize(v1.position);
    v2.normal = normalize(v2.position);
    
    m01.normal = normalize(m01.position);
    m12.normal = normalize(m12.position);
    m20.normal = normalize(m20.position);

    // ==========================================
    
    uint outOffset = triIndex * 12;
    
    BindlessUAV[outUavIdx][outOffset + 0] = v0;
    BindlessUAV[outUavIdx][outOffset + 1] = m01;
    BindlessUAV[outUavIdx][outOffset + 2] = m20;
    
    BindlessUAV[outUavIdx][outOffset + 3] = m01;
    BindlessUAV[outUavIdx][outOffset + 4] = v1;
    BindlessUAV[outUavIdx][outOffset + 5] = m12;

    BindlessUAV[outUavIdx][outOffset + 6] = m20;
    BindlessUAV[outUavIdx][outOffset + 7] = m12;
    BindlessUAV[outUavIdx][outOffset + 8] = v2;

    BindlessUAV[outUavIdx][outOffset + 9] = m01;
    BindlessUAV[outUavIdx][outOffset + 10] = m12;
    BindlessUAV[outUavIdx][outOffset + 11] = m20;
}