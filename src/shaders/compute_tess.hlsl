#include "common.hlsli"

[numthreads(32, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint triIndex = dtid.x;
    if (triIndex >= 12) return; 

    // inIdxIdx is mapped to chunkId
    uint i0 = IndexBuffers[chunkId][triIndex * 3 + 0];
    uint i1 = IndexBuffers[chunkId][triIndex * 3 + 1];
    uint i2 = IndexBuffers[chunkId][triIndex * 3 + 2];

    // inVertIdx is mapped to vbIdx
    Vertex v0 = BindlessVertices[vbIdx][i0];
    Vertex v1 = BindlessVertices[vbIdx][i1];
    Vertex v2 = BindlessVertices[vbIdx][i2];

    Vertex m01, m12, m20;
    
    m01.position = (v0.position + v1.position) * 0.5f;
    m01.color    = float4(1, 0, 0, 1);
    m01.uv       = (v0.uv + v1.uv) * 0.5f;
    m01.tangent  = (v0.tangent + v1.tangent) * 0.5f; // [NEW]

    m12.position = (v1.position + v2.position) * 0.5f;
    m12.color    = float4(0, 1, 0, 1);
    m12.uv       = (v1.uv + v2.uv) * 0.5f;
    m12.tangent  = (v1.tangent + v2.tangent) * 0.5f; // [NEW]

    m20.position = (v2.position + v0.position) * 0.5f;
    m20.color    = float4(0, 0, 1, 1);
    m20.uv       = (v2.uv + v0.uv) * 0.5f;
    m20.tangent  = (v2.tangent + v0.tangent) * 0.5f; // [NEW]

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

    v0.tangent = normalize(v0.tangent);
    v1.tangent = normalize(v1.tangent);
    v2.tangent = normalize(v2.tangent);
    m01.tangent = normalize(m01.tangent);
    m12.tangent = normalize(m12.tangent);
    m20.tangent = normalize(m20.tangent);

    // ==========================================
    
    uint outOffset = triIndex * 12;
    // outUavIdx is mapped to materialId
    RWVertexBuffers[materialId][outOffset + 0] = v0;
    RWVertexBuffers[materialId][outOffset + 1] = m01;
    RWVertexBuffers[materialId][outOffset + 2] = m20;
    
    RWVertexBuffers[materialId][outOffset + 3] = m01;
    RWVertexBuffers[materialId][outOffset + 4] = v1;
    RWVertexBuffers[materialId][outOffset + 5] = m12;

    RWVertexBuffers[materialId][outOffset + 6] = m20;
    RWVertexBuffers[materialId][outOffset + 7] = m12;
    RWVertexBuffers[materialId][outOffset + 8] = v2;

    RWVertexBuffers[materialId][outOffset + 9] = m01;
    RWVertexBuffers[materialId][outOffset + 10] = m12;
    RWVertexBuffers[materialId][outOffset + 11] = m20;
}