#include "common.hlsli"
#include "probeGrid.hlsli"

[numthreads(256,1,1)]
void Clear(uint3 tid:SV_DispatchThreadID) {
    RWRawBuffers[cells].Store(4*(tid.x+captureGrid*captureGrid*tid.y),0);
}
struct Projected {
    float4 clip:SV_Position;
    float3 p:WORLD_POS;
    nointerpolation float3 n:NORMAL;
};
// Both Marching Cubes extractors emit flat triangle normals. Choose a
// dominant orthographic projection per triangle and raster at 2x cell pitch.
#if ISOLITH_VERTEX_BYTES == 16
Projected VS(float3 position:POSITION,uint bits:NORMAL) {
    float3 normal = decodeTerrainNormal(bits);
#else
Projected VS(float3 position:POSITION,float3 normal:NORMAL) {
#endif
    Projected v;
    v.p=mul(float4(position,1),model).xyz;
    v.n=normalize(normal);
    float3 q=(v.p-volume.xyz)/(volume.w*(.5*captureGrid))-1;
#if ISOLITH_VERTEX_BYTES == 16
    uint axis = bits >> 30;
    float2 uv = axis == 1 ? q.xz : (axis == 2 ? q.xy : q.zy);
#else
    float3 a=abs(normal);
    float2 uv=a.x>=max(a.y,a.z)?q.zy:(a.y>=a.z?q.xz:q.xy);
#endif
    v.clip=float4(uv,.5,1);
    return v;
}
void PS(Projected v) {
    int3 c=coord(v.p);
    if(all(uint2(c.xz)<captureGrid) && v.n.y>.01) {
        uint height=uint(clamp(32768+(v.p.y-volume.y)/volume.w*8,1,65535));
        RWRawBuffers[cells].InterlockedMax(columnOffset(c.xz),height);
    }
    if(!inside(c))return;
    uint3 n=uint3(saturate(v.n*.5+.5)*255+.5);
    float h=dot(v.p-cellCenter(c),v.n)/volume.w;
    // Resolve duplicate samples deterministically by signed plane offset.
    uint bits=n.x|(n.y<<8)|(n.z<<16)|(uint(clamp(round(128+h*127),1,255))<<24);
    RWRawBuffers[cells].InterlockedMax(cellOffset(c),bits);
}
