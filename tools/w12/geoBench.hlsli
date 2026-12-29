cbuffer Settings:register(b0) {
    uint width,height,depth,preset;
    uint seed,octaves,view,flags;
    float3 center;
    float zoom;
    float4 params;
};
RWByteAddressBuffer outputBuffer : register(u0);

void storeSample(uint i,float3 albedo,float relief,uint cell,uint palette,float loose,float sand) {
    outputBuffer.Store4(i*32,asuint(float4(albedo,relief)));
    outputBuffer.Store4(i*32+16,uint4(cell,palette,asuint(loose),asuint(sand)));
}
