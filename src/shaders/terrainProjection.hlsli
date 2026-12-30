// Shared by the height and density entry points. Matches TerrainBrushParams.
cbuffer Brush : register(b0) {
    float3 origin; float pitch;
    float3 center; float radius;
    float strength,hardness,falloff,reference;
    float frequency,polarity; uint tool,square;
    uint neighbors; float bottom; uint2 maskSize;
    float3 axisN; float depth;
    float3 axisT; float cosScale;
    float3 axisB; float sinScale;
    float gain,bias,axialWarp,invRadiusSq;
    float2 worldOffset; uint worldMapping,padding;
};
Texture2D<float> mask : register(t1);

// Use full-precision weights, avoiding hardware filter fraction quantization.
// The projected edges correspond to the centers of the outermost texels.
float alphaAt(float3 delta) {
    float x=dot(delta,axisT)-worldOffset.x, y=dot(delta,axisB)-worldOffset.y;
    float2 uv=.5+float2(x*cosScale+y*sinScale, y*cosScale-x*sinScale);
    if(worldMapping) uv=frac(uv);
    if(any(uv<0) || any(uv>1)) return 0;
    float2 pixel=uv*float2(maskSize-1);
    uint2 lo=uint2(pixel), hi=min(lo+1,maskSize-1);
    float2 f=frac(pixel);
    float a=lerp(mask.Load(int3(lo,0)),mask.Load(int3(hi.x,lo.y,0)),f.x);
    float b=lerp(mask.Load(int3(lo.x,hi.y,0)),mask.Load(int3(hi,0)),f.x);
    return bias+gain*lerp(a,b,f.y);
}
