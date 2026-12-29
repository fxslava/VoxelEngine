#include "cineAOData.hlsli"

// Both global samplers wrap. Clamp to half texels to avoid a glint or shaft
// lighting the opposite viewport edge, including the 1x1 tail of a pyramid.
float3 readColor(float2 uv, float2 texel) {
    uv = clamp(uv,.5*texel,1-.5*texel);
    float3 c = images[sources.x].SampleLevel(bilinear,uv,0).rgb;
    return clamp(c,0,65000);
}

float brightness(float3 c) {
    return dot(c,float3(.2126,.7152,.0722));
}

float3 extract(float3 c) {
    if (strength<=0) return c;
    float l = brightness(c);
    float knee = max(.0001,falloff*strength);
    float soft = clamp(l-strength+knee,0,2*knee);
    return c * (max(l-strength, soft*soft/(4*knee))/max(l,1e-5));
}

[numthreads(8,8,1)]
void Down(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy>=size)) return;
    uint2 dimensions;
    images[sources.x].GetDimensions(dimensions.x,dimensions.y);
    float2 texel = 1.0/float2(dimensions);
    float2 uv = (id.xy+.5)/size;
    float3 sum = 0;
    float total = 0;
    // 13 overlapping bilinear footprints. Robust weights on the first
    // reduction suppress isolated fireflies but preserve broad highlights.
    [unroll] for (int i=0;i<13;++i) {
        float2 offset = i<9 ? float2(i%3-1,i/3-1)*2 : float2((i-9)&1,(i-9)>>1)*2-1;
        float weight = i<9 ? (offset.x==0 ? 2 : 1)*(offset.y==0 ? 2 : 1)/32.0 : .125;
        float3 c = readColor(uv+offset*texel,texel);
        if (level==1) weight *= rsqrt(1+brightness(c));
        sum += weight*c;
        total += weight;
    }
    float3 color = sum/total;
    if (level==1) color = extract(color);
    target[dst][id.xy] = float4(color,1);
}

[numthreads(8,8,1)]
void Up(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy>=size)) return;
    uint2 dimensions;
    images[sources.x].GetDimensions(dimensions.x,dimensions.y);
    float2 texel = 1.0/float2(dimensions);
    float2 uv = (id.xy+.5)/size;
    float2 stepUV = texel*float2(max(1,stretch),max(1,1/stretch))*(.45+.7*radius);
    float3 blur = 0;
    [unroll] for (int y=-1; y<=1; ++y)
    [unroll] for (int x=-1; x<=1; ++x) {
        float weight = (2-abs(x))*(2-abs(y))*(1.0/16.0);
        blur += weight*readColor(uv+stepUV*float2(x,y),texel);
    }
    // A convex combination keeps a constant field invariant for any
    // pyramid length. Never repeatedly add a highlight at every level.
    [branch] if (level!=0) {
        float3 fine = images[sources.y].Load(int3(id.xy,0)).rgb;
        blur = lerp(fine,blur,.25+.65*radius);
    }
    target[dst][id.xy] = float4(blur,1);
}
