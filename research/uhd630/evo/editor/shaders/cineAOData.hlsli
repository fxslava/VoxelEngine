// CinematicEffects::Constants. Bind the existing global signature and heaps.
cbuffer Effects : register(b1) {
    row_major float4x4 worldToView;
    float4 projection; // focal scale xy, jitter in NDC
    uint4 sources;
    uint aux, reserved, dst, level;
    uint2 size, fullSize;
    uint scale, slices, steps, frame;
    float radius, strength, falloff, stretch;
};
Texture2D<float4> images[] : register(t0, space0);
RWTexture2D<float4> target[] : register(u0, space0);
SamplerState bilinear : register(s0);
