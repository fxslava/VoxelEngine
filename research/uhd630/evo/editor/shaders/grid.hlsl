cbuffer PushConstants : register(b0)
{
    uint gridPad0;
    uint gridPad1;
    uint gridPad2;
    uint gridPad3;
};

cbuffer GridData : register(b1)
{
    float4x4 invViewProj;
    float4x4 viewProj;
    float4   cameraPos;

    float4   minorColor;
    float4   majorColor;
    float4   axisXColor;
    float4   axisZColor;

    float    cellSize;
    float    majorEvery;
    float    lineThickness;
    float    axisThickness;

    float    fadeStart;
    float    fadeEnd;
    float    gridHeight;
    float    opacity;
};

struct VSOutput
{
    float4 position : SV_POSITION;
    float2 ndc      : TEXCOORD0;
};

struct PSOutput
{
    float4 color : SV_Target0;
#if GRID_WRITE_DEPTH
    float  depth : SV_Depth;
#endif
};

VSOutput VSMain(uint vertexID : SV_VertexID)
{
    VSOutput output;

    const float2 uv = float2((vertexID << 1) & 2, vertexID & 2);
    output.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    output.ndc = output.position.xy;

    return output;
}

float LineCoverage(float2 coord, float halfWidthPixels)
{
    const float2 derivative = max(fwidth(coord), 1e-8);

    const float2 distanceToLine = abs(frac(coord - 0.5) - 0.5) / derivative;

    const float nearest = min(distanceToLine.x, distanceToLine.y);
    return saturate(halfWidthPixels - nearest + 0.5);
}

float DensityFade(float2 coord)
{
    const float2 derivative = max(fwidth(coord), 1e-8);
    const float pixelsPerCell = 1.0 / max(derivative.x, derivative.y);
    return smoothstep(1.5, 5.0, pixelsPerCell);
}

float4 OverPremultiplied(float4 src, float4 dst)
{
    return float4(src.rgb * src.a + dst.rgb * (1.0 - src.a),
                  src.a + dst.a * (1.0 - src.a));
}

PSOutput PSMain(VSOutput input)
{
    PSOutput output;

    const float4 nearHomogeneous = mul(float4(input.ndc, 0.0, 1.0), invViewProj);
    const float4 farHomogeneous  = mul(float4(input.ndc, 1.0, 1.0), invViewProj);

    const float3 nearPoint = nearHomogeneous.xyz / nearHomogeneous.w;
    const float3 farPoint  = farHomogeneous.xyz / farHomogeneous.w;
    const float3 rayDelta  = farPoint - nearPoint;

    if (abs(rayDelta.y) < 1e-7)
    {
        discard;
    }

    const float t = (gridHeight - nearPoint.y) / rayDelta.y;
    if (t < 0.0 || t > 1.0)
    {
        discard;
    }

    const float3 planePoint = nearPoint + rayDelta * t;

    const float2 minorCoord = planePoint.xz / max(cellSize, 1e-4);
    const float2 majorCoord = minorCoord / max(majorEvery, 1.0);

    const float halfMinor = max(lineThickness, 0.0) * 0.5;
    const float halfMajor = max(lineThickness, 0.0) * 0.75;

    const float minorAlpha = LineCoverage(minorCoord, halfMinor)
                           * DensityFade(minorCoord) * minorColor.a;
    const float majorAlpha = LineCoverage(majorCoord, halfMajor)
                           * DensityFade(majorCoord) * majorColor.a;

    const float2 axisDerivative = max(fwidth(planePoint.xz), 1e-8);
    const float2 axisDistance   = abs(planePoint.xz) / axisDerivative;
    const float  halfAxis       = max(axisThickness, 0.0) * 0.5;

    const float axisXAlpha = saturate(halfAxis - axisDistance.y + 0.5) * axisXColor.a;
    const float axisZAlpha = saturate(halfAxis - axisDistance.x + 0.5) * axisZColor.a;

    float4 accumulated = float4(0.0, 0.0, 0.0, 0.0);
    accumulated = OverPremultiplied(float4(minorColor.rgb, minorAlpha), accumulated);
    accumulated = OverPremultiplied(float4(majorColor.rgb, majorAlpha), accumulated);
    accumulated = OverPremultiplied(float4(axisXColor.rgb, axisXAlpha), accumulated);
    accumulated = OverPremultiplied(float4(axisZColor.rgb, axisZAlpha), accumulated);

    const float viewDistance = length(planePoint - cameraPos.xyz);
    const float distanceFade = 1.0 - smoothstep(fadeStart, max(fadeEnd, fadeStart + 1e-3), viewDistance);

    float alpha = accumulated.a * distanceFade * opacity;
    if (alpha <= 0.001)
    {
        discard;
    }

    output.color = float4(accumulated.rgb / max(accumulated.a, 1e-5), alpha);

#if GRID_WRITE_DEPTH
    const float4 clipPosition = mul(float4(planePoint, 1.0), viewProj);
    output.depth = saturate(clipPosition.z / clipPosition.w);
#endif

    return output;
}
