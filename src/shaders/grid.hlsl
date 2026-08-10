// ============================================================================
// INFINITE EDITOR GRID
//
// Analytic, geometry-free grid on a world-space Y plane. One full-screen
// triangle; every pixel casts a ray, intersects the plane, and evaluates line
// coverage from screen-space derivatives.
//
// Why no line geometry: a line list would need a finite extent (so it stops
// somewhere visible), would alias badly at grazing angles, and would need
// re-tessellating as the camera moves. Deriving coverage from fwidth() gives a
// grid that is genuinely infinite, exactly one requested pixel wide at any
// distance, and anti-aliased for free.
//
// Deliberately does NOT include common.hlsli. The grid needs no bindless arrays,
// and staying out of that header lets GridData occupy register b1 -- the slot
// common.hlsli gives to SceneData -- without a duplicate-binding error. Only one
// of the two is ever bound by a given draw, so no root signature entry is added.
//
// The cbuffer layout below must stay byte-for-byte identical to
// renderer::GridData in src/core/renderContracts.h.
// ============================================================================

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

// Two variants, selected by a compile-time define rather than two shaders.
//
// GRID_WRITE_DEPTH is set by the deferred GridPass, which has MainDepth bound
// and needs the plane's own depth for the occlusion test. The editor viewport
// composites the grid into a target with no depth buffer attached, and declaring
// SV_Depth against a PSO whose DSVFormat is UNKNOWN is a validation error -- so
// that path compiles the colour-only form.
struct PSOutput
{
    float4 color : SV_Target0;
#if GRID_WRITE_DEPTH
    float  depth : SV_Depth;
#endif
};

// ============================================================================
// VERTEX -- one oversized triangle covering the viewport.
// ============================================================================
VSOutput VSMain(uint vertexID : SV_VertexID)
{
    VSOutput output;

    const float2 uv = float2((vertexID << 1) & 2, vertexID & 2);
    output.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    output.ndc = output.position.xy;

    return output;
}

// ============================================================================
// Coverage of the nearest line in a periodic lattice, in [0, 1].
//
// `coord` is the plane position expressed in cells, so fwidth(coord) is how many
// cells one pixel spans. Dividing the distance-to-line by that derivative
// converts it into *pixels*, which is what makes the line hold a constant screen
// thickness no matter how far away the plane is -- and what makes the half-pixel
// smoothing term below an exact analytic coverage estimate rather than a fudge.
// ============================================================================
float LineCoverage(float2 coord, float halfWidthPixels)
{
    const float2 derivative = max(fwidth(coord), 1e-8);

    // Distance to the nearest lattice line on each axis, converted to pixels.
    const float2 distanceToLine = abs(frac(coord - 0.5) - 0.5) / derivative;

    const float nearest = min(distanceToLine.x, distanceToLine.y);
    return saturate(halfWidthPixels - nearest + 0.5);
}

// Fades a lattice out as its cells approach pixel size. Without this the grid
// turns into moire soup at glancing angles long before the distance fade would
// have hidden it.
float DensityFade(float2 coord)
{
    const float2 derivative = max(fwidth(coord), 1e-8);
    const float pixelsPerCell = 1.0 / max(derivative.x, derivative.y);
    return smoothstep(1.5, 5.0, pixelsPerCell);
}

// Source-over compositing. `src` carries straight (non-premultiplied) colour,
// `dst` is accumulated premultiplied so layers can stack without the divide.
float4 OverPremultiplied(float4 src, float4 dst)
{
    return float4(src.rgb * src.a + dst.rgb * (1.0 - src.a),
                  src.a + dst.a * (1.0 - src.a));
}

// ============================================================================
// PIXEL
// ============================================================================
PSOutput PSMain(VSOutput input)
{
    PSOutput output;

    // --- reconstruct the world-space ray through this pixel --------------
    const float4 nearHomogeneous = mul(float4(input.ndc, 0.0, 1.0), invViewProj);
    const float4 farHomogeneous  = mul(float4(input.ndc, 1.0, 1.0), invViewProj);

    const float3 nearPoint = nearHomogeneous.xyz / nearHomogeneous.w;
    const float3 farPoint  = farHomogeneous.xyz / farHomogeneous.w;
    const float3 rayDelta  = farPoint - nearPoint;

    // Rays running parallel to the plane never meet it.
    if (abs(rayDelta.y) < 1e-7)
    {
        discard;
    }

    // t is normalised over the near..far span, so rejecting outside [0, 1] also
    // clips the plane at the far plane -- no separate horizon clamp needed.
    const float t = (gridHeight - nearPoint.y) / rayDelta.y;
    if (t < 0.0 || t > 1.0)
    {
        discard;
    }

    const float3 planePoint = nearPoint + rayDelta * t;

    // --- lattice coverage ------------------------------------------------
    const float2 minorCoord = planePoint.xz / max(cellSize, 1e-4);
    const float2 majorCoord = minorCoord / max(majorEvery, 1.0);

    const float halfMinor = max(lineThickness, 0.0) * 0.5;
    const float halfMajor = max(lineThickness, 0.0) * 0.75; // majors read heavier

    const float minorAlpha = LineCoverage(minorCoord, halfMinor)
                           * DensityFade(minorCoord) * minorColor.a;
    const float majorAlpha = LineCoverage(majorCoord, halfMajor)
                           * DensityFade(majorCoord) * majorColor.a;

    // --- the two world axes ----------------------------------------------
    // Distance from the axis lines themselves, in pixels, using the same
    // derivative trick so they match the lattice thickness exactly.
    const float2 axisDerivative = max(fwidth(planePoint.xz), 1e-8);
    const float2 axisDistance   = abs(planePoint.xz) / axisDerivative;
    const float  halfAxis       = max(axisThickness, 0.0) * 0.5;

    // planePoint.z == 0 is the X axis; planePoint.x == 0 is the Z axis.
    const float axisXAlpha = saturate(halfAxis - axisDistance.y + 0.5) * axisXColor.a;
    const float axisZAlpha = saturate(halfAxis - axisDistance.x + 0.5) * axisZColor.a;

    // --- composite: minor, then major, then axes on top ------------------
    float4 accumulated = float4(0.0, 0.0, 0.0, 0.0);
    accumulated = OverPremultiplied(float4(minorColor.rgb, minorAlpha), accumulated);
    accumulated = OverPremultiplied(float4(majorColor.rgb, majorAlpha), accumulated);
    accumulated = OverPremultiplied(float4(axisXColor.rgb, axisXAlpha), accumulated);
    accumulated = OverPremultiplied(float4(axisZColor.rgb, axisZAlpha), accumulated);

    // --- distance fade toward the horizon --------------------------------
    const float viewDistance = length(planePoint - cameraPos.xyz);
    const float distanceFade = 1.0 - smoothstep(fadeStart, max(fadeEnd, fadeStart + 1e-3), viewDistance);

    float alpha = accumulated.a * distanceFade * opacity;
    if (alpha <= 0.001)
    {
        discard;
    }

    // Un-premultiply for the straight SRC_ALPHA / INV_SRC_ALPHA blend state.
    output.color = float4(accumulated.rgb / max(accumulated.a, 1e-5), alpha);

    // --- depth ------------------------------------------------------------
    // Writing the plane's own depth is what lets the hardware depth test occlude
    // the grid behind solid geometry, with no G-Buffer read at all. The PSO keeps
    // DepthWriteMask ZERO, so this value is compared and then discarded.
#if GRID_WRITE_DEPTH
    const float4 clipPosition = mul(float4(planePoint, 1.0), viewProj);
    output.depth = saturate(clipPosition.z / clipPosition.w);
#endif

    return output;
}
