// BATCHED WORLD-SPACE DEBUG BOXES.
//
// The same screen-space edge stroking cursor_box.hlsl does, instanced over an array so a
// whole clipmap -- eleven nested windows and every populated cell in them -- can be on
// screen at once. Two entry points share one box array: VSWire strokes twelve edges,
// VSSolid fills six faces, and which boxes each draws is a range rather than a second
// upload.

cbuffer PushConstants : register(b0)
{
    uint debugPad0;
    uint debugPad1;
    uint debugPad2;
    uint debugPad3;
};

#define MAX_DEBUG_BOXES 1024

cbuffer DebugBoxData : register(b1)
{
    float4x4 viewProj;

    // x = half stroke width in pixels, y/z = viewport size.
    float4 boxParams;

    // x = wireframe count (from box 0), y = solid count (from box `x`).
    float4 boxCounts;

    // Three float4s per box: min.xyz, max.xyz, rgba.
    float4 boxes[MAX_DEBUG_BOXES * 3];
};

struct VSOutput
{
    float4 position : SV_POSITION;
    float4 color    : COLOR0;
};

// Everything in front of this has a usable w. A vertex behind the eye divides to a point
// mirrored through the origin, which is what draws a box as a star.
static const float kMinW = 1e-3;

static const uint kEdgeA[12] = { 0, 2, 4, 6, 0, 1, 4, 5, 0, 1, 2, 3 };
static const uint kEdgeB[12] = { 1, 3, 5, 7, 2, 3, 6, 7, 4, 5, 6, 7 };

// Two triangles per edge: which endpoint each of the six vertices belongs to, and which
// side of the line it is pushed to.
static const uint  kEndpoint[6] = { 0, 1, 1, 0, 1, 0 };
static const float kSide[6]     = { -1.0, -1.0, 1.0, -1.0, 1.0, 1.0 };

float3 BoxMin(uint box)   { return boxes[box * 3 + 0].xyz; }
float3 BoxMax(uint box)   { return boxes[box * 3 + 1].xyz; }
float4 BoxColor(uint box) { return boxes[box * 3 + 2]; }

float3 CornerOf(uint box, uint index)
{
    const float3 lo = BoxMin(box);
    const float3 hi = BoxMax(box);
    return float3((index & 1) ? hi.x : lo.x,
                  (index & 2) ? hi.y : lo.y,
                  (index & 4) ? hi.z : lo.z);
}

float4 OffScreen()
{
    // A single point off screen: the three vertices of the triangle collapse onto it and a
    // zero-area triangle rasterizes nothing.
    return float4(2.0, 2.0, 2.0, 1.0);
}

// ---- wireframe -------------------------------------------------------------------
//
// 72 vertices per box (12 edges x 6), two instances per box: instance 2n is a wide dark
// under-stroke, 2n+1 the bright stroke on top of it, so an edge stays readable against
// both lit rock and an unlit void.

VSOutput VSWire(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    VSOutput output;

    const uint box = instanceID >> 1;
    if (box >= (uint)boxCounts.x)
    {
        output.position = OffScreen();
        output.color    = float4(0.0, 0.0, 0.0, 0.0);
        return output;
    }

    const bool  outline   = ((instanceID & 1) == 0);
    const float halfWidth = boxParams.x + (outline ? 1.0 : 0.0);

    const float4 tint = BoxColor(box);
    output.color = outline ? float4(0.0, 0.0, 0.0, 0.75 * tint.a) : tint;

    const uint edge   = vertexID / 6;
    const uint corner = vertexID % 6;

    float4 a = mul(float4(CornerOf(box, kEdgeA[edge]), 1.0), viewProj);
    float4 b = mul(float4(CornerOf(box, kEdgeB[edge]), 1.0), viewProj);

    if (a.w < kMinW && b.w < kMinW)
    {
        output.position = OffScreen();
        return output;
    }

    // Both the transform and w are linear along a segment, so the crossing is an exact
    // lerp rather than a search.
    if (a.w < kMinW) a = lerp(a, b, (kMinW - a.w) / (b.w - a.w));
    if (b.w < kMinW) b = lerp(b, a, (kMinW - b.w) / (a.w - b.w));

    const float2 ndcA = a.xy / a.w;
    const float2 ndcB = b.xy / b.w;

    const float2 viewport = max(boxParams.yz, float2(1.0, 1.0));

    // Perpendicular in PIXELS, then back to NDC, so a stroke is the same width wherever
    // the edge is and however the viewport is shaped.
    const float2 pixelDelta = (ndcB - ndcA) * viewport * 0.5;
    const float  length2    = dot(pixelDelta, pixelDelta);

    float2 offset = float2(0.0, 0.0);
    if (length2 > 1e-12)
    {
        const float2 direction = pixelDelta * rsqrt(length2);
        offset = float2(-direction.y, direction.x) * halfWidth * 2.0 / viewport;
    }

    const float4 chosen = (kEndpoint[corner] == 0) ? a : b;

    // Emitted with the endpoint's own w so the hardware still divides: z/w is then the
    // depth of the LINE at that pixel, which is what the depth test needs to be true.
    const float2 ndc = chosen.xy / chosen.w + offset * kSide[corner];

    output.position = float4(ndc * chosen.w, chosen.z, chosen.w);
    return output;
}

// ---- solid ------------------------------------------------------------------------
//
// 36 vertices per box, one instance each, starting at box `boxCounts.x`. No index buffer
// and no vertex buffer: the corner index is arithmetic on SV_VertexID, the same way the
// wireframe's is.

// Six faces, two triangles each, wound counter-clockwise seen from outside. The values are
// corner indices into CornerOf's x=1 / y=2 / z=4 bit layout.
static const uint kFace[36] = {
    0, 2, 3,  0, 3, 1,      // -z
    4, 5, 7,  4, 7, 6,      // +z
    0, 1, 5,  0, 5, 4,      // -y
    2, 6, 7,  2, 7, 3,      // +y
    0, 4, 6,  0, 6, 2,      // -x
    1, 3, 7,  1, 7, 5       // +x
};

VSOutput VSSolid(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    VSOutput output;

    const uint box = (uint)boxCounts.x + instanceID;
    if (instanceID >= (uint)boxCounts.y || box >= MAX_DEBUG_BOXES)
    {
        output.position = OffScreen();
        output.color    = float4(0.0, 0.0, 0.0, 0.0);
        return output;
    }

    const float4 world = float4(CornerOf(box, kFace[vertexID]), 1.0);
    const float4 clip  = mul(world, viewProj);

    // Behind the eye. No lerp to do here -- a face is not a segment -- so the triangle is
    // dropped rather than mirrored across the screen.
    if (clip.w < kMinW)
    {
        output.position = OffScreen();
        output.color    = float4(0.0, 0.0, 0.0, 0.0);
        return output;
    }

    output.position = clip;
    output.color    = BoxColor(box);
    return output;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    return input.color;
}
