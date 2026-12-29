cbuffer PushConstants : register(b0)
{
    uint cursorPad0;
    uint cursorPad1;
    uint cursorPad2;
    uint cursorPad3;
};

cbuffer CursorBoxData : register(b1)
{
    float4x4 viewProj;

    float4 boxMin;
    float4 boxMax;
    float4 boxColor;

    float4 boxParams;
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

float3 CornerOf(uint index)
{
    return float3((index & 1) ? boxMax.x : boxMin.x,
                  (index & 2) ? boxMax.y : boxMin.y,
                  (index & 4) ? boxMax.z : boxMin.z);
}

VSOutput VSMain(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    VSOutput output;

    // Instance 0 is a wide dark stroke under instance 1's bright thin one, so an edge
    // stays readable against both lit rock and an unlit void.
    const bool  outline   = (instanceID == 0);
    const float halfWidth = boxParams.x + (outline ? 1.0 : 0.0);
    output.color = outline ? float4(0.0, 0.0, 0.0, 0.75) : boxColor;

    const uint edge   = vertexID / 6;
    const uint corner = vertexID % 6;

    float4 a = mul(float4(CornerOf(kEdgeA[edge]), 1.0), viewProj);
    float4 b = mul(float4(CornerOf(kEdgeB[edge]), 1.0), viewProj);

    if (a.w < kMinW && b.w < kMinW)
    {
        // Wholly behind the eye. Collapse to one point off screen; a zero-area triangle
        // rasterizes nothing.
        output.position = float4(2.0, 2.0, 2.0, 1.0);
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

float4 PSMain(VSOutput input) : SV_Target0
{
    return input.color;
}
