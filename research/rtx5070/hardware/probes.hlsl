// Diagnostic kernel only. This never generates material pages.
cbuffer Slice : register(b0) { uint offset; };
StructuredBuffer<float4> data : register(t0);
RWStructuredBuffer<float4> result : register(u0);

#ifdef HALF
typedef float16_t Real;
#else
typedef float Real;
#endif

// The two source forms perform the same four independent MAD chains.
typedef vector<Real, 4> Quad;

Quad recur(Quad q, Quad k, Quad b)
{
#ifdef SCALAR
    Real x = q.x, y = q.y, z = q.z, w = q.w;
#endif
    [loop] for (uint i = 0; i < 64; ++i)
    {
        [unroll] for (uint j = 0; j < 8; ++j)
        {
#ifdef SCALAR
            x = mad(x, k.x, b.x);
            y = mad(y, k.y, b.y);
            z = mad(z, k.z, b.z);
            w = mad(w, k.w, b.w);
#else
            q = mad(q, k, b);
#endif
        }
    }
#ifdef SCALAR
    return Quad(x, y, z, w);
#else
    return q;
#endif
}

[numthreads(128, 1, 1)]
void main(uint tid : SV_DispatchThreadID)
{
    uint id = tid + offset;
#ifdef INIT
    uint4 bits = id * uint4(2654435761u, 1597334677u, 3812015801u, 2246822519u);
    result[id] = asfloat(0x3f800000u | (bits & 0x7fffffu)) - 1.0;
#elif defined(COPY)
    result[id] = data[id];
#else
    Quad q = (Quad)data[id];
    Quad k = (Quad)float4(0.9990234375, 0.998046875, 0.99609375, 0.9921875);
    Quad b = (Quad)float4(0.00048828125, 0.0009765625, 0.001953125, 0.00390625);
#ifdef SPLIT
    // Bit 5 flips every 32 lanes, bit 0 flips every lane.
    [branch] if ((tid >> SPLIT) & 1u)
        q = recur(q, k.wzyx, -b);
    else
#endif
        q = recur(q, k, b);
    result[id] = (float4)q;
#endif
}
