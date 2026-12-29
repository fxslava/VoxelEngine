#include "cineAOData.hlsli"

[numthreads(8,8,1)]
void LinearDepth(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy>=size)) return;
    float4 p = images[sources.x].Load(int3(id.xy,0));
    float z = p.w>.5 ? max(0, mul(float4(p.xyz,1),worldToView).z) : 0;
    target[dst][id.xy] = z.xxxx;
}

// Weight the furthest covered layer most strongly. A single foreground
// fragment must not expand into a solid occluder across the entire footprint.
[numthreads(8,8,1)]
void ReduceDepth(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy>=size)) return;
    int2 p = id.xy*2;
    float4 depths;
    [unroll] for (int i=0;i<4;i++)
        depths[i] = images[sources.x].Load(int3(p+int2(i&1,i>>1),0)).r;
    float farZ = max(max(depths.x,depths.y),max(depths.z,depths.w));
    float4 w = saturate(1-(farZ-depths)/(.35*radius)) * float4(depths>0);
    float z = dot(w,depths)/max(1,dot(w,1.0.xxxx));
    target[dst][id.xy] = z.xxxx;
}

// Camera looks down positive view Z. Use the same jittered projection and
// pixel centre convention as the G-buffer, avoiding a second depth encoding.
float3 positionVS(float2 center,float z) {
    float2 ndc = center/float2(fullSize)*float2(2,-2)+float2(-1,1);
    return float3((ndc-projection.zw)/projection.xy,1)*z;
}

uint2 representative(uint2 p) {
    return min(p*scale + (scale-1)*uint2(frame&1,(frame>>1)&1), fullSize-1);
}

float depthAt(int2 p) {
    return images[sources.x].Load(int3(p,0)).r;
}

float noise(float2 p) {
    return frac(52.982 * frac(dot(p,float2(.06711056,.00583715))));
}

// Integral of projected normal dot direction times spherical area from
// the view axis to each horizon. The two sides have opposite tangents.
float integrateArc(float2 cosTheta,float nv,float nt) {
    float2 sine = sqrt(saturate(1-cosTheta*cosTheta));
    float2 angle = acos(clamp(cosTheta,-1,1));
    float2 arc = nv*sine*sine + float2(nt,-nt)*(angle-sine*cosTheta);
    return .5*(arc.x+arc.y);
}

float visibility(uint2 id) {
    int2 p = representative(id);
    float z = depthAt(p);
    if (z<=0) return 1;
    float focal = .5*fullSize.y*projection.y;
    float pixelRadius = min(192.0,radius*focal/z);
    if (pixelRadius<=1.2) return 1;
    float3 P = positionVS(p+.5,z);
    float3 V = -normalize(P);
    float3 worldNormal = 2*images[aux].Load(int3(p,0)).xyz-1;
    float3 N = normalize(mul(worldNormal,(float3x3)worldToView));
    if (dot(V,N)<0) N=-N;
    float nv = saturate(dot(N,V));
    float rotation = frac(noise(id)+frame*.618034);
    float offset = frac(noise(id.yx+17.5)+frame*.41421);
    float sum = 0, unoccluded = 0;
    [loop] for (uint s=0; s<slices; ++s) {
        float2 axis;
        sincos(3.14159265*(s+rotation)/slices, axis.y,axis.x);
        float3 T = float3(axis*float2(1,-1),0);
        T = normalize(T-dot(V,T)*V);
        float nt = dot(N,T);
        float2 tangent = float2(-nt,nt)*rsqrt(max(1e-6,nv*nv+nt*nt));
        float2 horizon = tangent;

        [loop] for (uint j=0; j<steps; ++j) {
            float t = (j+offset)/steps;
            float pixels = 1 + t*t*(pixelRadius-1);
            uint mip = min(3u,(uint)max(0,floor(log2(pixels)-2.4)));
            int2 delta = int2(round(axis*pixels));
            [unroll] for (uint side=0;side<2;++side) {
                int2 q = p + (side==0 ? delta : -delta);
                if (any(q<0) || any(q>=int2(fullSize))) continue;
                int2 cell = q >> mip;
                float sampleZ = images[NonUniformResourceIndex(sources[mip])].Load(int3(cell,0)).r;
                if (sampleZ<=0) continue;
                float2 center = min((cell+.5)*(1u<<mip), float2(fullSize)-.5);
                float3 D = positionVS(center,sampleZ) - P;
                float d2 = max(1e-12,dot(D,D));
                float fade = saturate((1-sqrt(d2)/radius)/max(.001,falloff));
                float h = dot(V,D)*rsqrt(d2);
                // Bias near-coplanar samples and ease distant samples back to
                // the receiver tangent, avoiding extra occlusion on slopes.
                float facing = dot(N,D)*rsqrt(d2);
                fade *= smoothstep(.015,.10,facing);
                horizon[side] = max(horizon[side],lerp(tangent[side],h-.02,fade));
            }
        }
        sum += integrateArc(horizon,nv,nt);
        unoccluded += integrateArc(tangent,nv,nt);
        offset = frac(offset+.75487767);
    }
    float obscured = saturate((unoccluded-sum)/max(.03,unoccluded));
    return max(.06,1-strength*obscured*smoothstep(1.2,4,pixelRadius));
}

[numthreads(8,8,1)]
void Horizon(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy>=size)) return;
    float ao = visibility(id.xy);
    target[dst][id.xy] = ao.xxxx;
}

float3 normalAt(int2 p) {
    return normalize(2*images[sources.z].Load(int3(p,0)).xyz-1);
}

// Joint bilateral denoise and reconstruction. A pixel with no matching
// representative (thin foreground, disocclusion) retains full visibility.
[numthreads(8,8,1)]
void Bilateral(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy>=size)) return;
    int2 p = id.xy;
    float z = depthAt(p);
    float value = 1;
    if (z>0) {
        float3 N = normalAt(p);
        float sum = 0, total = 0;
        float tolerance = max(.01,min(.25*radius,5*z/(fullSize.y*projection.y)));
        int2 extent = (fullSize+scale-1)/scale;
        [unroll] for (int y=-1;y<=1;++y)
        [unroll] for (int x=-1;x<=1;++x) {
            int2 cell = int2(id.xy/scale)+int2(x,y);
            if (any(cell<0) || any(cell>=extent)) continue;
            int2 q = representative(cell);
            float dz = depthAt(q);
            float2 d = float2(q-p)/scale;
            float weight = exp2(-.8*dot(d,d)-abs(z-dz)/tolerance);
            float agreement = saturate(dot(normalAt(q),N));
            weight *= dz>0 ? pow(agreement,12) : 0;
            sum += weight*images[sources.y].Load(int3(cell,0)).r;
            total += weight;
        }
        if (total>.02) value = sum/total;
    }
    target[dst][id.xy] = value.xxxx;
}
