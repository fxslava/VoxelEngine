#include "common.hlsli"
#include "w6Lighting.hlsli"
#include "probeGrid.hlsli"
#include "sun.hlsli"

// Reduce classification without reading back irradiance or waiting on the CPU.
groupshared uint accepted;
[numthreads(64,1,1)]
void Count(uint3 group:SV_GroupID,uint i:SV_GroupIndex) {
    uint offset=group.x*32;
    uint slot=RawBuffers[pages].Load(offset+12);
    if(i==0) accepted=0;
    GroupMemoryBarrierWithGroupSync();
    bool published=false;
    if(slot) {
        uint3 m=RawBuffers[pages].Load3(offset+16);
        if(m[i>>5]&(1u<<(i&31))) {
            uint2 info=RawBuffers[atlas].Load2(((slot-1)*64+i)*256+208);
            published=info.x==m.z && info.y!=0;
            if(published) InterlockedAdd(accepted,1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
#ifdef PROBE_LOOKUP
    // Fold publication, generation and validity checks into the classification
    // already performed once per probe. Preserve signed tags on wrapped pages.
    uint4 record=0;
    if(published) record=uint4(RawBuffers[pages].Load3(offset),((slot-1)*64+i)*256+1);
    RWRawBuffers[vbIdx].Store4(8192+(group.x*64+i)*16,record);
#endif
    if(i==0) RWRawBuffers[vbIdx].Store(group.x*4,slot?accepted+((64-accepted)<<16):0);
}

// One group per probe. Each lane integrates a single geometric ray.
// RGB stores diffuse radiance and A stores a separate sky visibility term.
groupshared float4 incident[64];
groupshared float3 directions[64];
groupshared float ranges[64];
groupshared uint backCount, knownCount;
groupshared float3 origin;
groupshared uint2 previous;

float3 relocate(float3 p,float step) {
    uint bits=surface(coord(p));
    if(!bits)return p;
    float3 n=cellNormal(bits);
    float h=(float(bits>>24)-128)/127;
    float distance=dot(cellCenter(coord(p))-p,n)+volume.w*(h+.80);
    return p+n*clamp(distance,0,.45*step);
}
float3 bounce(float3 p,float3 n) {
    float3 base=.5, emission=0;
    [branch] if(any(fixture.xyz)) base=fixtureColor(p);
    else if(w6Enabled!=0) {
        bool missing;
        float level;
        W6Material m=w6Resolve(p,missing,level);
        base=m.color.rgb*(w6Enabled==2?1:1-m.masks.x);
        emission=w6Enabled==2?0:m.light.rgb;
    }
    uint tile;
    bool lunar=environment[0].y>0;
    float cosine=saturate(dot(n,shadowDirection()));
    float3 reflected=0;
    [branch] if(cosine>0) {
        float shadow=sunVisibility(p,n,min(pcf,1u),tile);
        float3 source=lunar ? environment[2].rgb : lightColor.rgb;
        float power=lunar ? environment[2].w*environment[7].x : lightDir.w;
        reflected=base*source*(.96/3.14159265)*cosine*shadow*power;
    }
    // A surface hit with exterior evidence reflects a hemisphere of sky
    // through its own albedo. Miss visibility remains separate in alpha.
    [branch] if(environment[0].z>0 && environment[0].w>0) {
        float3 receiver=p+n*(volume.w*.55);
        float open=exteriorColumn(receiver);
        [branch] if(environment[0].z>1 && open>0)
            open=min(open,skyExposure(receiver));
        float hemisphere=saturate(.5+.5*n.y);
        reflected+=.96*base*sky.rgb*sky.w*(open*hemisphere*environment[0].w);
    }
    return emission+reflected;
}
// Amanatides-Woo cell traversal. No density value is used as a step length.
float4 incoming(float3 p,float3 d,out float lengthHit) {
    float3 q=(p-volume.xyz)/volume.w;
    int3 c=int3(floor(q));
    int3 delta=int3(sign(d));
    float3 dt=rcp(max(abs(d),1e-6));
    float3 t=lerp(frac(q),1-frac(q),float3(d>0))*dt;
    float start=0;
    lengthHit=captureGrid*volume.w;
    [loop] for(uint j=0;j<320 && inside(c);++j) {
        uint bits=surface(c);
        float end=min(t.x,min(t.y,t.z));
        if(bits) {
            float3 n=cellNormal(bits);
            float3 center=cellCenter(c);
            float3 hit=center+n*volume.w*((float(bits>>24)-128)/127);
            float cosine=dot(d,n);
            float distance=dot(hit-p,n)/(abs(cosine)>.001 ? cosine : .001);
            lengthHit=clamp(distance,start*volume.w,end*volume.w);
            InterlockedAdd(knownCount,1);
            if(cosine>0) {
                InterlockedAdd(backCount,1);
                return 0;
            }
            return float4(bounce(hit,n),0);
        }
        uint k=t.x==end?0:(t.y==end?1:2);
        start=end;
        c[k]+=delta[k];
        t[k]+=dt[k];
    }
    // Never use a missing surface as an automatic sky hit. Require positive
    // exterior evidence below the ray, inside the captured column footprint.
    if(d.y>0) {
        float3 w=q+d*max(0,start-.1);
        uint2 column=uint2(clamp(w.xz,0,float(captureGrid-1)));
        uint top=RawBuffers[cells].Load(columnOffset(column));
        if(top!=0 && w.y>(float(top)-32768)/8+.5) {
            InterlockedAdd(knownCount,1);
            return float4(0,0,0,1);
        }
    }
    return 0;
}

[numthreads(64,1,1)]
void Trace(uint3 group:SV_GroupID,uint i:SV_GroupIndex) {
    float4 job=asfloat(RawBuffers[jobs].Load4(group.x*32));
    uint4 task=RawBuffers[jobs].Load4(group.x*32+16);
    uint address=task.x*256;
    if(i==0) {
        origin=relocate(job.xyz,job.w);
        previous=0;
        if(!task.y) previous=RWRawBuffers[atlas].Load2(address+208);
        knownCount=backCount=0;
    }
    GroupMemoryBarrierWithGroupSync();
    // Fibonacci sphere with an evolving azimuth for temporal supersampling.
    float y=(i+.5)/32-1;
    float a=2.39996323*i+6.2831853*frac(lightingFrame*.618034+frac(task.x*.754877));
    float r=sqrt(1-y*y);
    float3 d=float3(r*cos(a),y,r*sin(a));
    directions[i]=d;
    float distance;
    incident[i]=incoming(origin,d,distance);
    ranges[i]=distance;
    GroupMemoryBarrierWithGroupSync();

    bool valid=knownCount>=8 && backCount*3<knownCount && surface(coord(origin))==0;
    // Each group owns a distinct slot. Skip old values for new generations.
    float alpha=0;
    if(!task.y && valid) {
        if(previous.x==task.z && previous.y!=0) alpha=history;
    }
    if(i<6) {
        float4 sum=0;
        float3 axis=axisDir(i);
        [loop] for(uint j=0;j<64;j++)
            sum+=incident[j]*saturate(dot(axis,directions[j]));
        float4 value=sum*(4.0/64); // cosine integral divided by pi
        uint dst=address+i*16;
        if(alpha>0) {
            // Geometry revisions can precede their replacement mesh by several
            // frames. Bound lag on large innovations, including a sealed shaft.
            float4 old=asfloat(RWRawBuffers[atlas].Load4(dst));
            float peak=max(old.r,max(old.g,old.b));
            float fresh=max(value.r,max(value.g,value.b));
            float change=abs(peak-fresh)/max(.02,max(peak,fresh));
            float retention=alpha*(1-smoothstep(.55,.98,change));
            value.rgb=lerp(value.rgb,old.rgb,retention);
            value.a=lerp(value.a,old.a,alpha*(1-smoothstep(.25,.7,abs(value.a-old.a))));
        }
        RWRawBuffers[atlas].Store4(dst,asuint(value));
    }
    if(i<24) {
        float2 m=0;
        uint count=0;
        [loop] for(uint j=0;j<64;j++) if(visBin(directions[j])==i) {
            float t=min(ranges[j]/job.w,8);
            m+=float2(t,t*t);
            count++;
        }
        m/=max(1u,count);
        RWRawBuffers[atlas].Store(address+96+4*i,f32tof16(m.x)|(f32tof16(m.y)<<16));
    }
    if(i==0) {
        RWRawBuffers[atlas].Store4(address+192,asuint(float4(origin,job.w)));
        RWRawBuffers[atlas].Store4(address+208,uint4(task.z,valid,lightingFrame,knownCount));
    }
}
