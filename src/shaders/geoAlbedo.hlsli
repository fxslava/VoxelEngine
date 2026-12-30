// All samples come from the same fenced snapshot as geological assignments.
// Accumulate premultiplied across sparse holes, then recover straight RGB.
float4 layerRGBA(uint packed) {
    return float4(uint4(packed,packed>>8,packed>>16,packed>>24)&255u)/255.;
}
float4 layerField(uint tail,uint offset,float3 world) {
    uint header=tail+4*offset;
    float4 grid=asfloat(Fields.Load4(header));
    uint2 info=Fields.Load2(header+16);
    float4 fallback=asfloat(Fields.Load4(header+32));
    float3 cell=(world-grid.xyz)/grid.w-(info.y?.5:0.);
    int3 base=int3(floor(cell));
    float3 f=frac(cell);
    float4 value=0.;
    [loop] for(uint j=0;j<(info.y?8u:1u);++j) {
        int3 d=int3(j&1,(j>>1)&1,j>>2);
        int3 q=base+d;
        uint page=geoFind(q>>2,info.x,header+48);
        float4 v=fallback;
        if(page) {
            uint3 t=asuint(q)&3;
            v=layerRGBA(Fields.Load(tail+4*(page+t.x+4*t.z+16*t.y)));
        }
        float3 w=lerp(1.-f,f,float3(d));
        value+=float4(v.rgb*v.a,v.a)*(info.y?w.x*w.y*w.z:1.);
    }
    return value;
}
float4 layerSurface(uint header,float3 p,float reach,float falloff) {
    float3 grid=asfloat(Fields.Load3(header));
    uint2 dims=Fields.Load2(header+12);
    float2 cell=(p.xz-grid.xy)/grid.z-.5;
    float2 f=frac(cell);
    float4 sum=0.;
    float h=0.;
    [loop] for(int i=0;i<4;i++) {
        int2 d=int2(i&1,i>>1);
        int2 q=int2(floor(cell))+d;
        if(any(uint2(q)>=dims)) continue;
        uint2 tap=Fields.Load2(header+32+8*(q.x+dims.x*q.y));
        float4 c=layerRGBA(tap.x);
        float2 w=lerp(1.-f,f,float2(d));
        float a=w.x*w.y*c.a;
        sum+=float4(c.rgb,1.)*a;
        h+=asfloat(tap.y)*a;
    }
    float dy=abs(p.y-h/max(sum.a,1.e-6));
    return sum*(1.-smoothstep(reach*(1.-falloff),reach+.0001,dy));
}
float3 terrainColor(float3 albedo,float3 p) {
    uint tail=4*Fields.Load(64);
    uint address=Fields.Load(tail+12);
    [branch] if(!address) return albedo;
    uint head=tail+4*address;
    uint2 header=Fields.Load2(head);
    uint n=min(8u,Fields.Load(tail));
    float4 lanes=geoFieldWeights(p);
    float3 reference=0.;
    float mass=0.;
    float fractions[9];
    [loop] for(uint j=0;j<=n;j++) {
        uint index=j==n?0:j+1;
        float amount;
        if(j==n) amount=max(0.,1.-mass);
        else amount=geoContribution(tail,tail+16+128*index,p,lanes);
        mass+=amount;
        fractions[index]=amount;
        reference+=amount*asfloat(Fields.Load3(head+16+16*index));
    }
    reference=max(.005,reference/max(1.,mass));
    const float3 luma=float3(.2126,.7152,.0722);
    [loop] for(uint i=0;i<min(header.x,8u);++i) {
        uint row=head+16+16*(n+1)+64*i;
        uint4 source=Fields.Load4(row);
        float4 strength=asfloat(Fields.Load4(row+16));
        uint4 settings=Fields.Load4(row+32);
        float opacity=strength.x;
        if(settings.z) {
            float selected=0.;
            [loop] for(uint k=0;k<=n;k++)
                if(settings.y&(1u<<k)) selected+=fractions[k];
            selected=saturate(selected/max(1.,mass));
            opacity*=settings.w ? 1.-selected : selected;
        }
        if(source.y) {
            float mask=geoMask(tail,source.y,source.z,p);
            opacity*=Fields.Load(row+48)?1.-mask:mask;
        }
        if(opacity<=0.) continue;
        uint surface=tail+4*header.y;
        float4 c=0.;
        float spacing=source.x ? asfloat(Fields.Load(tail+4*source.x+12)) : asfloat(Fields.Load(surface+8));
        uint taps=source.w==4?5:1;
        [loop] for(uint t=0;t<taps;t++) {
            float3 q=p+float3(int(t==1)-int(t==2),0,int(t==3)-int(t==4))*spacing*2.;
            [branch] if(source.x) c+=layerField(tail,source.x,q);
            else c+=layerSurface(surface,q,strength.w,asfloat(settings.x));
        }
        if(c.a<=0.) continue;
        float3 rgb=c.rgb/c.a;
        float3 target=rgb;
        if(source.w==0) target=albedo*rgb;
        if(source.w==1) target=lerp(2.*albedo*rgb,1.-2.*(1.-albedo)*(1.-rgb),step(.5,albedo));
        // Correct only the residual relative to this calibrated mixture.
        if(source.w==4) target=albedo*clamp(rgb/reference,.2,5.);
        float oldY=dot(albedo,luma),newY=dot(target,luma);
        float3 chroma=lerp(albedo-oldY,target-newY,strength.y);
        float light=lerp(oldY,newY,source.w==2?0.:strength.z);
        albedo=lerp(albedo,saturate(chroma+light),saturate(opacity*c.a/taps));
    }
    return albedo;
}
