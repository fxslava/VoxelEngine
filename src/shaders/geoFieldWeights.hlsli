uint geoFind(int3 key,uint mask,uint directory) {
    // Byte offsets address 16-byte entries in a power-of-two table.
    // Reject malformed masks before the inclusive probe counter can wrap.
    if(mask>=0x0fffffffu || (mask&(mask+1u))!=0) return 0;
    uint3 b=asuint(key);
    uint index=(b.x*73856093u^b.y*19349663u^b.z*83492791u)&mask;
    [loop] for(uint j=0;j<=mask;j++) {
        uint4 row=Fields.Load4(directory+16*index);
        if(!row.w || all(row.xyz==b)) return row.w;
        index=(index+1)&mask;
    }
    return 0;
}
float4 geoFieldWeights(float3 world) {
    uint mask=Fields.Load(0),mode=Fields.Load(12);
    if(mode) return float4(mode==2,mode==3,mode==4,mode==5);
    if(!mask) return 0;
    float4 grid=asfloat(Fields.Load4(48));
    float3 p=(world-grid.xyz)/grid.w-.5;
    int3 base=int3(floor(p));
    float3 f=frac(p);
    uint first=geoFind(base>>2,mask,80);
    if(!first && all((base>>2)==((base+1)>>2))) return 0;
    float4 v=0;
    [loop] for(uint i=0;i<8;i++) {
        int3 d=int3(i&1,(i>>1)&1,i>>2);
        int3 q=base+d;
        uint page=first;
        [branch] if(any((q>>2)!=(base>>2))) page=geoFind(q>>2,mask,80);
        if(page) {
            uint3 t=asuint(q)&3;
            uint a=Fields.Load(4*(page+t.x+4*t.z+16*t.y));
            float3 k=lerp(1-f,f,float3(d));
            v+=float4(uint4(a,a>>8,a>>16,a>>24)&255)*(k.x*k.y*k.z/255.);
        }
    }
    v*=asfloat(Fields.Load4(32));
#ifdef GEO_AUTHORED
    return v;
#else
    return v/max(1.,dot(v,1.));
#endif
}
