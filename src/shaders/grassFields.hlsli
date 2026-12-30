// Sparse, scene-local edits over the immutable Mountain sources. Addresses are
// byte offsets into a fenced upload generation shared between distribution and tint.
ByteAddressBuffer fieldEdits : register(t13);
float ruleAlignment(uint address,float fallback) {
    float value=asfloat(fieldEdits.Load(address+140));
    return value<0 ? fallback : value;
}
float4 correctionTap(FieldInfo info,int3 c,float4 neutral) {
    int3 k=c>>2;
    uint h=(uint(k.x)*73856093u ^ uint(k.y)*19349663u ^ uint(k.z)*83492791u)&(info.buckets-1);
    [loop] for(uint i=0;i<info.buckets;++i) {
        uint4 row=fieldEdits.Load4(info.offset+h*16);
        if(!row.w) break;
        if(all(asint(row.xyz)==k)) {
            int3 t=c&3;
            uint rgba=fieldEdits.Load(row.w+4*(t.x+4*t.z+16*t.y));
            return float4((rgba>>uint4(0,8,16,24))&255u)/255.f;
        }
        h=(h+1)&(info.buckets-1);
    }
    return neutral;
}
float4 correction(FieldInfo info,float3 pos,float4 neutral) {
    float3 cell=(pos-info.origin)/info.pitch;
    if(!info.linearFilter) return correctionTap(info,int3(floor(cell)),neutral);
    cell-=.5f;
    float3 f=frac(cell);
    float4 result=0;
    [loop] for(int i=0;i<8;++i) {
        int3 d=int3(i&1,(i>>1)&1,i>>2);
        float3 w=lerp(1-f,f,float3(d));
        result+=correctionTap(info,int3(floor(cell))+d,neutral)*w.x*w.y*w.z;
    }
    return result;
}
