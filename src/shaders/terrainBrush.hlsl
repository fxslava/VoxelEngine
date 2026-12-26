// Values in this buffer are bound with SetComputeRoot32BitConstants.
cbuffer Brush : register(b0) {
    float3 origin; float pitch;
    float3 center; float radius;
    float strength,hardness,falloff,reference;
    float frequency,polarity; uint tool,square;
    uint neighbors; float bottom;
};
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);

uint sampleByte(uint index) {
    return (src.Load(index & ~3u) >> ((index & 3u)*8)) & 255u;
}
uint brush(uint i) {
    uint3 xyz=uint3(i%32,i/1024,(i/32)%32);
    float3 pos=origin+float3(xyz)*pitch;
    float3 delta=pos-center;
    float3 a=abs(delta);
    float t=(square!=0?max(a.x,max(a.y,a.z)):length(delta))/radius;
    uint before=sampleByte(i);
    bool hard=hardness==1 && tool>=7 && tool<=9;
    bool outside=t>1 && (!hard || (t-1)*radius>=2*pitch);
    float w=strength;
    if(!hard && t>hardness) w*=pow(saturate((1-t)/(1-hardness)),clamp(falloff,.01,16.));
    float result=float(before);
    if(tool==2) {
        uint sum=2*before;
        [unroll] for(int f=0;f<6;f++) {
            uint axis=f/2;
            uint stride=axis==0?1:axis==1?1024:32;
            bool plus=(f&1)!=0;
            if(xyz[axis]!=(plus?31:0))
                sum+=sampleByte(plus?i+stride:i-stride);
            else if((neighbors&(1u<<f))!=0)
                sum+=sampleByte(32768*(f+1)+(plus?i-31*stride:i+31*stride));
            else sum+=before;
        }
        result+=polarity*(float((sum+4)/8)-float(before));
    } else if(tool==3) {
        result+=polarity*(floor(clamp(127.5-(pos.y-reference)/(2*pitch)*127.,0.,255.))-float(before));
    } else if(tool==10 || tool==11) {
        if(before>0 && before<254) result+=polarity*(tool==10?64.:-64.);
    } else if(tool==5) {
        result+=polarity*96*sin(pos.x*frequency+sin(pos.z*frequency))*cos(pos.y*frequency-.37*pos.z*frequency);
    } else if(tool>=7 && tool<=9) {
        float d=(t-1)*radius;
        if(tool==7) {
            float3 c=cos(6*delta/radius);
            d+=radius*.24*(1-c.x*c.y*c.z);
        }
        float b=clamp(127.-d*63.5/pitch,0.,254.);
        result=((tool==9)!=(polarity<0))?min(result,254.-b):max(result,b);
    }
    return outside?before:uint(clamp(lerp(float(before),result,w)+.5,0.,255.));
}
// One lane owns the entire word. No read/modify/write races between dabs.
[numthreads(256,1,1)]
void terrain_voxel_brush(uint3 id : SV_DispatchThreadID) {
    uint base=id.x*4;
    uint word=0;
    [loop] for(uint j=0;j<4;j++) word|=brush(base+j)<<(8*j);
    dst.Store(base,word);
}
