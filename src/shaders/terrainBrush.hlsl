#include "terrainProjection.hlsli"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);

uint sampleByte(uint index) {
    return (src.Load(index & ~3u) >> ((index & 3u)*8)) & 255u;
}
uint neighborByte(uint3 xyz,uint i,uint f,uint before) {
    uint axis=f/2;
    uint stride=axis==0?1:axis==1?1024:32;
    bool plus=(f&1)!=0;
    if(xyz[axis]!=(plus?31:0)) return sampleByte(plus?i+stride:i-stride);
    if((neighbors&(1u<<f))==0) return before;
    uint j=axis==0?xyz.z+32*xyz.y:axis==1?xyz.x+32*xyz.z:xyz.x+32*xyz.y;
    return sampleByte(5*32768+1024*f+j);
}
// Accumulate byte offsets without losing small changes to a large base.
// The transient residual follows the packed density plane.
uint accumulateOffset(uint i,uint before,float amount) {
    uint address=32768+4*i;
    float old=asfloat(src.Load(address));
    float change=clamp(old+amount,-float(before),255.-float(before));
    float shift=floor(change+.5);
    dst.Store(address,asuint(change-shift));
    return uint(float(before)+shift);
}
uint brush(uint i) {
    uint3 xyz=uint3(i%32,i/1024,(i/32)%32);
    float3 pos=origin+float3(xyz)*pitch;
    float3 delta=pos-center;
    uint before=sampleByte(i);
    float d2=dot(delta,delta);
    float alpha=1;
    [branch] if(maskSize.x!=0 || axialWarp!=0) {
        float h=dot(delta,axisN);
        d2=max(0,d2+h*h*axialWarp);
        if(maskSize.x!=0) alpha=abs(h)>depth ? 0 : alphaAt(worldMapping ? pos : delta);
    }
    [branch] if(tool==12 || tool==13) {
        float t2=saturate((1-d2*invRadiusSq)/max(1-hardness*hardness,1e-6));
        float radial=falloff==3 ? t2*t2*t2 : pow(t2,clamp(falloff,.01,16.));
        float rate=127;
        [branch] if(tool==13 && radial*alpha>0) {
            // Upwind normal motion. Uniform solid and air cannot build up
            // hidden density offsets ahead of a moving surface.
            float3 slope=0;
            [unroll] for(uint f=0;f<6;f++) {
                float step=polarity*(float(neighborByte(xyz,i,f,before))-float(before));
                slope[f/2]=max(slope[f/2],step);
            }
            rate=2*length(slope);
        }
        return accumulateOffset(i,before,polarity*rate*strength*radial*alpha);
    }
    float3 a=abs(delta);
    float t=(square!=0?max(a.x,max(a.y,a.z)):sqrt(d2))/radius;
    bool hard=hardness==1 && tool>=7 && tool<=9;
    bool outside=t>1 && (!hard || (t-1)*radius>=2*pitch);
    if(outside) {
        if(tool==2) dst.Store(32768+4*i,src.Load(32768+4*i));
        return before;
    }
    float w=strength*alpha;
    if(!hard && t>hardness) w*=pow(saturate((1-t)/(1-hardness)),clamp(falloff,.01,16.));
    float result=float(before);
    if(tool==2) {
        uint sum=2*before;
        [unroll] for(uint f=0;f<6;f++) sum+=neighborByte(xyz,i,f,before);
        return accumulateOffset(i,before,polarity*(float(sum)*.125-float(before))*w);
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
    return uint(clamp(lerp(float(before),result,w)+.5,0.,255.));
}
// One lane owns the entire word. No read/modify/write races between dabs.
[numthreads(256,1,1)]
void terrain_voxel_brush(uint3 id : SV_DispatchThreadID) {
    uint base=id.x*4;
    uint word=0;
    [loop] for(uint j=0;j<4;j++) word|=brush(base+j)<<(8*j);
    dst.Store(base,word);
}
