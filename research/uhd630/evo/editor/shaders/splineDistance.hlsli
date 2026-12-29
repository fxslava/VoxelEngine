// Both kernels read the same stackless BVH and transported chord records.
// All byte addresses below are relative to the beginning of the payload.
#ifdef __CUDACC__
#define SW_FN __device__ __forceinline__
#define SW_BASE const uint8_t*
#define SW_F(i) (*reinterpret_cast<const float*>(data+(i)))
#define SW_U(i) (*reinterpret_cast<const uint32_t*>(data+(i)))
#define SW_MIN fminf
#define SW_MAX fmaxf
#define SW_ABS fabsf
#define SW_SQRT sqrtf
#define SW_LOOP
#else
#define SW_FN
#define SW_BASE uint
#define SW_F(i) asfloat(source.Load(data+(i)))
#define SW_U(i) source.Load(data+(i))
#define SW_MIN min
#define SW_MAX max
#define SW_ABS abs
#define SW_SQRT sqrt
#define SW_LOOP [loop]
#endif

SW_FN float swClamp(float x,float hi) { return SW_MAX(0.f,SW_MIN(x,hi)); }
SW_FN float swMix(float a,float b,float t) { return a+t*(b-a); }
SW_FN float swNorm(float a,float b) { return SW_SQRT(a*a+b*b); }
SW_FN float swProject(SW_BASE data,uint a,float x,float y,float z,float t) {
    float u=swMix(SW_F(a),SW_F(a+32),t);
    float v=swMix(SW_F(a+4),SW_F(a+36),t);
    float w=swMix(SW_F(a+8),SW_F(a+40),t);
    float n=SW_SQRT(u*u+v*v+w*w);
    return n>1e-6f ? (x*u+y*v+z*w)/n : z;
}
SW_FN float swPlane(SW_BASE data,uint a,float x,float y,float z) {
    return (x-SW_F(a))*SW_F(a+16)+(y-SW_F(a+4))*SW_F(a+20)+(z-SW_F(a+8))*SW_F(a+24);
}
SW_FN float swSlice(SW_BASE data,uint base,float x,float y) {
    float u=swClamp(x*128.f+128.f,256.f),v=swClamp(y*128.f+128.f,256.f);
    uint i=u>=256.f ? 255u : (uint)u, j=v>=256.f ? 255u : (uint)v;
    uint a=base+(i+j*257)*4;
    return swMix(swMix(SW_F(a),SW_F(a+4),u-i),swMix(SW_F(a+1028),SW_F(a+1032),u-i),v-j)
           +swNorm(SW_MAX(0.f,SW_ABS(x)-1.f),SW_MAX(0.f,SW_ABS(y)-1.f));
}
SW_FN float sweepField(SW_BASE data,uint count,uint kind,float radius,float ratio,
                       float offsetX,float offsetY,float band,float px,float py,float pz) {
    uint startAddress=count*32;
    uint endAddress=startAddress+((count+1)/2)*128;
    float best=1e9f;
    SW_LOOP for (uint i=0;i<count;) {
        uint node=i*32;
        float reach=SW_MAX(0.f,SW_MIN(band,best));
        if (px<SW_F(node)-reach || py<SW_F(node+4)-reach || pz<SW_F(node+8)-reach ||
            px>SW_F(node+16)+reach || py>SW_F(node+20)+reach || pz>SW_F(node+24)+reach) {
            // Even a stale or truncated node must never spin a GPU wave.
            uint escapeIndex=SW_U(node+12);
            if (escapeIndex<=i) break;
            i=escapeIndex;
            continue;
        }
        ++i;
        uint index=SW_U(node+28);
        if (index>=(count+1)/2) continue; // includes internal-node sentinel
        uint a=startAddress+index*128;
        float len=SW_F(a+12);
        float z=swPlane(data,a,px,py,pz), t=swClamp(z*SW_F(a+28),1.f);
        float along=swClamp(z,len);
        float qx=px-SW_F(a)-along*SW_F(a+16);
        float qy=py-SW_F(a+4)-along*SW_F(a+20);
        float qz=pz-SW_F(a+8)-along*SW_F(a+24);
        float x=swProject(data,a+32,qx,qy,qz,t)-offsetX;
        float y=swProject(data,a+48,qx,qy,qz,t)-offsetY;
        float w=swMix(SW_F(a+44),SW_F(a+76),t),h=swMix(SW_F(a+60),SW_F(a+92),t);
        float dx=SW_ABS(x)-w,dy=SW_ABS(y)-h;
        float d=SW_MAX(dx,dy);
        if (kind<=1 || (kind==5 && y>0))
            d=SW_MAX(d,(swNorm(x/w,y/h)-1)*SW_MIN(w,h));
        else if (kind==3) {
            float r=swClamp(radius,SW_MIN(w,h));
            d=SW_MIN(d+r,0.f)+swNorm(SW_MAX(dx+r,0.f),SW_MAX(dy+r,0.f))-r;
        } else if (kind==4) {
            float k=w*(1-swClamp(ratio,1.f));
            d=SW_MAX(d,(dx+k*swClamp(y/(2*h)+.5f,1.f))/SW_SQRT(1+k*k/(4*h*h)));
        }
        if (kind==7) d=SW_MAX(swNorm(x,y)-1.42f*SW_MAX(w,h),
                               swSlice(data,endAddress,x/w,y/h)*SW_MIN(w,h));
        else d=SW_MAX(d,swNorm(x,y)-swNorm(w,h));
        float axial=SW_MAX(-z,z-len);
        if (axial>0) d+=SW_SQRT(x*x+y*y+axial*axial)-swNorm(x,y);
        if (SW_U(a+108)) d=SW_MAX(d,-swPlane(data,startAddress,px,py,pz));
        if (SW_U(a+124)) d=SW_MAX(d,swPlane(data,endAddress-128,px,py,pz)-SW_F(endAddress-116));
        best=SW_MIN(d,best);
    }
    return best;
}
#undef SW_FN
#undef SW_BASE
#undef SW_F
#undef SW_U
#undef SW_MIN
#undef SW_MAX
#undef SW_ABS
#undef SW_SQRT
#undef SW_LOOP
