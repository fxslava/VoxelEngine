// The volume records observed surfaces only. A hole in it is unknown.
// The extra XZ plane is an upward-facing exterior witness for sky rays.
uint cellOffset(uint3 c) { return (c.x+captureGrid*(c.y+captureGrid*c.z))*4; }
uint columnOffset(uint2 c) { return (captureGrid*captureGrid*captureGrid+c.x+captureGrid*c.y)*4; }
float3 cellNormal(uint b) {
    return normalize(float3(uint3(b,b>>8,b>>16)&255u)/127.5-1);
}
float3 cellCenter(int3 c) { return volume.xyz+(float3(c)+.5)*volume.w; }
int3 coord(float3 p) { return int3(floor((p-volume.xyz)/volume.w)); }
bool inside(int3 c) { return all(uint3(c)<captureGrid); }
uint surface(int3 c) {
    if(!inside(c)) return 0;
    return RawBuffers[cells].Load(cellOffset(c));
}
float3 axisDir(uint i) {
    return float3((i>>1)==0,(i>>1)==1,(i>>1)==2)*((i&1)?-1:1);
}
uint visBin(float3 d) {
    float3 a=abs(d);
    uint k=a.x>=max(a.y,a.z)?0:(a.y>=a.z?1:2);
    return 8*k+4*uint(d[k]<0)+2*uint(d[(k+1)%3]<0)+uint(d[(k+2)%3]<0);
}

float skyExposure(float3 p) {
    float3 q=(p-volume.xyz)/volume.w;
    float2 footprint=q.xz-.5;
    float2 f=frac(footprint);
    float result=0;
    [unroll] for(int i=0;i<4;i++) {
        int2 delta=int2(i&1,i>>1);
        int2 c=int2(floor(footprint))+delta;
        if(all(uint2(c)<captureGrid)) {
            uint top=RawBuffers[cells].Load(columnOffset(c));
            float2 weight=lerp(1-f,f,float2(delta));
            if(top) result+=weight.x*weight.y*smoothstep(-.2,.35,q.y-(float(top)-32768)/8);
        }
    }
    return result;
}

// Opaque overhangs and unknown columns reject sky. Filtering is always
// gated by the receiver's own column, even at a subpixel aperture.
float exteriorColumn(float3 p) {
    float3 q=(p-volume.xyz)/volume.w;
    int2 c=int2(floor(q.xz));
    if(any(uint2(c)>=captureGrid)) return 0;
    uint top=RawBuffers[cells].Load(columnOffset(c));
    return top ? smoothstep(-.2,.35,q.y-(float(top)-32768)/8) : 0;
}
