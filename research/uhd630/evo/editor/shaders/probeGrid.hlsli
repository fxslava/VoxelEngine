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
