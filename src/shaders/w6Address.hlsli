#ifndef W6_ADDRESS
#define W6_ADDRESS
uint w6Hash(int3 brick, uint lod) {
    uint3 bits=asuint(brick);
    uint v=bits.x*73856093u ^ bits.y*19349663u ^ bits.z*83492791u ^ (lod-4u)*2654435761u;
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);
}
uint w6MaxLevel() {
#ifdef COMMON_HLSLI
    if(w6Enabled==2) return 7u+uint(clamp(geoFootprint.z,0.,5.));
#endif
    return 7u;
}
float w6Level(float3 world) {
    float density=170.;
#ifdef COMMON_HLSLI
    if(geoIsolated) density=geoBump.z;
#endif
    return clamp(log2(max(distance(cameraPos.xyz,world)/(w6Grid.w*density),1.0)),0.,float(w6MaxLevel()));
}

#ifdef COMMON_HLSLI
// PSSection is the only writer of 1.25. It has already tested retained
// bounds, density and depth. Keep grass and object masks on real shells.
bool w6MaterialPixel(float marker) {
    return marker>1.5 || (w6Enabled==2 && marker==1.25);
}
// Match the compute and pixel shaders even at silhouettes and tile edges.
// Clamp boundary taps to the center (zero-length slope). Discard sky and jumps
// beyond an 8-pixel footprint. At creases prefer the nearer one-sided slope.
float3 w6Derivative(float3 p,float4 left,float4 right,float limit2) {
    float3 a=p-left.xyz, b=right.xyz-p;
    float aa=dot(a,a), bb=dot(b,b);
    bool va=w6MaterialPixel(left.w) && aa>0 && aa<=limit2;
    bool vb=w6MaterialPixel(right.w) && bb>0 && bb<=limit2;
    if(va && vb) {
        if(dot(a,b)>.5*max(aa,bb)) return .5*(a+b);
        return aa<bb?a:b;
    }
    return va?a:(vb?b:float3(0,0,0));
}

// rho is metres per pixel along the major axis (largest singular value
// of the full 3x2 world-position Jacobian). Use continuous world coordinates
// throughout: no brick rounding, repeating material phase or page-table UV.
float w6ScreenLevel(float3 p,int2 pixel,uint tex,out float rho) {
    rho=0;
    // Drive both GPU demand and lookup with the same absolute level in a
    // review pass. Keep the real parent walk, generation limits and eviction.
    if(w6Enabled==2 && geoFootprint.w<0) return min(-1.-geoFootprint.w,float(w6MaxLevel()));
    [branch] if(w6Enabled!=2 || (geoFootprint.w==0 && w6View!=26)) return w6Level(p);
    uint width,height;
    Textures[tex].GetDimensions(width,height);
    float z=max(.0001,dot(p-cameraPos.xyz,cine[0].xyz));
    float nominal=2*z*max(.0001,length(cine[2].xyz))/height;
    float limit2=64*nominal*nominal;
    int2 last=int2(width,height)-1;
    float3 dx=w6Derivative(p,Textures[tex].Load(int3(max(pixel-int2(1,0),0),0)),
                             Textures[tex].Load(int3(min(pixel+int2(1,0),last),0)),limit2);
    float3 dy=w6Derivative(p,Textures[tex].Load(int3(max(pixel-int2(0,1),0),0)),
                             Textures[tex].Load(int3(min(pixel+int2(0,1),last),0)),limit2);
    float a=dot(dx,dx), b=dot(dx,dy), c=dot(dy,dy);
    float lambda=.5*(a+c+sqrt((a-c)*(a-c)+4*b*b));
    rho=max(nominal,sqrt(lambda));
    if(geoFootprint.w==0) return w6Level(p);
    float pitch=max(1e-10,w6Grid.w*geoFootprint.x);
    float level=log2(rho/pitch)+geoFootprint.y;
    return clamp(level,0.,float(w6MaxLevel()));
}
#endif
#endif
