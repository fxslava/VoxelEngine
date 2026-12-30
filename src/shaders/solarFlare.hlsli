#ifndef ISOLITH_SOLAR_FLARE
#define ISOLITH_SOLAR_FLARE

// The virtual iris is the intersection of evenly spaced half planes.
// One folded sector gives a signed radial distance for any blade count.
float3 solarGhost(float2 p,float2 axis,float spacing,float radius,float blades,float split) {
    float2 q=(p+spacing*axis)/radius;
    float r2=dot(q,q);
    [branch] if(r2>1.65) return 0;
    float sector=6.2831853/blades;
    float angle=atan2(q.y,q.x+1.e-7);
    float r=sqrt(r2)*cos(angle-sector*round(angle/sector));
    float3 d=r+split*float3(-.04,0,.04);
    float3 edge=d-.84;
    return .35*(1.-smoothstep(.79,.92,d))+.65*exp2(-260.*edge*edge);
}

float3 solarFlare(float2 uv) {
    float4 source=cine[5];
    float4 settings=cine[6]; // intensity, falloff, ghost strength, blade count
    float4 lens=cine[7]; // dispersion, streak, streak length, bloom compensation
    float3 energy=Textures[uint(source.w)].Load(int3(0,0,0)).rgb;
    [branch] if(!any(energy)) return 0;
    float2 scale=float2(source.z,1.);
    float2 p=(uv-.5)*scale, axis=(source.xy-.5)*scale;
    float2 d=p-axis;
    float dist=length(d);
    float glare=exp2(-settings.y*dist*16.)+.22*exp2(-settings.y*dist*4.);
    float streak=exp2(-abs(d.x)*6./lens.z-abs(d.y)*350.);
    float3 radiance=glare*lens.w+.54*lens.y*streak*float3(.76,.93,1.);
    [branch] if(settings.z>0) {
        float3 ghosts=solarGhost(p,axis,-.57,.028,settings.w,lens.x)*float3(.32,.78,1.)
                     +solarGhost(p,axis,-.30,.014,settings.w,lens.x)*float3(1.,.63,.27)
                     +solarGhost(p,axis,.51,.057,settings.w,lens.x)*float3(.50,1.,.76)
                     +solarGhost(p,axis,1.21,.115,settings.w,lens.x)*float3(1.,.48,.28);
        radiance+=.125*settings.z*ghosts;
    }
    return settings.x*energy*radiance;
}
#endif
