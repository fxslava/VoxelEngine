// The only visibility interface used by surface shading and transport.
// The atlas has four independent viewports. Clamp taps inside the selected tile.
float sunTile(float3 p,float3 n,uint tile,int radius) {
    float pitch=shadowPitch[tile];
    float slope=1-saturate(dot(n,lightDir.xyz));
    p+=pitch*(n*normalBias*sqrt(slope)+lightDir.xyz*depthBias);
    float3 q=mul(float4(p,1),lightVP[tile]).xyz;
    float2 uv=q.xy*float2(.5,-.5)+.5;
    int2 origin=int2(tile&1,tile>>1)*shadowSize;
    if(radius==0) {
        int2 t=clamp(int2(uv*shadowSize),0,int(shadowSize)-1);
        return q.z<=Textures[shadowMap].Load(int3(origin+t,0)).r;
    }
    float2 center=uv*shadowSize-.5;
    int2 base=int2(floor(center));
    float result=0;
    [loop] for(int y=-radius;y<=radius+1;y++)
    [loop] for(int x=-radius;x<=radius+1;x++) {
        int2 t=base+int2(x,y);
        float2 w=saturate(radius+1-abs(float2(t)-center));
        float z=Textures[shadowMap].Load(int3(origin+clamp(t,0,int(shadowSize)-1),0)).r;
        result+=w.x*w.y*(q.z<=z);
    }
    return result/((2*radius+1)*(2*radius+1));
}
float sunVisibility(float3 p,float3 n,int radius,out uint tile) {
    float range=length(p-cameraPos.xyz);
    tile=0;
    [loop] while(tile<cascadeCount && range>splitEnds[min(3u,tile)]) ++tile;
    if(tile>=cascadeCount) return 1;
    float v=sunTile(p,n,tile,radius);
    float blend=smoothstep(.88*splitEnds[tile],splitEnds[tile],range);
    [branch] if(blend>0) {
        float other=1;
        if(tile+1<cascadeCount) other=sunTile(p,n,tile+1,radius);
        v=lerp(v,other,blend);
    }
    return v;
}
float3 fixtureColor(float3 p) {
    return dot(p,fixture.xyz)>fixture.w?float3(.8,.03,.03):float3(.6,.6,.6);
}
