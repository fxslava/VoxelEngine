// The preview and virtual brick adapters call the exact same generated function.
[numthreads(8,8,1)]
void Bake(uint3 pixel:SV_DispatchThreadID) {
    float2 uv=(pixel.xy+.5)/384;
    float2 q=2*uv-1;
    q.y=-q.y;
    float3 p=float3(q.x,0,q.y),n=float3(0,1,0);
    bool visible=true;
    if(vbIdx==1) {
        visible=dot(q,q)<.92;
        n=normalize(float3(q.x,q.y,sqrt(max(.00001,.92-dot(q,q)))));
        p=n;
    } else if(vbIdx==2) {
        float3 dir=normalize(float3(1,1,1)),right=normalize(float3(1,0,-1));
        float3 base=q.x*right+q.y*cross(dir,right);
        float3 hit=(.58-base)/dir;
        p=base+dir*min(hit.x,min(hit.y,hit.z));
        visible=all(p>=-.58);
        n=hit.x<min(hit.y,hit.z)?float3(1,0,0):hit.y<hit.z?float3(0,1,0):float3(0,0,1);
    } else if(vbIdx==3) {
        float t=4*q.x+2*sin(3*q.y);
        p.y=.42*sin(t)+.13*cos(7*q.y);
        n=normalize(float3(-1.68*cos(t),1,.91*sin(7*q.y)-2.52*cos(t)*cos(3*q.y)));
    }
    float rock=smoothstep(-.45,.45,p.x+.23*sin(5*p.z)+.13*n.y);
    MaterialContext c={p*2.65,n,0,5.3/384,float4(1-rock,rock,0,0),123u,int3(0,0,0),float3(0,0,0),0};
    SurfaceMaterial m=EvaluateMaterial(c);
    float3 l=normalize(float3(-.6,1,.53));
    float3 v=vbIdx==1?float3(0,0,1):float3(0,1,0);
    float ndl=saturate(dot(l,m.normal));
    float gloss=pow(saturate(dot(normalize(v+l),m.normal)),lerp(64,3,saturate(m.roughness)));
    float3 color=pow(max(0,m.albedo*(.23*m.ao+ndl*1.05)+gloss*lerp(.09.xxx,m.albedo,m.metallic)*(1-m.roughness)),1/2.2);
    if(chunkId==1) color=pow(max(0,m.albedo),1/2.2);
    if(chunkId==2) color=m.normal*.5+.5;
    if(chunkId==3) color=m.height;
    if(chunkId==4) color=m.roughness;
    if(chunkId==5) color=m.ao;
    if(chunkId==6) color=m.projection;
    if(chunkId==7) color=m.weights;
    RWTextures[materialId][pixel.xy]=float4(visible?color:float3(.09,.102,.117),1);
}
