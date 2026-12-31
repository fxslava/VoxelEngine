// Height never admits a direction/layer that the domain excluded.
float3 sgPriority(float3 eligibility,float3 height,float contrast,float width) {
    float3 w=max(eligibility,0);
    if (all(w==0)) return float3(1,0,0);
    w/=dot(w,1.0.xxx);
    if(contrast>0) {
        float3 rank=w+contrast*height;
        float3 admitted=float3(w.x>0?rank.x:-1e20,w.y>0?rank.y:-1e20,w.z>0?rank.z:-1e20);
        float peak=max(admitted.x,max(admitted.y,admitted.z));
        w*=saturate(1+(rank-peak)/max(.001,width));
    }
    return w/max(1e-12,dot(w,1.0.xxx));
}
float3 sgUnit(float3 v,float3 fallback) { return dot(v,v)>1e-10?normalize(v):fallback; }
SurfaceMaterial sgCombine(SurfaceMaterial a,SurfaceMaterial b,SurfaceMaterial c,float3 w) {
    SurfaceMaterial r;
    r.albedo=a.albedo*w.x+b.albedo*w.y+c.albedo*w.z;
    r.normal=sgUnit(a.normal*w.x+b.normal*w.y+c.normal*w.z,a.normal);
    r.height=dot(float3(a.height,b.height,c.height),w);
    float3 rough=float3(a.roughness,b.roughness,c.roughness);
    r.roughness=sqrt(dot(rough*rough,w));
    r.ao=dot(float3(a.ao,b.ao,c.ao),w);
    r.metallic=dot(float3(a.metallic,b.metallic,c.metallic),w);
    r.projection=a.projection*w.x+b.projection*w.y+c.projection*w.z;
    r.weights=w;
    return r;
}
