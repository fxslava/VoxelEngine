// A phase is an isolated timing dispatch on the same job range. Only the
// ordinary phase publishes counters and handles every active producer.
void geoBakePage(uint group,uint lane,uint3 local) {
    uint phase=(vbIdx>>28)&7u;
    uint jobs=vbIdx&0x0fffffffu;
    uint first=0;
    [branch] if(vbIdx&0x80000000u) first=RawBuffers[jobs].Load(108);
    uint start=(group+first)*112;
    int4 k=asint(RawBuffers[jobs].Load4(start));
    uint2 meta=RawBuffers[jobs].Load2(start+16);
    float4 grid=asfloat(RawBuffers[jobs].Load4(start+80));
    float pitch=grid.w*float(1u<<(k.w+4))/16.;
    int3 coord=k.xyz*4+int3(local);
    float3 p=grid.xyz+float3(coord)*pitch;
    float3 corner=grid.xyz+float3(k.xyz*4)*pitch;
    bool skip=false,projected=false,projectedVista=false;
    uint surfaces=0;
#ifdef ISOLITH_GRAPH
    GraphSite site=(GraphSite)0;
    // A UAV barrier separates the diagnostic replay from publication.
    // Read the just-published owner to replay the exact same Vista mode
    // without charging the mask classification to the vegetation timer.
    [branch] if(phase==1 && graphViews.w && (Fields.Load(72)&4u))
        projectedVista=RWRawBuffers[graphViews.z].Load(4*meta.x)>=4u;
    [branch] if(phase!=1 && graphViews.w) {
        site=graphClassify(lane,local,p,corner,pitch);
        skip=site.skip;
        projected=site.projected;
        projectedVista=projected && (Fields.Load(72)&4u);
        surfaces=site.covered;
    }
#endif
    [branch] if(phase<=1 && vegViews.w && lane<32)
        vegetationBake(meta.x,lane,k,corner,pitch,projectedVista);
    if(phase==1) return;
    // Stage inspection is independent of the legacy latent-field switch.
    // Keep all surface and Vista owners valid over a neutral substrate.
    bool neutral=(Fields.Load(72)&8u)!=0;
    skip=skip || neutral;
    [branch] if(!lane && phase==0) {
        uint stats=Fields.Load(76);
        [branch] if(stats) {
            RWRawBuffers[stats].InterlockedAdd(skip?8:0,1);
            if(surfaces) {
                RWRawBuffers[stats].InterlockedAdd(4,1);
                RWRawBuffers[stats].InterlockedAdd(24,projected?16u:surfaces);
                if(projected) RWRawBuffers[stats].InterlockedAdd(12,1);
            }
            if(vegViews.w) {
                RWRawBuffers[stats].InterlockedAdd(16,1);
                if(projectedVista) RWRawBuffers[stats].InterlockedAdd(20,1);
            }
        }
    }
    float4 w=0;
    GeoSample s=(GeoSample)0;
    s.height=.5;
    if(neutral) s.albedo=.18;
    [branch] if(!skip) {
#ifdef GEO_AUTHORED
        w=geoBlend(p);
        uint count=geoOctaves;
#else
        w=geoFieldWeights(p);
        uint count=Fields.Load(8);
#endif
        s=geoGenerate(p*geoBump.w,w,meta.y,count,asfloat(Fields.Load4(16)));
    }
#ifdef ISOLITH_GRAPH
    [branch] if(phase!=2 && graphViews.w)
        graphBake(meta.x,lane,p,k.w,pitch,meta.y,coord,grid.xyz,s.albedo,site);
#endif
#ifdef GEO_AUTHORED
    [branch] if(!skip || neutral) s.albedo=terrainColor(s.albedo,p);
#endif
    // The directory still owns a slot. Neutral initialized data prevents
    // stale palette/relief reads after physical reuse. The coating is the
    // authoritative pre-Vista substrate whenever geology is elided.
    uint address=64*meta.x+lane;
    uint color=geoPack(float4(pow(saturate(s.albedo),1./2.2),0))|(s.paletteID<<24);
    RWRawBuffers[materialId].Store4(address*16,uint4(color,0xff808080,geoPack(w),s.cellID));
    RWRawBuffers[extraData].Store(address*4,asuint(s.height));
}
