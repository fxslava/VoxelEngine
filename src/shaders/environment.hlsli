#ifndef ISOLITH_ENVIRONMENT
#define ISOLITH_ENVIRONMENT
// Include common, sun, probeSample and atmosphere first. Uses the exact
// LightingData and bindless resources of the current deferred frame.
// Incoming diffuse factors are linear. Multiply once by receiver albedo.

float3 editorLight(float3 albedo,float3 N,float3 V,float range) {
    if(cine[20].w==0 || cine[3].x!=0 || range>=cine[22].x) return 0;
    float d=range/max(.001,cine[22].x);
    float falloff=pow(saturate(1-d*d),cine[22].y)/(1+3*d*d);
    float scale=1;
    if(cine[20].w==2)
        scale=smoothstep(cine[22].w,max(cine[22].w+.0001,cine[22].z),dot(-V,cine[0].xyz));
    if(cine[20].w==3) {
        scale=0;
        if(cine[20].z>=0) scale=Textures[uint(cine[20].z)].Load(int3(0,0,0)).g;
    }
    return albedo*cine[21].rgb*cine[21].w*scale*falloff*(.15+.85*saturate(dot(N,V)));
}

float3 environmentMoonResponse(float3 p,float3 geom,float response,float shadow) {
    [branch] if(environment[2].w<=0) return 0;

    float visible=0;
    // One atlas serves the active key. While the sun owns it the secondary
    // moon uses exterior evidence only, never a misdirected shadow lookup.
    [branch] if(environment[0].y>0 && environment[7].x>=1) visible=shadow;
    else {
        [branch] if(volume.w>0)
            visible=exteriorColumn(p+geom*volume.w*.55);
        else if(cascadeCount==0) visible=1;
        if(environment[0].y>0) visible=lerp(visible,shadow,environment[7].x);
    }
    return environment[2].rgb*(environment[2].w*visible*.318309886*response);
}
float3 environmentMoon(float3 p,float3 normal,float3 geom,float transmission,float shadow) {
    float cosine=dot(normal,environment[1].xyz);
    return environmentMoonResponse(p,geom,saturate(cosine)+transmission*saturate(-cosine),shadow);
}

float3 environmentDirect(float3 world,float3 normal,float3 geom,float transmission) {
    uint tile;
    float shadow=sunVisibility(world,geom,pcf,tile);
    float cosine=dot(normal,lightDir.xyz);
    float3 solar=lightColor.rgb*(lightDir.w*shadow*.318309886*
        (saturate(cosine)+transmission*saturate(-cosine)));
    return solar+environmentMoon(world,normal,geom,transmission,shadow);
}

// Separate directional sky visibility from reflected probe flux. Keep the
// previous Full fallback rules verbatim while the environment is disabled.
float3 environmentSky(float3 world,float3 normal,float3 geom,IndirectSample probes) {
    float hemisphere=saturate(.5+.5*normal.y);
    float3 skylight=sky.rgb*sky.w*hemisphere;
    float range=distance(cameraPos.xyz,world);
    float3 receiver=world+geom*volume.w*.55;
    [branch] if(environment[0].x>0) {
        float measured=0;
        float exterior=0;
        // A distant lit receiver may supply a reduced fallback outside the
        // grid. The shadow map must actually contain an opaque sample.
        float edge=1;
        [branch] if(volume.w>0) {
            float2 offset=abs(world.xz-cameraPos.xz)/spacing;
            edge=smoothstep(48,62,max(offset.x,offset.y));
            float open=min(exteriorColumn(receiver),skyExposure(receiver));
            exterior=open;
            measured=max(probes.flux.a,open*hemisphere*(useProbes ? .65 : 1));
        }
        [branch] if(edge>0 && cascadeCount>0) {
            float sun=shaftVisibility(world+geom*.08,range,0);
            exterior=lerp(exterior,.65*sun,edge);
            measured=lerp(measured,.65*sun*hemisphere,edge);
        }
        // Reuse the measured visibility of the exterior. Fill only the
        // downward lobe still missing after probe gathering. No new ray,
        // visibility trace or unoccluded constant in a closed volume.
        float ground=environment[7].y*(1.-hemisphere)*exterior;
        float available=saturate(1.-measured);
        return sky.rgb*sky.w*(measured+float3(1.,.87,.71)*min(ground,available));
    }
    if(useProbes) {
        float coverage=1-smoothstep(40,60,range/spacing);
        float open=skyExposure(receiver);
        float skyFactor=max(probes.flux.a,open*hemisphere*.65);
        skylight=lerp(skylight,sky.rgb*sky.w*skyFactor,coverage);
    } else if(cine[20].y>0 && volume.w>0) {
        float open=skyExposure(receiver);
        skylight*=lerp(open,skyExposure(cameraPos.xyz),smoothstep(80,125,range/(spacing*.5)));
    } else if(cine[20].y>0 && cascadeCount>0) {
        skylight*=shaftVisibility(world+geom*.08,range,0);
    }
    return skylight;
}

float3 environmentIndirect(float3 world,float3 normal,float3 geom) {
    IndirectSample probes=(IndirectSample)0;
    [branch] if(useProbes) probes=gatherLight(world,normal,geom);
    return probes.flux.rgb*indirectScale+environmentSky(world,normal,geom,probes);
}

float3 environmentAir(float3 color,float3 world,float2 uv) {
    if(cine[20].y>0) return cinematicAir(color,world,uv);
    float range=distance(cameraPos.xyz,world);
    float fog=1-exp(-max(range-100,0)*.00008);
    return lerp(color,sky.rgb*sky.w*1.7,fog);
}
#endif
