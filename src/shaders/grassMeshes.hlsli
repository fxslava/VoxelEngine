// Immutable model data lives separately from the transient visible list.
// All four LOD draws of a layer share one candidate lattice. Billboard
// views are columns in a single yaw atlas, ordered from +Z towards +X.
cbuffer VegetationAsset : register(b4) {
    uint4 modelVertex,modelTexture,modelWidth,modelHeight;
    uint meshRule,meshSeed,cardMode,viewCount;
    float2 assetScale,assetYaw;
    float alignSurface,assetTint,modelRadius,alphaCutoff;
    uint normalTexture;
#ifdef GRASS_HDR
    uint3 modelPad;
    uint4 modelMipTable,modelMipCount;
#endif
}
ByteAddressBuffer modelData : register(t14);

uint packVegetation(float4 value) {
    uint4 c=uint4(saturate(value)*255+.5);
    return c.x | (c.y<<8) | (c.z<<16) | (c.w<<24);
}
float4 unpackVegetation(uint c) {
    return float4((c>>uint4(0,8,16,24))&255)/255;
}
float2 plantPair(uint p) {
    return f16tof32(uint2(p,p>>16)&65535u);
}

// refs contains four worst-case draw lists followed by one packed 32-byte
// record per candidate. At most one list can name a given lattice cell.
[numthreads(256,1,1)]
void MeshVisibility(uint3 group : SV_GroupID,uint lane : SV_GroupIndex) {
    Chunk chunk=chunks[group.x];
    if(!chunk.identity || grassOutsideRange(chunk)) return;
    Instance root=(Instance)0;
    float3 normal;
    uint seed;
    int2 cell=chunk.key*16+int2(lane&15u,lane>>4);
    [branch] if(voxelMode) {
        root=roots[group.x*256+lane];
        if(root.weight<0) return;
        seed=distributionMix(root.id^meshSeed);
        normal=surfaceNormal(root);
    } else {
        seed=distributionMix(((uint(cell.x)&65535u)|(uint(cell.y)<<16))^meshSeed);
    }
    float threshold=distributionRandom(seed,0x602c7f1du);
    uint4 rule=fieldEdits.Load4(meshRule+32);
    [branch] if(threshold>=asfloat(rule.z)) return;
    [branch] if(!voxelMode) {
        float2 jitter=float2(distributionRandom(seed,0x134ab36fu),distributionRandom(seed,0x91c76083u));
        root.pos.xz=(float2(cell)+.06+.88*jitter)*spacing;
        if(any(abs(root.pos.xz)>=1000.)) return;
        root.pos.y=distributionHeight(root.pos.xz,normal);
    }
    float4 variation=asfloat(fieldEdits.Load4(meshRule+112));
    float size=lerp(assetScale.x,assetScale.y,distributionRandom(seed,0x5599d5a5u))
              *lerp(variation.x,variation.y,distributionRandom(seed,0x5ba38aafu));
    float radius=modelRadius*size;
    [branch] if(!voxelMode) {
        bool inView,fringe;
        bool hit=distributionSurface(root,true,radius,inView,fringe);
        if(!fringe || (inView && !hit)) return;
    }
    if(!keepGrass(root.pos,0)) return;
    float d=distance(eye,root.pos);
    if(d>=rangeM) return;
    float keep=lerp(thinFloor,1,pow(saturate(1-smoothstep(thinStart,rangeM,d)),thinPower));
    if(grassBayer16((lane*149u+73u)&255u)>=keep) return;
    float base=voxelMode ? root.quat.w : 1.;
    [branch] if(!voxelMode && (!(rule.y&2) || (rule.y&4))) base=suitability(root.pos);
    if(threshold>=ruleDensity(meshRule,root.pos,normal,base)) return;
    if(grassDepthTest(root.pos,radius)) return;

    float t=grassBayer16(lane);
    uint lod=(t<smoothstep(lod0End*(5.0/7.0),lod0End,d) ? 1u : 0u)
            +(t<smoothstep(max(lod0End,lod1End*.75),lod1End,d) ? 1u : 0u);
    if(cardMode && d>lod1End && t<smoothstep(lod1End,lerp(lod1End,rangeM,.46),d)) lod=3;
    float angle=lerp(assetYaw.x,assetYaw.y,distributionRandom(seed,0x38caf21bu))
               +lerp(variation.z,variation.w,distributionRandom(seed,0x142faa15u));
    float3 up=voxelMode ? alignedNormal(normal,ruleAlignment(meshRule,alignSurface))
                         : normalize(lerp(float3(0,1,0),normal,alignSurface));
    bool missing,attached;
    float coverage,dy;
    float3 terrain=colorSample(root.pos,coverage,dy,missing,attached);
    if(!attached) terrain=sceneFallback;
    if(albedoEdit.buckets) {
        float4 edit=correction(albedoEdit,root.pos,0);
        terrain=lerp(terrain,edit.rgb,edit.a);
    }
    // Reuse the blade filter for mesh and billboard tint, before local paint.
    float covered;
    [branch] if(coatingOffset && materialRefinement>0 && w6Grid.w>0 && asfloat(fieldEdits.Load(meshRule+128))>0)
        refineRoot(root.pos,terrain,covered);
    float4 paint=distributionPaint(meshRule,root.pos);
    uint record=4*patchCount+8*(group.x*256+lane);
    refs[record]=asuint(root.pos.x);
    refs[record+1]=asuint(root.pos.y);
    refs[record+2]=asuint(root.pos.z);
    refs[record+3]=bladeHalf2(float2(size,angle));
    refs[record+4]=bladeHalf2(up.xz);
    refs[record+5]=packVegetation(float4(sqrt(saturate(terrain)),asfloat(fieldEdits.Load(meshRule+128))));
    refs[record+6]=packVegetation(paint);
    refs[record+7]=asuint(up.y);
    uint drawIndex;
    args.InterlockedAdd(lod*16+4,1,drawIndex);
    refs[lod*patchCount+drawIndex]=record;
}

struct MeshPixel {
    float4 p : SV_Position;
    float clipW : TEXCOORD5;
    float3 uvTint : TEXCOORD0;
    float4 base : COLOR0;
    nointerpolation float4 terrain : TEXCOORD1;
    nointerpolation float4 paint : TEXCOORD2;
    float3 normal : TEXCOORD3;
    nointerpolation uint column : TEXCOORD4;
#ifdef GRASS_HDR
    float3 world : TEXCOORD6;
    nointerpolation float3 support : TEXCOORD7;
    nointerpolation float3 plantUp : TEXCOORD8;
#endif
};

MeshPixel MeshVS(uint vid:SV_VertexID,uint iid:SV_InstanceID) {
    uint record=visible[drawLod*patchCount+iid];
    float3 pos=asfloat(uint3(visible[record],visible[record+1],visible[record+2]));
    float2 transform=plantPair(visible[record+3]);
    float2 xz=plantPair(visible[record+4]);
    float3 up=normalize(float3(xz.x,asfloat(visible[record+7]),xz.y));
    float4 tilt=volumeTilt(up);
    uint start=modelVertex[drawLod]+48*vid;
    float4 v=asfloat(modelData.Load4(start));
    float3 normal=asfloat(modelData.Load3(start+16));
    uint3 material=modelData.Load3(start+32);
    MeshPixel o;
    o.column=0;
    o.uvTint=float3(asfloat(material.xy),v.w);
    o.terrain=unpackVegetation(visible[record+5]);
    o.terrain.rgb*=o.terrain.rgb;
    o.paint=unpackVegetation(visible[record+6]);
    o.base=unpackVegetation(material.z);
    float yaw=transform.y;
    if(drawLod==3 && cardMode!=2) {
        float3 target=rotateGrass(float4(-tilt.xyz,tilt.w),eye-pos);
        float azimuth=atan2(target.x,target.z);
        float rotation=frac((azimuth-yaw)/6.28318531);
        o.column=uint(floor(rotation*viewCount+.5))%viewCount;
        yaw=azimuth;
    }
    float s,c;
    sincos(yaw,s,c);
    v.xz=c*v.xz+s*float2(v.z,-v.x);
    normal.xz=c*normal.xz+s*float2(normal.z,-normal.x);
    o.normal=rotateGrass(tilt,normal);
    float3 world=pos+transform.x*rotateGrass(tilt,v.xyz);
    o.p=mul(float4(world,1),vp);
#ifdef GRASS_HDR
    o.world=world;
    o.plantUp=up;
    uint index=(record-4*patchCount)/8;
    o.support=voxelMode ? surfaceNormal(roots[index]) : up;
    o.p.xy+=foliageJitter*o.p.w;
#endif
    o.clipW=o.p.w;
    return o;
}

#ifdef GRASS_HDR
struct FilteredLeaf {
    float4 albedo;
    float4 normalTint;
};

// Column-local bilinear interpolation avoids borrowing a neighboring
// impostor's colors. Keep all channels premultiplied through the LOD blend.
FilteredLeaf sampleLeaf(MeshPixel i,uint mip) {
    uint columns=drawLod==3 ? viewCount : 1;
    uint4 desc=uint4(modelTexture[drawLod],drawLod==3 ? normalTexture : 0,
                     modelWidth[drawLod]/columns,modelHeight[drawLod]);
    if(mip) desc=modelData.Load4(modelMipTable[drawLod]+16*(mip-1));
    float2 uv=saturate(i.uvTint.xy)*float2(desc.zw)-.5;
    int2 cell=int2(floor(uv));
    float2 f=frac(uv);
    FilteredLeaf leafSample=(FilteredLeaf)0;
    [unroll] for(uint j=0;j<4;++j) {
        int2 delta=int2(j&1,j>>1);
        uint2 tap=uint2(clamp(cell+delta,0,int2(desc.zw)-1));
        float2 weight=lerp(1-f,f,float2(delta));
        uint offset=4*((tap.y*columns+i.column)*desc.z+tap.x);
        float4 rgba=unpackVegetation(modelData.Load(desc.x+offset));
        float alpha=mip ? rgba.a*step(alphaCutoff,i.base.a) : step(alphaCutoff,rgba.a*i.base.a);
        float coverage=alpha*weight.x*weight.y;
        leafSample.albedo+=float4(rgba.rgb,1)*coverage;
        if(desc.y) leafSample.normalTint+=unpackVegetation(modelData.Load(desc.y+offset))*coverage;
    }
    return leafSample;
}

FoliageOutput MeshPS(MeshPixel i) {
    float2 size=float2(modelWidth[drawLod]/(drawLod==3 ? viewCount : 1),modelHeight[drawLod]);
    float2 dx=ddx(i.uvTint.xy)*size,dy=ddy(i.uvTint.xy)*size;
    float lod=clamp(.5*log2(max(1.,max(dot(dx,dx),dot(dy,dy)))),0.,float(modelMipCount[drawLod]));
    if(hiddenByTerrain(i.p.xy,i.clipW,.015)) discard;
    FilteredLeaf value=sampleLeaf(i,uint(lod));
    [branch] if(frac(lod)>0) {
        FilteredLeaf next=sampleLeaf(i,uint(lod)+1);
        value.albedo=lerp(value.albedo,next.albedo,frac(lod));
        value.normalTint=lerp(value.normalTint,next.normalTint,frac(lod));
    }
    // Keep the hard source cutoff for individual texels. Fractional coverage
    // resolves spatially and advances through eight phases only with TAA.
    float noise=frac(52.982*frac(dot(floor(i.p.xy),float2(.06711056,.00583715))));
    float phase=foliageTemporal!=0 ? (frame&7u)*.375 : 0;
    if(value.albedo.a<=frac(noise+phase)) discard;
    float4 color=float4(i.base.rgb*value.albedo.rgb/value.albedo.a,1);
    float4 filteredNormals=value.normalTint/value.albedo.a;
#else
float4 MeshPS(MeshPixel i):SV_Target {
    if(hiddenByTerrain(i.p.xy,i.clipW,.015)) discard;
    uint w=modelWidth[drawLod], h=modelHeight[drawLod];
    uint tile=drawLod==3 ? w/viewCount : w;
    uint2 resolution=uint2(tile,h);
    uint2 uv=min(uint2(saturate(i.uvTint.xy)*resolution),resolution-1);
    uint offset=4*(uv.y*w+i.column*tile+uv.x);
    float4 color=i.base*unpackVegetation(modelData.Load(modelTexture[drawLod]+offset));
    clip(color.a-alphaCutoff);
#endif
    float tint=i.uvTint.z;
    float3 n=i.normal;
    [branch] if(drawLod==3 && normalTexture) {
#ifdef GRASS_HDR
        float4 baked=filteredNormals;
        // Atlas normals are in the capture basis, including when the
        // planting axis follows a wall or a downward-facing surface.
        float3 right=safeLeafNormal(cross(i.plantUp,n),float3(1,0,0));
#else
        float4 baked=unpackVegetation(modelData.Load(normalTexture+offset));
        float3 right=normalize(float3(n.z,0,-n.x)+float3(1e-6,0,0));
#endif
        tint=baked.a;
        float3 t=2*baked.xyz-1;
        n=right*t.x+cross(n,right)*t.y+n*t.z;
    }

    float3 albedo=lerp(color.rgb,i.terrain.rgb,assetTint*i.terrain.a*tint);
    albedo=lerp(albedo,i.paint.rgb,i.paint.a*tint);
#ifdef GRASS_HDR
    return storeFoliage(i.p.xy,i.clipW,i.world,albedo,n,i.support);
#else
    float diffuse=.57+.43*abs(dot(normalize(n),float3(.36,.86,.36)));
    float3 result=sqrt(saturate(diffuse*albedo));
    if(displayMode==4) result=drawLod==0?float3(.2,1,.38):drawLod==1?float3(1,.65,.1):
        drawLod==2?float3(.28,.65,1):float3(.96,.2,.9);
    return float4(result,1);
#endif
}
