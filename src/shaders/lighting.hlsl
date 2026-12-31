#include "common.hlsli"
#include "w6Lighting.hlsli"
#include "geoDiagnostic.hlsli"
#ifndef WITHOUT_COVERAGE
#include "geoVegetation.hlsli"
#ifdef VISTA
#include "vistaMaterial.hlsli"
#endif
#endif
#include "sun.hlsli"
#include "probeSample.hlsli"
#include "atmosphere.hlsli"
#include "environment.hlsli"

float meterLuma(float3 c) { return dot(max(0,c),float3(.2126,.7152,.0722)); }

struct VSOutput {
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD;
};

VSOutput VSMain(uint vertexID : SV_VertexID) {
    VSOutput output;
    output.uv = float2((vertexID << 1) & 2, vertexID & 2);
    output.position = float4(output.uv * 2.0f - 1.0f, 0.0f, 1.0f);
    output.position.y = -output.position.y;
    return output;
}

static const float PI = 3.14159265359;
float DistributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / (PI * denom * denom);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

float GeometrySmith(float3 N, float3 V, float3 L, float roughness) {
    return GeometrySchlickGGX(max(dot(N, V), 0.0), roughness) * GeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

float3 fresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Linear diagnostic values. Depth is camera-relative along the light axis.
// Magenta denotes a missing cascade or a receiver outside a forced tile.
float3 inspectSun(float3 p,float3 n,float3 materialNormal,float sun,uint tile) {
    uint mode=uint(cine[23].x);
    int forceTile=int(cine[23].y);
    if(forceTile>=0) tile=uint(forceTile);
    if(mode==10) return .5+.5*n;
    if(mode==11) return .5+.5*materialNormal;
    if(mode==12) return saturate(dot(n,shadowDirection())).xxx;
    if(tile>=cascadeCount) return float3(1,0,1);
    float pitch=shadowPitch[tile];
    float slope=1-saturate(dot(n,shadowDirection()));
    float3 offset=n*normalBias*sqrt(slope)*pitch;
    float3 shift=offset+shadowDirection()*depthBias*pitch;
    float3 q=mul(float4(p+shift,1),lightVP[tile]).xyz;
    float2 uv=q.xy*float2(.5,-.5)+.5;
    if(forceTile>=0 && (any(uv<0)||any(uv>=1))) return float3(1,0,1);
    if(mode==1) return forceTile>=0?sunTile(p,n,tile,pcf).xxx:sun.xxx;
    if(mode==2) {
        const float3 bands[4]={float3(.2,.8,.42),float3(.22,.38,.9),float3(.8,.42,.12),float3(.8,.1,.3)};
        return bands[tile];
    }
    if(mode==3) return (pitch/8).xxx;
    int2 origin=int2(tile&1,tile>>1)*shadowSize;
    int2 t=clamp(int2(uv*shadowSize),0,int(shadowSize)-1);
    float stored=Textures[shadowMap].Load(int3(origin+t,0)).r;
    float span=max(8192.,splitEnds[tile]*1.02*1.1);
    if(mode==4) return (.5+(q.z-.5)*span/512).xxx;
    if(mode==5) return (.5+(stored-.5)*span/512).xxx;
    if(mode==6) return (.5+(q.z-stored)*span/(4*pitch)).xxx;
    if(mode==7) return (dot(shift,lightDir.xyz)/8).xxx;
    if(mode==8) return (length(offset)/8).xxx;
    return smoothstep(.88*splitEnds[tile],splitEnds[tile],length(p-cameraPos.xyz)).xxx;
}

// Isolated geology bypasses scene exposure. Mesh instances in this view
// need the same key and fill as their support surface, without entering
// terrain feedback or acquiring geological material parameters.
float4 inspectionLight(float3 position, float3 N, float3 base, float occlusion,
                       float3 highlight, float exponent, float3 emission) {
    float3 V=normalize(cameraPos.xyz-position);
    float nl=saturate(dot(N,geoLight.xyz));
    float spec=pow(saturate(dot(N,normalize(geoLight.xyz+V))),exponent);
    float3 ambient=float3(.38,.411,.459)*occlusion*geoAO.w;
    float3 direct=float3(1.05,1.,.945)*nl*lerp(1,occlusion,geoAO.y);
    return w6Diagnostic(base*ambient+(base+highlight*spec)*direct+emission);
}

// Octahedral encoding stores the facing and support normals separately.
float3 unpackLeafNormal(float2 uv) {
    float2 p=2*uv-1;
    float3 n=float3(p,1-abs(p.x)-abs(p.y));
    if(n.z<0) n.xy=(1-abs(p.yx))*float2(p.x<0?-1:1,p.y<0?-1:1);
    return normalize(n);
}

float4 PSMain(VSOutput input) : SV_Target {
#ifdef W6_FILTER
    float4 worldPos = Textures[ld_worldPosTexIdx].Load(int3(input.position.xy,0));
    float4 albedoMetal=0, normalRough=0, emissiveAo=0;
    // The W6 terrain branch replaces all three material inputs, except for
    // the early normal inspection view which still requires filtered normals.
    [branch] if(!(w6Enabled!=0 && w6MaterialPixel(worldPos.w)) || int(cine[3].x)==3) {
        albedoMetal=Textures[ld_albedoTexIdx].SampleLevel(texSampler,input.uv,0);
        normalRough=Textures[ld_normalTexIdx].SampleLevel(texSampler,input.uv,0);
        emissiveAo=Textures[ld_emissiveAoTexIdx].SampleLevel(texSampler,input.uv,0);
    }
#else
    float4 albedoMetal = Textures[ld_albedoTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 normalRough = Textures[ld_normalTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 emissiveAo  = Textures[ld_emissiveAoTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 worldPos    = Textures[ld_worldPosTexIdx].Load(int3(input.position.xy,0));
#endif

    // Preserve opaque world position for feedback, picking and HiZ. Only
    // replace this receiver after depth and alpha select a surviving leaf.
    bool leaf=false;
    float3 leafSupport=0;
    [branch] if(extraData&1u) {
        int3 pixel=int3(input.position.xy,0);
        float4 hit=Textures[vbIdx].Load(pixel);
        [branch] if(hit.a>0) {
            leaf=true;
            float2 ndc=input.uv*float2(2,-2)+float2(-1,1)-float2(cine[0].w,cine[1].w);
            float3 ray=cine[0].xyz+ndc.x*cine[1].xyz+ndc.y*cine[2].xyz;
            worldPos=float4(cameraPos.xyz+hit.a*ray,1);
            albedoMetal=float4(hit.rgb,0);
            float4 basis=Textures[chunkId].Load(pixel);
            normalRough=float4(.5+.5*unpackLeafNormal(basis.xy),1);
            leafSupport=unpackLeafNormal(basis.zw);
            emissiveAo=float4(0,0,0,1);
        }
    }
    float3 albedo = albedoMetal.rgb;
    float metallic = albedoMetal.a;
    float3 N = normalRough.rgb * 2.0 - 1.0;

    float roughness = max(normalRough.a, 0.045);
    float3 emissive = emissiveAo.rgb;
    float ao = emissiveAo.a;

    int diag=int(cine[3].x);
#ifndef WITHOUT_COVERAGE
    // Review-only survey channels, indexed from one. Register actual visible
    // receivers to the same XZ quadrats, including elevated leaves.
    if(vegViews.w==12) return w6Diagnostic(float3(.5+(worldPos.xz-float2(-105.47,20))/20.,
        leaf?1.:(worldPos.w>1.5?.5:0.)));
    if(leaf && vegViews.w==13) return w6Diagnostic(float3(1,1,1));
    if(leaf && vegViews.w==14) return w6Diagnostic(albedo);
    if(vegViews.w>=10 && vegViews.w<=14 && worldPos.w<=1.5) return float4(0,0,0,1);
#endif
    if(w6Enabled==2 && w6View>=23 && w6View<=36 && !w6MaterialPixel(worldPos.w)) return float4(0,0,0,1);
    if(geoIsolated && worldPos.w<.5) return w6Diagnostic(float3(.07,.08,.094));
    // Keep diagnostic contours for renderers without procedural geology.
    // Geological cuts resolve at their actual world position and project
    // the same relief gradient onto the outward-facing cap normal.
    [branch] if(w6Enabled!=2 && worldPos.w==1.25 && diag==0 && lightingView==0) {
        float3 cut = float3(.018,.035,.055) + emissive;
        return float4(cut,meterLuma(cut));
    }
    if(worldPos.w<.5 && w6View==0) {
        if(lightingView!=0 || diag==1 || diag==3) return 0;
        if(diag==2 || diag==4) return 1;
        float3 bg=(cine[20].y>0 || environment[0].x>0) ? cinematicSky(input.uv) :
            sky.rgb*sky.w*lerp(.6,2.1,smoothstep(0,.65,input.uv.y));
        return float4(bg,meterLuma(bg));
    }
    if(diag==2) return float4(saturate(log2(1+distance(worldPos.xyz,cameraPos.xyz))/12).xxx,1);
    if(diag==3) return float4(normalRough.rgb,1);
    float contact=1;
    [branch] if(!leaf && cine[20].x>=0)
        contact=Textures[uint(cine[20].x)].Load(int3(input.position.xy,0)).r;
    if(diag==4) return float4(contact.xxx,1);
    [branch] if(worldPos.w==1 && w6Enabled==2 && geoIsolated && w6View==0 &&
                diag==0 && lightingView==0 && viewMode==4) {
        float3 highlight=lerp(float3(.16,.16,.16),albedo,metallic)*(1-.8*roughness);
        return inspectionLight(worldPos.xyz,normalize(N),albedo,ao,highlight,
                               lerp(96.,6.,roughness),emissive);
    }
#ifdef VISTA
    VistaLight canopy=(VistaLight)0;
    canopy.visibility=1;
#endif
    bool terrain=false;
    float coat=0, coatRough=.36, transmission=leaf ? asfloat(materialId) : 0, visibility=1;
    [branch] if(w6Enabled!=0) {
        if(worldPos.w<.5) return float4(w6View==0?w6Sky(input.uv):float3(.009,.013,.018),1);
        terrain=w6MaterialPixel(worldPos.w);
        if(terrain) {
            bool missing;
            float level,rho;
            float request=w6ScreenLevel(worldPos.xyz,int2(input.position.xy),ld_worldPosTexIdx,rho);
            W6Material m=w6ResolveLevel(worldPos.xyz,request,missing,level);
            [branch] if(w6Enabled==2 && w6View>=24 && w6View<=28)
                return w6FootprintDebug(worldPos.xyz,request,level,rho,m.slot!=~0u,missing);
            normalRough=Textures[ld_normalTexIdx].Load(int3(input.position.xy,0));
            float3 geometric=normalize(2*normalRough.rgb-1);
            [branch] if(w6Enabled==2) {
                bool resident=m.slot!=~0u;
                float4 weights=resident?m.masks:0;
                if(w6View>=29 && w6View<=36) return geoDiagnostic(w6View,weights,resident,m.palette);
                float influence=dot(weights,geoLayerBump)+saturate(1-dot(weights,1.))*geoBump.y;
                float3 gradient=resident?(m.relief.xyz*255.-128.)*(4./127.):0;
                float3 tangent=gradient-geometric*dot(geometric,gradient);
                N=normalize(geometric-geoBump.x*influence*tangent);
                float occlusion=resident?pow(max(m.relief.a,.001),geoAO.x):1;
                [branch] if(m.coating.a>0) {
                    float3 bump=m.coating.xyz-geometric*dot(geometric,m.coating.xyz);
                    N=normalize(geometric+bump-geoBump.x*influence*tangent*(1-m.coating.a));
                    occlusion=occlusion*(1-m.coating.a)+m.finish.y;
                }
                if(w6View==23) {
                    if(!resident) return float4(0,0,0,1);
                    uint width,height;
                    Textures[ld_worldPosTexIdx].GetDimensions(width,height);
                    float3 offset=worldPos.xyz-cameraPos.xyz;
                    float z=max(.0001,dot(offset,cine[0].xyz));
                    float focal=.5*height/max(.0001,length(cine[2].xyz));
                    float px=focal*w6Grid.w*exp2(level)/z;
                    float3 encoded=saturate(float3(level/7.,(log2(px)+4)/12.,(log2(length(offset))+4)/16.));
                    return w6Diagnostic(pow(encoded,2.2));
                }
                if(w6View==16) return w6Diagnostic(.5+.5*geometric);
                if(w6View==17) return w6Diagnostic(.5+.5*normalize(geometric-tangent));
                if(w6View==18) return w6Diagnostic(weights.x*float3(1,.27,.12)+weights.y*float3(.15,.43,1)
                    +weights.z*float3(1,.74,.12)+weights.w*float3(.1,.78,.62));
                if(w6View==19) return w6Diagnostic(m.light.rgb);
                if(w6View==20) return w6Diagnostic(frac(float(m.palette)*float3(.618,.377,.193)));
                if(w6View==21) return w6Diagnostic(!resident?float3(.88,.02,.02):
                    missing?float3(.91,.52,.06):float3(.06,.68,.34));
                if(w6View==4) return w6Diagnostic(m.rawHeight.xxx);
                if(w6View==6) return w6Diagnostic(occlusion.xxx);
                if(w6View!=0 && w6View!=22) return w6Debug(m,N,worldPos.xyz,missing,level);
                m.color.a=.73*(1-m.coating.a)+m.finish.x;
#ifndef WITHOUT_COVERAGE
                // Only shaded real terrain shells. The cross-section cap is a
                // diagnostic surface and must not carry vegetation.
                [branch] if(vegViews.w && w6View==0 && worldPos.w>1.5 && resident) {
#ifdef VISTA
                    float3 diagnostic=vistaBlend(worldPos.xyz,geometric,m,level,N,occlusion,canopy);
                    if(vegViews.w==11) diagnostic=m.color.rgb*canopy.cover;
#else
                    float3 diagnostic=vegBlend(worldPos.xyz,geometric,m,level,N,occlusion);
#endif
                    // Probe 9 encodes coverage, actual resolved level and
                    // exact/parent provenance. Probe 10 is premultiplied RGB.
                    if(vegViews.w==10) return w6Diagnostic(float3(diagnostic.x,level/12.,missing?.5:1.));
                    if(vegViews.w==13) return w6Diagnostic(float3(diagnostic.x,0,1));
                    if(vegViews.w==14) return w6Diagnostic(m.color.rgb);
                    if(vegViews.w>1 && vegViews.w!=15) return w6Diagnostic(diagnostic);
                }
                if(vegViews.w>=10 && vegViews.w<=14) return float4(0,0,0,1);
#endif
                if(geoIsolated) {
                    float3 base=w6View==22 ? .44 : m.color.rgb;
#ifdef VISTA
                    occlusion=min(occlusion,canopy.visibility);
#endif
                    return inspectionLight(worldPos.xyz,N,base,occlusion,geoLight.www,22.,0);
                }
                m.masks=float4(m.finish.z,occlusion,0,.4);
                m.light=0;
            } else {
                float3 geo=w6SurfaceNormal(input.uv,worldPos.xyz,geometric,visibility);
                float3 g=1.42*(2*m.relief.xyz-1)+w6Microfacet(worldPos.xyz,m,geo);
                N=normalize(geo-(g-geo*dot(geo,g)));
                if(w6View!=0) return w6Debug(m,N,worldPos.xyz,missing,level);
            }
            albedo=m.color.rgb;
            roughness=max(.08,m.color.a);
            metallic=m.masks.x;
            ao=m.masks.y;
            coat=m.masks.z;
            coatRough=max(.10,m.masks.w);
            emissive=m.light.rgb;
            transmission=m.light.a;
        }
    }

    if (dot(normalRough.rgb, normalRough.rgb) < 0.01) return float4(0.05, 0.05, 0.05, 1.0);

    if(w6Enabled==0 && w6MaterialPixel(worldPos.w) && w6Grid.w>0)
        N=w6SurfaceNormal(input.uv,worldPos.xyz,normalize(N),visibility);
    float3 V = normalize(cameraPos.xyz - worldPos.xyz);
    float3 L = normalize(lightDir.xyz);
    if(!leaf && any(fixture.xyz)) {
        albedo=fixtureColor(worldPos.xyz);
        roughness=ao=1;
        metallic=transmission=coat=0;
        emissive=0;
        N=normalize(normalRough.rgb*2-1);
    }
    uint cascade;
    float3 geom=leaf ? leafSupport : normalize(normalRough.rgb*2-1);
    float sun=sunVisibility(worldPos.xyz,geom,pcf,cascade);
    [branch] if(lightingView==13) return float4(inspectSun(worldPos.xyz,geom,N,sun,cascade),1);
    if(lightingView==1) return float4(albedo,1);
    if(lightingView==2) return float4(.5*N+.5,1);
    if(lightingView==4) return float4(sun.xxx,1);
    if(lightingView==5) {
        const float3 bands[5]={float3(.2,.8,.42),float3(.22,.38,.9),float3(.8,.42,.12),float3(.8,.1,.3),float3(.2,.2,.2)};
        return float4(bands[cascade]*(.2+.8*sun),1);
    }
    float3 H = normalize(V + L);

    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

    float3 Lo = float3(0.0, 0.0, 0.0);
    float NdotL = max(dot(N, L), 0.0);

    [branch] if(leaf) {
        Lo=albedo*lightColor.rgb*(lightDir.w*NdotL*sun/PI);
    } else if (NdotL > 0.0) {
        float NDF = DistributionGGX(N, H, roughness);
        float G   = GeometrySmith(N, V, L, roughness);
        float3 F  = fresnelSchlick(max(dot(H, V), 0.0), F0);
        float3 numerator    = NDF * G * F;
        float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001;
        float3 specular = numerator / denominator;
        float3 kD = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic);
        float3 radiance = lightColor.rgb * lightDir.w;
        float3 reflected=kD*albedo/PI+specular;
        if(terrain) {
            float Fc=fresnelSchlick(saturate(dot(H,V)),float3(.04,.04,.04)).x;
            float varnish=DistributionGGX(N,H,coatRough)*GeometrySmith(N,V,L,coatRough)*Fc/denominator;
            reflected=reflected*(1-coat*Fc)+coat*varnish;
        }
        Lo += reflected * radiance * NdotL * sun;
    }

#ifdef VISTA
    // Replace covered BRDF energy. The fit includes leaf transmission and
    // inter-plant shadowing. Terrain sun visibility is still applied once.
    [branch] if(canopy.cover>0.) {
        float mu=dot(geom,L);
        float optical=vistaResponse(canopy.response,saturate(lerp(mu,dot(N,L),.42)),
                                    saturate(dot(geom,V)),dot(L,V));
        float3 plant=albedo*lightColor.rgb*(optical*smoothstep(-.17,.03,mu)*lightDir.w*sun/PI);
        Lo=lerp(Lo,plant,canopy.cover);
    }
#endif
    for (uint i = 0; i < pointLightCount; ++i) {
        PointLight light = BindlessPointLights[pointLightsBufferIdx][i];

        float3 L_pl = light.position - worldPos.xyz;
        float distance = length(L_pl);

        if (distance > light.radius) continue;

        L_pl = normalize(L_pl);
        float3 H_pl = normalize(V + L_pl);

        float distanceSquare = distance * distance;
        float radiusSquare = light.radius * light.radius;
        float window = saturate(1.0 - (distanceSquare * distanceSquare) / (radiusSquare * radiusSquare));
        float falloff = (window * window) / (distanceSquare + 0.0001);

        float3 radiance = light.color * light.intensity * falloff;

        float NdotL_pl = max(dot(N, L_pl), 0.0);

        [branch] if(leaf) {
            Lo+=albedo*radiance*((NdotL_pl+transmission*saturate(-dot(N,L_pl)))/PI);
        } else if (NdotL_pl > 0.0) {
            float NDF = DistributionGGX(N, H_pl, roughness);
            float G   = GeometrySmith(N, V, L_pl, roughness);
            float3 F  = fresnelSchlick(max(dot(H_pl, V), 0.0), F0);
            float3 numerator    = NDF * G * F;
            float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL_pl + 0.0001;
            float3 specular = numerator / denominator;
            float3 kD = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic);

            Lo += (kD * albedo / PI + specular) * radiance * NdotL_pl;
        }
    }

    Lo+=transmission*albedo*saturate(-dot(N,L))*lightColor.rgb*sun*lightDir.w/PI;
    float3 diffuse=albedo*(1-metallic)*ao;
#ifdef VISTA
    float3 moonDir=environment[1].xyz;
    float moonTerm=saturate(dot(N,moonDir))+transmission*saturate(-dot(N,moonDir));
    float moonPlant=vistaResponse(canopy.response,saturate(dot(N,moonDir)),saturate(dot(geom,V)),dot(moonDir,V));
    moonTerm=lerp(moonTerm,moonPlant*smoothstep(-.17,.03,dot(geom,moonDir)),canopy.cover);
    Lo+=albedo*(1-metallic)*environmentMoonResponse(worldPos.xyz,geom,moonTerm,sun);
#else
    Lo+=albedo*(1-metallic)*environmentMoon(worldPos.xyz,N,geom,transmission,sun);
#endif
    if(lightingView==3) return float4(Lo,1);
    IndirectSample probes=(IndirectSample)0;
    [branch] if(useProbes && (!leaf || (extraData&2u))) probes=gatherLight(worldPos.xyz,N,geom);
    float3 indirect=diffuse*probes.flux.rgb*indirectScale;
    float3 skylight=environmentSky(worldPos.xyz,N,geom,probes);
#ifdef VISTA
    // Contact masks compete with geological AO and screen contact instead
    // of multiplying all three estimates of the same occluder.
    indirect*=min(1.,canopy.visibility/max(ao,.001));
#endif
    if(lightingView>=7) return float4(probeDebug(probes),1);
    if(lightingView==6) return float4(indirect,1);
    // Replace the legacy short-range visibility on skylight only. Probe
    // interpolation already measures occlusion along its transport paths.
    if(cine[20].x>=0) visibility=contact;
#ifdef VISTA
    visibility=min(visibility,canopy.visibility/max(ao,.001));
#endif
    float3 color=Lo+indirect+diffuse*skylight*visibility+emissive;
    if(diag==1) return float4(color,1);
    float range=distance(cameraPos.xyz,worldPos.xyz);
    color=environmentAir(color,worldPos.xyz,input.uv);
#ifndef WITHOUT_COVERAGE
    if(vegViews.w==15) return w6Diagnostic(color*.25);
#endif
    if(viewMode==4) return float4(color+editorLight(diffuse,N,V,range),meterLuma(color));

    if (viewMode == 0) return float4(albedo, 1.0);

    if (viewMode == 1) return float4(N * 0.5 + 0.5, 1.0);

    if (viewMode == 2) return float4(emissive + float3(ao, ao, ao) * 0.2, 1.0);

    if (viewMode == 5) {
        float2 vel = Textures[ld_velocityTexIdx].SampleLevel(texSampler, input.uv, 0).rg;
        return float4(abs(vel.x) * 10.0, abs(vel.y) * 10.0, 0.0, 1.0);
    }

    return float4(color, 1.0);
}
