#include "common.hlsli"
#include "w6Lighting.hlsli"
#include "geoDiagnostic.hlsli"
#include "sun.hlsli"
#include "probeSample.hlsli"
#include "atmosphere.hlsli"

float meterLuma(float3 c) { return dot(max(0,c),float3(.2126,.7152,.0722)); }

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
    if(mode==12) return saturate(dot(n,lightDir.xyz)).xxx;
    if(tile>=cascadeCount) return float3(1,0,1);
    float pitch=shadowPitch[tile];
    float slope=1-saturate(dot(n,lightDir.xyz));
    float3 offset=n*normalBias*sqrt(slope)*pitch;
    float3 shift=offset+lightDir.xyz*depthBias*pitch;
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

    float3 albedo = albedoMetal.rgb;
    float metallic = albedoMetal.a;
    float3 N = normalRough.rgb * 2.0 - 1.0;

    float roughness = max(normalRough.a, 0.045);
    float3 emissive = emissiveAo.rgb;
    float ao = emissiveAo.a;

    int diag=int(cine[3].x);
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
        float3 bg=cine[20].y>0 ? cinematicSky(input.uv) :
            sky.rgb*sky.w*lerp(.6,2.1,smoothstep(0,.65,input.uv.y));
        return float4(bg,meterLuma(bg));
    }
    if(diag==2) return float4(saturate(log2(1+distance(worldPos.xyz,cameraPos.xyz))/12).xxx,1);
    if(diag==3) return float4(normalRough.rgb,1);
    float contact=1;
    [branch] if(cine[20].x>=0)
        contact=Textures[uint(cine[20].x)].Load(int3(input.position.xy,0)).r;
    if(diag==4) return float4(contact.xxx,1);
    [branch] if(worldPos.w==1 && w6Enabled==2 && geoIsolated && w6View==0 &&
                diag==0 && lightingView==0 && viewMode==4) {
        float3 highlight=lerp(float3(.16,.16,.16),albedo,metallic)*(1-.8*roughness);
        return inspectionLight(worldPos.xyz,normalize(N),albedo,ao,highlight,
                               lerp(96.,6.,roughness),emissive);
    }
    bool terrain=false;
    float coat=0, coatRough=.36, transmission=0, visibility=1;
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
                if(geoIsolated) {
                    float3 base=w6View==22 ? .44 : m.color.rgb;
                    return inspectionLight(worldPos.xyz,N,base,occlusion,geoLight.www,22.,0);
                }
                m.color.a=.73;
                m.masks=float4(0,occlusion,0,.4);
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
    if(any(fixture.xyz)) {
        albedo=fixtureColor(worldPos.xyz);
        roughness=ao=1;
        metallic=transmission=coat=0;
        emissive=0;
        N=normalize(normalRough.rgb*2-1);
    }
    uint cascade;
    float3 geom=normalize(normalRough.rgb*2-1);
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

    if (NdotL > 0.0) {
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

        if (NdotL_pl > 0.0) {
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
    float3 skylight=sky.rgb*sky.w*saturate(.5+.5*N.y);
    float3 indirect=0;
    if(lightingView==3) return float4(Lo,1);
    IndirectSample probes=(IndirectSample)0;
    if(useProbes) {
        probes=gatherLight(worldPos.xyz,N,geom);
        indirect=diffuse*probes.flux.rgb*indirectScale;
        float coverage=1-smoothstep(40,60,length(cameraPos.xyz-worldPos.xyz)/spacing);
        // Where interpolation has no support, use a measured open column
        // for the sky term. A missing column contributes no visibility.
        float open=skyExposure(worldPos.xyz+geom*volume.w*.55);
        float skyFactor=max(probes.flux.a,open*saturate(.5+.5*N.y)*.65);
        skylight=lerp(skylight,sky.rgb*sky.w*skyFactor,coverage);
    }
    else if(cine[20].y>0 && volume.w>0) {
        float open=skyExposure(worldPos.xyz+geom*volume.w*.55);
        skylight*=lerp(open,skyExposure(cameraPos.xyz),smoothstep(80,125,distance(worldPos.xyz,cameraPos.xyz)/(spacing*.5)));
    }
    else if(cine[20].y>0 && cascadeCount>0) {
        // With probes disabled a missing depth sample does not certify
        // exterior skylight. Use only a measured, illuminated receiver.
        skylight*=shaftVisibility(worldPos.xyz+geom*.08,distance(cameraPos.xyz,worldPos.xyz),0);
    }
    if(lightingView>=7) return float4(probeDebug(probes),1);
    if(lightingView==6) return float4(indirect,1);
    // Replace the legacy short-range visibility on skylight only. Probe
    // interpolation already measures occlusion along its transport paths.
    if(cine[20].x>=0) visibility=contact;
    float3 color=Lo+indirect+diffuse*skylight*visibility+emissive;
    if(diag==1) return float4(color,1);
    float range=distance(cameraPos.xyz,worldPos.xyz);
    if(cine[20].y>0) color=cinematicAir(color,worldPos.xyz,input.uv);
    else {
        float fog=1-exp(-max(range-100,0)*.00008);
        color=lerp(color,sky.rgb*sky.w*1.7,fog);
    }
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
