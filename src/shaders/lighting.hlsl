#include "common.hlsli"
#include "w6Lighting.hlsli"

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

float4 PSMain(VSOutput input) : SV_Target {
    float4 albedoMetal = Textures[ld_albedoTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 normalRough = Textures[ld_normalTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 emissiveAo  = Textures[ld_emissiveAoTexIdx].SampleLevel(texSampler, input.uv, 0);
    float4 worldPos    = Textures[ld_worldPosTexIdx].SampleLevel(texSampler, input.uv, 0);

    float3 albedo = albedoMetal.rgb;
    float metallic = albedoMetal.a;
    float3 N = normalRough.rgb * 2.0 - 1.0;

    float roughness = max(normalRough.a, 0.045);
    float3 emissive = emissiveAo.rgb;
    float ao = emissiveAo.a;

    bool terrain=false;
    float coat=0, coatRough=.36, transmission=0, visibility=1;
    [branch] if(w6Enabled!=0) {
        // Match the exact pixel used for feedback, including silhouettes.
        worldPos=Textures[ld_worldPosTexIdx].Load(int3(input.position.xy,0));
        if(worldPos.w<.5) return float4(w6View==0?w6Sky(input.uv):float3(.009,.013,.018),1);
        terrain=worldPos.w>1.5;
        if(terrain) {
            bool missing;
            float level;
            W6Material m=w6Resolve(worldPos.xyz,missing,level);
            normalRough=Textures[ld_normalTexIdx].Load(int3(input.position.xy,0));
            float3 geo=w6SurfaceNormal(input.uv,worldPos.xyz,normalize(2*normalRough.rgb-1),visibility);
            // Remove the normal component so even a vertical excavated face
            // responds to a true tangent-space derivative of the volume.
            float3 g=1.42*(2*m.relief.xyz-1)+w6Microfacet(worldPos.xyz,m,geo);
            N=normalize(geo-(g-geo*dot(geo,g)));
            if(w6View!=0) return w6Debug(m,N,worldPos.xyz,missing,level);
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

    float3 V = normalize(cameraPos.xyz - worldPos.xyz);
    float3 L = normalize(lightDir.xyz);
    if(terrain) L=normalize(L*float3(1.33,.75,.72));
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
            radiance*=float3(1.09,1,.91);
        }
        Lo += reflected * radiance * NdotL;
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

    float3 ambient = float3(0.03, 0.03, 0.03) * albedo * ao;
    float3 color = ambient + Lo + emissive;

    if(terrain) {
        float open=saturate(.5+.5*N.y);
        float3 bounce=lerp(float3(.074,.060,.052),float3(.19,.254,.36),open);
        float3 backlight=transmission*albedo*saturate(-dot(N,L))*lightColor.rgb;
        // Protect the hue of bright mineral seams in the filmic shoulder.
        float3 reflected=albedo*bounce*ao*visibility*(1-metallic)+Lo+backlight;
        float luma=dot(reflected,float3(.2126,.7152,.0722));
        color=max(0,lerp(luma.xxx,reflected,1.11))*.78+emissive;
        float range=length(cameraPos.xyz-worldPos.xyz);
        float fog=1-exp(-max(range-60,0)*.000080);
        float sunward=pow(saturate(dot(-V,L)),6);
        float3 air=lerp(float3(.20,.29,.45),float3(.68,.53,.34),sunward);
        color=lerp(color,air,fog);
        // Low ground mist deepens below the foothills and approaches the
        // sky radiance in the distance. Close terrain stays unobscured.
        float low=1-smoothstep(4,95,worldPos.y-w6Grid.y);
        float mist=low*smoothstep(480,980,range);
        color=lerp(color,w6Sky(input.uv),max(mist,smoothstep(1150,1720,range)));
    }

    if (viewMode == 4) return float4(color, 1.0);

    if (viewMode == 0) return float4(albedo, 1.0);

    if (viewMode == 1) return float4(N * 0.5 + 0.5, 1.0);

    if (viewMode == 2) return float4(emissive + float3(ao, ao, ao) * 0.2, 1.0);

    if (viewMode == 5) {
        float2 vel = Textures[ld_velocityTexIdx].SampleLevel(texSampler, input.uv, 0).rg;
        return float4(abs(vel.x) * 10.0, abs(vel.y) * 10.0, 0.0, 1.0);
    }

    return float4(color, 1.0);
}
