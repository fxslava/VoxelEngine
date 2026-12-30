#ifndef ISOLITH_ATMOSPHERE
#define ISOLITH_ATMOSPHERE

void airDimensions(out uint w,out uint h) {
#ifdef GRASS_HDR
    // World positions are currently NON_PIXEL_SHADER_RESOURCE for HiZ.
    w=width; h=height;
#else
    Textures[ld_worldPosTexIdx].GetDimensions(w,h);
#endif
}

// CPU packing and optical units in core/atmosphere.h. Direction points
// outwards from the camera, so forward-scattered light peaks toward the sun.
float airPhase(float mu, float g) {
    float q = max(1e-4, 1 + g*g - 2*g*mu);
    return .07957747 * (1 - g*g) * rsqrt(q) / q;
}

// Sparse world-direction lattice. No pole or longitude seam. Gaussian
// footprint expands with the pixel and conserves approximate peak energy.
float3 nightStars(float3 dir,float pixel) {
    float3 p=dir*92;
    uint3 k=asuint(int3(floor(p)));
    uint v=k.x*0x9e3779b9u+k.y*0x85ebca6bu+k.z*0xc2b2ae35u;
    v=(v^(v>>16))*0x7feb352du;
    v=(v^(v>>15))*0x846ca68bu;
    v^=v>>16;
    float3 offset=frac(p)-(.28+.44*(float3(uint3(v,v>>8,v>>16)&255u)/255));
    float width=clamp(92*pixel*.72,.068,.16);
    float energy=exp2(-dot(offset,offset)/(width*width))*.007/(width*width);
    float tint=float(v>>24)/255;
    return lerp(float3(.55,.74,1),float3(1,.85,.65),tint)*energy*
           (.28+1.8*tint*tint)*smoothstep(0,.16,dir.y);
}

float diskHalo(float chord,float radius,float falloff) {
    return pow(saturate(1-chord/(2*sin(.5*radius))),falloff);
}

float3 celestialSky(float3 day,float3 dir,float pixel,bool includeDisk) {
    float night=environment[5].w;
    float3 dark=lerp(environment[5].rgb,environment[4].rgb,smoothstep(0,.85,dir.y));
    float3 value=lerp(day,dark,night);
    if(!includeDisk) return value;
    [branch] if(night>0 && environment[4].w>0)
        value+=night*environment[4].w*nightStars(dir,pixel);
    float sunChord=length(dir-lightDir.xyz);
    float sunDisk=1-smoothstep(cine[6].w-.6*pixel,cine[6].w+.6*pixel,sunChord);
    float sunGlow=diskHalo(sunChord,environment[6].x,environment[6].y);
    value+=lightColor.rgb*lightDir.w*(12*sunDisk+.28*environment[6].w*sunGlow);

    [branch] if(environment[6].z>0) {
        float3 moon=environment[1].xyz;
        float radius=environment[1].w;
        float chord=length(dir-moon);
        float disk=1-smoothstep(radius-.6*pixel,radius+.6*pixel,chord);
        float phase=environment[3].w;
        float halo=diskHalo(chord,environment[3].y,environment[3].z);
        // The illuminated fraction sets the terminator of a sphere.
        float3 east=normalize(cross(abs(moon.y)>.999 ? float3(0,0,1) : float3(0,1,0),moon));
        float2 xy=float2(dot(dir,east),dot(dir,cross(moon,east)))/radius;
        float limb=sqrt(saturate(1-xy.y*xy.y));
        float aa=.6*pixel/radius;
        float lit=phase<=0 ? 0 : phase>=1 ? 1 :
            smoothstep(-aa,aa,xy.x-(1-2*phase)*limb);
        float3 radiance=environment[2].rgb*environment[6].z;
        // Occlude the stars on the shadowed portion of the disk.
        value=lerp(value,day*(1-night)+radiance*(.035+8*lit),disk);
        value+=radiance*environment[3].x*phase*halo;
    }
    return value;
}

float3 skyRadiance(float3 dir, bool includeDisk) {
    float mu = clamp(dot(dir,lightDir.xyz),-1,1);
    float h = saturate(dir.y);
    float3 r = cine[4].rgb * rsqrt(h*h+.0008);
    float m = cine[5].w * rsqrt(h*h+.00012);
    float3 a = cine[5].rgb * rsqrt(h*h+.007);
    float3 depth = max(.00001,r+m+a);
    float3 opacity = 1-exp(-depth);
    float phase = .82*airPhase(mu,.72)+.18*airPhase(mu,.93);
    float3 source = r*(.0596831*(1+mu*mu)) + .9*m*phase*cine[7].w;
    // The upper atmosphere retains a diffuse blue component after the
    // ground's solar irradiance has reddened. Isotropic higher orders use
    // the same diffuse sky incident on surfaces.
    float lowSun = 1-smoothstep(.04,.44,lightDir.y);
    float horizon = lowSun*(1-smoothstep(.01,.34,h));
    float3 incident = lerp(cine[7].rgb,cine[6].rgb*cine[14].w,.8*h);
    // A long grazing ray scatters sunlight primarily in the lower layer.
    float3 redSun = lerp(cine[7].rgb,lightColor.rgb,smoothstep(-.01,.04,lightDir.y));
    incident = lerp(incident,redSun,.87*horizon);
    float3 direct = source*incident*(lightDir.w*1.85);
    float3 diffuse = sky.rgb*sky.w*(r+.9*m)*(.95-.62*horizon);
    float3 result = opacity*(direct+diffuse)/depth;
    if(!includeDisk)
        return environment[0].x>0 ? celestialSky(result,dir,0,false) : result;
    uint width,height;
    airDimensions(width,height);
    float pixel = length(cine[2].xyz)*2/max(1u,height);
    if(environment[0].x>0) return celestialSky(result,dir,pixel,true);
    float radius = cine[6].w;
    float disk = 1-smoothstep(radius-.6*pixel,radius+.6*pixel,length(dir-lightDir.xyz));
    if(radius>0) result += 12*disk*lightDir.w*lightColor.rgb;
    return result;
}

float fogNoise(float3 p) {
    float2 u = (p.xz-cine[10].zw+p.y*float2(.19,.27))*cine[10].y;
    float2 f = frac(u);
    f = f*f*(3-2*f);
    // Four integer lattice corners in a world-space slice.
    int2 cell = int2(floor(u));
    uint4 k = asuint(cell.x)+uint4(0,1,0,1)+
              (asuint(cell.y)+uint4(0,0,1,1))*65537u;
    k = (k^(k>>16))*0x7feb352du;
    k = (k^(k>>15))*0x846ca68bu;
    float4 v = float4(k>>8)*(1./16777216.);
    return lerp(lerp(v.x,v.y,f.x),lerp(v.z,v.w,f.x),f.y)*2-1;
}

// The primitive of exp(min(x,cap)) is exponential above the layer and
// linear below saturation. Differencing gives a segment-averaged density,
// so thin low layers do not disappear between two long integration steps.
float2 fogPrimitive(float2 x) {
    const float2 cap = float2(1,1.3);
    return exp(min(x,cap))*(1+max(x-cap,0));
}
float fogDensityAt(float3 p,float y0,float dy) {
    float2 decay = float2(cine[8].z,cine[9].z);
    float2 a = (float2(cine[8].x,cine[9].x)-y0)*decay;
    float2 d = -dy*decay;
    float2 average = abs(fogPrimitive(a+d)-fogPrimitive(a))/max(abs(d),.001);
    float2 sampleRho = exp(min(a+d*.5,float2(1,1.3)));
    float2 rho = lerp(sampleRho,average,smoothstep(.001,.02,abs(d)));
    float density = dot(rho,float2(cine[8].y,cine[9].y));
    float3 q = (p-cine[11].xyz)*cine[11].w;
    float sphere = saturate(1-dot(q,q));
    density += sphere*sphere*cine[12].w;
    if(cine[10].x>0) density *= max(0,1+cine[10].x*fogNoise(p));
    return density*cine[13].x;
}

// A clear shadow texel could be an unstreamed wall. Only a resident depth
// *behind* the sample can positively witness open light through an aperture.
// An observed upward column is a weaker witness in a clear texel.
float shaftVisibility(float3 p,float range,float openColumn) {
    uint tile = 0;
    [unroll] for(uint j=0;j<4;++j) tile += uint(range>splitEnds[j]);
    if(tile>=cascadeCount) return 0;
    float3 q = mul(float4(p,1),lightVP[tile]).xyz;
    float2 uv = q.xy*float2(.5,-.5)+.5;
    int2 origin = int2(tile&1,tile>>1)*shadowSize;
    int2 texel = origin+clamp(int2(uv*shadowSize),0,int(shadowSize)-1);
    float z = Textures[shadowMap].Load(int3(texel,0)).r;
    float v = z>=1 ? .35*openColumn : float(q.z<=z);
    float farPlane = splitEnds[min(3u,cascadeCount-1)];
    return v*(1-smoothstep(.86*farPlane,farPlane,range));
}

float3 throughAir(float3 color,float3 dir,float range,float2 uv,bool background) {
    float nearLimit = max(0,cine[8].w);
    float path = max(0,min(range,cine[9].w)-nearLimit);
    float mu = clamp(dot(dir,lightDir.xyz),-1,1);
    float3 skyLight = sky.rgb*sky.w;
    float3 beam = lightColor.rgb*lightDir.w*airPhase(mu,cine[13].y)*cine[13].z;
    if(environment[0].y>0)
        beam=environment[2].rgb*environment[2].w*airPhase(dot(dir,environment[1].xyz),cine[13].y)*cine[13].z;
    float3 T = 1, scatter = 0;
    // Atmospheric perspective is already present on a sky ray. Integrate
    // only the additional near-field media in that case.
    float3 haze = background ? 0 : cine[4].w*(cine[4].rgb/8000+cine[5].w/1200+cine[5].rgb/30000)*4;
    float3 horizon = skyLight*1.6;
    if(!background && cine[4].w>0) {
        float3 flatRay = float3(dir.x,0,dir.z);
        horizon = skyRadiance(flatRay*rsqrt(max(.00001,dot(flatRay,flatRay))),false);
    }
    bool shafts = cine[14].y>0 && cascadeCount>0;
    if(path>0 && (cine[14].z>0 || any(haze>0))) {
        uint count = shafts ? uint(cine[13].w) : (cine[14].z>0 ? 8u : 1u);
        uint w,h;
        airDimensions(w,h);
        float2 pixel = floor(uv*float2(w,h));
        float random = frac(52.982*frac(dot(pixel,float2(.06711056,.00583715))));
        float offset = cine[3].z>0 ? frac(random+cine[3].w*.618034) : .3+.4*random;
        float eye = 0;
        [branch] if(volume.w>0) eye = skyExposure(cameraPos.xyz);
        [loop] for(uint i=0;i<count;++i) {
            float t0 = float(i)/count, t1 = float(i+1)/count;
            float ds = path*(t1*t1-t0*t0);
            float t = nearLimit+path*t0*t0+offset*ds;
            float3 p = cameraPos.xyz+t*dir;
            float fog = fogDensityAt(p,p.y-offset*ds*dir.y,ds*dir.y);
            float3 sigma = fog+haze;
            float3 opacity = 1-exp(-sigma*ds);
            // Within the captured footprint use measured sky exposure.
            // Outside it, diffuse light fades to a reduced estimate based
            // on the camera column. Missing data cannot admit a full beam.
            float open = 0;
            float blend = 1;
            [branch] if(volume.w>0) {
                float2 edge = abs((p.xz-cameraPos.xz)/(spacing*.5));
                blend = smoothstep(97,126,max(edge.x,edge.y));
                if(blend<1) open = skyExposure(p);
            }
            // With GI unavailable a measured lit CSM segment can still
            // supply weak diffuse fill. Path length is never evidence.
            float sun = 0;
            [branch] if(shafts || (volume.w<=0 && cascadeCount>0))
                sun = shaftVisibility(p,t,open);
            float ambient = lerp(open,max(.78*eye,.42*sun),blend);
            float3 fogLight = cine[12].rgb*(skyLight*ambient+beam*sun);
            float3 airLight = horizon*ambient + .38*beam*sun;
            float3 source = (fog*fogLight+haze*airLight)/max(1e-8,sigma);
            scatter += T*opacity*source;
            T *= 1-opacity;
            if(max(T.r,max(T.g,T.b))<.001) break;
        }
    }
    if(cine[3].x==5) return T;
    if(cine[3].x==6) return scatter;
    return color*T+scatter;
}

float3 cinematicSky(float2 uv) {
    float2 ndc = uv*float2(2,-2)+float2(-1,1);
    float3 dir = normalize(cine[0].xyz+ndc.x*cine[1].xyz+ndc.y*cine[2].xyz);
    float3 radiance = cine[14].x>0 ? skyRadiance(dir,true) :
        sky.rgb*sky.w*lerp(.6,2.1,smoothstep(0,.65,uv.y));
    if(cine[14].x==0 && environment[0].x>0) {
        uint width,height;
        airDimensions(width,height);
        radiance=celestialSky(radiance,dir,length(cine[2].xyz)*2/max(1u,height),true);
    }
    return throughAir(radiance,dir,cine[9].w,uv,true);
}

float3 cinematicAir(float3 color,float3 worldPos,float2 uv) {
    float3 ray = worldPos-cameraPos.xyz;
    float range = max(1e-5,length(ray));
    return throughAir(color,ray/range,range,uv,false);
}
#endif
