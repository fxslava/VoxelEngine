#ifndef ISOLITH_NIGHT_GRADE
#define ISOLITH_NIGHT_GRADE

// Scene-linear RGB after exposure. Keep the photometric controls separate
// from the split-tone color transform, which should preserve luminance.
float3 applyNightGrade(float3 rgb) {
    float4 params=cine[8]; // blend, saturation, contrast slope, EV gain
    const float3 weights=float3(.2126,.7152,.0722);
    float y=dot(rgb,weights);
    float3 tint=lerp(cine[9].xyz,cine[10].xyz,smoothstep(.018,.19,y));
    float3 adjusted=max(0.,lerp(y.xxx,rgb,params.y)+y*(tint-1.));
    adjusted*=y/max(1.e-7,dot(adjusted,weights));

    // Preserve warm practical lights and colors close to the authored
    // moon. Work with chromaticity so the filter also recognizes dim light.
    float warm=smoothstep(.16,.68,(rgb.r-rgb.b)/max(.002,y));
    float3 err=rgb/max(.001,dot(rgb,float3(1.,1.,1.)))-cine[11].xyz;
    float lunar=cine[11].w*(1.-smoothstep(.0004,.005,dot(err,err)));
    float protect=max(max(warm,lunar),smoothstep(.30,.90,y));
    float3 color=lerp(rgb,adjusted,params.x*(1.-protect));

    // Pivot about 18% grey. Limit the toe so near-black values don't
    // amplify quantization noise. Exact black stays black.
    float curve=pow(clamp(y/.18,.015,4.),params.z);
    return color*(curve*params.w);
}
#endif
