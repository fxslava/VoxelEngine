// Page attributes come from the material domain. No page input depends on the view.
// @node id="Context.LOD" name="Virtual Material LOD" category="Context" domain="Material"
// @doc "Signed page key, starting at -4. Each step doubles the spacing. Use Texel Size for a physical threshold across refinement settings."
// @input value semantic="LOD"
// @input offset min=-12 max=12 default=0 doc="Preview uses LOD zero. Reset this offset before applying to terrain."
// @output name="Signed LOD"
float sgPageLevel(float value,float offset) { return value+offset; }

// @node id="Context.TexelSize" name="Material Texel World Size" category="Context" domain="Material"
// @doc "World-space spacing of adjacent sites in the current virtual page, in metres."
// @input value semantic="Footprint"
// @output name="Metres"
float sgPagePitch(float value) { return value; }

// @node id="Context.Coverage" name="Surface Coating Coverage" category="Context" domain="Material"
// @doc "Total eligibility before height priority, colorization and vegetation. Distant sheets apply their depth gate at resolve."
// @input weights semantic="VoxelMask"
// @output name="Coverage"
float sgCoatCoverage(float4 weights) { return saturate(weights.x+weights.y); }

// @node id="LOD.Fade" name="Smooth LOD Fade" category="LOD" domain="Material"
// @doc "Zero at start and one at end. Reverse the endpoints to fade out. Equal endpoints produce a step."
// @input level semantic="LOD"
// @input start default=-4 min=-12 max=12
// @input end default=0 min=-12 max=12
float sgLevelFade(float level,float start,float end) {
    float span=end-start;
    if(abs(span)<1e-6) return step(start,level);
    float t=saturate((level-start)/span);
    return t*t*(3.-2.*t);
}

// @node id="LOD.Scalar" name="Smooth LOD Blend" category="LOD" domain="Material"
// @doc "Interpolate any scalar control, including normal strength, height contrast or blend width."
// @input level semantic="LOD"
// @input start default=-4 min=-12 max=12
// @input end default=0 min=-12 max=12
// @input fine default=1
// @input coarse default=0
float sgLevelScalar(float level,float start,float end,float fine,float coarse) {
    return lerp(fine,coarse,sgLevelFade(level,start,end));
}

// @node id="LOD.Scales" name="LOD Scale Contributions" category="LOD" domain="Material"
// @doc "Micro, meso and macro in XYZ. Each has independent fade endpoints and weights. Connect to MultiScale Tiling influence."
// @input level semantic="LOD"
// @input start default="-4,-3,-2" min=-12 max=12
// @input end default="-1,1,3" min=-12 max=12
// @input fine default="0.52,0.34,0.14" min=0 max=1
// @input coarse default="0,0.18,0.82" min=0 max=1
// @output name="Influence"
float3 sgLevelScales(float level,float3 start,float3 end,float3 fine,float3 coarse) {
    float3 fades=float3(sgLevelFade(level,start.x,end.x),sgLevelFade(level,start.y,end.y),
                        sgLevelFade(level,start.z,end.z));
    float3 w=max(0,lerp(fine,coarse,fades));
    float mass=dot(w,1.0.xxx);
    return mass>0 ? w/mass : float3(0,0,1);
}

// @node id="LOD.MipFootprint" name="Texture Mip Bias" category="LOD" domain="Material"
// @doc "Feed only to the triplanar footprint input. Zero retains the physical mip. Negative values can alias."
// @input metres semantic="Footprint"
// @input bias default=0 min=-2 max=3
float sgMipFootprint(float metres,float bias) { return max(1.e-6,metres)*exp2(clamp(bias,-2.,3.)); }

// @node id="Material.Detail" name="Surface Contrast and Normals" category="Material" domain="Material"
// @doc "Adjust linear pigment about a luminance pivot and scale the tangent slope. Supply Smooth LOD Blend to either control."
// @input n semantic="SurfaceNormal"
// @input contrast default=1 min=0 max=3
// @input pivot default=0.1 min=0.001 max=1
// @input strength default=1 min=0 max=4
// @input amount default=1 min=0 max=1
SurfaceMaterial sgDetailResponse(SurfaceMaterial surface,float3 n,float contrast,float pivot,float strength,float amount) {
    float t=saturate(amount);
    float y=dot(surface.albedo,float3(.2126,.7152,.0722));
    float gain=pow(max(1.e-5,y)/max(.001,pivot),clamp(contrast,0.,3.)-1.);
    surface.albedo=lerp(surface.albedo,saturate(surface.albedo*gain),t);
    float3 axis=n*dot(surface.normal,n);
    float3 v=axis+(surface.normal-axis)*lerp(1.,max(0,strength),t);
    surface.normal=dot(v,v)>1.e-10 ? normalize(v) : n;
    return surface;
}
