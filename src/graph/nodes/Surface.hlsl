#include "Blend.hlsli"

// @node id="Material.Make" name="Make Surface Material" category="Material" domain="Material"
// @input albedo editor="color" default="0.5,0.5,0.5"
// @input n semantic="SurfaceNormal"
// @input height default=0.5
// @input rough default=0.7 min=0 max=1
// @input ao default=1 min=0 max=1
SurfaceMaterial sgMake(float3 albedo,float3 n,float height,float rough,float ao,float metal) {
    SurfaceMaterial m={albedo,n,height,rough,ao,metal,float3(0,1,0),float3(1,0,0)};
    return m;
}

// @node id="Material.Break" name="Break Surface Material" category="Material" domain="Material"
void sgBreak(SurfaceMaterial m,out float3 albedo,out float3 n,out float height,out float rough,out float ao,out float metal) {
    albedo=m.albedo;n=m.normal;height=m.height;rough=m.roughness;ao=m.ao;metal=m.metallic;
}

// @node id="Material.Normal" name="Normal Blend" category="Material" domain="Material"
// @input t min=0 max=1 default=0.5
float3 sgNormalBlend(float3 a,float3 b,float t) { return sgUnit(lerp(a,b,t),a); }

// @node id="Material.Blend" name="Material Blend" category="Material" domain="Material"
// @input t min=0 max=1 default=0.5
SurfaceMaterial sgMaterialBlend(SurfaceMaterial a,SurfaceMaterial b,float t) {
    return sgCombine(a,b,b,float3(1-saturate(t),saturate(t),0));
}

// @node id="Material.Height" name="Height Blend" category="Material" domain="Material"
// @input mask semantic="VoxelMask"
// @input contrast min=0 default=1.6 max=8
// @input width min=0.001 default=0.32 max=2
SurfaceMaterial sgHeightBlend(SurfaceMaterial a,SurfaceMaterial b,float4 mask,float contrast,float width) {
    return sgCombine(a,b,b,sgPriority(float3(mask.xy,0),float3(a.height,b.height,0),contrast,width));
}

// @node id="Material.Scales" name="MultiScale Tiling" category="Material" domain="Material"
// @input influence default="0.4,0.36,0.24" min=0 max=1
// @input variation default=0.5 min=0 max=1
// @input contrast min=0 max=8 default=1.8
// @input width min=0.001 max=2 default=0.3
SurfaceMaterial sgScales(SurfaceMaterial micro,SurfaceMaterial middle,SurfaceMaterial macro,float3 influence,
                         float variation,float contrast,float width) {
    float3 w=influence*lerp(float3(1.35,1,.55),float3(.65,1,1.45),saturate(variation));
    return sgCombine(micro,middle,macro,sgPriority(w,float3(micro.height,middle.height,macro.height),contrast,width));
}

// @node id="Material.Output" name="Surface Material Output" category="Material" domain="Material"
// @input gain default=1 min=0 max=4
SurfaceMaterial sgOutput(SurfaceMaterial m,float gain) {
    m.albedo*=gain;
    return m;
}
