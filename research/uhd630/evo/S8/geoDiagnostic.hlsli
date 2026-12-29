#ifndef ISOLITH_GEO_DIAGNOSTIC
#define ISOLITH_GEO_DIAGNOSTIC
// Visualize the actual atlas payload after the same trilinear and inter-LOD
// filtering as shading. The bytes written to the screenshot are linear in
// mask strength. Magenta marks an unresolved footprint, never bare bedrock.
float4 geoDiagnostic(uint view,float4 weights,bool resident,uint palette) {
    if(!resident) return w6Diagnostic(float3(1,0,1));
    float4 w=weights/max(1.,dot(weights,1.));
    float bed=saturate(1.-dot(w,1.));
    float3 rgb;
    if(view==36) {
        // B marks a valid palette pixel. Six codes per ID tolerate rounding.
        rgb=float3(3+6*palette,255,255)/255.;
    } else if(view>=31) {
        rgb=bed.xxx;
        if(view>31) rgb=w[view-32].xxx;
    } else {
        const float3 base=float3(72,76,88);
        const float3 ridge=float3(255,98,74);
        const float3 talus=float3(82,146,255);
        const float3 sand=float3(255,211,61);
        const float3 gravel=float3(36,211,169);
        rgb=base*bed+ridge*w.x+talus*w.y+sand*w.z+gravel*w.w;
        if(view==30) {
            float peak=max(bed,max(max(w.x,w.y),max(w.z,w.w)));
            rgb=peak==bed?base:peak==w.x?ridge:peak==w.y?talus:peak==w.z?sand:gravel;
        }
        rgb/=255.;
    }
    return w6Diagnostic(pow(saturate(rgb),2.2));
}
#endif
