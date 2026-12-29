// Include after maskSample.hlsli and the independent color pool bindings.
// Convert world coordinates with this color grid's transform. Sparse
// coverage is reported before attachment rejection for inspection.
float3 colorSample(float3 worldPosition,out float coverage,out float dy,
                   out bool missing,out bool attached) {
    if (!colorBuckets || colorPitch<=0) {
        coverage=dy=0;
        missing=false;
        attached=false;
        return 0;
    }
    float3 grid=(worldPosition-colorOrigin)/colorPitch;
    return voxelFilter(colorData,colorBuckets,colorStride,grid,colorPitch,colorTolerance,
                       0,true,true,coverage,dy,missing,attached);
}
