// Stateless nodes in this file can be used by any domain with matching semantics.
// @node id="Math.Add" name="Add" category="Math"
float sgAdd(float a, float b) { return a+b; }

// @node id="Math.Subtract" name="Subtract" category="Math"
float sgSubtract(float a, float b) { return a-b; }

// @node id="Math.Multiply" name="Multiply" category="Math"
float sgMultiply(float a, float b) { return a*b; }

// @node id="Math.Divide" name="Divide" category="Math"
float sgDivide(float a, float b) { return abs(b)<1e-8 ? 0 : a/b; }

// @node id="Math.Min" name="Min" category="Math"
float sgMin(float a, float b) { return min(a,b); }

// @node id="Math.Max" name="Max" category="Math"
float sgMax(float a, float b) { return max(a,b); }

// @node id="Math.Clamp" name="Clamp" category="Math"
float sgClamp(float x, float lo, float hi) { return clamp(x,lo,hi); }

// @node id="Math.Saturate" name="Saturate" category="Math"
float sgSaturate(float x) { return saturate(x); }

// @node id="Math.Lerp" name="Lerp" category="Math"
float sgLerp(float a, float b, float t) { return lerp(a,b,t); }

// @node id="Math.Smoothstep" name="Smoothstep" category="Math"
float sgSmoothstep(float lo, float hi, float x) { return smoothstep(lo,hi,x); }

// @node id="Math.Remap" name="Remap" category="Math"
float sgRemap(float x, float a, float b, float c, float d) { return abs(b-a)<1e-8 ? c : lerp(c,d,(x-a)/(b-a)); }

// @node id="Parameter.Scalar" name="Scalar Parameter" category="Parameters"
float sgScalar(float value) { return value; }

// @node id="Parameter.Vector" name="Vector Parameter" category="Parameters"
float3 sgVector(float3 value) { return value; }

// @node id="Parameter.Color" name="Color Parameter" category="Parameters"
// @input value editor="color" default="1,1,1"
float3 sgColor(float3 value) { return value; }

// @node id="Parameter.Texture" name="Texture Parameter" category="Parameters"
Texture2D sgTexture(Texture2D image) { return image; }

// @node id="Sample.Texture" name="Texture Sample" category="Sampling"
// @doc "Explicit mip level, wrapping linear filtering."
float4 sgSample(Texture2D image, SamplerState filterMode, float2 uv, float mip) {
    return image.SampleLevel(filterMode,uv,mip);
}

// @node id="Coordinates.Scale" name="World Scale" category="Coordinates"
// @input p semantic="WorldPosition"
// @input metres min=0.001 default=1
float3 sgScale(float3 p, float metres) { return p/max(0.001, metres); }

// @node id="Coordinates.Transform" name="Position Transform" category="Coordinates"
// @input p semantic="WorldPosition"
// @input scale default="1,1,1"
float3 sgTransform(float3 p, float3 scale, float3 offset) { return p*scale+offset; }

// @node id="UV.Rotate" name="Texture Rotation" category="Coordinates"
float2 sgRotate(float2 uv, float degrees) {
    float a=radians(degrees);
    return float2(cos(a)*uv.x-sin(a)*uv.y,sin(a)*uv.x+cos(a)*uv.y);
}

// @node id="UV.Scale" name="Texture Scale" category="Coordinates"
// @input scale default="1,1"
float2 sgUVScale(float2 uv, float2 scale) { return uv*scale; }

// @node id="UV.Offset" name="Texture Offset" category="Coordinates"
float2 sgUVOffset(float2 uv, float2 offset) { return uv+offset; }

float sgHash(float3 p) {
    p=frac(p*float3(.1031,.1030,.0973));
    p+=dot(p,p.yzx+33.33);
    return frac((p.x+p.y)*p.z);
}

// @node id="Variation.Noise" name="Deterministic Noise" category="Variation"
// @input p semantic="WorldPosition"
// @input frequency default=0.1
float sgNoise(float3 p,float frequency) {
    float3 i=floor(p*frequency),f=frac(p*frequency);
    f=f*f*(3-2*f);
    float v=0;
    [unroll] for(int k=0;k<8;k++) {
        float3 b=float3(k&1,(k>>1)&1,k>>2);
        float3 w=lerp(1-f,f,b);
        v+=w.x*w.y*w.z*sgHash(i+b);
    }
    return v;
}

// @node id="Context.Position" name="World Position" category="Context"
// @input value semantic="WorldPosition"
float3 sgPosition(float3 value) { return value; }

// @node id="Context.Normal" name="Surface Normal" category="Context"
// @input value semantic="SurfaceNormal"
float3 sgNormal(float3 value) { return value; }

// @node id="Context.UV" name="Texture Coordinates" category="Context"
// @input value semantic="UV"
float2 sgUV(float2 value) { return value; }

// @node id="Context.Slope" name="Terrain Slope" category="Context"
// @input value semantic="Slope"
float sgSlope(float value) { return value; }

// @node id="Context.Elevation" name="Elevation" category="Context"
// @input value semantic="Elevation"
float sgElevation(float value) { return value; }

// @node id="Context.Mask" name="Voxel Mask" category="Context"
// @input value semantic="VoxelMask"
float4 sgMask(float4 value) { return value; }
