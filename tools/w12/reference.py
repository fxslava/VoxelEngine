"""Adapt immutable paired ISOLITH GLSL studies for DX12 calibration only."""
import argparse
import hashlib
from pathlib import Path
import re


def translate(path):
    source = path.read_text(encoding="utf-8")
    # We export unlit albedo and scalar height. Matrices in the study are
    # column-major constructors; DXC consumes rows, hence left multiply.
    source = source.split("#if ROCK_PASS == 2\nfloat heightAt")[0] + "\n#endif\n"
    source = re.sub(r"mat2\((.*)\)\*([pqz])", r"mul(\2,float2x2(\1))", source)
    for old, new in [
        ("vec3(100.0)", "100.xxx"), ("vec2(0.)", "float2(0.,0.)"),
        ("vec", "float"), ("mix(", "lerp("), ("fract(", "frac("),
        ("inversesqrt(", "rsqrt("), ("id!=a && id!=b", "any(id!=a) && any(id!=b)"),
        ("for(", "[loop] for("), ("VIEW_ZOOM       1.0", "VIEW_ZOOM       zoom"),
        ("VIEW_CENTER     float2(0.,0.)", "VIEW_CENTER     center.xz"),
        ("100.xxx", "float3(100.,100.,100.)"),
    ]:
        source = source.replace(old,new)
    return """#include "geoBench.hlsli"
#define iResolution float2(width,height)
""" + source + """
[numthreads(64,1,1)]
void Main(uint3 group: SV_GroupID, uint t: SV_GroupIndex) {
    uint i=group.x*64+t;
    float2 p=worldCoord(float2(i%width,i/width)+.5);
    float4 v=terrain(p);
    float strength=floor(v.z/2048.)/2047.;
    float3 field=float3(v.xy,fmod(v.z,2048.)/2047.);
    float3 albedo=sandstone(p,field)*lerp(1.,float3(.75,.595,.445),(1.-strength)*(1.-field.y));
    if(v.w>0.) albedo=lerp(albedo,sandColor(p,zoom*height),v.w);
    storeSample(i,albedo,v.x,0,0,v.y,v.w);
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checks = {name: h for h,name in (r.split("  ") for r in (args.archive / "SHA256SUMS").read_text().splitlines())}
    for shader in ("ref","tuned"):
        relative = f"math/{shader}.glsl"
        path = args.archive / relative
        if checks[relative] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"{path} differs from archive manifest")
        (args.output / f"{shader}.hlsl").write_text(translate(path),encoding="utf-8")
