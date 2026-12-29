"""Generate diagnostic shaders in private 53b0032 shader copies.

Use bake_us for IsoVoronoi through IsoHeight, detail_us for the last two.
The probes share production job addressing, fields and stores. They are
independent costs, not additive slices. Never rank these as candidates.
"""
from pathlib import Path


NOTES = {
    "IsoVoronoi": "Two warped rock layers, dense and slab searches with all three scores live. Includes six warp noise calls.",
    "IsoFractal": "Two primary 20-octave-at-default wave chains with production warp noise. Local cell centres stand in for ranked sites. No secondary overlap chains.",
    "IsoFracture": "Two fissures on adjacent proxy sites with hashed gaps, plus field-selected bedding and foliation. The proxy contact and exposure distributions differ from production.",
    "IsoScree": "Production deposit including stone and sand hierarchy under field masks. Hashed proxy rock height before erosion affects early exits.",
    "IsoPalette": "Field and conditional anchor lookup, mineral selection, and gamma encoding using a proxy cell anchor and uniformly hashed component.",
    "IsoHeight": "Production height projection including all morphology. Compiler may remove unused anchor, palette, and shading paths.",
    "IsoNormals": "Production Bake followed by Detail with only the axial gradient. Includes page lookup, shared tile, synchronization and stores.",
    "IsoAO": "Production Bake followed by Detail with only horizon visibility. Includes page lookup, shared tile, synchronization and stores. Requires nonzero AO quality.",
}
STAGES = list(NOTES)

# geoLayer's production preamble up to site selection supplies warp noise
# in both probes. Force output for both layers, without selecting one away.
_MORPHOLOGY = """
    GeoPair pair=(GeoPair)0;
    pair.a.score=pair.b.score=pair.third=1.e5;
    geoBlocks(pair,q,seed,false);
    geoBlocks(pair,q,seed^0x9fe5a9c7u,true);
    GeoObject rock;
    rock.h=pair.a.score+pair.b.score+pair.third;
    rock.key=pair.a.key^pair.b.key;
    rock.anchor=pair.a.d+pair.b.d;
    rock.component=0;
    return rock;
}
"""
_FRACTAL = """
    GeoSite centre=(GeoSite)0;
    centre.key=geoKey(int3(floor(q)),seed);
    centre.d=.5-frac(q);
    GeoObject rock=(GeoObject)0;
    rock.h=geoBlockHeight(centre,warp,octaves);
    return rock;
}
"""
_FISSURE = """
float probeFissure(float3 q,uint seed,float chance) {
    GeoPair pair=(GeoPair)0;
    int3 cell=int3(floor(q));
    pair.a.key=geoKey(cell,seed);
    pair.b.key=geoKey(cell+int3(1,0,0),seed);
    pair.a.d=.5-frac(q);
    pair.b.d=pair.a.d+float3(1,0,0)+.24*(geoRandom(pair.b.key)-.5);
    pair.b.score=1.5*geoUnit(geoAvalanche(pair.a.key));
    pair.third=pair.b.score+.3*geoUnit(geoAvalanche(pair.b.key));
    return geoFissure(pair,q,seed,chance);
}
"""

# All probe variants retain the production raw buffer indices. Store a
# small live result plus a bounded height for the untimed downstream use.
_PREFIX = """
    uint seed=meta.y;
    uint address=64*meta.x+lane;
    float3 world=p*geoBump.w;
    float3 q=world/128.;
    uint octaves=clamp(Fields.Load(8),1u,20u);
    w=max(0.,w);
    w/=max(1.,dot(w,1.));
    GeoControls controls=geoControls(w,asfloat(Fields.Load4(16)));
    int3 cell=int3(floor(q*10.));
    uint key=geoKey(cell,seed);
    float h=.06*(geoUnit(key)-.5);
    uint payload=0;
    uint tag=0;
"""
_TWO_LAYERS = """
    GeoObject a=geoLayer(world,seed,octaves,controls);
    GeoObject b=geoLayer(world,seed^0x7552649du,octaves,controls);
    h=a.h+b.h;
    payload=geoPack(float4(frac(a.anchor+b.anchor),0));
    tag=a.key^b.key;
"""
_BODIES = {
    "IsoVoronoi": _TWO_LAYERS,
    "IsoFractal": _TWO_LAYERS,
    "IsoFracture": """
    h-=controls.fractureDepth*.0045*(
        probeFissure(q*10.,seed,controls.fractureChance)+
        probeFissure(q*10.,seed^0x7552649du,controls.fractureChance));
    if(controls.bedding>0.) {
        float2 beds=geoBedding(q,h,seed);
        h-=controls.bedding*beds.y;
        tag=asuint(beds.x);
    }
    if(controls.foliation>0.) {
        float4 bands=geoFoliation(q,h,key,seed,0)*controls.foliation;
        payload=geoPack(float4(.5+bands.x,bands.zw,0));
        h-=bands.y;
    }
""",
    "IsoScree": """
    if(controls.deposit>0.) {
        GeoObject eroded=(GeoObject)0;
        eroded.h=h-.17*controls.loose;
        eroded.key=key;
        GeoObject winner=geoDeposit(q,eroded,controls.loose,controls.rounding,
            controls.sand,controls.infill,controls.warp,seed+37);
        h=lerp(h,winner.h,controls.deposit)+.017*controls.loose;
        payload=geoPack(float4(frac(winner.anchor),0));
        tag=winner.key^winner.component;
    }
""",
    "IsoPalette": """
    float4 localWeights=0.;
    [branch] if(any(w>0.)) localWeights=geoWeights((float3(cell)+.5)*(128./10.));
    float3 color=geoPalette(localWeights,key&3u,key,tag);
    payload=geoPack(float4(pow(saturate(color),1./2.2),0));
""",
}
_STORE = """
    RWRawBuffers[materialId].Store4(address*16,uint4(payload,0xff808080,geoPack(w),tag));
    RWRawBuffers[extraData].Store(address*4,asuint(saturate(.5+4.*h)));
}
"""


def isolate(folder: Path, name: str):
    """Rewrite a fresh shader copy only. Fail if the baseline markers drift."""
    if name not in STAGES:
        raise ValueError(name)
    if name in ("IsoNormals", "IsoAO"):
        path = folder / "geoDetail.hlsl"
        code = path.read_text()
        if name == "IsoNormals":
            begin = code.index("    float occ=0;")
            loop = code.index("    [loop]", begin)
            end = code.index("        if(!geoQuality", loop)
            pack = code.index("    uint3 encoded=", end)
            code = (code[:begin] + "    const uint count=3;\n" + code[loop:end]
                    + "    }\n    const float visibility=1.;\n" + code[pack:])
        else:
            begin = code.index("        if(j<3) {")
            end = code.index("        if(!geoQuality", begin)
            code = code[:begin] + code[end:]
        path.write_text(code)
        return

    bake = folder / "geoBake.hlsl"
    code = bake.read_text()
    if name == "IsoHeight":
        end = code.index("    uint color=geoPack(")
        bake.write_text(code[:end] + """
    RWRawBuffers[materialId].Store4(address*16,uint4(0,0xff808080,0,0));
    RWRawBuffers[extraData].Store(address*4,asuint(s.height));
}
""")
        return

    if name in ("IsoVoronoi", "IsoFractal"):
        gen = folder / "geoGenerator.hlsli"
        src = gen.read_text()
        begin = src.index("    GeoPair pair=", src.index("GeoObject geoLayer("))
        end = src.index("// STRATA 2.", begin)
        body = _MORPHOLOGY if name == "IsoVoronoi" else _FRACTAL
        gen.write_text(src[:begin] + body + src[end:])
    if name == "IsoFracture":
        begin = code.index("[numthreads(")
        code = code[:begin] + _FISSURE + code[begin:]
    bake.write_text(code[:code.index("    GeoSample s=")] + _PREFIX + _BODIES[name] + _STORE)
