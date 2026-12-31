#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <vector>
#include <string>
namespace wave6 {
using U = uint32_t;
// Process-local replay controls. Excluded from settings, cache keys and scene IO.
inline int reviewMaterialLevel=-1;
inline int reviewVegetationView=-1;
struct Key {
    int x,y,z,lod; // signed brick coordinates at spacing 2^lod base steps
    bool operator==(const Key& k) const {return x==k.x && y==k.y && z==k.z && lod==k.lod;}
};
struct Job {
    Key key;
    U slot, seed, latentLod, components;
    U surface[4], solid[8]; // vector indices, x fastest, then y, then z
    float ox,oy,oz,step; // world origin and base pitch
    float gain; // latent chroma/brightness multiplier
    U layer, flags, reserved; // bit 0 of flags enables the surface
};
static_assert(sizeof(Job)==112);
struct Update { U first, count; }; // ranges in FP16 elements
struct Batch {
    const Job* jobs;
    U count;
    const uint16_t* features; // entire persistent latent atlas host mirror
    U halfCapacity;
    const Update* updates;
    U updateCount;
};
struct Sample { U color, relief, masks, emission; };
static_assert(sizeof(Sample)==16);
// World-space interpolation bounds (min xyz, max xyz), anchor and AO reach.
using EditRegion=std::array<float,8>;
static_assert(sizeof(EditRegion)==32);
struct Settings {
    bool enabled=false, decode=true;
    bool geology=false, granite=true, evaluation=true, normals=true;
    int generator=0; // 0 follows ISOLITH_GEO_GENERATOR, 1 P14b, 2 P7a
    int octaves=20, geoBatch=256, preset=0;
    float aoStrength=1, aoRadius=1, aoDirect=0;
    int aoQuality=1, refinement=0;
    float ambient=1, tiling=1;
    int density=170;
    // Separate representation. View and distance settings never enter a page key.
    bool vegetation=false;
    bool surfaceMaterials=true,geologicalBase=true;
    // Launch-time inspection must not change a saved recipe on its own.
    std::optional<bool> surfaceOverride,baseOverride;
    bool surfacesOn() const { return surfaceOverride.value_or(surfaceMaterials); }
    bool baseOn() const { return baseOverride.value_or(geologicalBase); }
    int vegetationView=0,vegetationLod=0;
    float vegetationNear=24,vegetationFar=55,vegetationStrength=1,vegetationVariation=.65f;
    float vegetationNormal=.3f,vegetationRough=.4f;
    int vegetationStyle=0;
    int vistaMode=0; // 0 legacy, 1 projected, 2 automatic
    float contactAmount=0.68f;
    float contactRadius=0.17f;
    float contactFalloff=1.5f;
    float contactDensity=0.85f;
    float contactCluster=0.7f;
    float contactFloor=0.38f;
    float canopyAO=0.75f;
    float canopyRough=0.42f;
    float vegetationFarLod=5,vegetationExtremeLod=9,soilInfluence=0,hueVariation=.18f;
    float granuleSize=2.8f,granuleIntensity=.46f,clusterVariation=.46f,albedoVariation=.29f;
    float vegetationMicro=.38f,geologySuppression=1.f;
    float vegetationBoostStart=3,vegetationBoostEnd=7,vegetationBoost=1,vegetationGrazing=0;
    bool automaticLod=false;
    float texelsPerPixel=1, lodBias=0;
    float bump=1, specular=.04f, azimuth=-44, elevation=37;
    std::array<float,5> intensity{1,1,1,1,1};
    std::array<float,4> params{1,1,1,1}, support{1,1,1,1};
    std::vector<EditRegion> dirty;
    // A user preference or startup override survives scene changes. Only
    // evaluation belongs to the material recipe and travels with the scene.
    std::optional<bool> editorEvaluation;
    bool simplifiedLighting() const { return editorEvaluation.value_or(evaluation); }
    bool isolated() const { return enabled && geology && (simplifiedLighting() || view!=0); }
    int lod=5, seed=7349, view=0, components=32;
    float gain=1;
    float ox=-1000,oy=-50,oz=-1000,step=2000.f/4096;
    U scene=1, geometry=1, source=1;
    std::string field;
    U requested=0, active=0, hits=0, generated=0, pending=0;
};
inline Settings settings;
}
