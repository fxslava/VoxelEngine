#pragma once
#include <cstdint>
#include <vector>
#include <string>
namespace wave6 {
using U = uint32_t;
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
struct Settings {
    bool enabled=false, decode=true;
    int lod=5, seed=7349, view=0, components=32;
    float gain=1;
    float ox=-1000,oy=-50,oz=-1000,step=2000.f/4096;
    U scene=1, geometry=1, source=1;
    std::string field;
    U requested=0, active=0, hits=0, generated=0, pending=0;
};
inline Settings settings;
}
