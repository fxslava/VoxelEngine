#pragma once
#include "core/fields.h"
#include <utility>
#include <array>
#include <string>

namespace core::fields::geology {
// The prefix is part of the VVF1 descriptor. Keep user prose and renames
// independent of preset identity, without changing the existing file version.
inline constexpr const char* tags[]={
    "", "[geology:sandstone] ", "[geology:talus] ", "[geology:sand] ", "[geology:gravel] "
};
inline constexpr Point origin{-1000.f,-50.f,-1000.f};
inline constexpr float pitch=2000.f/512;
inline int preset(const Desc& d) {
    if(d.role==Role::Scalar)
        for(int i=1;i<=4;++i)
            if(d.description.compare(0,std::char_traits<char>::length(tags[i]),tags[i])==0) return i;
    return 0;
}
inline std::string notes(const Desc& d) {
    return d.description.substr(std::char_traits<char>::length(tags[preset(d)]));
}
inline void assign(Desc& d,int index) {
    d.description=tags[index]+notes(d);
    if(index) {
        if(d.origin!=origin || d.pitch()!=pitch) {
            d.origin=origin;
            d.resolution=2000.f/4096;
            d.lod=3;
        }
        d.fallback={};
        d.filter=Filter::Linear;
    }
}
inline bool compatibleGrid(const Desc& d) {
    return d.origin==origin && d.pitch()==pitch;
}
inline std::array<Id,4> bindings(const Library& db) {
    std::array<Id,4> ids{};
    for(const auto& d:db.list()) {
        const int layer=preset(d);
        if(layer && d.visible && compatibleGrid(d) && d.filter==Filter::Linear &&
           d.fallback[0]==0 && !ids[layer-1]) ids[layer-1]=d.id;
    }
    return ids;
}
// Only seed mapped Mountain inputs. Local snapshots, including intentional
// deletions of all fields, always take precedence over a launch-time seed.
struct Imported {};
inline bool loadSeed(Library& db,const std::filesystem::path& path) {
    Library candidate;
    if(!db.list().empty() || !candidate.load(path) || candidate.list().size()!=4) return false;
    const auto ids=bindings(candidate);
    for(Id id:ids) if(!id || !candidate.stats(id).pages) return false;
    db=std::move(candidate);
    return true;
}
}
