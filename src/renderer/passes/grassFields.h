#pragma once
#include "core/fields.h"
#include "material/proceduralAssets.h"
#include "renderer/passes/grassZones.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <set>

namespace renderer::grass {
// Independent of the selected diagnostic field. One optional sparse correction
// per consumer, using the first visible matching field in stable ID order.
struct Correction {
    float origin[3]{}, pitch=1;
    uint32_t offset=0, buckets=0, linear=0, pad=0;
};
static_assert(sizeof(Correction)==32);
class GrassFields {
    using U=uint32_t;
    using Key=core::fields::Key;
    struct Bucket { Key key; U offset; };
    static_assert(sizeof(Bucket)==16);
    uint64_t cursor=0;
    float eyeX=0,eyeY=0,eyeZ=0;
    bool spatial=false,voxelPlacement=false;
    bool limited=false;
    struct Selection {
        core::fields::Desc desc;
        std::map<Key,uint64_t> rows;
    } masks,colors;
    std::vector<U> tintRevisions;
    std::vector<core::fields::Change> tintChanges;
    U serial=0;
    std::vector<isolith::materials::Assignment> distributions;
    std::set<core::fields::Id> colorSources;
    std::map<uint64_t,Selection> assigned;
    uint64_t document=0,revision=0;
public:
    // An explicit stack with no active rules is a deliberate empty surface.
    // Only old documents with no distribution rows get implicit grass.
    bool suppressImplicitGrass() const { return !vegetation.pad && !distributions.empty(); }
    static constexpr U maxMeshLayers=16;
    struct MeshLayer {
        std::string uri;
        U address;
    };
    std::vector<MeshLayer> meshes;
    float bladeScale=1;
    U densityPages=0,colorPages=0;
private:
    struct Rule {
        Correction mask;
        U channel=0,flags=0;
        float density=0,fallback=0;
        float minY=0,maxY=1,bottom=0,top=0; // cosine of slope, elevation
        Correction paint;
        core::fields::Value neutral{};
        float scaleLo=1,scaleHi=1,yawMin=0,yawMax=0;
        float inherit=1;
        U hasPaint=0,transform=0;
        float alignment=-1;
    };
    static_assert(sizeof(Rule)==144 && offsetof(Rule,alignment)==140);
    void append(Correction& out,const core::fields::Desc& d,Selection& selected,bool signedEdit=false) {
        auto& db=core::fields::library();
        auto pages=db.directory(d.id);
        if(pages.empty()) return;
        // Each page costs at most 4 hash entries and 256 data bytes.
        // Leave the original selection pending when the frame budget is full.
        constexpr U budget=64u<<20;
        const auto limit=std::min({d.gpuPages,16384u,(budget-U(bytes.size()))/320u});
        if(!limit) return;
        if(pages.size()>limit) {
            limited=true;
            auto distance=[&](Key k) {
                const float x=d.origin[0]+(4.f*k.x+2.f)*d.pitch()-eyeX;
                const float y=spatial ? d.origin[1]+(4.f*k.y+2.f)*d.pitch()-eyeY : 0;
                const float z=d.origin[2]+(4.f*k.z+2.f)*d.pitch()-eyeZ;
                return x*x+y*y+z*z;
            };
            std::partial_sort(pages.begin(),pages.begin()+limit,pages.end(),
                [&](const auto& a,const auto& b){
                    const auto lhs=distance(a.key),rhs=distance(b.key);
                    return lhs==rhs ? a.key<b.key : lhs<rhs;
                });
            pages.resize(limit);
        }
        selected.desc=d;
        std::copy_n(d.origin.data(),3,out.origin);
        out.pitch=d.pitch();
        out.linear=d.filter==core::fields::Filter::Linear;
        out.offset=U(bytes.size());
        out.buckets=2;
        while(out.buckets<2*pages.size()) out.buckets*=2;
        bytes.resize(bytes.size()+sizeof(Bucket)*out.buckets);
        for(auto& page:pages) {
            Key k=page.key;
            U slot=(U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u)&(out.buckets-1);
            // Payloads are 256 bytes. For a table with >=16 buckets the
            // low byte of every valid offset can be zero.
            for(;;) {
                U occupied;
                std::memcpy(&occupied,bytes.data()+out.offset+slot*16+12,sizeof(occupied));
                if(!occupied) break;
                slot=(slot+1)&(out.buckets-1);
            }
            core::fields::Page payload;
            if(!db.readRevision(d.id,page,payload)) continue;
            selected.rows.emplace(k,page.revision);
            const Bucket entry{k,U(bytes.size())};
            std::memcpy(bytes.data()+out.offset+slot*16,&entry,sizeof(entry));
            // Four UNORM8 channels. Encode signed density relative to neutral
            // using a symmetric scale so the midpoint stays exact.
            for(auto& value:payload) {
                if(signedEdit) value[0]*=254.f/255.f;
                for(float v:value) bytes.push_back(uint8_t(v*255+.5f));
            }
        }
    }
    // Diff the admitted pages, including eviction of an old correction
    // when an edit or a camera move changes the near set.
    void replace(GrassZones& zones,Selection& prior,Selection& next,bool distribution=false) {
        using namespace core::fields;
        auto dirty=[&](const Desc& d,Key k) {
            const float edge=4*d.pitch(),halo=d.filter==Filter::Linear ? d.pitch() : 0;
            const float x=d.origin[0]+k.x*edge,y=d.origin[1]+k.y*edge,z=d.origin[2]+k.z*edge;
            if(distribution || d.role==Role::Vegetation) {
                ++densityPages;
                // Bit four rechecks admission only. Do not evict geometry.
                zones.invalidate(x-halo,y-halo,z-halo,x+edge+halo,y+edge+halo,z+edge+halo,16);
            } else {
                ++colorPages;
                tintChanges.push_back({d.id,d.role,0,{x-halo,y-halo,z-halo},{x+edge+halo,y+edge+halo,z+edge+halo}});
            }
        };
        const auto& a=prior.desc;
        const auto& b=next.desc;
        const bool same=a.id==b.id && a.origin==b.origin && a.pitch()==b.pitch() && a.filter==b.filter;
        for(auto& row:prior.rows)
            if(!same || !next.rows.count(row.first)) dirty(a,row.first);
        for(auto& row:next.rows) {
            auto old=prior.rows.find(row.first);
            if(!same || old==prior.rows.end() || old->second!=row.second) dirty(b,row.first);
        }
        prior=std::move(next);
    }
public:
    Correction vegetation,color;
    std::vector<uint8_t> bytes;
    bool update(GrassZones& zones,float x,float z,float y=std::numeric_limits<float>::quiet_NaN()) {
        densityPages=colorPages=0;
        using namespace core::fields;
        auto& db=library();
        const bool useY=std::isfinite(y);
        bool rebuild=limited && (spatial!=useY || std::abs(eyeX-x)>2 || std::abs(eyeZ-z)>2 ||
                                 (useY && std::abs(eyeY-y)>2));
        namespace pm=isolith::materials;
        std::set<Id> newOverrides;
        if(revision!=pm::revision()) {
            revision=pm::revision();
            const auto& stack=pm::current();
            const bool changedMode=voxelPlacement!=stack.voxelPlacement;
            if(changedMode || distributions!=stack.distributions || document!=pm::document()) {
                voxelPlacement=stack.voxelPlacement;
                // Rebinding a color field, or changing terrain influence, does
                // not change root identity or blade geometry. Drop tint stamps.
                bool placement=changedMode || document!=pm::document() || distributions.size()!=stack.distributions.size();
                if(!placement) {
                    for(size_t i=0;i<distributions.size();++i) {
                        auto& a=distributions[i];
                        const auto& b=stack.distributions[i];
                        a.vegetationColor=b.vegetationColor;
                        a.inheritance=b.inheritance;
                        // Binding a zero-coverage overlay leaves old admissions valid.
                        // The directory diff invalidates just written voxels.
                        if(!a.field && b.densityOverride && b.field && db.get(b.field).role==Role::Pair) {
                            newOverrides.insert(b.field);
                            a.field=b.field;
                            a.densityOverride=true;
                            a.invert=b.invert;
                            a.channel=b.channel;
                        }
                        if(a!=b) {placement=true; break;}
                    }
                }
                if(placement) zones.reset();
                else tintChanges.push_back({0,Role::Color,0,{-1e9f,-1e9f,-1e9f},{1e9f,1e9f,1e9f}});
                distributions=stack.distributions;
                document=pm::document();
                rebuild=true;
            }
            // Surface color (field 0) uses the imported VVC. Only bound
            // volume fields leave the legacy grass correction path. Reserve
            // them even when disabled so a hidden layer cannot leak through.
            std::set<Id> sources;
            for(const auto& row:stack.colors) if(row.field) sources.insert(row.field);
            for(const auto& row:distributions) if(row.vegetationColor) sources.insert(row.vegetationColor);
            if(sources!=colorSources) {
                colorSources=std::move(sources);
                rebuild=true;
            }
        }
        for(const auto& edit:db.changes(cursor)) {
            if(!edit.id || edit.role==Role::Vegetation || edit.role==Role::Colormap) rebuild=true;
            for(const auto& row:distributions) {
                if(edit.id && row.field!=edit.id && row.vegetationColor!=edit.id) continue;
                rebuild=true;
                // Field metadata events span the entire domain, even for an
                // empty page directory. Hiding or removing a mask and changing
                // the default must retire the previous admission everywhere.
                if(row.field && (!edit.id || row.field==edit.id) &&
                   !newOverrides.count(edit.id) && edit.lo[0]==-std::numeric_limits<float>::max()) {
                    zones.invalidate(edit.lo[0],edit.lo[2],edit.hi[0],edit.hi[2],16);
                    break;
                }
            }
            for(const auto& row:pm::current().colors) {
                if(!row.enabled || row.weight<=0) continue;
                if(edit.id && row.field!=edit.id && row.mask!=edit.id) continue;
                tintChanges.push_back(edit);
                break;
            }
        }
        if(!rebuild) return false;
        limited=false;
        Selection nextMasks,nextColors;
        spatial=useY;
        eyeX=x; eyeY=useY ? y : 0; eyeZ=z;
        bytes.clear();
        vegetation={}; color={};
        meshes.clear();
        bladeScale=1;
        std::vector<const pm::Assignment*> active;
        for(auto& row:distributions) if(row.enabled && row.uri==pm::grassUri && row.weight>0) {
            active.push_back(&row);
            bladeScale=std::max(bladeScale,row.scaleMax);
        }
        vegetation.pad=U(active.size());
        for(auto& row:distributions) {
            if(!row.enabled || row.weight<=0 || row.uri.compare(0,7,"dist://") || meshes.size()>=maxMeshLayers) continue;
            meshes.push_back({row.uri,U(active.size()*sizeof(Rule))});
            active.push_back(&row);
        }
        std::vector<Rule> rules(active.size());
        bytes.resize(sizeof(Rule)*rules.size());
        std::map<Id,Correction> locations;
        auto bind=[&](const Desc& d,bool density) {
            if(!locations.count(d.id)) {
                Selection next;
                append(locations[d.id],d,next);
                replace(zones,assigned[d.id],next,density);
            }
            return locations[d.id];
        };
        constexpr float radians=.01745329252f;
        // An exact zero lets a vertical face pass either inclusive 90-degree boundary.
        const auto slopeCosine=[&](float degrees) {
            return degrees==90 ? 0.f : std::cos(degrees*radians);
        };
        for(size_t index=0;index<active.size();++index) {
            const auto& row=*active[index];
            auto& rule=rules[index];
            rule.density=row.weight;
            rule.minY=slopeCosine(row.slopeMax);
            rule.maxY=slopeCosine(row.slopeMin);
            rule.alignment=row.surfaceAlignment;
            rule.bottom=row.elevationMin;
            rule.top=row.elevationMax;
            rule.inherit=row.inheritance;
            rule.scaleLo=row.scaleMin;
            rule.scaleHi=row.scaleMax;
            rule.yawMin=row.yawMin*radians;
            rule.yawMax=row.yawMax*radians;
            rule.transform=row.scaleMin!=1 || row.scaleMax!=1 || row.yawMin!=0 || row.yawMax!=0;
            if(row.vegetationColor) {
                const auto d=db.get(row.vegetationColor);
                if(d.id && d.visible && (d.role==Role::Color || d.role==Role::Colormap)) {
                    rule.hasPaint=1;
                    rule.paint=bind(d,false);
                    rule.neutral=d.fallback;
                }
            }
            if(index<vegetation.pad && (rule.hasPaint || rule.transform || rule.inherit!=1))
                color.pad=1; // optional blade shading and transform path
            if(row.exterior && (!row.field || row.densityOverride)) rule.flags|=8u;
            if(!row.field) continue;
            const auto d=db.get(row.field);
            rule.flags|=2u|unsigned(row.invert)|(row.densityOverride?4u:0u);
            if(!d.id || !d.visible || d.role==Role::Color || d.role==Role::Colormap || row.channel>=unsigned(channels(d.role))) {rule.density=0; continue;}
            rule.channel=row.channel;
            rule.fallback=d.fallback[row.channel];
            rule.mask=bind(d,true);
        }
        if(!rules.empty()) std::memcpy(bytes.data(),rules.data(),rules.size()*sizeof(Rule));
        for(auto it=assigned.begin();it!=assigned.end();) {
            if(!locations.count(it->first)) it=assigned.erase(it);
            else ++it;
        }
        for(auto& d:db.list()) if(d.visible) {
            if(d.role==Role::Vegetation && !locations.count(d.id) && !vegetation.buckets) append(vegetation,d,nextMasks,true);
            if(d.role==Role::Colormap && !colorSources.count(d.id) && !color.buckets) append(color,d,nextColors);
        }
        replace(zones,masks,nextMasks);
        replace(zones,colors,nextColors);
        return true;
    }
    void tag(std::vector<Chunk>& chunks,float edge,const float* worldMin=nullptr) {
        if(tintRevisions.empty() && tintChanges.empty()) return;
        tintRevisions.resize(chunks.size());
        if(!tintChanges.empty()) ++serial;
        for(size_t i=0;i<chunks.size();++i) {
            auto& c=chunks[i];
            for(auto& edit:tintChanges) {
                const auto touches=[&](int cell,unsigned axis) {
                    const float start=(worldMin ? worldMin[axis] : 0.f)+cell*edge;
                    return start<=edit.hi[axis]+.25f && start+edge>=edit.lo[axis]-.25f;
                };
                if(touches(c.x,0) && touches(c.z,2) && (!worldMin || touches(c.y,1))) {
                    tintRevisions[i]=serial;
                    break;
                }
            }
            c.reserved=tintRevisions[i];
        }
        tintChanges.clear();
    }
};
}
