#pragma once
#include "material/geologySource.h"
#include "material/vistaMix.h"
#include "core/grassSettings.h"
#include <cstdlib>

namespace wave6 {
// Immutable, word-addressed extension of the fenced material input snapshot.
// Per-surface orientation and authored tint are deliberately late bound: a
// volume brick may intersect both sides of the same rock.
class VegetationUpload {
    using Assignment=isolith::materials::Assignment;
    using Id=core::fields::Id;
    using Point=core::fields::Point;
    using Asset=isolith::vegetation::Asset;
    using Row=std::array<U,32>;
    std::vector<Assignment> previous;
    std::map<Id,StackUpload::Mask> masks;
    std::array<float,3> lastColor{};
    uint64_t assets=0,document=0,cursor=0;
    U supportEpoch=0;
    bool enabled=false,voxel=false;
    float lastPitch=0;
    std::shared_ptr<core::masks::Store> surface;
    std::vector<U> heightMask;
    // Only the legacy heightfield mode uses the original VVM1 suitability
    // source. Keep its attachment height so a passage below a meadow cannot
    // inherit meadow coverage. No visible near-grass buffer is referenced.
    void readSurface() {
        heightMask.clear();
        if(!surface || !surface->header().surface || surface->index().empty()) return;
        const auto h=surface->header();
        int x0=INT32_MAX,z0=INT32_MAX,x1=INT32_MIN,z1=INT32_MIN;
        for(auto& item:surface->index()) if(!item.key.group) {
            x0=std::min(x0,item.key.x); z0=std::min(z0,item.key.z);
            x1=std::max(x1,item.key.x); z1=std::max(z1,item.key.z);
        }
        if(x1<x0 || z1<z0) return;
        const int64_t nx=4*(int64_t(x1)-x0+1),nz=4*(int64_t(z1)-z0+1);
        if(nx>16384 || nz>16384 || nx*nz>8388608) return;
        heightMask={bits(h.origin[0]+x0*4.f*h.pitch),bits(h.origin[2]+z0*4.f*h.pitch),bits(h.pitch),
                    bits(core::masks::view().options.tolerance),U(nx),U(nz)};
        heightMask.resize(6+2*nx*nz);
        for(auto& item:surface->index()) {
            auto k=item.key;
            if(k.group) continue;
            core::masks::Page p;
            if(!surface->read(k,p)) { heightMask.clear(); return; }
            for(U i=0;i<64;++i) if(p.support&(uint64_t(1)<<i)) {
                U x=4*(k.x-x0)+(i&3),z=4*(k.z-z0)+((i>>2)&3);
                U index=6+2*(x+U(nx)*z);
                heightMask[index]=256|(core::masks::unpackColor(p,h.codec!=0,i)&255u);
                heightMask[index+1]=bits(h.origin[1]+h.pitch*(4.f*k.y+p.height[i&15]/1024.f));
            }
        }
    }
    float reach=0;
    static U bits(float f) { U v; std::memcpy(&v,&f,4); return v; }
    static float cosine(float degrees) {
        return degrees==90 ? 0.f : std::cos(degrees*.01745329252f);
    }
    static float latticePitch() {
        if(auto value=std::getenv("ISOLITH_GRASS_DENSITY")) {
            const float d=std::strtof(value,nullptr);
            if(d>=.01f && d<=400) return 1/std::sqrt(d);
        }
        return .24f;
    }
    static bool sameRecipe(Assignment a,const Assignment& b) {
        // Assignment of an empty overlay, or splitting a shared channel
        // into an identical private copy, does not change cached coverage.
        // The sparse masks themselves are sampled from this frame's snapshot.
        a.field=b.field; a.invert=b.invert; a.channel=b.channel;
        a.vegetationColor=b.vegetationColor; a.densityOverride=b.densityOverride;
        a.locked=b.locked; a.name=b.name;
        return a==b;
    }
    static U linear(float x) { return U(std::clamp(x,0.f,1.f)*255+.5f); }
    // Integrate once at full resolution. The RGBA8 mip tail may have
    // alpha zero even though many fine texels carry a non-zero fraction.
    struct Moments {
        U albedo=0,normalTint=0;
        float alpha=0;
    };
    std::map<std::string,Moments> integrals;
    static Moments integrate(const isolith::vegetation::Model& m) {
        if(m.albedo.empty() || m.normalTint.size()!=m.albedo.size())
            throw std::invalid_argument("Invalid top-down material channels");
        uint64_t mass=0;
        uint64_t rgb[3]{},nt[4]{};
        for(size_t i=0;i<m.albedo.size();i++) {
            const U a=m.albedo[i]>>24;
            mass+=a;
            for(int j=0;j<3;j++) rgb[j]+=a*((m.albedo[i]>>(8*j))&255);
            for(int j=0;j<4;j++) nt[j]+=a*((m.normalTint[i]>>(8*j))&255);
        }
        Moments result;
        if(mass) {
            result.alpha=float(double(mass)/(255.*m.albedo.size()));
            result.albedo=linear(result.alpha)<<24;
            for(int i=0;i<3;i++) result.albedo|=U((rgb[i]+mass/2)/mass)<<(8*i);
            for(int i=0;i<4;i++) result.normalTint|=U((nt[i]+mass/2)/mass)<<(8*i);
        }
        return result;
    }
    U appendImage(const isolith::vegetation::Footprint& fp) {
        // Skip source levels finer than 256. The complete original and all
        // offline levels remain in the asset, never modified by this upload.
        const U start=U(words.size());
        for(auto& m:fp.mips) {
            if(m.width>256 || m.height>256) continue;
            words.insert(words.end(),{0,m.width,m.height,0});
        }
        size_t i=start;
        for(auto& m:fp.mips) {
            if(m.width>256 || m.height>256) continue;
            if(size_t(m.width)*m.height!=m.albedo.size() || m.normalTint.size()!=m.albedo.size())
                throw std::invalid_argument("Invalid top-down material mip");
            words[i]=U(words.size());
            for(size_t t=0;t<m.albedo.size();++t)
                words.insert(words.end(),{m.albedo[t],m.normalTint[t]});
            if(!m.vista.empty()) {
                if(m.vista.size()!=m.albedo.size()) throw std::invalid_argument("Invalid Vista channel");
                words[i+3]=U(words.size());
                words.insert(words.end(),m.vista.begin(),m.vista.end());
            }
            i+=4;
        }
        return start;
    }
    // Each record is four independently filtered slices normal to a
    // planting axis. Reduce the two tangent dimensions only. Reducing a
    // full volume would erase thin masks and paint the opposite wall.
    void appendPlanes(const StackUpload::Mask& m,bool color) {
        using Slice=std::array<float,4>;
        using Tile=std::array<Slice,4>;
        using Plane=std::map<core::fields::Key,Tile>;
        const float coarsePitch=lastPitch/4;
        const float fieldPitch=m.desc.pitch();
        if(m.pages.empty() || coarsePitch<=fieldPitch) return;
        U levels=0;
        for(float width=fieldPitch;width<coarsePitch && levels<8;width*=4) ++levels;
        const U table=U(words.size());
        words[m.location+7]=table;
        words.push_back(levels);
        words.resize(table+1+6*levels);
        Slice base=m.desc.fallback;
        if(color) for(int c=0;c<3;c++) base[c]*=base[3];
        for(int axis=0;axis<3;++axis) {
            Plane tiles;
            for(const auto& [k,p]:m.pages) {
                const int q[]={k.x,k.y,k.z};
                auto& tile=tiles[{q[(axis+1)%3],q[(axis+2)%3],q[axis]}];
                for(int j=0;j<64;j++) {
                    const int layer[]={j&3,j>>4,(j>>2)&3};
                    const U data=p.data[j];
                    const float alpha=(data>>24)/255.f;
                    for(int c=0;c<4;c++) {
                        const float v=((data>>(8*c))&255u)/255.f;
                        tile[layer[axis]][c]+=((color && c<3 ? v*alpha : v)-base[c])/16;
                    }
                }
            }
            for(U level=0;level<levels;level++) {
                U capacity=2;
                while(capacity<2*tiles.size()) capacity*=2;
                const U start=U(words.size());
                const U index=table+1+2*(axis*levels+level);
                words[index]=start;
                words[index+1]=capacity-1;
                words.resize(start+4*capacity);
                Plane parents;
                for(const auto& [k,tile]:tiles) {
                    U bucket=(U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u)&(capacity-1);
                    while(words[start+4*bucket+3]) bucket=(bucket+1)&(capacity-1);
                    const U entry=start+4*bucket;
                    words[entry]=U(k.x); words[entry+1]=U(k.y); words[entry+2]=U(k.z);
                    words[entry+3]=U(words.size());
                    Tile* parent=level+1<levels ? &parents[{k.x>>2,k.y>>2,k.z}] : nullptr;
                    for(int j=0;j<4;j++) for(int c=0;c<4;c++) {
                        // Missing children contribute the field default.
                        words.push_back(bits(base[c]+tile[j][c]));
                        if(parent) (*parent)[j][c]+=tile[j][c]/16;
                    }
                }
                tiles.swap(parents);
            }
        }
    }
    U mask(Id id,bool color,unsigned lane,std::set<Id>& used,const std::set<Id>& refresh) {
        using namespace core::fields;
        if(!id) return 0;
        const auto d=library().get(id);
        if(!d.id || !d.visible || lane>=unsigned(channels(d.role)) ||
           (d.role==Role::Color || d.role==Role::Colormap)!=color) return 0;
        if(used.insert(id).second) {
            auto [it,added]=masks.try_emplace(id);
            auto& m=it->second;
            m.desc=d;
            if(added || refresh.count(id)) m.refresh();
            m.append(words);
            // Most receivers are far from any authored cell. Skip all sparse
            // taps outside the conservative AABB, preserving the field default.
            words[m.location+6]=U(words.size());
            Point lo{1e20f,1e20f,1e20f},hi{-1e20f,-1e20f,-1e20f};
            for(const auto& item:m.pages) {
                const auto& k=item.first;
                const int cell[]={k.x,k.y,k.z};
                for(int a=0;a<3;a++) {
                    lo[a]=std::min(lo[a],d.origin[a]+(cell[a]*4.f-1)*d.pitch());
                    hi[a]=std::max(hi[a],d.origin[a]+(cell[a]*4.f+5)*d.pitch());
                }
            }
            for(auto v:lo) words.push_back(bits(v));
            for(auto v:hi) words.push_back(bits(v));
            appendPlanes(m,color);
        }
        const auto& m=masks.at(id);
        if(color && m.pages.empty() && d.fallback[3]==0) return 0;
        return m.location;
    }
public:
    // 32 FP32 optical moments, support-proof epoch, four grain words.
    static constexpr U stride=148;
    bool compact=false;
    std::vector<U> words;
    uint64_t generation=0;
    template<class Resolve>
    void sync(Settings& s,GeologySource& source,const renderer::GrassSettings& grass,
              uint64_t assetVersion,Resolve resolve) {
        namespace pm=isolith::materials;
        using namespace core::fields;
        if(!s.vegetation) {
            if(enabled) {words.clear(); masks.clear(); ++generation;}
            enabled=false;
            return;
        }
        auto& db=library();
        const auto& rows=pm::current().distributions;
        const auto changes=db.changes(cursor);
        const std::array<float,3> rgb={grass.brightness*grass.grassColor[0],
            grass.brightness*grass.grassColor[1],grass.brightness*grass.grassColor[2]};
        const char* overrideMode=std::getenv("ISOLITH_GRASS_VOXEL");
        const bool voxelMode=overrideMode ? std::atoi(overrideMode)!=0 : pm::current().voxelPlacement;
        auto store=voxelMode ? std::shared_ptr<core::masks::Store>() : core::masks::view().store;
        if(auto real=std::getenv("ISOLITH_GRASS_REAL"); real && !std::atoi(real)) store.reset();
        const float pagePitch=32*s.step*float(1u<<s.refinement);
        const bool reset=lastPitch!=pagePitch || !enabled || document!=pm::document() || assets!=assetVersion ||
                         voxel!=voxelMode || surface!=store;
        if(reset) integrals.clear();
        if(surface!=store) { surface=store; readSurface(); }
        voxel=voxelMode; lastPitch=pagePitch;
        if(!reset && changes.empty() && lastColor==rgb && previous==rows) return;
        // Structural changes can alter the meaning of every slot. Brush
        // publications remain bounded and flow into the existing edit queue.
        bool structural=reset || previous.size()!=rows.size();
        if(!structural) for(size_t i=0;i<rows.size();++i)
            if(!sameRecipe(previous[i],rows[i])) { structural=true; break; }
        if(structural) ++s.source;
        if(document!=pm::document()) masks.clear();
        // Binding changes never require a global reset of the page map.
        // Old support proofs become unusable, their optical integrals remain
        // valid. Local writes invalidate only the footprint expansion below.
        bool rebound=previous!=rows;
        std::set<Id> refresh;
        for(auto& e:changes) {
            if(!e.id) {
                rebound=true;
                masks.clear();
                source.invalidate(s,e.lo,e.hi);
                continue;
            }
            for(const auto& r:rows) if(r.enabled && (r.field==e.id || r.vegetationColor==e.id)) {
                refresh.insert(e.id);
                if(!std::isfinite(e.hi[0]-e.lo[0])) rebound=true;
                // Metadata-only events use infinite extents. The values are
                // deferred and change without affecting the page optical data.
                if(!structural && std::isfinite(e.hi[0]-e.lo[0])) {
                    auto lo=e.lo,hi=e.hi;
                    const float pad=reach+db.get(e.id).pitch();
                    for(int j=0;j<3;++j) {lo[j]-=pad;hi[j]+=pad;}
                    source.invalidate(s,lo,hi);
                }
                break;
            }
        }
        if(!reset && lastColor==rgb && previous==rows && refresh.empty() && std::none_of(changes.begin(),changes.end(),[](const auto& e){ return !e.id; })) return;
        enabled=true; assets=assetVersion; document=pm::document(); previous=rows; lastColor=rgb;
        reach=0;
        std::set<Id> used;
        std::map<std::string,U> images;
        if(rebound || reset) ++supportEpoch;
        // At byte 4240 keep the proof epoch. The following words select
        // the per-assignment table and the pre-integrated slope intervals.
        words.assign(36+32*32+8,0);
        struct Layer {
            const isolith::vegetation::Footprint* fp;
            std::shared_ptr<const Asset> owner;
            VistaMix::V rgb;
            float slope,depth,weight;
            bool blade;
        };
        std::vector<Layer> layers;
        std::set<float> slopes;
        compact=voxel && heightMask.empty();
        float minY=-1e30f,maxY=1e30f;
        words[36+32*32]=supportEpoch;
        const float spacing=voxel ? pagePitch/(16*std::clamp(std::round(pagePitch/(16*latticePitch())),1.f,32.f)) : latticePitch();
        if(!heightMask.empty()) {
            words[3]=U(words.size());
            words.insert(words.end(),heightMask.begin(),heightMask.end());
        }
        words[1]=bits(spacing);
        words[2]=linear(rgb[0]) | linear(rgb[1])<<8 | linear(rgb[2])<<16;
        const float rad=.01745329252f;
        // First reserve the same sixteen mesh assignments supported by the
        // draw list. Other lanes are available to procedural grass rules.
        U mesh=0,blades=0;
        for(const auto& r:rows) {
            if(!r.enabled || r.uri.empty() || r.weight<=0 || words[0]>=32) continue;
            const bool blade=r.uri==pm::grassUri;
            if(blade ? ++blades>16 : ++mesh>16) continue;
            auto a=blade ? std::shared_ptr<const Asset>() : resolve(r.uri);
            if(!blade && (!a || a->footprint.mips.empty())) continue;
            const auto& fp=blade ? empty : a->footprint;
            Row v{};
            v[0]=mask(r.field,false,r.channel,used,refresh);
            // Keep lane indices stable when an assigned field is hidden.
            v[1]=mask(r.vegetationColor,true,0,used,refresh);
            v[2]=r.channel | ((r.field && !v[0])?32u:0u) | (r.invert?4u:0u) | (r.densityOverride?8u:0u) | (blade?16u:0u);
            if(voxel) v[2]|=64u;
            v[3]=blade ? U(r.id) : a->seed;
            v[4]=bits(r.weight); v[5]=bits(cosine(r.slopeMax)); v[6]=bits(cosine(r.slopeMin));
            v[7]=bits(r.surfaceAlignment>=0 ? r.surfaceAlignment : blade?1:a->align);
            v[8]=bits(r.elevationMin); v[9]=bits(r.elevationMax);
            v[10]=bits(r.scaleMin); v[11]=bits(r.scaleMax);
            v[12]=bits(fp.width); v[13]=bits(fp.depth);
            v[14]=bits(fp.centerX); v[15]=bits(fp.centerZ);
            v[16]=bits(r.yawMin*rad); v[17]=bits(r.yawMax*rad);
            v[18]=bits(blade?1:a->scaleMin); v[19]=bits(blade?1:a->scaleMax);
            if(!blade) {
                auto& start=images[r.uri];
                if(!start) start=appendImage(fp);
                v[20]=start;
                for(auto& m:fp.mips) if(m.width<=256 && m.height<=256) ++v[21];
                if(!v[21]) continue;
                auto [it,fresh]=integrals.try_emplace(r.uri);
                if(fresh) it->second=integrate(fp.mips.front());
                v[22]=it->second.albedo;
                v[23]=it->second.normalTint;
                // Previously baked v2 documents derive the same statistics
                // on load. Keep the reference integral for old in-memory assets.
                const auto& stats=fp.stats;
                v[26]=bits(stats.coverage>0?stats.coverage:it->second.alpha);
                v[27]=bits(stats.clusterSize);
                for(int k=0;k<3;++k) {
                    v[28]|=linear(std::sqrt(stats.variance[k]))<<(8*k);
                    v[29+k]=bits(stats.coverage>0 ? stats.meanAlbedo[k] :
                        float((v[22]>>(8*k))&255u)/255.f);
                }
                v[24]=bits(a->yawMin*rad); v[25]=bits(a->yawMax*rad);
            }
            const float size=r.scaleMax*(blade?1.f:a->scaleMax);
            reach=std::max(reach,size*(blade?.2f:std::hypot(.5f*fp.width+std::abs(fp.centerX),
                                                           .5f*fp.depth+std::abs(fp.centerZ))));
            const U index=words[0]++;
            auto unpack=[](U u){float x; std::memcpy(&x,&u,4);return x;};
            auto square=[](float a,float b){return (a*a+b*b+a*b)/3.f;};
            const float area=blade?.058f:fp.width*fp.depth*unpack(v[26]);
            const float depth=area*square(r.scaleMin,r.scaleMax)*square(unpack(v[18]),unpack(v[19]))/(spacing*spacing);
            VistaMix::V pigment{};
            for(int k=0;k<3;k++) pigment[k]=blade?float((words[2]>>(8*k))&255)/255:unpack(v[29+k]);
            float admission=1;
            if(v[0]) {
                auto& m=masks.at(r.field);
                if(!m.pages.empty()) compact=false;
                auto& base=m.desc.fallback;
                admission=r.densityOverride?base[0]+1-base[1]:base[r.channel];
                if(r.invert) admission=1-admission;
            }
            if(v[2]&32) admission=0;
            // Only fold spatially uniform rules. Any field publication
            // re-evaluates this proof before the next ring is bound.
            if(v[1] || r.slopeMin!=0 || r.elevationMin> -100000 || r.elevationMax<100000)
                compact=false;
            minY=std::max(minY,r.elevationMin);
            maxY=std::min(maxY,r.elevationMax);
            layers.push_back({&fp,a,pigment,unpack(v[5]),depth,std::clamp(admission*r.weight,0.f,1.f),blade});
            slopes.insert(unpack(v[5]));
            // A conservative signed normal lookup avoids scanning every
            // species on wall and ceiling pixels. Exact limits follow in PS.
            for(U i=0;i<32;i++) if((i+1)/16.f-1>=cosine(r.slopeMax) && i/16.f-1<=cosine(r.slopeMin))
                words[4+i]|=1u<<index;
            std::copy(v.begin(),v.end(),words.begin()+36+32*index);
        }
        words[1061]=U(words.size())*4;
        for(U i=0;i<layers.size();++i) {
            auto& l=layers[i];
            VistaMix mix;
            mix.add(*l.fp,l.rgb,l.depth,144+128*i,l.blade);
            mix.append(words);
        }
        words[1062]=U(words.size())*4;
        words[1063]=U(slopes.size());
        words[1064]=bits(minY); words[1065]=bits(maxY);
        if(compact) for(float gate:slopes) {
            VistaMix mix;
            float grass=0;
            for(U i=0;i<layers.size();++i) {
                auto& l=layers[i];
                if(l.slope>gate) continue;
                float w=l.weight;
                if(l.blade) { w=std::min(w,1-grass); grass+=w; }
                mix.add(*l.fp,l.rgb,l.depth*w,144+128*i,l.blade);
            }
            mix.append(words);
            words[words.size()-VistaMix::words+17]=bits(gate);
        }
        for(auto it=masks.begin();it!=masks.end();)
            if(!used.count(it->first)) it=masks.erase(it); else ++it;
        ++generation;
    }
private:
    isolith::vegetation::Footprint empty;
};
}
