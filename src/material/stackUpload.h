#pragma once
#include "material/compiledMinerals.h"
#include "material/contract.h"
#include "material/terrainColor.h"
#include "core/geologyFields.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace wave6 {
// Tail of the immutable geology upload. The original four masks share a
// single trilinear lookup. Additional masks retain their own grids and filters.
// All offsets inside this tail are relative word offsets, not descriptors.
class StackUpload {
    using Id=core::fields::Id;
    using Point=core::fields::Point;
    using Key=core::fields::Key;
    using Assignment=isolith::materials::Assignment;
    using Asset=isolith::materials::Asset;
    using Stack=isolith::materials::Stack;
    using Lanes=std::array<Id,4>;
    using Row=std::array<U,32>;
    static U bits(float f) { U u; std::memcpy(&u,&f,4); return u; }
    static Row encode(const Asset& a,isolith::materials::CompiledMinerals& palette) {
        const auto& p=a.params;
        const float values[]={p.clusters,p.jitter,p.rockScale,p.angularity,
            p.fractures,p.stratification,p.scree,p.sediment,
            p.gravelScale,p.gravelShape,p.roundness,p.sand,
            p.fineDetail,p.noiseScale,p.persistence,p.height,
            p.normals,p.ao,p.aoRadius};
        Row row{};
        std::memcpy(row.data(),values,sizeof values);
        row[19]=a.preset;
        const auto& spans=palette.add(a);
        std::copy(spans.begin(),spans.end(),row.begin()+20);
        row[24]=a.octaves;
        for(int i=0;i<3;i++) row[25+i]=bits(a.deposits[i]?1.f:0.f);
        return row;
    }
    static bool equal(const Asset* a,const Asset* b) {
        return a && b && a->preset==b->preset && a->params==b->params &&
            a->deposits==b->deposits && a->octaves==b->octaves && a->palette==b->palette;
    }
    static bool standard(const Stack& stack,const Lanes& lanes,bool granite) {
        using namespace isolith::materials;
        // A standalone renderer may still consume legacy fields directly,
        // before any editor document has been published.
        if(!stack.fallback || revision()==1) return true;
        auto matches=[&](Id id,unsigned mode) {
            const auto stock=preset(mode);
            return equal(find(stack,id),&stock);
        };
        if(stack.baseCalibration!=Calibration{} ||
           std::any_of(stack.colors.begin(),stack.colors.end(),[](auto& a){return a.enabled && a.weight>0;})) return false;
        if(!matches(stack.fallback,0)) return false;
        size_t n=0;
        for(unsigned i=0;i<4;++i) {
            if(!lanes[i]) continue;
            if(n>=stack.layers.size()) return false;
            const auto& a=stack.layers[n++];
            if(a.calibration!=Calibration{} || !a.enabled || a.field!=lanes[i] || a.channel || a.invert ||
               a.weight!=1 || !matches(a.asset,i?i+1:(granite?5:1))) return false;
        }
        return n==stack.layers.size();
    }

public: // Shared sparse field encoding for geology and the vegetation page compiler.
    struct Page {
        uint64_t revision=0;
        std::array<U,64> data{};
    };
    struct Mask {
        core::fields::Desc desc;
        std::map<Key,Page> pages;
        U location=0;
        std::shared_ptr<const core::fields::HeightField> base;
        Point lo{},hi{};
        U tiles=0,tileMask=0;
        bool bounds=false;

        // Shared compact XZ payload. Stream 32-cell blocks into a bounded
        // window. A global 4:1 mip and sparse relief corrections cover misses.
        void stream(std::vector<U>& dst,int x,int z) const {
            const auto& g=*base->grid;
            const U size=std::min(g.cells,512u);
            auto* h=dst.data()+tiles;
            h[8]=x; h[9]=z;
            U* out=h+h[11];
            for(U j=0;j<=size;++j) for(U i=0;i<=size;++i)
                *out++=g.at(x+i,z+j);
        }
        void appendGrid(std::vector<U>& dst) {
            const auto& g=*base->grid;
            tileMask=0x80000000u | U(base->secondary);
            const U n=g.cells,side=n/4+1,window=std::min(n,512u);
            dst.insert(dst.end(),{bits(base->below),bits(base->above),bits(base->feather),n,
                bits(g.y0),bits(g.range/65535.f),side,0,0,0,window,0});
            for(U j=0;j<=n;j+=4) for(U i=0;i<=n;i+=4) dst.push_back(g.at(i,j));
            // A missing high-relief tile must not leave an uncoated ridge.
            // Pin only 4x4 leaves exceeding 0.50 m interpolation error.
            U table=U(dst.size());
            dst[tiles+7]=table-tiles;
            dst.resize(table+(side-1)*(side-1));
            for(U z=0;z<n;z+=4) for(U x=0;x<n;x+=4) {
                const float a=float(g.at(x,z)&65535),b=float(g.at(x+4,z)&65535);
                const float c=float(g.at(x,z+4)&65535),d=float(g.at(x+4,z+4)&65535);
                float error=0;
                for(U j=0;j<=4;j++) for(U i=0;i<=4;i++) {
                    const float p=(a*(4-i)+b*i)*(4-j)+(c*(4-i)+d*i)*j;
                    error=std::max(error,std::abs(p/16-float(g.at(x+i,z+j)&65535)));
                }
                if(error*g.range<=.50f*65535.f) continue;
                dst[table+z/4*(side-1)+x/4]=U(dst.size())-tiles;
                for(U j=0;j<=4;j++) for(U i=0;i<=4;i++) dst.push_back(g.at(x+i,z+j));
            }
            dst[tiles+11]=U(dst.size())-tiles;
            dst.resize(dst.size()+(window+1)*(window+1));
            stream(dst,0,0);
        }
        void appendTiles(std::vector<U>& dst) {
            tiles=tileMask=0;
            if(!base || !bounds) return;
            tiles=U(dst.size());
            if(base->grid) { appendGrid(dst); return; }
            U capacity=2;
            while(capacity<2*base->tiles.size()) capacity*=2;
            tileMask=capacity-1;
            dst.insert(dst.end(),{bits(base->below),bits(base->above),bits(base->feather),0});
            const U start=U(dst.size());
            dst.resize(start+4*capacity);
            const int channels=core::fields::channels(desc.role);
            for(const auto& [key,tile]:base->tiles) {
                U bucket=(U(key.x)*73856093u ^ U(key.z)*83492791u)&tileMask;
                while(dst[start+4*bucket+3]) bucket=(bucket+1)&tileMask;
                U* row=dst.data()+start+4*bucket;
                row[0]=key.x; row[1]=0; row[2]=key.z; row[3]=U(dst.size());
                for(unsigned i=0;i<256;i++) {
                    U packed=0;
                    for(int c=0;c<channels;c++) packed|=U(tile.values[i*channels+c])<<(8*c);
                    dst.push_back(bits(tile.heights[i]));
                    dst.push_back(packed);
                }
            }
        }

        void appendHybrid(std::vector<U>& dst) {
            append(dst);
            if(pages.empty()) dst[location+4]=0;
            dst[location+6]=tiles;
            dst[location+7]=tileMask;
        }
        void refreshHybrid() {
            base=core::fields::library().heightfield(desc.id);
            bounds=bool(base);
            refresh(true);
        }
        // Only changed pages require an authoritative read. Removed pages
        // vanish from the next sparse directory, including after undo.
        void refresh(bool overridesOnly=false) {
            auto& db=core::fields::library();
            const auto entries=overridesOnly ? db.overrides(desc.id) : db.directory(desc.id);
            std::set<Key> seen;
            for(const auto& item:entries) {
                seen.insert(item.key);
                auto& page=pages[item.key];
                if(page.revision && page.revision==item.revision) continue;
                core::fields::Page cells;
                if(!db.read(desc.id,item.key,cells)) throw std::runtime_error("Cannot read material mask");
                for(unsigned j=0;j<64;j++) {
                    U packed=0;
                    for(unsigned c=0;c<4;c++)
                        packed|=U(std::clamp(cells[j][c],0.f,1.f)*255.f+.5f)<<(8*c);
                    page.data[j]=packed;
                }
                page.revision=item.revision;
            }
            for(auto it=pages.begin();it!=pages.end();)
                if(!seen.count(it->first)) it=pages.erase(it); else ++it;
        }
        void append(std::vector<U>& dst) {
            location=U(dst.size());
            U capacity=2;
            while(capacity<pages.size()*2) capacity*=2;
            dst.insert(dst.end(),{bits(desc.origin[0]),bits(desc.origin[1]),bits(desc.origin[2]),bits(desc.pitch()),
                capacity-1,U(desc.filter==core::fields::Filter::Linear),0,0});
            for(auto f:desc.fallback) dst.push_back(bits(f));
            const U start=U(dst.size());
            dst.resize(start+4*capacity);
            for(const auto& [key,page]:pages) {
                U bucket=(U(key.x)*73856093u ^ U(key.y)*19349663u ^ U(key.z)*83492791u)&(capacity-1);
                while(dst[start+4*bucket+3]) bucket=(bucket+1)&(capacity-1);
                U* row=dst.data()+start+4*bucket;
                row[0]=key.x; row[1]=key.y; row[2]=key.z; row[3]=U(dst.size());
                dst.insert(dst.end(),page.data.begin(),page.data.end());
            }
        }
    };
private:
    std::map<Id,Mask> masks;
    Stack prior;
    std::shared_ptr<core::masks::Store> surfaceStore;
    std::unique_ptr<isolith::materials::SourceSurface> surface;
    uint64_t version=0,document=0;
    Lanes bound{};
    bool initialized=false,lastGranite=false;

public:
    // Conservative support including one sample of filter halo. Visit XZ
    // tiles directly, without expanding the height band into virtual bricks.
    template<class Include>
    static void heightBounds(const core::fields::Desc& d,const core::fields::HeightField& h,Include include) {
        float lo=1e30f,hi=-1e30f;
        Point lower{1e30f,0,1e30f},upper{-1e30f,0,-1e30f};
        const float pitch=d.pitch();
        if(h.grid) {
            const auto& g=*h.grid;
            const float span=g.cells*4*pitch;
            include(Point{d.origin[0]-2*pitch,g.y0-h.below-pitch,d.origin[2]-2*pitch},
                    Point{d.origin[0]+span+2*pitch,g.y0+g.range+h.above+pitch,d.origin[2]+span+2*pitch});
            return;
        }
        for(const auto& [key,tile]:h.tiles) {
            for(float y:tile.heights) if(y!=core::fields::HeightTile::hole) {
                lo=std::min(lo,y);
                hi=std::max(hi,y);
            }
            lower[0]=std::min(lower[0],d.origin[0]+(16.f*key.x-1)*pitch);
            lower[2]=std::min(lower[2],d.origin[2]+(16.f*key.z-1)*pitch);
            upper[0]=std::max(upper[0],d.origin[0]+(16.f*key.x+17)*pitch);
            upper[2]=std::max(upper[2],d.origin[2]+(16.f*key.z+17)*pitch);
        }
        if(lo<=hi) {
            lower[1]=lo-h.below-pitch;
            upper[1]=hi+h.above+pitch;
            include(lower,upper);
        }
    }
    template<class Invalidate>
    static void invalidateLayer(const Assignment& layer,Invalidate dirty) {
        if(!layer.enabled || layer.weight<=0 || !layer.field || layer.channel>=4) return;
        auto& db=core::fields::library();
        auto d=db.get(layer.field);
        if(!d.id || layer.invert || d.fallback[layer.channel]>0) {
            dirty(Point{-1e20f,-1e20f,-1e20f},Point{1e20f,1e20f,1e20f});
            return;
        }
        // Preserve gaps between disconnected islands of the same mask.
        // Bound each populated octant separately without reading cell data.
        struct Box {
            Point lo{1e20f,1e20f,1e20f},hi{-1e20f,-1e20f,-1e20f};
            void include(const Key& key) {
                const int cell[]={key.x,key.y,key.z};
                for(int axis=0;axis<3;++axis) {
                    lo[axis]=std::min(lo[axis],float(cell[axis]));
                    hi[axis]=std::max(hi[axis],float(cell[axis]));
                }
            }
        };
        if(auto h=db.heightfield(d.id)) heightBounds(d,*h,dirty);
        const auto entries=db.overrides(d.id);
        auto present=[&](const auto& page){return !page.constant || page.value[layer.channel]>0;};
        Box all;
        for(const auto& page:entries) if(present(page)) all.include(page.key);
        Box islands[8];
        for(const auto& page:entries) if(present(page)) {
            const auto& k=page.key;
            const int octant=int(2.f*k.x>all.lo[0]+all.hi[0]) |
                            (int(2.f*k.y>all.lo[1]+all.hi[1])<<1) |
                            (int(2.f*k.z>all.lo[2]+all.hi[2])<<2);
            islands[octant].include(k);
        }
        for(auto& box:islands) if(box.lo[0]<=box.hi[0]) {
            for(int axis=0;axis<3;++axis) {
                box.lo[axis]=d.origin[axis]+(4*box.lo[axis]-1)*d.pitch();
                box.hi[axis]=d.origin[axis]+(4*box.hi[axis]+5)*d.pitch();
            }
            dirty(box.lo,box.hi);
        }
    }
private:
    template<class Invalidate>
    void invalidateChanged(const Stack& next,Invalidate dirty) const {
        using namespace isolith::materials;
        // Legacy stacks can contain more than eight enabled assignments.
        // Toggling a row can move another row across the runtime limit.
        if(prior.colors!=next.colors || prior.baseCalibration!=next.baseCalibration || prior.layers.size()>maxLayers || next.layers.size()>maxLayers ||
           !equal(find(prior,prior.fallback),find(next,next.fallback))) {
            dirty(Point{-1e20f,-1e20f,-1e20f},Point{1e20f,1e20f,1e20f});
            return;
        }
        // Positions matter for the discrete palette intervals. A shared
        // asset may appear in several intervals, even on different grids.
        for(size_t i=0;i<std::max(prior.layers.size(),next.layers.size());i++) {
            auto* old=i<prior.layers.size()?&prior.layers[i]:nullptr;
            auto* now=i<next.layers.size()?&next.layers[i]:nullptr;
            const bool sameMask=old && now && old->field==now->field && old->channel==now->channel &&
                old->invert==now->invert && old->enabled==now->enabled && old->weight==now->weight;
            if(sameMask && old->calibration==now->calibration && equal(find(prior,old->asset),find(next,now->asset))) continue;
            if(old && !sameMask) invalidateLayer(*old,dirty);
            if(now) invalidateLayer(*now,dirty);
        }
    }
public:
    std::vector<U> words;
    bool active() const { return !words.empty(); }

    template<class Invalidate>
    bool sync(const Lanes& lanes,bool granite,const std::vector<core::fields::Change>& changes,Invalidate dirty) {
        namespace pm=isolith::materials;
        auto& db=core::fields::library();
        const auto& next=pm::current();
        const bool changed=!initialized || document!=pm::document() || version!=pm::revision() || bound!=lanes || granite!=lastGranite;
        if(!changed && !active()) return false;
        bool upload=changed;
        if(changed) {
            if(initialized && document==pm::document()) invalidateChanged(next,dirty);
            if(initialized && document!=pm::document())
                dirty(Point{-1e20f,-1e20f,-1e20f},Point{1e20f,1e20f,1e20f});
            if(document!=pm::document()) masks.clear();
            document=pm::document();
            version=pm::revision();
            initialized=true;
            prior=next;
            bound=lanes;
            lastGranite=granite;
            if(standard(next,lanes,granite)) {
                const bool was=active();
                words.clear();
                masks.clear();
                surface.reset();
                surfaceStore.reset();
                return was;
            }
        }
        std::set<Id> refresh;
        bool refreshAll=false;
        for(const auto& e:changes) {
            if(!e.id) {
                if(!refreshAll) dirty(e.lo,e.hi);
                refreshAll=true;
                masks.clear();
                upload=true;
                continue;
            }
            // Shared fields can drive several rows with different filter
            // radii. Include the broadest tap footprint regardless of order.
            float pad=-1;
            for(const auto& a:next.colors) if(a.enabled && a.weight>0 && (a.field==e.id || a.mask==e.id)) {
                const bool wide=a.field==e.id && a.blend==pm::Blend::LowFrequency;
                pad=std::max(pad,wide ? 2*db.get(e.id).pitch() : 0.f);
            }
            if(pad>=0) {
                auto lo=e.lo,hi=e.hi;
                for(int j=0;j<3;j++) {lo[j]-=pad; hi[j]+=pad;}
                dirty(lo,hi);
                refresh.insert(e.id);
                upload=true;
            }
            if(std::find(lanes.begin(),lanes.end(),e.id)!=lanes.end()) continue;
            for(const auto& a:next.layers) if(a.enabled && a.field==e.id && a.weight>0) {
                dirty(e.lo,e.hi);
                refresh.insert(e.id);
                upload=true;
                break;
            }
        }
        if(!upload) return false;
        std::set<Id> required;
        std::vector<Row> rows;
        pm::CompiledMinerals palette;
        std::vector<Id> assets;
        std::vector<pm::RGB> centers;
        auto compile=[&](const Asset& source,const pm::Calibration& t) {
            auto a=pm::calibrated(source,t);
            // Spans are per assignment. Color interning still shares identical entries.
            a.id=assets.size()+1;
            assets.push_back(source.id);
            auto stats=pm::mineralStats(a);
            centers.push_back({float(stats.mean(0)),float(stats.mean(1)),float(stats.mean(2))});
            return encode(a,palette);
        };
        rows.push_back(compile(*pm::find(next,next.fallback),next.baseCalibration));
        std::vector<Id> ids{0};
        for(const auto& layer:next.layers) {
            if(rows.size()>pm::maxLayers) break;
            if(!layer.enabled || layer.weight<=0 || !layer.field) continue;
            const auto d=db.get(layer.field);
            if(!d.id || !d.visible || layer.channel>=unsigned(core::fields::channels(d.role))) continue;
            const Asset* asset=pm::find(next,layer.asset);
            if(!asset) continue;
            auto row=compile(*asset,layer.calibration);
            const auto lane=std::find(lanes.begin(),lanes.end(),layer.field);
            if(lane!=lanes.end()) row[29]=U(lane-lanes.begin());
            else {
                row[29]=layer.channel;
                if(required.insert(d.id).second) {
                    auto [it,inserted]=masks.try_emplace(d.id);
                    it->second.desc=d;
                    if(inserted || refresh.count(d.id)) it->second.refreshHybrid();
                }
            }
            row[30]=bits(layer.weight);
            row[31]=layer.invert;
            rows.push_back(row);
            ids.push_back(d.id);
        }
        std::vector<const Assignment*> colors;
        bool needSurface=false;
        for(auto& c:next.colors) {
            if(!c.enabled || c.weight<=0) continue;
            auto addMask=[&](Id id,bool rgb) {
                auto d=db.get(id);
                const bool color=d.role==core::fields::Role::Color || d.role==core::fields::Role::Colormap;
                if(!d.id || !d.visible || rgb!=color ||
                   (!rgb && c.channel>=unsigned(core::fields::channels(d.role)))) return false;
                if(required.insert(id).second) {
                    auto [it,inserted]=masks.try_emplace(id);
                    it->second.desc=d;
                    if(inserted || changed || refresh.count(id)) it->second.refreshHybrid();
                }
                return true;
            };
            if(c.mask && !addMask(c.mask,false)) continue;
            if(c.field && !addMask(c.field,true)) continue;
            if(!c.field) {
                auto store=core::masks::view().colormap;
                if(!store) continue;
                if(store!=surfaceStore) {
                    surface=std::make_unique<pm::SourceSurface>(*store);
                    if(surface->error) std::fprintf(stderr,"[Colorization] %s. Skipping source layer.\n",surface->error);
                    surfaceStore=store;
                }
                needSurface=true;
                if(surface->pixels.empty()) continue;
            }
            colors.push_back(&c);
        }
        if(!needSurface) {surface.reset();surfaceStore.reset();}
        words.assign(4+32*rows.size(),0);
        words[0]=U(rows.size()-1);
        // Keep palette addresses local to this frame's immutable tail.
        words[1]=U(words.size());
        for(const auto& rgb:palette.colors)
            words.insert(words.end(),{bits(rgb[0]),bits(rgb[1]),bits(rgb[2]),0});
        words[2]=U(words.size());
        for(const auto& item:palette.cdf)
            words.insert(words.end(),{item.color,bits(item.cumulative)});
        for(auto it=masks.begin();it!=masks.end();) {
            if(!required.count(it->first)) it=masks.erase(it);
            else {
                it->second.appendTiles(words);
                it->second.appendHybrid(words);
                ++it;
            }
        }
        for(size_t i=0;i<rows.size();i++) {
            const auto it=masks.find(ids[i]);
            if(it!=masks.end() && std::find(lanes.begin(),lanes.end(),ids[i])==lanes.end()) rows[i][28]=it->second.location;
            std::copy(rows[i].begin(),rows[i].end(),words.begin()+4+i*32);
        }
        if(!colors.empty()) {
            words[3]=U(words.size());
            words.insert(words.end(),{U(colors.size()),0,0,0});
            for(auto& m:centers) words.insert(words.end(),{bits(m[0]),bits(m[1]),bits(m[2]),0});
            for(auto c:colors) {
                U include=0;
                for(size_t j=0;j<assets.size();j++) if(c->material==assets[j]) include|=1u<<j;
                words.insert(words.end(),{c->field?masks.at(c->field).location:0,c->mask?masks.at(c->mask).location:0,
                    c->channel,U(c->blend),bits(c->weight),bits(c->chroma),bits(c->luminance),bits(c->reach),
                    bits(c->falloff),include,U(c->material!=0),U(c->exclude),U(c->invert),0,0,0});
            }
            if(needSurface && !surface->pixels.empty()) {
                const auto& s=*surface;
                words[words[3]+1]=U(words.size());
                words.insert(words.end(),{bits(s.x),bits(s.z),bits(s.pitch),s.width,s.depth,0,0,0});
                const size_t start=words.size();
                words.resize(start+s.pixels.size()*2);
                std::memcpy(words.data()+start,s.pixels.data(),s.pixels.size()*8);
            }
        }
        return true;
    }
};
}
