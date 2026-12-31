#include "core/fields.h"
#include "compute/svo/brushInfluence.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include "material/proceduralAssets.h"

namespace core::fields {
namespace {
constexpr size_t maxStrokePages=8192, historyPages=16384;
struct Stroke {
    Id id=0;
    Batch before, after;
    size_t pages=0;
};
float length(Point p) { return std::sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]); }
int owner(int cell) { return cell>=0 ? cell/4 : (cell+1)/4-1; }
bool finite(Point p) { return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]); }
}

struct Painter::Impl {
    Library& db;
    Desc field;
    Brush brush;
    Overlay plane;
    bool running=false, connected=false;
    Point last{};
    float remaining=0;
    std::map<std::pair<Id,Key>,Page> originals;
    struct Lane {
        Id id;
        unsigned channel;
        float gain;
        bool invert,locked,target;
        float weight(const Value& v) const {
            return gain*(invert ? 1-v[channel] : v[channel]);
        }
        void set(Value& v,float w) const {
            float t=std::clamp(w/gain,0.f,1.f);
            v[channel]=invert ? 1-t : t;
        }
    };
    std::vector<Lane> lanes;
    bool configure(const Brush& b) {
        namespace pm=isolith::materials;
        lanes.clear();
        const auto& stack=pm::current();
        if(field.role==Role::Color || field.role==Role::Colormap || field.role==Role::Vegetation) return true;
        bool target=false,compatible=true;
        for(const auto& row:stack.layers) {
            if(lanes.size()==pm::maxLayers) break;
            if(!row.enabled || !row.field || row.weight<=0) continue;
            auto d=db.get(row.field);
            if(!d.visible || !d.id || d.role==Role::Color || d.role==Role::Colormap ||
               d.role==Role::Vegetation || row.channel>=unsigned(channels(d.role))) continue;
            const bool hit=d.id==field.id && (b.mask&(1u<<row.channel));
            if(hit && row.locked) return false;
            target|=hit;
            compatible&=d.origin==field.origin && d.pitch()==field.pitch();
            for(auto& prev:lanes) if(prev.id==row.field && prev.channel==row.channel) {
                if(prev.invert!=row.invert) compatible=false;
                prev.gain+=row.weight;
                prev.locked|=row.locked || d.locked;
                d.id=0;
                break;
            }
            if(d.id) lanes.push_back({d.id,row.channel,row.weight,row.invert,row.locked||d.locked,hit});
        }
        if(b.directMask || b.density!=DensityMask::None || !stack.normalize || !target) lanes.clear();
        return lanes.empty() || compatible;
    }
    bool normalize(Key key,const Page& prior,Page& page,Batch& writes,Batch& touched) {
        if(lanes.empty()) return true;
        std::map<Id,Page> others;
        for(auto& lane:lanes) if(lane.id!=field.id && !others.count(lane.id))
            if(!db.read(lane.id,key,others[lane.id])) return false;
        auto initial=others;
        for(int i=0;i<64;i++) {
            if(page[i]==prior[i]) continue;
            float fixed=0,old=0,requested=0,remainingWeight=0;
            for(const auto& lane:lanes) {
                float v=lane.weight(lane.id==field.id ? prior[i] : others[lane.id][i]);
                if(lane.locked) fixed+=v;
                else if(lane.target) { old+=v; requested+=lane.weight(page[i]); }
                else remainingWeight+=v;
            }
            const float available=std::max(0.f,1-fixed);
            const float targetScale=requested>available ? available/requested : 1;
            // Implicit bedrock participates in proportional loss. Decreases
            // release coverage to bedrock without inflating unrelated masks.
            const float denominator=std::max(remainingWeight,available-old);
            const float room=std::max(0.f,available-requested*targetScale);
            const float scale=denominator>0 ? std::min(1.f,room/denominator) : 1;
            for(const auto& lane:lanes) if(!lane.locked) {
                auto& v=lane.id==field.id ? page[i] : others[lane.id][i];
                float factor=lane.target ? targetScale : scale;
                if(factor<1) lane.set(v,lane.weight(v)*factor);
            }
        }
        for(const auto& [id,data]:others) if(data!=initial[id]) {
            if(!originals.count({id,key})) touched[id].push_back({key,initial[id]});
            writes[id].push_back({key,data});
        }
        return true;
    }
    std::deque<Stroke> history, future;
    explicit Impl(Library& source):db(source) {}

    compute::svo::BrushFrame frame;
    bool stamp(Point p,Point normal) {
        compute::svo::BrushProjection projection;
        if(brush.alpha) {
            projection.alpha=brush.alpha;
            projection.mapping=brush.mapping;
            projection.scale=brush.scale;
            projection.rotation=brush.rotation*(180.f/3.14159265359f);
            projection.inverted=brush.invertAlpha;
            auto n=normal;
            if(brush.mode==Mode::Section) {
                n={};
                n[plane.axis]=1;
            } else if(brush.mode==Mode::Volume || length(n)<1.e-6f) n={0,0,-1};
            if(!frame.transport(projection,{n[0],n[1],n[2]})) return false;
        }
        Batch writes, newlyTouched;
        // One transported alpha frame and one publication for every grid.
        if(brush.op==Op::Erase && !erasers.empty()) {
            for(auto& [id,g]:erasers)
                if(!stage(g.desc,p,projection,g.mask,g.inverted,g.overlay,writes,newlyTouched)) return false;
        } else if(!stage(field,p,projection,brush.mask,brush.density==DensityMask::Inverted ? brush.mask : 0,
                         brush.density==DensityMask::Override,writes,newlyTouched)) return false;
        size_t count=originals.size();
        for(auto& item:newlyTouched) count+=item.second.size();
        if(count>maxStrokePages || (!writes.empty() && !db.applyBatch(writes))) return false;
        for(auto& [id,pages]:newlyTouched) for(auto& page:pages)
            originals.emplace(std::make_pair(id,page.key),page.data);
        return true;
    }
    struct EraseGrid {
        Desc desc;
        unsigned mask=0, inverted=0;
        bool overlay=false;
    };
    std::map<Id,EraseGrid> erasers;
    bool stage(const Desc& grid,Point p,const compute::svo::BrushProjection& projection,
               unsigned mask,unsigned inverted,bool overlay,Batch& writes,Batch& newlyTouched) {
        const float h=grid.pitch(), radius=brush.radius;
        // Surface strokes follow the frozen reference sheet. A volume or
        // section stroke can independently author a second layer underground.
        const auto sheet=brush.mode==Mode::Surface ? db.heightfield(grid.id) : nullptr;
        if(radius>48*h) return false;
        int a[3],b[3];
        for(int i=0;i<3;++i) {
            const float c=(p[i]-grid.origin[i])/h;
            if(!(std::abs(c)<1.e8f)) return false;
            a[i]=int(std::floor(c-radius/h));
            b[i]=int(std::floor(c+radius/h));
        }
        // Every smoothing tap reads the same pre-dab image, even across a page seam.
        std::map<Key,Page> reads;
        bool valid=true;
        auto at=[&](int x,int y,int z)->Value {
            Key key{owner(x),owner(y),owner(z)};
            auto [it,inserted]=reads.try_emplace(key);
            if(inserted && !db.read(grid.id,key,it->second)) valid=false;
            return it->second[(x-4*key.x)+4*(z-4*key.z)+16*(y-4*key.y)];
        };
        for(int ky=owner(a[1]);ky<=owner(b[1]);++ky)
        for(int kz=owner(a[2]);kz<=owner(b[2]);++kz)
        for(int kx=owner(a[0]);kx<=owner(b[0]);++kx) {
            Key key{kx,ky,kz};
            Page page;
            if(!db.read(grid.id,key,page)) return false;
            const auto prior=page;
            for(int i=0;i<64;++i) {
                const int x=kx*4+i%4,y=ky*4+i/16,z=kz*4+(i/4)%4;
                if(x<a[0] || x>b[0] || y<a[1] || y>b[1] || z<a[2] || z>b[2]) continue;
                Point d{grid.origin[0]+(x+.5f)*h-p[0],grid.origin[1]+(y+.5f)*h-p[1],
                        grid.origin[2]+(z+.5f)*h-p[2]};
                const float t=length(d)/radius;
                if(t>1) continue;
                float w=brush.falloff>0 ? std::min(1.f,(1-t)/brush.falloff) : 1;
                w=brush.strength*(brush.op==Op::Fill ? 1 : w*w*(3-2*w));
                if(sheet) {
                    const auto it=sheet->tiles.find({owner(owner(x)),0,owner(owner(z))});
                    if(it==sheet->tiles.end()) continue;
                    const float height=it->second.heights[(x&15)+16*(z&15)];
                    if(height==HeightTile::hole) continue;
                    const float delta=grid.origin[1]+(y+.5f)*h-height;
                    const float depth=std::min(delta+sheet->below,sheet->above-delta);
                    if(depth<=0) continue;
                }
                if(brush.exponent!=1.f && brush.op!=Op::Fill)
                    w=brush.strength*std::pow(w/std::max(brush.strength,1.e-12f),brush.exponent);
                if(brush.alpha) w*=float(compute::svo::alphaWeight(projection,d[0],d[1],d[2],
                    radius,true,{p[0],p[1],p[2]}));
                if(w<=0) continue;
                Value target=brush.value;
                if(brush.op==Op::Erase)
                    target=brush.density==DensityMask::None ? grid.fallback : Value{};
                if(brush.op==Op::Smooth) {
                    target={};
                    const Value taps[]={at(x-1,y,z),at(x+1,y,z),at(x,y-1,z),at(x,y+1,z),
                                        at(x,y,z-1),at(x,y,z+1)};
                    for(auto& tap:taps) for(int j=0;j<4;++j) target[j]+=tap[j]/6;
                }
                const bool color=grid.role==Role::Color || grid.role==Role::Colormap;
                if(color && (brush.op==Op::Replace || brush.op==Op::Fill || brush.op==Op::Erase) &&
                   (brush.mask&8)) {
                    // Store straight RGB. A soft dab against empty space
                    // reduces coverage without darkening the authored hue.
                    if(brush.op==Op::Erase) target[3]=0;
                    const float old=page[i][3]*(1-w),added=w*target[3];
                    const float coverage=old+added;
                    for(int j=0;j<3;j++) if(brush.mask&(1u<<j))
                        page[i][j]=coverage>0 ? std::clamp((old*page[i][j]+added*target[j])/coverage,0.f,1.f)
                                               : grid.fallback[j];
                    page[i][3]=std::clamp(coverage,0.f,1.f);
                    continue;
                }
                if(overlay) {
                    auto& v=page[i];
                    if(brush.op==Op::Add || brush.op==Op::Subtract) {
                        const float delta=w*target[0];
                        v[0]=std::clamp(v[0]+(brush.op==Op::Add?delta:-delta),0.f,1.f);
                        v[1]=std::min(1.f,v[1]+delta);
                    } else {
                        v[0]+=w*(target[0]-v[0]);
                        v[1]+=w*((brush.op==Op::Smooth ? target[1] : 1.f)-v[1]);
                    }
                    continue;
                }
                for(int j=0;j<channels(grid.role);++j) if(mask&(1u<<j)) {
                    float& v=page[i][j];
                    const bool reversed=(inverted&(1u<<j))!=0;
                    if(brush.op==Op::Add || brush.op==Op::Subtract) {
                        const float step=(brush.op==Op::Add)!=reversed ? w*target[j] : -w*target[j];
                        v=std::clamp(v+step,0.f,1.f);
                    } else {
                        // Smoothing taps are already expressed in storage space.
                        const float goal=reversed && brush.op!=Op::Smooth ? 1-target[j] : target[j];
                        v=w==1 ? goal : v+w*(goal-v);
                    }
                }
            }
            if(page!=prior) {
                if(!normalize(key,prior,page,writes,newlyTouched)) return false;
                if(page==prior) continue;
                if(!originals.count({grid.id,key})) newlyTouched[grid.id].push_back({key,prior});
                writes[grid.id].push_back({key,page});
            }
        }
        return valid;
    }
    bool replay(std::deque<Stroke>& from,std::deque<Stroke>& to,bool backwards) {
        if(running) return false;
        while(!from.empty() && !db.get(from.back().id).id) from.pop_back();
        if(from.empty()) return false;
        auto& stroke=from.back();
        if(!db.applyBatch(backwards ? stroke.before : stroke.after)) return false;
        to.push_back(std::move(stroke));
        from.pop_back();
        return true;
    }
};
Painter::Painter(Library& db):impl(std::make_shared<Impl>(db)) {}
bool Painter::active() const { return impl->running; }
bool Painter::begin(Id id,const Brush& b,const std::vector<DensityTarget>& eraseTargets) {
    auto& s=*impl;
    if(s.running) return false;
    s.field=s.db.get(id);
    if(b.density!=DensityMask::None && (s.field.role==Role::Color || s.field.role==Role::Colormap))
        return false;
    s.plane=overlay();
    if(!s.field.id || s.field.locked || !(b.radius>0 && b.radius<=24*s.field.pitch()) ||
       !(b.spacing>0 && b.spacing<=2) || !(b.falloff>=0 && b.falloff<=1) ||
       !(b.strength>=0 && b.strength<=1) || s.plane.axis<0 || s.plane.axis>2 ||
       (b.mode==Mode::Section && !std::isfinite(s.plane.plane))) return false;
    for(float v:b.value) if(!(v>=0 && v<=1)) return false;
    if(!(b.exponent>=.1f && b.exponent<=5 && b.scale>=.1f && b.scale<=10) || !std::isfinite(b.rotation)) return false;
    if(!b.mapping.valid()) return false;
    if(b.alpha && (!b.alpha->width || !b.alpha->height ||
        b.alpha->pixels.size()!=size_t(b.alpha->width)*b.alpha->height)) return false;
    if(!s.configure(b)) return false;
    s.erasers.clear();
    if(b.density==DensityMask::Override && s.field.role!=Role::Pair) return false;
    for(const auto& target:eraseTargets) {
        if(b.density==DensityMask::None || target.mode==DensityMask::None) return false;
        auto& g=s.erasers[target.field];
        g.desc=s.db.get(target.field);
        const auto role=g.desc.role;
        if(!g.desc.id || g.desc.locked || !g.desc.visible || role==Role::Color || role==Role::Colormap ||
           target.channel>=unsigned(channels(role))) return false;
        const unsigned bit=1u<<target.channel;
        const bool inverted=target.mode==DensityMask::Inverted;
        const bool overlay=target.mode==DensityMask::Override;
        if((overlay && (role!=Role::Pair || target.channel!=0)) ||
           (g.mask && g.overlay!=overlay) ||
           ((g.mask&bit) && bool(g.inverted&bit)!=inverted)) return false;
        g.mask|=bit;
        if(inverted) g.inverted|=bit;
        g.overlay=overlay;
    }
    if(!s.erasers.empty() && !s.erasers.count(id)) return false;
    s.frame={};
    s.brush=b;
    s.running=true;
    gap();
    return true;
}
void Painter::tool(Op op,float radius) {
    auto& s=*impl;
    if(!s.running || !(radius>0 && radius<=24*s.field.pitch())) return;
    if(s.brush.radius!=radius) s.remaining*=radius/s.brush.radius;
    s.brush.radius=radius;
    s.brush.op=op;
}
void Painter::gap() { impl->connected=false; }
bool Painter::move(Point p,Point normal) {
    auto& s=*impl;
    if(!s.running || !finite(p) || !finite(normal)) return false;
    // The captured plane constrains only the center and spacing. Stamps use the full sphere.
    if(s.brush.mode==Mode::Section) p[s.plane.axis]=s.plane.plane;
    const float step=std::max(s.brush.radius*s.brush.spacing,.1f*s.field.pitch());
    if(!s.connected) {
        if(!s.stamp(p,normal)) return false;
        s.connected=true;
        s.remaining=step;
    } else {
        Point delta{p[0]-s.last[0],p[1]-s.last[1],p[2]-s.last[2]};
        float distance=length(delta);
        if(!std::isfinite(distance) || distance>4096*step) return false;
        while(s.remaining<=distance && distance>0) {
            Point q=s.last;
            for(int i=0;i<3;++i) q[i]+=delta[i]*(s.remaining/distance);
            if(!s.stamp(q,normal)) return false;
            s.remaining+=step;
        }
        s.remaining-=distance;
    }
    s.last=p;
    return true;
}
bool Painter::end(bool cancel) {
    auto& s=*impl;
    if(!s.running) return false;
    Stroke stroke;
    stroke.id=s.field.id;
    stroke.pages=s.originals.size();
    for(auto& [address,original]:s.originals) {
        auto [id,key]=address;
        stroke.before[id].push_back({key,original});
        if(!cancel) {
            Page page;
            if(!s.db.read(id,key,page)) cancel=true;
            else stroke.after[id].push_back({key,page});
        }
    }
    if(cancel && !stroke.before.empty() && !s.db.applyBatch(stroke.before)) return false;
    s.originals.clear();
    s.running=false;
    if(cancel || stroke.before.empty()) return false;
    s.future.clear();
    s.history.push_back(std::move(stroke));
    size_t pages=0;
    for(const auto& item:s.history) pages+=item.pages;
    while(pages>historyPages || s.history.size()>128) {
        pages-=s.history.front().pages;
        s.history.pop_front();
    }
    return true;
}
bool Painter::undo() { return impl->replay(impl->history,impl->future,true); }
bool Painter::redo() { return impl->replay(impl->future,impl->history,false); }
void Painter::clear() { impl=std::make_shared<Impl>(impl->db); }
Painter& painter() { static Painter tool(library()); return tool; }
}
