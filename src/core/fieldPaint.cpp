#include "core/fields.h"
#include "compute/svo/terrainAuthoring.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <map>

namespace core::fields {
namespace {
constexpr size_t maxStrokePages=8192, historyPages=16384;
struct Stroke {
    Id id=0;
    std::vector<Write> before, after;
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
    std::map<Key,Page> originals;
    std::deque<Stroke> history, future;
    explicit Impl(Library& source):db(source) {}

    // Build an orthonormal frame once per stamp. Free volume uses XY.
    struct Projection {
        Point u{},v{};
        float c=1,s=0;
        Projection(Point n,const Brush& b) {
            if(!b.alpha) return;
            float size=length(n);
            if(size<1.e-6f) n={0,0,1};
            else for(auto& d:n) d/=size;
            u=std::abs(n[1])<.95f ? Point{n[2],0,-n[0]} : Point{n[1],-n[0],0};
            const float norm=length(u);
            for(auto& d:u) d/=norm;
            v={n[1]*u[2]-n[2]*u[1],n[2]*u[0]-n[0]*u[2],n[0]*u[1]-n[1]*u[0]};
            c=std::cos(b.rotation)/b.scale;
            s=std::sin(b.rotation)/b.scale;
        }
        float sample(const Brush& b,Point d) const {
            auto dot=[&](Point a){return (d[0]*a[0]+d[1]*a[1]+d[2]*a[2])/b.radius;};
            const float x=dot(u),y=dot(v);
            float a=x*c-y*s,t=x*s+y*c;
            if(std::abs(a)>1 || std::abs(t)>1) return 0;
            const auto& m=*b.alpha;
            a=(a+1)*.5f*(m.width-1);
            t=(t+1)*.5f*(m.height-1);
            const unsigned i=unsigned(a),j=unsigned(t);
            constexpr auto mix=[](float x0,float x1,float f){return x0+(x1-x0)*f;};
            const auto row=[&](unsigned k) {
                const auto* p=m.pixels.data()+size_t(k)*m.width;
                return mix(float(p[i]),float(p[std::min(i+1,m.width-1)]),a-i);
            };
            const float w=mix(row(j),row(std::min(j+1,m.height-1)),t-j)/65535.f;
            return b.invertAlpha?1.f-w:w;
        }
    };
    bool stamp(Point p,Point normal) {
        const Projection projection(normal,brush);
        const float h=field.pitch(), radius=brush.radius;
        int a[3],b[3];
        for(int i=0;i<3;++i) {
            const float c=(p[i]-field.origin[i])/h;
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
            if(inserted && !db.read(field.id,key,it->second)) valid=false;
            return it->second[(x-4*key.x)+4*(z-4*key.z)+16*(y-4*key.y)];
        };
        std::vector<Write> writes, newlyTouched;
        for(int ky=owner(a[1]);ky<=owner(b[1]);++ky)
        for(int kz=owner(a[2]);kz<=owner(b[2]);++kz)
        for(int kx=owner(a[0]);kx<=owner(b[0]);++kx) {
            Key key{kx,ky,kz};
            Page page;
            if(!db.read(field.id,key,page)) return false;
            const auto prior=page;
            for(int i=0;i<64;++i) {
                const int x=kx*4+i%4,y=ky*4+i/16,z=kz*4+(i/4)%4;
                if(x<a[0] || x>b[0] || y<a[1] || y>b[1] || z<a[2] || z>b[2]) continue;
                Point d{field.origin[0]+(x+.5f)*h-p[0],field.origin[1]+(y+.5f)*h-p[1],
                        field.origin[2]+(z+.5f)*h-p[2]};
                if(brush.mode==Mode::Surface &&
                   std::abs(d[0]*normal[0]+d[1]*normal[1]+d[2]*normal[2])>.85f*h) continue;
                const float t=length(d)/radius;
                if(t>1) continue;
                float w=brush.falloff>0 ? std::min(1.f,(1-t)/brush.falloff) : 1;
                w=brush.strength*(brush.op==Op::Fill ? 1 : w*w*(3-2*w));
                if(brush.exponent!=1.f && brush.op!=Op::Fill)
                    w=brush.strength*std::pow(w/std::max(brush.strength,1.e-12f),brush.exponent);
                if(brush.alpha) w*=projection.sample(brush,d);
                if(w<=0) continue;
                Value target=brush.value;
                if(brush.op==Op::Erase) target=field.fallback;
                if(brush.op==Op::Smooth) {
                    target={};
                    const Value taps[]={at(x-1,y,z),at(x+1,y,z),at(x,y-1,z),at(x,y+1,z),
                                        at(x,y,z-1),at(x,y,z+1)};
                    for(auto& tap:taps) for(int j=0;j<4;++j) target[j]+=tap[j]/6;
                }
                for(int j=0;j<channels(field.role);++j) if(brush.mask&(1u<<j)) {
                    float& v=page[i][j];
                    if(brush.op==Op::Add) v=std::min(1.f,v+w*target[j]);
                    else if(brush.op==Op::Subtract) v=std::max(0.f,v-w*target[j]);
                    else v=w==1 ? target[j] : v+w*(target[j]-v);
                }
            }
            if(page!=prior) {
                if(!originals.count(key)) newlyTouched.push_back({key,prior});
                if(originals.size()+newlyTouched.size()>maxStrokePages) return false;
                writes.push_back({key,page});
            }
        }
        if(!valid || (!writes.empty() && !db.apply(field.id,writes))) return false;
        for(auto& page:newlyTouched) originals.emplace(page.key,page.data);
        return true;
    }
    bool replay(std::deque<Stroke>& from,std::deque<Stroke>& to,bool backwards) {
        if(running) return false;
        while(!from.empty() && !db.get(from.back().id).id) from.pop_back();
        if(from.empty()) return false;
        auto& stroke=from.back();
        if(!db.apply(stroke.id,backwards ? stroke.before : stroke.after)) return false;
        to.push_back(std::move(stroke));
        from.pop_back();
        return true;
    }
};
Painter::Painter(Library& db):impl(std::make_shared<Impl>(db)) {}
bool Painter::active() const { return impl->running; }
bool Painter::begin(Id id,const Brush& b) {
    auto& s=*impl;
    if(s.running) return false;
    s.field=s.db.get(id);
    s.plane=overlay();
    if(!s.field.id || s.field.locked || !(b.radius>0 && b.radius<=24*s.field.pitch()) ||
       !(b.spacing>0 && b.spacing<=2) || !(b.falloff>=0 && b.falloff<=1) ||
       !(b.strength>=0 && b.strength<=1) || s.plane.axis<0 || s.plane.axis>2 ||
       (b.mode==Mode::Section && !std::isfinite(s.plane.plane))) return false;
    for(float v:b.value) if(!(v>=0 && v<=1)) return false;
    if(!(b.exponent>=.1f && b.exponent<=5 && b.scale>=.1f && b.scale<=10) || !std::isfinite(b.rotation)) return false;
    if(b.alpha && (!b.alpha->width || !b.alpha->height ||
        b.alpha->pixels.size()!=size_t(b.alpha->width)*b.alpha->height)) return false;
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
    for(auto& [key,original]:s.originals) {
        stroke.before.push_back({key,original});
        if(!cancel) {
            Page page;
            if(!s.db.read(stroke.id,key,page)) cancel=true;
            else stroke.after.push_back({key,page});
        }
    }
    if(cancel && !stroke.before.empty() && !s.db.apply(stroke.id,stroke.before)) return false;
    s.originals.clear();
    s.running=false;
    if(cancel || stroke.before.empty()) return false;
    s.future.clear();
    s.history.push_back(std::move(stroke));
    size_t pages=0;
    for(const auto& item:s.history) pages+=item.before.size();
    while(pages>historyPages || s.history.size()>128) {
        pages-=s.history.front().before.size();
        s.history.pop_front();
    }
    return true;
}
bool Painter::undo() { return impl->replay(impl->history,impl->future,true); }
bool Painter::redo() { return impl->replay(impl->future,impl->history,false); }
void Painter::clear() { impl=std::make_shared<Impl>(impl->db); }
Painter& painter() { static Painter tool(library()); return tool; }
}
