#pragma once

#include "compute/svo/rockModifier.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

// Authoring, picking and the GPU upload use the same local-space polyline.
// Each chord carries the two endpoint profiles in its own transported frame.
// The GPU mirror consumes float4/uint4 rows. No host pointers or padded bools.
namespace compute::svo {
    struct SplineSegment {
        DirectX::XMFLOAT3 start;    float length;
        DirectX::XMFLOAT3 dir;      float invLength;
        DirectX::XMFLOAT3 right;    float halfWidth;
        DirectX::XMFLOAT3 up;       float halfHeight;
        DirectX::XMFLOAT3 endRight; float endHalfWidth;
        DirectX::XMFLOAT3 endUp;    float endHalfHeight;
        DirectX::XMFLOAT3 lo;       uint32_t first;
        DirectX::XMFLOAT3 hi;       uint32_t last;
    };
    struct SplineNode {
        DirectX::XMFLOAT3 lo; uint32_t escape;
        DirectX::XMFLOAT3 hi; uint32_t segment;
    };
    static_assert(sizeof(SplineSegment) == 128 && sizeof(SplineNode) == 32);

    struct SplineFrame {
        DirectX::XMFLOAT3 center{}, right{1,0,0}, up{0,1,0};
        float halfWidth = 0, halfHeight = 0;
        uint32_t span = 0;
        float t = 0;
    };

    class SplineSweep {
        using V = DirectX::XMFLOAT3;
        using Profile = core::SplineProfile;
        using Component = core::VoxelSplineComponent;

        static V add(V a, V b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
        static V sub(V a, V b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
        static V mul(V a, float b) { return {a.x*b, a.y*b, a.z*b}; }
        static V mix(V a, V b, float t) { return add(a,mul(sub(b,a),t)); }
        static float dot(V a, V b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
        static V cross(V a, V b) {
            return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
        }
        static float length(V a) { return std::sqrt(dot(a,a)); }
        static V unit(V a, V fallback = {0,0,1}) {
            const float size = length(a);
            return size > 1e-6f ? mul(a,1.f/size) : fallback;
        }
        static float hypot2(float x, float y) { return std::sqrt(x*x+y*y); }
        static bool equal(V a,V b) { return a.x==b.x && a.y==b.y && a.z==b.z; }
        static V lower(V a,V b) { return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)}; }
        static V upper(V a,V b) { return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)}; }
        static bool touches(V lo,V hi,V a,V b,float r) {
            return a.x<=hi.x+r && b.x>=lo.x-r && a.y<=hi.y+r && b.y>=lo.y-r &&
                   a.z<=hi.z+r && b.z>=lo.z-r;
        }
        static constexpr float pi = 3.14159265358979323846f;
        static constexpr uint32_t branch = UINT32_MAX;

    public:
        explicit SplineSweep(const Component& spline, float customRadius = 1.42f,
                             const SplineSweep* previous = nullptr)
            : path_(spline), customRadius_(std::max(1.f,customRadius)) {
            build(previous);
        }
        const Component& parameters() const { return path_; }
        const std::vector<SplineSegment>& segments() const { return segments_; }
        const std::vector<SplineNode>& nodes() const { return nodes_; }
        WorldBounds bounds() const {
            return nodes_.empty() ? WorldBounds{} : WorldBounds{nodes_[0].lo,nodes_[0].hi};
        }
        size_t bytes() const {
            return sizeof(*this) + segments_.capacity()*sizeof(SplineSegment)
                + nodes_.capacity()*sizeof(SplineNode) + spans_.capacity()*sizeof(Span)
                + path_.points.capacity()*sizeof(core::SplinePoint);
        }
        uint32_t rebuiltSpans() const { return rebuilt_; }

        static V tangent(const Component& spline, uint32_t i) {
            const auto& pts = spline.points;
            const auto n = uint32_t(pts.size());
            if (n<2 || i>=n) return {};
            if (dot(pts[i].tangent,pts[i].tangent)>1e-12f) return pts[i].tangent;
            const bool loop = spline.closed && n>2;
            const auto a = i ? i-1 : (loop ? n-1 : 0);
            const auto b = i+1<n ? i+1 : (loop ? 0 : i);
            const V chord = sub(pts[b].position,pts[a].position);
            return a==i || b==i ? chord : mul(chord,0.5f);
        }

        bool intersects(const WorldBounds& box,float dilation = 0) const {
            if (box.isEmpty()) return false;
            for (uint32_t i=0; i<nodes_.size();) {
                const auto& n = nodes_[i];
                if (!touches(n.lo,n.hi,box.min,box.max,dilation)) i=n.escape;
                else if (n.segment!=branch) return true;
                else ++i;
            }
            return false;
        }

        template<typename Slice>
        float sdf(V point,float band,const Slice& slice,uint32_t* evaluations=nullptr) const {
            float best = band;
            for (uint32_t i=0; i<nodes_.size();) {
                const auto& n = nodes_[i];
                if (!touches(n.lo,n.hi,point,point,std::max(0.f,best))) {
                    i=n.escape;
                    continue;
                }
                ++i;
                if (n.segment==branch) continue;
                if (evaluations) ++*evaluations;
                best = std::min(best,segmentDistance(segments_[n.segment],point,slice));
            }
            return best;
        }
        float sdf(V point,float band) const {
            return sdf(point,band,[](float,float){ return 1e9f; });
        }

        // Previous and current boxes stay separate, including after a long move.
        // Match unchanged suffixes after insertion/removal by comparing the
        // actual GPU records, including any downstream change of orientation.
        std::vector<WorldBounds> changedBounds(const SplineSweep& previous) const {
            std::vector<WorldBounds> dirty;
            const auto& old=previous.segments_;
            const bool same = compatible(previous);
            const auto stable=[&](size_t i,size_t j) {
                const auto& s=old[i];
                if (std::memcmp(&s,&segments_[j],sizeof(SplineSegment))) return false;
                if (s.first && (!equal(old.front().start,segments_.front().start) ||
                                !equal(old.front().dir,segments_.front().dir))) return false;
                if (s.last && (!equal(old.back().start,segments_.back().start) ||
                               !equal(old.back().dir,segments_.back().dir) ||
                               old.back().length!=segments_.back().length)) return false;
                return true;
            };
            auto emit = [&](const SplineSegment& s){ dirty.push_back({s.lo,s.hi}); };
            size_t a=old.size(), b=segments_.size();
            if (same) {
                while (a && b && stable(a-1,b-1)) {
                    --a;
                    --b;
                }
            }
            for (size_t i=0; i<std::max(a,b); ++i) {
                if (same && i<a && i<b && stable(i,i)) continue;
                if (i<a) emit(old[i]);
                if (i<b) emit(segments_[i]);
            }
            return dirty;
        }

        std::vector<SplineFrame> preview() const {
            std::vector<SplineFrame> out;
            out.reserve(segments_.size()+1);
            for (uint32_t i=0; i<spans_.size(); ++i) {
                const auto& span=spans_[i];
                for (uint32_t j=0; j<span.count; ++j) {
                    const auto& s=segments_[span.begin+j];
                    out.push_back({s.start,s.right,s.up,s.halfWidth,s.halfHeight,i,float(j)/span.count});
                }
            }
            if (!out.empty()) {
                const auto& s=segments_.back();
                out.push_back({add(s.start,mul(s.dir,s.length)),s.endRight,s.endUp,
                               s.endHalfWidth,s.endHalfHeight,out.back().span,1});
            }
            return out;
        }
        SplineFrame controlFrame(uint32_t i) const {
            if (i>=path_.points.size()) return {};
            for (uint32_t j=i; j<spans_.size(); ++j) {
                if (spans_[j].count) {
                    const auto& s=segments_[spans_[j].begin];
                    return {path_.points[i].position,s.right,s.up,s.halfWidth,s.halfHeight,i,0};
                }
            }
            if (segments_.empty()) return {path_.points[i].position};
            const auto& s=segments_.back();
            return {path_.points[i].position,s.endRight,s.endUp,s.endHalfWidth,s.endHalfHeight,i,1};
        }
        std::vector<V> outline(const SplineFrame& f,unsigned count=32) const {
            std::vector<V> out;
            out.reserve(count);
            const auto box=[](float x,float y){ return std::max(std::abs(x),std::abs(y))-1; };
            for (unsigned i=0; i<count; ++i) {
                const float angle = 2*pi*i/count;
                const float x=f.halfWidth*std::cos(angle), y=f.halfHeight*std::sin(angle);
                float low=0, high=1.5f;
                for (int step=0; step<12; ++step) {
                    const float t=(low+high)*.5f;
                    if (sideDistance(x*t,y*t,f.halfWidth,f.halfHeight,box)<0) low=t;
                    else high=t;
                }
                out.push_back(add(f.center,add(mul(f.right,x*low+path_.offset.x),
                                               mul(f.up,y*low+path_.offset.y))));
            }
            return out;
        }

    private:
        template<typename Slice>
        float sideDistance(float x,float y,float w,float h,const Slice& slice) const {
            const float dx=std::abs(x)-w, dy=std::abs(y)-h;
            const float box=std::max(dx,dy);
            switch (path_.profile) {
            case Profile::Arch:
                if (y<=0) return box;
                [[fallthrough]];
            case Profile::Circle:
            case Profile::Ellipse:
                return std::max(box,(hypot2(x/w,y/h)-1)*std::min(w,h));
            case Profile::RoundedRectangle: {
                const float r=std::clamp(path_.cornerRadius,0.f,std::min(w,h));
                return std::min(box+r,0.f)+hypot2(std::max(dx+r,0.f),std::max(dy+r,0.f))-r;
            }
            case Profile::Trapezoid: {
                const float k=w*(1-std::clamp(path_.topRatio,0.f,1.f));
                const float side=dx+k*std::clamp(y/(2*h)+.5f,0.f,1.f);
                return std::max(box,side/std::sqrt(1+k*k/(4*h*h)));
            }
            case Profile::Custom:
                return std::max(hypot2(x,y)-customRadius_*std::max(w,h),
                                slice(x/w,y/h)*std::min(w,h));
            default: return box;
            }
        }

        template<typename Slice>
        float segmentDistance(const SplineSegment& s,V p,const Slice& slice) const {
            V q=sub(p,s.start);
            const float z=dot(q,s.dir), t=std::clamp(z*s.invLength,0.f,1.f);
            q=sub(q,mul(s.dir,std::clamp(z,0.f,s.length)));
            const float x=dot(q,unit(mix(s.right,s.endRight,t)))-path_.offset.x;
            const float y=dot(q,unit(mix(s.up,s.endUp,t)))-path_.offset.y;
            const float w=s.halfWidth+t*(s.endHalfWidth-s.halfWidth);
            const float h=s.halfHeight+t*(s.endHalfHeight-s.halfHeight);
            float d=sideDistance(x,y,w,h,slice);
            if (path_.profile!=Profile::Custom) d=std::max(d,hypot2(x,y)-hypot2(w,h));
            // Join using radial continuation beyond each chord. This is a
            // capsule for a round profile. Only actual path ends cut a plane.
            const float axial=std::max(-z,z-s.length);
            if (axial>0) d+=std::sqrt(x*x+y*y+axial*axial)-hypot2(x,y);
            if (s.first) {
                const auto& cap=segments_.front();
                d=std::max(d,-dot(sub(p,cap.start),cap.dir));
            }
            if (s.last) {
                const auto& cap=segments_.back();
                d=std::max(d,dot(sub(p,cap.start),cap.dir)-cap.length);
            }
            return d;
        }
        // Double reflection in the old/new tangent bisector realizes shortest
        // arc parallel transport. No world-up cross product at a vertical turn.
        // At an exact cusp keep the previous up and reverse the lateral axis.
        static V transport(V right,V from,V to) {
            const V sum=add(from,to);
            const float norm2=dot(sum,sum);
            V result=norm2>1e-8f ? sub(right,mul(sum,2*dot(right,to)/norm2)) : mul(right,-1);
            return unit(sub(result,mul(to,dot(result,to))),initialRight(to));
        }
        static V initialRight(V dir) {
            return unit(cross(std::abs(dir.y)<.999f ? V{0,1,0} : V{0,0,-1},dir));
        }
        static V rotate(V right,V axis,float angle) {
            return add(mul(right,std::cos(angle)),mul(cross(axis,right),std::sin(angle)));
        }
        // Gently re-level at non-steep knots. Never flip a transported frame
        // just to face world up. Each level anchor terminates frame dependency.
        static V anchor(V right,V dir) {
            if (std::abs(dir.y)>.8f) return right;
            const V target=initialRight(dir);
            return dot(right,target)>.707f ? target : right;
        }

        bool compatible(const SplineSweep& previous) const {
            const auto& a=path_;
            const auto& b=previous.path_;
            return a.closed==b.closed && a.smooth==b.smooth && a.profile==b.profile &&
                a.cornerRadius==b.cornerRadius && a.topRatio==b.topRatio && a.thickness==b.thickness &&
                a.scale.x==b.scale.x && a.scale.y==b.scale.y && a.rotation==b.rotation &&
                a.offset.x==b.offset.x && a.offset.y==b.offset.y &&
                a.profileUuid==b.profileUuid && equal(a.sliceOrigin,b.sliceOrigin) &&
                equal(a.sliceRotation,b.sliceRotation) && customRadius_==previous.customRadius_;
        }

        struct Span {
            uint32_t begin=0,count=0;
            V startRight{}, endRight{}, endDir{};
        };
        struct Knot {
            V dir{}, right{};
        };

        // Local dependency stencil: Hermite derivatives look one control
        // beyond each endpoint. Check incoming orientation separately; a moved
        // knot can alter parallel transport beyond its immediate neighbours.
        bool reusable(const SplineSweep& old,uint32_t i,V startRight,V endDir) const {
            if (!equal(endDir,old.spans_[i].endDir)) return false;
            if (!equal(startRight,old.spans_[i].startRight)) return false;
            const uint32_t n=uint32_t(path_.points.size());
            const uint32_t j=(i+1)%n;
            const auto samePoint=[&](uint32_t k) {
                const auto& a=path_.points[k];
                const auto& b=old.path_.points[k];
                return equal(a.position,b.position) && a.width==b.width &&
                    a.height==b.height && a.radius==b.radius && a.roll==b.roll;
            };
            if (!samePoint(i) || !samePoint(j)) return false;
            if (path_.smooth)
                return equal(tangent(path_,i),tangent(old.path_,i)) &&
                       equal(tangent(path_,j),tangent(old.path_,j));
            return true;
        }
        static V hermite(V p0,V p1,V v0,V v1,float t) {
            const float u=1-t;
            return add(mix(p0,p1,t*t*(3-2*t)),mul(sub(mul(v0,u),mul(v1,t)),u*t));
        }
        DirectX::XMFLOAT2 extents(const core::SplinePoint& p) const {
            const bool circle=path_.profile==Profile::Circle;
            const float thickness=path_.profile==Profile::Ribbon ? path_.thickness/6.f : 1.f;
            return {std::max(.001f,(circle?p.radius:p.width*.5f)*std::abs(path_.scale.x)),
                    std::max(.001f,(circle?p.radius:p.height*thickness*.5f)*std::abs(path_.scale.y))};
        }
        void buildSpan(uint32_t i,V v0,V v1,Knot start,Knot end,bool seam) {
            auto& span=spans_[i];
            const auto& a=path_.points[i];
            const auto& b=path_.points[(i+1)%path_.points.size()];
            const auto wa=extents(a), wb=extents(b);
            // Bound chord error by max |p''| / (8 * N^2). The second
            // derivative of the cubic is affine, so endpoints suffice.
            const V delta=sub(b.position,a.position);
            const V accel0=sub(mul(delta,6),add(mul(v0,4),mul(v1,2)));
            const V accel1=sub(add(mul(v0,2),mul(v1,4)),mul(delta,6));
            const float bend=path_.smooth ? std::max(length(accel0),length(accel1)) : 0;
            const float roll=b.roll-a.roll;
            float needed=std::max(std::sqrt(bend/.2f),std::abs(roll)/15.f);
            if (seam || wa.x!=wb.x || wa.y!=wb.y || roll!=0) needed=std::max(needed,8.f);
            const uint32_t steps=uint32_t(std::clamp(std::ceil(needed),1.f,512.f));
            V p=a.position;
            auto basis=start;
            for (uint32_t j=1; j<=steps; ++j) {
                const float t=float(j)/steps;
                const V q=j==steps ? b.position : (path_.smooth ?
                    hermite(a.position,b.position,v0,v1,t) : mix(a.position,b.position,t));
                const float distance=length(sub(q,p));
                if (distance<1e-5f) continue;
                SplineSegment s{};
                s.start=p;
                s.length=distance;
                s.invLength=1.f/distance;
                s.dir=mul(sub(q,p),s.invLength);
                s.right=transport(basis.right,basis.dir,s.dir);
                basis={s.dir,s.right};
                segments_.push_back(s);
                p=q;
                ++span.count;
            }
            const V transported=transport(basis.right,basis.dir,end.dir);
            span.endRight=seam ? end.right : anchor(transported,end.dir);
            const float twist=std::atan2(dot(cross(transported,span.endRight),end.dir),
                                         dot(transported,span.endRight));
            const auto frame=[&](float t,V axis,V right,V& r,V& u,float& w,float& h) {
                const float f=t*t*(3-2*t);
                const float angle=(path_.rotation+a.roll+roll*f)*(pi/180.f)+twist*t;
                r=rotate(right,axis,angle);
                u=cross(axis,r);
                w=wa.x+(wb.x-wa.x)*f;
                h=wa.y+(wb.y-wa.y)*f;
            };
            const float shift=hypot2(path_.offset.x,path_.offset.y);
            for (uint32_t j=0; j<span.count; ++j) {
                auto& s=segments_[span.begin+j];
                const V unrolled=s.right;
                frame(float(j)/span.count,s.dir,unrolled,s.right,s.up,s.halfWidth,s.halfHeight);
                frame(float(j+1)/span.count,s.dir,unrolled,s.endRight,s.endUp,s.endHalfWidth,s.endHalfHeight);
                const float w=std::max(s.halfWidth,s.endHalfWidth);
                const float h=std::max(s.halfHeight,s.endHalfHeight);
                const float radius=shift+(path_.profile==Profile::Custom ?
                    customRadius_*std::max(w,h) : hypot2(w,h));
                const V pad{radius,radius,radius};
                const V q=add(s.start,mul(s.dir,s.length));
                s.lo=sub(lower(s.start,q),pad);
                s.hi=add(upper(s.start,q),pad);
            }
        }

        // Balanced contiguous span ranges preserve path locality, even when
        // the curve doubles back. Escape links make traversal stack-free.
        uint32_t index(uint32_t begin,uint32_t end) {
            const auto i=uint32_t(nodes_.size());
            nodes_.emplace_back();
            if (end-begin==1) {
                const auto& s=segments_[begin];
                nodes_[i]={s.lo,i+1,s.hi,begin};
            } else {
                const auto mid=begin+(end-begin)/2;
                const auto left=index(begin,mid), right=index(mid,end);
                nodes_[i]={lower(nodes_[left].lo,nodes_[right].lo),uint32_t(nodes_.size()),
                           upper(nodes_[left].hi,nodes_[right].hi),branch};
            }
            return i;
        }
        void build(const SplineSweep* old) {
            const auto n=uint32_t(path_.points.size());
            if (n<2) return;
            const bool loop=path_.closed && n>2;
            spans_.resize(loop ? n : n-1);
            if (old && (!compatible(*old) || n!=old->path_.points.size())) old=nullptr;
            segments_.reserve(old ? old->segments_.size() : spans_.size());
            const auto direction=[&](uint32_t i) {
                const V delta=i+1<n || loop ?
                    sub(path_.points[(i+1)%n].position,path_.points[i].position) :
                    sub(path_.points[i].position,path_.points[i-1].position);
                return unit(path_.smooth?tangent(path_,i):delta,unit(delta));
            };
            const auto first=direction(0);
            Knot start{first,initialRight(first)};
            for (uint32_t i=0; i<spans_.size(); ++i) {
                const uint32_t j=(i+1)%n;
                auto& span=spans_[i];
                span.begin=uint32_t(segments_.size());
                span.startRight=start.right;
                Knot end{direction(j),initialRight(first)};
                span.endDir=end.dir;
                if (equal(path_.points[i].position,path_.points[j].position)) {
                    span.endRight=transport(start.right,start.dir,end.dir);
                } else if (old && reusable(*old,i,start.right,end.dir)) {
                    const auto& saved=old->spans_[i];
                    span.count=saved.count;
                    span.endRight=saved.endRight;
                    const auto src=old->segments_.begin()+saved.begin;
                    segments_.insert(segments_.end(),src,src+span.count);
                } else {
                    ++rebuilt_;
                    buildSpan(i,tangent(path_,i),tangent(path_,j),start,end,!j);
                }
                start={end.dir,span.endRight};
            }
            if (segments_.empty()) return;
            // A joint can lie much closer to the end than the profile radius.
            // Clip nearby chords to the same cap plane until the first span
            // that clears it. Don't cut through later loops of the path.
            for (auto& s:segments_) s.first=s.last=0;
            if (!loop) {
                const auto clips=[](const SplineSegment& s,V p,V dir) {
                    const V nearPoint{dir.x<0?s.hi.x:s.lo.x,dir.y<0?s.hi.y:s.lo.y,dir.z<0?s.hi.z:s.lo.z};
                    return dot(sub(nearPoint,p),dir)<=0;
                };
                const auto& firstSegment=segments_.front();
                for (auto& s:segments_) {
                    if (dot(s.dir,firstSegment.dir)<=0 || !clips(s,firstSegment.start,firstSegment.dir)) break;
                    s.first=1;
                }
                const auto& last=segments_.back();
                const auto endpoint=add(last.start,mul(last.dir,last.length));
                for (auto it=segments_.rbegin(); it!=segments_.rend(); ++it) {
                    if (dot(it->dir,last.dir)<=0 || !clips(*it,endpoint,mul(last.dir,-1))) break;
                    it->last=1;
                }
            }
            nodes_.reserve(2*segments_.size()-1);
            index(0,uint32_t(segments_.size()));
        }

        Component path_;
        float customRadius_;
        uint32_t rebuilt_=0;
        std::vector<Span> spans_;
        std::vector<SplineSegment> segments_;
        std::vector<SplineNode> nodes_;
    };
}
