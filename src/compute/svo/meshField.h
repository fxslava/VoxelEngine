#pragma once
#include "geometry/mesh.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace compute::svo {
namespace meshQuery {
    using uint = uint32_t;
    template<class T> inline T meshRead(const uint8_t* src) {
        T result;
        std::memcpy(&result,src,sizeof(result));
        return result;
    }
#define ISOLITH_MESH_CPU
#include "shaders/meshDistance.hlsli"
#undef ISOLITH_MESH_CPU
}

// Instances reference this immutable query and upload interface. The BVH
// representation is selected once, before traversing any density samples.
enum class MeshRepresentation : uint32_t { DirectMesh };
class MeshField {
public:
    using Point = DirectX::XMFLOAT3;
    virtual ~MeshField() = default;
    virtual MeshRepresentation representation() const noexcept = 0;
    virtual uint64_t key() const = 0;
    virtual uint32_t nodeCount() const = 0;
    virtual Point minimum() const = 0;
    virtual Point maximum() const = 0;
    virtual const std::vector<uint8_t>& bytes() const = 0;
    virtual float distance(Point p,float reach=1e9f) const = 0;
    static std::shared_ptr<const MeshField> acquire(const std::shared_ptr<const geometry::Mesh>&);
};

// A median split on the widest centroid axis bounds recursion depth even for
// repeated centroids. Store preorder escape indices, never a per-query stack.
// All instances of one immutable scene asset share the same packed bytes.
class DirectMeshField final : public MeshField {
    friend class MeshField;
    struct Node {
        Point lo;
        uint32_t escape;
        Point hi;
        uint32_t range;
    };
    struct Triangle { Point a,b,c; };
    static_assert(sizeof(Node)==32 && sizeof(Triangle)==36);
    std::shared_ptr<const geometry::Mesh> asset;
    Node root{};
    uint32_t axis=0;
    static Point rotate(Point p,uint32_t k) {
        return k==1 ? Point{p.y,p.z,p.x} : k==2 ? Point{p.z,p.x,p.y} : p;
    }
    static float boxDistance2(Point p,const Node& n) {
        const float x=std::max({n.lo.x-p.x,p.x-n.hi.x,0.f});
        const float y=std::max({n.lo.y-p.y,p.y-n.hi.y,0.f});
        const float z=std::max({n.lo.z-p.z,p.z-n.hi.z,0.f});
        return x*x+y*y+z*z;
    }
    // A vertex from any leaf bounds the true distance from above. Starting
    // with an inexpensive nearby candidate avoids walking one entire side
    // of a dense object when picking has no narrow band.
    float initialBound(Point p) const {
        using namespace meshQuery;
        auto getNode=[&](uint32_t i) { return meshRead<Node>(payload.data()+i*sizeof(Node)); };
        auto index=0u;
        auto n=root;
        while (!(n.range&7u)) {
            const auto left=getNode(index+1);
            const auto right=getNode(left.escape);
            if (boxDistance2(p,left)<=boxDistance2(p,right)) { ++index; n=left; }
            else { index=left.escape; n=right; }
        }
        const auto start=root.escape*sizeof(Node)+(n.range>>3)*sizeof(Triangle);
        const auto a=meshRead<Point>(payload.data()+start);
        return std::hypot(a.x-p.x,a.y-p.y,a.z-p.z);
    }
    std::vector<uint8_t> payload;
    uint64_t signature = 1469598103934665603ull;

    static void include(Point& lo,Point& hi,const Point& p) {
        lo.x=std::min(lo.x,p.x); lo.y=std::min(lo.y,p.y); lo.z=std::min(lo.z,p.z);
        hi.x=std::max(hi.x,p.x); hi.y=std::max(hi.y,p.y); hi.z=std::max(hi.z,p.z);
    }
    static Point centre(const Triangle& t) {
        return {(t.a.x+t.b.x+t.c.x)/3,(t.a.y+t.b.y+t.c.y)/3,(t.a.z+t.b.z+t.c.z)/3};
    }
    static void partition(std::vector<Triangle>& tris,std::vector<Node>& nodes,
                          uint32_t first,uint32_t end) {
        const auto index=uint32_t(nodes.size());
        Node n{tris[first].a,0,tris[first].a,0};
        auto lo=centre(tris[first]), hi=lo;
        for (auto i=first;i<end;++i) {
            const auto& t=tris[i];
            include(n.lo,n.hi,t.a);
            include(n.lo,n.hi,t.b);
            include(n.lo,n.hi,t.c);
            include(lo,hi,centre(t));
        }
        nodes.emplace_back();
        if (end-first<=4) {
            n.range=(first<<3)|(end-first);
        } else {
            const float dx=hi.x-lo.x,dy=hi.y-lo.y,dz=hi.z-lo.z;
            const auto split=dx>=dy && dx>=dz ? &Point::x : dy>=dz ? &Point::y : &Point::z;
            const auto mid=first+(end-first)/2;
            std::nth_element(tris.begin()+first,tris.begin()+mid,tris.begin()+end,
                [split](const Triangle& a,const Triangle& b) { return centre(a).*split < centre(b).*split; });
            partition(tris,nodes,first,mid);
            partition(tris,nodes,mid,end);
        }
        n.escape=uint32_t(nodes.size());
        nodes[index]=n;
    }
    explicit DirectMeshField(std::shared_ptr<const geometry::Mesh> mesh) : asset(std::move(mesh)) {
        const auto& indices=asset->indices;
        std::vector<Triangle> triangles;
        triangles.reserve(indices.size()/3);
        const auto& v=asset->positions;
        Point lo=v.at(indices[0]),hi=lo;
        for (auto i:indices) include(lo,hi,v.at(i));
        // Cast along the shortest axis. Otherwise parity on a thin slab can
        // visit hundreds of coplanar leaves even when the band is tiny.
        const float x=hi.x-lo.x,y=hi.y-lo.y,z=hi.z-lo.z;
        if (indices.size()>12) axis=y<x && y<=z ? 1u : z<x && z<y ? 2u : 0u;
        for (size_t i=0;i<indices.size();i+=3)
            triangles.push_back({rotate(v[indices[i]],axis),rotate(v[indices[i+1]],axis),
                                 rotate(v[indices[i+2]],axis)});
        std::vector<Node> nodes;
        nodes.reserve(triangles.size());
        partition(triangles,nodes,0,uint32_t(triangles.size()));
        // Internal nodes have an empty range. A single leaf uses axis zero.
        nodes.front().range|=axis<<30;
        root=nodes.front();
        const auto bytes=nodes.size()*sizeof(Node);
        payload.resize(bytes+triangles.size()*sizeof(Triangle));
        std::memcpy(payload.data(),nodes.data(),bytes);
        std::memcpy(payload.data()+bytes,triangles.data(),triangles.size()*sizeof(Triangle));
        // A replacement may retain the authored id and exact bounds.
        for (auto b:payload) signature=(signature^b)*1099511628211ull;
    }
public:
    MeshRepresentation representation() const noexcept override { return MeshRepresentation::DirectMesh; }
    uint64_t key() const override { return signature; }
    uint32_t nodeCount() const override { return root.escape; }
    Point minimum() const override { return rotate(root.lo,(3-axis)%3); }
    Point maximum() const override { return rotate(root.hi,(3-axis)%3); }
    const std::vector<uint8_t>& bytes() const override { return payload; }
    float distance(Point p,float reach=1e9f) const override {
        const auto q=rotate(p,axis);
        if (boxDistance2(q,root)>=reach*reach) return reach;
        const auto span=std::max({root.hi.x-root.lo.x,root.hi.y-root.lo.y,root.hi.z-root.lo.z});
        if (reach>span*.125f && root.escape>31) reach=std::min(reach,initialBound(q));
        return meshQuery::meshField(payload.data(),nodeCount(),reach,p.x,p.y,p.z);
    }
    // Every leaf has at least two triangles under median subdivision,
    // except for a single unsplit root. Thus nodes <= triangles. Reserve
    // padding space and stay inside the 29-bit index and signed offset.
    static constexpr size_t maxPackedTriangles = (INT32_MAX-15)/(sizeof(Triangle)+sizeof(Node));
    static_assert(maxPackedTriangles<(1u<<29));
};

inline std::shared_ptr<const MeshField> MeshField::acquire(const std::shared_ptr<const geometry::Mesh>& mesh) {
    if (!mesh || !mesh->solid || mesh->indices.empty() || mesh->indices.size()%3 ||
        mesh->indices.size()/3>DirectMeshField::maxPackedTriangles) return {};
    // A live MeshField keeps its source alive, so pointer reuse cannot
    // alias another mesh. Expired entries hold neither geometry nor BVH.
    static std::mutex guard;
    static std::unordered_map<const geometry::Mesh*,std::weak_ptr<const MeshField>> cache;
    std::lock_guard lock(guard);
    auto it=cache.find(mesh.get());
    if (it!=cache.end()) if (auto existing=it->second.lock()) return existing;
    for (auto entry=cache.begin();entry!=cache.end();)
        if (entry->second.expired()) entry=cache.erase(entry); else ++entry;
    auto created=std::shared_ptr<const MeshField>(new DirectMeshField(mesh));
    cache[mesh.get()]=created;
    return created;
}
}
