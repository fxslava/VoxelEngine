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

// A median split on the widest centroid axis bounds recursion depth even for
// repeated centroids. Store preorder escape indices, never a per-query stack.
// All instances of one immutable scene asset share the same packed bytes.
class MeshField {
    using Point = DirectX::XMFLOAT3;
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
            const auto axis=dx>=dy && dx>=dz ? &Point::x : dy>=dz ? &Point::y : &Point::z;
            const auto mid=first+(end-first)/2;
            std::nth_element(tris.begin()+first,tris.begin()+mid,tris.begin()+end,
                [axis](const Triangle& a,const Triangle& b) { return centre(a).*axis < centre(b).*axis; });
            partition(tris,nodes,first,mid);
            partition(tris,nodes,mid,end);
        }
        n.escape=uint32_t(nodes.size());
        nodes[index]=n;
    }
    explicit MeshField(std::shared_ptr<const geometry::Mesh> mesh) : asset(std::move(mesh)) {
        const auto& indices=asset->indices;
        std::vector<Triangle> triangles;
        triangles.reserve(indices.size()/3);
        const auto& v=asset->positions;
        for (size_t i=0;i<indices.size();i+=3)
            triangles.push_back({v.at(indices[i]),v.at(indices[i+1]),v.at(indices[i+2])});
        std::vector<Node> nodes;
        partition(triangles,nodes,0,uint32_t(triangles.size()));
        root=nodes.front();
        const auto bytes=nodes.size()*sizeof(Node);
        payload.resize(bytes+triangles.size()*sizeof(Triangle));
        std::memcpy(payload.data(),nodes.data(),bytes);
        std::memcpy(payload.data()+bytes,triangles.data(),triangles.size()*sizeof(Triangle));
        // A replacement may retain the authored id and exact bounds.
        for (auto b:payload) signature=(signature^b)*1099511628211ull;
    }
public:
    static std::shared_ptr<const MeshField> acquire(const std::shared_ptr<const geometry::Mesh>& mesh) {
        if (!mesh || !mesh->solid || mesh->indices.empty() || mesh->indices.size()%3 ||
            mesh->indices.size()/3>INT32_MAX/(sizeof(Triangle)+sizeof(Node))) return {};
        // A live MeshField keeps its source alive, so pointer reuse cannot
        // alias another mesh. Expired entries hold neither geometry nor BVH.
        static std::mutex guard;
        static std::unordered_map<const geometry::Mesh*,std::weak_ptr<const MeshField>> cache;
        std::lock_guard lock(guard);
        auto it=cache.find(mesh.get());
        if (it!=cache.end()) if (auto existing=it->second.lock()) return existing;
        for (auto entry=cache.begin();entry!=cache.end();)
            if (entry->second.expired()) entry=cache.erase(entry); else ++entry;
        auto created=std::shared_ptr<const MeshField>(new MeshField(mesh));
        cache[mesh.get()]=created;
        return created;
    }
    uint64_t key() const { return signature; }
    uint32_t nodeCount() const { return root.escape; }
    Point minimum() const { return root.lo; }
    Point maximum() const { return root.hi; }
    const std::vector<uint8_t>& bytes() const { return payload; }
    float distance(Point p,float reach=1e9f) const {
        return meshQuery::meshField(payload.data(),nodeCount(),reach,p.x,p.y,p.z);
    }
};
}
