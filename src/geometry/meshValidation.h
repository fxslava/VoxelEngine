#pragma once
#include "geometry/meshPredicates.h"
#include <numeric>
#include <map>
#include <stdexcept>

namespace geometry::detail {
    inline void require(bool ok, const std::string& message) {
        if (!ok) throw std::runtime_error(message);
    }

    inline void require(bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    }

    struct Face {
        std::array<uint32_t,3> ids;
        Vec p[3];
        int axis;
        Face(const Mesh& mesh, uint32_t i) {
            for (unsigned k=0; k<3; ++k) {
                ids[k]=mesh.indices[i*3+k];
                p[k]=vec(mesh.positions[ids[k]]);
            }
            axis=dominant(cross(p[1]-p[0],p[2]-p[0]));
        }

        // Test an edge against a closed triangle. Common simplices are
        // permitted, but even a point contact elsewhere invalidates a solid.
        bool hits(Vec a, Vec b, uint32_t id) const {
            auto& x=p[0]; auto& y=p[1]; auto& z=p[2];
            const int sa=orient3(x,y,z,a), sb=orient3(x,y,z,b);
            if (sa*sb>0) return false;
            if (sa*sb<0) return sameSide(orient3(a,b,x,y),orient3(a,b,y,z),orient3(a,b,z,x));
            // The other endpoint will be tested as the start of its next edge.
            if (!sa && id!=ids[0] && id!=ids[1] && id!=ids[2] && inside(a,x,y,z,axis)) return true;
            return !sa && !sb && (crosses(a,b,x,y,axis) || crosses(a,b,y,z,axis) ||
                                  crosses(a,b,z,x,axis));
        }
        bool cuts(const Face& f) const {
            for (int k=0; k<3; ++k)
                if (f.hits(p[k],p[(k+1)%3],ids[k])) return true;
            return false;
        }

        // +X ray with a half-open edge rule on the YZ projection. Each
        // transverse crossing on a triangulation seam contributes exactly once.
        bool ray(Vec q) const {
            const int s=orient2(p[0],p[1],p[2],0);
            if (!s) return false;
            for (int k=0; k<3; ++k) {
                Vec a=p[k], b=p[(k+1)%3];
                if (s<0) std::swap(a,b);
                const int side=orient2(a,b,q,0);
                if (side<0 || (!side && (a[2]>b[2] || (a[2]==b[2] && a[1]>=b[1])))) return false;
            }
            return orient3(p[0],p[1],p[2],q)*s<0;
        }
    };

    struct Box {
        Vec lo{ INFINITY, INFINITY, INFINITY }, hi{-INFINITY,-INFINITY,-INFINITY};
        void add(Vec p) {
            for (int i=0; i<3; ++i) {
                lo[i]=std::min(lo[i],p[i]);
                hi[i]=std::max(hi[i],p[i]);
            }
        }
        bool overlaps(const Box& b) const {
            for (int i=0; i<3; ++i)
                if (lo[i]>b.hi[i] || hi[i]<b.lo[i]) return false;
            return true;
        }
    };

    // When two bounds just touch, every point common to both triangles
    // must lie on each separating plane. A convex combination can reach
    // an extremum only through vertices on that plane. Intersect these
    // vertex masks first, including on coplanar grids and clipped caps.
    inline bool intersects(const Face& a,const Face& b,const Box& boxA,const Box& boxB) {
        unsigned maskA=7, maskB=7;
        for (int d=0; d<3; ++d) {
            double plane;
            if (boxA.lo[d]==boxB.hi[d]) plane=boxA.lo[d];
            else if (boxA.hi[d]==boxB.lo[d]) plane=boxA.hi[d];
            else continue;
            for (int k=0; k<3; ++k) {
                if (a.p[k][d]!=plane) maskA&=~(1u<<k);
                if (b.p[k][d]!=plane) maskB&=~(1u<<k);
            }
            if (!maskA || !maskB) return false;
        }
        // Contact entirely contained in the common indexed edge or vertex
        // is legal. Coincident coordinates alone do not count as shared.
        int common=0, uniqueA=0;
        for (int i=0; i<3; ++i) {
            if (a.ids[i]!=b.ids[0] && a.ids[i]!=b.ids[1] && a.ids[i]!=b.ids[2]) {
                uniqueA=i;
                continue;
            }
            ++common;
            maskA&=~(1u<<i);
            for (int j=0; j<3; ++j) if (a.ids[i]==b.ids[j]) maskB&=~(1u<<j);
        }
        if (!maskA || !maskB) return false;
        if (common==2) {
            // Non-coplanar triangles sharing an edge can only meet on it.
            // In one plane, the opposite vertices must lie on opposite sides.
            int uniqueB=maskB==1 ? 0 : (maskB==2 ? 1 : 2);
            if (orient3(a.p[0],a.p[1],a.p[2],b.p[uniqueB])) return false;
            Vec x=a.p[(uniqueA+1)%3], y=a.p[(uniqueA+2)%3];
            return orient2(x,y,a.p[uniqueA],a.axis)==orient2(x,y,b.p[uniqueB],a.axis);
        }
        return a.cuts(b) || b.cuts(a);
    }

    // Median BVH for validation. No dependence on renderer residency or GPU
    // preprocessing. Queries stream candidates without building a pair list.
    class FaceTree {
        struct Node {
            Box bounds;
            uint32_t begin=0, end=0, left=0, right=0;
        };
        std::vector<Node> nodes;
        std::vector<Box> boxes;
        std::vector<uint32_t> order;

        uint32_t build(uint32_t begin, uint32_t end) {
            const auto idx=uint32_t(nodes.size());
            Node n;
            n.begin=begin;
            n.end=end;
            for (uint32_t i=begin; i<end; ++i) {
                n.bounds.add(boxes[order[i]].lo);
                n.bounds.add(boxes[order[i]].hi);
            }
            nodes.emplace_back();
            if (end-begin>8) {
                const int d=dominant(n.bounds.hi-n.bounds.lo);
                const uint32_t mid=begin+(end-begin)/2;
                std::nth_element(order.begin()+begin,order.begin()+mid,order.begin()+end,
                    [&](uint32_t i,uint32_t j) {
                        return boxes[i].lo[d]+boxes[i].hi[d] < boxes[j].lo[d]+boxes[j].hi[d];
                    });
                n.left=build(begin,mid);
                n.right=build(mid,end);
            }
            nodes[idx]=n;
            return idx;
        }
        template<class F>
        void query(const Box& b, F&& visit, uint32_t idx=0) const {
            const auto& n=nodes[idx];
            if (!b.overlaps(n.bounds)) return;
            if (n.left) {
                query(b,visit,n.left);
                query(b,visit,n.right);
            } else {
                for (uint32_t i=n.begin; i<n.end; ++i)
                    if (boxes[order[i]].overlaps(b)) visit(order[i]);
            }
        }
    public:
        explicit FaceTree(const Mesh& mesh) {
            const uint32_t count=uint32_t(mesh.indices.size()/3);
            boxes.resize(count);
            order.resize(count);
            std::iota(order.begin(),order.end(),0u);
            for (uint32_t i=0; i<count; ++i)
                for (Vec p : Face(mesh,i).p) boxes[i].add(p);
            build(0,count);
            for (uint32_t i=0; i<count; ++i) {
                const Face a(mesh,i);
                query(boxes[i],[&](uint32_t j) {
                    if (j<=i) return;
                    const Face b(mesh,j);
                    if (intersects(a,b,boxes[i],boxes[j]))
                        throw std::runtime_error("Self-intersection or touching shells at triangles "+
                            std::to_string(i+1)+" and "+std::to_string(j+1));
                });
            }
        }
        bool cavity(const Mesh& m, const std::vector<uint32_t>& components, uint32_t first) const {
            const Vec p=vec(m.positions[m.indices[first*3]]);
            Box ray{p,p};
            ray.hi[0]=INFINITY;
            bool parity=false;
            query(ray,[&](uint32_t j) {
                if (components[j]!=components[first] && Face(m,j).ray(p)) parity=!parity;
            });
            return parity;
        }
    };

    // Components on corners joined across paired edges are vertex fans.
    // Two distinct fans with the same position index imply a pinched vertex,
    // even when every individual edge has exactly two incident faces.
    struct Fans {
        std::vector<uint32_t> parent;
        explicit Fans(size_t count) : parent(count) { std::iota(parent.begin(),parent.end(),0u); }
        uint32_t root(uint32_t a) {
            while (a!=parent[a]) {
                parent[a]=parent[parent[a]];
                a=parent[a];
            }
            return a;
        }
        void join(uint32_t a, uint32_t b) { parent[root(a)]=root(b); }
    };

    inline void flipFace(Mesh& m, uint32_t i) {
        for (auto* stream : {&m.indices,&m.normalIndices,&m.texcoordIndices})
            if (!stream->empty()) std::swap((*stream)[3*i+1],(*stream)[3*i+2]);
        // Authored normals are independent directions, not a winding flag.
        // Leave each attached to its original position.
    }

    inline void topology(Mesh& m, const MeshOptions& options, MeshReport& r) {
        const auto count=uint32_t(m.indices.size()/3);
        struct Neighbor { uint32_t face=UINT32_MAX; bool reverse=false; };
        std::vector<Neighbor> adjacent(m.indices.size());
        std::vector<std::pair<uint32_t,uint32_t>> surplus;
        {
            // Sorted contiguous keys stay bounded on large meshes. Drop all
            // temporary edge and fan storage before constructing the BVH.
            struct Edge { uint64_t key; uint32_t corner; };
            std::vector<Edge> edges;
            edges.reserve(m.indices.size());
            std::vector<std::array<uint32_t,3>> faces;
            faces.reserve(count);
            auto next=[](uint32_t c){ return c%3==2 ? c-2 : c+1; };
            for (uint32_t i=0; i<count; ++i) {
                Face f(m,i);
                if (!orient2(f.p[0],f.p[1],f.p[2],f.axis)) ++r.degenerateTriangles;
                std::sort(f.ids.begin(),f.ids.end());
                faces.push_back(f.ids);
                for (uint32_t c=i*3; c<i*3+3; ++c) {
                    auto a=m.indices[c], b=m.indices[next(c)];
                    edges.push_back({(uint64_t(std::min(a,b))<<32) | std::max(a,b),c});
                }
            }
            std::sort(faces.begin(),faces.end());
            for (size_t i=1; i<faces.size(); ++i)
                if (faces[i]==faces[i-1]) ++r.duplicateTriangles;
            std::sort(edges.begin(),edges.end(),[](Edge a,Edge b) {
                return a.key<b.key || (a.key==b.key && a.corner<b.corner);
            });
            Fans fans(m.indices.size());
            std::vector<bool> bad(m.positions.size());
            for (size_t i=0,end; i<edges.size(); i=end) {
                end=i+1;
                while (end<edges.size() && edges[end].key==edges[i].key) ++end;
                if (end==i+1) {
                    ++r.boundaryEdges;
                    continue;
                }
                auto d=edges[i].corner, c=edges[i+1].corner;
                bool reverse=m.indices[d]==m.indices[c];
                r.inconsistentEdges+=reverse;
                adjacent[c]={d/3,reverse};
                adjacent[d]={c/3,reverse};
                fans.join(c, reverse ? d : next(d));
                fans.join(next(c), reverse ? next(d) : d);
                if (end>i+2) {
                    ++r.nonManifoldEdges;
                    bad[m.indices[c]]=bad[m.indices[next(c)]]=true;
                    for (size_t j=i+2; j<end; ++j) surplus.emplace_back(d/3,edges[j].corner/3);
                }
            }
            std::vector<uint32_t> firstFan(m.positions.size(),UINT32_MAX);
            for (uint32_t c=0; c<m.indices.size(); ++c) {
                auto vertex=m.indices[c];
                auto& first=firstFan[vertex];
                if (first==UINT32_MAX) first=fans.root(c);
                if (first!=fans.root(c)) bad[vertex]=true;
            }
            r.nonManifoldVertices=std::count(bad.begin(),bad.end(),true);
        }
        std::vector<uint32_t> component(count,UINT32_MAX), seeds, queue;
        std::vector<bool> flip(count);
        bool conflict=false;
        for (uint32_t i=0; i<count; ++i) {
            if (component[i]!=UINT32_MAX) continue;
            component[i]=uint32_t(seeds.size());
            seeds.push_back(i);
            queue.assign(1,i);
            for (size_t j=0; j<queue.size(); ++j) {
                auto f=queue[j];
                for (uint32_t k=3*f; k<3*f+3; ++k) {
                    auto n=adjacent[k];
                    if (n.face==UINT32_MAX) continue;
                    bool change=flip[f]!=n.reverse;
                    if (component[n.face]==UINT32_MAX) {
                        component[n.face]=component[i];
                        flip[n.face]=change;
                        queue.push_back(n.face);
                    } else if (flip[n.face]!=change) conflict=true;
                }
            }
        }
        r.components=seeds.size();
        if (r.nonManifoldEdges) {
            // The orientation graph only pairs the first two faces of an
            // invalid edge. Count all incident faces in diagnostics.
            Fans connected(seeds.size());
            for (auto [a,b]:surplus) connected.join(component[a],component[b]);
            r.components=0;
            for (uint32_t i=0; i<seeds.size(); ++i) r.components+=connected.root(i)==i;
        }
        require(!r.degenerateTriangles,"Zero-area triangle. Fix collapsed edges in the source mesh.");
        if (!options.solid) return;
        require(!r.duplicateTriangles,"Duplicate triangle. Remove repeated faces.");
        require(!r.nonManifoldEdges,"Non-manifold edge shared by more than two faces.");
        require(!r.nonManifoldVertices,"Non-manifold vertex. Split disconnected triangle fans.");
        require(!r.boundaryEdges,"Open mesh. Repair holes or explicitly weld identical positions.");
        require(!conflict,"Non-orientable surface.");
        require(options.orient || !r.inconsistentEdges,"Inconsistent winding. Enable orientation repair.");
        const FaceTree tree(m);
        std::vector<double> volume(seeds.size()), magnitude(seeds.size());
        for (uint32_t i=0; i<count; ++i) {
            uint32_t s=component[i];
            Vec origin=vec(m.positions[m.indices[3*seeds[s]]]);
            Face f(m,i);
            double d=dot(f.p[0]-origin,cross(f.p[1]-origin,f.p[2]-origin))/6;
            volume[s]+=flip[i] ? -d : d;
            magnitude[s]+=std::abs(d);
        }
        std::vector<bool> invert(seeds.size());
        for (size_t i=0; i<seeds.size(); ++i) {
            require(std::abs(volume[i])>1e-12*magnitude[i],"Zero or numerically ambiguous shell volume.");
            bool inner=tree.cavity(m,component,seeds[i]);
            r.cavities+=inner;
            invert[i]=(volume[i]<0)!=inner;
            require(!invert[i] || options.orient,
                    "Wrong shell orientation. Outer shells must face out, cavities in. Enable orientation repair.");
            r.volume+=inner ? -std::abs(volume[i]) : std::abs(volume[i]);
        }
        require(r.volume>0,"Mesh has no positive enclosed volume.");
        for (uint32_t i=0; i<count; ++i) {
            if (flip[i]!=invert[component[i]]) {
                flipFace(m,i);
                ++r.flippedTriangles;
            }
        }
    }
}
