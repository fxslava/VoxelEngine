// CPU-only regression and microbenchmark. The generated inputs bypass the
// importer to isolate field and CSG costs. See docs/w14-density.md.
#include "compute/svo/csgCompiler.h"
#include "compute/svo/primitiveDistance.h"
#include "compute/svo/splineUpload.h"
#include <chrono>
#include <cstdio>
#include <stdexcept>

using namespace compute::svo;
using P=DirectX::XMFLOAT3;
using Mesh=geometry::Mesh;

static void check(bool valid,const char* why) {
    if (!valid) throw std::runtime_error(why);
}

static void cube(Mesh& mesh,float r,float dx=0,bool cavity=false) {
    const auto start=uint32_t(mesh.positions.size());
    for (unsigned i=0;i<8;++i)
        mesh.positions.push_back({dx+(i&1 ? r : -r),i&2 ? r : -r,i&4 ? r : -r});
    for (auto index:{0,2,1,1,2,3,4,5,6,5,7,6,0,1,4,1,5,4,2,6,3,6,7,3,
                     0,4,2,2,4,6,1,3,5,3,7,5}) mesh.indices.push_back(start+index);
    if (cavity) std::reverse(mesh.indices.end()-36,mesh.indices.end());
    mesh.solid=true;
}

static void fields() {
    auto m=std::make_shared<Mesh>();
    check(!MeshField::acquire(m),"static mesh accepted");
    cube(*m,2);
    auto field=MeshField::acquire(m);
    check(field && field==MeshField::acquire(m),"failed to cache field");
    // All face diagonals, alignment with edges, vertices, and the axis
    // through the centre are included in this signed comparison.
    for (int i=-11;i<=11;++i) for (int j=-11;j<=11;++j) for (int k=-11;k<=11;++k) {
        const P p{i*.25f,j*.25f,k*.25f};
        const float u=std::abs(p.x)-2,v=std::abs(p.y)-2,w=std::abs(p.z)-2;
        const float exact=std::min(0.f,std::max({u,v,w}))+
            std::hypot(std::max(0.f,u),std::max(0.f,v),std::max(0.f,w));
        check(std::abs(field->distance(p)-exact)<1e-5f,"cube distance mismatch");
        check(std::abs(field->distance(p,.2f)-std::clamp(exact,-.2f,.2f))<1e-5f,"narrow band mismatch");
    }
    auto shells=std::make_shared<Mesh>(*m);
    cube(*shells,1,0,true);
    cube(*shells,.5f,-5);
    auto f=MeshField::acquire(shells);
    check(f->distance({0,0,0})==1.f,"lost cavity");
    check(f->distance({-1.5f,0,0})==-.5f,"incorrect inner wall");
    check(f->distance({-5,0,0})==-.5f,"incorrect disjoint component");
    check(f->distance({-4,0,0})==.5f,"filled gap");
}

static void rotatedSlabs() {
    // All three shortest-axis choices. Rotate the source triangles themselves,
    // including nearly edge-on projections. Compare with an analytic box.
    for (unsigned axis=0;axis<3;++axis) for (float angle:{0.f,1e-6f,.37f,.78539816f,1.570796327f}) {
        auto mesh=std::make_shared<Mesh>();
        cube(*mesh,1);
        auto map=[&](P v) {
            const float a=std::cos(angle),b=std::sin(angle);
            P p{a*v.x-b*v.y,b*v.x+a*v.y,v.z};
            return axis==0 ? p : axis==1 ? P{p.z,p.x,p.y} : P{p.y,p.z,p.x};
        };
        for (auto& vertex:mesh->positions) vertex=map({vertex.x,4*vertex.y,3*vertex.z});
        auto f=MeshField::acquire(mesh);
        check(f->representation()==MeshRepresentation::DirectMesh,"expected Direct Mesh");
        const auto lo=f->minimum(),hi=f->maximum();
        for (auto v:mesh->positions)
            check(v.x>=lo.x && v.y>=lo.y && v.z>=lo.z && v.x<=hi.x && v.y<=hi.y && v.z<=hi.z,
                  "permuted world bounds");
        for (int j=-17;j<=17;++j) for (int k=-13;k<=13;++k) for (int i=-5;i<=5;++i) {
            P p{i*.25f,j*.25f,k*.25f};
            float x=std::abs(p.x)-1,y=std::abs(p.y)-4,z=std::abs(p.z)-3;
            float exact=std::min(0.f,std::max({x,y,z}))+
                std::hypot(std::max(0.f,x),std::max(0.f,y),std::max(0.f,z));
            check(std::abs(f->distance(map(p))-exact)<1e-4f,"rotated slab field mismatch");
        }
    }
}

static void composition() {
    auto m=std::make_shared<Mesh>();
    cube(*m,2);
    entt::registry scene;
    auto node=[&](uint64_t id) {
        const auto e=scene.create();
        scene.emplace<core::VoxelNodeComponent>(e);
        scene.emplace<core::UUIDComponent>(e,id);
        return e;
    };
    auto a=node(1), b=node(2), layer=node(3);
    for (auto e:{a,b}) {
        scene.emplace<core::VoxelMeshComponent>(e,core::VoxelMeshComponent{m});
        auto& xf=scene.emplace<core::transform>(e);
        xf.position={-32,-3,0};
        xf.scale={-2,1,2};
        xf.rotation={.25f,1,-.2f};
    }
    scene.emplace<core::VoxelPrimitiveComponent>(a,core::VoxelPrimitiveKind::Mesh);
    auto& blend=scene.emplace<core::ProceduralLayerComponent>(layer);
    blend.content=2;
    blend.blendMode=core::VoxelBlendMode::Subtract;
    blend.layerOrder=10;
    CsgTree t;
    t.rebuild(scene,{.25f});
    check(t.find(1)->mesh && t.find(1)->mesh==t.find(2)->mesh,"BVH not shared");
    auto d=primitiveDistance(*t.find(1),*t.globalTransform(1),{-32,-3,0});
    check(std::abs(d+2)<1e-4f,"mirrored transform");
    auto build=compileCsgProgram(t,t.worldBounds(),0,true);
    const auto& p=build.program;
    check(build.leafCount()==2 && (p.ops[0]&255)==CSG_OP_PUSH_DENSITY &&
          (p.ops[p.header.opCount-1]&255)==CSG_OP_SUBTRACT,"unseeded subtraction");
    SplineUpload upload;
    std::vector<uint8_t> bytes;
    for (auto j:{0,1}) {
        const auto offset=uint32_t(bytes.size());
        bytes.resize(offset+p.header.programBytes);
        std::memcpy(bytes.data()+offset,&p,p.header.programBytes);
        upload.relocate(bytes,offset,t,p);
        for (auto k:{0,1}) {
            CsgLeaf leaf;
            std::memcpy(&leaf,bytes.data()+offset+offsetof(CsgProgram,leaves)+sizeof(leaf)*k,sizeof(leaf));
            check(leaf.shapeOp==CSG_OP_PUSH_MESH && offset+leaf._pad==p.header.programBytes,"bad relocation");
            check(meshQuery::meshField(bytes.data()+(offset+leaf._pad),leaf.octaves,1,0,0,0)==-1,"packed query");
        }
    }
    t.rebuild(scene,{.25f});
    check(t.dirtyRects().empty(),"unchanged scene invalidated");
    scene.get<core::transform>(b).position.x=-96;
    t.rebuild(scene,{.25f});
    check(boundsContains(t.dirtyWorldBox(),{-32,-3,0}) && boundsContains(t.dirtyWorldBox(),{-96,-3,0}),
          "missing old or new instance invalidation");
    auto changed=std::make_shared<Mesh>(*m);
    cube(*changed,1,0,true);
    scene.get<core::VoxelMeshComponent>(a).mesh=changed;
    t.rebuild(scene,{.25f});
    check(!t.dirtyRects().empty(),"same-bound asset replacement invisible");
    blend.blendMode=core::VoxelBlendMode::Intersect;
    t.rebuild(scene,{.25f});
    check(t.stackMaskSignature()!=0,"global mask missing");
    scene.get<core::VoxelNodeComponent>(b).enabled=false;
    t.rebuild(scene,{.25f});
    check(t.stackMaskSignature()==0,"disabled mask active");
}

static P midpoint(P a,P b) {
    const float x=a.x+b.x,y=a.y+b.y,z=a.z+b.z;
    const auto d=std::hypot(x,y,z);
    return {x/d,y/d,z/d};
}
static void refine(Mesh& m,P a,P b,P c,int depth) {
    if (!depth) {
        for (auto p:{a,b,c}) {
            m.indices.push_back(uint32_t(m.positions.size()));
            m.positions.push_back(p);
        }
        return;
    }
    auto ab=midpoint(a,b),bc=midpoint(b,c),ca=midpoint(c,a);
    refine(m,a,ab,ca,depth-1);
    refine(m,b,bc,ab,depth-1);
    refine(m,c,ca,bc,depth-1);
    refine(m,ab,bc,ca,depth-1);
}

static void benchmark(int depth,bool pair=false) {
    using Clock=std::chrono::steady_clock;
    auto mesh=std::make_shared<Mesh>();
    mesh->solid=true;
    for (float x:{-1.f,1.f}) for (float y:{-1.f,1.f}) for (float z:{-1.f,1.f})
        refine(*mesh,{x,0,0},{0,y,0},{0,0,z},depth);
    if (pair) {
        const auto count=uint32_t(mesh->positions.size());
        for (uint32_t i=0;i<count;++i) {
            auto p=mesh->positions[i];
            p.x+=3;
            mesh->indices.push_back(count+i);
            mesh->positions.push_back(p);
        }
    }
    auto start=Clock::now();
    auto field=MeshField::acquire(mesh);
    auto ready=Clock::now();
    double total=0;
    for (int i=-16;i<16;++i) for (int j=-16;j<16;++j) for (int k=-16;k<16;++k) {
        P p{i/14.f,j/14.f,k/14.f};
        float d=field->distance(p,2/14.f);
        float ideal=std::hypot(p.x,p.y,p.z)-1.f;
        check(std::abs(d-std::clamp(ideal,-2/14.f,2/14.f))<3.f/(1<<(2*depth))+.00001f,"sphere sign or distance");
        total+=d;
    }
    auto end=Clock::now();
    std::printf("%zu,%zu,%.4f,%.2f,%.4f\n",mesh->indices.size()/3,field->bytes().size(),
        std::chrono::duration<double,std::milli>(ready-start).count(),
        std::chrono::duration<double,std::nano>(end-ready).count()/32768,total);
}

// Ground truth for the unmodified test_w14_export slab. No remeshing or
// coalescing of coplanar faces. Hit projected shared edges and vertices
// exactly as well as almost parallel alignment with the query axis.
static void wide(const char* path) {
    using Clock=std::chrono::steady_clock;
    auto mesh=std::make_shared<Mesh>();
    geometry::MeshOptions options;
    options.solid=true;
    options.triangleLimit=94080;
    geometry::MeshReport report;
    auto begin=Clock::now();
    if (!geometry::importObj(path,options,*mesh,report)) throw std::runtime_error(report.error);
    check(report.triangles==94080 && std::abs(report.volume-13824)<1e-5,"wrong wide slab");
    auto imported=Clock::now();
    auto field=MeshField::acquire(mesh);
    auto built=Clock::now();
    check(bool(field),"wide rejected");
    std::printf("wide triangles=%llu vertices=%llu volume=%.3f validated_ms=%.4f build_ms=%.4f packed_bytes=%zu nodes=%u\n",
        (unsigned long long)report.triangles,(unsigned long long)report.vertices,report.volume,
        std::chrono::duration<double,std::milli>(imported-begin).count(),
        std::chrono::duration<double,std::milli>(built-imported).count(),field->bytes().size(),field->nodeCount());
    std::puts("angle_rad,band,samples,ns_per_sample,max_error,sign_errors,checksum");
    for (float angle:{0.f,0.00001f,0.37f,1.570796327f}) {
        const float cosine=std::cos(angle), sine=std::sin(angle);
        for (float band:{.25f,2.f,1e9f}) {
            const int stride=band>100 ? 8 : 1;
            double sum=0;
            float error=0;
            unsigned count=0, signs=0;
            const auto start=Clock::now();
            for (float y:{-1.25f,-1.f,-.75f,-.5f,-.25f,0.f,.25f,.5f,.75f})
                for (int z=-48;z<=48;z+=stride) for (int x=-48;x<=48;x+=stride) {
                    const P p{x*cosine-z*sine,y,z*cosine+x*sine};
                    const float u=std::abs(p.x)-48,v=std::abs(p.y+.25f)-.75f,w=std::abs(p.z)-48;
                    const float exact=std::min(0.f,std::max({u,v,w}))+
                        std::hypot(std::max(0.f,u),std::max(0.f,v),std::max(0.f,w));
                    const float d=field->distance(p,band);
                    check(std::isfinite(d),"nonfinite slab distance");
                    error=std::max(error,std::abs(d-std::clamp(exact,-band,band)));
                    signs+=std::abs(exact)>1e-5f && (d<0)!=(exact<0);
                    ++count;
                    sum+=d;
                }
            const auto end=Clock::now();
            std::printf("%.8f,%.2g,%u,%.2f,%.8g,%u,%.4f\n",angle,band,count,
                std::chrono::duration<double,std::nano>(end-start).count()/count,error,signs,sum);
            check(!signs && error<1e-4f,"wide slab query mismatch");
        }
    }
}

int main(int argc,char** argv) try {
    fields();
    rotatedSlabs();
    composition();
    std::puts("triangles,bvh_bytes,preprocess_ms,ns_per_sample,checksum");
    for (int depth:{2,3,4,5,6}) benchmark(depth);
    benchmark(6,true);
    if (argc>1) wide(argv[1]);
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
