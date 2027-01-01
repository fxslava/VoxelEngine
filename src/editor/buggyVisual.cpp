#include "editor/buggyVisual.h"
#include "assets/assetManager.h"
#include "scene/sceneComponents.h"
#include "scene/components.h"
#include "scene/transform.h"
#include "geometry/mesh.h"
#include <cgltf.h>
#include <filesystem>
#include <map>
#include <cmath>

namespace editor {
using namespace DirectX;
using V = XMFLOAT3;
namespace {
struct Shell : geometry::Mesh {
    void triangle(V a,V b,V c) {
        auto i=uint32_t(positions.size());
        positions.insert(positions.end(),{a,b,c});
        indices.insert(indices.end(),{i,i+1,i+2});
    }
    void quad(V a,V b,V c,V d) { triangle(a,b,c); triangle(c,d,a); }
    void box(V p,V size,float pitch=0,float roll=0) {
        V v[8];
        auto m=XMMatrixRotationRollPitchYaw(pitch,0,roll)*XMMatrixTranslation(p.x,p.y,p.z);
        for(int i=0;i<8;i++)
            XMStoreFloat3(v+i,XMVector3TransformCoord(XMVectorSet(size.x*(i&1?.5f:-.5f),
                size.y*(i&2?.5f:-.5f), size.z*(i&4?.5f:-.5f),1),m));
        quad(v[0],v[2],v[3],v[1]); quad(v[4],v[5],v[7],v[6]);
        quad(v[0],v[4],v[6],v[2]); quad(v[1],v[3],v[7],v[5]);
        quad(v[2],v[6],v[7],v[3]); quad(v[0],v[1],v[5],v[4]);
    }
    void tube(V a,V b,float r,int sides=10) {
        auto d=XMVector3Normalize(XMVectorSubtract(XMLoadFloat3(&b),XMLoadFloat3(&a)));
        auto u=XMVector3Normalize(XMVector3Cross(d,std::abs(XMVectorGetY(d))>.9f?g_XMIdentityR0:g_XMIdentityR1));
        auto v=XMVector3Cross(d,u);
        auto rim=[&](V p,int n) {
            float t=XM_2PI*n/sides;
            XMStoreFloat3(&p,XMVectorAdd(XMLoadFloat3(&p),XMVectorAdd(XMVectorScale(u,r*cosf(t)),XMVectorScale(v,r*sinf(t)))));
            return p;
        };
        for(int i=0;i<sides;i++) {
            auto p=rim(a,i),q=rim(a,i+1),s=rim(b,i),t=rim(b,i+1);
            triangle(a,q,p); triangle(b,s,t); quad(p,q,t,s);
        }
    }
};
// Isolated GLBs keep the five independently moving pivots. Import primitive
// colours and convert glTF's forward axis and triangle orientation together.
bool loadPart(const std::string& path,std::vector<std::pair<Shell,V>>& output) {
    cgltf_options opt{};
    cgltf_data* raw=nullptr;
    if(cgltf_parse_file(&opt,path.c_str(),&raw)!=cgltf_result_success) return false;
    std::unique_ptr<cgltf_data,decltype(&cgltf_free)> file(raw,cgltf_free);
    if(cgltf_load_buffers(&opt,raw,path.c_str())!=cgltf_result_success ||
        cgltf_validate(raw)!=cgltf_result_success || raw->meshes_count!=1) return false;
    auto& mesh=raw->meshes[0];
    for(size_t j=0;j<mesh.primitives_count;++j) {
        auto& p=mesh.primitives[j];
        cgltf_accessor* pos=nullptr;
        for(size_t a=0;a<p.attributes_count;++a)
            if(p.attributes[a].type==cgltf_attribute_type_position) pos=p.attributes[a].data;
        if(!pos || p.type!=cgltf_primitive_type_triangles) return false;
        size_t count=p.indices?p.indices->count:pos->count;
        if(!count || count%3 || count>1500000) return false;
        V tint{.4f,.4f,.4f};
        if(p.material && p.material->has_pbr_metallic_roughness) {
            auto f=p.material->pbr_metallic_roughness.base_color_factor;
            tint={f[0],f[1],f[2]};
        }
        Shell result;
        for(size_t i=0;i<count;i+=3) {
            V xyz[3];
            for(int k=0;k<3;++k) {
                size_t id=p.indices?cgltf_accessor_read_index(p.indices,i+k):i+k;
                if(id>=pos->count || !cgltf_accessor_read_float(pos,id,&xyz[k].x,3)) return false;
                xyz[k].z=-xyz[k].z;
            }
            result.triangle(xyz[0],xyz[2],xyz[1]);
        }
        output.emplace_back(std::move(result),tint);
    }
    return mesh.primitives_count>0;
}
XMMATRIX pose(const physics::BodyState& body) {
    auto p=body.position;
    return XMMatrixRotationQuaternion(XMLoadFloat4(&body.rotation))*XMMatrixTranslation(float(p.x),float(p.y),float(p.z));
}
}

void BuggyVisual::build(core::AssetManager& assets,const std::vector<physics::BodyDesc>& course) {
    clear();
    auto add=[&](int joint,Shell& shell,V color,std::string id) {
        shell.id="buggy/v1/"+id;
        shell.minimum={-2,-1,-2}; shell.maximum={2,1,2};
        parts.push_back({joint,assets.registerGeometry(shell),color,XMMatrixIdentity()});
    };
    const char* names[]={"Chassis","Wheel_FL","Wheel_FR","Wheel_RL","Wheel_RR"};
    for(int joint=0;joint<5;joint++) {
        std::string path=std::string("assets/vehicle/")+names[joint]+".glb";
        std::vector<std::pair<Shell,V>> custom;
        if(std::filesystem::exists(path) && loadPart(path,custom)) {
            int sub=0;
            for(auto& [mesh,color]:custom) add(joint,mesh,color,path+std::to_string(sub++));
            continue;
        }
        Shell dark,paint,metal,red,white;
        if(joint) {
            dark.tube({-.144f,0,0},{.144f,0,0},.393f,36);
            for(int i=0;i<26;i++) {
                float t=XM_2PI*i/26;
                dark.box({0,.403f*cosf(t),.403f*sinf(t)},{.30f,.04f,.068f},t);
            }
            metal.tube({-.149f,0,0},{.149f,0,0},.247f,24);
            paint.tube({-.151f,0,0},{.151f,0,0},.101f,12);
            for(float x:{-.15f,.15f}) for(int i=0;i<6;i++) {
                float t=XM_2PI*i/6;
                dark.box({x,.159f*cosf(t),.159f*sinf(t)},{.006f,.09f,.074f},t);
            }
        } else {
            dark.box({0,-.24f,0},{1.31f,.32f,3.54f});
            paint.box({0,-.024f,0},{1.39f,.21f,1.88f});
            paint.box({0,.04f,1.22f},{1.17f,.25f,1.09f},.12f);
            paint.box({0,.06f,-1.23f},{1.18f,.39f,1.02f});
            paint.box({0,.855f,-.175f},{1.29f,.07f,1.16f});
            dark.box({0,.894f,-.175f},{.32f,.011f,1.12f});
            dark.box({0,.27f,-1.32f},{.81f,.066f,.60f});
            for(int i=-3;i<=3;i++) metal.box({i*.10f,.306f,-1.32f},{.043f,.015f,.51f});
            for(float s:{-1.f,1.f}) {
                float x=.61f*s;
                for(float end:{-1.f,1.f}) {
                    dark.tube({x,.01f,end*.86f},{x,.83f,end*.54f-.175f},.041f);
                    metal.tube({x*.9f,-.22f,end*1.325f},{s*.88f,-.315f,end*1.325f},.055f);
                    dark.tube({x,-.15f,end*1.86f},{-x,-.15f,end*1.86f},.04f);
                }
                dark.tube({x,.8f,-.705f},{x*.8f,.2f,-1.6f},.05f);
                dark.tube({x,.09f,.73f},{x,.32f,-.63f},.04f);
                dark.tube({x,.23f,-.54f},{-x,.78f,-.63f},.032f);
                dark.box({s*.33f,.335f,-.34f},{.47f,.54f,.15f},-.16f);
                dark.box({s*.33f,.6f,-.405f},{.28f,.22f,.13f});
                paint.box({x,.115f,0},{.14f,.22f,1.51f});
                red.box({x*.76f,.113f,-1.751f},{.245f,.09f,.034f});
                white.box({x*.70f,.048f,1.764f},{.25f,.095f,.04f});
                metal.box({x,-.145f,-1.66f},{.07f,.07f,.44f});
            }
            add(0,red,{1,.015f,.01f},"tail");
            add(0,white,{1,.91f,.69f},"lamp");
        }
        std::string prefix=joint?"wheel/":"body/";
        add(joint,dark,{.032f,.037f,.045f},prefix+"black");
        add(joint,paint,{1,.235f,.012f},prefix+"amber");
        add(joint,metal,{.37f,.41f,.47f},prefix+"steel");
    }
    for(auto& desc:course) {
        Shell unit;
        unit.box({},{1,1,1});
        add(-1,unit,{.22f,.25f,.28f},"unit");
        auto h=desc.halfExtents;
        parts.back().previous=XMMatrixScaling(2*h.x,2*h.y,2*h.z)*pose({desc.position,desc.rotation});
    }
}

void BuggyVisual::submit(entt::registry& world,const physics::BuggyState& car) {
    for(auto& part:parts) {
        auto& h=part.mesh;
        if(!h || h->state.load()!=core::AssetState::Ready) continue;
        auto entity=world.create();
        submitted.push_back(entity);
        auto& mesh=world.emplace<core::MeshComponent>(entity);
        mesh.vbView=h->vbView; mesh.ibView=h->ibView; mesh.indexCount=h->indexCount;
        mesh.vbSrvIndex=h->vbIndex; mesh.ibSrvIndex=h->ibIndex;
        mesh.aabbMin=h->aabbMin; mesh.aabbMax=h->aabbMax;
        auto& material=world.emplace<core::MaterialAssetComponent>(entity).inlineMaterial;
        auto c=part.color;
        material.baseColor={c.x,c.y,c.z,1};
        material.roughness=.52f;
        if(c.x==1 && c.y<.02f) material.emissive={.85f,.005f,0};
        auto& tf=world.emplace<core::transform>(entity);
        tf.currentMatrix=part.joint<0?part.previous:pose(part.joint==0?car.chassis:car.wheels[part.joint-1].pose);
        tf.previousMatrix=part.first?tf.currentMatrix:part.previous;
        part.previous=tf.currentMatrix;
        part.first=false;
    }
}
void BuggyVisual::retire(entt::registry& world) {
    for(auto entity:submitted) world.destroy(entity);
    submitted.clear();
}
}

