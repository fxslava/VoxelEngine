#include "editor/vegetationAsset.h"
#include "scene/uuid.h"
#include "core/logger.h"
#include <nlohmann/json.hpp>
#include <stb_image.h>
#include <stb_image_write.h>
#include <fstream>
#include <algorithm>
#include <cmath>

namespace {
using namespace editor::flora;
using namespace DirectX;
using json=nlohmann::json;
std::map<std::string,Document> documents;
std::map<std::string,std::shared_ptr<const Asset>> runtime;
uint64_t serial=1;
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
fs::path directory() {
    if(auto p=std::getenv("ISOLITH_DISTRIBUTIONS")) return fs::u8path(p);
    return "assets/distributions";
}
uint32_t pack(Point color,uint32_t alpha=255) {
    auto channel=[](float x){ return uint32_t(std::clamp(x,0.f,1.f)*255+.5f); };
    return channel(color.x)|(channel(color.y)<<8)|(channel(color.z)<<16)|(alpha<<24);
}
void texture(Model& m,const fs::path& path) {
    int w,h,n;
    auto file=path.string();
    check(stbi_info(file.c_str(),&w,&h,&n) && w>0 && h>0 && w<=2048 && h<=2048,"Invalid texture or over 2048 px.");
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
        stbi_load(file.c_str(),&w,&h,&n,4),stbi_image_free);
    check(bool(pixels),"Failed reading vegetation texture.");
    m.width=w; m.height=h; m.albedo.resize(size_t(w)*h);
    auto linear=[](uint8_t v){return std::pow(v/255.f,2.2f);};
    for(size_t i=0;i<m.albedo.size();i++) {
        const auto* p=pixels.get()+4*i;
        m.albedo[i]=pack({linear(p[0]),linear(p[1]),linear(p[2])},p[3]);
    }
}
template<class T> void stream(json& j,const char* key,std::vector<T>& data,bool read) {
    if(read) {
        const auto& b=j.at(key).get_binary();
        check(b.size()%sizeof(T)==0,"Invalid asset stream.");
        data.resize(b.size()/sizeof(T));
        if(!b.empty()) std::memcpy(data.data(),b.data(),b.size());
    } else {
        std::vector<uint8_t> b(data.size()*sizeof(T));
        if(!b.empty()) std::memcpy(b.data(),data.data(),b.size());
        j[key]=json::binary(std::move(b));
    }
}
// Fingerprint the embedded source streams, not external filenames. Replacing
// the original file has no effect until the user reassigns that mesh/texture.
uint64_t fingerprint(const Document& d) {
    uint64_t hash=14695981039346656037ull;
    auto bytes=[&](const void* src,size_t n) {
        auto data=static_cast<const unsigned char*>(src);
        for(size_t i=0;i<n;i++) hash=(hash^data[i])*1099511628211ull;
    };
    auto value=[&](auto v){ bytes(&v,sizeof(v)); };
    const auto& m=d.asset.lod[0];
    value(m.width); value(m.height);
    bytes(m.vertices.data(),m.vertices.size()*sizeof(Vertex));
    bytes(m.albedo.data(),m.albedo.size()*sizeof(uint32_t));
    for(auto p:{d.pivot,d.rotation,d.offset}) { value(p.x); value(p.y); value(p.z); }
    value(d.scale); value(d.tint);
    const auto& r=d.recipe;
    value(footprint::revision); value(r.cluster); value(r.count); value(r.pattern);
    value(r.resolution); value(r.seed); value(r.width); value(r.depth); value(r.density);
    value(r.rotation); value(r.scale); value(r.jitter); value(r.padding);
    return hash;
}
void ensureFootprint(Document& d) {
    bakeFootprint(d);
}
json metrics(const Footprint& f) {
    return {{"meanAlbedo",f.stats.meanAlbedo},{"variance",f.stats.variance},
            {"coverage",f.stats.coverage},{"clusterSize",f.stats.clusterSize},{"frequency",f.frequency}};
}
void archiveFootprint(json& j,Document& d,bool read,bool extended) {
    auto field=[&](const char* name,auto& value) {
        if(read) j.at(name).get_to(value);
        else j[name]=value;
    };
    uint32_t revision=footprint::revision;
    field("revision",revision); field("source",d.bakedSource);
    auto& r=d.recipe;
    field("cluster",r.cluster); field("count",r.count); field("pattern",r.pattern);
    field("resolution",r.resolution); field("seed",r.seed);
    field("width",r.width); field("depth",r.depth); field("density",r.density);
    field("rotation",r.rotation); field("scale",r.scale); field("jitter",r.jitter);
    field("padding",r.padding);
    r.validate();
    if(read && (revision!=footprint::revision || fingerprint(d)!=d.bakedSource)) {
        d.bakedSource=0;
        LOG_WARN("[Distribution] {} top-down capture is stale. Save or rebake to regenerate.",d.asset.uri);
        return;
    }
    auto& f=d.asset.footprint;
    field("extentX",f.width); field("extentZ",f.depth);
    field("centerX",f.centerX); field("centerZ",f.centerZ);
    check(f.width>0 && f.depth>0 && std::isfinite(f.width) && std::isfinite(f.depth) &&
          std::isfinite(f.centerX) && std::isfinite(f.centerZ),"Invalid footprint bounds.");
    if(extended) {
        uint32_t algorithm=vista::revision;
        field("vistaRevision",algorithm);
        check(algorithm==vista::revision,"Unsupported Vista bake revision.");
        auto& options=d.vistaRecipe;
        field("aoReach",options.reach);
        field("roughness",options.roughness);
        field("paletteSize",options.colors);
        options.validate();
        field("palette",f.palette);
        field("response",f.response);
        check(f.palette.size()<=size_t(options.colors),"Oversized Vista palette.");
        double sum=0;
        for(auto& color:f.palette) {
            for(float x:color) check(x>=0 && x<=1,"Invalid Vista color or probability.");
            check(color[3]>0,"Empty Vista color.");
            sum+=color[3];
        }
        check(f.palette.empty() || std::abs(sum-1.)<1.e-5,"Invalid Vista weights.");
        for(float x:f.response) check(x>=0 && x<=8,"Invalid Vista profile.");
        if(read) { d.hasVista=true; d.bakedVista=options; }
    }
    size_t count=0;
    for(int size=r.resolution;size;size/=2) ++count;
    if(read) {
        check(j.at("mips").is_array() && j.at("mips").size()==count,"Invalid footprint mip count.");
        f.mips.resize(count);
    }
    check(f.mips.size()==count,"Missing footprint levels.");
    uint32_t size=r.resolution;
    for(size_t i=0;i<count;i++,size/=2) {
        auto& mip=f.mips[i];
        auto& node=j["mips"][i];
        if(read) mip.width=mip.height=size;
        stream(node,"color",mip.albedo,read);
        stream(node,"normals",mip.normalTint,read);
        stream(node,"depth",mip.depth,read);
        if(extended) {
            stream(node,"vista",mip.vista,read);
            check(mip.vista.size()==size*size,"Invalid Vista stream.");
        }
        check(mip.width==size && mip.height==size && mip.albedo.size()==size*size &&
              mip.normalTint.size()==size*size && mip.depth.size()==size*size,"Invalid footprint streams.");
        for(float z:mip.depth) check(z>=0 && z<=1,"Invalid footprint depth.");
    }
    if(extended) check(f.palette.empty()==(footprint::coverage(f.mips.front())==0),
                       "Vista palette does not match coverage.");
    if(read && j.contains("stats")) {
        const auto& stats=j.at("stats");
        stats.at("meanAlbedo").get_to(f.stats.meanAlbedo);
        stats.at("variance").get_to(f.stats.variance);
        stats.at("coverage").get_to(f.stats.coverage);
        stats.at("clusterSize").get_to(f.stats.clusterSize);
        f.frequency=stats.value("frequency",0.f);
    } else if(read) footprint::measure(f,r.padding);
    else j["stats"]=metrics(f);
    for(float x:f.stats.meanAlbedo) check(x>=0 && x<=1,"Invalid mean albedo.");
    for(float x:f.stats.variance) check(x>=0 && x<=.25f,"Invalid color variance.");
    check(f.stats.coverage>=0 && f.stats.coverage<=1 && f.stats.clusterSize>0 &&
          std::isfinite(f.stats.clusterSize) && f.frequency>=0 && std::isfinite(f.frequency),
          "Invalid footprint statistics.");
}
void archive(json& j,Document& d,bool read) {
    auto field=[&](const char* name,auto& value) {
        if(read) j.at(name).get_to(value);
        else j[name]=value;
    };
    auto point=[&](const char* name,Point& p) {
        std::array<float,3> xyz={p.x,p.y,p.z};
        field(name,xyz);
        p={xyz[0],xyz[1],xyz[2]};
        for(float x:xyz) check(std::abs(x)<=100000,"Invalid transform.");
    };
    auto& a=d.asset;
    int version=3;
    field("version",version);
    check(version>=1 && version<=3,"Unknown distribution version.");
    field("uri",a.uri); field("name",a.name); field("sources",d.sources);
    field("scale",d.scale); field("tint",d.tint); field("resolution",d.resolution);
    point("pivot",d.pivot); point("rotation",d.rotation); point("offset",d.offset);
    field("minScale",a.scaleMin); field("maxScale",a.scaleMax);
    field("minYaw",a.yawMin); field("maxYaw",a.yawMax);
    field("align",a.align); field("inheritance",a.inheritance);
    field("mode",a.mode); field("views",a.views); field("seed",a.seed); field("cutoff",a.cutoff);
    check(a.uri.size()>7 && a.uri.size()<=80 && a.uri.rfind("dist://",0)==0 &&
        a.uri.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",7)==std::string::npos &&
        !a.name.empty() && a.name.size()<=256,"Invalid distribution identity.");
    check(a.mode<=3 && a.views>=1 && a.views<=16 && d.resolution>=32 && d.resolution<=512 &&
        a.scaleMin>0 && a.scaleMin<=a.scaleMax && a.scaleMax<=100 &&
        a.yawMin>=-360 && a.yawMin<=a.yawMax && a.yawMax<=360 &&
        d.scale>0 && d.scale<=1000 && d.tint>=0 && d.tint<=1 && a.align>=0 && a.align<=1 &&
        a.inheritance>=0 && a.inheritance<=1 && a.cutoff>0 && a.cutoff<=1,"Invalid placement or bake settings.");
    for(int i=0;i<4;i++) {
        auto& m=i==3?a.billboard:a.lod[i];
        auto& node=j["models"][i];
        if(read) {
            node.at("w").get_to(m.width);
            node.at("h").get_to(m.height);
        } else node={{"w",m.width},{"h",m.height}};
        stream(node,"vertices",m.vertices,read);
        stream(node,"color",m.albedo,read);
        stream(node,"normals",m.normalTint,read);
        stream(node,"depth",m.depth,read);
        check(m.width && m.height && m.width<=8192 && m.height<=2048 &&
            size_t(m.width)*m.height==m.albedo.size() &&
            m.vertices.size()%3==0 && m.vertices.size()<=300000 &&
            (i || !m.vertices.empty()),"Invalid mesh data.");
        if(i==3) for(float z:m.depth) check(z>=0 && z<=1,"Invalid billboard depth.");
        if(i==3 && a.mode) check(m.normalTint.size()==m.albedo.size() && m.depth.size()==m.albedo.size() &&
            m.vertices.size()==(a.mode==2?12:6) && m.width==m.height*a.views,"Invalid billboard payload.");
        for(auto& v:m.vertices) {
            check(v.tint>=0 && v.tint<=1,"Invalid tint.");
            for(float x:{v.x,v.y,v.z,v.u,v.v,v.nx,v.ny,v.nz}) check(std::abs(x)<=1e6f,"Invalid vertex.");
        }
    }
    if(version>=2) archiveFootprint(j["footprint"],d,read,version>=3);
}
void install(Document d) {
    auto uri=d.asset.uri;
    auto snapshot=std::make_shared<const Asset>(transform(d));
    documents[uri]=std::move(d);
    runtime[uri]=std::move(snapshot);
    ++serial;
}
}

namespace isolith::vegetation {
uint64_t revision() {return serial;}
std::shared_ptr<const Asset> resolve(const std::string& uri) {
    auto it=runtime.find(uri);
    return it==runtime.end()?nullptr:it->second;
}
}

namespace editor::flora {
const std::map<std::string,Document>& library() {return documents;}

Model convert(const geometry::Mesh& mesh,fs::path source) {
    check(!mesh.indices.empty() && mesh.indices.size()<=300000,"Distribution LOD limit is 100,000 triangles.");
    Model m;
    std::vector<float> tint;
    auto colors=mesh.colors;
    if(!source.empty()) {
        auto attributes=source;
        attributes.replace_extension(".json");
        if(fs::is_regular_file(attributes)) {
            auto data=json::parse(std::ifstream(attributes));
            if(data.contains("tint")) data.at("tint").get_to(tint);
            if(data.contains("color")) {
                colors.clear();
                for(auto& c:data.at("color")) colors.push_back({c.at(0),c.at(1),c.at(2)});
            }
        }
        source.replace_extension(".png");
        if(fs::is_regular_file(source)) texture(m,source);
    }
    check((colors.empty()||colors.size()==mesh.positions.size()) &&
        (tint.empty()||tint.size()==mesh.positions.size()),"Attribute count differs from position count.");
    m.vertices.reserve(mesh.indices.size());
    for(size_t face=0;face<mesh.indices.size();face+=3) {
        auto pos=[&](int i){return XMLoadFloat3(&mesh.positions[mesh.indices[face+i]]);};
        auto n=XMVector3Normalize(XMVector3Cross(pos(1)-pos(0),pos(2)-pos(0)));
        for(size_t i=face;i<face+3;i++) {
            auto idx=mesh.indices[i];
            auto p=mesh.positions[idx];
            Point normal,uv{};
            XMStoreFloat3(&normal,n);
            if(!mesh.normalIndices.empty() && mesh.normalIndices[i]!=UINT32_MAX)
                normal=mesh.normals[mesh.normalIndices[i]];
            if(!mesh.texcoordIndices.empty() && mesh.texcoordIndices[i]!=UINT32_MAX)
                uv=mesh.texcoords[mesh.texcoordIndices[i]];
            float height=(p.y-mesh.minimum.y)/std::max(.00001f,mesh.maximum.y-mesh.minimum.y);
            float weight=tint.empty()?1.f-std::clamp(height,0.f,1.f):tint[idx];
            m.vertices.push_back({p.x,p.y,p.z,weight,normal.x,normal.y,normal.z,0,
                uv.x,1-uv.y,colors.empty()?0xffffffffu:pack(colors[idx]),0});
        }
    }
    return m;
}
Document fromStatic(const geometry::Mesh& mesh) {
    Document d;
    d.asset.name=fs::u8path(mesh.source).stem().u8string();
    if(d.asset.name.empty()) d.asset.name="Vegetation";
    d.asset.uri="dist://"+core::uuidToString(core::makeUUID());
    d.asset.lod[0]=convert(mesh);
    d.sources[0]=mesh.source;
    d.pivot={(mesh.minimum.x+mesh.maximum.x)*.5f,mesh.minimum.y,(mesh.minimum.z+mesh.maximum.z)*.5f};
    return d;
}
void assign(Document& d,int level,const fs::path& path) {
    geometry::Mesh mesh;
    geometry::MeshReport report;
    bool ok=path.extension()==".isomesh"?geometry::loadMesh(path,mesh,report):geometry::importObj(path,{},mesh,report);
    if(!ok) throw std::runtime_error(path.filename().string()+": "+report.error);
    d.asset.lod.at(level)=convert(mesh,path);
    d.sources.at(level)=path.filename().u8string();
    if(!level) { d.asset.footprint={}; d.asset.billboard={}; d.asset.mode=0; }
}
Asset transform(const Document& d) {
    auto a=d.asset;
    a.radius=.001f;
    auto r=XMMatrixRotationRollPitchYaw(XMConvertToRadians(d.rotation.x),
        XMConvertToRadians(d.rotation.y),XMConvertToRadians(d.rotation.z));
    for(auto& m:a.lod) for(auto& v:m.vertices) {
        auto p=XMVectorSet(v.x,v.y,v.z,0)-XMLoadFloat3(&d.pivot);
        p=XMVector3TransformNormal(p*d.scale,r)+XMLoadFloat3(&d.offset);
        Point q,n;
        XMStoreFloat3(&q,p);
        XMStoreFloat3(&n,XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(v.nx,v.ny,v.nz,0),r)));
        v.x=q.x; v.y=q.y; v.z=q.z;
        v.nx=n.x; v.ny=n.y; v.nz=n.z;
        v.tint*=d.tint;
        a.radius=std::max(a.radius,XMVectorGetX(XMVector3Length(p)));
    }
    for(auto& v:a.billboard.vertices) a.radius=std::max(a.radius,std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z));
    return a;
}
Document load(const fs::path& path) {
    check(fs::file_size(path)<=96*1024*1024,"Oversized distribution.");
    auto j=json::from_cbor(std::ifstream(path,std::ios::binary));
    Document d;
    archive(j,d,true);
    return d;
}
void assignTexture(Model& m,const fs::path& path) { texture(m,path); }
Footprint captureFootprint(const Document&);
void prepareFootprint(Document& d) {
    d.recipe.validate();
    d.vistaRecipe.validate();
    const auto key=fingerprint(d);
    // Version 2 projections lack pre-normalization variance. Recapture once
    // on explicit conversion. Normal loading never acquires the device.
    if(!d.asset.footprint.mips.empty() && d.bakedSource==key &&
       !d.asset.footprint.mips.front().vista.empty()) return;
    d.asset.footprint=captureFootprint(d);
    footprint::measure(d.asset.footprint,d.recipe.padding);
    d.bakedSource=key;
    d.hasVista=false;
}
void finishFootprint(Document& d,const std::atomic<bool>* cancel) {
    auto& f=d.asset.footprint;
    const auto& now=d.vistaRecipe;
    const auto& prev=d.bakedVista;
    bool visibilityChanged=!d.hasVista || prev.reach!=now.reach;
    if(visibilityChanged) {
        auto bounds=footprint::fit(transform(d).lod[0],footprint::patch(d.recipe));
        vista::visibility(f,bounds,now.reach,cancel);
    }
    if(visibilityChanged || prev.roughness!=now.roughness)
        vista::compensate(f,now.roughness);
    if(!d.hasVista || prev.colors!=now.colors)
        f.palette=vista::palette(f.mips.front(),now.colors,cancel);
    d.bakedVista=now;
    d.hasVista=true;
}
void bakeFootprint(Document& d) {
    prepareFootprint(d);
    finishFootprint(d);
}
void writeAsset(Document d,const fs::path& path) {
    ensureFootprint(d);
    json j;
    archive(j,d,false);
    auto encoded=json::to_cbor(j);
    check(encoded.size()<=96*1024*1024,"Oversized distribution.");
    auto tmp=path;
    tmp+="."+core::uuidToString(core::makeUUID())+".tmp";
    std::ofstream out(tmp,std::ios::binary);
    out.write(reinterpret_cast<const char*>(encoded.data()),encoded.size());
    out.close();
    check(bool(out),"Distribution write failed.");
    fs::rename(tmp,path);
}
void publish(Document d) {
    ensureFootprint(d);
    fs::create_directories(directory());
    writeAsset(d,directory()/(d.asset.uri.substr(7)+".isodist"));
    install(std::move(d));
}
}

namespace editor::flora {
namespace {
void atlasPng(const Model& m,const fs::path& out) {
    auto pixels=m.albedo;
    for(auto& c:pixels) {
        auto srgb=[](uint32_t x){return std::pow((x&255)/255.f,1/2.2f);};
        c=pack({srgb(c),srgb(c>>8),srgb(c>>16)},c>>24);
    }
    check(stbi_write_png(out.string().c_str(),m.width,m.height,4,pixels.data(),4*m.width)!=0,"Preview write failed.");
}
}
void initialize() {
    sampleUris.clear();
    check(!(std::getenv("ISOLITH_IMPORT_MEADOW") && std::getenv("ISOLITH_BAKE_FOOTPRINTS")),
          "Select a single import path.");
    if(fs::is_directory(directory())) {
        for(auto& file:fs::directory_iterator(directory())) {
            if(file.path().extension()!=".isodist") continue;
            try { install(load(file.path())); }
            catch(const std::exception& e) {LOG_WARN("[Distribution] {} {}",file.path().string(),e.what());}
        }
    }
    // Explicit qualification import. Publish once to a fresh library. Later
    // interactive runs load those exact documents, including their baked data.
    std::vector<std::string> names={"Wildflower","ShortGrass","TallGrass","Broadleaf","FloweringGrass",
                                    "Fern","Shrub","DryGrass","Rock"};
    if(auto source=std::getenv("ISOLITH_IMPORT_MEADOW")) {
        uint32_t i=0;
        for(auto& name:names) {
            Document d;
            auto& a=d.asset;
            a.uri="dist://"+name;
            a.name=name;
            a.seed=4049+1021*i++;
            a.align=name=="Rock"?.9f:.35f;
            a.inheritance=.35f;
            for(int lod=0;lod<3;lod++) assign(d,lod,fs::u8path(source)/name/("lod"+std::to_string(lod)+".obj"));
            a.mode=name=="ShortGrass"?1:name=="DryGrass"?2:3;
            a.views=a.mode==3?8:1;
            a.billboard=rasterize(transform(d).lod[0],d.resolution,a.views,0,a.cutoff,a.mode==2);
            check(std::any_of(a.billboard.albedo.begin(),a.billboard.albedo.end(),[](auto p){return p>>24;}),"Empty bake.");
            publish(d);
            atlasPng(a.billboard,directory()/(name+"-atlas.png"));
            LOG_INFO("[Distribution] Baked {} views={} vertices={}/{}/{}",name,a.views,
                a.lod[0].vertices.size(),a.lod[1].vertices.size(),a.lod[2].vertices.size());
        }
    }
    if(auto source=std::getenv("ISOLITH_BAKE_FOOTPRINTS")) {
        check(std::getenv("ISOLITH_DISTRIBUTIONS") && !std::getenv("ISOLITH_IMPORT_MEADOW") &&
              (!fs::exists(directory()) || fs::is_empty(directory())),
              "Top-down batch requires a fresh private ISOLITH_DISTRIBUTIONS folder.");
        auto input=fs::u8path(source);
        const char* clusters=std::getenv("ISOLITH_FOOTPRINT_CLUSTER");
        json report=json::array();
        for(auto& file:fs::directory_iterator(input)) {
            if(file.path().extension()!=".isodist") continue;
            auto d=load(file.path());
            auto id=d.asset.uri.substr(7);
            auto output=directory()/(id+".isodist");
            check(!runtime.count(d.asset.uri) && !fs::exists(output),"Duplicate distribution identity in batch.");
            d.recipe.cluster=clusters && std::string(clusters)=="1";
            d.recipe.seed=d.asset.seed;
            bakeFootprint(d);
            publish(d);
            auto saved=load(output);
            auto& f=saved.asset.footprint;
            check(!f.mips.empty() && saved.bakedSource==d.bakedSource,"Footprint failed round trip.");
            check(metrics(f)==metrics(d.asset.footprint),"Footprint statistics changed after reopening.");
            check(f.palette==d.asset.footprint.palette && f.response==d.asset.footprint.response,
                  "Vista appearance changed after reopening.");
            atlasPng(f.mips.front(),directory()/(id+"-top.png"));
            std::vector<float> coverage;
            for(size_t i=0;i<f.mips.size();i++) {
                auto& m=f.mips[i];
                auto& original=d.asset.footprint.mips.at(i);
                check(m.albedo==original.albedo && m.normalTint==original.normalTint &&
                      m.depth==original.depth && m.vista==original.vista,"Footprint payload changed after reopening.");
                coverage.push_back(footprint::coverage(m));
                check(std::abs(coverage.back()-coverage.front())<=1.f/255+.00001f,
                      "Footprint coverage changed across mip levels.");
            }
            report.push_back({{"uri",d.asset.uri},{"source",d.bakedSource},{"width",f.width},
                              {"depth",f.depth},{"instances",d.recipe.instances()},{"coverage",coverage},{"stats",metrics(f)}});
            LOG_INFO("[Distribution] Top-down {} mips={} coverage={}",id,f.mips.size(),coverage.front());
        }
        check(!report.empty(),"No .isodist files found for top-down conversion.");
        std::ofstream summary(directory()/"footprints.json");
        summary<<report.dump(2);
        summary.close();
        check(bool(summary),"Failed to write footprint summary.");
    }
    if(std::getenv("ISOLITH_MEADOW")) {
        for(auto& name:names) {
            auto uri="dist://"+name;
            if(!runtime.count(uri)) throw std::runtime_error("Missing meadow sample "+uri);
            sampleUris.push_back(uri);
        }
    }
}
}
