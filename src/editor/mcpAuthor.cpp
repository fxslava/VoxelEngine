#include "editor/mcpDispatcher.h"
#include "editor/editorApp.h"
#include "editor/brushAlphas.h"
#include "editor/brushController.h"
#include "editor/paintTools.h"
#include "material/densityAuthoring.h"
#include "editor/geometryPlacement.h"
#include "editor/pointLightPlacement.h"
#include "compute/svo/csgTree.h"
#include "assets/gltfMaterialImport.h"
#include "core/assetInput.h"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <chrono>
#include <future>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <variant>

namespace editor {
namespace {
using Json = nlohmann::json;
using Entity = entt::entity;
using Vec = DirectX::XMFLOAT3;
using Kind = core::VoxelPrimitiveKind;
using Blend = core::VoxelBlendMode;
using Pose = core::transform;
using Layer = core::ProceduralLayerComponent;
namespace fs = std::filesystem;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument(message);
}

std::string lower(std::string text) {
    for (char& c : text) c = char(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

float number(const Json& value, float lo, float hi, const char* key) {
    require(value.is_number(), std::string("Expected number: ") + key);
    const auto f = value.get<float>();
    require(f >= lo && f <= hi, std::string("Out of range: ") + key);
    return f;
}

float field(const Json& args, const char* key, float fallback, float lo, float hi) {
    return args.contains(key) ? number(args.at(key), lo, hi, key) : fallback;
}

Vec vec(const Json& args, const char* key, Vec fallback = {}, float lo = -1.e6f, float hi = 1.e6f) {
    if (!args.contains(key)) return fallback;
    const auto& v = args.at(key);
    require(v.is_array() && v.size() == 3, std::string("Expected XYZ: ") + key);
    return {number(v[0], lo, hi, key), number(v[1], lo, hi, key), number(v[2], lo, hi, key)};
}

Json xyz(Vec v, float factor = 1) {
    return Json::array({factor*v.x, factor*v.y, factor*v.z});
}

std::string display(const Json& args, const std::string& fallback) {
    const auto name = args.value("name", fallback);
    require(!name.empty() && name.size() <= 240 && name.find('\0') == std::string::npos, "Invalid name");
    return name;
}

uint64_t uuid(const Json& value) {
    if (value.is_number_unsigned() && value.get<uint64_t>() != 0) return value.get<uint64_t>();
    const auto text = value.get<std::string>();
    uint64_t id = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, id);
    require(result.ec == std::errc{} && result.ptr == end && id != 0, "Invalid decimal UUID");
    return id;
}

Entity entity(EditorScene& scene, uint64_t id) {
    auto e = scene.findByUUID(id);
    require(e != entt::null, "Unknown entity " + std::to_string(id));
    return e;
}

Json resultFor(EditorScene& scene, Entity e) {
    require(e != entt::null, "Creation rejected by editor");
    Json out{{"ok",true},{"id",std::to_string(scene.uuidOf(e))}};
    const auto parent = scene.csgSlotHolderOf(scene.uuidOf(e));
    if (parent != entt::null && scene.registry().all_of<Layer>(parent))
        out["layer"] = std::to_string(scene.uuidOf(parent));
    return out;
}

constexpr const char* shapes[] = {"sphere","rock","box","cylinder","capsule","cone","truncatedCone","torus","spline","meshSolid"};
constexpr const char* blends[] = {"add","subtract","intersect","smoothAdd","smoothSubtract"};
static_assert(std::size(shapes) == size_t(Kind::Count) && std::size(blends) == size_t(Blend::Count));

template<size_t N>
unsigned indexOf(const char* const (&names)[N], const std::string& name) {
    auto it = std::find(std::begin(names), std::end(names), name);
    require(it != std::end(names), "Unsupported value: " + name);
    return unsigned(it - std::begin(names));
}

Blend blend(const Json& args, Blend fallback = Blend::Union) {
    return args.contains("csg") ? Blend(indexOf(blends, args.at("csg").get<std::string>())) : fallback;
}

Pose decompose(DirectX::FXMMATRIX matrix) {
    using namespace DirectX;
    XMVECTOR scale, rot, pos;
    require(XMMatrixDecompose(&scale,&rot,&pos,matrix), "Cannot decompose transform");
    Pose t;
    XMStoreFloat3(&t.position, pos);
    XMStoreFloat3(&t.scale, scale);
    t.setRotationFromQuaternion(rot);
    t.updateHistory();
    for (int i=0; i<4; ++i)
        require(XMVector4NearEqual(matrix.r[i],t.currentMatrix.r[i],XMVectorReplicate(.001f)),
                "Transform would shear the object");
    return t;
}

Pose pose(const Json& args, Pose t = {}) {
    using namespace DirectX;
    const bool relative = args.value("relative", false);
    if (args.contains("position")) {
        auto p = vec(args,"position");
        if (relative) {
            auto d = XMLoadFloat3(&p);
            if (args.value("space","world") == "local")
                d = XMVector3Rotate(d,t.getRotationQuaternion());
            p = placement::point(XMLoadFloat3(&t.position)+d);
        }
        t.position = p;
    }
    if (args.contains("scale")) {
        auto s = vec(args,"scale",{},.001f,1000.f);
        if (relative) s = placement::point(XMLoadFloat3(&t.scale)*XMLoadFloat3(&s));
        require(std::min({s.x,s.y,s.z}) >= .001f && std::max({s.x,s.y,s.z}) <= 1000.f, "Invalid resulting scale");
        t.scale = s;
    }
    if (args.contains("rotation") || args.contains("normal")) {
        auto degrees = vec(args,"rotation");
        auto r = XMMatrixRotationRollPitchYawFromVector(XMLoadFloat3(&degrees)*(XM_PI/180));
        if (relative) {
            auto now = XMMatrixRotationQuaternion(t.getRotationQuaternion());
            r = args.value("space","world") == "local" ? r*now : now*r;
        }
        if (args.contains("normal")) {
            placement::Frame frame;
            auto n = vec(args,"normal");
            require(XMVectorGetX(XMVector3LengthSq(XMLoadFloat3(&n))) > 1.e-8f, "Zero surface normal");
            frame.follow({}, n);
            r = r*frame.rotation();
        }
        t.rotation = Pose::eulerFromRotationMatrix(r);
    }
    if (args.contains("pivot")) {
        const auto pivot = vec(args,"pivot");
        t.position = placement::point(XMLoadFloat3(&t.position)-XMVector3TransformNormal(XMLoadFloat3(&pivot),t.getMatrix()));
    }
    t.updateHistory();
    return t;
}

using Shape = std::variant<core::VoxelSphereComponent,core::VoxelRockComponent,core::VoxelBoxComponent,
                           core::VoxelCylinderComponent,core::VoxelCapsuleComponent,core::VoxelConeComponent,
                           core::VoxelTorusComponent,core::VoxelSplineComponent>;

bool shapeField(Kind kind,const std::string& key) {
    switch (kind) {
    case Kind::Box: return key == "size" || key == "cornerRadius";
    case Kind::Cylinder: return key == "radius" || key == "height" || key == "cornerRadius";
    case Kind::Capsule: return key == "radius" || key == "height";
    case Kind::Sphere: return key == "radius";
    case Kind::Cone:
    case Kind::TruncatedCone: return key == "lowerRadius" || key == "upperRadius" || key == "height";
    case Kind::Torus: return key == "majorRadius" || key == "minorRadius";
    case Kind::Rock: return key == "radius" || key == "seed" || key == "ridge" || key == "warp" || key == "frequency";
    case Kind::Spline: return key == "points" || key == "closed" || key == "profile" || key == "smooth" ||
                              key == "width" || key == "height" || key == "radius";
    default: return false;
    }
}

Shape shapeOf(Kind kind, const Json& a, entt::registry* r = nullptr, Entity e = entt::null) {
    for (auto it = a.begin(); it != a.end(); ++it) {
        const auto& key = it.key();
        if (key == "op" || key == "id" || key == "name" || key == "csg" || key == "blendRadius") continue;
        if (r && key == "enabled") continue;
        if (!r && (key == "position" || key == "normal" || key == "rotation" || key == "pivot" || key == "scale")) continue;
        require(shapeField(kind,key),"Unsupported property for this shape: "+key);
    }
    using namespace core;
    auto read = [&](auto value) {
        if (!r) return value;
        auto* current = r->try_get<decltype(value)>(e);
        require(current != nullptr,"Missing primitive properties");
        return *current;
    };
    switch (kind) {
    case Kind::Box: {
        auto b = read(VoxelBoxComponent{});
        b.extents = vec(a,"size",b.extents,kBoxExtentMin,kBoxExtentMax);
        b.cornerRadius = field(a,"cornerRadius",b.cornerRadius,0,kBoxCornerMax);
        require(b.cornerRadius <= .5f*std::min({b.extents.x,b.extents.y,b.extents.z}), "Box corner exceeds half size");
        return b;
    }
    case Kind::Sphere: {
        auto s = read(VoxelSphereComponent{});
        s.radius = field(a,"radius",s.radius,kSphereRadiusMin,kSphereRadiusMax);
        return s;
    }
    case Kind::Rock: {
        auto s = read(VoxelRockComponent{});
        s.radius = field(a,"radius",s.radius,kRockRadiusMin,kRockRadiusMax);
        s.ridgeAmplitude = field(a,"ridge",s.ridgeAmplitude,kRockRidgeMin,kRockRidgeMax);
        s.warpStrength = field(a,"warp",s.warpStrength,kRockWarpMin,kRockWarpMax);
        s.noiseFrequency = field(a,"frequency",s.noiseFrequency,kRockFrequencyMin,kRockFrequencyMax);
        if (a.contains("seed")) {
            require(a.at("seed").is_number_unsigned() && a.at("seed") <= UINT32_MAX, "Expected unsigned rock seed");
            s.seed = a.at("seed").get<uint32_t>();
        }
        return s;
    }
    case Kind::Cylinder: {
        auto c = read(VoxelCylinderComponent{});
        c.radius = field(a,"radius",c.radius,kCylinderRadiusMin,kCylinderRadiusMax);
        c.height = field(a,"height",c.height,kCylinderHeightMin,kCylinderHeightMax);
        c.cornerRadius = field(a,"cornerRadius",c.cornerRadius,0,std::min(c.radius,c.height*.5f));
        require(c.cornerRadius <= std::min(c.radius,c.height*.5f), "Cylinder corner too large");
        return c;
    }
    case Kind::Capsule: {
        auto c = read(VoxelCapsuleComponent{});
        c.radius = field(a,"radius",c.radius,kCapsuleRadiusMin,kCapsuleRadiusMax);
        c.height = field(a,"height",c.height,kCapsuleHeightMin,kCapsuleHeightMax);
        return c;
    }
    case Kind::Cone:
    case Kind::TruncatedCone: {
        VoxelConeComponent defaults;
        if (kind == Kind::TruncatedCone) defaults.upperRadius = 2;
        auto c = read(defaults);
        c.lowerRadius = field(a,"lowerRadius",c.lowerRadius,0,100);
        c.upperRadius = field(a,"upperRadius",c.upperRadius,0,100);
        require(std::max(c.lowerRadius,c.upperRadius) >= .05f, "Cone has no base");
        c.height = field(a,"height",c.height,.1f,400);
        return c;
    }
    case Kind::Torus: {
        auto t = read(VoxelTorusComponent{});
        t.majorRadius = field(a,"majorRadius",t.majorRadius,.05f,100);
        t.minorRadius = field(a,"minorRadius",t.minorRadius,.05f,100);
        require(t.majorRadius > t.minorRadius, "Expected majorRadius > minorRadius");
        return t;
    }
    case Kind::Spline: {
        auto s = read(VoxelSplineComponent{});
        s.smooth = a.value("smooth",s.smooth);
        s.closed = a.value("closed",s.closed);
        if (a.contains("profile")) {
            auto p = indexOf(kSplineProfileNames,a.at("profile").get<std::string>());
            require(p < unsigned(SplineProfile::Custom), "Use UI for custom profiles");
            s.profile = SplineProfile(p);
        }
        if (a.contains("points")) {
            auto& points = a.at("points");
            require(points.is_array() && points.size() <= 128, "Expected up to 128 spline points");
            s.points.clear();
            for (const auto& p : points) {
                SplinePoint knot;
                knot.position = vec(Json{{"p",p}}, "p");
                knot.radius = field(a,"radius",knot.radius,.05f,100);
                knot.width = field(a,"width",knot.width,.1f,200);
                knot.height = field(a,"height",knot.height,.1f,200);
                if (!s.points.empty()) {
                    auto& q = s.points.back().position;
                    require(q.x != knot.position.x || q.y != knot.position.y || q.z != knot.position.z,
                            "Coincident spline points");
                }
                s.points.push_back(knot);
            }
        }
        if (!a.contains("points")) for (auto& knot : s.points) {
            knot.radius = field(a,"radius",knot.radius,.05f,100);
            knot.width = field(a,"width",knot.width,.1f,200);
            knot.height = field(a,"height",knot.height,.1f,200);
        }
        require(s.points.size() >= (s.closed ? 3u : 2u), "Too few spline points");
        return s;
    }
    default: throw std::invalid_argument("Mesh Solid requires asset import");
    }
}

Json createPrimitive(EditorScene& scene, EditorUndo& undo, Kind kind, const Json& args) {
    require(scene.canAddNodes(2,true), "DX12 CSG limit (32 primitives or 128 nodes)");
    auto& r = scene.registry();
    const auto shape = shapeOf(kind,args);
    const auto t = pose(args);
    const auto name = display(args, core::kVoxelPrimitiveKindNames[unsigned(kind)]);
    const auto mode = blend(args);
    const auto smooth = field(args,"blendRadius",core::voxelBlendModeIsSmooth(mode) ? 2.f : 0.f,0,8);
    int order = 0;
    for (auto layer : r.view<Layer>()) {
        auto current = r.get<Layer>(layer).layerOrder;
        require(current < INT32_MAX, "No available layer order");
        order = std::max(order, current+1);
    }
    const auto e = scene.instantiateCsgPrimitive(kind,name,t.position);
    require(e != entt::null, "Primitive creation rejected");
    r.get<Pose>(e) = t;
    std::visit([&](const auto& value) { r.get<std::decay_t<decltype(value)>>(e) = value; },shape);
    const auto root = scene.instantiateProceduralLayer(mode,"Layer: "+name,scene.uuidOf(e));
    if (root == entt::null) {
        scene.destroyEntity(e);
        throw std::runtime_error("Procedural layer creation rejected");
    }
    auto& layer = r.get<Layer>(root);
    layer.layerOrder = order;
    layer.blendRadius = smooth;
    undo.recordCreateWrapped(e,root,"Create primitive");
    scene.select(e);
    return resultFor(scene,e);
}

std::string fileUri(std::string path) {
    if (path.rfind("file://",0) == 0) path.erase(0,7);
    auto p = fs::u8path(path).lexically_normal();
    require(path.find('\0') == std::string::npos && p.generic_u8string().rfind("//",0) != 0 &&
            p.root_name().native().rfind(L"\\\\",0) != 0 && fs::is_regular_file(core::assetInput(p)),
            "Expected an existing local file");
    return "file://" + p.generic_u8string();
}

bool hasMaterial(const Json& a) {
    return a.contains("albedo") || a.contains("color") || a.contains("metallic") ||
        a.contains("roughness") || a.contains("emissive") || a.contains("material");
}

core::MaterialAssetComponent material(const Json& a, core::MaterialAssetComponent m) {
    if (a.contains("material")) {
        auto path = a.at("material").get<std::string>();
        m.materialUri = path.empty() ? "" : fileUri(path);
        require(path.empty() || lower(fs::u8path(path).extension().string()) == ".mat","Expected .mat material");
    }
    auto& p = m.inlineMaterial;
    if (a.contains("albedo")) {
        auto path = a.at("albedo").get<std::string>();
        p.albedoUri = path.empty() ? "" : fileUri(path);
        if (!path.empty()) p.baseColor = {1,1,1,1};
    }
    if (a.contains("color")) {
        auto c = vec(a,"color",{},0,1);
        p.baseColor = {c.x,c.y,c.z,1};
    }
    p.emissive = vec(a,"emissive",p.emissive,0,100);
    p.roughness = field(a,"roughness",p.roughness,0,1);
    p.metallic = field(a,"metallic",p.metallic,0,1);
    return m;
}

Json dimensions(const std::string& id, Vec lo, Vec hi, size_t triangles, bool solid) {
    return {{"ok",true},{"id",id},{"state","ready"},{"solid",solid},{"triangles",triangles},
            {"min",xyz(lo)},{"max",xyz(hi)},{"size",{hi.x-lo.x,hi.y-lo.y,hi.z-lo.z}}};
}

Json metadata(const geometry::Mesh& mesh) {
    auto out = dimensions("geometry://"+mesh.id,mesh.minimum,mesh.maximum,mesh.indices.size()/3,mesh.solid);
    out["source"] = mesh.source;
    out["uv"] = !mesh.texcoords.empty();
    return out;
}

Json meshState(const std::shared_ptr<core::AssetHandle>& handle) {
    require(bool(handle), "Mesh has not been loaded");
    auto state = handle->state.load();
    require(state != core::AssetState::Failed, "Mesh loading failed");
    if (state == core::AssetState::Ready)
        return dimensions(handle->uri,handle->aabbMin,handle->aabbMax,handle->indexCount/3,false);
    return {{"ok",true},{"id",handle->uri},{"state",state == core::AssetState::UploadingGPU ? "uploading" : "loading"}};
}

struct ImportJob {
    std::future<geometry::Mesh> work;
    std::string id;
};

Json publishMesh(EditorScene& scene, AssetBrowser& browser, geometry::Mesh mesh) {
    auto& library = geometryLibrary(scene);
    auto asset = library.add(std::move(mesh));
    browser.syncGeometry(library);
    scene.markDirty();
    return metadata(*asset);
}

Json importAsset(EditorScene& scene, AssetBrowser& browser, core::AssetManager& assets, const Json& a) {
    auto uri = fileUri(a.at("path").get<std::string>());
    auto path = fs::u8path(uri.substr(7));
    const auto ext = lower(path.extension().string());
    geometry::MeshOptions options;
    options.solid = a.value("solid",false);
    options.weld = a.value("weld",false);
    options.orient = a.value("orient",false);
    options.zUp = a.value("zUp",false);
    options.scale = field(a,"scale",1,1.e-6f,1.e6f);
    if (core::isGltfUri(uri)) {
        require(!options.solid && !options.zUp && options.scale == 1, "Use OBJ for Mesh Solid or axis/scale conversion");
        browser.remember(path.string());
        return meshState(assets.loadMeshAsync(uri));
    }
    require(ext == ".obj" || ext == ".isomesh", "Expected OBJ, ISOMESH, GLTF or GLB");
    auto read = [options,ext,path=core::assetInput(path),explicitKind=a.contains("solid")] {
        geometry::Mesh mesh;
        geometry::MeshReport report;
        bool ok = ext == ".obj" ? geometry::importObj(path,options,mesh,report) : geometry::loadMesh(path,mesh,report);
        require(ok,report.error);
        require(!explicitKind || mesh.solid == options.solid,"Stored mesh kind differs from requested kind");
        return mesh;
    };
    if (!a.value("async",false)) return publishMesh(scene,browser,read());
    // The registry owns the job. A scene replacement cannot receive a stale completion.
    auto& ctx = scene.registry().ctx();
    require(!ctx.contains<ImportJob>(), "Finish the previous import with asset.info");
    static uint64_t serial = 0;
    ImportJob job{std::async(std::launch::async,std::move(read)),"job:"+std::to_string(++serial)};
    auto id = job.id;
    ctx.emplace<ImportJob>(std::move(job));
    return {{"ok",true},{"id",id},{"state","loading"}};
}

Json assetInfo(EditorScene& scene, AssetBrowser& browser, core::AssetManager& assets, const std::string& id) {
    if (id.rfind("job:",0) == 0) {
        auto& ctx = scene.registry().ctx();
        auto* job = ctx.find<ImportJob>();
        require(job && job->id == id,"Unknown or expired import job");
        if (job->work.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return {{"ok",true},{"id",id},{"state","loading"}};
        auto work = std::move(job->work);
        ctx.erase<ImportJob>();
        return publishMesh(scene,browser,work.get());
    }
    if (auto asset = geometryLibrary(scene).resolve(id)) return metadata(*asset);
    if (core::isGltfUri(id)) return meshState(assets.loadMeshAsync(fileUri(id)));
    auto* entry = browser.find(id);
    require(entry != nullptr,"Unknown asset");
    return {{"ok",true},{"id",id},{"name",entry->displayName},{"bytes",entry->sizeBytes},{"path",entry->relativePath}};
}

Json instantiate(EditorScene& scene, EditorUndo& undo, core::AssetManager& assets, const Json& a) {
    const auto id = a.at("id").get<std::string>();
    const auto asset = geometryLibrary(scene).resolve(id);
    std::shared_ptr<core::AssetHandle> handle;
    if (!asset) {
        require(core::isGltfUri(id),"Unknown geometry asset");
        handle = assets.getAsset(id);
        require(handle && handle->state.load() == core::AssetState::Ready, "Check asset.info before placement");
    }
    auto t = pose(a);
    if (a.contains("fitRadius")) {
        placement::Settings settings;
        settings.scale = t.scale;
        settings.degrees = vec(a,"rotation");
        settings.offset = vec(a,"offset");
        settings.pivot = vec(a,"pivot",{},-1,1);
        settings.anchor = a.contains("pivot") ? 2 : 0;
        placement::Frame frame;
        frame.follow(vec(a,"position"),vec(a,"normal",{0,1,0}));
        auto& points = asset ? asset->positions : handle->previewVertices;
        require(!points.empty(), "Mesh has no support points");
        t = placement::fit(points,settings,field(a,"fitRadius",1,.05f,250)).place(frame,0);
    }
    const auto name = display(a,fs::u8path(asset ? asset->source : id.substr(7)).stem().u8string());
    const auto mode = blend(a);
    if (asset && asset->solid) {
        require(!hasMaterial(a), "Mesh Solid uses terrain materials");
        return resultFor(scene,instantiateGeometry(scene,undo,asset->id,t,mode,name));
    }
    require(mode == Blend::Union, "Static meshes cannot participate in CSG");
    // Include material overrides in the same lifetime command as the placement.
    auto m = material(a,{});
    auto e = scene.instantiateMesh(id,name,t.position);
    require(e != entt::null,"Static mesh placement rejected");
    scene.registry().get<Pose>(e) = t;
    if (hasMaterial(a)) {
        auto& component = scene.registry().get<core::MaterialAssetComponent>(e);
        component = asset ? m : material(a,component);
        scene.refreshAssetsFor(e);
    }
    scene.select(e);
    undo.recordCreate(e,"Place static mesh");
    return resultFor(scene,e);
}

core::PointLightComponent lightParams(const Json& args, core::PointLightComponent light = {}) {
    light.color = vec(args,"color",light.color,0,1);
    light.radius = field(args,"radius",light.radius,.05f,250);
    light.intensity = field(args,"intensity",light.intensity,0,10000);
    return light;
}

std::string typeOf(entt::registry& r, Entity e) {
    if (r.all_of<core::PointLightComponent>(e)) return "light";
    if (auto* p = r.try_get<core::VoxelPrimitiveComponent>(e)) return shapes[unsigned(p->kind)];
    if (r.all_of<Layer>(e)) return "layer";
    if (r.all_of<core::VoxelLayerComponent>(e)) return "terrain";
    if (r.all_of<core::VoxelOperatorComponent>(e)) return "operator";
    if (r.all_of<core::VoxelNodeComponent>(e)) return "group";
    if (r.all_of<core::MeshAssetComponent>(e)) return "staticMesh";
    return "object";
}

Json page(const Json& a, Json rows) {
    for (auto key : {"limit","offset"}) if (a.contains(key))
        require(a.at(key).is_number_integer() && a.at(key) >= 0 && a.at(key) <= INT32_MAX,"Invalid page index");
    const auto limit = a.value("limit",32);
    const auto offset = a.value("offset",0);
    require(limit >= 1 && limit <= 128 && offset >= 0,"Invalid page");
    Json out{{"ok",true},{"total",rows.size()},{"items",Json::array()}};
    for (size_t i = size_t(offset); i < rows.size() && i < size_t(offset)+size_t(limit); ++i)
        out["items"].push_back(std::move(rows[i]));
    return out;
}

Json catalog(EditorScene& scene, AssetBrowser& browser, const Json& a, bool assets) {
    Json rows = Json::array();
    auto name = lower(a.value("name",a.value("search","")));
    auto type = lower(a.value("type",""));
    auto add = [&](const std::string& id, const std::string& label, const std::string& kind) {
        if ((!type.empty() && lower(kind) != type) || lower(label).find(name) == std::string::npos) return;
        rows.push_back({{"id",id},{"name",label},{"type",kind}});
    };
    if (assets) {
        constexpr const char* kinds[] = {"geology","technical","mesh","material","texture","heightmap","distribution","other"};
        browser.syncGeometry(geometryLibrary(scene));
        for (auto& item : browser.entries())
            add(item.uri,item.displayName,item.embedded && item.embedded->solid ? "meshSolid" : kinds[unsigned(item.kind)]);
    } else {
        for (auto e : scene.registry().view<core::UUIDComponent>())
            add(std::to_string(scene.uuidOf(e)),scene.displayName(e),typeOf(scene.registry(),e));
    }
    return page(a,std::move(rows));
}


Json describe(EditorScene& scene, Entity e, const Json& args) {
    auto& r = scene.registry();
    auto out = resultFor(scene,e);
    out["name"] = scene.displayName(e);
    out["type"] = typeOf(r,e);
    out["locked"] = scene.locked(e);
    if (auto* t = r.try_get<Pose>(e)) {
        auto local = *t;
        if (args.value("space","local") == "world") {
            if (auto* frame = scene.csgTree().globalTransform(scene.uuidOf(e)))
                local = decompose(compute::svo::affineToMatrix(frame->objectToWorld));
        }
        out["position"] = xyz(local.position);
        out["rotation"] = xyz(local.rotation,180.f/DirectX::XM_PI);
        out["scale"] = xyz(local.scale);
    }
    if (auto* n = r.try_get<core::VoxelNodeComponent>(e)) out["enabled"] = n->enabled;
    auto layer = r.try_get<Layer>(e);
    if (!layer && out.contains("layer")) layer = r.try_get<Layer>(scene.csgSlotHolderOf(scene.uuidOf(e)));
    if (layer) {
        out["csg"] = blends[unsigned(layer->blendMode)];
        out["blendRadius"] = layer->blendRadius;
        out["order"] = layer->layerOrder;
        out["content"] = std::to_string(layer->content);
    }
    if (auto* b = r.try_get<core::VoxelBoxComponent>(e)) {
        out["size"] = xyz(b->extents);
        out["cornerRadius"] = b->cornerRadius;
    }
    if (auto* s = r.try_get<core::VoxelSphereComponent>(e)) out["radius"] = s->radius;
    if (auto* s = r.try_get<core::VoxelRockComponent>(e)) {
        out["radius"] = s->radius;
        out["seed"] = s->seed;
        out["ridge"] = s->ridgeAmplitude;
        out["warp"] = s->warpStrength;
        out["frequency"] = s->noiseFrequency;
    }
    if (auto* c = r.try_get<core::VoxelCylinderComponent>(e)) {
        out["radius"] = c->radius;
        out["height"] = c->height;
        out["cornerRadius"] = c->cornerRadius;
    }
    if (auto* c = r.try_get<core::VoxelCapsuleComponent>(e)) {
        out["radius"] = c->radius;
        out["height"] = c->height;
    }
    if (auto* c = r.try_get<core::VoxelConeComponent>(e)) {
        out["lowerRadius"] = c->lowerRadius;
        out["upperRadius"] = c->upperRadius;
        out["height"] = c->height;
    }
    if (auto* t = r.try_get<core::VoxelTorusComponent>(e)) {
        out["majorRadius"] = t->majorRadius;
        out["minorRadius"] = t->minorRadius;
    }
    if (auto* s = r.try_get<core::VoxelSplineComponent>(e)) {
        out["profile"] = core::kSplineProfileNames[unsigned(s->profile)];
        out["pointCount"] = s->points.size();
        out["closed"] = s->closed;
        out["smooth"] = s->smooth;
        if (args.value("verbose",false))
            for (auto& knot : s->points) out["points"].push_back(xyz(knot.position));
    }
    if (auto* light = r.try_get<core::PointLightComponent>(e)) {
        out["color"] = xyz(light->color);
        out["intensity"] = light->intensity;
        out["radius"] = light->radius;
    }
    if (auto* mesh = r.try_get<core::MeshAssetComponent>(e)) out["asset"] = mesh->meshUri;
    if (auto* mesh = r.try_get<core::VoxelMeshComponent>(e); mesh && mesh->mesh)
        out["asset"] = "geometry://"+mesh->mesh->id;
    if (auto* m = r.try_get<core::MaterialAssetComponent>(e)) {
        auto& p = m->inlineMaterial;
        out["material"] = m->materialUri;
        out["albedo"] = p.albedoUri;
        out["color"] = {p.baseColor.x,p.baseColor.y,p.baseColor.z};
        out["emissive"] = xyz(p.emissive);
        out["roughness"] = p.roughness;
        out["metallic"] = p.metallic;
    }
    if (args.contains("fields")) {
        Json fields = resultFor(scene,e);
        require(args.at("fields").is_array(),"Expected fields array");
        for (auto& field : args.at("fields")) {
            auto key = field.get<std::string>();
            fields[key] = out.at(key);
        }
        return fields;
    }
    return out;
}

void setProperties(EditorScene& scene, EditorUndo& undo, Entity e, const Json& a) {
    auto& r = scene.registry();
    std::vector<std::unique_ptr<IEditorCommand>> edits;
    auto edit = [&](Entity target, const auto& after) {
        using T = std::decay_t<decltype(after)>;
        auto* before = r.try_get<T>(target);
        require(before != nullptr,"Property is unavailable for this entity");
        edits.push_back(std::make_unique<ComponentValueCommand<T>>("Edit property",scene.uuidOf(target),*before,after));
    };
    if (a.contains("name")) edit(e,core::NameComponent{display(a,"")});
    if (a.contains("enabled")) {
        auto* node = r.try_get<core::VoxelNodeComponent>(e);
        require(node != nullptr,"Entity cannot be toggled");
        auto n = *node;
        n.enabled = a.at("enabled").get<bool>();
        edit(e,n);
    }
    if (a.contains("csg") || a.contains("blendRadius")) {
        const auto root = r.all_of<Layer>(e) ? e : scene.csgSlotHolderOf(scene.uuidOf(e));
        require(root != entt::null && r.all_of<Layer>(root),"Expected a procedural layer");
        auto l = r.get<Layer>(root);
        l.blendMode = blend(a,l.blendMode);
        l.blendRadius = field(a,"blendRadius",l.blendRadius,0,8);
        edit(root,l);
    }
    if (auto* light = r.try_get<core::PointLightComponent>(e)) {
        if (a.contains("color") || a.contains("intensity") || a.contains("radius"))
            edit(e,lightParams(a,*light));
    } else if (hasMaterial(a)) {
        auto* m = r.try_get<core::MaterialAssetComponent>(e);
        require(m != nullptr,"Expected a static mesh material");
        edit(e,material(a,*m));
    }
    if (auto* p = r.try_get<core::VoxelPrimitiveComponent>(e); p && p->kind != Kind::Mesh) {
        auto shape = shapeOf(p->kind,a,&r,e);
        for (auto it = a.begin(); it != a.end(); ++it) {
            if (!shapeField(p->kind,it.key())) continue;
            std::visit([&](const auto& value) { edit(e,value); },shape);
            break;
        }
    }
    require(!edits.empty(),"No writable properties supplied. Use transform for pose changes");
    // All values are checked before the first command is applied.
    auto command = std::make_unique<CsgCompositeCommand>("Edit properties",scene.uuidOf(e),std::move(edits));
    CommandContext ctx{&scene};
    require(command->apply(ctx),"Editor rejected property update");
    undo.recordApplied(std::move(command));
    if (hasMaterial(a)) scene.refreshAssetsFor(e);
}

Json moveEntities(EditorScene& scene, EditorUndo& undo, const std::vector<uint64_t>& ids, const Json& args) {
    auto& r = scene.registry();
    const auto space = args.value("space","world");
    require(space == "local" || space == "world","Expected local or world");
    require(args.contains("position") || args.contains("rotation") || args.contains("scale") || args.contains("normal"),
            "Provide position, rotation, scale or normal");
    require(!args.contains("pivot") || (args.contains("position") && !args.value("relative",false)),
            "A placement pivot needs an absolute position");
    std::vector<EditorUndo::BatchEntry<Pose>> changes;
    for (auto id : ids) {
        auto e = entity(scene,id);
        require(!scene.locked(e) && r.all_of<Pose>(e) && !r.all_of<core::VoxelLayerComponent>(e),
                "Entity transform is unavailable or locked");
        auto before = r.get<Pose>(e);
        auto after = before;
        const auto& tree = scene.csgTree();
        auto parent = tree.parentOf(id);
        for (auto p = parent; p; p = tree.parentOf(p))
            require(std::find(ids.begin(),ids.end(),p) == ids.end(),"Cannot transform ancestor and child together");
        if (space == "world" && parent) {
            auto* frame = tree.globalTransform(parent);
            require(frame && !frame->singular,"Invalid parent transform");
            auto world = decompose(before.getMatrix()*compute::svo::affineToMatrix(frame->objectToWorld));
            after = decompose(pose(args,world).getMatrix()*compute::svo::affineToMatrix(frame->worldToObject));
        } else after = pose(args,before);
        changes.push_back({id,before,after});
    }
    for (auto& c : changes) r.get<Pose>(entity(scene,c.uuid)) = c.after;
    undo.recordBatchChange<Pose>(changes,"Transform objects");
    scene.markDirty();
    return {{"ok",true},{"count",changes.size()}};
}

namespace pm = isolith::materials;
namespace vf = core::fields;
constexpr const char* fieldRoles[] = {"scalar","pair","color","weights","vegetation","colormap"};
constexpr const char* terrainBrushes[] = {"raise","lower","smooth","flatten","level","noise","terrace",
                                         "stamp","add","subtract","inflate","deflate","clayBuild"};
constexpr const char* paintOperations[] = {"replace","erase","add","subtract","smooth","fill"};
constexpr const char* paintBrushes[] = {"mask","terrain","colorize","distribution","vegetationColor"};

Json layers(TerrainPanel& terrain, EditorScene& scene, const std::string& op, const Json& args) {
    auto& stack = pm::current();
    Json rows = Json::array();
    if (op == "brush") return {{"ok",true},{"busy",terrain.busy()},{"message",terrain.lastStrokeMessage()}};
    if (op == "sculptLayers") {
        terrain.refreshLayers(scene);
        for (auto& row : terrain.sculptLayers()) {
            rows.push_back({{"id",std::to_string(row.id)},{"name",layerLabel(row)},{"order",row.order},
                            {"visible",row.settings.visible},{"locked",row.settings.locked},
                            {"type",row.kind == compute::svo::TerrainKind::Voxel ? "voxel" : "height"}});
        }
    } else if (op == "fields") {
        for (auto& d : vf::library().list()) rows.push_back({
            {"id",std::to_string(d.id)},{"name",d.name},{"role",fieldRoles[unsigned(d.role)]},
            {"pitch",d.pitch()},{"locked",d.locked},{"visible",d.visible},{"channels",vf::channels(d.role)}});
    } else if (op == "materials") {
        for (auto& asset : stack.assets) {
            Json row{{"id",std::to_string(asset.id)},{"name",asset.name},{"preset",asset.preset}};
            if (args.value("verbose",false))
                for (auto& p : pm::properties) row[p.key] = asset.params.*p.member;
            rows.push_back(std::move(row));
        }
    } else {
        const auto& source = op == "distributions" ? stack.distributions : op == "colors" ? stack.colors : stack.layers;
        for (auto& r : source) {
            Json row{{"id",std::to_string(r.id)},{"name",r.name},{"enabled",r.enabled},{"locked",r.locked},
                     {"weight",r.weight},{"field",std::to_string(r.field)},{"channel",r.channel}};
            if (op == "distributions") {
                row["uri"] = r.uri;
                row["exterior"] = r.exterior;
                row["voxelPlacement"] = stack.voxelPlacement;
            } else if (op == "layers") row["asset"] = std::to_string(r.asset);
            rows.push_back(std::move(row));
        }
    }
    if (args.contains("id")) {
        auto id = std::to_string(uuid(args.at("id")));
        for (auto& row : rows) if (row.at("id") == id) { row["ok"] = true; return row; }
        throw std::invalid_argument("Unknown layer, field or material");
    }
    return page(args,std::move(rows));
}

Json authorLayer(EditorScene& scene, EditorUI& ui, const Json& args, bool create) {
    const auto op = args.at("op").get<std::string>();
    auto& db = vf::library();
    auto id = create ? pm::newId() : uuid(args.at("id"));
    if (op == "field") {
        auto fieldDesc = create ? vf::Desc{} : db.get(id);
        if (create) {
            fieldDesc.name = display(args,"Mask");
            fieldDesc.role = vf::Role(indexOf(fieldRoles,args.value("role","scalar")));
            if (vf::channels(fieldDesc.role)>1) fieldDesc.format = vf::Format::RGBA8;
            if (fieldDesc.role == vf::Role::Vegetation) fieldDesc.fallback[0] = .5f;
            fieldDesc.resolution = field(args,"resolution",.25f,.00001f,100000);
            id = db.create(fieldDesc);
            require(id != 0,db.error());
        } else {
            require(fieldDesc.id && !fieldDesc.locked,"Unknown or locked field");
            fieldDesc.name = display(args,fieldDesc.name);
            fieldDesc.visible = args.value("visible",fieldDesc.visible);
            if (!db.update(fieldDesc)) throw std::runtime_error(db.error());
        }
        scene.markDirty();
        return {{"ok",true},{"id",std::to_string(id)}};
    }
    pm::Stack draft = pm::current();
    if (op == "material") {
        if (create) {
            auto preset = pm::preset(args.value("preset",0u));
            preset.id = id;
            draft.assets.push_back(std::move(preset));
        }
        auto it = std::find_if(draft.assets.begin(),draft.assets.end(),[&](auto& material){ return material.id == id; });
        require(it != draft.assets.end(),"Unknown geological material");
        it->name = display(args,it->name);
        for (auto& p : pm::properties)
            it->params.*p.member = field(args,p.key,it->params.*p.member,p.minimum,p.maximum);
    } else {
        auto& rows = op == "distribution" ? draft.distributions : op == "colorLayer" ? draft.colors : draft.layers;
        if (create) rows.push_back({id,op});
        auto it = std::find_if(rows.begin(),rows.end(),[&](auto& row){return row.id == id;});
        require(it != rows.end() && !it->locked,"Unknown or locked layer");
        it->name = display(args,it->name);
        it->enabled = args.value("enabled",it->enabled);
        it->weight = field(args,"weight",it->weight,0,op=="colorLayer"?1.f:16.f);
        if (args.contains("field")) {
            auto d = db.get(uuid(args.at("field")));
            require(d.id && paintColor(d.role) == (op == "colorLayer"),"Incompatible layer field");
            it->field = d.id;
            it->channel = args.value("channel",0u);
            require(it->channel < unsigned(vf::channels(d.role)),"Invalid channel");
            it->densityOverride = false;
        }
        if (op == "distribution") {
            if (create || args.contains("uri")) {
                auto uri = args.at("uri").get<std::string>();
                auto* item = ui.contentBrowser().find(uri);
                require(item && item->kind == AssetKind::Distribution,"Unknown distribution asset");
                it->uri = uri;
            }
            it->exterior = args.value("exterior",it->exterior);
            draft.voxelPlacement = args.value("voxelPlacement",draft.voxelPlacement);
        } else {
            if (op == "terrainLayer" && (create || args.contains("asset"))) it->asset = uuid(args.at("asset"));
            if (create) require(it->field != 0,"A paint field is required");
        }
    }
    require(ui.materialPanel().applyStack(scene,std::move(draft)),"Invalid assignment or unfinished UI material edit");
    return {{"ok",true},{"id",std::to_string(id)}};
}

std::vector<Vec> readPath(const Json& args) {
    auto& path = args.at("path");
    require(path.is_array() && !path.empty() && path.size() <= 512,"Expected 1..512 world XYZ points");
    std::vector<Vec> points;
    for (auto& point : path) points.push_back(vec(Json{{"p",point}},"p"));
    return points;
}

Json paintPath(EditorScene& scene, EditorUI& ui, const Json& args, PaintTool tool, bool erase) {
    const auto path = readPath(args);
    const auto id = uuid(args.at("id"));
    auto& db = vf::library();
    auto fieldId = id;
    auto n = vec(args,"normal",{0,1,0});
    vf::Brush brush;
    brush.directMask = tool == PaintTool::Mask;
    brush.op = erase ? vf::Op::Erase : vf::Op(indexOf(paintOperations,args.value("operation","replace")));
    brush.mode = args.value("volume",false) ? vf::Mode::Volume : vf::Mode::Surface;
    brush.radius = field(args,"radius",1,.001f,100);
    brush.strength = field(args,"strength",1,0,1);
    brush.spacing = field(args,"spacing",.25f,.05f,2);
    brush.falloff = 1 - field(args,"hardness",.5f,0,1);
    brush.alphaIndex = args.value("alpha",0);
    require(brush.alphaIndex >= 0 && brush.alphaIndex < builtinAlphaCount,"Unknown alpha");
    brush.alpha = builtinAlpha(brush.alphaIndex);
    if (args.contains("value")) {
        auto& v = args.at("value");
        if (v.is_number()) brush.value.fill(number(v,0,1,"value"));
        else {
            require(v.is_array() && (v.size()==3 || v.size()==4),"Expected linear RGB or RGBA");
            for (size_t i=0; i<v.size(); ++i) brush.value[i] = number(v[i],0,1,"value");
        }
    }
    // Bound work before entering the synchronous field painter.
    double stamps = 1;
    for (size_t i=1; i<path.size(); ++i) {
        using namespace DirectX;
        stamps += XMVectorGetX(XMVector3Length(XMLoadFloat3(&path[i])-XMLoadFloat3(&path[i-1]))) /
                  (brush.radius*brush.spacing);
    }
    require(stamps <= 512, "Split a long paint stroke into shorter paths");
    if (brush.directMask) {
        auto d = db.get(id);
        require(d.id && d.visible && !d.locked,"Unknown, invisible or locked field");
        auto channel = args.value("channel",0u);
        require(channel < unsigned(vf::channels(d.role)),"Invalid channel");
        brush.mask = 1u << channel;
    } else {
        auto draft = pm::current();
        if (tool == PaintTool::Density) {
            require(pm::prepareDensity(draft,id,false,db),"Cannot prepare independent density mask");
            if (draft != pm::current() && !ui.materialPanel().applyStack(scene,draft)) {
                for (auto& row : draft.distributions) if (row.id == id) db.remove(row.field);
                throw std::runtime_error("Finish the current material edit first");
            }
        }
        auto& rows = paintRows(tool,draft);
        auto it = std::find_if(rows.begin(),rows.end(),[&](auto& row){ return row.id == id; });
        require(it != rows.end() && editablePaintLayer(tool,*it,db,draft),"Layer cannot be painted");
        fieldId = paintField(tool,*it);
        brush.mask = colorTool(tool) ? 15u : 1u << it->channel;
        if (tool == PaintTool::Density) brush.density = pm::densityMode(*it);
    }
    auto& painter = vf::painter();
    require(painter.begin(fieldId,brush),"Brush rejected. Check locks and radius <= 24 times field pitch");
    try {
        for (auto p : path)
            require(painter.move({p.x,p.y,p.z},{n.x,n.y,n.z}),"Paint stroke rejected");
        require(painter.end(),"No field samples changed");
    } catch (...) {
        if (painter.active()) painter.end(true);
        throw;
    }
    scene.markDirty();
    return {{"ok",true},{"field",std::to_string(fieldId)}};
}
Json sculptPath(TerrainPanel& terrain, EditorScene& scene, const Json& args, const std::string& op,
                compute::svo::TerrainDispatch dispatch, const TerrainPanel::Factory& sample) {
    using namespace compute::svo;
    using namespace DirectX;
    auto path = readPath(args);
    TerrainStroke stroke;
    const auto selected = TerrainTool(indexOf(terrainBrushes,op));
    const bool volume = args.value("voxel",selected != TerrainTool::Raise && selected != TerrainTool::Lower &&
                                  selected != TerrainTool::Level && selected != TerrainTool::Terrace);
    require(volume ? selected != TerrainTool::Raise && selected != TerrainTool::Lower &&
                     selected != TerrainTool::Level && selected != TerrainTool::Terrace : selected <= TerrainTool::Stamp,
            "Brush is incompatible with the requested sculpt representation");
    stroke.layer = args.contains("layer") ? uuid(args.at("layer")) : 0;
    stroke.order = args.value("order",1);
    stroke.dispatch = std::move(dispatch);
    TerrainDab dab;
    dab.tool = selected;
    const bool clay = selected == TerrainTool::ClayBuild;
    dab.surfaceClay = clay && args.value("surface",true);
    dab.radius = field(args,"radius",1,.01f,32);
    dab.strength = field(args,"strength",1,0,100);
    dab.hardness = field(args,"hardness",clay ? 0.f : .25f,0,1);
    dab.falloff = field(args,"falloff",clay ? 3.f : 1.f,.1f,5);
    dab.invert = args.value("invert",false);
    dab.reference = field(args,"reference",path.front().y,-1.e6f,1.e6f);
    dab.frequency = field(args,"frequency",1,.01f,100);
    auto alpha = args.value("alpha",0);
    require(alpha >= 0 && alpha < builtinAlphaCount,"Unknown alpha");
    dab.projection.alpha = builtinAlpha(alpha);
    dab.projection.ellipsoid = args.value("ellipsoid",false);
    if (args.contains("normal")) {
        auto n = vec(args,"normal");
        require(XMVectorGetX(XMVector3LengthSq(XMLoadFloat3(&n))) > 1.e-8f,"Zero normal");
        placement::Frame frame;
        frame.follow({},n);
        auto b = placement::point(frame.rotation().r[2]);
        dab.projection.normal = {frame.normal.x,frame.normal.y,frame.normal.z};
        dab.projection.tangent = {frame.tangent.x,frame.tangent.y,frame.tangent.z};
        dab.projection.bitangent = {b.x,b.y,b.z};
    }

    auto append = [&](Vec point) {
        require(stroke.dabs.size() < 4096,"Split a stroke exceeding 4096 dabs");
        dab.center = {point.x,point.y,point.z};
        stroke.dabs.push_back(dab);
    };
    append(path.front());
    const float step = field(args,"spacing",.25f,.05f,2)*dab.radius;
    float remaining = step;
    for (size_t i = 1; i < path.size(); ++i) {
        auto start = XMLoadFloat3(&path[i-1]);
        auto delta = XMLoadFloat3(&path[i])-start;
        float length = XMVectorGetX(XMVector3Length(delta));
        for (; remaining <= length && length > 0; remaining += step)
            append(placement::point(start + delta*(remaining/length)));
        remaining -= length;
    }
    const auto count = stroke.dabs.size();
    require(terrain.submitStroke(scene,std::move(stroke),volume,volume ? sample(false) : TerrainSampler{}),
            "Brush busy or no editable sculpt target");
    return {{"ok",true},{"state","queued"},{"dabs",count}};
}

Json strokeCommand(EditorScene& scene, EditorUI& ui, TerrainPanel& terrain, const Json& args,
                   compute::svo::TerrainDispatch dispatch, const TerrainPanel::Factory& sample) {
    auto op = args.at("op").get<std::string>();
    require(!terrain.busy() && terrain.controller().canSwitch(),"Brush Manager is busy");
    if (op == "undo" || op == "redo") {
        const auto family = args.at("family").get<std::string>();
        const bool redo = op == "redo";
        if (family == "terrain") {
            require(terrain.submitHistory(scene,redo),"Terrain writer busy");
            return {{"ok",true},{"state","queued"}};
        }
        if (family == "field") {
            auto& painter = vf::painter();
            require(redo ? painter.redo() : painter.undo(),"Field history unavailable");
            scene.markDirty();
        } else {
            auto& panel = ui.materialPanel();
            require(family == "material" && panel.canHistory(redo),"Material history unavailable");
            auto revision = pm::revision();
            panel.history(redo,scene);
            require(pm::revision() != revision,"Material history rejected");
        }
        return {{"ok",true}};
    }
    if (op == "eraseVegetation") return paintPath(scene,ui,args,PaintTool::Density,true);
    if (std::find(std::begin(paintBrushes),std::end(paintBrushes),op) != std::end(paintBrushes))
        return paintPath(scene,ui,args,PaintTool(indexOf(paintBrushes,op)),false);
    return sculptPath(terrain,scene,args,op,std::move(dispatch),sample);
}

Json authorSchemas() {
    return {
        {"ok",true},{"id","decimal UUID string"},{"units","metres, degrees XYZ"},
        {"create",{{"op",{"sphere","rock","box","cylinder","capsule","cone","truncatedCone","torus","spline","meshSolid","staticMesh","light"}},
                   {"light",{{"color","linear RGB 0..1"},{"intensity",{0,10000}},{"radius",{.05,250}}}},
                   {"position","XYZ center"},{"csg",blends},{"blendRadius",{0,8}},
                   {"size","box XYZ full lengths [0.1,200]"},{"cornerRadius","0 to half minimum dimension"},
                   {"radius",{.05,100}},{"height",{.1,400}},{"rock",{{"radius",{.25,100}},{"seed","uint32"}}},
                   {"cone",{"lowerRadius","upperRadius","height"}},{"torus",{"majorRadius","minorRadius"}},
                   {"spline",{{"points","local XYZ[2..128]"},{"profile",{"Circle","Ellipse","Rectangle","Rounded rectangle","Trapezoid","Arch","Ribbon"}}}}}},
        {"stroke",{{"sculpt",terrainBrushes},{"paint",paintBrushes},{"operation",paintOperations},
                   {"path","1..512 world XYZ points"},{"spacing",{.05,2}},{"alpha",{0,9}},
                   {"extra",{"eraseVegetation","undo","redo"}}}},
        {"layers",{{"createOrSet",{"field","terrainLayer","material","distribution","colorLayer"}},{"roles",fieldRoles}}},
        {"get",{{"op",{"list","get","fields","materials","distributions","colors","layers","sculptLayers","brush"}},{"filter",{"name","type","offset","limit"}},{"read",{"id","fields","verbose","space"}}}},
        {"select",{{"op",{"replace","current","clear"}},{"targets",{"id","ids","selection"}},{"saveAs","selection name"}}},
        {"set",{"id","name","enabled","csg","blendRadius","shape parameters","material parameters"}},
        {"delete",{"id","subtree (required for hierarchy)"}},
        {"transform",{{"targets",{"id","ids","selection"}},{"space",{"world","local"}},{"relative","boolean"},
                      {"vectors",{"position","rotation","scale","pivot","normal"}},{"scale",{.001,1000}}}},
        {"asset",{{"op",{"list","search","info","import","instantiate","duplicate","assign"}},
                  {"import",{"path","solid","weld","orient","zUp","scale","async"}},{"formats",{"obj","isomesh","gltf","glb"}},
                  {"instantiate",{"id","position","rotation","scale","normal","pivot","fitRadius","offset","csg"}},
                  {"material",{"albedo","color","roughness","metallic","emissive","material"}}}}
    };
}
} // namespace

nlohmann::json McpDispatcher::author(const std::string& tool, const nlohmann::json& args) {
    auto& scene = app.scene;
    auto& undo = app.undoHistory;
    auto& browser = app.editorUI.contentBrowser();
    auto& r = scene.registry();
    auto op = args.value("op","");
    if (tool == "inspect") {
        auto schema = authorSchemas();
        auto target = args.value("target",op);
        if (target == "author" || target.empty()) return schema;
        require(schema.contains(target),"Unknown authoring schema");
        return {{"ok",true},{target,schema.at(target)}};
    }
    require(!scene.fileBusy(),"Scene I/O in progress");
    if (tool == "get" && op == "list") return catalog(scene,browser,args,false);
    if (tool == "get" && (op == "fields" || op == "materials" || op == "distributions" ||
                          op == "colors" || op == "layers" || op == "sculptLayers" || op == "brush"))
        return layers(app.terrainPanel,scene,op,args);
    if (tool == "stroke")
        return strokeCommand(scene,app.editorUI,app.terrainPanel,args,app.brushDispatch,
                             [&](bool live) { return app.terrainSampler(live); });
    if ((tool == "create" || tool == "set") && (op == "field" || op == "material" || op == "distribution" ||
                                                op == "terrainLayer" || op == "colorLayer")) {
        require(!app.terrainPanel.busy(),"Terrain writer busy");
        return authorLayer(scene,app.editorUI,args,tool == "create");
    }
    if (tool == "create" && op == "light")
        return resultFor(scene,placePointLight(scene,undo,display(args,"Point light"),vec(args,"position"),lightParams(args)));
    if (tool == "create" && op != "staticMesh" && op != "meshSolid")
        return createPrimitive(scene,undo,Kind(indexOf(shapes,op)),args);
    if (tool == "asset" || tool == "create") {
        auto* assets = app.context.assets;
        require(assets != nullptr,"Asset Manager unavailable");
        if (op == "search" || op == "list") return catalog(scene,browser,args,true);
        if (op == "import") return importAsset(scene,browser,*assets,args);
        if (op == "info") return assetInfo(scene,browser,*assets,args.at("id").get<std::string>());
        if (tool == "create") {
            const auto asset = geometryLibrary(scene).resolve(args.at("id").get<std::string>());
            require((asset && asset->solid) == (op == "meshSolid"),"Incompatible imported mesh kind");
        }
        if (op == "instantiate" || tool == "create") return instantiate(scene,undo,*assets,args);
        require(op == "duplicate" || op == "assign","Unknown asset operation");
    }

    scene.refreshCsgTree();
    auto targets = [&] {
        std::vector<uint64_t> ids;
        if (args.contains("id")) ids.push_back(uuid(args.at("id")));
        else if (args.contains("ids")) {
            require(args.at("ids").is_array(),"Expected IDs array");
            for (auto& id : args.at("ids")) ids.push_back(uuid(id));
        } else if (args.contains("selection")) {
            auto key = args.at("selection").get<std::string>();
            if (key == "current") ids = scene.selectedIds();
            else {
                auto it = namedSelections.find(key);
                require(it != namedSelections.end(),"Unknown selection");
                ids = it->second;
            }
        }
        require(!ids.empty() && ids.size() <= 256,"Specify 1 to 256 entities");
        require(std::set<uint64_t>(ids.begin(),ids.end()).size() == ids.size(),"Duplicate entity ID");
        for (auto id : ids) entity(scene,id);
        return ids;
    };
    if (tool == "select") {
        require(op.empty() || op == "replace" || op == "current" || op == "clear","Unknown selection operation");
        const auto name = args.value("saveAs","");
        require(name != "current" && name.size() <= 120,"Invalid selection name");
        require(name.empty() || namedSelections.count(name) || namedSelections.size() < 128,"Selection limit reached");
        if (op == "clear") scene.clearSelection();
        else if (op != "current") {
            auto ids = targets();
            scene.clearSelection();
            for (auto id : ids) scene.select(entity(scene,id),true);
        }
        auto ids = scene.selectedIds();
        if (!name.empty()) namedSelections[name] = ids;
        auto list = Json::array();
        for (auto id : ids) list.push_back(std::to_string(id));
        return {{"ok",true},{"ids",list}};
    }
    if (tool == "transform") return moveEntities(scene,undo,targets(),args);
    auto e = entity(scene,uuid(args.at("id")));
    if (tool == "get") return describe(scene,e,args);
    require(!scene.locked(e) && !r.all_of<core::VoxelLayerComponent>(e),"Protected or locked entity");
    if (tool == "set" || (tool == "asset" && op == "assign")) {
        setProperties(scene,undo,e,args);
        return resultFor(scene,e);
    }
    if (tool == "asset" && op == "duplicate") {
        if (r.all_of<core::VoxelNodeComponent>(e)) return resultFor(scene,undo.duplicateTree(e));
        auto copy = scene.duplicate(e);
        require(copy != entt::null,"Duplicate rejected");
        undo.recordCreate(copy,"Duplicate mesh");
        scene.select(copy);
        return resultFor(scene,copy);
    }
    if (tool == "delete") {
        require(op.empty() || op == "delete","Unknown deletion operation");
        auto plan = scene.planCsgDeletion(e);
        require(!plan.entities.empty(),"No removable entity");
        for (auto node : plan.entities) {
            require(!scene.locked(node) && !r.all_of<core::VoxelLayerComponent>(node),"Protected or locked descendant");
            require(node == e || node == plan.slotHolder || node == scene.csgSlotHolderOf(scene.uuidOf(e)) ||
                    args.value("subtree",false),"Set subtree=true to delete descendants");
        }
        undo.recordDestroyTree(e,"Delete object");
        return {{"ok",true},{"count",plan.entities.size()}};
    }
    throw std::invalid_argument("Unknown authoring operation");
}
} // namespace editor
