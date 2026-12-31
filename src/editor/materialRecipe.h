#include "core/assetInput.h"
#pragma once
#include "material/contract.h"
#include "core/logger.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace editor::material {
namespace fs = std::filesystem;
inline std::string message;
inline bool authored = false;
inline bool unresolved = false;

// Only native, unmodified sample scenes receive the packaged field seed.
// The marker lives in the loaded registry and is never serialized.
struct MountainSample {};

inline fs::path sidecar(const std::string& scene) {
    return fs::absolute(scene).lexically_normal().replace_extension(".w6.json");
}

inline void validateField(const fs::path& path) {
    if (path.empty()) return;
    std::ifstream input(path, std::ios::binary);
    char magic[4]{};
    if (!input.read(magic, 4) || std::string(magic, 4) != "W6F1" ||
        fs::file_size(path) != 100 + 64*(129*129 + 65*65 + 33*33))
        throw std::runtime_error("Expected a complete W6F1 field");
}

inline std::string variable(const char* key) {
    char* value = nullptr;
    size_t length = 0;
    if (_dupenv_s(&value, &length, key) || !value) return {};
    std::string result(value);
    std::free(value);
    return result;
}

inline void validate(const wave6::Settings& s) {
    if(!(s.vegetationLod>=0 && s.vegetationLod<=12 && s.vegetationView>=0 && s.vegetationView<=8 &&
         s.vegetationNear>=0 && s.vegetationNear<s.vegetationFar && s.vegetationFar<=2000 &&
         s.vegetationStrength>=0 && s.vegetationStrength<=8 && s.vegetationVariation>=0 && s.vegetationVariation<=1 &&
         s.vegetationBoost>=1 && s.vegetationBoost<=8 && s.vegetationGrazing>=0 && s.vegetationGrazing<=4 &&
         s.vegetationBoostStart>=0 && s.vegetationBoostStart<s.vegetationBoostEnd && s.vegetationBoostEnd<=12 &&
         s.vegetationFarLod>=0 && s.vegetationFarLod<=11 &&
         s.vegetationExtremeLod>=1 && s.vegetationExtremeLod<=12 &&
         s.soilInfluence>=0 && s.soilInfluence<=1 &&
         s.hueVariation>=0 && s.hueVariation<=1 &&
         s.vegetationFarLod<s.vegetationExtremeLod &&
         s.vistaMode>=0 && s.vistaMode<=2 &&
         s.contactAmount>=0.0f && s.contactAmount<=1.0f &&
         s.contactRadius>=0.01f && s.contactRadius<=1.0f &&
         s.contactFalloff>=0.25f && s.contactFalloff<=5.0f &&
         s.contactDensity>=0.0f && s.contactDensity<=4.0f &&
         s.contactCluster>=0.0f && s.contactCluster<=1.0f &&
         s.contactFloor>=0.0f && s.contactFloor<=1.0f &&
         s.canopyAO>=0.0f && s.canopyAO<=1.0f &&
         s.canopyRough>=0.0f && s.canopyRough<=1.0f &&
         s.vegetationStyle>=0 && s.vegetationStyle<=9 &&
         s.granuleSize>=2 && s.granuleSize<=4 &&
         s.granuleIntensity>=0 && s.granuleIntensity<=1 &&
         s.clusterVariation>=0 && s.clusterVariation<=1 &&
         s.albedoVariation>=0 && s.albedoVariation<=1 &&
         s.vegetationMicro>=0 && s.vegetationMicro<=1 &&
         s.geologySuppression>=0 && s.geologySuppression<=1 &&
         s.vegetationNormal>=0 && s.vegetationNormal<=1 && s.vegetationRough>=0 && s.vegetationRough<=1))
        throw std::runtime_error("Invalid distant vegetation controls");
    if (s.lod<5 || s.lod>7 || (s.components!=32 && s.components!=256) ||
        s.view<0 || s.view>36 || !(s.gain>=0 && s.gain<=3))
        throw std::runtime_error("Invalid material settings");
    if(!(s.aoStrength>=0 && s.aoStrength<=3 && s.aoRadius>=.01f && s.aoRadius<=16 && s.aoDirect>=0 && s.aoDirect<=1) ||
       !(s.tiling>=1 && s.tiling<=8) || s.density<100 || s.density>480 ||
       s.refinement<0 || s.refinement>5 || !(s.texelsPerPixel>=.125f && s.texelsPerPixel<=4.f) ||
       !(s.lodBias>=-4.f && s.lodBias<=4.f) || !(s.ambient>=0 && s.ambient<=2) || s.aoQuality<0 || s.aoQuality>2 || s.octaves<1 || s.octaves>20 || s.preset<0 || s.preset>5 || s.geoBatch<0 || s.geoBatch>65535 ||
       !(s.bump>=0 && s.bump<=5 && s.specular>=0 && s.specular<=1 &&
         s.elevation>=-90 && s.elevation<=90 && s.azimuth>=-180 && s.azimuth<=180))
        throw std::runtime_error("Invalid geology settings");
    for(float v:s.intensity) if(!(v>=0 && v<=4)) throw std::runtime_error("Invalid bump");
    for(float v:s.params) if(!(v>=0 && v<=2)) throw std::runtime_error("Invalid generator parameters");
    for(float v:s.support) if(!(v>=0 && v<=2)) throw std::runtime_error("Invalid layer strength");
    validateField(s.field);
}

// The scene document is the atomic save. Legacy scenes use their sibling
// recipe. An explicit "Save recipe" can override only its own generation.
inline nlohmann::json read(const std::string& scene, const nlohmann::json& embedded,
                           const std::string& snapshot) {
    if (scene.empty()) return {};
    try {
        const auto path = core::assetInput(sidecar(scene));
        if (!fs::exists(path)) return embedded;
        if (fs::file_size(path)>65536) throw std::runtime_error("Oversized material recipe");
        std::ifstream input(path);
        auto j = nlohmann::json::parse(input);
        if (!j.is_object()) throw std::runtime_error("Malformed material recipe");
        if (embedded.is_null() || (!snapshot.empty() && j.value("overrideSnapshot","") == snapshot))
            return j;
    } catch (const std::exception& e) {
        if (embedded.is_null()) throw;
        LOG_WARN("[Materials] Using embedded recipe for {}. {}",scene,e.what());
    }
    return embedded;
}

// Invoked only after a successful scene switch, including a reopen of the same path.
inline void load(const std::string& scene, const nlohmann::json& embedded = nullptr,
                 const std::string& snapshot = {}, bool mountainSample = false) {
    using namespace wave6;
    Settings next;
    message.clear();
    authored = false;
    unresolved = false;
    try {
        const auto j = read(scene, embedded, snapshot);
#ifdef VOXEL_DX12_ONLY
        // Both shipped sidecars predate geology. Any edited recipe, even
        // a partial one, keeps its own defaults. The usual environment
        // overrides below have final precedence.
        if (mountainSample && (j.is_null() || j == nlohmann::json{
                {"version",1},{"enabled",true},{"field","Mountain.w6f"},
                {"seed",7349},{"lod",5},{"components",32},{"gain",1.0},{"view",0}})) {
            next.enabled = next.geology = next.granite = next.evaluation = true;
            next.tiling = 8.f;
            next.octaves = 20;
            next.geoBatch = 4096;
            next.automaticLod = true;
            next.refinement = 3;
            next.texelsPerPixel = .5f;
            next.lodBias = 0.f;
        }
#else
        (void)mountainSample;
#endif
        if (!j.is_null()) {
            const auto path = sidecar(scene);
            if (j.value("version",1)!=1) throw std::runtime_error("Unknown material recipe");
            next.enabled = j.value("enabled",true);
            next.lod = j.value("lod",next.lod);
            next.components = j.value("components",next.components);
            next.seed = j.value("seed",next.seed);
            next.gain = j.value("gain",next.gain);
            next.view = j.value("view",next.view);
            next.aoStrength=j.value("aoStrength",next.aoStrength);
            next.aoRadius=j.value("aoRadius",next.aoRadius);
            next.aoDirect=j.value("aoDirect",next.aoDirect);
            next.surfaceMaterials=j.value("surfaceMaterials",true);
            next.geologicalBase=j.value("geologicalBase",true);
            next.vegetation=j.value("vegetation",false);
            next.vegetationLod=j.value("vegetationLod",next.vegetationLod);
            next.vegetationNear=j.value("vegetationNear",next.vegetationNear);
            next.vegetationFar=j.value("vegetationFar",next.vegetationFar);
            next.vegetationStrength=j.value("vegetationStrength",next.vegetationStrength);
            next.vegetationVariation=j.value("vegetationVariation",next.vegetationVariation);
            next.vegetationNormal=j.value("vegetationNormal",next.vegetationNormal);
            next.vegetationBoost=j.value("vegetationBoost",next.vegetationBoost);
            next.vegetationBoostStart=j.value("vegetationBoostStart",next.vegetationBoostStart);
            next.vegetationBoostEnd=j.value("vegetationBoostEnd",next.vegetationBoostEnd);
            next.vegetationGrazing=j.value("vegetationGrazing",next.vegetationGrazing);
            next.vegetationFarLod=j.value("vegetationFarLod",next.vegetationFarLod);
            next.vegetationExtremeLod=j.value("vegetationExtremeLod",next.vegetationExtremeLod);
            next.soilInfluence=j.value("soilInfluence",next.soilInfluence);
            next.hueVariation=j.value("hueVariation",next.hueVariation);
            next.vegetationStyle=j.value("vegetationStyle",next.vegetationStyle);
            next.vistaMode=j.value("vistaMode",next.vistaMode);
            next.contactAmount=j.value("contactAmount",next.contactAmount);
            next.contactRadius=j.value("contactRadius",next.contactRadius);
            next.contactFalloff=j.value("contactFalloff",next.contactFalloff);
            next.contactDensity=j.value("contactDensity",next.contactDensity);
            next.contactCluster=j.value("contactCluster",next.contactCluster);
            next.contactFloor=j.value("contactFloor",next.contactFloor);
            next.canopyAO=j.value("canopyAO",next.canopyAO);
            next.canopyRough=j.value("canopyRough",next.canopyRough);
            next.granuleSize=j.value("granuleSize",next.granuleSize);
            next.granuleIntensity=j.value("granuleIntensity",next.granuleIntensity);
            next.clusterVariation=j.value("clusterVariation",next.clusterVariation);
            next.albedoVariation=j.value("albedoVariation",next.albedoVariation);
            next.vegetationMicro=j.value("vegetationMicro",next.vegetationMicro);
            next.geologySuppression=j.value("geologySuppression",next.geologySuppression);
            next.vegetationRough=j.value("vegetationRough",next.vegetationRough);
            next.tiling=j.value("tiling",next.tiling);
            next.density=j.value("density",next.density);
            next.automaticLod=j.value("automaticLod",next.automaticLod);
            next.texelsPerPixel=j.value("texelsPerPixel",next.texelsPerPixel);
            next.lodBias=j.value("lodBias",next.lodBias);
            next.refinement=j.value("refinement",next.refinement);
            next.ambient=j.value("ambient",next.ambient);
            next.aoQuality=j.value("aoQuality",next.aoQuality);
            next.geology=j.value("geology",next.geology);
            next.granite=j.value("granite",next.granite);
            next.evaluation=j.value("evaluation",next.evaluation);
            next.normals=j.value("normals",next.normals);
            next.octaves=j.value("octaves",next.octaves);
            next.geoBatch=j.value("geoBatch",next.geoBatch);
            next.preset=j.value("preset",next.preset);
            next.bump=j.value("bump",next.bump);
            next.specular=j.value("specular",next.specular);
            next.azimuth=j.value("azimuth",next.azimuth);
            next.elevation=j.value("elevation",next.elevation);
            next.intensity=j.value("intensity",next.intensity);
            next.params=j.value("params",next.params);
            next.support=j.value("support",next.support);
            auto field = j.value("field",std::string{});
            if (!field.empty()) next.field = core::assetInput((path.parent_path()/field).lexically_normal()).string();
            authored = true;
        }
        auto number = [](const char* name,int& n) {
            if (auto v=variable(name); !v.empty()) n=std::stoi(v);
        };
        if (auto v=variable("ISOLITH_MATERIALS"); !v.empty()) next.enabled=std::stoi(v)!=0;
        number("ISOLITH_MATERIAL_VIEW",next.view);
        number("ISOLITH_MATERIAL_SEED",next.seed);
        number("ISOLITH_MATERIAL_LOD",next.lod);
        number("ISOLITH_MATERIAL_COMPONENTS",next.components);
        if (auto v=variable("ISOLITH_MATERIAL_GAIN"); !v.empty()) next.gain=std::stof(v);
        if (auto v=variable("ISOLITH_MATERIAL_FIELD"); !v.empty()) next.field=fs::absolute(v).string();
        auto flag=[](const char* key,bool& out) {
            if(auto v=variable(key); !v.empty()) out=std::stoi(v)!=0;
        };
        if(auto v=variable("ISOLITH_SURFACE_MATERIALS"); !v.empty()) next.surfaceOverride=std::stoi(v)!=0;
        if(auto v=variable("ISOLITH_GEOLOGICAL_BASE"); !v.empty()) next.baseOverride=std::stoi(v)!=0;
        flag("ISOLITH_GEO_VEGETATION",next.vegetation);
        number("ISOLITH_VISTA_MODE",next.vistaMode);
        number("ISOLITH_GEO_VEG_STYLE",next.vegetationStyle);
        number("ISOLITH_GEO_VEG_VIEW",next.vegetationView);
        number("ISOLITH_GEO_VEG_LOD",next.vegetationLod);
        if(auto v=variable("ISOLITH_GEO_VEG_BOOST"); !v.empty()) next.vegetationBoost=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_VEG_BOOST_START"); !v.empty()) next.vegetationBoostStart=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_VEG_BOOST_END"); !v.empty()) next.vegetationBoostEnd=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_VEG_GRAZING"); !v.empty()) next.vegetationGrazing=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_VEG_NEAR"); !v.empty()) next.vegetationNear=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_VEG_FAR"); !v.empty()) next.vegetationFar=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_VEG_STRENGTH"); !v.empty()) next.vegetationStrength=std::stof(v);
        flag("ISOLITH_GEO_ENABLE",next.geology);
        flag("ISOLITH_GEO_GRANITE",next.granite);
        flag("ISOLITH_GEO_NORMALS",next.normals);
        number("ISOLITH_GEO_OCTAVES",next.octaves);
        number("ISOLITH_GEO_BATCH",next.geoBatch);
        number("ISOLITH_GEO_PRESET",next.preset);
        if(auto v=variable("ISOLITH_GEO_BUMP"); !v.empty()) next.bump=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_AZIMUTH"); !v.empty()) next.azimuth=std::stof(v);
        number("ISOLITH_GEO_DENSITY",next.density);
        if(auto v=variable("ISOLITH_GEO_TILING"); !v.empty()) next.tiling=std::stof(v);
        flag("ISOLITH_GEO_AUTOMATIC",next.automaticLod);
        if(auto v=variable("ISOLITH_GEO_TEXELS"); !v.empty()) next.texelsPerPixel=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_LOD_BIAS"); !v.empty()) next.lodBias=std::stof(v);
        number("ISOLITH_GEO_REFINEMENT",next.refinement);
        number("ISOLITH_GEO_AO_QUALITY",next.aoQuality);
        if(auto v=variable("ISOLITH_GEO_AO"); !v.empty()) next.aoStrength=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_AO_DIRECT"); !v.empty()) next.aoDirect=std::stof(v);
        if(auto v=variable("ISOLITH_GEO_AO_RADIUS"); !v.empty()) next.aoRadius=std::stof(v);
        validate(next);
    } catch (const std::exception& e) {
        next = {};
        authored = false;
        unresolved = true;
        message = e.what();
        LOG_ERROR("[Materials] {} in {}", message, scene);
    }
    // ISOLITH_GEO_EVAL is applied once at startup. Reopening or switching
    // scenes must not undo an interactive lighting choice.
    next.editorEvaluation = settings.editorEvaluation;
    next.scene = settings.scene+1;
    next.source = settings.source+1;
    settings = std::move(next);
    if (settings.enabled)
        LOG_INFO("[Materials] Scene {} seed {} L{} features {} gain {} view {} field '{}'",
                 settings.scene, settings.seed, settings.lod, settings.components,
                 settings.gain, settings.view, settings.field);
    if (settings.enabled && settings.geology) {
        LOG_INFO("[Substrate] geologicalBase={} surfaceMaterials={} vista={}",settings.baseOn(),settings.surfacesOn(),settings.vegetation);
        LOG_INFO("[Lighting] requested={} materialView={} isolated={}",
                 settings.simplifiedLighting() ? "Simplified" : "Full", settings.view, settings.isolated());
    }
}

// Capture on the scene owner. File workers never read mutable renderer state.
inline nlohmann::json capture(const std::string& scene) {
    if (unresolved)
        throw std::runtime_error("Resolve the missing or invalid virtual material before saving. " + message);
    const auto& s = wave6::settings;
    const auto path = sidecar(scene);
    validate(s);
    std::string field;
    if (!s.field.empty()) {
        auto source = fs::absolute(s.field).lexically_normal();
        auto rel = source.lexically_relative(path.parent_path());
        field = (rel.empty() ? source : rel).generic_string();
    }
    return {
        {"aoStrength",s.aoStrength},
        {"aoRadius",s.aoRadius},
        {"aoDirect",s.aoDirect},
        {"surfaceMaterials",s.surfaceMaterials},{"geologicalBase",s.geologicalBase},
        {"vegetation",s.vegetation},{"vegetationLod",s.vegetationLod},
        {"vegetationNear",s.vegetationNear},{"vegetationFar",s.vegetationFar},
        {"vegetationStrength",s.vegetationStrength},{"vegetationVariation",s.vegetationVariation},
        {"vegetationBoost",s.vegetationBoost},
        {"vegetationBoostStart",s.vegetationBoostStart},
        {"vegetationBoostEnd",s.vegetationBoostEnd},
        {"vegetationGrazing",s.vegetationGrazing},
        {"vegetationFarLod",s.vegetationFarLod},
        {"vegetationExtremeLod",s.vegetationExtremeLod},
        {"soilInfluence",s.soilInfluence},
        {"hueVariation",s.hueVariation},
        {"vegetationStyle",s.vegetationStyle},
        {"vistaMode",s.vistaMode},
        {"contactAmount",s.contactAmount},
        {"contactRadius",s.contactRadius},
        {"contactFalloff",s.contactFalloff},
        {"contactDensity",s.contactDensity},
        {"contactCluster",s.contactCluster},
        {"contactFloor",s.contactFloor},
        {"canopyAO",s.canopyAO},
        {"canopyRough",s.canopyRough},
        {"granuleSize",s.granuleSize},
        {"granuleIntensity",s.granuleIntensity},
        {"clusterVariation",s.clusterVariation},
        {"albedoVariation",s.albedoVariation},
        {"vegetationMicro",s.vegetationMicro},
        {"geologySuppression",s.geologySuppression},
        {"vegetationNormal",s.vegetationNormal},{"vegetationRough",s.vegetationRough},
        {"tiling",s.tiling},{"density",s.density},
        {"automaticLod",s.automaticLod},{"texelsPerPixel",s.texelsPerPixel},
        {"lodBias",s.lodBias},{"refinement",s.refinement},{"ambient",s.ambient},
        {"aoQuality",s.aoQuality},
        {"geology",s.geology},
        {"granite",s.granite},
        {"evaluation",s.evaluation},
        {"normals",s.normals},
        {"octaves",s.octaves},
        {"geoBatch",s.geoBatch},
        {"preset",s.preset},
        {"bump",s.bump},
        {"specular",s.specular},
        {"azimuth",s.azimuth},
        {"elevation",s.elevation},
        {"intensity",s.intensity},
        {"params",s.params},
        {"support",s.support},
        {"version",1},{"enabled",s.enabled},{"field",field},{"lod",s.lod},
        {"components",s.components},{"seed",s.seed},{"gain",s.gain},{"view",s.view}
    };
}

inline void writeSidecar(const std::string& scene, const nlohmann::json& j) {
    const auto path = sidecar(scene);
    auto temp = path;
    temp += ".saving";
    if (fs::exists(temp)) throw std::runtime_error("Pending recipe save exists");
    try {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(temp,std::ios::binary);
        out << j.dump(2) << '\n';
        out.close();
        fs::rename(temp,path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temp,ignored);
        throw;
    }
}

// Standalone recipe edits never rewrite the terrain journal or scene manifest.
inline bool save(const std::string& scene) {
    try {
        if (scene.empty()) throw std::runtime_error("Save the scene first");
        auto j = capture(scene);
        std::ifstream input(core::assetInput(scene), std::ios::binary);
        const auto document = nlohmann::json::parse(input);
        if (document.contains("virtualMaterial"))
            j["overrideSnapshot"] = document.at("voxelSnapshot").at("id");
        writeSidecar(scene, j);
        authored = true;
        message = "Recipe saved";
        return true;
    } catch (const std::exception& e) {
        message = e.what();
        LOG_WARN("[Materials] Failed to save recipe for {}. {}",scene,message);
        return false;
    }
}
}
