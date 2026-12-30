#pragma once
#include "material/proceduralAssets.h"
#include "core/assetInput.h"
#include <fstream>
#include <nlohmann/json.hpp>

namespace isolith::materials {
namespace io {
using Json=nlohmann::json;
namespace fs=std::filesystem;
inline Id identity(const Json& value,bool allowUnbound=false) {
    const auto text=value.get<std::string>();
    const auto id=core::uuidFromString(text);
    if(!id && !(allowUnbound && text=="0000000000000000"))
        throw std::invalid_argument("Invalid procedural material identifier");
    return id;
}
inline unsigned index(const Json& value,unsigned count) {
    if(!value.is_number_integer() || value<0 || value>=count)
        throw std::invalid_argument("Unknown procedural material index");
    return value.get<unsigned>();
}
inline Json encode(const Asset& asset) {
    if(!valid(asset)) throw std::invalid_argument("Invalid procedural material");
    Json values=Json::object();
    for(auto p:properties) values[p.key]=asset.params.*p.member;
    return {{"type","ISOLITH.ProceduralMaterial"},{"version",1},
            {"id",core::uuidToString(asset.id)},{"name",asset.name},{"preset",asset.preset},
            {"parameters",values},{"palette",asset.palette},{"probability",asset.probability}};
}
inline Asset decode(const Json& source) {
    if(source.at("type")!="ISOLITH.ProceduralMaterial" || source.at("version")!=1)
        throw std::invalid_argument("Unsupported procedural material asset");
    Asset asset=preset(index(source.at("preset"),6));
    asset.id=identity(source.at("id"));
    asset.name=source.at("name").get<std::string>();
    for(auto p:properties) asset.params.*p.member=source.at("parameters").at(p.key).get<float>();
    const auto& palette=source.at("palette");
    const auto& probability=source.at("probability");
    if(!palette.is_array() || !probability.is_array() || palette.size()!=4 || probability.size()!=4)
        throw std::invalid_argument("Expected four shared palette references and weights");
    for(unsigned i=0;i<4;i++) {
        asset.palette[i]=index(palette.at(i),6);
        asset.probability[i]=probability.at(i).get<float>();
    }
    if(!valid(asset)) throw std::invalid_argument("Invalid procedural material values");
    return asset;
}
}
inline void saveAsset(const std::filesystem::path& path,const Asset& asset) {
    namespace fs=std::filesystem;
    const auto data=io::encode(asset).dump(2);
    auto temp=path;
    temp+="."+core::uuidToString(newId())+".saving";
    try {
        std::ofstream out(temp,std::ios::binary);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out<<data<<'\n';
        out.close();
        fs::rename(temp,path);
    } catch(...) {
        std::error_code ignored;
        fs::remove(temp,ignored);
        throw;
    }
}
inline Asset loadAsset(const std::filesystem::path& path) {
    const auto input=core::assetInput(path);
    if(std::filesystem::file_size(input)>65536) throw std::runtime_error("Oversized material asset");
    std::ifstream in(input,std::ios::binary);
    if(!in) throw std::runtime_error("Cannot read material asset");
    return io::decode(io::Json::parse(in));
}

namespace io {
// Snapshot shared assets once by stable identity. Import also supports relative
// references, which Save As embeds to avoid dependencies on another project.
inline Json encode(const Stack& stack) {
    if(!valid(stack)) throw std::invalid_argument("Invalid terrain material stack");
    Json assets=Json::array(), layers=Json::array();
    for(const auto& a:stack.assets) assets.push_back(encode(a));
    for(const auto& row:stack.layers) {
        layers.push_back({{"id",core::uuidToString(row.id)},{"name",row.name},
            {"asset",core::uuidToString(row.asset)},{"field",core::uuidToString(row.field)},
            {"channel",row.channel},{"weight",row.weight},{"enabled",row.enabled},{"invert",row.invert}});
    }
    return {{"version",1},{"fallback",core::uuidToString(stack.fallback)},
            {"assets",std::move(assets)},{"layers",std::move(layers)}};
}
inline Stack readStack(const Json& source,const fs::path& scene) {
    if(source.at("version")!=1 || !source.at("assets").is_array() || !source.at("layers").is_array())
        throw std::invalid_argument("Unsupported terrain material stack");
    Stack result;
    result.fallback=identity(source.at("fallback"));
    for(const auto& item:source.at("assets")) {
        if(item.contains("ref")) {
            const auto reference=item.at("ref").get<std::string>();
            const auto path=fs::u8path(reference);
            if(path.has_root_path() || path.empty() || reference.find(':')!=std::string::npos ||
               reference.find('\\')!=std::string::npos || reference.find('\0')!=std::string::npos ||
               std::find(path.begin(),path.end(),fs::path(".."))!=path.end())
                throw std::invalid_argument("Expected a portable, project-relative material path");
            auto asset=loadAsset(scene.parent_path()/path);
            if(asset.id!=identity(item.at("id")))
                throw std::invalid_argument("Referenced material identity mismatch");
            result.assets.push_back(std::move(asset));
        } else result.assets.push_back(decode(item));
    }
    for(const auto& row:source.at("layers")) {
        result.layers.push_back({identity(row.at("id")),row.at("name").get<std::string>(),
            identity(row.at("asset")),identity(row.at("field"),true),index(row.at("channel"),4),
            row.at("weight").get<float>(),row.at("enabled").get<bool>(),row.at("invert").get<bool>()});
    }
    if(!valid(result)) throw std::invalid_argument("Invalid procedural material reference or layer");
    return result;
}
}
}
