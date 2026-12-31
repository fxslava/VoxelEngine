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
    Json components=Json::array();
    for(const auto& list:asset.palette) {
        Json entries=Json::array();
        for(const auto& item:list)
            entries.push_back({{"rgb",item.rgb},{"probability",item.probability}});
        components.push_back(std::move(entries));
    }
    return {{"type","ISOLITH.ProceduralMaterial"},{"version",2},
            {"id",core::uuidToString(asset.id)},{"name",asset.name},{"preset",asset.preset},
            {"parameters",values},{"deposits",asset.deposits},{"octaves",asset.octaves},{"palette",std::move(components)}};
}
inline Asset decode(const Json& source) {
    const auto& version=source.at("version");
    if(source.at("type")!="ISOLITH.ProceduralMaterial" || (version!=1 && version!=2))
        throw std::invalid_argument("Unsupported procedural material asset");
    Asset asset=preset(index(source.at("preset"),6));
    asset.id=identity(source.at("id"));
    asset.deposits=source.value("deposits",asset.deposits);
    asset.name=source.at("name").get<std::string>();
    for(auto p:properties) asset.params.*p.member=source.at("parameters").at(p.key).get<float>();
    const auto& palette=source.at("palette");
    if(!palette.is_array() || palette.size()!=4)
        throw std::invalid_argument("Expected four mineral lists");
    if(version==1) {
        const auto& probability=source.at("probability");
        if(!probability.is_array() || probability.size()!=4)
            throw std::invalid_argument("Expected four legacy mineral weights");
        for(unsigned i=0;i<4;i++)
            asset.palette[i]=stockComponent(index(palette.at(i),6),i,probability.at(i).get<float>());
    } else {
        asset.octaves=index(source.at("octaves"),21);
        for(unsigned i=0;i<4;i++) {
            const auto& list=palette.at(i);
            if(!list.is_array() || list.empty() || list.size()>maxMinerals)
                throw std::invalid_argument("Invalid mineral count");
            auto& target=asset.palette[i];
            target.clear();
            for(const auto& item:list) {
                const auto& rgb=item.at("rgb");
                if(!rgb.is_array() || rgb.size()!=3)
                    throw std::invalid_argument("Expected a linear RGB color");
                target.push_back({rgb.get<std::array<float,3>>(),item.at("probability").get<float>()});
            }
        }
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
    Json assets=Json::array();
    for(const auto& a:stack.assets) assets.push_back(encode(a));
    auto encodeRows=[](const auto& rows,bool distributions,bool colors=false,bool surface=false) {
        Json array=Json::array();
        for(const auto& row:rows) {
            Json data={{"id",core::uuidToString(row.id)},{"name",row.name},
                {"field",core::uuidToString(row.field)},{"channel",row.channel},
                {"weight",row.weight},{"enabled",row.enabled},{"invert",row.invert}};
            data["locked"]=row.locked;
            data["gain"]=row.calibration.gain;
            data["bias"]=row.calibration.bias;
            if(surface) {
                data["input"]=row.surfaceInput;
                data["normals"]=row.surfaceNormals;
            } else if(colors) {
                data["mask"]=core::uuidToString(row.mask);
                data["material"]=core::uuidToString(row.material);
                data["exclude"]=row.exclude;
                data["blend"]=unsigned(row.blend);
                data["chroma"]=row.chroma;
                data["luminance"]=row.luminance;
                data["reach"]=row.reach;
                data["falloff"]=row.falloff;
            }
            else if(distributions) {
                data["uri"]=row.uri;
                if(row.densityOverride) data["densityOverride"]=true;
                if(row.exterior) data["exterior"]=true;
                data["vegetationColor"]=core::uuidToString(row.vegetationColor);
                data["scale"]={row.scaleMin,row.scaleMax};
                data["yaw"]={row.yawMin,row.yawMax};
                data["slope"]={row.slopeMin,row.slopeMax};
                data["elevation"]={row.elevationMin,row.elevationMax};
                data["inheritance"]=row.inheritance;
                data["surfaceAlignment"]=row.surfaceAlignment;
            }
            else data["asset"]=core::uuidToString(row.asset);
            array.push_back(std::move(data));
        }
        return array;
    };
    return {{"version",2},{"fallback",core::uuidToString(stack.fallback)},
            {"assets",std::move(assets)},{"layers",encodeRows(stack.layers,false)},
            {"distributions",encodeRows(stack.distributions,true)},
            {"colors",encodeRows(stack.colors,false,true)},{"normalize",stack.normalize},
            {"voxelPlacement",stack.voxelPlacement},
            {"surfaceGraph",stack.surfaceGraph},{"surfaces",encodeRows(stack.surfaces,false,false,true)},
            {"baseGain",stack.baseCalibration.gain},{"baseBias",stack.baseCalibration.bias}};
}
inline Stack readStack(const Json& source,const fs::path& scene) {
    const auto& version=source.at("version");
    if((version!=1 && version!=2) || !source.at("assets").is_array() || !source.at("layers").is_array() ||
       (version==2 && !source.at("distributions").is_array()))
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
    result.normalize=source.value("normalize",true);
    result.voxelPlacement=source.value("voxelPlacement",false);
    result.baseCalibration.gain=source.value("baseGain",result.baseCalibration.gain);
    result.baseCalibration.bias=source.value("baseBias",result.baseCalibration.bias);
    auto decodeRow=[](const Json& row,bool distribution,bool color=false,bool surface=false) {
        Assignment item{identity(row.at("id")),row.at("name").get<std::string>(),
            distribution || color || surface ? 0 : identity(row.at("asset")),identity(row.at("field"),true),
            index(row.at("channel"),4),row.at("weight").get<float>(),
            row.at("enabled").get<bool>(),row.at("invert").get<bool>(),
            distribution ? row.at("uri").get<std::string>() : std::string{}};
        item.locked=row.value("locked",false);
        item.calibration.gain=row.value("gain",item.calibration.gain);
        item.calibration.bias=row.value("bias",item.calibration.bias);
        if(surface) {
            item.surfaceInput=index(row.at("input"),2);
            item.surfaceNormals=row.value("normals",false);
        }
        if(distribution) {
            // Previous v2 documents had only URI, mask, weight and inversion.
            item.densityOverride=row.value("densityOverride",false);
            item.exterior=row.value("exterior",false);
            if(row.contains("vegetationColor")) item.vegetationColor=identity(row.at("vegetationColor"),true);
            auto range=[&](const char* name,float& lo,float& hi) {
                if(!row.contains(name)) return;
                const auto& values=row.at(name);
                if(!values.is_array() || values.size()!=2)
                    throw std::invalid_argument("Invalid distribution range");
                lo=values.at(0).get<float>();
                hi=values.at(1).get<float>();
            };
            range("scale",item.scaleMin,item.scaleMax);
            range("yaw",item.yawMin,item.yawMax);
            range("slope",item.slopeMin,item.slopeMax);
            range("elevation",item.elevationMin,item.elevationMax);
            item.inheritance=row.value("inheritance",item.inheritance);
            item.surfaceAlignment=row.value("surfaceAlignment",item.surfaceAlignment);
        }
        if(color) {
            item.mask=identity(row.at("mask"),true);
            item.material=identity(row.at("material"),true);
            item.exclude=row.at("exclude").get<bool>();
            item.blend=Blend(index(row.at("blend"),5));
            item.chroma=row.at("chroma").get<float>();
            item.luminance=row.at("luminance").get<float>();
            item.reach=row.at("reach").get<float>();
            item.falloff=row.at("falloff").get<float>();
        }
        return item;
    };
    if(source.contains("surfaces")) {
        const auto& rows=source.at("surfaces");
        if(!rows.is_array() || rows.size()>maxLayers) throw std::invalid_argument("Invalid surface layers");
        result.surfaceGraph=source.at("surfaceGraph").get<std::string>();
        for(const auto& row:rows) result.surfaces.push_back(decodeRow(row,false,false,true));
    }
    if(source.contains("colors")) {
        if(!source.at("colors").is_array()) throw std::invalid_argument("Invalid color layers");
        for(const auto& row:source.at("colors")) result.colors.push_back(decodeRow(row,false,true));
    }
    for(const auto& row:source.at("layers")) result.layers.push_back(decodeRow(row,false));
    if(version==2)
        for(const auto& row:source.at("distributions")) result.distributions.push_back(decodeRow(row,true));
    if(!valid(result)) throw std::invalid_argument("Invalid procedural material reference or layer");
    return result;
}
}
}
