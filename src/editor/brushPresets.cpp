#include "editor/sculptPalette.h"
#include <nlohmann/json.hpp>
#include <windows.h>
#include <fstream>
#include <cfloat>
#include <stdexcept>

namespace editor {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

fs::path brushProfile() {
    auto keys=EditorShortcuts::userProfilePath();
    return keys.empty() ? keys : keys.parent_path() / L"Brushes" / L"presets.json";
}

float value(const Json& slot,const char* key,float lo,float hi) {
    auto v=slot.at(key).get<float>();
    if(!std::isfinite(v) || v<lo || v>hi) throw std::runtime_error("Invalid brush parameter.");
    return v;
}

void readMapping(const Json& slot,core::AlphaMapping& mapping) {
    mapping.world=slot.value("worldAlpha",false);
    if(slot.contains("alphaOffset")) mapping.offset=slot.at("alphaOffset").get<std::array<float,2>>();
    if(!mapping.valid()) throw std::runtime_error("Invalid alpha offset.");
}

void writeProfile(const fs::path& path,const Json& profile) {
    fs::create_directories(path.parent_path());
    auto temp=path;
    temp+=L"."+std::to_wstring(GetCurrentProcessId())+L".tmp";
    try {
        std::ofstream file(temp,std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file << profile.dump(2) << '\n';
        file.close();
        if(!MoveFileExW(temp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("Cannot replace brush presets.");
    } catch(...) {
        DeleteFileW(temp.c_str());
        throw;
    }
}
}

SculptPalette::SculptPalette() : SculptPalette(brushProfile()) {}

SculptPalette::SculptPalette(fs::path path) : profile(std::move(path)) {
    for(int i=0;i<builtinAlphaCount;++i)
        alphas.emplace_back(builtinAlpha(i),"builtin/"+std::to_string(i));
    for(bool volume : {false,true}) for(int i=0;i<count(volume);++i) {
        auto& bank=banks[volume][i];
        if(volume && i==8) {
            for(auto& slot : bank.slots) {
                slot.dab.hardness=0;
                slot.dab.falloff=3;
            }
        }
        bank.current=bank.slots[1];
    }
    try {
        if(!profile.empty() && fs::exists(profile)) restore();
    } catch(const std::exception& e) {
        readOnly=true;
        feedback=std::string("Brush profile is read-only. ")+e.what();
    }
    load(banks[0][0].selected);
}

void SculptPalette::addCustom(const fs::path& name) {
    if(name.empty() || name!=name.filename() || name.extension()!=L".png" ||
       name.native().find(L':')!=std::wstring::npos)
        throw std::runtime_error("Invalid alpha filename.");
    if(alphas.size()>=builtinAlphaCount+16) throw std::runtime_error("Remove an imported alpha first.");
    const auto path=profile.parent_path()/L"Alphas"/name;
    if(!fs::is_regular_file(fs::symlink_status(path)) || fs::file_size(path)>12*1024*1024)
        throw std::runtime_error("Invalid or oversized alpha.");
    auto mask=readAlphaPng(path);
    size_t samples=mask->pixels.size();
    for(size_t i=builtinAlphaCount;i<alphas.size();++i) {
        if(alphas[i].id==name.u8string()) throw std::runtime_error("Duplicate alpha.");
        samples+=alphas[i].mask->pixels.size();
    }
    if(samples>8*1024*1024) throw std::runtime_error("Imported alphas exceed 16 MiB. Remove one first.");
    alphas.emplace_back(std::move(mask),name.u8string());
}

void SculptPalette::restore() {
    if(fs::file_size(profile)>256*1024) throw std::runtime_error("Oversized brush profile.");
    std::ifstream file(profile,std::ios::binary);
    auto doc=Json::parse(file);
    if(doc.at("version")!=1 || !doc.at("imports").is_array() || doc.at("imports").size()>16 ||
       !doc.at("presets").is_object()) throw std::runtime_error("Invalid brush profile.");
    for(auto& name : doc.at("imports")) {
        try {
            addCustom(fs::u8path(name.get<std::string>()));
        } catch(const std::exception&) {
            feedback="Some imported alphas are unavailable. Affected presets use Solid.";
        }
    }
    const auto& presets=doc.at("presets");
    for(bool volume : {false,true}) for(int i=0;i<count(volume);++i) {
        const auto key=toolKey(volume,i);
        if(!presets.contains(key)) continue;
        const auto& entry=presets.at(key);
        const auto& slots=entry.at("slots");
        int selectedSlot=entry.at("selected").get<int>();
        if(!slots.is_array() || slots.size()!=3 || selectedSlot<0 || selectedSlot>2)
            throw std::runtime_error("Invalid brush slots.");
        Bank bank;
        for(int j=0;j<3;++j) {
            const auto& s=slots.at(j);
            auto& target=bank.slots[j];
            auto& d=target.dab;
            d.radius=value(s,"radius",.05f,500);
            d.strength=value(s,"strength",.01f,volume ? (i==8 ? 10.f : 1.f) : 20.f);
            d.hardness=value(s,"hardness",0,1);
            d.falloff=value(s,"falloff",.1f,5);
            d.reference=value(s,"reference",-FLT_MAX,FLT_MAX);
            d.frequency=value(s,"frequency",.001f,100);
            d.invert=s.at("invert").get<bool>();
            d.square=s.at("square").get<bool>() && !(volume && i==8);
            target.spacing=value(s,"spacing",.05f,1);
            auto& p=d.projection;
            readMapping(s,p.mapping);
            p.rotation=value(s,"rotation",-180,180);
            p.scale=value(s,"scale",.05f,8);
            p.depth=value(s,"depth",.05f,4);
            p.ellipsoid=s.at("ellipsoid").get<bool>() && volume && !d.square;
            p.alignment=Alignment(s.at("alignment").get<int>());
            if(p.alignment<Alignment::Hit || p.alignment>Alignment::Live)
                throw std::runtime_error("Invalid normal mode.");
            for(auto& tile : alphas) if(s.at("alpha")==tile.id) p.alpha=tile.mask;
            if(p.alpha) {
                p.intensity=value(s,"intensity",0,1);
                p.inverted=s.at("inverted").get<bool>();
            }
        }
        bank.selected=bank.saved=selectedSlot;
        bank.current=bank.slots[selectedSlot];
        banks[volume][i]=std::move(bank);
    }
}

std::string SculptPalette::workspaceState() const {
    Json slots=Json::array();
    const Alpha removed{};
    for(bool volume : {false,true}) for(int i=0;i<count(volume);++i) {
        const auto& bank=banks[volume][i];
        const Settings slot=volume==voxel && i==selected[volume] ? Settings{brush,spacing} : bank.current;
        const auto& d=slot.dab;
        const auto& p=d.projection;
        std::string id=alphas.front().id;
        for(auto& tile : alphas)
            if(tile.mask==p.alpha && tile.mask!=removed) id=tile.id;
        slots.push_back({
            {"radius",d.radius},{"strength",d.strength},{"hardness",d.hardness},
            {"falloff",d.falloff},{"reference",d.reference},{"frequency",d.frequency},
            {"invert",d.invert},{"square",d.square},{"spacing",slot.spacing},
            {"alpha",id},{"intensity",p.intensity},{"inverted",p.inverted},
            {"worldAlpha",p.mapping.world},{"alphaOffset",p.mapping.offset},
            {"rotation",p.rotation},{"scale",p.scale},{"depth",p.depth},
            {"ellipsoid",p.ellipsoid},{"alignment",int(p.alignment)}
        });
        slots.back()["preset"]=bank.selected;
    }
    return Json{{"voxel",voxel},{"heightTool",selected[0]},{"volumeTool",selected[1]},{"tools",slots}}.dump();
}

void SculptPalette::restoreWorkspace(const std::string& serialized) {
    auto doc=Json::parse(serialized);
    const auto& tools=doc.at("tools");
    if(!tools.is_array() || tools.size()!=size_t(count(false)+count(true))) throw std::runtime_error("tools");
    const int height=doc.at("heightTool").get<int>();
    const int volumeTool=doc.at("volumeTool").get<int>();
    const bool volumeMode=doc.at("voxel").get<bool>();
    if(height<0 || height>=count(false) || volumeTool<0 || volumeTool>=count(true))
        throw std::runtime_error("tool index");
    auto restored=*this;
    size_t index=0;
    for(bool volume : {false,true}) for(int i=0;i<count(volume);++i) {
        const auto& s=tools.at(index++);
        auto& bank=restored.banks[volume][i];
        bank.selected=s.at("preset").get<int>();
        if(bank.selected<0 || bank.selected>2) throw std::runtime_error("preset");
        auto& target=bank.current;
        target={};
        auto& d=target.dab;
        d.radius=value(s,"radius",.05f,500);
        d.strength=value(s,"strength",.01f,volume ? (i==8 ? 10.f : 1.f) : 20.f);
        d.hardness=value(s,"hardness",0,1);
        d.falloff=value(s,"falloff",.1f,5);
        d.reference=value(s,"reference",-FLT_MAX,FLT_MAX);
        d.frequency=value(s,"frequency",.001f,100);
        d.invert=s.at("invert").get<bool>();
        d.square=s.at("square").get<bool>() && !(volume && i==8);
        target.spacing=value(s,"spacing",.05f,1);
        auto& p=d.projection;
        readMapping(s,p.mapping);
        p.rotation=value(s,"rotation",-180,180);
        p.scale=value(s,"scale",.05f,8);
        p.depth=value(s,"depth",.05f,4);
        p.ellipsoid=s.at("ellipsoid").get<bool>() && volume && !d.square;
        p.alignment=Alignment(s.at("alignment").get<int>());
        if(p.alignment<Alignment::Hit || p.alignment>Alignment::Live)
            throw std::runtime_error("Invalid normal mode.");
        for(auto& tile : alphas) if(s.at("alpha")==tile.id) p.alpha=tile.mask;
        if(p.alpha) {
            p.intensity=value(s,"intensity",0,1);
            p.inverted=s.at("inverted").get<bool>();
        }
    }
    // choose() stores the outgoing live settings before switching banks.
    // Keep that save in the outgoing bank by using its restored settings.
    const auto& current=restored.banks[restored.voxel][restored.selected[restored.voxel]].current;
    restored.brush=current.dab;
    restored.spacing=current.spacing;
    restored.choose(!volumeMode,!volumeMode ? volumeTool : height);
    restored.choose(volumeMode,volumeMode ? volumeTool : height);
    *this=std::move(restored);
}

bool SculptPalette::persist(const Alpha& removed) {
    if(readOnly || profile.empty()) {
        feedback="Cannot write to the brush profile.";
        return false;
    }
    try {
        Json imports=Json::array(), presets=Json::object();
        for(size_t i=builtinAlphaCount;i<alphas.size();++i)
            if(alphas[i].mask!=removed) imports.push_back(alphas[i].id);
        for(bool volume : {false,true}) for(int i=0;i<count(volume);++i) {
            const auto& bank=banks[volume][i];
            if(bank.saved<0) continue;
            Json slots=Json::array();
            for(auto& slot : bank.slots) {
                const auto& d=slot.dab;
                const auto& p=d.projection;
                std::string id=alphas.front().id;
                for(auto& tile : alphas)
                    if(tile.mask==p.alpha && tile.mask!=removed) id=tile.id;
                slots.push_back({
                    {"radius",d.radius},{"strength",d.strength},{"hardness",d.hardness},
                    {"falloff",d.falloff},{"reference",d.reference},{"frequency",d.frequency},
                    {"invert",d.invert},{"square",d.square},{"spacing",slot.spacing},
                    {"alpha",id},{"intensity",p.intensity},{"inverted",p.inverted},
                    {"worldAlpha",p.mapping.world},{"alphaOffset",p.mapping.offset},
                    {"rotation",p.rotation},{"scale",p.scale},{"depth",p.depth},
                    {"ellipsoid",p.ellipsoid},{"alignment",int(p.alignment)}
                });
            }
            presets[toolKey(volume,i)]={{"selected",bank.saved},{"slots",std::move(slots)}};
        }
        writeProfile(profile,{{"version",1},{"imports",std::move(imports)},{"presets",std::move(presets)}});
        feedback="Brush profile saved.";
        return true;
    } catch(const std::exception& e) {
        feedback=std::string("Brush profile unchanged. ")+e.what();
        return false;
    }
}

bool SculptPalette::savePreset() {
    auto& bank=banks[voxel][selected[voxel]];
    auto previous=bank;
    bank.slots[bank.selected]={brush,spacing};
    bank.saved=bank.selected;
    if(persist()) return true;
    bank=std::move(previous);
    return false;
}

bool SculptPalette::importAlpha(const fs::path& path) {
    fs::path copy;
    bool copied=false;
    try {
        if(profile.empty() || readOnly) throw std::runtime_error("Cannot write to the brush profile.");
        if(fs::file_size(path)>12*1024*1024) throw std::runtime_error("PNG file exceeds 12 MiB.");
        const auto folder=profile.parent_path()/L"Alphas";
        fs::create_directories(folder);
        copy=folder/(path.stem().wstring()+L".png");
        for(unsigned n=2;fs::exists(copy);++n)
            copy=folder/(path.stem().wstring()+L" ("+std::to_wstring(n)+L").png");
        // Decode the exact file that will be reloaded, never a project path.
        fs::copy_file(path,copy);
        copied=true;
        addCustom(copy.filename());
        if(persist()) {
            brush.projection.alpha=alphas.back().mask;
            return true;
        }
        alphas.pop_back();
    } catch(const std::exception& e) {
        feedback=std::string("Import failed. ")+e.what();
    }
    if(copied) DeleteFileW(copy.c_str());
    return false;
}

bool SculptPalette::removeAlpha() {
    auto removed=brush.projection.alpha;
    auto item=std::find_if(alphas.begin()+builtinAlphaCount,alphas.end(),
                           [&](auto& tile){ return tile.mask==removed; });
    if(item==alphas.end() || !persist(removed)) return false;
    auto reset=[&](Dab& d) {
        auto& p=d.projection;
        if(p.alpha!=removed) return;
        p.alpha.reset();
        p.intensity=1;
        p.inverted=false;
    };
    reset(brush);
    for(auto& mode : banks) for(auto& bank : mode) {
        reset(bank.current.dab);
        for(auto& slot : bank.slots) reset(slot.dab);
    }
    // Shared ownership keeps any already queued dab valid until it completes.
    auto copy=profile.parent_path()/L"Alphas"/fs::u8path(item->id);
    if(!DeleteFileW(copy.c_str())) feedback="Alpha removed. The cached PNG could not be deleted.";
    alphas.erase(item);
    return true;
}
}
