#include "graph/Runtime.h"
#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <windows.h>

namespace sg {
using Json=nlohmann::json;
using std::string;
namespace fs=std::filesystem;

std::vector<string> assets() {
    std::vector<string> result;
    std::error_code ec;
    for(const auto& entry:fs::recursive_directory_iterator("assets/materials",ec)) {
        auto ext=entry.path().extension();
        if(ext==".isograph" || ext==".isoinstance") result.push_back(entry.path().generic_string());
    }
    std::sort(result.begin(),result.end());
    return result;
}

static Json instance(const Path& path) {
    auto data=Json::parse(std::ifstream(path));
    if(data.at("version")!=1 || Path(data.at("base").get<string>()).extension()!=".isograph")
        throw std::runtime_error("Invalid graph instance: "+path.string());
    return data;
}

Path baseGraph(const Path& path) {
    return path.extension()==".isoinstance"?Path(instance(path).at("base").get<string>()):path;
}

Graph loadAsset(const Path& path) {
    if(path.extension()!=".isoinstance") return load(path);
    auto data=instance(path);
    auto graph=load(data.at("base").get<string>());
    graph.id=data.at("id").get<string>();
    for(auto& node:graph.nodes) {
        if(!data.at("overrides").contains(node.id)) continue;
        auto& row=data["overrides"][node.id];
        for(const auto& [key,value]:row["values"].items()) value.get_to(node.values[key]);
        for(const auto& [key,value]:row["textures"].items()) value.get_to(node.textures[key]);
    }
    return graph;
}

void saveInstance(const Graph& graph,const Path& base,const Path& target) {
    Graph original=load(base);
    Json rows=Json::object();
    for(const auto& n:graph.nodes) {
        auto it=std::find_if(original.nodes.begin(),original.nodes.end(),[&](auto& item){return n.id==item.id;});
        if(it==original.nodes.end() || it->type!=n.type) throw std::runtime_error("Base changed, reopen instance");
        for(auto& [key,v]:n.values)
            if(!it->values.count(key)||it->values.at(key)!=v) rows[n.id]["values"][key]=v;
        for(auto& [key,v]:n.textures)
            if(!it->textures.count(key)||it->textures.at(key)!=v) rows[n.id]["textures"][key]=v;
    }
    Json data={{"version",1},{"base",base.generic_string()},{"id",graph.id},{"overrides",rows}};
    Path tmp=target;tmp+=".tmp";
    std::ofstream stream(tmp);
    stream.exceptions(std::ios::failbit|std::ios::badbit);
    stream<<data.dump(2)<<'\n';
    stream.close();
    if(!MoveFileExW(tmp.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("Cannot replace "+target.string());
}
}
