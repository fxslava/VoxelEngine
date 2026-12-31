#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace sg {
using Path = std::filesystem::path;
using Value = std::array<float,4>;
struct Port {
    std::string id, name, type, semantic, editor, doc;
    Value value{};
    float minimum=-1000000, maximum=1000000;
    bool isStatic=false;
    std::string texture;
};
struct Definition {
    std::string id, name, category, domain, doc, function;
    Path file;
    std::vector<Port> inputs, outputs;
    size_t line=0;
    bool hasReturn=false;
    // Source order, including any interleaved out arguments. true selects outputs.
    std::vector<std::pair<bool,size_t>> arguments;
};
struct Registry {
    std::map<std::string,Definition> nodes;
    std::string diagnostics;
    // Immutable snapshot shared by reflected signatures and compiler input.
    std::map<Path,std::string> sources;
    std::vector<Path> roots;
};
struct Node {
    std::string id, type;
    float x=0, y=0;
    std::map<std::string,Value> values;
    std::map<std::string,std::string> textures;
};
struct Edge { std::string from, output, to, input; };
struct Graph {
    std::string id, root, output="result";
    std::vector<Node> nodes;
    std::vector<Edge> edges;
};
struct Slot {
    std::string node, port, type;
    Value value{};
    std::string texture;
};
struct Domain {
    std::string name, resultType, signature; // "Material", "SurfaceMaterial", "SurfaceMaterial EvaluateMaterial(MaterialContext ctx)"
    std::map<std::string,std::string> semantics; // semantic -> expression
    std::function<std::string(const Slot&,size_t)> binding; // slot index, returns typed expression
};
struct Product {
    std::string source; // flattened functions and generated signature/body
    std::vector<Slot> slots;
    std::vector<Path> dependencies;
};
// load/save/generate throw std::exception on failure
Registry discover(const std::vector<Path>& roots);
Graph load(const Path&);
void save(const Graph&,const Path&);
Product generate(const Graph&,const Registry&,const Domain&);
}
