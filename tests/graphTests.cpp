#include "graph/Graph.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

// No renderer, DXC, editor, or shipped node library required. These are
// deliberately synthetic graph domains and freshly authored libraries.
namespace {
using namespace sg;
using std::string;
namespace fs = std::filesystem;

void require(bool condition, const string& detail) {
    if (!condition) throw std::runtime_error(detail);
}

template<class F> void expectFailure(const string& message, F work) {
    try { work(); }
    catch (const std::exception& error) {
        require(string(error.what()).find(message) != string::npos, error.what());
        return;
    }
    throw std::runtime_error("Missing diagnostic " + message);
}

struct Scratch {
    Path path;
    Scratch() : path(fs::temp_directory_path() / ("sg-tests-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()))) {
        require(fs::create_directory(path), "Cannot reserve test directory");
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    void write(const Path& relative, const string& source) {
        const auto file = path / relative;
        fs::create_directories(file.parent_path());
        std::ofstream out(file, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << source;
    }
};

Node node(const string& id, const string& type) {
    Node n;
    n.id = id;
    n.type = type;
    return n;
}

bool once(const string& source, const string& find) {
    const auto first = source.find(find);
    return first != string::npos && source.find(find, first + 1) == string::npos;
}

void run() {
    Scratch files;
    const auto registry = [&] { return discover({files.path / "engine", files.path / "project"}); };
    files.write("engine/internals/math.hlsli", "float helper(float v) { return v*v; }\n");
    files.write("engine/common.hlsli", "#include \"internals/math.hlsli\"\n");
    files.write("engine/ops.hlsl", R"(
#include "common.hlsli"
// @node id="Scalar" name="Source"
// @input v default=0.25 id="value" min=0 max=1 doc="Magnitude"
float Scalar(float v) { return v; }

// @node id="Combine"
// @input useSum static=1 default=true
float Op(float a, float b, bool useSum) { return useSum ? a+b : a-b; }

// @node id="Passthrough"
float Pass(float v) { return v; }
)");
    const auto before = registry();
    require(before.nodes.size() == 3 && before.diagnostics.empty(), before.diagnostics);
    const auto& p = before.nodes.at("Scalar").inputs.at(0);
    require(p.id == "value" && p.value[0] == .25f && p.minimum == 0 && p.maximum == 1 &&
            p.doc == "Magnitude", "Property metadata");

    const string split = R"(
#include "common.hlsli"
/*
// @node id="Disabled"
float Incorrect(float x);
*/
// @node id="Split"
// @name "Split sample"
// @category "Flow/Velocity"
// @doc "Produces two independent outputs"
// @domain "Flow"
// @input axis semantic="Axis"
// @output x id="component" name="Component"
// @output name="Length"
float Split(
    float3 axis, /* interleaved */
    out float x, in float v
) { x = helper(v); return length(axis); }
)";
    files.write("project/flow.hlsl", split);
    files.write("project/images.hlsl", R"(
// @node id="Image"
// @input tint editor="color" default="0.5,1,1"
// @output rgb name="Color"
void Fetch(Texture2D<float4> image, SamplerState filterMode, float3 tint, out float3 rgb)
{
    rgb = image.SampleLevel(filterMode, 0, 0).rgb * tint;
}
)");
    const auto library = registry();
    require(library.diagnostics.empty(), library.diagnostics);
    require(library.nodes.size() == 5, "Unexpected declaration count");
    const auto& def = library.nodes.at("Split");
    require(def.name == "Split sample" && def.category == "Flow/Velocity" && def.domain == "Flow" &&
            def.inputs[0].type == "float3" && def.outputs[0].id == "result" &&
            def.outputs[0].name == "Length" && def.outputs[1].id == "component" &&
            def.arguments[1].first && def.arguments[1].second == 1, "Signature reflection");
    require(library.nodes.at("Image").inputs[2].editor == "color", "Color metadata");

    Graph g;
    g.id = "flow-01";
    g.root = "combine";
    g.nodes = {node("combine", "Combine"), node("image", "Image"), node("source", "Scalar"),
               node("split", "Split"), node("left", "Passthrough"), node("right", "Passthrough")};
    g.edges = {{"source","result","split","v"}, {"split","component","left","v"},
               {"split","component","right","v"}, {"left","result","combine","a"},
               {"right","result","combine","b"}};
    Domain flow{"Flow", "float", "float Velocity(float3 velocity)", {{"Axis", "velocity"}},
        [](const Slot&, size_t i) { return "arg" + std::to_string(i); }};

    expectFailure("unknown type Split", [&] { generate(g, before, flow); });
    const auto program = generate(g, library, flow);
    require(program.slots.size() == 1 && program.slots[0].value[0] == .25f, "Live slot packing");
    require(program.dependencies.size() == 4 && once(program.source, "float helper(") &&
            once(program.source, " = Pass(") && once(program.source, " = Split(velocity, sg_value_2_1, sg_value_1_0)") &&
            program.source.find("Fetch") == string::npos, "DAG lowering, CSE and nested include deduplication");

    std::reverse(g.nodes.begin(), g.nodes.end());
    std::reverse(g.edges.begin(), g.edges.end());
    g.nodes[0].x = 123;
    g.nodes[3].values["value"][0] = .75f;
    const auto edited = generate(g, library, flow);
    require(edited.source == program.source && edited.slots[0].value[0] == .75f,
            "Uniform values or canvas order changed HLSL");
    g.nodes.back().values["useSum"][0] = 0;
    require(generate(g, library, flow).source != edited.source, "Static edit did not specialize");
    g.nodes[4].textures["image"] = "velocity.png";
    const auto file = files.path / "flow.json";
    save(g, file);
    const auto reopened = load(file);
    require(generate(reopened, library, flow).source == generate(g, library, flow).source &&
            reopened.nodes[0].x == 123 && reopened.nodes[4].textures.at("image") == "velocity.png",
            "Graph round trip");
    files.write("old.json", R"({"id":"old","root":"x","nodes":[{"id":"x","type":"Scalar"}],"connections":[]})");
    require(load(files.path / "old.json").output == "result", "Legacy port migration");
    files.write("future.json", R"({"version":22})");
    expectFailure("Unsupported graph version", [&] { load(files.path / "future.json"); });

    auto broken = g;
    broken.edges.push_back({"combine","result","source","value"});
    expectFailure("cycle", [&] { generate(broken, library, flow); });
    broken.edges.back() = {"source","result","split","axis"};
    expectFailure("incompatible connection", [&] { generate(broken, library, flow); });
    broken.edges.back() = broken.edges.front();
    expectFailure("Multiple drivers", [&] { generate(broken, library, flow); });
    auto other = flow;
    other.name = "Diffusion";
    expectFailure("requires domain", [&] { generate(g, library, other); });

    auto image = g;
    image.root = "image";
    image.output = "rgb";
    other.resultType = "float3";
    other.signature = "float3 Inspect()";
    auto product = generate(image, library, other);
    require(product.slots.size() == 3 && product.slots[0].type == "Texture2D" &&
            product.slots[1].type == "SamplerState" && product.slots[2].value[0] == .5f &&
            once(product.source, "Fetch(arg0, arg1, arg2, sg_value_1_0)"), "Resource routing");
    image.nodes[4].textures["image"] = "new.png";
    require(generate(image, library, other).source == product.source, "Resource rebinding");
    image.nodes[4].textures.clear();
    expectFailure("Missing Texture2D", [&] { generate(image, library, other); });

    files.write("project/flow.hlsl", split + "\n// Revision 2\n");
    require(generate(g, registry(), flow).source != generate(g, library, flow).source,
            "Changed library did not invalidate dependent graph");
    require(generate(g, library, flow).source == generate(reopened, library, flow).source,
            "Registry snapshot changed after disk edit");
    files.write("engine/internals/math.hlsli", "#include \"common.hlsli\"\n");
    expectFailure("Circular library", [&] { generate(g, registry(), flow); });
    files.write("project/bad.hlsl", "// @node id=\"Split\"\nfloat Other() {return 0;}\n"
                                    "// @node id=\"Bad\"\n// @input missing\nfloat Bad() {return 0;}\n");
    const auto bad = registry();
    require(!bad.nodes.count("Split") && bad.nodes.count("Image") &&
            bad.diagnostics.find("Duplicate node id Split") != string::npos &&
            bad.diagnostics.find("Unknown @input missing") != string::npos,
            "Ambiguous or malformed annotations were accepted");
}
} // namespace

int main() {
    try {
        run();
        std::cout << "Graph compiler CPU checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
